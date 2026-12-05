import gzip
import re

import h5py
import numpy as np
import pytest
import requests
import torch
from mr2.phantoms.brainweb import ALL_CLASSES, OVERVIEW_URL, VERSION, BrainwebFractions, _quantize, download_brainweb
from mr2.utils import RandomGenerator

BRAINWEBTESTSHAPE = (362 // 2, 434 // 2, 362 // 2)  # reduce the size of the brainweb data for faster testing


@pytest.fixture(autouse=True)
def modify_shape(monkeypatch):
    """Modify the shape of the brainweb data for faster testing."""
    monkeypatch.setattr('mr2.phantoms.brainweb.BRAINWEBSHAPE', BRAINWEBTESTSHAPE)


@pytest.fixture
def mock_requests(monkeypatch) -> None:
    """Mock `requests.get` return fake subject list and gzipped data."""

    def mock_get(url, timeout):
        """Mock HTTP GET requests dynamically extracting subject and class from the URL."""
        if url == OVERVIEW_URL:
            # Fake subject list
            return type('MockResponse', (), {'text': '<option value=1>'})()

        if match := re.search(r'do_download_alias=subject(\d+)_([^&]*)', url):
            # Fake data
            subject, class_name = match.groups()
            rng = RandomGenerator(int(subject) * 100 + ALL_CLASSES.index(class_name))
            fake_data = rng.int16_tensor(BRAINWEBTESTSHAPE, low=0, high=4096)
            compressed_data = gzip.compress(fake_data.numpy().astype(np.uint16).tobytes(), compresslevel=0)
            return type('MockResponse', (), {'content': compressed_data, 'raise_for_status': lambda _: None})()

        raise ValueError(f'Unexpected URL: {url}')  # Ensure no unexpected requests are made

    monkeypatch.setattr(requests, 'get', mock_get)


def test_download_brainweb(tmp_path, mock_requests) -> None:
    """Test download_brainweb using mock data."""

    download_brainweb(output_directory=tmp_path, workers=1, progress=False, compress=False)

    # Check that HDF5 files were created
    hdf5_files = list(tmp_path.glob('s*.h5'))
    assert len(hdf5_files) == 1  # 1 subjects in mock data

    for hdf5_file in hdf5_files:
        with h5py.File(hdf5_file, 'r') as f:
            assert 'classes' in f
            assert 'classnames' in f.attrs
            assert 'subject' in f.attrs
            assert 'version' in f.attrs
            assert f.attrs['version'] == VERSION
            assert f['classes'].shape == (*BRAINWEBTESTSHAPE, len(ALL_CLASSES) - 1)


@pytest.fixture
def brainweb_sphere_data(tmp_path):
    """Create two small synthetic subjects with a white matter sphere surrounded by air."""
    shape = (12, 14, 16)
    classnames = [c for c in ALL_CLASSES if c != 'bck']  # typos: ignore
    zz, yy, xx = np.meshgrid(*[np.arange(s) - (s - 1) / 2 for s in shape], indexing='ij')
    sphere = zz**2 + yy**2 + xx**2 <= 4.5**2
    for subject, tissue in enumerate(('wht', 'gry')):  # typos: ignore
        data = np.zeros((*shape, len(classnames)), dtype=np.uint8)
        data[sphere, classnames.index(tissue)] = 255
        data[..., 0, classnames.index('skl')] = 7  # marks the first x slice
        with h5py.File(tmp_path / f's{subject:02d}.h5', 'w') as f:
            f.create_dataset('classes', data=data)
            f.attrs['classnames'] = classnames
            f.attrs['subject'] = subject
            f.attrs['version'] = VERSION
    return tmp_path, torch.as_tensor(sphere)


def test_brainwebfractions_volumes(brainweb_sphere_data) -> None:
    """Test that whole volumes are returned in sorted subject order."""
    folder, sphere = brainweb_sphere_data
    dataset = BrainwebFractions(folder)
    assert len(dataset) == 2
    fractions = dataset[0]
    assert fractions.dtype == torch.uint8
    assert fractions.shape == (11, 12, 14, 16)
    wht = dataset.classnames.index('wht')  # typos: ignore
    assert (fractions[wht][sphere] == 255).all()
    assert (fractions[wht][~sphere] == 0).all()


def test_brainwebfractions_sorted_files(brainweb_sphere_data, monkeypatch) -> None:
    """Test that subjects are ordered independent of the file system order."""
    folder, sphere = brainweb_sphere_data
    original_glob = type(folder).glob
    monkeypatch.setattr(type(folder), 'glob', lambda self, pattern: sorted(original_glob(self, pattern), reverse=True))
    dataset = BrainwebFractions(folder)
    assert (dataset[0][dataset.classnames.index('wht')][sphere] == 255).all()  # typos: ignore


@pytest.mark.parametrize(
    ('orientation', 'expected_shape', 'n_slabs'),
    [('axial', (2, 14, 16), 2 * 9), ('coronal', (2, 12, 16), 2 * 11), ('sagittal', (2, 12, 14), 2 * 13)],
)
def test_brainwebfractions_slabs(brainweb_sphere_data, orientation, expected_shape, n_slabs) -> None:
    """Test slabs in all orientations, with the slab normal as first spatial axis."""
    folder, _ = brainweb_sphere_data
    dataset = BrainwebFractions(folder, slab_thickness=2, orientation=orientation, skip_slices=((1, 1),) * 3)
    assert len(dataset) == n_slabs
    fractions = dataset[0]
    assert fractions.shape == (11, *expected_shape)
    skl = dataset.classnames.index('skl')
    if orientation == 'sagittal':
        assert (fractions[skl] == 0).all()  # the first x slice is skipped
    else:
        assert (fractions[skl][..., 0] == 7).all()


def test_brainwebfractions_downsample(brainweb_sphere_data) -> None:
    """Test conservative downsampling."""
    folder, _ = brainweb_sphere_data
    dataset = BrainwebFractions(folder)
    full = dataset[0].float()
    dataset.downsample = 2
    half = dataset[0].float()
    assert half.shape == (11, 6, 7, 8)
    expected = torch.nn.functional.avg_pool3d(full, 2)
    assert (half - expected).abs().max() < 1
    assert half.sum(0).max() <= 255
    skl = dataset.classnames.index('skl')
    assert (half[skl][..., 0] == 4).all()  # the average of 7 and 0, from the first x slice only
    assert (half[skl][..., 1:] == 0).all()


def test_quantize_budget() -> None:
    """Test that rounding keeps the sum of a voxel within 255."""
    fractions = torch.tensor([[127.5, 255.0, 85.0], [127.5, 0.0, 85.0], [0.0, 0.0, 85.0]])
    quantized = _quantize(fractions)
    assert quantized.dtype == torch.uint8
    assert quantized.sum(0).tolist() == [255, 255, 255]
    assert quantized[:, 1].tolist() == [255, 0, 0]


def test_brainwebfractions_errors(tmp_path, brainweb_sphere_data) -> None:
    """Test errors for missing files and invalid arguments."""
    with pytest.raises(FileNotFoundError):
        BrainwebFractions(tmp_path / 'empty')
    with h5py.File(brainweb_sphere_data[0] / 's01.h5', 'a') as f:
        f.attrs['version'] = VERSION - 1
    with pytest.raises(ValueError, match='older version'):
        BrainwebFractions(brainweb_sphere_data[0])
    with h5py.File(brainweb_sphere_data[0] / 's01.h5', 'a') as f:
        f.attrs['version'] = VERSION
    folder, _ = brainweb_sphere_data
    with pytest.raises(ValueError, match='orientation'):
        BrainwebFractions(folder, slab_thickness=1, orientation='diagonal')  # type: ignore[arg-type]
    with pytest.raises(FileNotFoundError, match='no slabs'):
        BrainwebFractions(folder, slab_thickness=1, orientation='axial', skip_slices=((6, 6),) * 3)


@pytest.fixture
def count_requests(monkeypatch, mock_requests) -> list[str]:
    """Record the URLs requested by `download_brainweb`."""
    urls: list[str] = []
    mocked_get = requests.get

    def counting_get(url, timeout):
        urls.append(url)
        return mocked_get(url, timeout)

    monkeypatch.setattr(requests, 'get', counting_get)
    return urls


@pytest.mark.parametrize('compress', [False, True])
def test_download_brainweb_skip_existing(tmp_path, count_requests, compress: bool) -> None:
    """Test that up-to-date files are not downloaded again."""
    download_brainweb(output_directory=tmp_path, workers=1, compress=compress)
    n_first = len(count_requests)
    assert n_first == 1 + len(ALL_CLASSES)
    download_brainweb(output_directory=tmp_path, workers=1, compress=compress)
    assert count_requests[n_first:] == [OVERVIEW_URL]


def test_download_brainweb_old_version(tmp_path, count_requests) -> None:
    """Test that files from an older version are downloaded again."""
    download_brainweb(output_directory=tmp_path, workers=1)
    with h5py.File(tmp_path / 's1.h5', 'a') as f:
        f.attrs['version'] = VERSION - 1
    download_brainweb(output_directory=tmp_path, workers=1)
    assert len(count_requests) == 2 * (1 + len(ALL_CLASSES))
    with h5py.File(tmp_path / 's1.h5') as f:
        assert f.attrs['version'] == VERSION


def test_download_brainweb_recompress(tmp_path, count_requests) -> None:
    """Test that uncompressed files are downloaded again if compression is requested."""
    download_brainweb(output_directory=tmp_path, workers=1, compress=False)
    download_brainweb(output_directory=tmp_path, workers=1, compress=True)
    assert len(count_requests) == 2 * (1 + len(ALL_CLASSES))
    with h5py.File(tmp_path / 's1.h5') as f:
        assert f['classes'].compression == 'lzf'


def test_download_brainweb_background_offset(tmp_path, monkeypatch) -> None:
    """Test that subtracting the per-class offset does not wrap around for unsigned data."""

    def mock_get(url, timeout):
        if url == OVERVIEW_URL:
            return type('MockResponse', (), {'text': '<option value=1>'})()
        class_name = re.search(r'do_download_alias=subject\d+_([^&]*)', url).group(1)  # type: ignore[union-attr]
        data = np.zeros(BRAINWEBTESTSHAPE, dtype=np.uint16)
        if class_name == 'wht':  # typos: ignore
            data[:] = 100
            data[50] = 200  # offset 200 is subtracted, values below must become 0
        elif class_name == 'gry':
            data[:] = 300
            data[50] = 0
        compressed_data = gzip.compress(data.tobytes(), compresslevel=0)
        return type('MockResponse', (), {'content': compressed_data, 'raise_for_status': lambda _: None})()

    monkeypatch.setattr(requests, 'get', mock_get)
    download_brainweb(output_directory=tmp_path, workers=1)
    with h5py.File(tmp_path / 's1.h5') as f:
        classes = np.array(f['classes'])
        classnames = list(f.attrs['classnames'])
    assert (classes[:50, ..., classnames.index('wht')] == 0).all()  # typos: ignore
    assert (classes[:50, ..., classnames.index('gry')] == 255).all()
