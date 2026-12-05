import gzip
import re
from typing import Literal

import h5py
import numpy as np
import pytest
import requests
import torch
from mr2.phantoms.brainweb import (
    ALL_CLASSES,
    OVERVIEW_URL,
    VERSION,
    BrainwebSlices,
    BrainwebTissue,
    BrainwebVolumes,
    augment,
    download_brainweb,
    resize,
    trim_indices,
)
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


@pytest.fixture(scope='session')
def brainweb_test_data(tmp_path_factory, n_subjects=1):
    """Create temporary HDF5 files for BrainwebVolumes testing."""
    test_dir = tmp_path_factory.mktemp('brainweb')

    for subject in range(n_subjects):
        file_path = test_dir / f's{subject:02d}.h5'
        with h5py.File(file_path, 'w') as f:
            rng = RandomGenerator(int(subject))
            fake_data = rng.float32_tensor((*BRAINWEBTESTSHAPE, len(ALL_CLASSES) - 1))
            fake_data *= 255 / fake_data.sum(-1, keepdim=True)
            f.create_dataset('classes', data=fake_data.to(torch.uint8))

            # Store metadata
            f.attrs['classnames'] = [c for c in ALL_CLASSES if c != 'bck']  # typos: ignore
            f.attrs['subject'] = subject
            f.attrs['version'] = 1
    return test_dir


def test_brainwebvolumes_init(brainweb_test_data) -> None:
    """Test BrainwebVolumes dataset initialization."""
    dataset = BrainwebVolumes(folder=brainweb_test_data)
    assert len(dataset) == 1  # Single subject in test data


def test_brainwebvolumes_getitem(brainweb_test_data) -> None:
    """Test dataset __getitem__ method."""
    dataset = BrainwebVolumes(folder=brainweb_test_data, what=('m0', 'mask', 'tissueclass', 'r1'))
    sample = dataset[0]

    assert isinstance(sample, dict)

    assert sample['m0'].shape == BRAINWEBTESTSHAPE
    assert sample['r1'].shape == BRAINWEBTESTSHAPE
    assert sample['mask'].shape == BRAINWEBTESTSHAPE
    assert sample['tissueclass'].shape == BRAINWEBTESTSHAPE

    assert sample['m0'].dtype == torch.complex64
    assert sample['r1'].dtype == torch.float
    assert sample['mask'].dtype == torch.bool
    assert sample['tissueclass'].dtype == torch.long

    assert not torch.isnan(sample['m0']).any()
    assert not torch.isnan(sample['r1']).any()


def test_brainwebvolumes_no_files(tmp_path) -> None:
    """Ensure error is raised if no files are found."""
    with pytest.raises(FileNotFoundError):
        BrainwebVolumes(folder=tmp_path)


def test_brainwebtissue_random_values_tuple() -> None:
    """Test BrainwebTissue when initialized with tuple parameters."""
    rng = torch.Generator().manual_seed(42)
    param = BrainwebTissue((0.5, 1.5), (0.02, 0.1), (0.7, 1.2), (-0.1, 0.1))

    assert isinstance(param.t1, tuple)
    assert isinstance(param.t2, tuple)
    assert isinstance(param.m0_abs, tuple)
    assert isinstance(param.m0_phase, tuple)

    assert param.t1[0] <= 1 / param.sample_r1(rng) <= param.t1[1]
    assert param.t2[0] <= 1 / param.sample_r2(rng) <= param.t2[1]

    m0 = param.sample_m0(rng)
    assert param.m0_abs[0] <= m0.abs() <= param.m0_abs[1]
    assert param.m0_phase[0] <= m0.angle() <= param.m0_phase[1]


def test_brainwebtissue_random_values_float() -> None:
    """Test BrainwebTissue when initialized with float parameters."""
    rng = torch.Generator().manual_seed(42)
    param = BrainwebTissue(1.0, 0.05, 0.9, 0.05)

    assert isinstance(param.t1, float)
    assert isinstance(param.t2, float)
    assert isinstance(param.m0_abs, float)
    assert isinstance(param.m0_phase, float)

    assert torch.tensor(param.t1).isclose(1 / param.sample_r1(rng))
    assert torch.tensor(param.t2).isclose(1 / param.sample_r2(rng))

    m0 = param.sample_m0(rng)
    assert torch.tensor(param.m0_abs).isclose(m0.abs())
    assert torch.tensor(param.m0_phase).isclose(m0.angle())


@pytest.mark.parametrize('size', [128, 256])
def test_augment(size) -> None:
    """Test augment function."""
    data = RandomGenerator(1).float32_tensor((1, 150, 100))

    aug_data = augment(size)(data, torch.Generator().manual_seed(42))
    assert aug_data.shape == (1, size, size)
    assert aug_data.dtype == data.dtype

    aug_data_same = augment(size)(data, torch.Generator().manual_seed(42))
    torch.testing.assert_close(aug_data, aug_data_same)

    aug_data_different = augment(size)(data, torch.Generator().manual_seed(43))
    assert not torch.isclose(aug_data, aug_data_different).all()


@pytest.mark.parametrize('size', [128, 256])
def test_resize(size: int) -> None:
    """Text resize function."""
    data = RandomGenerator(2).float32_tensor((1, 150, 100))
    resized = resize(size)(data, None)
    assert resized.shape == (1, size, size)
    assert resized.dtype == data.dtype


@pytest.mark.parametrize(
    ('mask', 'expected'),
    [
        (torch.tensor([[0, 0, 1], [0, 1, 1], [1, 1, 1]]), (slice(0, 3), slice(0, 3))),
        (torch.tensor([[0, 0, 0], [0, 1, 0], [0, 0, 0]]), (slice(1, 2), slice(1, 2))),
    ],
)
def test_trim_indices(mask: torch.Tensor, expected: tuple[slice, slice]) -> None:
    """Test trim_indices function."""
    assert trim_indices(mask) == expected


def test_brainwebslices_init(brainweb_test_data) -> None:
    """Test BrainwebSlices dataset initialization."""
    dataset = BrainwebSlices(folder=brainweb_test_data, what=('m0', 'r1'), orientation='axial')
    assert len(dataset) > 0


def test_brainwebslices_getitem(brainweb_test_data) -> None:
    """Test dataset __getitem__ method."""
    dataset = BrainwebSlices(
        folder=brainweb_test_data,
        what=('m0', 'r1', 't2', 'mask', 'tissueclass', 'dura'),
        orientation='coronal',
        skip_slices=((10, 10), (10, 10), (10, 10)),
    )
    sample = dataset[0]

    assert isinstance(sample, dict)

    assert sample['m0'].shape[-2:] == (256, 256)
    assert sample['r1'].shape[-2:] == (256, 256)
    assert sample['t2'].shape[-2:] == (256, 256)
    assert sample['mask'].shape[-2:] == (256, 256)
    assert sample['tissueclass'].shape[-2:] == (256, 256)
    assert sample['dura'].shape[-2:] == (256, 256)

    assert sample['m0'].dtype == torch.complex64
    assert sample['r1'].dtype == torch.float
    assert sample['t2'].dtype == torch.float
    assert sample['mask'].dtype == torch.bool
    assert sample['tissueclass'].dtype == torch.long

    assert not torch.isnan(sample['m0']).any()
    assert not torch.isnan(sample['r1']).any()


@pytest.mark.parametrize('orientation', ['axial', 'coronal', 'sagittal'])
def test_brainwebslices_orientations(brainweb_test_data, orientation: Literal['axial', 'coronal', 'sagittal']) -> None:
    """Test different slice orientations."""
    dataset = BrainwebSlices(
        folder=brainweb_test_data, orientation=orientation, skip_slices=((10, 10), (10, 10), (10, 10))
    )
    assert len(dataset) > 0
    sample = dataset[0]
    assert isinstance(sample, dict)


def test_brainwebslices_no_files(tmp_path) -> None:
    """Ensure error is raised if no files are found."""
    with pytest.raises(FileNotFoundError):
        BrainwebSlices(folder=tmp_path)


@pytest.fixture
def brainweb_sphere_data(tmp_path):
    """Create two small synthetic subjects with a white matter sphere surrounded by air."""
    shape = (12, 14, 16)
    classnames = [c for c in ALL_CLASSES if c != 'bck']  # typos: ignore
    zz, yy, xx = np.meshgrid(*[np.arange(s) - (s - 1) / 2 for s in shape], indexing='ij')
    sphere = zz**2 + yy**2 + xx**2 <= 4.5**2
    for subject, tissue in enumerate(('wht', 'gry')):
        data = np.zeros((*shape, len(classnames)), dtype=np.uint8)
        data[sphere, classnames.index(tissue)] = 255
        with h5py.File(tmp_path / f's{subject:02d}.h5', 'w') as f:
            f.create_dataset('classes', data=data)
            f.attrs['classnames'] = classnames
            f.attrs['subject'] = subject
            f.attrs['version'] = VERSION
    return tmp_path, torch.as_tensor(sphere)


def test_brainwebvolumes_without_mask(brainweb_sphere_data) -> None:
    """Test that BrainwebVolumes works if 'mask' is not requested."""
    folder, sphere = brainweb_sphere_data
    sample = BrainwebVolumes(folder=folder, what=('r1', 'tissueclass'))[0]
    assert (sample['r1'][~sphere] == 0).all()
    assert (sample['r1'][sphere] > 0).all()
    assert (sample['tissueclass'][~sphere] == -1).all()


def test_brainwebvolumes_mask(brainweb_sphere_data) -> None:
    """Test that the BrainwebVolumes mask is the (eroded) foreground, as for BrainwebSlices."""
    folder, sphere = brainweb_sphere_data
    sample = BrainwebVolumes(folder=folder, what=('mask', 't1'))[0]
    eroded = torch.nn.functional.conv3d((~sphere)[None, None].float(), torch.ones(1, 1, 3, 3, 3), padding=1)[0, 0] < 1
    assert eroded.any()
    torch.testing.assert_close(sample['mask'], eroded)
    assert (sample['t1'][~sphere] == 10.0).all()
    assert (sample['t1'][sphere] < 10.0).all()


def test_brainwebvolumes_seed(brainweb_sphere_data) -> None:
    """Test that BrainwebVolumes uses its seed."""
    folder, _ = brainweb_sphere_data
    what: tuple[Literal['r1', 'm0'], ...] = ('r1', 'm0')
    a, b, c = (BrainwebVolumes(folder=folder, what=what, seed=seed)[0] for seed in (0, 0, 1))
    torch.testing.assert_close(a, b)
    assert not torch.equal(a['r1'], c['r1'])
    d, e = (BrainwebVolumes(folder=folder, what=what, seed='index')[1] for _ in range(2))
    torch.testing.assert_close(d, e)
    torch.testing.assert_close(BrainwebVolumes(folder=folder, what=what, seed='index')[-1], d)
    with pytest.raises(IndexError):
        BrainwebVolumes(folder=folder, what=what)[2]
    with pytest.raises(IndexError):
        BrainwebVolumes(folder=folder, what=what)[-3]


def test_brainwebvolumes_sorted_files(brainweb_sphere_data, monkeypatch) -> None:
    """Test that BrainwebVolumes orders subjects independent of the file system order."""
    folder, sphere = brainweb_sphere_data
    original_glob = type(folder).glob
    monkeypatch.setattr(type(folder), 'glob', lambda self, pattern: sorted(original_glob(self, pattern), reverse=True))
    dataset = BrainwebVolumes(folder=folder, what=('wht',))
    assert (dataset[0]['wht'][sphere] == 1).all()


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
