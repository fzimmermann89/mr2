"""Object and serialized ISMRMRD readers share the HDF5 normalization pipeline."""

import copy
import datetime
import io

import ismrmrd
import ismrmrd.serialization
import pytest
import torch
from mr2.data import KData, KHeader, KNoise, detect_file_format
from mr2.data.acq_filters import is_image_acquisition
from mr2.data.traj_calculators import KTrajectoryCartesian, KTrajectoryIsmrmrd
from mr2.data.traj_calculators.KTrajectoryCalculator import DummyTrajectory

from tests.data import IsmrmrdRawTestData


@pytest.fixture
def raw_data(tmp_path):
    """A tiny real HDF5 dataset, with noise and unsorted imaging acquisitions."""
    filename = tmp_path / 'raw.h5'
    IsmrmrdRawTestData(filename, matrix_size=4, n_coils=2, oversampling=1, sampling_order='high_low')
    with ismrmrd.File(filename, 'r') as file:
        header = file['dataset'].header
        acquisitions = file['dataset'].acquisitions[:]
    return filename, header, acquisitions


def serialize_measurements(measurements) -> io.BytesIO:
    """Serialize headers and acquisitions, including ignorable protocol objects."""
    stream = io.BytesIO()
    with ismrmrd.serialization.ProtocolSerializer(stream) as writer:
        writer.serialize('scanner information')
        writer.serialize(ismrmrd.Waveform())
        for header, acquisitions in measurements:
            writer.serialize(header)
            for acq in acquisitions:
                writer.serialize(acq)
    assert not stream.closed
    stream.seek(0)
    return stream


def assert_kdata_equal(actual: KData, expected: KData) -> None:
    """Compare data, trajectory, acquisition metadata and physical header fields."""
    torch.testing.assert_close(actual.data, expected.data)
    torch.testing.assert_close(actual.traj.as_tensor(), expected.traj.as_tensor())
    torch.testing.assert_close(actual.header.acq_info.idx.k1, expected.header.acq_info.idx.k1)
    torch.testing.assert_close(
        actual.header.acq_info.acquisition_time_stamp, expected.header.acq_info.acquisition_time_stamp
    )
    torch.testing.assert_close(
        actual.header.acq_info.orientation.as_matrix(), expected.header.acq_info.orientation.as_matrix()
    )
    assert actual.header.recon_matrix == expected.header.recon_matrix
    assert actual.header.encoding_fov == expected.header.encoding_fov
    assert actual.header.datetime == expected.header.datetime
    assert actual.header.protocol_name == expected.header.protocol_name


def test_reader_parity(raw_data, tmp_path) -> None:
    """Paths, HDF5 buffers, serialized streams and objects agree."""
    filename, header, acquisitions = raw_data
    trajectory = KTrajectoryIsmrmrd()
    overwrites = {'datetime': datetime.datetime(2020, 1, 2), 'protocol_name': 'overwritten'}
    expected = KData.from_file(filename, trajectory, header_overwrites=overwrites)
    assert_kdata_equal(KData.from_ismrmrd(header, acquisitions, trajectory, header_overwrites=overwrites), expected)
    precomputed = trajectory(
        [acq for acq in acquisitions if is_image_acquisition(acq)], expected.header.encoding_matrix
    )
    assert_kdata_equal(KData.from_ismrmrd(header, acquisitions, precomputed, header_overwrites=overwrites), expected)
    buffer = io.BytesIO(filename.read_bytes())
    assert_kdata_equal(KData.from_file(buffer, trajectory, header_overwrites=overwrites), expected)
    assert not buffer.closed
    stream = serialize_measurements([(header, acquisitions)])
    assert_kdata_equal(
        KData.from_file(stream, trajectory, header_overwrites=overwrites, file_format='ismrmrd-stream'), expected
    )
    assert not stream.closed
    stream_path = tmp_path / 'serialized.mrd'
    stream_path.write_bytes(stream.getvalue())
    assert detect_file_format(stream_path) == 'ismrmrd-stream'
    expected_noise = torch.stack(
        [torch.tensor(a.data) for a in acquisitions if a.isFlagSet(ismrmrd.ACQ_IS_NOISE_MEASUREMENT)]
    ).conj()
    for path in (filename, stream_path):
        torch.testing.assert_close(KNoise.from_file(path).data[:, :, 0, 0], expected_noise)
    assert_kdata_equal(KData.from_file(stream_path, trajectory, header_overwrites=overwrites), expected)


@pytest.mark.parametrize('index', [0, 1, -1])
def test_multiple_measurements(raw_data, index) -> None:
    """Both index directions select the right measurement without mixing headers."""
    _, header, acquisitions = raw_data
    measurements = []
    for i in range(3):
        selected = copy.deepcopy(acquisitions)
        for acq in selected:
            acq.data[:] = complex(i + 1, i + 2)
        measurements.append((header, selected))
    stream = serialize_measurements(measurements)
    result = KData.from_file(stream, DummyTrajectory(), dataset_idx=index, file_format='ismrmrd-stream')
    torch.testing.assert_close(result.data, torch.full_like(result.data, complex(index % 3 + 1, -(index % 3 + 2))))
    assert not stream.closed
    stream.seek(0)
    noise = KNoise.from_file(stream, dataset_idx=index, file_format='ismrmrd-stream')
    assert noise.data.shape[0] == KNoise.from_file(raw_data[0]).data.shape[0]
    torch.testing.assert_close(noise.data, torch.full_like(noise.data, complex(index % 3 + 1, -(index % 3 + 2))))
    assert not stream.closed


@pytest.mark.parametrize('calculator', [KTrajectoryCartesian(), KTrajectoryIsmrmrd()])
def test_save_calculated_trajectory(raw_data, tmp_path, calculator) -> None:
    """Save coordinates and acquisition metadata without changing the source header."""
    filename, _, _ = raw_data
    assert detect_file_format(filename) == 'ismrmrd-hdf5'
    original = KData.from_file(filename, calculator)
    source = original.header.trajectory
    path = tmp_path / 'saved'
    original.save_as_mr2(path)
    assert detect_file_format(path) == 'mr2'
    restored = KData.from_file(path)
    assert_kdata_equal(restored, original)
    assert restored.header.trajectory is None
    assert source is not None
    original.header.save_as_mr2(path)
    assert KHeader.from_file(path).trajectory is None
    assert original.header.trajectory is source


@pytest.mark.parametrize('index', [1, -1])
def test_custom_filter(raw_data, index) -> None:
    """Stream construction forwards a custom acquisition predicate."""
    _, header, acquisitions = raw_data
    image = next(acq for acq in acquisitions if is_image_acquisition(acq))
    calls = 0

    def criterion(acq):
        nonlocal calls
        calls += 1
        return is_image_acquisition(acq) and acq.idx.kspace_encode_step_1 == image.idx.kspace_encode_step_1

    result = KData.from_file(
        serialize_measurements([(header, acquisitions)] * 2),
        DummyTrajectory(),
        acquisition_filter_criterion=criterion,
        dataset_idx=index,
        file_format='ismrmrd-stream',
    )
    assert calls == len(acquisitions)
    torch.testing.assert_close(result.data.flatten(), torch.as_tensor(image.data).conj().flatten())
    assert result.header.acq_info.idx.k1.item() == image.idx.kspace_encode_step_1


@pytest.mark.parametrize('header_format', ['xml', 'bytes'])
def test_server_acquisitions(raw_data, header_format) -> None:
    """Server metadata and decoded acquisitions construct KData without a file round trip."""
    _, header, acquisitions = raw_data
    acquisitions = [acq for acq in acquisitions if is_image_acquisition(acq)]
    expected = KData.from_ismrmrd(header, acquisitions, KTrajectoryCartesian())
    metadata = header.toXML()
    if header_format == 'bytes':
        metadata = metadata.encode()

    result = KData.from_ismrmrd(metadata, iter(acquisitions), KTrajectoryCartesian(), acquisition_filter_criterion=None)
    assert_kdata_equal(result, expected)
    assert result.header.datetime is None


class ShortReads(io.BytesIO):
    """A blocking nonseekable input delivering at most three bytes per read."""

    def seek(self, *_args) -> int:
        """Reject seeking."""
        raise io.UnsupportedOperation('not seekable')

    def tell(self) -> int:
        """Reject position inspection."""
        raise io.UnsupportedOperation('not seekable')

    def read(self, size: int | None = -1) -> bytes:
        """Return at most three bytes per read."""
        return super().read(3 if size is None or size < 0 else min(size, 3))


def test_short_reads(raw_data) -> None:
    """Load a complete measurement from a chunked nonseekable transport."""
    _, header, acquisitions = raw_data
    data = serialize_measurements([(header, acquisitions)]).getvalue()
    stream = ShortReads(data)
    expected = KData.from_ismrmrd(header, acquisitions, DummyTrajectory())
    assert_kdata_equal(KData.from_file(stream, DummyTrajectory(), file_format='ismrmrd-stream'), expected)
    assert not stream.closed


def test_iter_acquisitions(raw_data) -> None:
    """Iteration preserves each readout and its acquisition counters."""
    _, header, acquisitions = raw_data
    imaging = [acq for acq in acquisitions if is_image_acquisition(acq)]
    stream = serialize_measurements([(header, imaging)])
    results = list(KData.iter_ismrmrd(stream, KTrajectoryCartesian()))
    assert len(results) == len(imaging)
    for result, acquisition in zip(results, imaging, strict=True):
        assert_kdata_equal(result, KData.from_ismrmrd(header, [acquisition], KTrajectoryCartesian()))
    assert not stream.closed
