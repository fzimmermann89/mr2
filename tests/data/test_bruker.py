"""ParaVision scans with explicit encoding order and padded blocks."""

from pathlib import Path

import ismrmrd
import numpy as np
import pytest
import torch
from mr2.data import KData, KTrajectory, SpatialDimension, detect_file_format, read_bruker
from mr2.data.traj_calculators import KTrajectoryCartesian, KTrajectoryEmbedded, KTrajectoryIsmrmrd, KTrajectoryPulseq

from tests.data import PulseqRadialTestSeq


@pytest.fixture
def scan(tmp_path: Path) -> Path:
    """Two lines of an accelerated four-line scan with two receivers."""
    (tmp_path / 'acqp').write_text("""##$ACQ_dim=2
##$ACQ_size=( 2 )
4 2
##$NI=1
##$NR=1
##$ACQ_phase_factor=1
##$NSLICES=1
##$ACQ_n_echo_images=1
##$ACQ_obj_order=( 1 )
0
##$ACQ_grad_matrix=( 1, 3, 3 )
1 @3*(0) 1 @3*(0) 1
##$ACQ_slice_offset=3
##$ACQ_read_offset=0
##$ACQ_phase1_offset=0
##$BF1=400
##$GO_block_size=Standard_KBlock_Format
##$BYTORDA=big
##$GO_raw_data_format=GO_16BIT_SGN_INT
""")
    (tmp_path / 'method').write_text("""##$PVM_Matrix=( 2 )
2 4
##$PVM_AntiAlias=( 2 )
1 1
##$PVM_Fov=( 2 )
20 40
##$PVM_SliceThick=1
##$PVM_EncNReceivers=2
##$PVM_DigDw=0.02
##$PVM_EncSteps1=( 2 )
1
$$ phase encoding order
-1
##END=
""")
    blocks = np.zeros((2, 512), dtype='>i2')
    blocks[:, :8] = np.arange(16).reshape(2, 8)
    blocks.tofile(tmp_path / 'fid')
    return tmp_path


def test_bruker(scan: Path) -> None:
    """Keep data in file order until MR2 sorts it using the phase counters."""
    header, acquisitions = read_bruker(scan / 'fid')
    assert header.encoding[0].encodingLimits.kspace_encoding_step_1.maximum == 3
    first, second = acquisitions
    assert first.sample_time_us == 20
    assert first.position[:] == [0, 0, 3]
    assert first.idx.kspace_encode_step_1 == 3
    assert second.idx.kspace_encode_step_1 == 1
    kdata = KData.from_file(scan, KTrajectoryCartesian())
    assert kdata.header.encoding_matrix.y == 4
    assert kdata.header.recon_fov.y == pytest.approx(0.04)
    assert kdata.data.shape == (1, 2, 1, 2, 2)
    torch.testing.assert_close(kdata.data[0, 1, 0], torch.tensor([[12 + 13j, 14 + 15j], [4 + 5j, 6 + 7j]]))
    torch.testing.assert_close(kdata.traj.ky.flatten(), torch.tensor([-1.0, 1.0]))


def test_bruker_timestamp_warning(scan: Path) -> None:
    """Warn about unknown time units when a converted file supplies physiology timestamps."""
    header, acquisitions = read_bruker(scan)
    first, second = acquisitions
    second.physiology_time_stamp[2] = 400
    with pytest.warns(UserWarning, match='Unknown vendor bruker'):
        data = KData.from_ismrmrd(header, [first, second], KTrajectoryCartesian())
    assert data.header.acq_info.physiology_time_stamps.timestamp2.max().item() == 1


def test_bruker_trajectory(scan: Path) -> None:
    """Read stored coordinates in spoke, sample and dimension order."""
    (scan / 'fid').rename(scan / 'rawdata.job0')
    coords = np.array([[[0, 0], [1, 0]], [[0, 0], [0, 2]]], dtype='>f8')
    coords.tofile(scan / 'traj')
    kdata = KData.from_file(scan)
    torch.testing.assert_close(kdata.traj.kx.squeeze(), torch.tensor([[0.0, 1.0], [0.0, 0.0]]))
    torch.testing.assert_close(kdata.traj.ky.squeeze(), torch.tensor([[0.0, 0.0], [0.0, 2.0]]))


def test_bruker_spoke_filter(scan: Path) -> None:
    """Selecting a spoke preserves the normalization of the complete trajectory."""
    coords = np.array([[[0, 0], [1, 1]], [[0, 0], [2, 2]]], dtype='>f8')
    coords.tofile(scan / 'traj')
    header, acquisitions = read_bruker(scan)
    assert header.encoding[0].encodingLimits.kspace_encoding_step_1.maximum == 1
    np.testing.assert_array_equal(next(acquisitions).traj, coords[0])
    subset = KData.from_file(scan, acquisition_filter_criterion=lambda acq: acq.scan_counter == 0)
    torch.testing.assert_close(subset.traj.kx.flatten(), torch.tensor([0.0, 0.5]))
    torch.testing.assert_close(subset.traj.ky.flatten(), torch.tensor([0.0, 1.0]))
    assert isinstance(subset.header.trajectory, KTrajectoryIsmrmrd)
    assert subset.header.trajectory.normalize
    assert KTrajectoryIsmrmrd is KTrajectoryEmbedded
    raw = KData.from_file(scan, KTrajectoryEmbedded())
    torch.testing.assert_close(raw.traj.kx.squeeze(), torch.tensor([[0.0, 1.0], [0.0, 2.0]]))
    scaled = KData.from_file(
        scan,
        KTrajectoryIsmrmrd(normalize=True),
        header_overwrites={'encoding_matrix': SpatialDimension(z=1, y=8, x=12)},
        acquisition_filter_criterion=lambda acq: acq.scan_counter == 0,
    )
    torch.testing.assert_close(scaled.traj.kx.flatten(), torch.tensor([0.0, 3.0]))
    torch.testing.assert_close(scaled.traj.ky.flatten(), torch.tensor([0.0, 2.0]))


def test_bruker_missing_trajectory(scan: Path) -> None:
    """Suggest a trajectory calculator for scans without stored coordinates."""
    with pytest.raises(ValueError, match=r'Bruker traj.*KTrajectoryCartesian'):
        KData.from_file(scan)


@pytest.fixture
def spiral(scan: Path) -> Path:
    """Align packed coordinates to each FID and keep pre- and post-samples in the raw data."""
    acqp = scan / 'acqp'
    acqp.write_text(acqp.read_text().replace('4 2', '8 2'))
    with (scan / 'method').open('a') as method:
        method.write("""##$PVM_SpiralSize=2
##$PVM_TrajKx=( 8 )
-1 0 0.1 1 -1 0 0 1
##$PVM_TrajKy=( 8 )
-1 0 0 1 -1 0 0.1 1
""")
    coords = np.array([[0, 0], [1, 0], [0, 0], [0, 1]], dtype='>f8')
    np.pad(coords, ((0, 4), (0, 0))).astype('>f8').tofile(scan / 'traj')
    return scan


def test_bruker_spiral_window(spiral: Path) -> None:
    """Align the packed coordinates with each raw FID."""
    _, acquisitions = read_bruker(spiral)
    for acq, expected in zip(acquisitions, ([[0, 0], [1, 0]], [[0, 0], [0, 1]]), strict=True):
        assert (acq.discard_pre, acq.discard_post, acq.center_sample) == (1, 1, 1)
        np.testing.assert_array_equal(acq.traj[1:3], expected)
    kdata = KData.from_file(spiral)
    assert kdata.data.shape[-2:] == (2, 2)
    torch.testing.assert_close(kdata.data[0, 0, 0, 0], torch.tensor([2 + 3j, 4 + 5j]))
    torch.testing.assert_close(kdata.traj.ky.squeeze(), torch.tensor([[0.0, 0.0], [0.0, 2.0]]))


def test_bruker_spiral_override(spiral: Path) -> None:
    """A replacement describes the retained samples. Full ADC coordinates require an explicit bypass."""
    full = torch.arange(8, dtype=torch.float32).reshape(2, 1, 1, 1, 4)
    zeros = torch.zeros(1, 1, 1, 1, 1)
    cropped = KTrajectory(kz=zeros, ky=zeros, kx=full[..., 1:3])
    seen = []

    def keep(acq):
        seen.append((acq.discard_pre, acq.discard_post, acq.center_sample))
        return True

    data = KData.from_file(spiral, cropped, acquisition_filter_criterion=keep)
    assert seen == [(1, 1, 1), (1, 1, 1)]
    torch.testing.assert_close(data.data, KData.from_file(spiral).data)
    torch.testing.assert_close(data.traj.kx.squeeze(), full[..., 1:3].squeeze())
    external = KTrajectory(kz=zeros, ky=zeros, kx=full)
    with pytest.raises(ValueError, match='Trajectory shape'):
        KData.from_file(spiral, external)
    raw = KData.from_ismrmrd(*read_bruker(spiral, use_trajectory=False), external)
    torch.testing.assert_close(raw.traj.kx.squeeze(), full.squeeze())
    torch.testing.assert_close(raw.data[..., 1:3], data.data)
    (spiral / 'traj').unlink()
    torch.testing.assert_close(KData.from_file(spiral, external).data, raw.data)


def test_bruker_spiral_pulseq(spiral: Path) -> None:
    """Pulseq ADC counts must match the selected readout window."""
    path = spiral / 'test.seq'
    PulseqRadialTestSeq(str(path), n_k0=2, n_spokes=2)
    torch.testing.assert_close(KData.from_file(spiral, KTrajectoryPulseq(path)).data, KData.from_file(spiral).data)
    PulseqRadialTestSeq(str(path), n_k0=4, n_spokes=2)
    with pytest.raises(ValueError, match='Pulseq ADC sample count'):
        KData.from_file(spiral, KTrajectoryPulseq(path))


def test_bruker_ambiguous_window(spiral: Path) -> None:
    """Two matching ADC windows cannot identify the imaging samples."""
    method = spiral / 'method'
    method.write_text(
        method.read_text()
        .replace('-1 0 0.1 1 -1 0 0 1', '0 0.1 0 0.1 0 0 0 0')
        .replace('-1 0 0 1 -1 0 0.1 1', '0 0 0 0 0 0.1 0 0.1')
    )
    with pytest.raises(ValueError, match='Ambiguous'):
        KData.from_file(spiral)


def test_bruker_paired_zte(scan: Path) -> None:
    """A reconstruction trajectory with zero-padded projections cannot describe every FID."""
    with (scan / 'method').open('a') as method:
        method.write('##$Method=<Bruker:ZTE>\n')
    np.array([[0, 0], [1, 0], [0, 0], [0, 0]], dtype='>f8').tofile(scan / 'traj')
    _, acquisitions = read_bruker(scan)
    assert all(not acq.traj.size for acq in acquisitions)
    with pytest.raises(ValueError, match='Paired Bruker ZTE'):
        KData.from_file(scan)


def test_bruker_external_trajectory(scan: Path) -> None:
    """Invalid sidecars do not prevent explicit Cartesian reconstruction."""
    (scan / 'traj').write_bytes(b'invalid')
    with pytest.warns(UserWarning, match='Ignoring invalid Bruker traj'):
        kdata = KData.from_file(scan, KTrajectoryCartesian())
    assert kdata.header.acq_info.idx.k1.flatten().tolist() == [1, 3]
    torch.testing.assert_close(kdata.traj.ky.flatten(), torch.tensor([-1.0, 1.0]))


def test_bruker_external_zte(scan: Path) -> None:
    """An external trajectory uses all FIDs even without a phase encoding table."""
    method = scan / 'method'
    method.write_text(method.read_text().partition('##$PVM_EncSteps1')[0] + '##$Method=<Bruker:ZTE>\n')
    (scan / 'traj').write_bytes(b'invalid')
    coords = torch.arange(4, dtype=torch.float32).reshape(2, 1, 1, 1, 2)
    zeros = torch.zeros_like(coords)
    data = KData.from_file(scan, KTrajectory(kz=zeros, ky=zeros, kx=coords))
    torch.testing.assert_close(data.traj.kx.flatten(), coords.flatten())
    assert data.header.acq_info.idx.k1.flatten().tolist() == [0, 1]


def test_bruker_invalid_length(scan: Path) -> None:
    """Reject partial blocks."""
    (scan / 'fid').write_bytes(b'')
    with pytest.raises(ValueError, match='file size'):
        read_bruker(scan)


def test_bruker_echo_train(scan: Path) -> None:
    """A two-echo train stays with one slice before advancing in object order."""
    acqp = scan / 'acqp'
    text = acqp.read_text().replace('NI=1', 'NI=2').replace('NSLICES=1', 'NSLICES=2')
    text = text.replace('ACQ_phase_factor=1', 'ACQ_phase_factor=2')
    text = text.replace('ACQ_obj_order=( 1 )\n0', 'ACQ_obj_order=( 2 )\n1 0')
    acqp.write_text(text.replace('Standard_KBlock_Format', 'continuous'))
    np.arange(32, dtype='>i2').tofile(scan / 'fid')
    _, acquisitions = read_bruker(scan)
    assert [(a.idx.slice, a.idx.kspace_encode_step_1) for a in acquisitions] == [(1, 3), (1, 1), (0, 3), (0, 1)]
    kdata = KData.from_file(scan, KTrajectoryCartesian())
    assert kdata.data[:, 0, 0, :, 0].real.tolist() == [[24, 16], [8, 0]]


def test_bruker_multi_echo_geometry(scan: Path) -> None:
    """Combine per-object orientations with shared read offsets and per-slice positions."""
    acqp = scan / 'acqp'
    text = acqp.read_text().replace('NI=1', 'NI=4').replace('NSLICES=1', 'NSLICES=2')
    text = text.replace('ACQ_n_echo_images=1', 'ACQ_n_echo_images=2')
    text = text.replace('ACQ_obj_order=( 1 )\n0', 'ACQ_obj_order=( 4 )\n2 3 0 1')
    text = text.replace('ACQ_slice_offset=3', 'ACQ_slice_offset=( 2 )\n3 5')
    text = text.replace('ACQ_grad_matrix=( 1, 3, 3 )', 'ACQ_grad_matrix=( 4, 3, 3 )')
    identity = '1 @3*(0) 1 @3*(0) 1'
    flipped = '-1 @3*(0) -1 @3*(0) 1'
    acqp.write_text(text.replace(identity, ' '.join([identity, flipped] * 2)))
    raw = scan / 'fid'
    raw.write_bytes(raw.read_bytes() * 4)
    _, acquisitions = read_bruker(scan)
    assert [(a.position[2], a.read_dir[0]) for a in acquisitions] == [(5, 1), (5, -1), (3, 1), (3, -1)] * 2


def test_bruker_epi_rejected(scan: Path) -> None:
    """Do not decode a segmented EPI shot as a single line."""
    method = scan / 'method'
    method.write_text('##$PVM_EpiNShots=2\n' + method.read_text())
    with pytest.raises(ValueError, match='EPI'):
        read_bruker(scan)


def test_bruker_filter(scan: Path) -> None:
    """A custom predicate sees each complete acquisition once, before sorting."""
    seen = []

    def keep_second(acq: ismrmrd.Acquisition) -> bool:
        """Select by sample value and remember the raw phase encoding order."""
        seen.append(acq.idx.kspace_encode_step_1)
        return bool(acq.data[0, 0].real > 0)

    kdata = KData.from_file(scan, KTrajectoryCartesian(), acquisition_filter_criterion=keep_second)
    assert seen == [3, 1]
    assert kdata.data.shape == (1, 2, 1, 1, 2)
    assert kdata.data[0, 0, 0, 0, 0].item() == 8 + 9j
    assert kdata.header.acq_info.idx.k1.item() == 1
    assert kdata.traj.ky.item() == -1


@pytest.mark.parametrize('raw_name', ['fid', 'rawdata.job0'])
def test_from_file_bruker(scan: Path, raw_name: str) -> None:
    """Detect a Bruker scan by its directory or by the raw file and its sidecars."""
    raw = scan / raw_name
    if raw_name != 'fid':
        (scan / 'fid').rename(raw)
    trajectory = KTrajectoryCartesian()
    expected = KData.from_ismrmrd(*read_bruker(scan), trajectory)
    for path in (scan, raw):
        assert detect_file_format(path) == 'bruker'
        result = KData.from_file(path, trajectory)
        torch.testing.assert_close(result.data, expected.data)
        torch.testing.assert_close(result.traj.as_tensor(), expected.traj.as_tensor())
    with pytest.raises(IndexError, match='single dataset'):
        KData.from_file(scan, trajectory, dataset_idx=1)


def test_bruker_override(scan: Path) -> None:
    """Load a renamed raw file using the explicit format."""
    raw = (scan / 'fid').rename(scan / 'custom.bin')
    result = KData.from_file(
        raw,
        KTrajectoryCartesian(),
        file_format='bruker',
        dataset_idx=0,
        header_overwrites={'protocol_name': 'test'},
        acquisition_filter_criterion=lambda acq: acq.idx.kspace_encode_step_1 == 3,
    )
    assert result.header.protocol_name == 'test'
    assert result.header.acq_info.idx.k1.item() == 3


def test_incomplete_bruker_directory(scan: Path) -> None:
    """A directory needs both ParaVision parameter files for automatic detection."""
    (scan / 'method').rename(scan / 'other')
    with pytest.raises(ValueError, match='Bruker scan directory'):
        KData.from_file(scan, KTrajectoryCartesian())
