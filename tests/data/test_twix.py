"""Siemens VB and VD measurements with known samples and counters."""

import io
import struct
from pathlib import Path

import numpy as np
import pytest
import torch
from mr2.data import KData, KNoise, detect_file_format, read_twix
from mr2.data.acq_filters import is_coil_calibration_acquisition, is_noise_acquisition
from mr2.data.traj_calculators import KTrajectoryCartesian

_PROTOCOL = b"""### ASCCONV BEGIN ###
sKSpace.lBaseResolution = 2
sKSpace.lPhaseEncodingLines = 2
sSliceArray.asSlice[0].dReadoutFOV = 200
sSliceArray.asSlice[0].dPhaseFOV = 180
sSliceArray.asSlice[0].dThickness = 4
sTXSPEC.asNucleusInfo[0].lFrequency = 123000000
sRXSPEC.alDwellTime[0] = 1000
alTE[0] = 1500
### ASCCONV END ###
"""


def make_scan(vb: bool, line: int, flags: int = 0, *, samples: int = 4, centers: tuple[int, int] = (1, 0)) -> bytes:
    """Create one two-coil readout with distinct channel values."""
    mdh = bytearray(128 if vb else 192)
    stride = (128 if vb else 32) + samples * 8
    struct.pack_into('<5I', mdh, 0, 2 * stride + (0 if vb else 192), 12, line, 400, 123)
    struct.pack_into('<Q3H', mdh, 20 if vb else 40, flags, samples, 2, line)
    struct.pack_into('<3H', mdh, 60 if vb else 80, 1, 1, samples // 2)
    struct.pack_into('<2H', mdh, 76 if vb else 96, *centers)
    struct.pack_into('<7f', mdh, 96 if vb else 100, 1, 2, 3, 1, 0, 0, 0)
    record = bytearray() if vb else mdh
    for channel in range(2):
        channel_header = mdh.copy() if vb else bytearray(32)
        struct.pack_into('<H', channel_header, 124 if vb else 24, channel)
        record.extend(channel_header)
        record.extend((np.arange(samples) + 10 * channel + 100 * line + 2j).astype('<c8').tobytes())
    return bytes(record)


def make_preamble(protocol: bytes = _PROTOCOL) -> bytes:
    """Build a measurement preamble containing a single MeasYaps buffer."""
    buffer = b'MeasYaps\0' + struct.pack('<I', len(protocol)) + protocol
    return struct.pack('<II', 8 + len(buffer), 1) + buffer


def make_measurement(vb: bool, line: int) -> bytes:
    """Build a noise readout followed by a combined imaging and calibration readout."""
    return make_preamble() + make_scan(vb, 0, 1 << 25) + make_scan(vb, line, (1 << 22) | (1 << 23))


def make_raid(*measurements: bytes) -> bytes:
    """Pack measurements into a VD file with a RAID entry for each measurement."""
    offset = 8 + len(measurements) * 152
    table = bytearray(struct.pack('<II', 0, len(measurements)))
    for measurement in measurements:
        table.extend(struct.pack('<IIQQ128x', 0, 0, offset, len(measurement)))
        offset += len(measurement)
    return bytes(table) + b''.join(measurements)


@pytest.mark.parametrize('vb', [True, False])
def test_twix(tmp_path: Path, vb: bool) -> None:
    """Check acquisition order and MR2 filtering, conjugation, cropping and timing."""
    path = tmp_path / 'scan.dat'
    path.write_bytes(
        make_measurement(True, 1) if vb else make_raid(make_measurement(False, 0), make_measurement(False, 1))
    )
    header, acquisitions = read_twix(path)
    assert detect_file_format(path) == 'twix'
    assert header.encoding[0].parallelImaging.calibrationMode.value == 'embedded'
    noise, image = acquisitions
    assert is_coil_calibration_acquisition(image)
    torch.testing.assert_close(KNoise.from_file(path).data.squeeze(), torch.tensor(noise.data).conj())
    assert is_noise_acquisition(noise)
    assert noise.sample_time_us == pytest.approx(1e6 / 4 / 130 if vb else 1920)
    assert image.idx.kspace_encode_step_1 == 1
    assert image.sample_time_us == 1
    assert image.position[:] == [1, 2, 3]
    assert header.encoding[0].encodedSpace.fieldOfView_mm.x == 400
    np.testing.assert_array_equal(image.data[1], np.arange(110, 114) + 2j)
    kdata = KData.from_file(path, KTrajectoryCartesian())
    assert kdata.data.shape == (1, 2, 1, 1, 2)
    torch.testing.assert_close(kdata.data.squeeze(), torch.tensor([[101 - 2j, 102 - 2j], [111 - 2j, 112 - 2j]]))
    assert kdata.header.te == pytest.approx([0.0015])
    assert kdata.header.acq_info.acquisition_time_stamp.item() == 1
    assert kdata.traj.ky.item() == 0
    with pytest.raises(IndexError):
        read_twix(path, measurement=2)
    if not vb:
        _, first = read_twix(path, measurement=0)
        assert list(first)[1].idx.kspace_encode_step_1 == 0


def test_twix_3d(tmp_path: Path) -> None:
    """Keep slab reconstruction size distinct from the number of encoded partitions."""
    protocol = _PROTOCOL.replace(
        b'### ASCCONV END',
        b'sKSpace.ucDimension = 0x4\nsKSpace.lPartitions = 6\nsKSpace.lImagesPerSlab = 4\n### ASCCONV END',
    )
    path = tmp_path / 'volume.dat'
    path.write_bytes(make_raid(make_preamble(protocol) + make_scan(False, 1)))
    header, _ = read_twix(path)
    encoding = header.encoding[0]
    assert encoding.reconSpace.matrixSize.z == 4
    assert encoding.encodedSpace.matrixSize.z == 6
    assert encoding.encodingLimits.kspace_encoding_step_2.maximum == 5


def test_truncated_twix(tmp_path: Path) -> None:
    """A truncated last channel must not silently produce a shorter scan."""
    path = tmp_path / 'scan.dat'
    path.write_bytes(make_measurement(True, 1)[:-1])
    with pytest.raises(ValueError, match='scan length'):
        read_twix(path)


def test_twix_noise_only(tmp_path: Path) -> None:
    """Keep noise scans, skipping synchronization packets and the end marker."""
    path = tmp_path / 'noise.dat'
    vb = False
    path.write_bytes(
        make_raid(make_preamble() + make_scan(vb, 0, 1 << 5) + make_scan(vb, 0, 1 << 25) + make_scan(vb, 0, 1))
    )
    _, acquisitions = read_twix(path)
    (noise,) = acquisitions
    assert is_noise_acquisition(noise)
    assert noise.sample_time_us == pytest.approx(1e6 / 4 / 130 if vb else 1920)


def test_twix_protocol(tmp_path: Path) -> None:
    """Use the declared echo count, Dicom strings, and distinct encoded and reconstructed grids."""
    from mr2.data.enums import PatientPosition, TrajectoryType

    protocol = _PROTOCOL.replace(
        b'### ASCCONV END',
        b"""lContrasts = 2
alTE[1] = 3200
alTE[2] = 9000
alTR[0] = 50000
alTI[0] = 7000
adFlipAngleDegree[0] = 30
sFastImaging.lTurboFactor = 4
sKSpace.ucTrajectory = 0x2
sFastImaging.lEchoSpacing = 0
tProtocolName = ""Protocol with spaces""
### ASCCONV END
tProtocolName = "outside block"
""",
    )
    dicom = b"""<ParamString."ManufacturersModelName"> { "Test scanner" }
<ParamString."tPatientName"> { "Example Person" }
<ParamString."tPatientPosition"> { "FFS" }
<ParamString."StudyDate"> { "20260304" }
<ParamString."StudyTime"> { "083011.125" }
"""
    meas = (
        b'<ParamLong."ucSequenceType">{ 0x8 } <ParamDouble."lEchoSpacing">{ 8.5e2 } '
        b'<ParamLong."iPEFTLength">{ 8 } <ParamLong."iNoOfFourierColumns">{ 6 }'
    )
    buffers = b''.join(
        name + b'\0' + struct.pack('<I', len(data)) + data
        for name, data in [(b'MeasYaps', protocol), (b'Dicom', dicom), (b'Meas', meas)]
    )
    path = tmp_path / 'protocol.dat'
    path.write_bytes(struct.pack('<II', 8 + len(buffers), 3) + buffers + make_scan(True, 1))
    header = KData.from_file(path, KTrajectoryCartesian()).header
    assert header.model == 'Test scanner'
    assert header.vendor == 'Siemens'
    assert header.measurement_id == '12'
    assert header.protocol_name == 'Protocol with spaces'
    assert header.patient_name == 'Example Person'
    assert header.patient_position == PatientPosition.FFS
    assert header.datetime is None
    assert header.te == pytest.approx([0.0015, 0.0032])
    assert header.ti == pytest.approx([0.007])
    assert header.tr == pytest.approx([0.05])
    assert header.fa == pytest.approx([np.pi / 6])
    assert header.echo_spacing == pytest.approx([0.00085])
    assert header.echo_train_length == 4
    assert header.sequence_type == 'TurboSpinEcho'
    assert header.trajectory_type == TrajectoryType.RADIAL
    raw_header, _ = read_twix(path)
    assert raw_header.encoding[0].encodingLimits.kspace_encoding_step_1.maximum == 1
    assert header.encoding_matrix.x == 6
    assert header.encoding_fov.x == pytest.approx(0.6)
    assert header.encoding_matrix.y == 8
    assert header.recon_matrix.y == 2


@pytest.mark.parametrize('vb', [True, False])
def test_twix_ice_parameters(tmp_path: Path, vb: bool) -> None:
    """Read ICE parameters and time since RF from the correct VB and VD offsets."""
    scan = bytearray(make_scan(vb, 1))
    struct.pack_into('<7H', scan, 80 if vb else 128, *range(1, 8))
    struct.pack_into('<I', scan, 72 if vb else 92, 1234)
    if not vb:
        struct.pack_into('<8H', scan, 144, *range(11, 19))
    measurement = make_preamble() + scan
    path = tmp_path / 'ice.dat'
    path.write_bytes(measurement if vb else make_raid(measurement))
    info = KData.from_file(path, KTrajectoryCartesian()).header.acq_info
    assert info.user.int0.item() == 1
    assert info.user.int6.item() == 7
    assert info.user.int7.item() == 1234
    assert info.user.float7.item() == (0 if vb else 18)
    assert info.physiology_time_stamps.timestamp0.item() == pytest.approx(123 * 0.0025)


@pytest.mark.parametrize('vb', [True, False])
def test_from_file_twix(tmp_path: Path, vb: bool) -> None:
    """Detect Twix without a filename suffix and select a measurement by dataset index."""
    path = tmp_path / 'measurement'
    path.write_bytes(
        make_measurement(True, 1) if vb else make_raid(make_measurement(False, 0), make_measurement(False, 1))
    )
    trajectory = KTrajectoryCartesian()
    expected = KData.from_ismrmrd(*read_twix(path), trajectory)
    automatic = KData.from_file(str(path), trajectory)
    torch.testing.assert_close(automatic.data, expected.data)
    torch.testing.assert_close(automatic.traj.as_tensor(), expected.traj.as_tensor())
    first = KData.from_file(path, trajectory, dataset_idx=0)
    assert first.header.acq_info.idx.k1.item() == (1 if vb else 0)
    with pytest.raises(ValueError, match='Twix input requires'):
        KData.from_file(path)


def test_twix_override(tmp_path: Path) -> None:
    """An explicit format bypasses the probe and preserves the caller's filter and overrides."""
    path = tmp_path / 'scan.dat'
    # Detection and explicit decoding both skip an unfamiliar first buffer.
    extra = b'x' * 32 + b'\0' + struct.pack('<I', 0)
    preamble = make_preamble()
    path.write_bytes(struct.pack('<II', len(preamble) + len(extra), 2) + extra + make_measurement(True, 1)[8:])
    assert KData.from_file(path, KTrajectoryCartesian()).header.vendor == 'Siemens'
    result = KData.from_file(
        path,
        KTrajectoryCartesian(),
        file_format='twix',
        header_overwrites={'protocol_name': 'test'},
        acquisition_filter_criterion=is_noise_acquisition,
    )
    assert result.header.protocol_name == 'test'
    assert result.header.acq_info.idx.k1.item() == 0


def test_missing_scan(tmp_path: Path) -> None:
    """Report a missing path before inferring the trajectory source."""
    with pytest.raises(FileNotFoundError):
        KData.from_file(tmp_path / 'missing.mr2')


def test_twix_calibration(tmp_path: Path) -> None:
    """Reference lines after the image use their own readout length and centers."""
    path = tmp_path / 'measurement'
    image = make_scan(False, 1)
    reference = make_scan(False, 0, 1 << 22, samples=6, centers=(0, 2))
    protocol = _PROTOCOL.replace(b'### ASCCONV END', b'sPat.lAccelFactPE = 2\n### ASCCONV END')
    mixed = make_preamble(protocol) + reference + make_scan(False, 1, 1 << 23)
    path.write_bytes(make_raid(make_preamble() + image, mixed, make_preamble() + image + reference))
    parallel = read_twix(path, measurement=1)[0].encoding[0].parallelImaging
    assert parallel.calibrationMode.value == 'other'
    assert parallel.accelerationFactor.kspace_encoding_step_1 == 2
    assert detect_file_format(path) == 'twix'
    assert read_twix(path, measurement=0)[0].encoding[0].parallelImaging is None
    header, _ = read_twix(path)
    assert header.encoding[0].parallelImaging.calibrationMode.value == 'separate'
    assert KData.from_file(path, KTrajectoryCartesian()).data.shape[-1] == 2
    calibration = KData.from_file(
        path, KTrajectoryCartesian(), acquisition_filter_criterion=is_coil_calibration_acquisition
    )
    assert calibration.header.encoding_matrix.x == 4
    torch.testing.assert_close(calibration.data[0, 0].flatten(), torch.arange(1, 5) - 2j)
    torch.testing.assert_close(calibration.traj.kx.flatten(), torch.arange(-2, 2, dtype=torch.float32))
    assert calibration.traj.ky.item() == 0
    assert calibration.traj.kz.item() == -2
    with pytest.raises(ValueError, match='No noise'):
        KNoise.from_file(path)


def test_twix_noise_measurement(tmp_path: Path) -> None:
    """Select only the requested RAID entry and keep all noise samples."""
    path = tmp_path / 'measurement'
    path.write_bytes(make_raid(*(make_preamble() + make_scan(False, line, 1 << 25) for line in (1, 2))))
    for idx, line in ((0, 1), (-1, 2)):
        noise = KNoise.from_file(path, dataset_idx=idx)
        assert noise.data.shape == (1, 2, 1, 1, 4)
        torch.testing.assert_close(noise.data[0, 1].flatten(), torch.arange(10, 14) + 100 * line - 2j)


def test_twix_payload_filter(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Probing calibration reads no channel blocks and noise skips imaging blocks."""
    path = tmp_path / 'measurement'
    data = make_raid(make_measurement(False, 1))
    path.write_bytes(data)
    blocks = []

    class Measurement(io.BytesIO):
        def readinto(self, buffer):
            blocks.append(self.tell())
            return super().readinto(buffer)

    monkeypatch.setattr(Path, 'open', lambda *_: Measurement(data))
    header, _ = read_twix(path)
    assert header.encoding[0].parallelImaging is not None
    assert not blocks
    KNoise.from_file(path, file_format='twix')
    assert len(blocks) == 1
