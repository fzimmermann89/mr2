"""Siemens VB and VD Twix measurements."""

import re
import struct
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import BinaryIO, NamedTuple

import ismrmrd
import numpy as np
from ismrmrd import xsd
from scipy.spatial.transform import Rotation

from mr2.data.acq_filters import FLAG_FILTERS, is_image_acquisition
from mr2.data.ismrmrd_header import make_header

__all__ = ['read_twix']

_PROTOCOL_BUFFERS = (b'Config', b'Dicom', b'Meas', b'MeasYaps', b'Phoenix')

# Bits in the Siemens measurement data header (MDH) evaluation mask.
_PATREFSCAN = 1 << 22
_PATREFANDIMASCAN = 1 << 23
_NOISEADJSCAN = 1 << 25
_FLAGS = (
    (1, ismrmrd.ACQ_IS_RTFEEDBACK_DATA),
    (1, ismrmrd.ACQ_IS_NAVIGATION_DATA),
    (2, ismrmrd.ACQ_IS_HPFEEDBACK_DATA),
    (10, ismrmrd.ACQ_IS_SURFACECOILCORRECTIONSCAN_DATA),
    (11, ismrmrd.ACQ_LAST_IN_REPETITION),
    (11, ismrmrd.ACQ_LAST_IN_MEASUREMENT),
    (14, ismrmrd.ACQ_IS_PHASE_STABILIZATION_REFERENCE),
    (15, ismrmrd.ACQ_IS_PHASE_STABILIZATION),
    (21, ismrmrd.ACQ_IS_PHASECORR_DATA),
    (23, ismrmrd.ACQ_IS_PARALLEL_CALIBRATION_AND_IMAGING),
    (24, ismrmrd.ACQ_IS_REVERSE),
    (25, ismrmrd.ACQ_IS_NOISE_MEASUREMENT),
    (28, ismrmrd.ACQ_FIRST_IN_SLICE),
    (29, ismrmrd.ACQ_LAST_IN_SLICE),
    (46, ismrmrd.ACQ_LAST_IN_MEASUREMENT),
    (51, ismrmrd.ACQ_IS_DUMMYSCAN_DATA),
)


class TwixLayout(NamedTuple):
    """Sizes and byte offsets for Siemens measurement and channel headers."""

    scan_header: int
    channel_header: int
    mask: int
    ice: int
    position: int


# VB stores the measurement header in each channel. VD has a separate scan header.
_VB = TwixLayout(scan_header=0, channel_header=128, mask=20, ice=80, position=96)
_VD = TwixLayout(scan_header=192, channel_header=32, mask=40, ice=128, position=100)


# Only read scalar XProtocol fields needed in addition to the ASCCONV block.
_XPROTOCOL = re.compile(
    r'<Param(?:String|Long|Double)\."(ManufacturersModelName|SoftwareVersions|tPatientName|tPatientPosition|'
    r'tProtocolName|iNoOfFourierColumns|iPEFTLength|i3DFTLength|ImageColumns|ImageLines|'
    r'flReadoutOSFactor|PhaseOversampling|lEchoSpacing|ucSequenceType)">\s*\{\s*(?:<Precision>\s+\d+\s+)?("[^"]*"|[^\s{}]+)\s*\}'
)
_ASCCONV = re.compile(r'^[ \t]*([\w.\[\]]+)[ \t]*=[ \t]*("[^\r\n]*"|\S+)', re.MULTILINE)
_SEQUENCE_TYPES = {1: 'Flash', 2: 'SSFP', 4: 'EPI', 8: 'TurboSpinEcho', 16: 'ChemicalShiftImaging', 32: 'FID'}
_TRAJECTORIES = {1: xsd.trajectoryType.CARTESIAN, 2: xsd.trajectoryType.RADIAL, 4: xsd.trajectoryType.SPIRAL}


def parse_protocol(buffers: dict[str, str]) -> dict[str, str]:
    """Read ASCCONV assignments and selected XProtocol scalars.

    Parameters
    ----------
    buffers
        Decoded measurement buffers keyed by Siemens buffer name. MeasYaps takes
        precedence for ASCCONV assignments and Dicom for scanner strings.

    Returns
    -------
        Protocol parameters as strings, with array indices retained in the keys.
    """
    params = {}
    for name in ('Meas', 'Phoenix', 'MeasYaps'):
        text = buffers.get(name, '')
        _, marker, block = text.partition('### ASCCONV BEGIN')
        assignments = block.partition('### ASCCONV END')[0] if marker else text
        for key, value in _ASCCONV.findall(assignments):
            params[key] = value.strip('"')
    for name in ('Meas', 'Config', 'Dicom'):
        for key, value in _XPROTOCOL.findall(buffers.get(name, '')):
            if value.strip('"'):
                params[key] = value.strip('"')
    return params


def sequence_parameters(params: dict[str, str]) -> xsd.sequenceParametersType:
    """Convert Siemens sequence parameters to ISMRMRD units.

    Parameters
    ----------
    params
        Protocol fields from `parse_protocol`. Only the first ``lContrasts`` echo times
        describe the acquisition. Later entries can contain scanner defaults.

    Returns
    -------
        Sequence parameters with times in ms and flip angles in degrees.
    """

    def values(key: str, count: int | None = None) -> list[float]:
        """Collect positive array entries in index order, optionally limiting the number of indices."""
        pattern = re.compile(rf'{key}\[(\d+)\]')
        entries = {int(m[1]): float(v) for field, v in params.items() if (m := pattern.fullmatch(field))}
        return [v for i, v in sorted(entries.items()) if v > 0 and (count is None or i < count)]

    spacing = float(params.get('sFastImaging.lEchoSpacing', 0)) or float(params.get('lEchoSpacing', 0))
    return xsd.sequenceParametersType(
        TR=[tr / 1000 for tr in values('alTR')],
        TE=[te / 1000 for te in values('alTE', int(params.get('lContrasts', '1')))],
        TI=[ti / 1000 for ti in values('alTI')],
        flipAngle_deg=values('adFlipAngleDegree'),
        echo_spacing=[spacing / 1000] if spacing > 0 else [],
        sequence_type=_SEQUENCE_TYPES.get(int(params.get('ucSequenceType', '0'), 0)),
    )


def twix_header(params: dict[str, str], image: ismrmrd.AcquisitionHeader) -> xsd.ismrmrdHeader:
    """Build the ISMRMRD header for one Twix measurement.

    Parameters
    ----------
    params
        Siemens protocol fields from `parse_protocol`.
    image
        Representative imaging readout providing the sample count, coil count,
        measurement identifier and encoding centers.

    Returns
    -------
        Header describing the scanner protocol. A custom Pulseq sequence may
        require different reconstruction dimensions or a different trajectory type.
    """
    try:
        base = int(params['sKSpace.lBaseResolution'])
        lines = int(params['sKSpace.lPhaseEncodingLines'])
        fov = tuple(float(params[f'sSliceArray.asSlice[0].d{key}']) for key in ('ReadoutFOV', 'PhaseFOV', 'Thickness'))
        frequency = int(params['sTXSPEC.asNucleusInfo[0].lFrequency'])
    except KeyError as exc:
        raise ValueError(f'Missing Twix protocol parameter {exc}.') from exc
    if base <= 0:
        raise ValueError('Twix base resolution must be positive.')
    partitions = encoded_z = recon_z = 1
    slice_os = 1.0
    if int(params.get('sKSpace.ucDimension', '2'), 0) == 4:
        partitions = int(params.get('sKSpace.lPartitions', '1'))
        encoded_z = int(params.get('i3DFTLength', partitions))
        recon_z = int(params.get('sKSpace.lImagesPerSlab', partitions))
        slice_os += float(params.get('sKSpace.dSliceOversamplingForDialog', '0'))
    samples = int(params.get('iNoOfFourierColumns', image.number_of_samples))
    readout_os = float(params.get('flReadoutOSFactor', samples / base))
    phase_os = 1 + float(params.get('PhaseOversampling', params.get('sKSpace.dPhaseOversamplingForDialog', '0')))
    header = make_header(
        system=xsd.acquisitionSystemInformationType(
            systemVendor='Siemens',
            systemModel=params.get('ManufacturersModelName'),
            receiverChannels=image.active_channels,
        ),
        frequency_hz=frequency,
        matrix=(int(params.get('ImageColumns', base)), int(params.get('ImageLines', lines)), recon_z),
        fov_mm=fov,
        encoding_matrix=(samples, int(params.get('iPEFTLength', lines)), encoded_z),
        encoding_fov_mm=(fov[0] * readout_os, fov[1] * phase_os, fov[2] * slice_os),
        encoding_counts=(lines, partitions),
        centers=(image.idx.user[5], image.idx.user[6]),
    )
    header.subjectInformation = xsd.subjectInformationType(patientName=params.get('tPatientName'))
    header.measurementInformation = xsd.measurementInformationType(
        patientPosition=xsd.patientPositionType.__members__.get(
            params.get('tPatientPosition', ''), xsd.patientPositionType.HFS
        ),
        measurementID=str(image.measurement_uid),
        protocolName=params.get('tProtocolName'),
    )
    header.sequenceParameters = sequence_parameters(params)
    encoding = header.encoding[0]
    encoding.echoTrainLength = max(
        1, int(params.get('sFastImaging.lTurboFactor', '1')), int(params.get('sFastImaging.lEPIFactor', '1'))
    )
    encoding.trajectory = _TRAJECTORIES.get(int(params.get('sKSpace.ucTrajectory', '0'), 0), xsd.trajectoryType.OTHER)
    return header


def read_exact(file: BinaryIO, size: int) -> bytes:
    """Read exactly ``size`` bytes or raise `ValueError` on a truncated measurement."""
    data = file.read(size)
    if len(data) != size:
        raise ValueError('Truncated Twix measurement.')
    return data


def measurement_bounds(file: BinaryIO, index: int) -> tuple[TwixLayout, int, int, int]:
    """Locate a VB measurement or a VD RAID entry and seek to its first protocol buffer.

    Parameters
    ----------
    file
        Seekable Twix file opened in binary mode.
    index
        Zero-based measurement index. Negative values count from the end.

    Returns
    -------
        The header layout, the scan start and exclusive end offsets in bytes,
        and the number of protocol buffers.
    """
    end = file.seek(0, 2)
    file.seek(0)
    length, count = struct.unpack('<II', read_exact(file, 8))
    layout = _VB if length else _VD
    start = 0
    if layout is _VB:
        if index not in (0, -1):
            raise IndexError('VB Twix files contain a single measurement.')
    else:
        if not 1 <= count <= 64 or not -count <= index < count:
            raise IndexError(f'Invalid Twix measurement {index} for {count} RAID entries.')
        file.seek(8 + (index % count) * 152 + 8)
        start, size = struct.unpack('<QQ', read_exact(file, 16))
        if start + size > end or size < 8:
            raise ValueError('Invalid Twix RAID entry.')
        end = start + size
        file.seek(start)
        length, count = struct.unpack('<II', read_exact(file, 8))
    if length < 8 or start + length > end:
        raise ValueError('Invalid Twix protocol length.')
    return layout, start + length, end, count


def protocol_buffers(file: BinaryIO, end: int, count: int) -> Iterator[tuple[str, int, int]]:
    """Yield the name, data offset and length of each recognized protocol buffer."""
    offset = file.tell()
    for _ in range(count):
        file.seek(offset)
        name, separator, _ = file.read(min(33, end - offset)).partition(b'\0')
        if not separator or offset + len(name) + 5 > end:
            raise ValueError('Invalid Twix protocol buffer name.')
        file.seek(offset + len(name) + 1)
        (size,) = struct.unpack('<I', read_exact(file, 4))
        start = file.tell()
        offset = start + size
        if offset > end:
            raise ValueError('Invalid Twix protocol buffer size.')
        if name in _PROTOCOL_BUFFERS:
            yield name.decode('ascii'), start, size


def is_twix_file(path: Path) -> bool:
    """Check for a recognized protocol buffer without reading its payload."""
    if not path.is_file():
        return False
    with path.open('rb') as file:
        try:
            _, offset, _, count = measurement_bounds(file, 0)
            return next(protocol_buffers(file, offset, count), None) is not None
        except (ValueError, IndexError):
            return False


def acquisition_header(
    mdh: bytes, layout: TwixLayout, mask: int, samples: int, channels: int, dwell_us: float
) -> ismrmrd.AcquisitionHeader:
    """Read the fields needed for scan selection and the measurement header."""
    mask_offset = layout.mask
    uid, counter, timestamp, pmu = struct.unpack_from('<4I', mdh, 4)
    acq = ismrmrd.AcquisitionHeader(
        version=1,
        measurement_uid=uid,
        scan_counter=counter,
        acquisition_time_stamp=timestamp,
        number_of_samples=samples,
        active_channels=channels,
        available_channels=channels,
        sample_time_us=dwell_us,
    )
    acq.physiology_time_stamp[0] = pmu
    for bit, flag in _FLAGS:
        if mask & (1 << bit):
            acq.setFlag(flag)
    if mask & _PATREFSCAN and not mask & _PATREFANDIMASCAN:
        acq.setFlag(ismrmrd.ACQ_IS_PARALLEL_CALIBRATION)
    acq.idx.user[5:7] = struct.unpack_from('<HH', mdh, mask_offset + 56)
    return acq


def fill_geometry_and_counters(acq: ismrmrd.AcquisitionHeader, mdh: bytes, layout: TwixLayout) -> None:
    """Decode counters and geometry only for selected scans."""
    mask_offset = layout.mask
    idx = acq.idx
    (
        idx.kspace_encode_step_1,
        idx.average,
        idx.slice,
        idx.kspace_encode_step_2,
        idx.contrast,
        idx.phase,
        idx.repetition,
        idx.set,
        idx.segment,
        *user,
    ) = struct.unpack_from('<14H', mdh, mask_offset + 12)
    idx.user[:5] = user
    acq.discard_pre, acq.discard_post, acq.center_sample = struct.unpack_from('<3H', mdh, mask_offset + 40)
    if acq.discard_pre + acq.discard_post >= acq.number_of_samples:
        raise ValueError('Twix discard counts leave no samples.')
    # Follow the Siemens converter's mapping of ICE parameters and time since RF.
    acq.user_int[:7] = struct.unpack_from('<7H', mdh, layout.ice)
    acq.user_int[7] = struct.unpack_from('<I', mdh, mask_offset + 52)[0]
    if layout is _VD:
        acq.user_float[:] = struct.unpack_from('<8H', mdh, 144)
    x, y, z, w, qx, qy, qz = struct.unpack_from('<7f', mdh, layout.position)
    acq.position[:] = x, y, z
    # Siemens stores (w, x, y, z) with phase, read and slice as matrix columns.
    quaternion = (qx, qy, qz, w)
    rotation = Rotation.from_quat(quaternion).as_matrix() if any(quaternion) else np.eye(3)
    acq.phase_dir[:], acq.read_dir[:], acq.slice_dir[:] = rotation.T
    acq.patient_table_position[:] = (
        (0, 0, struct.unpack_from('<H', mdh, 126)[0]) if layout is _VB else struct.unpack_from('<3i', mdh, 24)
    )


def noise_dwell_us(params: dict[str, str], samples: int, layout: TwixLayout) -> float:
    """Return the noise dwell time in microseconds using the Siemens converter conventions."""
    protocol = params.get('tProtocolName')
    if 'syngo MR XA' in params.get('SoftwareVersions', '') or protocol == 'AdjCoilSens':
        return 5.0
    if protocol == 'AdjQuietCoilSens':
        return 4.0
    return 1e6 / samples / 130 if layout is _VB else int(76800 / samples) / 10


def iter_mdhs(file: BinaryIO, offset: int, end: int, layout: TwixLayout) -> Iterator[tuple[bytes, int, int, int, int]]:
    """Walk scan headers without reading channel data or decoding geometry."""
    header_size = layout.scan_header or layout.channel_header
    while offset < end:
        start = offset
        file.seek(start)
        if end - start < header_size:
            raise ValueError('Truncated Twix scan header.')
        mdh = read_exact(file, header_size)
        length = struct.unpack_from('<I', mdh)[0] & 0x01FF_FFFF
        mask, samples, channels = struct.unpack_from('<QHH', mdh, layout.mask)
        if mask & 1:  # ACQEND can contain a dummy payload.
            return
        offset = start + length
        if length < header_size or offset > end:
            raise ValueError(f'Invalid Twix scan length at offset {start}.')
        if mask & (1 << 5):  # Synchronization packet
            continue
        expected = layout.scan_header + channels * (layout.channel_header + samples * 8)
        if not samples or not channels or length != expected:
            raise ValueError(f'Unsupported Twix channel layout at offset {start}.')
        yield mdh, mask, samples, channels, start + layout.scan_header


def iter_acquisitions(
    path: Path,
    offset: int,
    end: int,
    layout: TwixLayout,
    params: dict[str, str],
    criterion: Callable[[ismrmrd.Acquisition], bool] | None,
) -> Iterator[ismrmrd.Acquisition]:
    """Read the channel payload for each scan in file order."""
    try:
        dwell = float(params['sRXSPEC.alDwellTime[0]']) / 1000
    except KeyError as exc:
        raise ValueError(f'Missing Twix protocol parameter {exc}.') from exc

    # Custom predicates may need channel data. Built-in flag filters only need the header.
    header_filter = next((f for f in FLAG_FILTERS if criterion is f), None)
    with path.open('rb') as file:
        for mdh, mask, samples, channels, data_offset in iter_mdhs(file, offset, end, layout):
            sample_time = noise_dwell_us(params, samples, layout) if mask & _NOISEADJSCAN else dwell
            head = acquisition_header(mdh, layout, mask, samples, channels, sample_time)
            if header_filter is not None and not header_filter(head):
                continue
            fill_geometry_and_counters(head, mdh, layout)
            stride = layout.channel_header + samples * 8
            file.seek(data_offset)
            # A writable strided view skips channel headers without copying the samples.
            data = bytearray(channels * stride)
            if file.readinto(data) != len(data):
                raise ValueError('Truncated Twix channel data.')
            values = np.ndarray((channels, samples), '<c8', data, layout.channel_header, (stride, 8))
            acquisition = ismrmrd.Acquisition(head=head, data=values)
            if header_filter is not None or criterion is None or criterion(acquisition):
                yield acquisition


def read_twix(
    path: str | Path,
    *,
    measurement: int = -1,
    acquisition_filter_criterion: Callable[[ismrmrd.Acquisition], bool] | None = None,
) -> tuple[xsd.ismrmrdHeader, Iterator[ismrmrd.Acquisition]]:
    """Read a Siemens Twix measurement in acquisition order, including noise and reference scans.

    Parameters
    ----------
    path
        VB or VD .dat file with ASCCONV protocol parameters.
    measurement
        Zero-based measurement index. Negative indices count from the end.
    acquisition_filter_criterion
        Optional acquisition predicate. Built-in flag filters skip unrelated channel data.

    Returns
    -------
        ISMRMRD header and a single-pass iterator over selected acquisitions.
        The encoding's parallelImaging calibration mode reports separate, embedded
        or both (other) reference scans. It is absent when no PAT scans are flagged.
        The header can contain the patient name from the scanner protocol.

    Raises
    ------
    IndexError
        If the selected measurement does not exist.
    ValueError
        If required protocol parameters are missing or a scan has an unsupported layout.
    """
    path = Path(path)
    with path.open('rb') as file:
        layout, offset, end, count = measurement_bounds(file, measurement)
        buffers = {}
        for name, start, size in protocol_buffers(file, offset, count):
            file.seek(start)
            buffers[name] = read_exact(file, size).decode('latin1')
        params = parse_protocol(buffers)
        # Inspect flags even after the first image. PAT references can follow imaging.
        first = image = None
        separate = embedded = False
        for mdh, mask, samples, channels, _ in iter_mdhs(file, offset, end, layout):
            if mask & _PATREFANDIMASCAN:
                embedded = True
            elif mask & _PATREFSCAN:
                separate = True
            if image is None:
                head = acquisition_header(mdh, layout, mask, samples, channels, 0)
                if first is None:
                    first = head
                if is_image_acquisition(head):
                    image = head
        if first is None:
            raise ValueError('No acquisitions in Twix measurement.')
    header = twix_header(params, image if image is not None else first)
    if separate or embedded:
        mode = xsd.calibrationModeType
        header.encoding[0].parallelImaging = xsd.parallelImagingType(
            accelerationFactor=xsd.accelerationFactorType(
                kspace_encoding_step_1=int(params.get('sPat.lAccelFactPE', '1')),
                kspace_encoding_step_2=int(params.get('sPat.lAccelFact3D', '1')),
            ),
            calibrationMode=mode.OTHER if separate and embedded else mode.SEPARATE if separate else mode.EMBEDDED,
        )
    return header, iter_acquisitions(path, offset, end, layout, params, acquisition_filter_criterion)
