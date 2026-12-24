"""Bruker ParaVision raw data with one readout per FID block."""

import re
import warnings
from collections.abc import Iterator, Sequence
from itertools import product
from pathlib import Path
from typing import Literal

import ismrmrd
import numpy as np
from ismrmrd import xsd

from mr2.data.ismrmrd_header import make_header

__all__ = ['read_bruker']

TrajectorySource = Literal['optional', 'stored', 'override', 'external']


def raw_path(path: Path) -> Path:
    """Resolve a scan directory to its raw file, preferring fid when both files exist."""
    if path.is_dir():
        return path / ('fid' if (path / 'fid').is_file() else 'rawdata.job0')
    return path


def is_bruker_scan(path: Path) -> bool:
    """Check for a ParaVision raw file and its adjacent acqp and method files."""
    raw = raw_path(path)
    return (
        raw.name in ('fid', 'rawdata.job0')
        and raw.is_file()
        and all((raw.parent / name).is_file() for name in ('acqp', 'method'))
    )


def expand_repeat(match: re.Match[str]) -> str:
    """Expand a numeric ParaVision repeat while bounding the allocation for malformed records."""
    count = int(match[1])
    if count * (len(match[2]) + 1) > 16 * 1024**2:
        raise ValueError('Bruker repeat exceeds the supported parameter size.')
    return (f'{match[2]} ' * count).rstrip()


def read_parameters(path: Path) -> dict[str, str]:
    """Read JCAMP-DX records, removing comments and dimensions and expanding numeric repeats."""
    text = re.sub(r'\$\$[^\n]*', '', path.read_text(encoding='latin1'))
    params = {}
    for record in text.split('##$')[1:]:
        key, _, value = record.partition('=')
        value = value.partition('##')[0].strip()
        value = re.sub(r'^\([\d,\s]+\)\s*', '', value)
        params[key] = re.sub(r'@(\d+)\*\(([-+.\deE]+)\)', expand_repeat, value)
    return params


def encoding_steps(params: dict[str, str], axis: int, count: int, size: int) -> list[int]:
    """Map the acquired phase steps to zero-based indices on the full encoding grid."""
    key = f'PVM_EncSteps{axis}'
    if count == size == 1:
        return [0]
    indices = [int(value) + size // 2 for value in params[key].split()]
    if len(indices) != count or min(indices) < 0 or max(indices) >= size:
        raise ValueError(f'Unsupported Bruker phase encoding in {key}.')
    return indices


def map_fid(path: Path, params: dict[str, str], blocks: int, coils: int, words: int) -> np.ndarray:
    """Map a Bruker raw file and exclude padding at the end of each block.

    Parameters
    ----------
    path
        Path to ``fid`` or ``rawdata.job0``.
    params
        ParaVision parameters specifying the word type, byte order and block format.
    blocks
        Expected number of readouts in the file.
    coils
        Number of active receivers.
    words
        Number of real and imaginary words per receiver in a block.

    Returns
    -------
        Read-only view of shape ``(blocks, coils, words // 2, 2)``. The final axis
        contains the real and imaginary parts of each sample.
    """
    formats = {'GO_32BIT_SGN_INT': 'i4', 'GO_16BIT_SGN_INT': 'i2', 'GO_32BIT_FLOAT': 'f4'}
    order = {'little': '<', 'big': '>'}
    try:
        dtype = np.dtype(order[params['BYTORDA']] + formats[params['GO_raw_data_format']])
    except KeyError as exc:
        raise ValueError(f'Unsupported Bruker raw format or byte order: {exc}.') from exc
    block_size = words * coils * dtype.itemsize
    if params['GO_block_size'] == 'Standard_KBlock_Format':
        block_size = (block_size + 1023) // 1024 * 1024
    elif params['GO_block_size'] != 'continuous':
        raise ValueError(f'Unsupported Bruker block format {params["GO_block_size"]}.')
    if path.stat().st_size != blocks * block_size:
        raise ValueError(f'Bruker file size does not match {blocks} blocks of {block_size} bytes.')
    raw = np.memmap(path, mode='r', dtype=dtype, shape=(blocks, block_size // dtype.itemsize))
    return raw[:, : words * coils].reshape(blocks, coils, words // 2, 2)


def bruker_encoding(params: dict[str, str], has_trajectory: bool) -> tuple[xsd.ismrmrdHeader, list[int], list[int]]:
    """Resolve the acquired, encoded and reconstructed dimensions of a ParaVision scan.

    Parameters
    ----------
    params
        Combined ``acqp`` and ``method`` parameters.
    has_trajectory
        Whether the line counter indexes stored spokes.

    Returns
    -------
        ISMRMRD header, acquisition dimensions in Bruker words, lines and partitions,
        and the full encoding matrix in x, y, z order.
    """
    dimensions = int(params['ACQ_dim'])
    if dimensions not in (2, 3):
        raise ValueError('Expected a 2D or 3D Bruker scan.')

    def axes(key: str) -> list[str]:
        """Pad two-dimensional parameters with a single slice."""
        values = params[key].split()
        if len(values) != dimensions:
            raise ValueError(f'Inconsistent Bruker dimensions in {key}.')
        if dimensions == 2:
            values.append(params['PVM_SliceThick'] if key == 'PVM_Fov' else '1')
        return values

    size = list(map(int, axes('ACQ_size')))
    matrix = list(map(int, axes('PVM_Matrix')))
    oversampling = list(map(float, axes('PVM_AntiAlias')))
    fov = list(map(float, axes('PVM_Fov')))
    encoded = [round(n * scale) for n, scale in zip(matrix, oversampling, strict=True)]
    counts = size if has_trajectory else encoded
    header = make_header(
        system=xsd.acquisitionSystemInformationType(
            systemVendor='Bruker', receiverChannels=int(params['PVM_EncNReceivers'])
        ),
        frequency_hz=round(float(params['BF1']) * 1e6),
        matrix=matrix,
        fov_mm=fov,
        encoding_matrix=encoded,
        encoding_fov_mm=[length * scale for length, scale in zip(fov, oversampling, strict=True)],
        encoding_counts=(counts[1], counts[2]),
        centers=(counts[1] // 2, counts[2] // 2),
    )
    header.sequenceParameters = xsd.sequenceParametersType(
        TR=[float(params['PVM_RepetitionTime'])] if 'PVM_RepetitionTime' in params else [],
        TE=[float(params['PVM_EchoTime'])] if 'PVM_EchoTime' in params else [],
    )

    return header, size, encoded


def decode_scan(
    path: Path,
    *,
    source: TrajectorySource = 'optional',
    normalize: bool = False,
    encoding_matrix: tuple[int, int, int] | None = None,
) -> tuple[xsd.ismrmrdHeader, Iterator[ismrmrd.Acquisition]]:
    """Read a scan and optionally require its stored trajectory.

    Parameters
    ----------
    path
        Scan directory or raw file.
    source
        Read optional or required stored coordinates, retain their metadata when
        overriding coordinates, or bypass the sidecar for full external readouts.
    normalize
        Scale the full stored trajectory before acquisition filtering.
    encoding_matrix
        Override the grid used for normalization in x, y, z order.
    """
    raw = raw_path(path)
    params = read_parameters(raw.parent / 'acqp') | read_parameters(raw.parent / 'method')
    try:
        return decode_fid(raw, params, source, normalize, encoding_matrix)
    except KeyError as exc:
        raise ValueError(f'Missing Bruker parameter {exc}.') from exc


def spiral_window(params: dict[str, str], trajectory: np.ndarray) -> tuple[np.ndarray, int]:
    """Locate packed spiral interleaves in the full ADC trajectory recorded in the method file.

    ParaVision stores only imaging coordinates in ``traj``, followed by zero padding.
    The method contains the measured coordinates for every ADC sample in inverse mm.
    Return the imaging coordinates and the offset of the first imaging sample.
    """
    lines, samples, dimensions = trajectory.shape
    size = int(params['PVM_SpiralSize'])
    if dimensions != 2 or not 0 < size <= samples:
        raise ValueError('Unsupported Bruker spiral dimensions.')
    packed = trajectory.reshape(-1, dimensions)
    if packed[lines * size :].any():
        raise ValueError('Unexpected data after Bruker spiral coordinates.')
    imaging = packed[: lines * size].reshape(lines, size, dimensions)
    measured = np.stack([np.fromstring(params[f'PVM_TrajK{axis}'], sep=' ') for axis in 'xy'], axis=-1)
    measured = measured.reshape(lines, samples, dimensions)
    measured *= np.fromstring(params['PVM_Fov'], sep=' ') / np.fromstring(params['PVM_Matrix'], sep=' ')
    # The spiral pre/post sizes include gradient timing and do not locate the ADC window.
    starts = np.flatnonzero(np.isclose(measured[0, : samples - size + 1], imaging[0, 0], atol=1e-6).all(axis=-1))
    offset = None
    for start in starts:
        if np.allclose(measured[:, start : start + size], imaging, atol=1e-6):
            if offset is not None:
                raise ValueError('Ambiguous Bruker spiral ADC window.')
            offset = int(start)
    if offset is None:
        raise ValueError('Bruker spiral coordinates do not match the measured ADC trajectory.')
    return imaging, offset


def read_trajectory(path: Path, params: dict[str, str], lines: int, samples: int) -> tuple[np.ndarray | None, int]:
    """Read the stored coordinates and locate the first imaging sample in each FID."""
    dimensions = int(params['ACQ_dim'])
    dtype = '<f8' if params['BYTORDA'] == 'little' else '>f8'
    coords = np.fromfile(path, dtype=dtype)
    # Paired ZTE projections describe the reconstruction grid, not individual FIDs.
    expected = lines * samples * dimensions
    if params.get('Method') == '<Bruker:ZTE>' and (
        coords.size != expected or not coords[-samples * dimensions :].any()
    ):
        return None, 0
    if coords.size != expected or not np.isfinite(coords).all():
        raise ValueError('Unsupported Bruker trajectory layout.')
    trajectory = coords.reshape(lines, samples, dimensions)
    if int(params.get('PVM_SpiralSize', samples)) != samples:
        return spiral_window(params, trajectory)
    return trajectory, 0


def decode_fid(
    path: Path,
    params: dict[str, str],
    source: TrajectorySource,
    normalize: bool,
    encoding_matrix: tuple[int, int, int] | None,
) -> tuple[xsd.ismrmrdHeader, Iterator[ismrmrd.Acquisition]]:
    """Map one readout per FID block and yield acquisitions in ParaVision storage order."""
    traj_path = path.with_name('traj')
    use_stored = source != 'external' and traj_path.is_file()
    if source == 'stored' and not use_stored:
        raise ValueError('No Bruker traj file found. Pass a trajectory such as KTrajectoryCartesian().')
    external_spokes = source in ('override', 'external') and (
        'PVM_EncSteps1' not in params or 'PVM_SpiralSize' in params
    )
    spokes = use_stored or external_spokes
    header, size, encoded = bruker_encoding(params, spokes)
    words, lines, partitions = size
    coils = int(params['PVM_EncNReceivers'])
    objects = int(params['NI'])
    repetitions = int(params['NR'])
    factor = int(params['ACQ_phase_factor'])
    slices = int(params['NSLICES'])
    echoes = int(params['ACQ_n_echo_images'])
    if min(*size, coils, objects, repetitions, factor, slices, echoes) <= 0 or words % 2 or lines % factor:
        raise ValueError('Invalid Bruker FID dimensions.')
    if 'PVM_EpiNShots' in params or slices * echoes != objects:
        raise ValueError('Unsupported Bruker EPI or object layout.')
    order = list(map(int, params['ACQ_obj_order'].split()))
    if sorted(order) != list(range(objects)):
        raise ValueError('Invalid Bruker object order.')
    samples = words // 2
    if max(samples, coils, lines, partitions, repetitions, slices, echoes, *encoded) > 65535:
        raise ValueError('Bruker dimensions exceed the ISMRMRD unsigned 16-bit range.')
    trajectory, discard_pre = None, 0
    if use_stored:
        try:
            trajectory, discard_pre = read_trajectory(traj_path, params, lines, samples)
        except (ValueError, KeyError) as exc:
            if source != 'override':
                raise
            warnings.warn(f'Ignoring invalid Bruker traj and using full FIDs: {exc}', stacklevel=3)
            spokes = external_spokes
            header, _, _ = bruker_encoding(params, spokes)
    raw = map_fid(path, params, lines * partitions * objects * repetitions, coils, words)
    if spokes:
        if partitions != 1:
            raise ValueError('Unsupported Bruker trajectory layout.')
        k1: Sequence[int] = range(lines)
        k2 = [0]
    else:
        if samples != encoded[0]:
            raise ValueError('Expected one Bruker readout per FID block.')
        k1 = encoding_steps(params, 1, lines, encoded[1])
        k2 = encoding_steps(params, 2, partitions, encoded[2])

    if trajectory is None:
        if source == 'stored':
            raise ValueError('Paired Bruker ZTE projections require an explicit acquisition trajectory.')
        discard_post = 0
        centers = np.full(lines, 0 if spokes else samples // 2)
    else:
        discard_post = samples - discard_pre - trajectory.shape[1]
        centers = np.linalg.norm(trajectory, axis=-1).argmin(axis=1) + discard_pre
        if normalize:
            # The scale must be independent of which spokes the caller keeps.
            size_xyz = np.asarray(encoding_matrix or encoded)[: trajectory.shape[-1]]
            span = 2 * np.abs(trajectory).max(axis=(0, 1))
            trajectory *= np.divide(size_xyz, span, out=np.zeros_like(span), where=(size_xyz >= 2) & (span >= 1e-6))

    if source == 'override':
        trajectory = None

    def per_object(values: np.ndarray) -> np.ndarray:
        """Expand a common value or one value per slice into slice and echo order."""
        if len(values) == slices:
            return np.repeat(values, echoes, axis=0)
        return np.broadcast_to(values, (objects, *values.shape[1:]))

    directions = np.asarray(params['ACQ_grad_matrix'].split(), dtype=float).reshape(-1, 3, 3)
    directions = per_object(directions)
    offsets = np.stack(
        [
            per_object(np.asarray(params[f'ACQ_{axis}_offset'].split(), dtype=float))
            for axis in ('read', 'phase1', 'slice')
        ],
        axis=1,
    )
    positions = np.einsum('si,sij->sj', offsets, directions)
    dwell = float(params['PVM_DigDw']) * 1000

    def acquisitions() -> Iterator[ismrmrd.Acquisition]:
        """Yield readouts with slice, echo and phase counters in the order stored on disk."""
        # A phase factor groups successive echoes before switching objects.
        indices = product(range(repetitions), k2, range(0, lines, factor), order, range(factor))
        for counter, (rep, partition, group, obj, echo) in enumerate(indices):
            line = group + echo
            slice_idx, contrast = divmod(obj, echoes)
            acq = ismrmrd.Acquisition()
            acq.resize(samples, coils, 0 if trajectory is None else trajectory.shape[-1])
            acq.data.real[:] = raw[counter, ..., 0]
            acq.data.imag[:] = raw[counter, ..., 1]
            acq.discard_pre = discard_pre
            acq.discard_post = discard_post
            if trajectory is not None:
                acq.traj[discard_pre : samples - discard_post] = trajectory[line]
            acq.center_sample = int(centers[line])
            acq.sample_time_us = dwell
            acq.scan_counter = counter
            acq.available_channels = coils
            acq.idx.kspace_encode_step_1 = k1[line]
            acq.idx.kspace_encode_step_2 = partition
            acq.idx.slice = slice_idx
            acq.idx.contrast = contrast
            acq.idx.repetition = rep
            acq.read_dir[:], acq.phase_dir[:], acq.slice_dir[:] = directions[obj]
            acq.position[:] = positions[obj]
            yield acq

    return header, acquisitions()


def read_bruker(
    path: str | Path, *, use_trajectory: bool = True
) -> tuple[xsd.ismrmrdHeader, Iterator[ismrmrd.Acquisition]]:
    """Read a ParaVision scan in acquisition order, retaining any stored trajectory.

    Parameters
    ----------
    path
        Scan directory containing ``acqp``, ``method`` and either ``fid`` or ``rawdata.job0``,
        or the path to the raw file itself.
    use_trajectory
        Set to False to ignore the traj file and retain every ADC sample. This
        also bypasses trajectory-derived centers and discard counts.

    Returns
    -------
        ISMRMRD header and a single-pass iterator over unfiltered acquisitions.
        Coordinates from a float64 ``traj`` file are returned without normalization.
        Paired ZTE projections have no per-FID coordinates and yield empty trajectories.

    Raises
    ------
    ValueError
        If the scan layout is unsupported or the file size disagrees with the scan parameters.
        Each block must hold one readout with explicit phase steps or a stored trajectory.
    """
    return decode_scan(Path(path), source='optional' if use_trajectory else 'external')
