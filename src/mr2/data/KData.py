"""MR raw data / k-space data class."""

import copy
import datetime
import warnings
from collections import deque
from collections.abc import Callable, Generator, Iterable, Mapping, Sequence
from contextlib import contextmanager, nullcontext
from importlib.metadata import version
from math import prod
from os import PathLike
from pathlib import Path
from types import EllipsisType
from typing import TYPE_CHECKING, BinaryIO, Literal, cast
from xml.etree import ElementTree as ET

import h5py
import ismrmrd
import ismrmrd.serialization
import numpy as np
import torch
from einops import rearrange
from ismrmrd.hdf5 import acquisition_dtype
from typing_extensions import Self, TypeVar, overload

if TYPE_CHECKING:
    from mr2.operators.LinearOperator import LinearOperator

from mr2.data.acq_filters import has_n_coils, is_image_acquisition
from mr2.data.AcqInfo import (
    AcqInfo,
    convert_time_stamp_from_osi2,
    convert_time_stamp_from_siemens,
    convert_time_stamp_to_osi2,
    convert_time_stamp_to_siemens,
)
from mr2.data.bart import (
    BART_IMAGE_DIMS,
    BART_NONCARTESIAN_DIMS,
    BART_TRAJECTORY_DIMS,
    check_distinct_outputs,
    to_bart_layout,
    write_bart,
)
from mr2.data.bruker import decode_scan, is_bruker_scan
from mr2.data.Dataclass import Dataclass
from mr2.data.EncodingLimits import EncodingLimits
from mr2.data.enums import AcqFlags, BartDimension
from mr2.data.KHeader import KHeader
from mr2.data.KNoise import KNoise
from mr2.data.KTrajectory import KTrajectory
from mr2.data.Rotation import Rotation
from mr2.data.SpatialDimension import SpatialDimension
from mr2.data.traj_calculators.KTrajectoryCalculator import KTrajectoryCalculator
from mr2.data.traj_calculators.KTrajectoryIsmrmrd import KTrajectoryIsmrmrd
from mr2.data.traj_calculators.KTrajectorySunflowerGoldenRpe import KTrajectorySunflowerGoldenRpe
from mr2.data.twix import is_twix_file, read_twix
from mr2.utils.filters import gaussian_window, hann_window, radial_hann_window
from mr2.utils.reshape import normalize_index, normalize_indices
from mr2.utils.summarize import summarize_object
from mr2.utils.typing import FileOrPath

RotationOrTensor = TypeVar('RotationOrTensor', bound=torch.Tensor | Rotation)

KDIM_SORT_LABELS = (
    'k1',
    'k2',
    'average',
    'slice',
    'contrast',
    'phase',
    'repetition',
    'set',
    'user0',
    'user1',
    'user2',
    'user3',
    'user4',
    'user7',
)

OTHER_LABELS = (
    'average',
    'slice',
    'contrast',
    'phase',
    'repetition',
    'set',
    'user0',
    'user1',
    'user2',
    'user3',
    'user4',
    'user7',
)

T = TypeVar('T', Rotation, torch.Tensor, Rotation | torch.Tensor)


class _ReadExact:
    """Read full protocol fields from blocking streams that return short reads."""

    def __init__(self, stream: BinaryIO) -> None:
        """Wrap a binary stream."""
        self.stream = stream

    def read(self, size: int) -> bytes:
        """Read size bytes or stop at EOF."""
        chunks = []
        while size:
            chunk = self.stream.read(size)
            if not chunk:
                break
            chunks.append(chunk)
            size -= len(chunk)
        return b''.join(chunks)


@contextmanager
def _open_ismrmrd_stream(
    filename: str | PathLike | BinaryIO,
) -> Generator[ismrmrd.serialization.ProtocolDeserializer, None, None]:
    """Open a protocol reader, leaving caller-owned streams open."""
    with (
        Path(filename).open('rb') if isinstance(filename, (str, PathLike)) else nullcontext(filename) as stream,
        ismrmrd.serialization.ProtocolDeserializer(cast(BinaryIO, _ReadExact(stream))) as reader,
    ):
        yield reader


class KData(Dataclass):
    """MR raw data / k-space data class."""

    header: KHeader
    """Header information for k-space data"""

    data: torch.Tensor
    """K-space data. Shape `(*other coils k2 k1 k0)`"""

    traj: KTrajectory
    """K-space trajectory along kz, ky and kx. Shape `(*other 1 k2 k1 k0)`"""

    def acs(self, size: int | SpatialDimension[int] | None = None) -> torch.Tensor:
        """Return centered Cartesian calibration k-space.

        Parameters
        ----------
        size
            Explicit calibration widths. An integer gives a square in 2D or cube
            in 3D; inactive encoding axes stay singleton. If omitted, infer the
            largest adequately covered centered square or cube shared by all
            batches. See `~mr2.algorithms.prepare_acs` for the coverage criterion.

        Returns
        -------
        torch.Tensor
            Calibration tensor shaped ``(..., coils, kz, ky, kx)`` in the original
            coil basis and encoding FOV. Cartesian samples are extracted exactly;
            non-Cartesian samples are approximately gridded using one Voronoi
            density calculation for adjoint reconstruction.

        Notes
        -----
        ``kdata.acs()`` infers the size, ``kdata.acs(24)`` requests a square or
        cube, and ``kdata.acs(SpatialDimension(1, 24, 32))`` requests a rectangle.
        Non-Cartesian sizing estimates coverage using rounded sample bins and can
        be conservative. Explicit non-Cartesian sizes skip this estimate; explicit
        Cartesian sizes still require exactly one sample per grid point.

        Raises
        ------
        ValueError
            If the size or trajectory is invalid, automatic sizing finds no covered
            center, or an explicit Cartesian block has missing or repeated samples.
        """
        from mr2.algorithms.prepare_acs import prepare_acs

        return prepare_acs(self, size)

    @classmethod
    def from_file(
        cls,
        filename: FileOrPath | BinaryIO,
        trajectory: KTrajectoryCalculator | KTrajectory | KTrajectoryIsmrmrd | None = None,
        header_overwrites: Mapping[str, object] | None = None,
        dataset_idx: int = -1,
        acquisition_filter_criterion: Callable[[ismrmrd.Acquisition], bool] | None = is_image_acquisition,
        *,
        file_format: Literal['mr2', 'ismrmrd-hdf5', 'ismrmrd-stream', 'twix', 'bruker'] | None = None,
    ) -> Self:
        """Load k-space data from MR2, ISMRMRD, Siemens Twix or Bruker ParaVision.

        Detect the format from the file contents or scan directory. File-like inputs default to HDF5.
        Pass ``file_format='ismrmrd-stream'`` for binary streams such as sys.stdin.buffer.
        MR2 files restore the saved KData. Twix and Bruker require filesystem paths.

        Parameters
        ----------
        filename
            File path, Bruker scan directory or binary file-like object.
        trajectory
            Required for Twix and ISMRMRD. Bruker defaults to its stored trajectory,
            normalized to the encoding matrix before filtering. An explicit calculator
            or KTrajectory bypasses the Bruker trajectory file.
            MR2 files contain their own trajectory.
            A KTrajectory should have shape `(acquisitions 1 1 1 k0)` and match the selected acquisitions,
            with discarded readout samples already removed.
        header_overwrites
            dictionary of key-value pairs to overwrite the header
        dataset_idx
            Index of the dataset or measurement, including Twix RAID entries. Defaults to the last.
            Bruker scan paths select a single scan and accept only 0 or -1.
        acquisition_filter_criterion
            function which returns True if an acquisition should be included in KData, or None to disable filtering
        file_format
            Override detection with ``'mr2'``, ``'ismrmrd-hdf5'``, ``'ismrmrd-stream'``, ``'twix'`` or ``'bruker'``.
        """
        path = Path(filename) if isinstance(filename, (str, PathLike)) else None
        if path is not None and not path.exists():
            raise FileNotFoundError(path)
        if file_format is None:
            if path is not None and not h5py.is_hdf5(path):
                if is_bruker_scan(path):
                    file_format = 'bruker'
                elif is_twix_file(path):
                    file_format = 'twix'
                elif path.is_dir():
                    raise ValueError(
                        f'Expected a Bruker scan directory with acqp, method and fid or rawdata.job0: {path}'
                    )
                else:
                    file_format = 'ismrmrd-stream'
            else:
                file_format = 'mr2' if cls._is_mr2_file(filename) else 'ismrmrd-hdf5'
        header_defaults: dict[str, object] = {}
        match file_format:
            case 'mr2':
                return super().from_file(filename)
            case 'twix' if path is not None:
                if trajectory is None or isinstance(trajectory, KTrajectoryIsmrmrd):
                    raise ValueError('Twix input requires a trajectory calculator or a KTrajectory.')
                header, acquisitions = read_twix(path, measurement=dataset_idx)
            case 'bruker' if path is not None:
                if dataset_idx not in (0, -1):
                    raise IndexError('A Bruker scan path selects a single dataset.')
                if trajectory is None:
                    trajectory = KTrajectoryIsmrmrd(normalize=True)
                if isinstance(trajectory, KTrajectoryIsmrmrd):
                    matrix = (header_overwrites or {}).get('encoding_matrix')
                    header, acquisitions = decode_scan(
                        path,
                        source='stored',
                        normalize=trajectory.normalize,
                        encoding_matrix=matrix.zyx[::-1] if isinstance(matrix, SpatialDimension) else None,
                    )
                    # Preserve the source in the header without normalizing the filtered subset again.
                    header_defaults['trajectory'] = trajectory
                    trajectory = KTrajectoryIsmrmrd()
                else:
                    header, acquisitions = decode_scan(path, source='external')
            case 'twix' | 'bruker':
                raise TypeError(f'{file_format} input requires a filesystem path.')
            case 'ismrmrd-hdf5' | 'ismrmrd-stream':
                if trajectory is None:
                    raise ValueError('A trajectory source is required for ISMRMRD input.')
                if file_format == 'ismrmrd-hdf5':
                    return cls._from_ismrmrd_hdf5(
                        filename, trajectory, header_overwrites, dataset_idx, acquisition_filter_criterion
                    )
                return cls._from_ismrmrd_stream(
                    cast(str | PathLike | BinaryIO, filename),
                    trajectory,
                    header_overwrites,
                    dataset_idx,
                    acquisition_filter_criterion,
                )
            case _:
                raise ValueError(f'Unknown file_format {file_format!r}')
        return cls.from_ismrmrd(
            header,
            acquisitions,
            trajectory,
            header_overwrites,
            acquisition_filter_criterion,
            header_defaults=header_defaults,
        )

    @classmethod
    def _from_ismrmrd_hdf5(
        cls,
        filename: FileOrPath,
        trajectory: KTrajectoryCalculator | KTrajectory | KTrajectoryIsmrmrd,
        header_overwrites: Mapping[str, object] | None = None,
        dataset_idx: int = -1,
        acquisition_filter_criterion: Callable[[ismrmrd.Acquisition], bool] | None = is_image_acquisition,
    ) -> Self:
        """Read a selected ISMRMRD HDF5 dataset."""
        # Can raise FileNotFoundError
        # Open with h5py's file-object driver when needed; ismrmrd.File forces stdio.
        with h5py.File(filename, 'r') as hdf5_file:
            file = ismrmrd.file.Folder(hdf5_file)
            dataset = file[list(file.keys())[dataset_idx]]
            try:
                ismrmrd_header = dataset.header
            except TypeError:
                ismrmrd_header = dataset._contents['xml'][0]
            acquisitions = dataset.acquisitions[:]
            try:
                mtime: int = h5py.h5g.get_objinfo(dataset['data']._contents.id).mtime
            except AttributeError:
                mtime = 0
            modification_time = datetime.datetime.fromtimestamp(mtime) if mtime else None

        return cls.from_ismrmrd(
            ismrmrd_header,
            acquisitions,
            trajectory,
            header_overwrites,
            acquisition_filter_criterion,
            header_defaults={'datetime': modification_time},
        )

    @classmethod
    def _from_ismrmrd_stream(
        cls,
        filename: str | PathLike | BinaryIO,
        trajectory: KTrajectoryCalculator | KTrajectory | KTrajectoryIsmrmrd,
        header_overwrites: Mapping[str, object] | None = None,
        dataset_idx: int = -1,
        acquisition_filter_criterion: Callable[[ismrmrd.Acquisition], bool] | None = is_image_acquisition,
    ) -> Self:
        """Read a complete measurement from a serialized ISMRMRD stream.

        A measurement ends at the next header or CLOSE. Nonnegative selection consumes that next header;
        negative selection reads to CLOSE, retaining at most ``abs(dataset_idx)`` measurements.
        Caller streams remain open. Missing CLOSE and corrupt messages raise deserializer errors.
        Images, waveforms and other non-acquisition messages are ignored.
        """
        header_defaults: dict[str, object] = {}
        if isinstance(filename, (str, PathLike)):
            header_defaults['datetime'] = datetime.datetime.fromtimestamp(Path(filename).stat().st_mtime)
        trailing: deque[tuple[ismrmrd.xsd.ismrmrdHeader, list[ismrmrd.Acquisition]]] = deque(
            maxlen=-dataset_idx if dataset_idx < 0 else 1
        )
        header = None
        acquisitions: list[ismrmrd.Acquisition] = []
        index = 0
        with _open_ismrmrd_stream(filename) as reader:
            for obj in reader.deserialize():
                if isinstance(obj, ismrmrd.xsd.ismrmrdHeader):
                    if header is not None:
                        trailing.append((header, acquisitions))
                        if index == dataset_idx:
                            break
                        index += 1
                    header, acquisitions = obj, []
                elif isinstance(obj, ismrmrd.Acquisition):
                    if header is None:
                        raise ValueError('ISMRMRD stream contains acquisitions before the first header.')
                    acquisitions.append(obj)
            else:
                if header is not None:
                    trailing.append((header, acquisitions))
                if not trailing:
                    raise ValueError('No ISMRMRD header found in stream.')
                if dataset_idx > index or (dataset_idx < 0 and len(trailing) < -dataset_idx):
                    raise IndexError('ISMRMRD measurement index out of range.')
        header, acquisitions = trailing[0]
        return cls.from_ismrmrd(
            header,
            acquisitions,
            trajectory,
            header_overwrites,
            acquisition_filter_criterion,
            header_defaults=header_defaults,
        )

    @classmethod
    def iter_ismrmrd(
        cls,
        filename: str | PathLike | BinaryIO,
        trajectory: KTrajectoryCalculator | KTrajectory | KTrajectoryIsmrmrd,
        header_overwrites: Mapping[str, object] | None = None,
        acquisition_filter_criterion: Callable[[ismrmrd.Acquisition], bool] | None = is_image_acquisition,
    ) -> Generator[Self, None, None]:
        """Yield one KData per selected acquisition in stream order.

        Each KData contains one readout and its acquisition counters. The XML header
        supplies the encoding geometry. Images, waveforms and other messages are ignored.
        Missing CLOSE and corrupt messages raise the deserializer's errors.

        Parameters
        ----------
        filename
            Path or blocking binary stream, including sys.stdin.buffer. Caller streams
            remain open. Close the iterator when stopping early to release an owned file.
        trajectory
            Trajectory source, as in `from_ismrmrd`, applied to each acquisition.
            A precomputed KTrajectory must match one readout, rather than the full measurement.
            KTrajectoryIsmrmrd must use normalize=False, since normalization requires the full measurement.
            KTrajectorySunflowerGoldenRpe also requires a full measurement and cannot be used here.
        header_overwrites
            Header fields to overwrite.
        acquisition_filter_criterion
            Acquisition predicate, or None to disable filtering.

        Yields
        ------
        KData
            K-space data with shape ``(1, coils, 1, 1, samples)``.
        """
        if isinstance(trajectory, KTrajectoryIsmrmrd) and trajectory.normalize:
            raise ValueError('Trajectory normalization requires a complete measurement. Use from_file instead.')
        if isinstance(trajectory, KTrajectorySunflowerGoldenRpe):
            raise ValueError('Sunflower shifts require a complete measurement. Use from_file instead.')
        header_defaults: dict[str, object] = {}
        if isinstance(filename, (str, PathLike)):
            header_defaults['datetime'] = datetime.datetime.fromtimestamp(Path(filename).stat().st_mtime)
        header = None
        with _open_ismrmrd_stream(filename) as reader:
            for obj in reader.deserialize():
                if isinstance(obj, ismrmrd.xsd.ismrmrdHeader):
                    header = obj
                elif isinstance(obj, ismrmrd.Acquisition):
                    if header is None:
                        raise ValueError('ISMRMRD stream contains acquisitions before the first header.')
                    if acquisition_filter_criterion is None or acquisition_filter_criterion(obj):
                        kdata = cls.from_ismrmrd(
                            header,
                            [obj],
                            trajectory,
                            header_overwrites,
                            acquisition_filter_criterion=None,
                            header_defaults=header_defaults,
                        )
                        del obj  # Release raw samples while the caller processes KData.
                        yield kdata

    @classmethod
    def from_ismrmrd(
        cls,
        ismrmrd_header: ismrmrd.xsd.ismrmrdHeader | str | bytes,
        acquisitions: Iterable[ismrmrd.Acquisition],
        trajectory: KTrajectoryCalculator | KTrajectory | KTrajectoryIsmrmrd,
        header_overwrites: Mapping[str, object] | None = None,
        acquisition_filter_criterion: Callable[[ismrmrd.Acquisition], bool] | None = is_image_acquisition,
        *,
        header_defaults: Mapping[str, object] | None = None,
    ) -> Self:
        """Normalize an ISMRMRD header and acquisitions into sorted k-space data.

        Parameters
        ----------
        ismrmrd_header
            Parsed ISMRMRD header or XML string/bytes, as received by a reconstruction server.
        acquisitions
            Acquisition objects in acquisition order, including a one-pass iterator.
            The input objects are not modified. Filtering, coil selection and selection of
            the longest post-discard readouts precede metadata and trajectory construction.
        trajectory
            Trajectory calculator, stored ISMRMRD trajectory reader, or a KTrajectory
            of shape ``(acquisitions 1 1 1 k0)`` matching the retained, cropped acquisitions.
        header_overwrites
            Header fields to overwrite.
        acquisition_filter_criterion
            Acquisition predicate, or None to disable filtering.
        header_defaults
            Fallback header fields, used only when absent from the ISMRMRD header.
            Header overwrites take precedence, including explicit None values.
            Without a measurement timestamp or a default, datetime remains unknown.
        """
        if isinstance(ismrmrd_header, (str, bytes)):
            try:
                ismrmrd_header = ismrmrd.xsd.CreateFromDocument(ismrmrd_header)
            except TypeError:
                root = ET.fromstring(ismrmrd_header)  # noqa: S314
                prefix = root.tag.removesuffix('ismrmrdHeader')
                measurement = root.find(f'{prefix}measurementInformation')
                if measurement is not None and measurement.find(f'{prefix}patientPosition') is None:
                    ET.SubElement(measurement, f'{prefix}patientPosition').text = 'HFS'
                for encoding in root.findall(f'{prefix}encoding'):
                    if encoding.find(f'{prefix}trajectory') is None:
                        ET.SubElement(encoding, f'{prefix}trajectory').text = 'other'
                ismrmrd_header = ismrmrd.xsd.CreateFromDocument(ET.tostring(root))

        acquisitions = [
            acq for acq in acquisitions if acquisition_filter_criterion is None or acquisition_filter_criterion(acq)
        ]

        # we need the same number of receiver coils for all acquisitions
        n_coils_available = {acq.data.shape[0] for acq in acquisitions}
        if len(n_coils_available) > 1:
            if (
                ismrmrd_header.acquisitionSystemInformation is not None
                and ismrmrd_header.acquisitionSystemInformation.receiverChannels is not None
            ):
                n_coils = int(ismrmrd_header.acquisitionSystemInformation.receiverChannels)
            else:
                # most likely, highest number of elements are the coils used for imaging
                n_coils = int(max(n_coils_available))

            warnings.warn(
                f'Acquisitions with different number {n_coils_available} of receiver coil elements detected. '
                f'Data with {n_coils} receiver coil elements will be used.',
                stacklevel=1,
            )
            acquisitions = [acq for acq in acquisitions if has_n_coils(n_coils, acq)]

        if not acquisitions:
            raise ValueError('No acquisitions meeting the given filter criteria were found.')

        shapes = sorted({acq.number_of_samples - acq.discard_pre - acq.discard_post for acq in acquisitions})
        n_k0 = shapes[-1]
        if len(shapes) > 1:
            warnings.warn(
                f'Acquisitions have different shape. Got {shapes}. '
                f'Keeping only acquisitions with {n_k0} data samples after applying discard_pre and discard_post. '
                'Please open an issue if you need to handle this kind of data.',
                stacklevel=1,
            )
            keep = [
                i
                for i, acq in enumerate(acquisitions)
                if acq.number_of_samples - acq.discard_pre - acq.discard_post == n_k0
            ]
            if isinstance(trajectory, KTrajectory) and trajectory.shape[0] == len(acquisitions):
                trajectory = trajectory[keep]
            acquisitions = [acquisitions[i] for i in keep]

        system = ismrmrd_header.acquisitionSystemInformation
        vendor = system.systemVendor.lower() if system and system.systemVendor else ''
        convert_time_stamp = convert_time_stamp_from_osi2 if vendor == 'osi2' else convert_time_stamp_from_siemens
        acq_info, (k0_center, discard_pre) = AcqInfo.from_ismrmrd_acquisitions(
            acquisitions,
            additional_fields=('center_sample', 'discard_pre'),
            convert_time_stamp=convert_time_stamp,
        )

        # The time base only matters when the scanner supplied timestamps.
        if vendor not in ('siemens', 'osi2'):
            phys = acq_info.physiology_time_stamps
            if any(
                t.any() for t in (acq_info.acquisition_time_stamp, phys.timestamp0, phys.timestamp1, phys.timestamp2)
            ):
                reason = f'Unknown vendor {vendor}' if vendor else 'No vendor information found'
                warnings.warn(f'{reason}. Assuming Siemens time stamp format.', stacklevel=1)

        for index, values, dimension in ((5, acq_info.idx.user5, 'line'), (6, acq_info.idx.user6, 'partition')):
            if values.unique().numel() > 1:
                warnings.warn(
                    f'The Siemens converter stores the k-space center {dimension} in user {index}. '
                    f'User {index} indices will be ignored.',
                    stacklevel=1,
                )

        data = torch.stack(
            [
                torch.as_tensor(
                    acq.data[..., acq.discard_pre : acq.number_of_samples - acq.discard_post], dtype=torch.complex64
                )
                for acq in acquisitions
            ]
        )
        k0_center = k0_center - discard_pre
        data = rearrange(data, 'acquisitions coils k0 -> acquisitions coils 1 1 k0')

        # Raises ValueError if required fields are missing in the header
        header = KHeader.from_ismrmrd(
            ismrmrd_header,
            acq_info,
            defaults={
                'trajectory': trajectory,
                **(header_defaults or {}),
            },
            overwrite=header_overwrites,
        )
        if header.vendor.lower() == 'siemens':
            # Siemens assumes a fft to go from k-space to image space
            data = data.conj_physical()

        # Calculate trajectory and check if it matches the kdata shape
        match trajectory:
            case KTrajectoryIsmrmrd():
                trajectory_ = trajectory(acquisitions, encoding_matrix=header.encoding_matrix)
            case KTrajectoryCalculator():
                reversed_readout_mask = (header.acq_info.flags[..., 0] & AcqFlags.ACQ_IS_REVERSE.value).bool()
                encoding_limits = EncodingLimits.from_ismrmrd_header(ismrmrd_header)
                trajectory_ = trajectory(
                    n_k0=n_k0,
                    k0_center=k0_center,
                    k1_idx=header.acq_info.idx.k1,
                    k1_center=encoding_limits.k1.center,
                    k2_idx=header.acq_info.idx.k2,
                    k2_center=encoding_limits.k2.center,
                    reversed_readout_mask=reversed_readout_mask,
                    encoding_matrix=header.encoding_matrix,
                )
            case KTrajectory():
                trajectory_ = trajectory
            case _:
                raise TypeError(
                    'ktrajectory must be KTrajectoryIsmrmrd, KTrajectory or KTrajectoryCalculator'
                    f'not {type(trajectory)}',
                )

        expected_shape = (data.shape[0], 1, *data.shape[-3:])
        try:
            trajectory_shape = torch.broadcast_shapes(trajectory_.shape, expected_shape)
        except RuntimeError:
            raise ValueError(f'Trajectory shape {trajectory_.shape} does not match data shape {data.shape}.') from None
        if trajectory_shape != expected_shape:
            raise ValueError(f'Trajectory shape {trajectory_.shape} does not match data shape {data.shape}.')

        kdata = cls(header, data, trajectory_)
        return kdata.reshape_by_idx() if data.shape[0] > 1 else kdata

    def reshape_by_idx(self) -> Self:
        """Sort and reshape according to the acquisition indices.

        Reshapes the data to ("all other labels", coils, k2, k1, k0).
        Within "all other labels", the order is determined by `KDIM_SORT_LABELS`.
        """
        shape = self.shape

        def expand(x: T) -> T:
            x = x.expand(*shape[:-4], -1, shape[-3], shape[-2], -1)
            return x

        # First, determine if we can split into k2 and k1 and how large these should be
        acq_indices_other = torch.stack(
            [expand(getattr(self.header.acq_info.idx, label)).ravel() for label in OTHER_LABELS],
            dim=0,
        )
        _, n_acqs_per_other = torch.unique(acq_indices_other, dim=1, return_counts=True)
        # unique counts of acquisitions for each combination of the label values in "other"
        n_acqs_per_other = torch.unique(n_acqs_per_other)

        acq_indices_other_k2 = torch.cat(
            (acq_indices_other, expand(self.header.acq_info.idx.k2).ravel().unsqueeze(0)), dim=0
        )
        _, n_acqs_per_other_and_k2 = torch.unique(acq_indices_other_k2, dim=1, return_counts=True)
        # unique counts of acquisitions for each combination of other **and k2**
        n_acqs_per_other_and_k2 = torch.unique(n_acqs_per_other_and_k2)

        if len(n_acqs_per_other_and_k2) == 1 and len(n_acqs_per_other) == 1:
            # This is the most common case:
            # All other and k2 combinations have the same number of acquisitions which we can use as k1
            # to reshape to (other, coils, k2, k1, k0)
            n_k1 = n_acqs_per_other_and_k2[0]
            n_k2 = n_acqs_per_other[0] // n_k1
        elif len(n_acqs_per_other) == 1:
            # We cannot split the data along phase encoding steps into k2 and k1, as there are different numbers of k1.
            # But all "other labels" combinations have the same number of acquisitions,
            # so we can reshape to (other, coils, k, 1, k0)
            n_k1 = 1
            n_k2 = n_acqs_per_other[0]  # total number of k encoding steps
        else:
            # For different other combinations we have different numbers of acquisitions,
            # so we can only reshape to (acquisitions, coils, 1, 1, k0)
            # This might be an user error.
            warnings.warn(
                f'There are different numbers of acquisitions for combinations of labels {"/".join(OTHER_LABELS)}.\n'
                f'Found {n_acqs_per_other.tolist()}.\n'
                'The data will be reshaped to (acquisitions, coils, 1, 1, k0).\n'
                'For reconstruction, subset the data or fix the indices so it can be reshaped to '
                '(other, coils, k2, k1, k0).\n'
                'If unintentional, check the labels in the ISMRMRD file and the acquisition flag filter.\n'
                'Then call reshape_by_idx and consider recalculating the trajectory.',
                stacklevel=1,
            )
            n_k1 = 1
            n_k2 = 1

        # Second, determine the sorting order
        acq_indices = np.stack(
            [expand(getattr(self.header.acq_info.idx, label)).ravel() for label in KDIM_SORT_LABELS],
            axis=0,
        )
        sort_idx = torch.as_tensor(np.lexsort(acq_indices))  # torch has no lexsort as of pytorch 2.6 (March 2025)

        # Finally, reshape and sort the tensors in acqinfo and acqinfo.idx, and kdata.
        def sort(x: T) -> T:
            flat = cast(T, rearrange(expand(x), '... coils k2 k1 k0 -> (... k2 k1) coils k0'))
            return cast(
                T, rearrange(flat[sort_idx], '(other k2 k1) coils k0 -> other coils k2 k1 k0', k1=n_k1, k2=n_k2)
            )

        header = self.header.apply(lambda field: sort(field) if isinstance(field, torch.Tensor | Rotation) else field)
        data = sort(self.data)
        kz, ky, kx = (sort(t) for t in (self.traj.kz, self.traj.ky, self.traj.kx))
        traj = KTrajectory(kz, ky, kx, self.traj.grid_detection_tolerance, self.traj.repeat_detection_tolerance)
        return type(self)(header=header._reduce_repeats_(), data=data, traj=traj._reduce_repeats_())

    def squeeze(self, dim: int | Sequence[int] | None = None) -> Self:
        """Squeeze KData along the specified dimensions."""
        shape = self.shape
        n_dim = len(shape)
        if dim is None:
            dims_set = {i for i, size in enumerate(shape) if size == 1}
        else:
            dims_set = set(normalize_indices(n_dim, dim))
        if dims_set and n_dim - len(dims_set) < 5:
            warnings.warn(
                'Squeezing leaves fewer dimensions than the usual (*other, coil, k2, k1, k0).',
                stacklevel=2,
            )

        for d in dims_set:
            if d >= n_dim - 4:
                warnings.warn(
                    f'Squeezing removes the assumed {("coil", "k2", "k1", "k0")[d - (n_dim - 4)]} dimension. '
                    'This can cause misalignment of other dimensions with the assumed '
                    '(*other, coil, k2, k1, k0) alignment.',
                    stacklevel=2,
                )
        return super().squeeze(dim)

    def to_file(self, filename: FileOrPath) -> None:
        """Save KData as ISMRMRD dataset to file.

        Parameters
        ----------
        filename
            path to the ISMRMRD file or file object

        Raises
        ------
        `FileExistsError`
            If the file already exists. ISMRMRD would append to the existing data.
        """
        if isinstance(filename, str | PathLike) and Path(filename).exists():
            raise FileExistsError(f'{filename} already exists.')
        header = self.header.to_ismrmrd()
        header.acquisitionSystemInformation.receiverChannels = self.shape[-4]

        # For the k-space center of k1 and k2 we can only make an educated guess on where it is:
        # k-space point closest to 0
        encoding_limits = header.encoding[0].encodingLimits
        center_idx = self.traj.as_tensor(-1).abs().sum(dim=-1).argmin()
        encoding_limits.kspace_encoding_step_1.center = int(
            self.header.acq_info.idx.k1.broadcast_to(self.traj.shape).flatten()[center_idx]
        )
        encoding_limits.kspace_encoding_step_2.center = int(
            self.header.acq_info.idx.k2.broadcast_to(self.traj.shape).flatten()[center_idx]
        )

        # Vendors use different units for time stamps
        if self.header.vendor.lower() == 'osi2':
            convert_time_stamp = convert_time_stamp_to_osi2  # 1ms time steps
        else:
            convert_time_stamp = convert_time_stamp_to_siemens  # 2.5ms time steps

        flattened = self.rearrange('... coils k2 k1 k0 -> (... k2 k1) coils 1 1 k0')
        *n_other, n_coils, n_k2, n_k1, n_k0 = self.shape
        n_acquisitions = prod(n_other) * n_k2 * n_k1
        data = flattened.data.broadcast_to(n_acquisitions, n_coils, 1, 1, n_k0)
        if self.header.vendor.lower() == 'siemens':
            data = data.conj()  # Siemens assumes a fft to go from k-space to image space
        data = torch.view_as_real(data.to(torch.complex64).resolve_conj())
        data = rearrange(data, 'acquisitions coils 1 1 k0 real -> acquisitions (coils k0 real)')
        traj = flattened.traj.as_tensor(-1).flip(-1)  # zyx -> xyz
        traj = traj.broadcast_to(n_acquisitions, 1, 1, 1, n_k0, 3).flatten(1)

        acquisitions = np.empty(n_acquisitions, dtype=acquisition_dtype)
        head = acquisitions['head']
        head[:] = flattened.header.acq_info.to_ismrmrd_headers(convert_time_stamp)
        head['version'] = int(version('ismrmrd').split('.')[0])
        head['scan_counter'] = np.arange(n_acquisitions)
        head['number_of_samples'] = n_k0
        head['active_channels'] = head['available_channels'] = n_coils
        head['trajectory_dimensions'] = 3
        # The data and trajectory of each acquisition have a variable length in the ISMRMRD format.
        acquisitions['data'][:] = list(data.numpy(force=True))
        acquisitions['traj'][:] = list(traj.float().numpy(force=True))
        head['center_sample'] = np.abs(traj[:, ::3].numpy(force=True)).argmin(-1)

        with ismrmrd.Dataset(filename, 'dataset') as dataset:
            dataset.write_xml_header(header.toXML('utf-8'))
        with h5py.File(filename, 'r+') as file:
            file.create_dataset('dataset/data', data=acquisitions, maxshape=(None,))

    def to_bart(
        self,
        filename: str | Path,
        trajectory_filename: str | Path | None = None,
        *,
        other_dims: Sequence[BartDimension] | None = None,
    ) -> None:
        """Save k-space data as BART array.

        Data with integer trajectory coordinates (within `KTrajectory.grid_detection_tolerance`) is Cartesian.
        It is sorted into the encoding matrix with zeros at non-acquired positions.
        The k-space center is at index `n // 2`, matching BART's centered FFT.
        `(coils, k2, k1, k0)` are stored in the BART dimensions `COIL`, `PHS2`, `PHS1` and `READ`.

        Non-Cartesian data is saved as samples with `k0` in `PHS1`, the readouts `(k2 k1)` in `PHS2`
        and coils in `COIL`. The trajectory is saved to a second file with the components `(kx, ky, kz)`
        along `READ`, in units of 1/FOV, as used by `bart pics -t` and `bart nufft`.

        No meta data is saved.

        Parameters
        ----------
        filename
            A ``.cfl`` or ``.hdr`` suffix writes a ``.hdr``/``.cfl`` pair, a ``.ra`` suffix writes a single file.
        trajectory_filename
            File for the trajectory. Required for non-Cartesian data, must be `None` for Cartesian data.
        other_dims
            BART dimensions of the `other` dimensions, in tensor order, e.g.
            ``(BartDimension.TE, BartDimension.SLICE)``. `None` flattens all `other` dimensions
            into `BartDimension.BATCH`.
        """
        ks = (self.traj.kz, self.traj.ky, self.traj.kx)
        shape = torch.broadcast_shapes(self.data.shape, self.traj.shape)
        data = self.data.broadcast_to(shape)
        traj_shape = (*shape[:-4], 1, *shape[-3:])
        if all(((k - k.round()).abs() <= self.traj.grid_detection_tolerance).all() for k in ks):
            if trajectory_filename is not None:
                raise ValueError('Cartesian data is saved on the encoding matrix without a trajectory.')
            matrix = self.header.encoding_matrix.zyx
            index = torch.zeros(traj_shape, dtype=torch.int64, device=data.device)
            for k, n in zip(ks, matrix, strict=True):
                position = k.round().to(torch.int64) + n // 2
                if ((position < 0) | (position >= n)).any():
                    raise ValueError('K-space points lie outside of the encoding matrix.')
                index = index * n + position
            index = index.flatten(start_dim=-3)
            counts = torch.zeros(*index.shape[:-1], prod(matrix), dtype=torch.int32, device=index.device)
            if counts.scatter_add_(-1, index, torch.ones_like(index, dtype=torch.int32)).amax() > 1:
                raise ValueError('Repeated k-space points cannot be saved on the encoding matrix. Average them first.')
            data, index = torch.broadcast_tensors(data.flatten(start_dim=-3), index)
            grid = data.new_zeros(*data.shape[:-1], prod(matrix)).scatter_(-1, index, data)
            write_bart(filename, to_bart_layout(grid.unflatten(-1, matrix), BART_IMAGE_DIMS, other_dims))
            return

        if trajectory_filename is None:
            raise ValueError('A trajectory_filename is required for non-Cartesian data.')
        check_distinct_outputs(filename, trajectory_filename)
        data = rearrange(data, '... coils k2 k1 k0 -> ... coils (k2 k1) k0')
        traj = torch.stack([k.broadcast_to(traj_shape) for k in (self.traj.kx, self.traj.ky, self.traj.kz)], dim=-1)
        traj = rearrange(traj, '... 1 k2 k1 k0 xyz -> ... (k2 k1) k0 xyz')
        data = to_bart_layout(data, BART_NONCARTESIAN_DIMS, other_dims)
        traj = to_bart_layout(traj, BART_TRAJECTORY_DIMS, other_dims)
        write_bart(filename, data)
        write_bart(trajectory_filename, traj)

    def __repr__(self):
        """Representation method for KData class."""
        traj_info = '\n   '.join(repr(self.traj).splitlines())
        header_info = '\n   '.join(repr(self.header).splitlines())
        representation = '\n'.join(
            [
                super().__repr__().splitlines()[0],
                f'  data: {summarize_object(self.data)}',
                f'  traj: {traj_info}',
                f'  header:  {header_info}',
            ]
        )
        return representation

    @overload
    def compress_coils(
        self,
        n_compressed_coils: int,
        batch_dims: Sequence[int] | None = None,
        joint_dims: Sequence[int] | EllipsisType = ...,
        rotate: bool = False,
        return_compression_op: Literal[False] = False,
    ) -> Self: ...

    @overload
    def compress_coils(
        self,
        n_compressed_coils: int,
        batch_dims: Sequence[int] | None = None,
        joint_dims: Sequence[int] | EllipsisType = ...,
        rotate: bool = False,
        return_compression_op: Literal[True] = ...,
    ) -> tuple[Self, 'LinearOperator']: ...

    def compress_coils(
        self,
        n_compressed_coils: int,
        batch_dims: Sequence[int] | None = None,
        joint_dims: Sequence[int] | EllipsisType = ...,
        rotate: bool = False,
        return_compression_op: bool = False,
    ) -> Self | tuple[Self, 'LinearOperator']:
        """Reduce the number of coils based on a PCA compression.

        A PCA is carried out along the coil dimension and the n_compressed_coils virtual coil elements are selected. For
        more information on coil compression please see [BUE2007]_, [DON2008]_ and [HUA2008]_.

        Returns a copy of the data.

        Parameters
        ----------
        kdata
            K-space data
        n_compressed_coils
            Number of compressed coils
        batch_dims
            Dimensions which are treated as batched, i.e. separate coil compression matrizes (e.g. different slices).
            Default is to do one coil compression matrix for the entire k-space data. Only batch_dim or joint_dim can
            be defined. If batch_dims is not None then joint_dims has to be ...
        joint_dims
            Dimensions which are combined to calculate single coil compression matrix (e.g. k0, k1, contrast). Default
            is that all dimensions (except for the coil dimension) are joint_dims. Only batch_dim or joint_dim can
            be defined. If joint_dims is not ... batch_dims has to be None
        rotate
            Apply a varimax rotation to the compression matrix to distribute the signal more equally across the
            compressed coils.
        return_compression_op
            If True, return the compression operator used for compression along with the compressed data.

        Returns
        -------
            Copy of K-space data with compressed coils.
            (Optional) Compression operator used for compression along with the compressed data.

        Raises
        ------
        `ValueError`
            If both batch_dims and joint_dims are defined.
        `ValuerError`
            If coil dimension is part of joint_dims or batch_dims.

        References
        ----------
        .. [BUE2007] Buehrer M, Pruessmann KP, Boesiger P, Kozerke S (2007) Array compression for MRI with large coil
           arrays. MRM 57. https://doi.org/10.1002/mrm.21237
        .. [DON2008] Doneva M, Boernert P (2008) Automatic coil selection for channel reduction in SENSE-based parallel
           imaging. MAGMA 21. https://doi.org/10.1007/s10334-008-0110-x
        .. [HUA2008] Huang F, Vijayakumar S, Li Y, Hertel S, Duensing GR (2008) A software channel compression
           technique for faster reconstruction with many channels. MRM 26. https://doi.org/10.1016/j.mri.2007.04.010

        """
        from mr2.operators import CasoratiOp, PCACompressionOp

        coil_dim = normalize_index(self.data.ndim, -4)

        if n_compressed_coils > (n_current_coils := self.data.shape[coil_dim]):
            raise ValueError(
                f'Number of compressed coils ({n_compressed_coils}) cannot be greater '
                f'than the number of current coils ({n_current_coils}).'
            )

        if batch_dims is not None and joint_dims is not Ellipsis:
            raise ValueError('Either batch_dims or joint_dims can be defined not both.')

        if joint_dims is not Ellipsis:
            joint_dims_normalized = normalize_indices(self.data.ndim, joint_dims)
            if coil_dim in joint_dims_normalized:
                raise ValueError('Coil dimension must not be in joint_dims')
        else:
            batch_dims_normalized = normalize_indices(self.data.ndim, batch_dims)
            if coil_dim in batch_dims_normalized:
                raise ValueError('Coil dimension must not be in batch_dims')
            joint_dims_normalized = tuple(
                dim for dim in range(self.data.ndim) if dim not in batch_dims_normalized and dim != coil_dim
            )

        # Keep the coil and joint axes relative to the end when reusing the compression operator.
        to_pca_layout = CasoratiOp(
            dim=-4,
            domain_size=tuple(self.data.shape[d] for d in joint_dims_normalized),
            joint_dims=tuple(d - self.data.ndim for d in joint_dims_normalized),
        )
        (kdata_flattened,) = to_pca_layout(self.data)
        pca_compression_op = PCACompressionOp(data=kdata_flattened, n_components=n_compressed_coils, rotate=rotate)
        compression_op = to_pca_layout.H @ pca_compression_op @ to_pca_layout
        (kdata_coil_compressed,) = compression_op(self.data)
        del kdata_flattened

        kdata = type(self)(self.header.clone(), kdata_coil_compressed, self.traj.clone())
        if return_compression_op:
            return kdata, compression_op
        return kdata

    def prewhiten(self, knoise: KNoise | torch.Tensor, scale_factor: float | torch.Tensor = 1.0) -> Self:
        """Calculate noise prewhitening matrix and decorrelate coils.

        This is a convenience wrapper around :func:`mr2.algorithms.prewhiten_kspace`.

        Parameters
        ----------
        knoise
            Noise measurements. Either a KNoise object or a tensor of shape (coils, k0).
        scale_factor
            Square root is applied on the noise covariance matrix. Used to adjust for effective noise bandwidth
            and difference in sampling rate between noise calibration and actual measurement:
            ``scale_factor = (T_acq_dwell/T_noise_dwell)*NoiseReceiverBandwidthRatio``

        Returns
        -------
            Prewhitened copy of k-space data.
        """
        from mr2.algorithms.prewhiten_kspace import prewhiten_kspace

        if not isinstance(knoise, KNoise):
            if knoise.ndim == 2:
                knoise = rearrange(knoise, 'coils k0 -> 1 coils 1 1 k0')
            else:
                knoise = rearrange(knoise, '... coils k0 -> ... coils 1 1 k0')
            knoise = KNoise(knoise)

        whitened = prewhiten_kspace(self, knoise, scale_factor)
        return type(self)(whitened.header, whitened.data, whitened.traj)

    def apodize(
        self,
        width: float | SpatialDimension[float] | None = None,
        *,
        window: Literal['hann', 'gaussian'] = 'hann',
        radial: bool = False,
    ) -> Self:
        """Return a copy with a centered k-space window applied at trajectory coordinates.

        Suppressing high spatial frequencies smooths the reconstructed image and
        reduces ringing at the cost of spatial resolution. Weights are shared
        across coils, with unit gain at DC and no energy/noise normalization.
        Trajectory, header and acquisition metadata are copied unchanged.

        Parameters
        ----------
        width
            Full window width in trajectory units: one unit normally corresponds
            to one Cartesian encoding step, or ``1 / encoding_fov`` in spatial
            frequency. A scalar applies to all spatial directions; a
            `SpatialDimension` specifies z, y and x separately. Defaults to the
            header's encoding matrix sizes, independent of acquired sample count.
            All widths must be finite and positive.
        window
            ``'hann'`` has compact support of the specified width.
            ``'gaussian'`` uses width as its full width at half maximum,
            with no hard cutoff. See :func:`mr2.utils.filters.hann_window` and
            :func:`mr2.utils.filters.gaussian_window` for the formulas.
        radial
            If False, multiply the windows along kz, ky and kx (separable).
            If True, evaluate one window at the radius formed from coordinates
            scaled by their respective widths (ellipsoidal support for Hann).
            Gaussian weights coincide for both choices.

        Returns
        -------
            Apodized copy with the same dtype and device. Repeated data dimensions
            are reduced to singletons following the usual KData convention.
            Density compensation is not applied or modified.
        """
        widths: tuple[float, float, float]
        if width is None:
            widths = self.header.encoding_matrix.zyx
        elif isinstance(width, SpatialDimension):
            widths = width.zyx
        else:
            widths = (width, width, width)
        coordinates = tuple(
            coordinate.to(device=self.data.device, dtype=self.data.real.dtype)
            for coordinate in (self.traj.kz, self.traj.ky, self.traj.kx)
        )
        match window, radial:
            case 'hann', True:
                weight = radial_hann_window(coordinates, widths)
            case 'hann', False:
                weight = prod(
                    (hann_window(k, w) for k, w in zip(coordinates, widths, strict=True)),
                    start=self.data.real.new_ones(()),
                )
            case 'gaussian', _:
                weight = prod(
                    (gaussian_window(k, w) for k, w in zip(coordinates, widths, strict=True)),
                    start=self.data.real.new_ones(()),
                )
            case _:
                raise ValueError("window must be 'hann' or 'gaussian'.")
        return type(self)(self.header.clone(), self.data * weight, self.traj.clone())

    def remove_readout_os(self: Self) -> Self:
        """Remove any oversampling along the readout direction.

        Removes oversampling along the readout direction by cropping the data
        to the size of the reconstruction matrix in image space [GAD]_.

        Returns a copy of the data.

        Parameters
        ----------
        kdata
            K-space data

        Returns
        -------
            Copy of K-space data with oversampling removed.

        Raises
        ------
        `ValueError`
            If the recon matrix along x is larger than the encoding matrix along x.

        References
        ----------
        .. [GAD] Gadgetron https://github.com/gadgetron/gadgetron-python
        """
        from mr2.operators.FastFourierOp import FastFourierOp

        # Ratio of k0/x between encoded and recon space
        x_ratio = self.header.recon_matrix.x / self.header.encoding_matrix.x
        if x_ratio == 1:
            # If the encoded and recon space is the same we don't have to do anything
            return self
        elif x_ratio > 1:
            raise ValueError('Recon matrix along x should be equal or larger than encoding matrix along x.')

        # Starting and end point of image after removing oversampling
        start_cropped_readout = self.header.encoding_matrix.x // 2 - self.header.recon_matrix.x // 2
        end_cropped_readout = start_cropped_readout + self.header.recon_matrix.x

        def crop_readout(data_to_crop: torch.Tensor) -> torch.Tensor:
            # returns a cropped copy
            return data_to_crop[..., start_cropped_readout:end_cropped_readout].clone()

        # Transform to image space along readout, crop to reconstruction matrix size and transform back
        fourier_k0_op = FastFourierOp(dim=(-1,))
        (cropped_data,) = fourier_k0_op(crop_readout(*fourier_k0_op.H(self.data)))

        # Adapt trajectory
        ks = [self.traj.kz, self.traj.ky, self.traj.kx]
        # only cropped ks that are not broadcasted/singleton along k0
        cropped_ks = [crop_readout(k) if k.shape[-1] > 1 else k.clone() for k in ks]
        cropped_traj = KTrajectory(cropped_ks[0], cropped_ks[1], cropped_ks[2])

        # Adapt header parameters
        header = copy.deepcopy(self.header)
        header.encoding_matrix.x = cropped_data.shape[-1]
        header.encoding_fov.x = self.header.recon_fov.x

        return type(self)(header, cropped_data, cropped_traj)

    def partial_fourier(
        self: Self,
        dim: int = -2,
        method: Literal['pocs', 'homodyne'] = 'pocs',
        *,
        n_iterations: int = 10,
    ) -> Self:
        """Complete one Cartesian partial Fourier direction using trajectory-derived support.

        Requires separable Cartesian axes with shared sampling across batches
        and a contiguous acquired interval touching either edge.

        Parameters
        ----------
        dim
            Partial Fourier axis within ``(k2, k1, k0)``; accepts positive or negative indices.
        method
            ``'pocs'`` preserves acquired values; ``'homodyne'`` uses ramp weighting.
        n_iterations
            POCS iteration count; unused for homodyne.

        Returns
        -------
            KData with completed k-space, a full Cartesian trajectory and updated
            encoding indices. Metadata for synthesized lines inherits the nearest
            acquired line's values. The input is unchanged.
        """
        from mr2.algorithms.partial_fourier import homodyne, pocs
        from mr2.data.enums import TrajectoryType
        from mr2.operators.CartesianSamplingOp import CartesianSamplingOp

        data = self.data.expand(torch.broadcast_shapes(self.data.shape, self.traj.shape))
        axis = normalize_index(data.ndim, dim) - data.ndim
        if axis not in (-3, -2, -1):
            raise ValueError('dim must select one of the last three KData dimensions.')
        if method not in ('pocs', 'homodyne'):
            raise ValueError("method must be 'pocs' or 'homodyne'.")

        # Align metadata with the sorted grid, extending edge metadata to missing lines.
        indices = []
        coordinates = []
        for d, coord, size in zip(
            (-3, -2, -1), (self.traj.kz, self.traj.ky, self.traj.kx), self.header.encoding_matrix.zyx, strict=True
        ):
            if coord.numel() != coord.shape[d] or coord.shape[d] != data.shape[d]:
                raise ValueError('Trajectory must be separable and aligned with the Cartesian data axes.')
            values = coord.reshape(-1)
            if not torch.allclose(values, values.round(), atol=self.traj.grid_detection_tolerance, rtol=0):
                raise ValueError('Trajectory must lie on the integer Cartesian grid.')
            values = values.round()
            grid = torch.arange(size, device=coord.device, dtype=coord.dtype) - size // 2
            if values.min() < grid[0] or values.max() > grid[-1]:
                raise ValueError('Trajectory lies outside the encoding matrix.')
            sorted_values, order = values.sort()
            if (sorted_values.diff() == 0).any():
                raise ValueError('Repeated Cartesian coordinates are unsupported.')
            source = torch.searchsorted(sorted_values, grid).clamp(max=values.numel() - 1)
            indices.append(order[source])
            shape = [1] * data.ndim
            shape[d] = size
            coordinates.append(grid.reshape(shape))

        sampling = CartesianSamplingOp(self.header.encoding_matrix, self.traj)
        (grid_data,) = sampling.H(data)
        (mask,) = sampling.H(torch.ones_like(data.real[..., :1, :, :, :]))
        mask = mask.bool()
        if method == 'pocs':
            completed = pocs(grid_data, mask, (-3, -2, -1), axis, n_iterations=n_iterations)
        else:
            completed = homodyne(grid_data, mask, (-3, -2, -1), axis)
        if completed.shape[-3:] != self.header.encoding_matrix.zyx:
            raise ValueError('Trajectory must cover every non-partial encoded Cartesian axis.')

        header = copy.deepcopy(self.header)

        def extend_metadata(field: object) -> object:
            if isinstance(field, torch.Tensor | Rotation):
                for d, index in zip((-3, -2, -1), indices, strict=True):
                    if field.shape[d] > 1:
                        indexer: list[slice | torch.Tensor] = [slice(None)] * len(field.shape)
                        indexer[d] = index.to(field.device)
                        field = field[tuple(indexer)]
            return field

        header.acq_info.apply_(extend_metadata)
        header.trajectory_type = TrajectoryType.CARTESIAN
        for d, label in ((-3, 'k2'), (-2, 'k1')):
            size = completed.shape[d]
            shape = [1] * data.ndim
            shape[d] = size
            setattr(header.acq_info.idx, label, torch.arange(size, device=data.device).reshape(shape))
        trajectory = KTrajectory(coordinates[0], coordinates[1], coordinates[2])
        return type(self)(header, completed, trajectory)

    def select_other_subset(
        self: Self,
        subset_idx: torch.Tensor,
        subset_label: Literal['average', 'slice', 'contrast', 'phase', 'repetition', 'set'],
    ) -> Self:
        """Select a subset from the other dimension of KData.

        .. warning::
            This function will be deprecated in the future.

        Parameters
        ----------
        kdata
            K-space data `(other coils k2 k1 k0)`
        subset_idx
            Index which elements of the other subset to use, e.g. phase 0,1,2 and 5
        subset_label
            Name of the other label, e.g. phase

        Returns
        -------
            K-space data `(other_subset coils k2 k1 k0)`

        Raises
        ------
        `ValueError`
            If the subset indices are not available in the data
        """
        # Flatten multi-dimensional other
        n_other = self.data.shape[:-4]  # Assume that data is not broadcasted along other
        header = self.header.apply(
            lambda field: (
                rearrange(field.expand(*n_other, *field.shape[-4:]), '... coils k2 k1 k0->(...) coils k2 k1 k0')
                if isinstance(field, torch.Tensor | Rotation)
                else field
            )
        )
        traj = self.traj.as_tensor()
        traj = torch.broadcast_to(traj, (traj.shape[0], *self.data.shape[:-4], *traj.shape[-4:]))  # broadcast "other"
        traj = traj.flatten(start_dim=1, end_dim=-5)  # flatten "other" dimensions
        data = self.data.flatten(end_dim=-5)

        # Find elements in the subset
        label_idx = getattr(header.acq_info.idx, subset_label)
        if not all(el in torch.unique(label_idx) for el in subset_idx):
            raise ValueError('Subset indices are outside of the available index range')
        other_idx = torch.cat([torch.where(idx == label_idx[:, 0, 0, 0, 0])[0] for idx in subset_idx], dim=0)

        # Select subset
        header.acq_info.apply_(lambda field: field[other_idx] if isinstance(field, torch.Tensor | Rotation) else field)
        data = data[other_idx]
        traj = traj[:, other_idx]
        return type(self)(header, data, type(self.traj).from_tensor(traj))
