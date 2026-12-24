"""MR image data header (IHeader) dataclass."""

import dataclasses
import datetime as dt
import re
from collections.abc import Callable, Sequence
from dataclasses import field
from datetime import datetime, time
from typing import cast

import numpy as np
import torch
from einops import rearrange
from pydicom.dataset import Dataset
from pydicom.tag import Tag, TagType
from typing_extensions import Self, TypeVar

from mr2.data.AcqInfo import AcqIdx, PhysiologyTimestamps
from mr2.data.Dataclass import Dataclass
from mr2.data.KHeader import KHeader
from mr2.data.Rotation import Rotation
from mr2.data.SpatialDimension import SpatialDimension
from mr2.utils.reduce_repeat import reduce_repeat
from mr2.utils.reshape import unsqueeze_right
from mr2.utils.unit_conversion import deg_to_rad, mm_to_m, ms_to_s


def _int_factory() -> torch.Tensor:
    return torch.zeros(1, 1, 1, 1, 1, dtype=torch.int64)  # other, coil, z, y, x


def parse_datetime(datetime_str: str) -> datetime:
    """Parse datetime string with or without timezone information.

    Parameters
    ----------
    datetime_str
        Datetime string which may has timezone information.

    Returns
    -------
        Datetime
    """
    fmt = '%Y%m%d%H%M%S'
    if '.' in datetime_str:
        fmt += '.%f'
    if re.search(r'([+-]\d{2}:?\d{2}|Z)$', datetime_str):
        fmt += '%z'
    return datetime.strptime(datetime_str, fmt).replace(tzinfo=None)


T = TypeVar('T')


def get_items(datasets: Sequence[Dataset], name: TagType, target_type: Callable[..., T]) -> list[T]:
    """Get a flattened list of converted items from each dataset for a given name or Tag.

    Parameters
    ----------
    name
        The name or tag to filter items.
    datasets
        The datasets to extract the items from.
    target_type
        The target type to convert the items into.

    Returns
    -------
        A list of converted items.
    """
    return [
        target_type(item.value)
        for ds in datasets
        for item in ds.iterall()
        if (item.tag == Tag(name)) and item.value is not None
    ]


def try_reduce_repeat(value: T) -> T:
    """Replace dimensions by singleton if possible, raise exception if spatial or coil dimension remains."""
    # TODO: Should be replaced by the CheckDataMixin and ReduceRepeatMixin
    match value:
        case torch.Tensor():
            tensor = reduce_repeat(value, 1e-6)
            if tensor.shape[-4:].numel() == 1:
                return cast(T, tensor)
        case Rotation():
            tensor = value.as_matrix()
            tensor = reduce_repeat(tensor, 1e-4, range(tensor.ndim - 1))
            if tensor.shape[-5:-2].numel() == 1:
                return cast(T, Rotation.from_matrix(tensor))
        case SpatialDimension():
            spatialdimension = value.apply(lambda x: reduce_repeat(x, 1e-6))
            if spatialdimension.shape[-4:].numel() == 1:
                return cast(T, spatialdimension)
        case list():
            return cast(T, list(value))
        case _:
            raise NotImplementedError('Unsupported Type')

    raise ValueError(f'Dimension mismatch. Spatial or coil dimension should be reduced to a single value. {value}')


class ImageIdx(Dataclass):
    """Indices for each slice or volume.

    The different counters describe the use of each slice or volume in the image data.
    See MRD Image specification for more information.

    References
    ----------
    .. [1] MRD Image Specification
       https://ismrmrd.readthedocs.io/en/latest/mrd_image_data.html
    """

    average: torch.Tensor = field(default_factory=_int_factory)
    """Signal average."""

    slice: torch.Tensor = field(default_factory=_int_factory)
    """Slice number (multi-slice 2D)."""

    contrast: torch.Tensor = field(default_factory=_int_factory)
    """Echo number in multi-echo."""

    phase: torch.Tensor = field(default_factory=_int_factory)
    """Cardiac phase."""

    repetition: torch.Tensor = field(default_factory=_int_factory)
    """Counter in repeated/dynamic acquisitions."""

    set: torch.Tensor = field(default_factory=_int_factory)
    """Sets of different preparation, e.g. flow encoding, diffusion weighting."""

    user0: torch.Tensor = field(default_factory=_int_factory)
    """User index 0."""

    user1: torch.Tensor = field(default_factory=_int_factory)
    """User index 1."""

    user2: torch.Tensor = field(default_factory=_int_factory)
    """User index 2."""

    user3: torch.Tensor = field(default_factory=_int_factory)
    """User index 3."""

    user4: torch.Tensor = field(default_factory=_int_factory)
    """User index 4."""

    user5: torch.Tensor = field(default_factory=_int_factory)
    """User index 5."""

    user6: torch.Tensor = field(default_factory=_int_factory)
    """User index 6."""

    user7: torch.Tensor = field(default_factory=_int_factory)
    """User index 7."""

    @classmethod
    def from_acqidx(cls, idx: AcqIdx) -> Self:
        """Create ImageIdx object from AcqIdx object.

        This copies the indices except k1 and k2, which are not used in the image header.

        Parameters
        ----------
        idx
            Acquisition indices.
        """
        return cls(
            average=try_reduce_repeat(idx.average),
            slice=try_reduce_repeat(idx.slice),
            contrast=try_reduce_repeat(idx.contrast),
            phase=try_reduce_repeat(idx.phase),
            repetition=try_reduce_repeat(idx.repetition),
            set=try_reduce_repeat(idx.set),
            user0=try_reduce_repeat(idx.user0),
            user1=try_reduce_repeat(idx.user1),
            user2=try_reduce_repeat(idx.user2),
            user3=try_reduce_repeat(idx.user3),
            user4=try_reduce_repeat(idx.user4),
            user5=try_reduce_repeat(idx.user5),
            user6=try_reduce_repeat(idx.user6),
            user7=try_reduce_repeat(idx.user7),
        )


class IHeader(Dataclass):
    """MR image data header."""

    resolution: SpatialDimension[float]
    """Pixel spacing [m/px]."""

    te: list[float] | torch.Tensor = field(default_factory=list)
    """Echo time [s]."""

    ti: list[float] | torch.Tensor = field(default_factory=list)
    """Inversion time [s]."""

    fa: list[float] | torch.Tensor = field(default_factory=list)
    """Flip angle [rad]."""

    tr: list[float] | torch.Tensor = field(default_factory=list)
    """Repetition time [s]."""

    _misc: dict = dataclasses.field(default_factory=dict)
    """Dictionary with miscellaneous parameters."""

    position: SpatialDimension[torch.Tensor] = field(
        default_factory=lambda: SpatialDimension(  # other, coil, z, y, x
            torch.zeros(1, 1, 1, 1, 1),
            torch.zeros(1, 1, 1, 1, 1),
            torch.zeros(1, 1, 1, 1, 1),
        )
    )
    """Center of the image or volume [m]"""

    orientation: Rotation = field(default_factory=lambda: Rotation.identity((1, 1, 1, 1, 1)))
    """Orientation of the image or volume"""

    patient_table_position: SpatialDimension[torch.Tensor] = field(
        default_factory=lambda: SpatialDimension(  # other, coil, z, y, x
            torch.zeros(1, 1, 1, 1, 1),
            torch.zeros(1, 1, 1, 1, 1),
            torch.zeros(1, 1, 1, 1, 1),
        )
    )
    """Offset position of the patient table [m]"""

    acquisition_time_stamp: torch.Tensor = field(default_factory=lambda: torch.zeros(1, 1, 1, 1, 1))
    """Clock time stamp of the slice or volume [s]"""

    physiology_time_stamps: PhysiologyTimestamps = field(default_factory=PhysiologyTimestamps)
    """Time stamps relative to physiological triggering, e.g. ECG [s]."""

    idx: ImageIdx = field(default_factory=ImageIdx)
    """Image Counters. For each slice or volume, describe its use."""

    datetime: dt.datetime | None = None
    """Date and time the image."""

    @classmethod
    def from_kheader(cls, header: KHeader) -> Self:
        """Create IHeader object from KHeader object.

        Parameters
        ----------
        header
            MR raw data header (KHeader) containing required meta data.
        """
        resolution = header.recon_fov / header.recon_matrix

        # TODO: how to deal with different values for each acquisition?
        return cls(
            resolution=resolution,
            te=try_reduce_repeat(header.te),
            ti=try_reduce_repeat(header.ti),
            fa=try_reduce_repeat(header.fa),
            tr=try_reduce_repeat(header.tr),
            orientation=try_reduce_repeat(header.acq_info.orientation),
            position=try_reduce_repeat(header.acq_info.position.apply(lambda x: x)),
            patient_table_position=try_reduce_repeat(header.acq_info.patient_table_position.apply(lambda x: x)),
            acquisition_time_stamp=try_reduce_repeat(header.acq_info.acquisition_time_stamp.mean((-1, -2, -3), True)),
            physiology_time_stamps=PhysiologyTimestamps(
                try_reduce_repeat(header.acq_info.physiology_time_stamps.timestamp0.mean((-1, -2, -3), True)),
                try_reduce_repeat(header.acq_info.physiology_time_stamps.timestamp1.mean((-1, -2, -3), True)),
                try_reduce_repeat(header.acq_info.physiology_time_stamps.timestamp2.mean((-1, -2, -3), True)),
            ),
            idx=ImageIdx.from_acqidx(header.acq_info.idx),
            datetime=header.datetime,
        )

    @classmethod
    def from_dicom(cls, *dataset: Dataset) -> Self:
        """Read DICOM files and return IHeader object.

        Parameters
        ----------
        dataset
            one or multiple dataset objects containing the DICOM data.
        """
        # Ensure datasets are consistently single-frame or multi-frame 2D/3D
        number_of_frames = get_items(dataset, 'NumberOfFrames', int)
        if len(set(number_of_frames)) > 1:
            raise ValueError('Only DICOM files with the same number of frames can be stacked.')

        mr_acquisition_type = get_items(dataset, 'MRAcquisitionType', str)
        if len(set(mr_acquisition_type)) > 1:
            raise ValueError('Only DICOM files with the same MRAcquisitionType can be stacked.')

        pixel_spacing = get_items(dataset, 'PixelSpacing', lambda x: [float(val) for val in x])
        if not pixel_spacing or len(np.unique(torch.tensor(pixel_spacing), axis=0)) > 1:
            raise ValueError('Pixel spacing needs to be defined and the same for all.')

        slice_thickness = get_items(dataset, 'SliceThickness', float)
        if len(set(slice_thickness)) != 1:
            raise ValueError('Slice thickness needs to be defined and the same for all.')

        # The only mandatory field
        resolution = SpatialDimension(
            z=slice_thickness[0],
            y=pixel_spacing[0][1],
            x=pixel_spacing[0][0],
        ).apply_(mm_to_m)

        is_3d = number_of_frames and number_of_frames[0] > 1 and mr_acquisition_type and mr_acquisition_type[0] == '3D'
        num_slices = number_of_frames[0] if number_of_frames and is_3d else 1

        header = cls(resolution=resolution)

        def get_values(tag: str, parse: Callable = float, expand_frames: bool = False) -> list:
            """Get one value per volume (3D) or all values (2D), optionally at least one for each frame."""
            result = []
            for ds in dataset:
                values = get_items([ds], tag, parse)
                if is_3d:
                    values = values[:1]
                elif expand_frames and len(values) == 1:  # one value for all frames
                    values = values * int(ds.get('NumberOfFrames') or 1)
                result.extend(values)
            return result

        if fa := get_values('FlipAngle'):
            header.fa = deg_to_rad(try_reduce_repeat(fa))
        if ti := get_values('InversionTime'):
            header.ti = ms_to_s(try_reduce_repeat(ti))
        if tr := get_values('RepetitionTime'):
            header.tr = ms_to_s(try_reduce_repeat(tr))
        # Some scanners use 'EchoTime', some use 'EffectiveEchoTime'
        if not (te_ms := get_values('EchoTime')):
            te_ms = get_values('EffectiveEchoTime')
        if te_ms:
            header.te = ms_to_s(try_reduce_repeat(te_ms))

        # Dicom orientation is described by two vectors in the format (x1, y1, z1, x2, y2, z2)
        if dcm_orientation := get_values('ImageOrientationPatient', lambda x: [np.float32(val) for val in x], True):
            directions = torch.tensor(dcm_orientation).reshape(-1, 1, 1, 1, 1, 6)
            phase_direction, readout_direction = directions.chunk(2, dim=-1)
            # Calculate third basis vector by cross product
            slice_direction = torch.cross(readout_direction, phase_direction, dim=-1)  # contains (x3, y3, z3)
            # Get orientation from basis vectors, mr2 order: z, y, x
            header.orientation = Rotation.from_directions(
                SpatialDimension.from_array_xyz(slice_direction),
                SpatialDimension.from_array_xyz(phase_direction),
                SpatialDimension.from_array_xyz(readout_direction),
            )

        # Get dicom position: Pixel with index (0, 0, 0) for (x, y, z), i.e. voxel center in the upper left corner
        positions = get_items(dataset, 'ImagePositionPatient', lambda x: [np.float32(val) for val in x])
        if not is_3d:  # a file can have one position for all frames
            positions = get_values('ImagePositionPatient', lambda x: [np.float32(val) for val in x], True)
        if positions:
            dcm_position = SpatialDimension.from_array_xyz(positions)
            # Get shift and apply orientation
            n_rows = get_items(dataset, 'Rows', int)[0]
            n_cols = get_items(dataset, 'Columns', int)[0]
            shift_rotated = SpatialDimension.from_array_xyz(torch.zeros(3))
            if n_rows and n_cols:
                # Get shift in [m]
                shift = resolution * SpatialDimension(x=n_rows, y=n_cols, z=0) / 2
                # Get the shift vector for image position by applying the fov rotation
                shift_rotated = header.orientation(shift)

            # Get dicom image position in [m] and apply shift defined in [m]
            dcm_position = dcm_position.rearrange('(other z) -> other 1 z 1 1', z=num_slices)
            position = dcm_position.apply(mm_to_m) + shift_rotated
            if is_3d and num_slices > 1:
                slices = torch.arange(num_slices).reshape(1, 1, -1, 1, 1)
                z_shift = header.orientation.as_directions()[0] * (slices - num_slices / 2) * resolution.z
                position = position - z_shift
            header.position = position

        # Calculate acquisition time stamps in s according to the reference time 0:00 am
        if frame_time_dt := get_values('FrameReferenceDateTime', parse_datetime, True):
            t0 = datetime.combine(frame_time_dt[0].date(), time(0, 0))
            time_stamp = torch.tensor([(ft - t0).total_seconds() for ft in frame_time_dt])
            header.acquisition_time_stamp = unsqueeze_right(time_stamp, 4)

        if dcm_cardiac_trigger := get_items(dataset, 'NominalCardiacTriggerDelayTime', float):
            header.physiology_time_stamps = PhysiologyTimestamps(
                timestamp1=unsqueeze_right(ms_to_s(torch.tensor(dcm_cardiac_trigger)), 4)
            )

        # The in stack position accounts for the slice position for multi-file data with cardiac phases,
        # as well as for single file dicom with multiple slices. Index is reduced by 1 to start indexing at 0.
        if phase_idx := get_items(dataset, 'TemporalPositionIndex', int):
            phase_idx_tensor = torch.tensor(try_reduce_repeat(phase_idx)) - 1
            header.idx.phase = rearrange(phase_idx_tensor, '(other z) -> other 1 z 1 1', z=num_slices)
        if slice_idx := get_items(dataset, 'InStackPositionNumber', int):
            slice_idx_tensor = torch.tensor(try_reduce_repeat(slice_idx)) - 1
            header.idx.slice = rearrange(slice_idx_tensor, '(other z) -> other 1 z 1 1', z=num_slices)

        return header
