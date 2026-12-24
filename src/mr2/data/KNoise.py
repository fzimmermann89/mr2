"""MR noise measurements class."""

from collections.abc import Callable
from os import PathLike
from pathlib import Path
from typing import BinaryIO, cast
from xml.etree import ElementTree as ET

import h5py
import ismrmrd
import torch
from einops import repeat
from typing_extensions import Self

from mr2.data.acq_filters import is_noise_acquisition
from mr2.data.Dataclass import Dataclass
from mr2.data.kspace_io import KSpaceFormat, detect_file_format, read_ismrmrd_stream
from mr2.data.twix import read_twix
from mr2.utils.typing import FileOrPath


class KNoise(Dataclass, auto_reduce_repeats=False):
    """MR raw data / k-space data class for noise measurements."""

    data: torch.Tensor
    """K-space data of noise measurements. Shape `(*other coils k2 k1 k0)`"""

    @classmethod
    def from_file(
        cls,
        filename: FileOrPath | BinaryIO,
        dataset_idx: int = -1,
        acquisition_filter_criterion: Callable[[ismrmrd.Acquisition], bool] = is_noise_acquisition,
        *,
        file_format: KSpaceFormat | None = None,
    ) -> Self:
        """Load noise from MR2, Siemens Twix or ISMRMRD HDF5 and stream data.

        Siemens samples are conjugated as in KData. Noise retains the full readout.

        Parameters
        ----------
        filename
            Input path or binary file. Twix requires a path.
        dataset_idx
            Dataset or measurement index. Defaults to the last.
        acquisition_filter_criterion
            Select noise acquisitions by default.
        file_format
            Override detection. Use 'ismrmrd-stream' for a binary stream object.
        """
        if file_format is None:
            file_format = detect_file_format(filename)
        if file_format == 'mr2':
            return super().from_file(filename)
        if file_format == 'twix':
            if not isinstance(filename, (str, PathLike)):
                raise TypeError('Twix input requires a filesystem path.')
            _, scans = read_twix(
                Path(filename), measurement=dataset_idx, acquisition_filter_criterion=acquisition_filter_criterion
            )
            acquisitions = list(scans)
            vendor: str | None = 'Siemens'
        elif file_format == 'ismrmrd-stream':
            header, acquisitions = read_ismrmrd_stream(
                cast(str | PathLike | BinaryIO, filename), dataset_idx, acquisition_filter_criterion
            )
            system = header.acquisitionSystemInformation
            vendor = system.systemVendor if system else None
        elif file_format == 'ismrmrd-hdf5':
            with h5py.File(filename, 'r') as hdf5_file:
                file = ismrmrd.file.Folder(hdf5_file)
                name = list(file.keys())[dataset_idx]
                ds = file[name]
                # Noise needs only the vendor. Older files can lack required imaging fields.
                vendor = None
                if ds.has_header():
                    root = ET.fromstring(hdf5_file[name]['xml'][0])  # noqa: S314
                    vendor = root.findtext('{*}acquisitionSystemInformation/{*}systemVendor')
                acquisitions = [acq for acq in ds.acquisitions[:] if acquisition_filter_criterion(acq)]
        else:
            raise ValueError(f'Unsupported noise file format {file_format!r}.')
        if len(acquisitions) == 0:
            raise ValueError(f'No noise measurements found in {filename}')
        noise_data = torch.stack([torch.as_tensor(acq.data, dtype=torch.complex64) for acq in acquisitions])

        if (vendor or '').lower() == 'siemens':
            noise_data = noise_data.conj_physical()

        # Reshape to standard dimensions
        noise_data = repeat(noise_data, '... coils k0->... coils k2 k1 k0', k1=1, k2=1)

        return cls(noise_data)
