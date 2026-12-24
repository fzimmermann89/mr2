"""Shared k-space format detection and ISMRMRD stream reading."""

from collections import deque
from collections.abc import Callable, Generator
from contextlib import contextmanager, nullcontext
from os import PathLike
from pathlib import Path
from typing import BinaryIO, Literal, cast

import h5py
import ismrmrd
import ismrmrd.serialization

from mr2.data.acq_filters import FLAG_FILTERS
from mr2.data.bruker import is_bruker_scan
from mr2.data.Dataclass import Dataclass
from mr2.data.twix import is_twix_file
from mr2.utils.typing import FileOrPath

KSpaceFormat = Literal['mr2', 'ismrmrd-hdf5', 'ismrmrd-stream', 'twix', 'bruker']


def detect_file_format(filename: FileOrPath | BinaryIO) -> KSpaceFormat:
    """Detect the input format used by KData and KNoise.

    File objects are assumed to contain HDF5. Unrecognized regular files
    default to ISMRMRD streams. Detection does not validate the data.
    """
    if isinstance(filename, (str, PathLike)):
        path = Path(filename)
        if not path.exists():
            raise FileNotFoundError(path)
        if not h5py.is_hdf5(path):
            if is_bruker_scan(path):
                return 'bruker'
            if is_twix_file(path):
                return 'twix'
            if path.is_dir():
                raise ValueError(f'Expected a Bruker scan directory with acqp, method and fid or rawdata.job0: {path}')
            return 'ismrmrd-stream'
    return 'mr2' if Dataclass._is_mr2_file(filename) else 'ismrmrd-hdf5'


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


def read_ismrmrd_stream(
    filename: str | PathLike | BinaryIO,
    dataset_idx: int,
    criterion: Callable[[ismrmrd.Acquisition], bool] | None = None,
) -> tuple[ismrmrd.xsd.ismrmrdHeader, list[ismrmrd.Acquisition]]:
    """Select one measurement, retaining only matching acquisitions."""
    trailing: deque[tuple[ismrmrd.xsd.ismrmrdHeader, list[ismrmrd.Acquisition]]] = deque(
        maxlen=-dataset_idx if dataset_idx < 0 else 1
    )
    # For negative indices the selected measurement is unknown until CLOSE.
    # Only call custom predicates on the measurement the caller requested.
    defer_filter = dataset_idx < 0 and criterion not in FLAG_FILTERS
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
                if index < dataset_idx:
                    continue
                if defer_filter or criterion is None or criterion(obj):
                    acquisitions.append(obj)
        else:
            if header is not None:
                trailing.append((header, acquisitions))
            if not trailing:
                raise ValueError('No ISMRMRD header found in stream.')
            if dataset_idx > index or (dataset_idx < 0 and len(trailing) < -dataset_idx):
                raise IndexError('ISMRMRD measurement index out of range.')
    header, acquisitions = trailing[0]
    if defer_filter and criterion is not None:
        acquisitions = list(filter(criterion, acquisitions))
    return header, acquisitions
