"""Brainweb Phantom."""

import concurrent.futures
import gzip
import io
import re
import time
from collections.abc import Sequence
from os import PathLike
from pathlib import Path
from typing import Literal

import h5py
import numpy as np
import platformdirs
import requests
import torch
from tqdm import tqdm

from mr2.phantoms.tissue_phantom import resample_fractions

OVERVIEW_URL = 'http://brainweb.bic.mni.mcgill.ca/brainweb/anatomic_normal_20.html'
URL_TEMPLATE = (
    'http://brainweb.bic.mni.mcgill.ca/cgi/brainweb1?'
    'do_download_alias=subject{subject}_{c}'
    '&format_value=raw_short'
    '&zip_value=gnuzip'
    '&download_for_real=%5BStart+download%21%5D'
)

# includes background
ALL_CLASSES = ('bck', 'skl', 'gry', 'wht', 'csf', 'mrw', 'dura', 'fat', 'fat2', 'mus', 'm-s', 'ves')  # typos: ignore
VERSION = 2
# ~/.cache/mr2/brainweb on Linux, %AppData%\Local\mr2\brainweb on Windows
CACHE_DIR_BRAINWEB = Path(platformdirs.user_cache_dir('mr2')) / 'brainweb'
TClassNames = Literal['skl', 'gry', 'wht', 'csf', 'mrw', 'dura', 'fat', 'fat2', 'mus', 'm-s', 'ves']  # typos: ignore
BRAINWEBSHAPE = (362, 434, 362)


def download_brainweb(
    output_directory: str | PathLike = CACHE_DIR_BRAINWEB,
    workers: int = 4,
    progress: bool = False,
    compress: bool = False,
    n_files: int = 20,
) -> None:
    """Download Brainweb data.

    Parameters
    ----------
    output_directory
        Directory to save the data.
    workers
        Number of parallel downloads.
    progress
        Show progress bar.
    compress
        Use compression for HDF5 files. Saves disk space but might slow down (or speed up) access,
        depending on the system and access pattern.
    n_files
        Number of files to download. Can be used to download only a subset of the files.
        Cannot be greater than 20.
    """
    if n_files > 20:
        raise ValueError('Cannot download more than 20 files.')

    def load_file(
        url: str,
        timeout: float = 60,
        max_retries: int = 3,
        retry_delay: float = 30,
    ) -> bytes:
        """Load url content with retries for network errors."""
        for attempt in range(max_retries):
            try:
                response = requests.get(url, timeout=timeout)
                response.raise_for_status()
                return response.content
            except requests.exceptions.RequestException:
                if attempt == max_retries - 1:
                    break
                time.sleep(retry_delay)
        raise ConnectionError(f'Failed to download {url} after {max_retries} attempts.')

    def unpack(data: bytes, dtype: np.typing.DTypeLike, shape: Sequence[int]) -> np.ndarray:
        """Unpack gzipped data."""
        return np.frombuffer(gzip.open(io.BytesIO(data)).read(), dtype=dtype).reshape(shape)

    def norm_(values: list[np.ndarray]) -> np.ndarray:
        """Normalize values to sum to 1 and convert to uint8."""
        for i, x in enumerate(values):
            # signed arithmetic, as the uint16 values would wrap around below the offset
            values[i] = np.clip(x.astype(np.int32) - np.min(x[50]), 0, 4096)
        sum_values = sum(values)
        values.pop(ALL_CLASSES.index('bck'))  # typos: ignore
        for i, x in enumerate(values):
            x = np.divide(x, sum_values, out=np.zeros_like(x, dtype=float), where=sum_values != 0)
            x[sum_values == 0] = 0
            x = (x * (2**8 - 1)).astype(np.uint8)
            values[i] = x
        return np.stack(values, -1)

    def download_subject(subject: str, outfilename: Path, workers: int, progressbar: tqdm) -> None:
        """Download and process all class files for a single subject asynchronously."""
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {executor.submit(load_file, URL_TEMPLATE.format(subject=subject, c=c)): c for c in ALL_CLASSES}

            downloaded_data = {}
            for future in concurrent.futures.as_completed(futures):
                c = futures[future]
                downloaded_data[c] = future.result()
                progressbar.update(1)

        values = norm_([unpack(downloaded_data.pop(c), shape=BRAINWEBSHAPE, dtype=np.uint16) for c in ALL_CLASSES])

        with h5py.File(outfilename, 'w') as f:
            f.create_dataset(
                'classes',
                values.shape,
                dtype=values.dtype,
                data=values,
                chunks=(4, 4, 4, values.shape[-1]) if compress else None,
                compression='lzf' if compress else None,
            )
            f.attrs['classnames'] = [c for c in ALL_CLASSES if c != 'bck']  # typos: ignore
            f.attrs['subject'] = int(subject)
            f.attrs['version'] = VERSION

    page = requests.get(OVERVIEW_URL, timeout=5)
    subjects = re.findall(r'option value=(\d*)>', page.text)[:n_files]
    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)

    totalsteps = len(subjects) * len(ALL_CLASSES)
    with tqdm(total=totalsteps, desc='Downloading Brainweb data', disable=not progress) as progressbar:
        for subject in subjects:
            outfilename = output_directory / f's{subject}.h5'
            if outfilename.exists():
                with h5py.File(outfilename, 'r') as f:
                    if (
                        f.attrs.get('version', 0) == VERSION
                        and f.attrs.get('subject', 0) == int(subject)
                        and (not compress or f['classes'].compression == 'lzf')
                    ):
                        # file is already downloaded and up to date
                        progressbar.update(len(ALL_CLASSES))
                        continue
            download_subject(subject, outfilename, workers, progressbar)


class BrainwebFractions(torch.utils.data.Dataset):
    """Dataset of BrainWeb tissue fractions.

    Returns the fuzzy tissue fractions of the 20 normal BrainWeb anatomical models [AubertBroche2006]_ as uint8
    (255 is a fraction of 1), either as whole volumes or as slabs. Use `~mr2.phantoms.TissuePhantomAugmentation` to
    turn a batch of fractions into a `~mr2.phantoms.TissuePhantom` with tissue properties and fields.

    The classes are skull (`skl`), grey matter (`gry`), white matter (`wht`), cerebrospinal fluid (`csf`),
    bone marrow (`mrw`), dura (`dura`), fat (`fat`), fat and tissue (`fat2`), muscle (`mus`),
    muscle and skin (`m-s`) and vessels (`ves`). The remainder is air.

    References
    ----------
    .. [AubertBroche2006] Aubert-Broche, B., Griffin, M., Pike, G.B., Evans, A.C., & Collins, D.L. (2006).
       Twenty New Digital Brain Phantoms for Creation of Validation Image Data Bases.
       IEEE Transactions on Medical Imaging, 25 (11), 1410-1416. https://doi.org/10.1109/TMI.2006.883453
    """

    @staticmethod
    def download(
        output_directory: str | PathLike = CACHE_DIR_BRAINWEB,
        workers: int = 4,
        progress: bool = False,
        compress: bool = False,
    ) -> None:
        """Download Brainweb data.

        Parameters
        ----------
        output_directory
            Directory to save the data.
        workers
            Number of parallel downloads.
        progress
            Show progress bar.
        compress
            Use compression for HDF5 files. Saves disk space but might slow down or speed up access,
            depending on the file system and access pattern.
        """
        download_brainweb(output_directory, workers, progress, compress)

    def __init__(
        self,
        folder: str | PathLike = CACHE_DIR_BRAINWEB,
        slab_thickness: int | None = None,
        orientation: Literal['axial', 'coronal', 'sagittal'] | Sequence[Literal['axial', 'coronal', 'sagittal']] = (
            'axial',
            'coronal',
            'sagittal',
        ),
        skip_slices: tuple[tuple[int, int], tuple[int, int], tuple[int, int]] = ((80, 80), (100, 100), (100, 100)),
        step: int = 1,
        downsample: int = 1,
    ) -> None:
        """Initialize the dataset.

        Parameters
        ----------
        folder
            Folder with Brainweb data as HDF5 files, see `download_brainweb`.
        slab_thickness
            `None` to return whole volumes, one per subject. Otherwise, the number of slices of each slab
            (1 for single slices), at the stored resolution.
        orientation
            Orientation of the slabs. The slab normal becomes the first spatial axis (z) of the output.
            Ignored for whole volumes.
        skip_slices
            Number of slices to skip at the beginning and end for axial, coronal and sagittal slabs.
        step
            Step between the first slices of consecutive slabs.
        downsample
            Factor of conservative downsampling (volume-weighted averaging) along each axis.
            BrainWeb is stored at 0.5 mm, so 2 gives 1 mm voxels.
        """
        self.files = sorted(Path(folder).glob('s??.h5'))
        if not self.files:
            raise FileNotFoundError(f'No files found in {folder}.')
        if downsample < 1 or step < 1:
            raise ValueError('downsample and step must be positive.')
        if slab_thickness is not None and slab_thickness < 1:
            raise ValueError('slab_thickness must be positive or None.')
        self.slab_thickness = slab_thickness
        self.downsample = downsample
        for fn in self.files:
            with h5py.File(fn) as f:
                if f.attrs.get('version', 0) != VERSION:
                    raise ValueError(
                        f'{fn} was created by an older version of mr2. Download again with BrainwebFractions.download.'
                    )
        with h5py.File(self.files[0]) as f:
            self.classnames = tuple(str(c) for c in f.attrs['classnames'])

        if isinstance(orientation, str):
            orientation = [orientation]
        elif len(orientation) != len(set(orientation)):
            raise ValueError('Orientations must be unique.')
        try:
            axes = [{'axial': 0, 'coronal': 1, 'sagittal': 2}[o] for o in orientation]
        except KeyError:
            raise ValueError(f'Invalid orientation: {orientation}.') from None

        self._items: list[tuple[Path, int, int]] = []
        if slab_thickness is None:
            self._items = [(fn, 0, 0) for fn in self.files]
            return
        for axis in axes:
            skip_start, skip_end = skip_slices[axis]
            for fn in self.files:
                with h5py.File(fn) as f:
                    n_slices = f['classes'].shape[axis]
                starts = range(skip_start, n_slices - skip_end - slab_thickness + 1, step)
                self._items.extend((fn, axis, start) for start in starts)
        if not self._items:
            raise FileNotFoundError(f'After skipping {skip_slices} slices, no slabs are left.')

    def __len__(self) -> int:
        """Get the number of volumes or slabs."""
        return len(self._items)

    def __getitem__(self, index: int) -> torch.Tensor:
        """Get the fractions of one volume or slab.

        Returns
        -------
            Fractions `(classes, z, y, x)` as uint8, 255 is a fraction of 1.
        """
        file_path, axis, start = self._items[index]
        with h5py.File(file_path) as file:
            if self.slab_thickness is None:
                data = np.array(file['classes'], dtype=np.uint8)
            else:
                where = [slice(None)] * 3
                where[axis] = slice(start, start + self.slab_thickness)
                data = np.array(file['classes'][tuple(where)], dtype=np.uint8)
        fractions = torch.as_tensor(data).moveaxis(-1, 0).moveaxis(axis + 1, 1)
        if self.downsample > 1:
            shape = [max(1, -(-n // self.downsample)) for n in fractions.shape[1:]]
            # one class at a time, so only one class is held as float at the input resolution
            fractions = _quantize(torch.stack([resample_fractions(f.float(), shape) for f in fractions]))
        return fractions


def _quantize(fractions: torch.Tensor) -> torch.Tensor:
    """Round fractions `(classes, ...)` in [0, 255] to uint8 without changing the rounded sum of a voxel.

    The units left after rounding down go to the classes with the largest remainders, so the sum of a voxel never
    exceeds 255 and pure voxels stay at 255.
    """
    floor = fractions.floor()
    remainder = fractions - floor
    missing = fractions.sum(0).round().clamp_max(255) - floor.sum(0)
    rank = remainder.argsort(0, descending=True).argsort(0)
    return (floor + (rank < missing)).to(torch.uint8)
