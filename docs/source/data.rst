Data containers, dimensions and indexing
========================================

`mr2.data.KData` stores raw data with its header and trajectory;
`mr2.data.IData` stores an image tensor and image header. Both inherit from
`~mr2.data.Dataclass`. Inspect their fields with ``print(obj)`` or
``obj.items()``. Container methods apply the same selection or transformation
to nested tensor fields.

Axes, broadcasting and units
----------------------------
K-space tensors use ``(*other, coils, k2, k1, k0)``; image tensors use
``(*other, coils, z, y, x)``. Keep singleton axes, including at least one
``other`` axis. Additional batch axes go in front. For a 2D acquisition,
``k2`` is commonly singleton; ``k0`` is the readout axis.

``obj.shape`` is the joint broadcast shape of its fields, which can have
different singleton axes. For a Cartesian trajectory, ``kx`` can vary along
``k0`` while ``ky`` varies along ``k1``. Dataclasses can reduce repeated values
to singleton axes to save storage.

Physical quantities generally use SI units: meters, seconds and radians.
Check field-specific units: `mr2.data.AcqInfo.sample_time_us` is in microseconds.
Matrix sizes
and acquisition indices are counts. Trajectory coordinates use encoding-grid
units: a full Cartesian axis of length 128 normally spans -64 through 63.
`mr2.data.SpatialDimension` is a dataclass with ``z``, ``y`` and ``x`` fields.
Use `mr2.data.Rotation` for orientations; it supports rotation matrices,
quaternions and Euler angles.

A small, self-contained acquisition
-----------------------------------
Create a small container with random k-space values to try the operations
below without downloading data. These values don't simulate an MR signal.

.. code-block:: python

    import torch
    import mr2

    matrix = mr2.data.SpatialDimension(z=1, y=8, x=16)
    fov = mr2.data.SpatialDimension(z=0.005, y=0.2, x=0.2)
    header = mr2.data.KHeader(
        recon_matrix=matrix, encoding_matrix=matrix,
        recon_fov=fov, encoding_fov=fov,
    )
    header.acq_info.idx.k1 = torch.arange(8).reshape(1, 1, 1, 8, 1)
    traj = mr2.data.KTrajectory(
        kz=torch.zeros(1, 1, 1, 1, 1),
        ky=torch.arange(-4, 4).reshape(1, 1, 1, 8, 1),
        kx=torch.arange(-8, 8).reshape(1, 1, 1, 1, 16),
    )
    kdata = mr2.data.KData(
        header=header, traj=traj,
        data=torch.randn(2, 4, 1, 8, 16, dtype=torch.complex64),
    )
    print(kdata.shape)                         # torch.Size([2, 4, 1, 8, 16])
    print(kdata.traj.shape)                    # torch.Size([1, 1, 1, 8, 16])
    print(kdata.header.acq_info.idx.k1.shape)   # torch.Size([1, 1, 1, 8, 1])

Indexing the whole object
-------------------------
Indexing selects nested tensor fields in the header and trajectory as if
each field had the parent's broadcast shape. Shared axes can remain singleton,
so selecting a coil doesn't duplicate the trajectory. The result retains
non-tensor scalar metadata. Check the geometry after selection: indexing
neither recalculates the field of view nor checks whether the samples still
form a suitable acquisition.

.. code-block:: python

    first = kdata[0]                 # (1, 4, 1, 8, 16): integer keeps its axis
    cropped = kdata[..., 2:6, 4:12]   # (2, 4, 1, 4, 8)
    print(cropped.header.acq_info.idx.k1)  # selected lines 2, 3, 4, 5
    selected = kdata[..., [1, 3], :]  # (2, 4, 1, 2, 16)
    mask = torch.tensor([True, False, True, False, False, False, False, False])
    masked = kdata[..., mask, :]     # (2, 4, 1, 2, 16)
    indexed = kdata[..., torch.tensor([[1, 3], [2, 4]]), :]
    # indexed.shape is (2, 2, 4, 1, 2, 16)
    paired = kdata[..., [1, 3], [2, 4]]  # (2, 2, 4, 1, 1, 1)
    points = kdata[..., torch.eye(8, 16, dtype=torch.bool)]
    # points.shape is (8, 2, 4, 1, 1, 1): selected k1/k0 pairs move to the front
    leading = kdata[None]            # (1, 2, 4, 1, 8, 16)

Integers and positive-step slices return tensor views. Negative slice steps
are unsupported. Advanced indexing can allocate new tensors. Multiple integer
sequences must have the same shape and select paired positions, rather than
an outer product. The selection axis goes at the front; indexed axes become
singleton. For a single integer tensor, its last axis replaces the indexed
axis and its other axes move to the front.

Only one boolean mask is allowed. Singleton mask axes mean full slices.
A mask spanning multiple non-singleton axes creates a leading selection axis
and leaves singleton axes at the indexed positions. ``None`` is allowed only
at the beginning of an index; one ellipsis fills omitted axes.

Sharing, rearranging and joining
--------------------------------
A slice can share tensor storage with the original container. Call ``clone``
before editing it in place if you need to keep the original values. Avoid
writes through broadcast views, whose elements can share storage.

.. code-block:: python

    independent = cropped.clone()
    independent.data.zero_()
    phases = kdata.rearrange(
        'batch coils k2 (phase k1) k0 -> batch phase coils k2 k1 k0', phase=2
    )
    windows = kdata.split(dim=-2, size=4, overlap=2)
    halves = kdata.split(dim=-2, size=4)
    joined = halves[0].concatenate(halves[1], dim=-2)
    other = kdata.clone()
    other.data = other.data + 1
    stacked = kdata.stack(other)  # new first axis of length 2

``rearrange`` uses einops patterns and transforms nested tensor fields too;
it may return views or allocate. ``split`` returns full windows only, dropping
an incomplete trailing window. With dilation, the span is
``(size - 1) * dilation + 1`` and stride is ``span - overlap``.
``stack`` adds a first axis; identical repeated fields can reduce back to
singleton, as elsewhere in dataclasses.
``concatenate`` joins an existing axis, broadcasts tensor fields on other axes,
joins lists, and concatenates fields that support it, such as
`mr2.data.Rotation`. It keeps remaining fields from the first object.
Check geometry, timing and other metadata yourself before joining acquisitions.

Device, precision and gradients
-------------------------------

.. code-block:: python

    double = kdata.to(device='cpu', dtype=torch.float64)
    assert double.data.dtype == torch.complex128
    assert double.traj.kx.dtype == torch.float64
    assert double.header.acq_info.idx.k1.dtype == torch.int64
    detached = kdata.clone().detach()
    copied = kdata.clone()
    contiguous = kdata.apply(
        lambda value: value.contiguous() if isinstance(value, torch.Tensor) else value
    )

``to`` moves nested tensors and changes floating-point precision while
preserving real, complex and integer kinds. A real dtype argument sets the
precision of complex fields too, preserving their imaginary parts. ``to``
may share unchanged tensors. ``clone`` copies tensor storage and preserves
graph connections for tensor fields. For nested modules such as a trainable
`mr2.data.Rotation`, it creates new parameter leaves instead.

``detach`` shares tensor storage. It can also detach tensors in the original
container's shared nested dataclasses; clone first to avoid changing them.
It leaves nested module parameters, including trainable rotations, attached
to their graphs.

``apply`` clones and transforms fields recursively; ``apply_`` changes the
object in place. The callback receives every nested field, including
trajectory and header tensors. Return non-tensor fields unchanged when appropriate.

Storage and interchange
-----------------------

.. code-block:: python

    kdata.save_as_mr2('acquisition.mr2')
    restored = mr2.data.KData.from_file('acquisition.mr2')

MR2 stores dataclass fields in HDF5, including the trajectory and nested
headers. Reload the file with the matching class's ``from_file`` method.
The file contains tensor values without their computation graph.
For calculated trajectories, MR2 stores the coordinates in ``KData.traj``
and omits the calculator from ``header.trajectory``.

For scanner raw data, use ``KData.from_file(path, trajectory_calculator)`` for
ISMRMRD HDF5. For serialized ISMRMRD streams, pass
``file_format='ismrmrd-stream'``. ``KData.from_ismrmrd`` requires an XML header,
acquisitions and a trajectory calculator or `mr2.data.KTrajectory`.
``KData.to_file`` writes ISMRMRD. ``IData.from_file`` reads MR2, DICOM files or
folders, and BART arrays; BART image imports require a reference header.
``IData.to_dicom_folder`` and ``IData.to_nifti`` export images. NIfTI import is
not provided by ``IData.from_file``. K-space, images, sensitivity maps and density
weights also support BART export through ``to_bart``. Consult each method for
format-specific shape and metadata requirements.

Siemens Twix and Bruker ParaVision
----------------------------------

``KData.from_file`` detects Twix measurements from the binary header and
ParaVision scans from the raw file and its neighboring parameter files.
Both formats require filesystem paths. For example, these calls load
Cartesian scans:

.. code-block:: python

    from mr2.data import KData
    from mr2.data.traj_calculators import KTrajectoryCartesian

    twix = KData.from_file('meas.dat', KTrajectoryCartesian(), dataset_idx=-1)
    bruker = KData.from_file('experiment/3', KTrajectoryCartesian())
    same_scan = KData.from_file('experiment/3/fid', KTrajectoryCartesian())

Use ``mr2.data.detect_file_format(path)`` to run the same detection before
choosing a trajectory. Unrecognized regular files default to ISMRMRD streams.
To bypass detection, pass ``file_format='twix'`` or ``file_format='bruker'``.

Twix supports VB and VD files with ASCCONV parameters. The default is the
last measurement. Select the first with ``dataset_idx=0``. The default filter
excludes noise and separate calibration scans. For a matching Pulseq sequence,
pass ``KTrajectoryPulseq('scan.seq')`` from ``mr2.data.traj_calculators``.
The sequence must describe the retained readouts in acquisition order.
MR2 checks the ADC sample count. Equal counts cannot establish that the
sequence matches a calibration subset or that the readouts are in order.
The calculator supplies coordinates. The matrix sizes and trajectory type
still come from the scanner protocol, which can describe a Cartesian grid
even for a spiral Pulseq acquisition. If the sequence defines a different
grid, pass its known values through ``header_overwrites``. For example, for
a single slice with a 128 by 128 spiral grid:

.. code-block:: python

    from mr2.data import SpatialDimension
    from mr2.data.enums import TrajectoryType
    from mr2.data.traj_calculators import KTrajectoryPulseq

    matrix = SpatialDimension(z=1, y=128, x=128)
    spiral = KData.from_file(
        'meas.dat',
        KTrajectoryPulseq('scan.seq'),
        header_overwrites={
            'encoding_matrix': matrix,
            'recon_matrix': matrix,
            'trajectory_type': TrajectoryType.SPIRAL,
        },
    )

The Twix reader uses the numeric Siemens measurement UID as the measurement
ID. It reads the patient name when present, so the resulting header can
contain identifying information. Acquisition timestamps give the scanner
clock time in seconds. To set the scan date, pass ``datetime`` through
``header_overwrites``.

A ParaVision scan directory must contain ``acqp``, ``method`` and either
``fid`` or ``rawdata.job0``. The reader supports one readout per block with
explicit phase steps. For a stored float64 ``traj`` file, omit the trajectory
argument to normalize the coordinates to the encoding matrix. Normalization
uses all spokes, so selecting a subset leaves their coordinates unchanged.
An explicit ``KTrajectoryEmbedded()`` keeps stored units for both Bruker and
ISMRMRD. The original name ``KTrajectoryIsmrmrd`` remains an alias.

For packed spirals, the ParaVision reader matches ``traj`` to the full ADC
trajectory in ``method``. Replacing the coordinates preserves the resulting
discard counts and center samples. Supply coordinates or a Pulseq sequence
for the retained samples in acquisition order. MR2 crops the raw data once.
Without a usable ``traj``, overrides apply to full FIDs. An invalid layout
produces a warning.

.. code-block:: python

    from mr2.data import KData, KTrajectory, read_bruker

    cropped = KTrajectory.from_file('imaging.mr2')
    imaging = KData.from_file('experiment/3', cropped)

    # Ignore the sidecar when the replacement covers every ADC sample.
    full = KTrajectory.from_file('full_adc.mr2')
    raw = KData.from_ismrmrd(*read_bruker('experiment/3', use_trajectory=False), full)

Paired ZTE projections need an explicit acquisition trajectory. The low-level
reader returns empty coordinates for these projections. Spectroscopy, EPI shots
containing multiple readouts and additional object dimensions are unsupported.

Both formats accept the same ``acquisition_filter_criterion`` as
``KData.from_ismrmrd``. The predicate sees each complete ISMRMRD acquisition
in file order. For example, to select only the first slice:

.. code-block:: python

    from mr2.data.acq_filters import is_image_acquisition

    def first_slice(acq):
        return is_image_acquisition(acq) and acq.idx.slice == 0

    first = KData.from_file('experiment/3', KTrajectoryCartesian(), acquisition_filter_criterion=first_slice)

For access before filtering or sorting, `mr2.data.read_twix` and
`mr2.data.read_bruker` return an ISMRMRD header and an acquisition iterator.


Twix calibration and noise
--------------------------

``read_twix`` checks scan headers for reference flags without loading channel
samples. The calibration mode is ``separate`` for reference-only scans,
``embedded`` for combined imaging and reference scans, and ``other`` for both.
With no reference flags, ``parallelImaging`` is absent.

.. code-block:: python

    from mr2.data import KData, KNoise, read_twix
    from mr2.data.acq_filters import is_coil_calibration_acquisition
    from mr2.data.traj_calculators import KTrajectoryCartesian

    header, _ = read_twix('meas.dat')
    if header.encoding[0].parallelImaging is not None:
        calibration = KData.from_file(
            'meas.dat', KTrajectoryCartesian(),
            acquisition_filter_criterion=is_coil_calibration_acquisition,
        )

    noise = KNoise.from_file('meas.dat')

``KData.from_file`` uses each Twix readout's own centers and keeps the imaging
grid. When passing the result of ``read_twix`` to ``KData.from_ismrmrd`` directly,
set ``use_twix_centers=True`` to use the same centers. For Pulseq, supply
coordinates specific to the selected scans.
``KNoise.from_file`` also accepts MR2 noise files and ISMRMRD HDF5 or streams.
Pass ``file_format='ismrmrd-stream'`` for a binary stream object. Each flagged
readout occupies one leading batch entry. Siemens noise samples follow the
same conjugation convention as ``KData``.
