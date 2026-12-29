"""Tests the IData class."""

from pathlib import Path

import nibabel
import numpy as np
import pydicom
import pytest
import torch
from mr2.data import IData, IHeader, Rotation, SpatialDimension


@pytest.mark.parametrize(
    ('dcm_data_fixture'),
    [
        'dcm_2d',
        'dcm_2d_with_empty_field',
        'dcm_3d',
        'dcm_2d_rescale',
        'dcm_3d_rescale',
        'dcm_2d_multi_echo_times',
        'dcm_2d_multi_echo_times_multi_folders',
        'dcm_cardiac_2d',
        'dcm_m2d_multi_orientation',
        'dcm_3d_multi_echo',
        'dcm_3d_multi_echo_multi_cardiac_phases',
        'dcm_3d_multi_orientation',
    ],
)
def test_IData_content_from_dcm(dcm_data_fixture, request):
    """Verify image content from different dicom types."""
    dcm_data = request.getfixturevalue(dcm_data_fixture)
    idata = IData.from_file(dcm_data[0].filename.parent)
    # IData uses complex values but dicom only supports real values
    first_img = torch.real(idata.data.flatten(end_dim=-3)[0])
    # Rescaling can lead to loss of precision due to uint16 storage
    torch.testing.assert_close(
        first_img, dcm_data[0].img_ref, atol=dcm_data[0].rescale_slope, rtol=dcm_data[0].rescale_slope / (2**16 - 1)
    )


def test_IData_from_dcm_file(dcm_2d):
    """IData from dicom file."""
    idata = IData.from_file(dcm_2d[0].filename)
    # IData uses complex values but dicom only supports real values
    img = torch.real(idata.data[0, 0, 0, ...])
    torch.testing.assert_close(img, dcm_2d[0].img_ref)


@pytest.mark.parametrize('magnitude_only', [True, False])
def test_IData_to_nifti(dcm_2d, tmp_path, magnitude_only: bool) -> None:
    """Save image data as NIFTI 1/2 file."""
    idata = IData.from_file(dcm_2d[0].filename)
    idata.to_nifti(tmp_path / 'test.nii', magnitude_only=magnitude_only)
    assert (tmp_path / 'test.nii').exists()


@pytest.mark.parametrize('magnitude_only', [True, False])
@pytest.mark.parametrize('shape', [(4, 6, 8), (1, 5, 7), (1, 5, 1), (1, 1, 7)])
@pytest.mark.parametrize('angles', [(0.0, 0.0, 0.0), (np.pi / 2, 0.0, 0.0), (0.0, np.pi / 2, 0.0), (0.2, 0.3, 1.4)])
def test_IData_to_nifti_affine(tmp_path, magnitude_only: bool, shape: tuple[int, int, int], angles) -> None:
    """NIfTI voxel coordinates map to the header's physical coordinates in RAS millimeters."""
    header = IHeader(
        resolution=SpatialDimension(z=0.003, y=0.002, x=0.001),
        orientation=Rotation.from_euler('xyz', angles),
        position=SpatialDimension(z=torch.tensor(0.01), y=torch.tensor(0.02), x=torch.tensor(0.03)),
    )
    data = torch.arange(np.prod(shape).item(), dtype=torch.float32).reshape(1, 1, *shape).to(torch.complex64)
    idata = IData(data=data, header=header)
    filename = tmp_path / 'geometry.nii'
    idata.to_nifti(filename, magnitude_only=magnitude_only)
    nifti = nibabel.load(filename)

    # Build the reference from physical directions, in exported data order x, y, z.
    directions = header.orientation.as_directions()[::-1]
    lps_to_ras_mm = np.array([-1000, -1000, 1000])
    reference = np.eye(4)
    for axis, (direction, spacing) in enumerate(zip(directions, header.resolution.zyx[::-1], strict=True)):
        reference[:3, axis] = (
            np.array([component.item() for component in direction.zyx[::-1]]) * spacing * lps_to_ras_mm
        )
    # In-plane axes use N/2 even for a single pixel; a single slice has no through-plane offset.
    center = np.array([shape[2] / 2, shape[1] / 2, shape[0] / 2 if shape[0] > 1 else 0])
    position = np.array([component.item() for component in header.position.zyx[::-1]]) * lps_to_ras_mm
    reference[:3, 3] = position - reference[:3, :3] @ center

    np.testing.assert_allclose(nifti.affine, reference, atol=1e-5)
    np.testing.assert_allclose(nibabel.affines.voxel_sizes(nifti.affine), [1, 2, 3], atol=1e-6)
    np.testing.assert_allclose(nifti.header.get_zooms()[:3], [1, 2, 3], atol=1e-6)
    np.testing.assert_allclose(nibabel.affines.apply_affine(nifti.affine, center), position, atol=1e-5)
    assert nibabel.aff2axcodes(nifti.affine) == nibabel.aff2axcodes(reference)
    if angles == (0.0, 0.0, 0.0):
        assert nibabel.aff2axcodes(nifti.affine) == ('L', 'P', 'S')
    assert nifti.header.get_xyzt_units()[0] == 'mm'
    np.testing.assert_array_equal(
        np.asanyarray(nifti.dataobj).squeeze(), data[0, 0].numpy().transpose(2, 1, 0).squeeze()
    )


@pytest.mark.parametrize('magnitude_only', [True, False])
@pytest.mark.parametrize('field', ['te', 'ti', 'tr'])
@pytest.mark.parametrize('as_tensor', [True, False])
def test_IData_to_nifti_description(tmp_path, magnitude_only: bool, field: str, as_tensor: bool) -> None:
    """Timing values in the NIfTI description are labeled in seconds."""
    header = IHeader(resolution=SpatialDimension(0.003, 0.002, 0.001))
    setattr(header, field, torch.tensor(0.005) if as_tensor else [0.005])
    idata = IData(data=torch.zeros(1, 1, 1, 2, 3, dtype=torch.complex64), header=header)
    filename = tmp_path / 'description.nii'
    idata.to_nifti(filename, magnitude_only=magnitude_only)
    description = nibabel.load(filename).header['descrip'].item().decode()
    timing = next(part for part in description.split('; ') if part.startswith(field.upper() + '='))
    assert timing.endswith('constant 0.005s')


@pytest.mark.parametrize(
    ('dcm_data_fixture'),
    [
        'dcm_2d_multi_echo_times',
        'dcm_3d_multi_echo',
        'dcm_3d_multi_echo_multi_cardiac_phases',
    ],
)
def test_IData_from_multi_echo_dicom(dcm_data_fixture, request):
    """IData from multiple dcm files in folder."""
    dcm_data = request.getfixturevalue(dcm_data_fixture)
    idata = IData.from_file(dcm_data[0].filename.parent)
    # Verify correct echo times
    original_echo_times = torch.as_tensor([ds.te for ds in dcm_data])
    assert idata.header.te is not None
    assert torch.allclose(torch.sort(original_echo_times)[0], torch.sort(torch.as_tensor(idata.header.te))[0])
    # Verify all images were read in
    assert idata.data.shape[0] == original_echo_times.shape[0]


def test_IData_from_dcm_folder_via_path(dcm_2d_multi_echo_times):
    """IData from multiple dcm files in folder."""
    idata = IData.from_file(Path(dcm_2d_multi_echo_times[0].filename.parent).glob('*.dcm'))
    # Verify correct echo times
    original_echo_times = torch.as_tensor([ds.te for ds in dcm_2d_multi_echo_times])
    assert idata.header.te is not None
    assert torch.allclose(torch.sort(original_echo_times)[0], torch.sort(torch.as_tensor(idata.header.te))[0])
    # Verify all images were read in
    assert idata.data.shape[0] == len(original_echo_times)


def test_IData_from_wrong_path():
    """Error for a missing path."""
    with pytest.raises(FileNotFoundError):
        _ = IData.from_file('non/existing/path')


def test_IData_folder_suffix(dcm_2d, tmp_path):
    """Folder loading honors the suffix and reports an empty selection."""
    filename = tmp_path / 'image.custom'
    filename.write_bytes(dcm_2d[0].filename.read_bytes())
    with pytest.raises(ValueError, match='No dicom files with suffix'):
        IData.from_file(tmp_path)
    expected = IData.from_file(filename)
    actual = IData.from_file(tmp_path, suffix='custom')
    torch.testing.assert_close(actual.data, expected.data)


@pytest.mark.filterwarnings('ignore:.*Number of Frames:UserWarning')
def test_IData_from_dcm_empty_number_of_frames(dcm_2d, tmp_path):
    """An empty number of frames is a single frame."""
    dataset = pydicom.dcmread(dcm_2d[0].filename)
    dataset.NumberOfFrames = None
    dataset.save_as(tmp_path / 'image.dcm')
    actual = IData.from_file(tmp_path / 'image.dcm')
    torch.testing.assert_close(actual.data, IData.from_file(dcm_2d[0].filename).data)


def test_IData_from_empty_dcm_file_list():
    """Error for empty file list."""
    with pytest.raises(ValueError, match='No dicom files specified'):
        _ = IData.from_file([])


def test_IData_from_dcm_files(dcm_2d_multi_echo_times_multi_folders):
    """IData from multiple dcm files in different folders."""
    idata = IData.from_file([dcm_file.filename for dcm_file in dcm_2d_multi_echo_times_multi_folders])
    # Verify correct echo times
    original_echo_times = torch.as_tensor([ds.te for ds in dcm_2d_multi_echo_times_multi_folders])
    assert idata.header.te is not None
    assert torch.allclose(torch.sort(original_echo_times)[0], torch.sort(torch.as_tensor(idata.header.te))[0])
    # Verify all images were read in
    assert idata.data.shape[0] == len(original_echo_times)


def test_IData_from_kheader_and_tensor(random_kheader, random_test_data):
    """IData from KHeader and data tensor."""
    random_kheader.ti = []
    idata = IData.from_tensor_and_kheader(data=random_test_data, header=random_kheader)
    assert idata.header.te == random_kheader.te
    assert idata.header.ti == random_kheader.ti
    assert idata.header.te is not random_kheader.te
    torch.testing.assert_close(idata.data, random_test_data)


def test_IData_to_complex128(random_kheader, random_test_data):
    """Change IData dtype complex128."""
    idata = IData.from_tensor_and_kheader(data=random_test_data, header=random_kheader)
    idata_complex128 = idata.to(dtype=torch.complex128)
    assert idata_complex128.data.dtype == torch.complex128


@pytest.mark.cuda
def test_IData_cuda(random_kheader, random_test_data):
    """Move IData object to CUDA memory."""
    idata = IData.from_tensor_and_kheader(data=random_test_data, header=random_kheader)
    idata_cuda = idata.cuda()
    assert idata_cuda.data.is_cuda


@pytest.mark.cuda
def test_IData_cpu(random_kheader, random_test_data):
    """Move IData object to CUDA memory and back to CPU memory."""
    idata = IData.from_tensor_and_kheader(data=random_test_data, header=random_kheader)
    idata_cpu = idata.cuda().cpu()
    assert idata_cpu.data.is_cpu


def test_IData_rss(random_kheader, random_test_data):
    """Test RSS coil combination."""
    expected = random_test_data.abs().square().sum(dim=-4, keepdim=True).sqrt()
    idata = IData.from_tensor_and_kheader(data=random_test_data, header=random_kheader)
    torch.testing.assert_close(idata.rss(keepdim=True), expected)
    torch.testing.assert_close(idata.rss(keepdim=False), expected.squeeze(-4))


@pytest.mark.parametrize(('dcm_data_fixture'), ['dcm_2d', 'dcm_3d'])
def test_IData_to_dicom_folder_identical(dcm_data_fixture, request):
    """Verify saving of different dicom types."""
    dcm_data = request.getfixturevalue(dcm_data_fixture)
    idata = IData.from_file(dcm_data[0].filename.parent)
    idata.to_dicom_folder(dcm_data[0].filename.parent / 'test_output', series_description='test_series')
    idata_reloaded = IData.from_file(dcm_data[0].filename.parent / 'test_output')

    torch.testing.assert_close(idata_reloaded.header.te, idata.header.te)
    torch.testing.assert_close(idata_reloaded.header.tr, idata.header.tr)
    torch.testing.assert_close(idata_reloaded.header.fa, idata.header.fa)
    torch.testing.assert_close(idata_reloaded.header.ti, idata.header.ti)

    torch.testing.assert_close(idata_reloaded.header.position.x, idata.header.position.x)
    torch.testing.assert_close(idata_reloaded.header.position.y, idata.header.position.y)
    torch.testing.assert_close(idata_reloaded.header.position.z, idata.header.position.z)

    assert idata_reloaded.header.orientation == idata.header.orientation
    torch.testing.assert_close(idata_reloaded.data, idata.data)


@pytest.mark.parametrize(
    ('dcm_data_fixture'),
    [
        'dcm_2d_multi_echo_times',
        'dcm_3d_multi_echo',
        'dcm_3d_multi_echo_multi_cardiac_phases',
    ],
)
def test_IData_to_dicom_folder(dcm_data_fixture, request):
    """Verify saving of different dicom types."""
    dcm_data = request.getfixturevalue(dcm_data_fixture)
    idata = IData.from_file(dcm_data[0].filename.parent)
    with pytest.warns(UserWarning, match='is not singleton. Using first value.'):
        idata.to_dicom_folder(dcm_data[0].filename.parent / 'test_output', series_description='test_series')
    idata_reloaded = IData.from_file(dcm_data[0].filename.parent / 'test_output')

    torch.testing.assert_close(idata_reloaded.header.te[0], idata.header.te[0])
    torch.testing.assert_close(idata_reloaded.header.position.x, idata.header.position.x)
    torch.testing.assert_close(idata_reloaded.header.position.y, idata.header.position.y)
    torch.testing.assert_close(idata_reloaded.header.position.z, idata.header.position.z)
    assert idata_reloaded.header.orientation == idata.header.orientation
    torch.testing.assert_close(idata_reloaded.data, idata.data)


@pytest.mark.parametrize(('rescale_slope'), [10, 20])
@pytest.mark.parametrize(('rescale_intercept'), [-100, -200])
def test_IData_to_dicom_folder_with_scaling(tmp_path_factory, dcm_2d, rescale_slope, rescale_intercept):
    """Verify data is correctly scaled during saving."""
    idata = IData.from_file(dcm_2d[0].filename.parent)
    dicom_folder = tmp_path_factory.mktemp('dicom_scaling') / 'test_output'
    idata.to_dicom_folder(
        dicom_folder,
        series_description='test_series',
        rescale_slope=rescale_slope,
        rescale_intercept=rescale_intercept,
        normalize_data=True,
    )
    idata_reloaded = IData.from_file(dicom_folder)
    torch.testing.assert_close(idata_reloaded.data, idata.data, atol=rescale_slope, rtol=rescale_slope / (2**16 - 1))


def test_IData_to_dicom_folder_warning_cropped(tmp_path_factory, dcm_2d):
    """Warning if data is cropped"""
    idata = IData.from_file(dcm_2d[0].filename.parent)
    dicom_folder = tmp_path_factory.mktemp('dicom_warning') / 'test_output'
    with pytest.warns(UserWarning, match='Values outside of the uint16 range will be clipped.'):
        idata.to_dicom_folder(
            dicom_folder,
            series_description='test_series',
            rescale_slope=0.1,
            rescale_intercept=100,
            normalize_data=False,
        )
    idata_reloaded = IData.from_file(dicom_folder)
    assert idata_reloaded.header.orientation == idata.header.orientation


def test_IData_from_kheader_and_tensor_to_dicom_folder(tmp_path_factory, random_kheader, random_test_data):
    """IData from KHeader and data tensor."""
    dicom_folder = tmp_path_factory.mktemp('dicom_from_kheader_and_tensor2') / 'test_output'
    idata = IData.from_tensor_and_kheader(data=random_test_data, header=random_kheader)  # shape: [2, 8, 16, 32, 64]
    idata.to_dicom_folder(dicom_folder, series_description='test_series')
    idata_reloaded = IData.from_file(dicom_folder)  # shape: [16, 1, 16, 32, 64]

    torch.testing.assert_close(idata_reloaded.header.te[0], idata.header.te[0])
    torch.testing.assert_close(idata_reloaded.header.position.x, idata.header.position.x)
    torch.testing.assert_close(idata_reloaded.header.position.y, idata.header.position.y)
    torch.testing.assert_close(idata_reloaded.header.position.z, idata.header.position.z)
    assert idata_reloaded.header.orientation == idata.header.orientation

    # Compare image pixel values
    other, coil = idata.shape[:2]
    idata_reloaded_ra = idata_reloaded.rearrange('(other coil) 1 z y x -> other coil z y x', other=other, coil=coil)
    idata_reloaded_px = idata_reloaded_ra.data.abs() / (2**16 - 1)
    idata_px = idata.data.abs()

    torch.testing.assert_close(idata_px, idata_reloaded_px, rtol=1e-4, atol=1e-4)


def test_IData_dicom_frames_of_multiple_files(tmp_path) -> None:
    """Multi-frame files are read with separate dimensions for files and frames. The files share the contrast."""
    data = torch.arange(1.0, 49.0).reshape(2, 3, 1, 1, 2, 4).to(torch.complex64).requires_grad_()
    idata = IData(data=data, header=IHeader(resolution=SpatialDimension(0.003, 0.002, 0.001)))
    idata.to_dicom_folder(tmp_path / 'dicom')
    reloaded = IData.from_file(tmp_path / 'dicom')
    assert reloaded.shape == idata.shape
    torch.testing.assert_close(reloaded.data / reloaded.data.abs().max(), data.detach() / 48, atol=1e-4, rtol=0)


def test_IData_to_dicom_folder_clips(tmp_path) -> None:
    """Values outside the range of the pixel data are clipped."""
    data = torch.tensor([0.0, 11.0, 65546.0, 18.0]).reshape(1, 1, 1, 2, 2)
    idata = IData(data=data, header=IHeader(resolution=SpatialDimension(0.003, 0.002, 0.001)))
    with pytest.warns(UserWarning, match='clipped'):
        idata.to_dicom_folder(tmp_path / 'dicom', normalize_data=False, rescale_intercept=10)
    torch.testing.assert_close(
        IData.from_file(tmp_path / 'dicom').data.real.flatten(), torch.tensor([10.0, 11.0, 65545.0, 18.0])
    )


def test_IData_to_nifti_requires_grad(tmp_path) -> None:
    """Differentiable reconstructions can be exported."""
    data = torch.rand(1, 1, 1, 2, 4, requires_grad=True)
    IData(data=data, header=IHeader(resolution=SpatialDimension(0.003, 0.002, 0.001))).to_nifti(tmp_path / 'a.nii')
    assert (tmp_path / 'a.nii').exists()


def test_IHeader_from_dicom_minimal() -> None:
    """Position is optional and the time stamp does not need fractional seconds."""
    dataset = pydicom.Dataset()
    dataset.FrameReferenceDateTime = '20250620120102+0200'
    dataset.SliceThickness = 2
    dataset.PixelSpacing = [1, 1]
    header = IHeader.from_dicom(dataset)
    assert header.position.x == 0
    assert header.acquisition_time_stamp == 12 * 3600 + 60 + 2


@pytest.mark.parametrize('acquisition_type', ['2D', '3D'])
def test_IHeader_from_dicom_multiple_orientations(acquisition_type: str) -> None:
    """Files with different orientations and time stamps give the same header entries as the individual files."""
    datasets = []
    for i, orientation in enumerate(([1, 0, 0, 0, 1, 0], [0, 1, 0, 0, 0, 1])):
        dataset = pydicom.Dataset()
        dataset.MRAcquisitionType = acquisition_type
        dataset.PixelSpacing, dataset.SliceThickness, dataset.Rows, dataset.Columns = [1, 1], 2, 8, 10
        dataset.NumberOfFrames = 3
        dataset.FrameReferenceDateTime = f'2025062012010{i}'
        dataset.PerFrameFunctionalGroupsSequence = [pydicom.Dataset() for _ in range(3)]
        for frame, group in enumerate(dataset.PerFrameFunctionalGroupsSequence):
            group.ImagePositionPatient = [0, 0, -2 * frame] if i == 0 else [-2 * frame, 0, 0]
        # The first file has one orientation for all frames
        for group in (dataset,) if i == 0 else dataset.PerFrameFunctionalGroupsSequence:
            group.ImageOrientationPatient = orientation
        datasets.append(dataset)
    together, single = IHeader.from_dicom(*datasets), IHeader.from_dicom(datasets[1])
    for value, expected in zip(together.position.zyx, single.position.zyx, strict=True):
        torch.testing.assert_close(value.expand(*together.shape)[-1, ...], expected.expand(*single.shape)[-1, ...])
    assert isinstance(together.acquisition_time_stamp, torch.Tensor)
    assert together.acquisition_time_stamp.unique().tolist() == [43260, 43261]
