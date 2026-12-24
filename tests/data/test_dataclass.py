"""Tests the base Dataclass."""

import io
from dataclasses import field
from pathlib import Path

import einops
import h5py
import pytest
import torch
from mr2.data import Dataclass, IData, KData, Rotation, SpatialDimension
from mr2.data.AcqInfo import AcqInfo
from mr2.utils import RandomGenerator
from typing_extensions import Any


class SharedModule(torch.nn.Module):
    """A module with two submodules that share the same parameters."""

    def __init__(self):
        super().__init__()
        self.module1 = torch.nn.Linear(1, 1)
        self.module2 = torch.nn.Linear(1, 1)
        self.module2.weight = self.module1.weight


class A(Dataclass):
    """Test class A."""

    floattensor: torch.Tensor = field(default_factory=lambda: RandomGenerator(0).float32_tensor((1, 20)))
    floattensor2: torch.Tensor = field(default_factory=lambda: RandomGenerator(1).float32_tensor((10, 1)))
    complextensor: torch.Tensor = field(default_factory=lambda: RandomGenerator(2).complex64_tensor((1, 1)))
    inttensor: torch.Tensor = field(default_factory=lambda: RandomGenerator(3).int32_tensor((10, 20)))
    booltensor: torch.Tensor = field(default_factory=lambda: RandomGenerator(4).bool_tensor((10, 20)))
    rotation: Rotation = field(default_factory=lambda: Rotation.random((10, 20), 0))


class B(Dataclass):
    """Test class B."""

    child: A = field(default_factory=A)
    module: SharedModule = field(default_factory=SharedModule)
    floattensor: torch.Tensor = field(default_factory=lambda: RandomGenerator(0).float32_tensor((10, 20)))
    complextensor: torch.Tensor = field(default_factory=lambda: RandomGenerator(1).complex64_tensor((1, 1)))
    inttensor: torch.Tensor = field(default_factory=lambda: RandomGenerator(2).int32_tensor((10, 20)))
    booltensor: torch.Tensor = field(default_factory=lambda: RandomGenerator(3).bool_tensor((10, 1)))
    doubletensor: torch.Tensor = field(default_factory=lambda: RandomGenerator(4).float64_tensor((1, 20)))


def _assert_attribute_properties(
    original: Any,
    new: Any,
    attribute: str,
    copy: bool,
    expected_dtype: torch.dtype,
    expected_device: torch.device,
) -> None:
    """Assertion used in the move to device/dtype tests.

    Compares the attribute of the original and new object.
    Checks device, dtype and if the data is copied if required
    on the new object.
    """
    original_data = getattr(original, attribute)
    new_data = getattr(new, attribute)
    if copy:
        assert new_data is not original_data, 'copy requested but not performed'

    assert new_data.device == expected_device, 'device not set correctly'
    assert new_data.dtype == expected_dtype, 'dtype not set correctly'
    if torch.is_complex(original_data):
        # torch.equal not yet implemented for complex half tensors.
        assert torch.equal(
            torch.view_as_real(new_data),
            torch.view_as_real(original_data.to(device=expected_device, dtype=expected_dtype)),
        )
    else:
        assert torch.equal(new_data, original_data.to(device=expected_device, dtype=expected_dtype))


@pytest.mark.parametrize('dtype', [torch.float32, torch.complex64, torch.float64, torch.complex128])
@pytest.mark.parametrize('copy', [True, False])
def test_dataclass_to(copy: bool, dtype: torch.dtype) -> None:
    """Test dataclass.to using a nested object."""
    original = B()
    new = original.to(dtype=dtype, copy=copy)

    # Tensor attributes
    def test(attribute: str, expected_dtype: torch.dtype) -> None:
        return _assert_attribute_properties(original, new, attribute, copy, expected_dtype, torch.device('cpu'))

    test('floattensor', dtype.to_real())
    test('doubletensor', dtype.to_real())
    test('complextensor', dtype.to_complex())
    test('inttensor', torch.int32)
    test('booltensor', torch.bool)

    # Attributes of child
    def testchild(attribute: str, expected_dtype: torch.dtype) -> None:
        return _assert_attribute_properties(
            original.child, new.child, attribute, copy, expected_dtype, torch.device('cpu')
        )

    testchild('floattensor', dtype.to_real())
    testchild('complextensor', dtype.to_complex())
    testchild('inttensor', torch.int32)
    testchild('booltensor', torch.bool)

    # Module attribute
    _assert_attribute_properties(
        original.module.module1, new.module.module1, 'weight', copy, dtype.to_real(), torch.device('cpu')
    )

    # No-copy required for these
    if not copy:
        assert original.inttensor is new.inttensor, 'no copy of inttensor required'
        assert original.booltensor is new.booltensor, 'no copy of booltensor required'
        assert original.child.inttensor is new.child.inttensor, 'no copy of inttensor required'
        assert original.child.booltensor is new.child.booltensor, 'no copy of booltensor required'
    assert original is not new, 'original and new should not be the same object'

    assert new.module.module1.weight is new.module.module1.weight, 'shared module parameters should remain shared'


@pytest.mark.filterwarnings('ignore:ComplexHalf:UserWarning')
@pytest.mark.parametrize(
    ('dtype', 'attribute'), [(torch.float16, 'half'), (torch.float32, 'single'), (torch.float64, 'double')]
)
@pytest.mark.parametrize('copy', [True, False])
def test_dataclass_convert(copy: bool, dtype: torch.dtype, attribute: str) -> None:
    """Test dataclass.half/double/single using a nested object."""
    original = B()
    new = getattr(original, attribute)(copy=copy)

    # Tensor attributes
    def test(attribute, expected_dtype):
        return _assert_attribute_properties(original, new, attribute, copy, expected_dtype, torch.device('cpu'))

    test('floattensor', dtype.to_real())
    test('doubletensor', dtype.to_real())
    test('complextensor', dtype.to_complex())
    test('inttensor', torch.int32)
    test('booltensor', torch.bool)

    # Attributes of child
    def testchild(attribute, expected_dtype):
        return _assert_attribute_properties(
            original.child, new.child, attribute, copy, expected_dtype, torch.device('cpu')
        )

    testchild('floattensor', dtype.to_real())
    testchild('complextensor', dtype.to_complex())
    testchild('inttensor', torch.int32)
    testchild('booltensor', torch.bool)

    # Module attribute
    _assert_attribute_properties(
        original.module.module1, new.module.module1, 'weight', copy, dtype.to_real(), torch.device('cpu')
    )

    # No-copy required for these
    if not copy:
        assert original.inttensor is new.inttensor, 'no copy of inttensor required'
        assert original.booltensor is new.booltensor, 'no copy of booltensor required'
        assert original.child.inttensor is new.child.inttensor, 'no copy of inttensor required'
        assert original.child.booltensor is new.child.booltensor, 'no copy of booltensor required'
    assert original is not new, 'original and new should not be the same object'

    assert new.module.module1.weight is new.module.module1.weight, 'shared module parameters should remain shared'


@pytest.mark.cuda
@pytest.mark.parametrize('already_moved', [True, False])
@pytest.mark.parametrize('copy', [True, False])
def test_dataclass_cuda(already_moved: bool, copy: bool) -> None:
    """Test dataclass.cuda using a nested object."""
    original = B()
    if already_moved:
        original = original.cuda(torch.cuda.current_device())
    new = original.cuda(copy=copy)
    expected_device = torch.device(torch.cuda.current_device())
    assert new.device == expected_device

    # Tensor attributes
    def test(attribute, expected_dtype):
        return _assert_attribute_properties(original, new, attribute, copy, expected_dtype, expected_device)

    # all tensors should be of the same dtype as before
    test('floattensor', torch.float32)
    test('doubletensor', torch.float64)

    test('complextensor', torch.complex64)
    test('inttensor', torch.int32)
    test('booltensor', torch.bool)

    # Attributes of child
    def testchild(attribute, expected_dtype):
        return _assert_attribute_properties(original.child, new.child, attribute, copy, expected_dtype, expected_device)

    testchild('floattensor', torch.float32)
    testchild('complextensor', torch.complex64)
    testchild('inttensor', torch.int32)
    testchild('booltensor', torch.bool)

    # Module attribute
    _assert_attribute_properties(
        original.module.module1, new.module.module1, 'weight', copy, torch.float32, expected_device
    )

    # No-copy required for these
    if not copy and already_moved:
        assert original.inttensor is new.inttensor, 'no copy of inttensor required'
        assert original.booltensor is new.booltensor, 'no copy of booltensor required'
        assert original.floattensor is new.floattensor, 'no copy of floattensor required'
        assert original.doubletensor is new.doubletensor, 'no copy of doubletensor required'
        assert original.child.complextensor is new.child.complextensor, 'no copy of complextensor required'
        assert original.child.inttensor is new.child.inttensor, 'no copy of inttensor required'
        assert original.child.booltensor is new.child.booltensor, 'no copy of booltensor required'
    assert original is not new, 'original and new should not be the same object'

    assert new.module.module1.weight is new.module.module1.weight, 'shared module parameters should remain shared'


def test_dataclass_apply_() -> None:
    """Tests apply_ method of dataclass."""
    data = B()
    # make one of the parameters shared to test memo behavior
    data.child.floattensor2 = data.child.floattensor
    original = data.clone()

    def multiply_by_2(obj):
        if isinstance(obj, torch.Tensor):
            return obj * 2
        return obj

    data.apply_(multiply_by_2)
    torch.testing.assert_close(data.floattensor, original.floattensor * 2)
    torch.testing.assert_close(data.child.floattensor2, original.child.floattensor2 * 2)
    assert data.child.floattensor is data.child.floattensor2, 'shared module parameters should remain shared'


def test_dataclass_apply() -> None:
    """Tests apply method of dataclass."""
    data = B()
    # make one of the parameters shared to test memo behavior
    data.child.floattensor2 = data.child.floattensor
    original = data.clone()

    def multiply_by_2(obj):
        if isinstance(obj, torch.Tensor):
            return obj * 2
        return obj

    new = data.apply(multiply_by_2)
    torch.testing.assert_close(data.floattensor, original.floattensor)
    torch.testing.assert_close(data.child.floattensor2, original.child.floattensor2)
    torch.testing.assert_close(new.floattensor, original.floattensor * 2)
    torch.testing.assert_close(new.child.floattensor2, original.child.floattensor2 * 2)
    assert data.child.floattensor is data.child.floattensor2, 'shared module parameters should remain shared'
    assert new is not data, 'new object should be different from the original'


def test_dataclass_no_new_attributes() -> None:
    """Tests that new attributes are not added to the dataclass."""
    data = B()
    with pytest.raises(AttributeError):
        data.doesnotexist = 1  # type: ignore[attr-defined]


def test_dataclass_repr() -> None:
    """Test the repr method of the dataclass."""
    data = B(
        floattensor=torch.arange(10)[:, None],
        complextensor=torch.tensor([[2j]]),
        booltensor=torch.tensor([[False]]),
        inttensor=torch.tensor([-10000000]),
        doubletensor=torch.linspace(-1, 1, 20).double(),
    )
    actual = repr(data)
    expected = """B on device "cpu" with (broadcasted) shape [10, 20].
  child: A<10, 20>
  module: SharedModule(...)
  floattensor: Tensor<10, 1>, x ∈ [0, 9], μ=4.5, [0, 1,  ..., 8, 9]
  complextensor: Tensor<1, 1>, constant 0+2j
  inttensor: Tensor<1>, constant -1e+07
  booltensor: Tensor<1, 1>, constant False
  doubletensor: Tensor<20>, x ∈ [-1, 1], μ=0, [-1.0000, -0.8947,  ...,  0.8947,  1.0000]"""
    assert actual == expected


def check_broadcastable(actual_shape, expected_shape):
    """Raise a Runtime Error if actual is not boradcastable to expected."""
    torch.empty(actual_shape).broadcast_to(expected_shape)


@pytest.mark.parametrize(
    ('index', 'expected_shape'),
    [
        (0, (1, 20)),
        (slice(0, 5), (5, 20)),
        ((Ellipsis, (2, 3)), (10, 2)),
        (((0, 1), (0, 1)), (2, 1, 1)),
    ],
    ids=['single', 'slice', 'ellipsis', 'vectorized'],
)
def test_dataclass_getitem(index, expected_shape: tuple[int, ...]) -> None:
    """Test the __getitem__ method of the dataclass."""
    # The indexing itself is already tested in test_indexer.py
    # Thus, this test only needs to check that the indexing is performed on the attributes.
    indexed = B()[index]
    check_broadcastable(indexed.floattensor.shape, expected_shape)
    check_broadcastable(indexed.child.floattensor.shape, expected_shape)
    check_broadcastable(indexed.child.rotation.shape, expected_shape)
    check_broadcastable(indexed.child.shape, expected_shape)
    check_broadcastable(indexed.shape, expected_shape)


def test_dataclass_reduce_repeat() -> None:
    """Test reduction of repeated dimensions."""

    class Container(Dataclass):
        a: torch.Tensor
        b: SpatialDimension
        c: Rotation

    rng = RandomGenerator(10)

    a = rng.float32_tensor((5, 1, 1, 1))
    a_expanded = a.expand(5, 2, 3, 1)

    b = SpatialDimension(*rng.float32_tensor((3, 1, 1, 3)))
    b_expanded = SpatialDimension(*[x.expand(1, 2, 3) for x in b.zyx])

    c_matrix = torch.eye(3).reshape(1, 1, 3, 3)
    c_expanded = Rotation.from_matrix(c_matrix.expand(5, 2, 3, 3))

    test = Container(a_expanded, b_expanded, c_expanded)

    torch.testing.assert_close(test.a, a)
    torch.testing.assert_close(test.b.z, b.z)
    torch.testing.assert_close(test.b.y, b.y)
    torch.testing.assert_close(test.b.x, b.x)
    torch.testing.assert_close(test.c.as_matrix(), c_matrix)


def test_dataclass_split() -> None:
    """Test splitting of dataclasses."""
    a = A()

    split = a.split(dim=0, size=2, overlap=1, dilation=2)
    # The dilated span is 3, so overlap 1 gives stride 2.
    assert len(split) == 4
    assert split[0].shape == (2, 20)
    assert split[1] == a[(2, 4), ...]
    assert split[-1] == a[(6, 8), ...]

    split = a.split(dim=0, size=2, overlap=0, dilation=1)
    # 0 1, 2 3, 4 5, 6 7, 8 9
    assert len(split) == 5
    assert split[0].shape == (2, 20)
    assert split[1] == a[(2, 3), ...]
    assert split[-1] == a[(8, 9), ...]

    split = a.split(dim=-1, size=4, overlap=-4, dilation=1)
    # 0 1 2 3, 8 9 10 11, 16 17 18 19
    assert len(split) == 3
    assert split[0].shape == (10, 4)
    assert split[1] == a[..., (8, 9, 10, 11)]
    assert split[-1] == a[..., (16, 17, 18, 19)]


def test_dataclass_split_invalid() -> None:
    """Test invalid arguments passed to split."""
    a = A()
    with pytest.raises(ValueError):
        a.split(dim=0, size=2, dilation=0)
    with pytest.raises(IndexError):
        a.split(dim=-3, size=2, overlap=-1)
    with pytest.raises(IndexError):
        a.split(dim=3, size=2)
    with pytest.raises(IndexError):
        a.split(dim=-4, size=2, overlap=3)
    with pytest.raises(ValueError):
        a.split(dim=0, size=-2)


@pytest.mark.parametrize(
    ('length', 'size', 'overlap', 'dilation', 'expected'),
    [
        (6, 2, 0, 1, [[0, 1], [2, 3], [4, 5]]),
        (6, 2, 1, 1, [[0, 1], [1, 2], [2, 3], [3, 4], [4, 5]]),
        (6, 3, 2, 1, [[0, 1, 2], [1, 2, 3], [2, 3, 4], [3, 4, 5]]),
        (6, 2, 0, 2, [[0, 2], [3, 5]]),
        (6, 2, 1, 2, [[0, 2], [2, 4]]),
        (6, 2, -1, 1, [[0, 1], [3, 4]]),
        (9, 2, -1, 2, [[0, 2], [4, 6]]),
        (6, 3, 0, 2, [[0, 2, 4]]),
        (3, 2, 0, 2, [[0, 2]]),
        (3, 1, 0, 4, [[0], [1], [2]]),
        (3, 4, 0, 1, []),
        (0, 2, 0, 1, []),
    ],
)
def test_dataclass_split_windows(length, size, overlap, dilation, expected) -> None:
    """Splits contain full windows spaced by their dilated span minus overlap."""

    class Sample(Dataclass, auto_reduce_repeats=False):
        """One tensor to split."""

        data: torch.Tensor

    sample = Sample(torch.arange(length))
    chunks = sample.split(dim=-1, size=size, overlap=overlap, dilation=dilation)
    assert [chunk.data.tolist() for chunk in chunks] == expected


@pytest.mark.parametrize(
    ('kwargs', 'message'),
    [
        ({'size': 0}, 'Size must be larger than 0'),
        ({'size': -1, 'overlap': -2}, 'Size must be larger than 0'),
        ({'size': 2, 'overlap': 2}, 'Overlap must be smaller than size'),
        ({'size': 2, 'overlap': 3}, 'Overlap must be smaller than size'),
    ],
)
def test_dataclass_split_window_invalid(kwargs, message) -> None:
    """Reject empty windows and overlap at least as large as the window size."""
    with pytest.raises(ValueError, match=message):
        A().split(dim=0, **kwargs)


def test_dataclass_stack() -> None:
    """Test stacking of dataclasses."""
    a = A()
    b = A()
    c = A()

    stacked1 = a.stack(b, c)
    assert stacked1.shape == (1, 10, 20)  # repeats get reduced.

    a.floattensor = torch.ones(10, 20) * 1
    b.floattensor = torch.ones(10, 20) * 2
    c.floattensor = torch.ones(10, 20) * 3
    stacked2 = a.stack(b, c)
    assert stacked2.shape == (3, 10, 20)  # different values, no reduction.
    assert stacked2.split(dim=0, size=1) == (a[None], b[None], c[None])


def test_dataclass_concatenate() -> None:
    """Test concatenation of dataclasses."""
    a = A()
    b = A()
    c = A()
    concatenated = a.concatenate(b, c, dim=0)
    assert concatenated.shape == (30, 20)
    assert concatenated.floattensor.shape == (1, 20)  # broadcasted
    assert concatenated.floattensor2.shape == (30, 1)  # not broadcasted in concatenation dimension
    assert concatenated.split(dim=0, size=10) == (a, b, c)


def test_dataclass_concatenate_rotation_and_spatial_dimension() -> None:
    """Test concatenation of rotation and spatial dimension."""

    class SampleWithRotationandSpatialDimension(Dataclass):
        """Test dataclass"""

        data: torch.Tensor
        orientation: Rotation
        spatial_dimension: SpatialDimension[int]

    a = SampleWithRotationandSpatialDimension(
        data=torch.arange(12 * 2, dtype=torch.float32).reshape(12, 1, 1, 1, 2),
        orientation=Rotation.identity((1, 1, 1, 1, 1)),
        spatial_dimension=SpatialDimension(1, 2, 3),
    )
    b = SampleWithRotationandSpatialDimension(
        data=torch.arange(12, dtype=torch.float32).reshape(12, 1, 1, 1, 1),
        orientation=Rotation.from_euler('z', 1.0).reshape(1, 1, 1, 1, 1),
        spatial_dimension=SpatialDimension(1, 2, 3),
    )

    c = a.concatenate(b, dim=0)

    assert c.data.shape == (24, 1, 1, 1, 2)
    assert c.orientation.shape == (24, 1, 1, 1, 1)
    assert c.spatial_dimension == SpatialDimension(1, 2, 3)
    expected = torch.cat((a.data, b.data.expand(-1, -1, -1, -1, 2)), dim=0)
    assert torch.equal(c.data, expected)


def test_dataclass_concatenate_scalar_shape() -> None:
    """Test concatenation of scalar-shaped tensor and rotation fields."""

    class SampleWithRotationandSpatialDimension(Dataclass):
        """Test dataclass"""

        data: torch.Tensor
        orientation: Rotation
        spatial_dimension: SpatialDimension[int]

    a = SampleWithRotationandSpatialDimension(
        data=torch.tensor(1.0),
        orientation=Rotation.identity(),
        spatial_dimension=SpatialDimension(1, 2, 3),
    )
    b = SampleWithRotationandSpatialDimension(
        data=torch.tensor(2.0),
        orientation=Rotation.from_euler('z', 1.0),
        spatial_dimension=SpatialDimension(1, 2, 3),
    )

    c = a.concatenate(b, dim=0)

    expected_data = torch.cat((a.data.expand(1), b.data.expand(1)), dim=0)
    expected_orientation = a.orientation.reshape(1).concatenate(b.orientation.reshape(1), dim=0)

    assert c.data.shape == (2,)
    assert c.orientation.shape == (2,)
    assert c.spatial_dimension == SpatialDimension(1, 2, 3)
    assert torch.equal(c.data, expected_data)
    assert torch.equal(c.orientation.as_quat(), expected_orientation.as_quat())


@pytest.mark.parametrize('dim', [0, 1, -1])
@pytest.mark.parametrize('same', [False, True])
def test_dataclass_concatenate_nested_rotation_storage(dim: int, same: bool) -> None:
    """Concatenated rotations keep unrelated dimensions broadcasted in storage."""

    class Child(Dataclass):
        """Nested orientation metadata."""

        orientation: Rotation

    class Parent(Dataclass):
        """Data with a broadcasted orientation."""

        data: torch.Tensor
        child: Child

    a = Parent(torch.arange(2 * 16 * 32).reshape(2, 16, 32), Child(Rotation.identity()))
    b = Parent(a.data, Child(Rotation.from_euler('z', 0.0 if same else 1.0).reshape(1, 1)))
    result = a.concatenate(b, dim=dim)
    orientation = result.child.orientation
    expected_shape = [1, 1, 1]
    expected_shape[dim] = 1 if same else a.shape[dim] * 2
    assert orientation.shape == tuple(expected_shape)
    expected = torch.cat([obj.child.orientation.as_quat().expand(*obj.shape, 4) for obj in (a, b)], dim=dim % a.ndim)
    torch.testing.assert_close(orientation.as_quat().expand(*result.shape, 4), expected)
    quaternions = orientation._quaternions
    assert quaternions.untyped_storage().nbytes() <= 2 * a.shape[dim] * 4 * quaternions.element_size()


@pytest.mark.parametrize('dim', [0, 1, -1, -2])
@pytest.mark.parametrize('same', [False, True])
def test_dataclass_concatenate_nested_broadcast(dim: int, same: bool) -> None:
    """Nested fields inherit the parent's extent even with fewer dimensions."""

    class Child(Dataclass):
        """Broadcasted metadata with a scalar matrix size."""

        value: torch.Tensor
        position: SpatialDimension[torch.Tensor]
        matrix: SpatialDimension[int]

    class Parent(Dataclass):
        """Data supplying the full broadcast shape."""

        data: torch.Tensor
        child: Child

    a = Parent(
        torch.arange(12).reshape(3, 4),
        Child(torch.tensor(1), SpatialDimension(*(torch.tensor([1]) for _ in range(3))), SpatialDimension(1, 2, 3)),
    )
    b = a.clone()
    b.data = b.data + 12
    b.child.value = torch.tensor(1 if same else 2)
    b.child.position.x = torch.tensor([1 if same else 2])
    result = a.concatenate(b, dim=dim)
    shape = list(a.shape)
    shape[dim] *= 2
    assert result.shape == tuple(shape)
    assert result.child.matrix == a.child.matrix
    for field_a, field_b, actual in [
        (a.child.value, b.child.value, result.child.value),
        (a.child.position.x, b.child.position.x, result.child.position.x),
    ]:
        expected = torch.cat((field_a.expand(a.shape), field_b.expand(b.shape)), dim=dim)
        torch.testing.assert_close(actual.expand(shape), expected)
        assert actual.shape[dim] == (1 if same else shape[dim])


def test_dataclass_equal_nested_spatial_dimension() -> None:
    """Deep equality reduces tensor comparisons in nested SpatialDimensions."""
    position = SpatialDimension(*(torch.arange(3).reshape(3, 1, 1, 1, 1) for _ in range(3)))
    original = AcqInfo(position=position)
    copy = original.clone()
    assert original == copy
    unequal = original != copy
    assert unequal is False
    copy.position.x = copy.position.x.expand(3, 1, 1, 2, 1)
    assert original == copy
    copy.position.x = copy.position.x + 1
    assert original != copy
    copy.position.x = torch.arange(2).reshape(2, 1, 1, 1, 1)
    copy.position.y = copy.position.z = copy.position.x
    assert original != copy


def test_dataclass_equal() -> None:
    """Test __eq__ method of the dataclass."""
    a = A()
    assert a == a  # same instance
    b = A()
    assert b == a  # same shape and values
    a.floattensor = a.floattensor.expand(b.shape)  # broadcasting does not change equality
    assert b == a
    b.floattensor[0, 0] = 123
    assert b != a  # different values


def test_dataclass_swapdims() -> None:
    """Test swapdims method of the dataclass."""
    a = A()
    b = a.swapdims(0, 1)
    assert b.shape == (20, 10)
    assert a.shape == (10, 20)


def test_dataclass_squeeze_none() -> None:
    """Test squeeze method without an explicit dimension."""
    a = A()
    b = a.unsqueeze(0).squeeze()
    assert b.shape == a.shape
    assert b == a


def test_dataclass_squeeze_dim() -> None:
    """Test squeeze method with an explicit dimension."""
    a = A()
    b = a.unsqueeze(0).squeeze(0)
    assert b.shape == a.shape
    assert b == a


def test_dataclass_squeeze_dims() -> None:
    """Test squeeze method with multiple dimensions."""
    a = A()
    b = a.unsqueeze(0).unsqueeze(-1).squeeze((0, -1))
    assert b.shape == a.shape
    assert b == a


def test_dataclass_unsqueeze() -> None:
    """Test unsqueeze method."""
    a = A()
    assert a.unsqueeze(0).shape == (1, 10, 20)
    assert a.unsqueeze(1).shape == (10, 1, 20)
    assert a.unsqueeze(-1).shape == (10, 20, 1)


def test_dataclass_unsqueeze_multiple() -> None:
    """Test unsqueeze method with multiple dimensions."""
    a = A()
    assert a.unsqueeze(1, n=2).shape == (10, 1, 1, 20)


def test_dataclass_unsqueeze_invalid() -> None:
    """Test unsqueeze method with invalid input."""
    a = A()
    with pytest.raises(ValueError, match='n must be non-negative'):
        a.unsqueeze(0, n=-1)


def test_dataclass_rearrange_permute() -> None:
    """Test rearrange method of the dataclass."""
    a = A()
    b = a.rearrange('dim1 dim2 -> dim2 dim1')
    assert b.shape == a.shape[::-1]


def test_dataclass_rearrange_flatten() -> None:
    """Test rearrange method of the dataclass."""
    a = A()
    b = a.rearrange('dim1 dim2 -> (dim1 dim2)')
    assert b.shape == (a.shape.numel(),)


def test_dataclass_rearrange_split() -> None:
    """Test rearrange method of the dataclass."""
    a = A()
    assert a.shape == (10, 20)
    b = a.rearrange('(block1 dim1) (dim2 block2) -> (block1 block2) dim1 dim2', block1=2, block2=4)
    assert b.shape == (8, 5, 5)


def test_dataclass_rearrange_einops() -> None:
    """Using einops with dataclass should raise an error."""
    a = A()
    with pytest.raises(NotImplementedError, match='rearrange method'):
        einops.rearrange(a, 'dim1 dim2 -> dim2 dim1')


def test_dataclass_shape() -> None:
    """Test shape property of the dataclass."""
    a = A()
    assert a.shape == (10, 20)
    assert len(a) == 10


def test_dataclass_detach() -> None:
    """Test detach method of the dataclass."""
    b = B()
    original = b.child.floattensor.clone()
    parameter1 = torch.tensor(2.0, requires_grad=True)
    parameter2 = torch.tensor(3.0, requires_grad=True)
    b.child.floattensor = b.child.floattensor * parameter1
    detached = b.detach()
    detached.child.floattensor = detached.child.floattensor * parameter2
    detached.child.floattensor.sum().backward()

    torch.testing.assert_close(b.child.floattensor, original * parameter1, msg='original should not change.')
    assert b.child.floattensor.requires_grad, 'original should not be detached.'
    assert b.child.floattensor2.data_ptr() == detached.child.floattensor2.data_ptr(), 'data is not shared.'
    assert parameter1.grad is None, 'detached after multiplication -> no gradient should be computed'
    assert parameter2.grad is not None, 'used after the detach -> gradient should be computed'


def test_dataclass_save_as_mr2_roundtrip(tmp_path: Path) -> None:
    """Test MR2 roundtrip for a simple dataclass."""
    dataclass = A()
    filepath = tmp_path / 'dataclass_a.mr2'

    dataclass.save_as_mr2(filepath)
    reloaded = A.from_file(filepath)

    torch.testing.assert_close(reloaded.floattensor, dataclass.floattensor)
    torch.testing.assert_close(reloaded.floattensor2, dataclass.floattensor2)
    torch.testing.assert_close(reloaded.complextensor, dataclass.complextensor)
    torch.testing.assert_close(reloaded.inttensor, dataclass.inttensor)
    torch.testing.assert_close(reloaded.booltensor, dataclass.booltensor)
    assert reloaded.rotation.approx_equal(dataclass.rotation).all()


def test_kdata_save_as_mr2_roundtrip(consistently_shaped_kdata: KData, tmp_path: Path) -> None:
    """Test MR2 roundtrip for KData."""
    filepath = tmp_path / 'kdata.mr2'

    consistently_shaped_kdata.save_as_mr2(filepath)
    reloaded = KData.from_file(filepath)

    torch.testing.assert_close(reloaded.data, consistently_shaped_kdata.data)
    torch.testing.assert_close(reloaded.traj.as_tensor(), consistently_shaped_kdata.traj.as_tensor())
    torch.testing.assert_close(
        reloaded.header.acq_info.orientation.as_matrix(),
        consistently_shaped_kdata.header.acq_info.orientation.as_matrix(),
    )
    torch.testing.assert_close(
        reloaded.header.acq_info.position.z, consistently_shaped_kdata.header.acq_info.position.z
    )
    torch.testing.assert_close(
        reloaded.header.acq_info.position.y, consistently_shaped_kdata.header.acq_info.position.y
    )
    torch.testing.assert_close(
        reloaded.header.acq_info.position.x, consistently_shaped_kdata.header.acq_info.position.x
    )
    assert reloaded.header.recon_matrix == consistently_shaped_kdata.header.recon_matrix
    assert reloaded.header.encoding_matrix == consistently_shaped_kdata.header.encoding_matrix
    assert reloaded.header.recon_fov == consistently_shaped_kdata.header.recon_fov
    assert reloaded.header.encoding_fov == consistently_shaped_kdata.header.encoding_fov


@pytest.mark.parametrize('use_buffer', [False, True])
def test_idata_save_as_mr2_roundtrip(random_kheader, random_test_data, tmp_path: Path, use_buffer) -> None:
    """Test MR2 roundtrip for IData."""
    idata = IData.from_tensor_and_kheader(data=random_test_data, header=random_kheader)
    filepath = tmp_path / 'idata.mr2'

    idata.save_as_mr2(filepath)
    source = io.BytesIO(filepath.read_bytes()) if use_buffer else filepath
    reloaded = IData.from_file(source)
    if isinstance(source, io.BytesIO):
        assert not source.closed

    torch.testing.assert_close(reloaded.data, idata.data)
    torch.testing.assert_close(reloaded.header.position.z, idata.header.position.z)
    torch.testing.assert_close(reloaded.header.position.y, idata.header.position.y)
    torch.testing.assert_close(reloaded.header.position.x, idata.header.position.x)
    assert reloaded.header.orientation.approx_equal(idata.header.orientation).all()
    assert reloaded.header.resolution == idata.header.resolution


def test_dataclass_from_mr2_wrong_type_raises(tmp_path: Path) -> None:
    """Test that loading an MR2 file into the wrong class raises an error."""
    dataclass = A()
    filepath = tmp_path / 'dataclass_a.mr2'
    dataclass.save_as_mr2(filepath)

    with pytest.raises(ValueError, match='does not match requested type'):
        B.from_file(filepath)


@pytest.mark.parametrize(('module_name', 'class_name'), [('os', 'system'), ('mr2.utils', 'RandomGenerator')])
@pytest.mark.parametrize('stored_type', ['group', 'enum'])
def test_mr2_rejects_arbitrary_callables(tmp_path, module_name, class_name, stored_type):
    """File metadata cannot select arbitrary callables for nested values."""
    filename = tmp_path / 'invalid.mr2'
    A().save_as_mr2(filename)
    with h5py.File(filename, 'a') as file:
        del file['rotation']
        if stored_type == 'group':
            item = file.create_group('rotation')
        else:
            item = file.create_dataset('rotation', data='unused')
            item.attrs['py_type'] = 'enum'
        item.attrs['py_module'] = module_name
        item.attrs['class_name'] = class_name
    with pytest.raises(ValueError, match='Unsupported MR2'):
        A.from_file(filename)
