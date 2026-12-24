"""Tests for simulation of coil sensitivities."""

import torch
from mr2.data import SpatialDimension
from mr2.phantoms.coils import birdcage_2d


def test_birdcage_sensitivities_shape():
    n_z = 1
    n_y = 200
    n_x = 150
    n_coils = 4
    image_dimension = SpatialDimension(z=n_z, y=n_y, x=n_x)
    simulated_coil_sensitivities = birdcage_2d(n_coils, image_dimension)
    assert simulated_coil_sensitivities.shape == (1, n_coils, n_z, n_y, n_x)


def test_birdcage_sensitivities_centered():
    """All coils have the same sensitivity in the center for odd matrix sizes."""
    center = birdcage_2d(4, SpatialDimension(1, 5, 5), normalize_with_rss=False).abs()[0, :, 0, 2, 2]
    torch.testing.assert_close(center, center[:1].expand(4))
