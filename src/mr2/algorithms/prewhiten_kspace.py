"""Prewhiten k-space data."""

from copy import deepcopy

import torch
from einops import einsum, parse_shape, rearrange

from mr2.data.KData import KData
from mr2.data.KNoise import KNoise


def prewhiten_kspace(kdata: KData, knoise: KNoise, scale_factor: float | torch.Tensor = 1.0) -> KData:
    """Calculate noise prewhitening matrix and decorrelate coils.

    Steps:

    - Calculate noise correlation matrix :math:`N`.
    - Carry out Cholesky decomposition :math:`L L^H = N`.
    - Estimate noise decorrelation matrix :math:`D = L^{-1}`.
    - Apply :math:`D` to k-space data.

    More information can be found in [ISMa]_ [HAN2014]_ [ROE1990]_.

    If the noise data has more samples in the 'other'-dimensions (batch/slice/...),
    the covariance matrix is calculated independently for each sample in these dimensions.
    Singleton leading dimensions in ``knoise`` are broadcast over matching dimensions in ``kdata``.
    Noise is moved to the k-space device without modifying the supplied noise data.

    Parameters
    ----------
    kdata
        K-space data.
    knoise
        Noise measurements.
    scale_factor
        Square root is applied on the noise covariance matrix. Used to adjust for effective noise bandwidth
        and difference in sampling rate between noise calibration and actual measurement:
        ``scale_factor = (T_acq_dwell/T_noise_dwell)*NoiseReceiverBandwidthRatio``

    Returns
    -------
        Prewhitened *copy* of k-space data.

    References
    ----------
    .. [ISMa] ISMRMRD Python tools https://github.com/ismrmrd/ismrmrd-python-tools
    .. [HAN2014] Hansen M, Kellman P (2014) Image reconstruction: An overview for clinicians. JMRI 41(3)
            https://doi.org/10.1002/jmri.24687
    .. [ROE1990] Roemer P, Mueller O (1990) The NMR phased array. MRM 16(2)
            https://doi.org/10.1002/mrm.1910160203
    """
    whitened = _prewhiten_tensor(kdata.data, knoise) * (scale_factor**0.5)
    return KData(deepcopy(kdata.header), whitened, deepcopy(kdata.traj))


def _prewhiten_tensor(data: torch.Tensor, knoise: KNoise) -> torch.Tensor:
    """Apply the inverse noise Cholesky factor to tensors shaped (..., coils, z, y, x)."""
    # Reshape noise to (..., coil, everything else)
    noise = rearrange(knoise.data.to(device=data.device), '... coils k2 k1 k0 -> ... coils (k2 k1 k0)')

    # Calculate noise covariance matrix and Cholesky decomposition
    noise_cov = (1.0 / (noise.shape[-1])) * einsum(
        noise, noise.conj(), '... coil1 everythingelse, ... coil2 everythingelse -> ... coil1 coil2'
    )

    cholsky = torch.linalg.cholesky(noise_cov)

    kdata_flat = rearrange(data, '... coils k2 k1 k0 -> ... coils (k2 k1 k0)')
    # Solving for the small whitening matrix first avoids a slow triangular solve for many samples on the GPU
    identity = torch.eye(cholsky.shape[-1], dtype=cholsky.dtype, device=cholsky.device)
    whitening = torch.linalg.solve_triangular(cholsky, identity, upper=False)
    dtype = torch.promote_types(whitening.dtype, kdata_flat.dtype)
    whitened = whitening.to(dtype) @ kdata_flat.to(dtype)
    whitened = rearrange(whitened, '... coil (k2 k1 k0) -> ... coil k2 k1 k0', **parse_shape(data, '... k2 k1 k0'))
    return whitened
