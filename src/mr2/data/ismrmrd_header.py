"""Common ISMRMRD encoding metadata for scanner readers."""

from collections.abc import Sequence

from ismrmrd import xsd

__all__: list[str] = []


def make_header(
    *,
    system: xsd.acquisitionSystemInformationType,
    frequency_hz: int,
    matrix: Sequence[int],
    fov_mm: Sequence[float],
    encoding_matrix: Sequence[int],
    encoding_fov_mm: Sequence[float],
    encoding_counts: tuple[int, int],
    centers: tuple[int, int],
) -> xsd.ismrmrdHeader:
    """Build an ISMRMRD header for one encoding.

    Parameters
    ----------
    system
        Scanner manufacturer, model and receiver information.
    frequency_hz
        Proton resonance frequency in Hz.
    matrix
        Reconstruction matrix in x, y, z order.
    fov_mm
        Reconstructed field of view in mm, in x, y, z order.
    encoding_matrix
        Full encoding grid before cropping or undersampling, in x, y, z order.
    encoding_fov_mm
        Encoded field of view in mm, including oversampling.
    encoding_counts
        Number of possible line and partition indices, including skipped Cartesian steps.
    centers
        Phase and partition counters at the center of k-space.

    Returns
    -------
        Header with spatial encoding and system information. The reader adds sequence-specific fields.
    """

    def space(size: Sequence[int], fov: Sequence[float]) -> xsd.encodingSpaceType:
        """Validate the three spatial dimensions and build the corresponding ISMRMRD space."""
        if len(size) != 3 or len(fov) != 3 or min(size) <= 0 or min(fov) <= 0:
            raise ValueError(f'Invalid {system.systemVendor} matrix {size} or field of view {fov}.')
        return xsd.encodingSpaceType(
            matrixSize=xsd.matrixSizeType(x=size[0], y=size[1], z=size[2]),
            fieldOfView_mm=xsd.fieldOfViewMm(x=fov[0], y=fov[1], z=fov[2]),
        )

    if min(encoding_counts) <= 0:
        raise ValueError('Encoding counts must be positive.')
    limits = xsd.encodingLimitsType(
        kspace_encoding_step_1=xsd.limitType(minimum=0, maximum=encoding_counts[0] - 1, center=centers[0]),
        kspace_encoding_step_2=xsd.limitType(minimum=0, maximum=encoding_counts[1] - 1, center=centers[1]),
    )
    encoding = xsd.encodingType(
        encodedSpace=space(encoding_matrix, encoding_fov_mm),
        reconSpace=space(matrix, fov_mm),
        encodingLimits=limits,
        trajectory=xsd.trajectoryType.OTHER,
    )
    return xsd.ismrmrdHeader(
        experimentalConditions=xsd.experimentalConditionsType(H1resonanceFrequency_Hz=frequency_hz),
        acquisitionSystemInformation=system,
        encoding=[encoding],
    )
