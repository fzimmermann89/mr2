"""Tissue property tables with literature values for 1.5 T, 3 T and 7 T."""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from types import MappingProxyType

import torch

GAMMA_BAR = 42.577478e6
"""Gyromagnetic ratio of 1H divided by 2 pi [Hz/T]."""

FAT_CHEMICAL_SHIFT_PPM = -3.4
"""Chemical shift of the main (methylene) fat peak relative to water [ppm].

The methylene peak is at 1.3 ppm and water at 4.7 ppm [Hamilton2011]_. A single peak is used.

References
----------
.. [Hamilton2011] Hamilton G, Yokoo T, Bydder M, et al. (2011) In vivo characterization of the liver fat 1H MR spectrum.
   NMR Biomed 24:784-790. https://doi.org/10.1002/nbm.1622
"""


@dataclass(frozen=True)
class Distribution:
    """Literature value of a tissue property with its spread and source.

    Values are drawn from a log-normal distribution with the given mean and standard deviation, so they stay positive.
    """

    mean: float
    """Mean value."""

    sd: float | None
    """Standard deviation. `None` if not reported, not zero spread."""

    citation: str
    """Source of the value."""

    assumed: bool = False
    """`True` if the value is a proxy (another tissue, another field strength, or an assumption)."""

    def __post_init__(self) -> None:
        """Check the values."""
        if not math.isfinite(self.mean) or self.mean < 0:
            raise ValueError('The mean must be finite and non-negative.')
        if self.sd is not None and (not math.isfinite(self.sd) or self.sd < 0):
            raise ValueError('The standard deviation must be finite and non-negative.')
        if not self.citation:
            raise ValueError('A citation is required.')

    def log_normal_parameters(self, spread: float = 1.0, default_cv: float = 0.1) -> tuple[float, float]:
        """Get the parameters of the log-normal distribution.

        Parameters
        ----------
        spread
            Factor applied to the standard deviation.
        default_cv
            Coefficient of variation (sd / mean) used if no standard deviation is reported.

        Returns
        -------
            Mean and standard deviation of the logarithm of the value.
        """
        if self.mean == 0:
            return -math.inf, 0.0
        cv = (self.sd / self.mean if self.sd is not None else default_cv) * spread
        sigma2 = math.log1p(cv**2)
        return math.log(self.mean) - sigma2 / 2, math.sqrt(sigma2)


@dataclass(frozen=True)
class TissueProperties:
    """MR properties of a tissue at one field strength."""

    m0: Distribution
    """Proton density relative to water."""

    t1: Distribution
    """Longitudinal relaxation time [s]."""

    t2: Distribution
    """Transverse relaxation time [s]."""

    t2star: Distribution
    """Effective transverse relaxation time [s]. Used to derive the reversible part, T2', of each draw."""

    adc: Distribution
    """Apparent diffusion coefficient [m^2/s]."""

    chemical_shift_ppm: float = 0.0
    """Chemical shift relative to water [ppm]."""

    def __post_init__(self) -> None:
        """Check that the relaxation times are positive."""
        for name in ('t1', 't2', 't2star'):
            if getattr(self, name).mean <= 0:
                raise ValueError(f'The mean of {name} must be positive.')


_BW = 'BrainWeb MRISIM tissue_mr_parameters.txt (1996), https://brainweb.bic.mni.mcgill.ca/brainweb/tissue_mr_parameters.txt'
_ST = (
    'Stanisz GJ et al. (2005) T1, T2 relaxation and magnetization transfer in tissue at 3T. '
    'Magn Reson Med 54:507-512, Table 1, https://doi.org/10.1002/mrm.20605; excised animal tissue at 37 C, human blood'
)
_SH = (
    'Shin et al. (2025), Table 3, mean +- between-subject SD of 4 subjects, https://doi.org/10.1002/mrm.30624; '
    'whole-brain GM and WM at 3 T'
)
_RO = (
    'Rooney WD et al. (2007) Magnetic field and tissue dependencies of human brain longitudinal 1H2O relaxation in '
    'vivo. Magn Reson Med 57:308-318, https://doi.org/10.1002/mrm.21122'
)
_SP = (
    'Spijkerman JM et al. (2018) T2 mapping of cerebrospinal fluid: 3 T versus 7 T. MAGMA 31:415-424, '
    'https://doi.org/10.1007/s10334-017-0659-3; ventricular CSF'
)
_DB = (
    'de Bazelaire CMJ et al. (2004) MR imaging relaxation times of abdominal and pelvic tissues measured in vivo at '
    '3.0 T. Radiology 230:652-659, https://doi.org/10.1148/radiol.2303021331; subcutaneous fat'
)
_IT = (
    "IT'IS Foundation tissue database, relaxation times, subcutaneous fat at 1.5 T, mean of 2 studies, "
    'https://itis.swiss/virtual-population/tissue-properties/database/relaxation-times/'
)
_CA = (
    'Caan MWA et al. (2019) MP2RAGEME: T1, T2*, and QSM mapping in one sequence at 7 tesla. '
    'Hum Brain Mapp 40:1786-1798, Table 1, https://doi.org/10.1002/hbm.24490'  # typos: ignore
)
_JO = (
    'Jordan CD et al. (2013) Musculoskeletal MRI at 3.0T and 7.0T: a comparison of relaxation times and image '
    'contrast. Eur J Radiol 82:734-739, Tables 3 and 4, https://doi.org/10.1016/j.ejrad.2011.09.021'
)
_RA = (
    'Rane SD, Gore JC (2013) Measurement of T1 of human arterial and venous blood at 7T. Magn Reson Imaging '
    '31:477-479, https://doi.org/10.1016/j.mri.2012.08.008; superior sagittal sinus in vivo'
)
_KR = (
    'Krishnamurthy LC et al. (2014) Dependence of blood T2 on oxygenation at 7 T. Magn Reson Med 71:2035-2042, '
    'https://doi.org/10.1002/mrm.24868; superior sagittal sinus (venous) in vivo, arterial blood T2 is longer'
)
_WE = (
    'West J et al. (2014) Normal appearing and diffusely abnormal white matter in patients with multiple sclerosis '
    'assessed with quantitative MR. PLoS One 9:e95161, https://doi.org/10.1371/journal.pone.0095161; '
    'MS lesions at 1.5 T'
)
_HE = (
    'Helenius J et al. (2002) Diffusion-weighted MR imaging in normal human brains in various age groups. '
    'AJNR Am J Neuroradiol 23:194-199, https://www.ajnr.org/content/23/2/194'
)
_HO = (
    'Holz M, Heil SR, Sacco A (2000) Temperature-dependent self-diffusion coefficients of water. Phys Chem Chem Phys '
    '2:4740-4742, https://doi.org/10.1039/b005319h; free water at 37 C'
)
_LI = 'Li et al. (2014), Table 2, https://doi.org/10.1002/nbm.3159; DTI mean diffusivity of 8 thigh muscles at 3 T'
_FU = 'Funck et al. (2018), https://doi.org/10.1002/mrm.26919; whole blood at 37 C'
_WD = 'Weidlich et al., ISMRM 2018 #2511; lipid ADC of subcutaneous fat, an upper bound'


def _measured(mean: float, sd: float | None, citation: str) -> Distribution:
    return Distribution(mean, sd, citation)


def _proxy(mean: float, sd: float | None, citation: str) -> Distribution:
    return Distribution(mean, sd, citation, assumed=True)


def _assumed(mean: float, reason: str) -> Distribution:
    return Distribution(mean, None, 'Assumption: ' + reason, assumed=True)


def _as_proxy(distribution: Distribution, reason: str) -> Distribution:
    return replace(distribution, citation=distribution.citation + '; ' + reason, assumed=True)


# Field-independent properties: proton density, diffusion
_M0 = {
    'csf': _proxy(1.0, None, _BW),
    'gry': _proxy(0.86, None, _BW),
    'wht': _proxy(0.77, None, _BW),  # typos: ignore
    'fat': _proxy(1.0, None, _BW),
    'mus': _proxy(1.0, None, _BW),
    'ves': _proxy(0.86, None, _BW + '; grey matter value used for vessels'),
    'skl': _assumed(0.0, 'cortical bone has no signal at clinical echo times'),
    'lesion': _measured(0.822, 0.038, _WE),
}
_ADC = {
    'csf': _measured(3.04e-9, None, _HO),
    'gry': _measured(0.89e-9, 0.04e-9, _HE + '; cortical grey matter at 1.5 T'),
    'wht': _measured(0.70e-9, 0.03e-9, _HE + '; white matter at 1.5 T'),  # typos: ignore
    'fat': _measured(1.83e-11, None, _WD),
    'mus': _measured(1.78e-9, 0.08e-9, _LI),
    'ves': _measured(1.54e-9, 0.12e-9, _FU),
    'skl': _assumed(0.0, 'no mobile water in cortical bone'),
    'lesion': _assumed(1.2e-9, 'MS lesion mean diffusivity of about 1.2e-9 m^2/s'),
}


def _proxy_of(properties: TissueProperties, reason: str, chemical_shift_ppm: float = 0.0) -> TissueProperties:
    """Use the properties of another tissue."""
    return TissueProperties(
        m0=_as_proxy(properties.m0, reason),
        t1=_as_proxy(properties.t1, reason),
        t2=_as_proxy(properties.t2, reason),
        t2star=_as_proxy(properties.t2star, reason),
        adc=_as_proxy(properties.adc, reason),
        chemical_shift_ppm=chemical_shift_ppm,
    )


def _proxies(table: dict[str, TissueProperties]) -> None:
    """Add the classes that use another class's values, in place."""
    for name in ('dura', 'm-s', 'fat2'):
        table[name] = _proxy_of(table['mus'], f'muscle used for {name}')
    if 'mrw' not in table:
        table['mrw'] = _proxy_of(table['fat'], 'fat used for marrow', FAT_CHEMICAL_SHIFT_PPM)


def _table(relaxation: Mapping[str, tuple[Distribution, Distribution, Distribution]]) -> Mapping[str, TissueProperties]:
    """Combine the relaxation times of one field strength with the field-independent properties."""
    table = {}
    for name, (t1, t2, t2star) in relaxation.items():
        if name == 'mrw':  # marrow relaxation is measured at 7 T only, the other properties are those of fat
            m0, adc = _as_proxy(_M0['fat'], 'fat used for marrow'), _as_proxy(_ADC['fat'], 'fat used for marrow')
        else:
            m0, adc = _M0[name], _ADC[name]
        shift = FAT_CHEMICAL_SHIFT_PPM if name in ('fat', 'mrw') else 0.0
        table[name] = TissueProperties(m0, t1, t2, t2star, adc, shift)
    _proxies(table)
    return MappingProxyType(table)


_SKULL = (
    _proxy(1.0, None, _BW + '; skull'),
    _proxy(0.001, None, _BW + '; skull'),
    _proxy(0.001, None, _BW + '; skull'),
)

_WM_15 = (_proxy(0.884, 0.050, _ST + '; 1.5 T'), _proxy(0.072, 0.004, _ST + '; 1.5 T'))
_WM_3 = (_proxy(1.084, 0.045, _ST + '; 3 T'), _proxy(0.069, 0.003, _ST + '; 3 T'))
_WM_7 = (_measured(1.19, 0.02, _CA), _as_proxy(_WM_3[1], '3 T value used at 7 T'))

_RELAXATION_15 = {
    'wht': (*_WM_15, _assumed(0.061, _BW + '; legacy T2* prior')),  # typos: ignore
    'gry': (
        _proxy(1.124, 0.050, _ST + '; 1.5 T'),
        _proxy(0.095, 0.008, _ST + '; 1.5 T'),
        _assumed(0.069, _BW + '; legacy T2* prior'),
    ),
    'csf': (
        _measured(4.4, None, _RO + '; nearly field independent'),
        _as_proxy(_measured(2.03, None, _SP), '3 T value used at 1.5 T'),
        _assumed(2.03, 'CSF T2* = T2'),
    ),
    'mus': (
        _proxy(1.008, 0.020, _ST + '; 1.5 T'),
        _proxy(0.044, 0.006, _ST + '; 1.5 T'),
        _assumed(0.030, _BW + '; legacy T2* prior'),
    ),
    'ves': (
        _proxy(1.441, 0.120, _ST + '; 1.5 T'),
        _proxy(0.290, 0.030, _ST + '; 1.5 T'),
        _assumed(0.069, _BW + '; legacy grey matter T2* prior'),
    ),
    'fat': (
        _measured(0.3124, 0.029, _IT),
        _measured(0.1174, 0.0564, _IT),
        _assumed(0.058, _BW + '; legacy T2* prior'),
    ),
    'skl': _SKULL,
    'lesion': (_measured(0.917, 0.093, _WE), _measured(0.125, 0.014, _WE), _assumed(0.1, 'T2* = 0.8 T2')),
}

_RELAXATION_3 = {
    'wht': (*_WM_3, _measured(0.0515, 0.0022, _SH)),  # typos: ignore
    'gry': (_proxy(1.820, 0.114, _ST + '; 3 T'), _proxy(0.099, 0.007, _ST + '; 3 T'), _measured(0.0559, 0.0018, _SH)),
    'csf': (
        _measured(4.4, None, _RO + '; nearly field independent'),
        _measured(2.03, None, _SP),
        _assumed(2.03, 'CSF T2* = T2'),
    ),
    'mus': (
        _proxy(1.412, 0.013, _ST + '; 3 T'),
        _proxy(0.050, 0.004, _ST + '; 3 T'),
        _assumed(0.030, _BW + '; legacy T2* prior'),
    ),
    'ves': (
        _proxy(1.932, 0.085, _ST + '; 3 T'),
        _proxy(0.275, 0.050, _ST + '; 3 T'),
        _assumed(0.069, _BW + '; legacy grey matter T2* prior'),
    ),
    'fat': (_measured(0.382, 0.013, _DB), _measured(0.068, 0.004, _DB), _assumed(0.058, _BW + '; legacy T2* prior')),
    'skl': _SKULL,
    'lesion': (
        _assumed(1.084 * 1.51, 'white matter T1 times the lesion / white matter ratio 1.51 of ' + _WE),
        _assumed(0.069 * 1.61, 'white matter T2 times the lesion / white matter ratio 1.61 of ' + _WE),
        _assumed(0.069 * 1.61 * 0.8, 'T2* = 0.8 T2'),
    ),
}

_RELAXATION_7 = {
    'wht': (*_WM_7, _measured(0.0267, 0.0001, _CA)),  # typos: ignore
    'gry': (
        _measured(2.0, 0.08, _CA),
        _as_proxy(_RELAXATION_3['gry'][1], '3 T value used at 7 T'),
        _measured(0.0324, 0.0007, _CA),
    ),
    'csf': (
        _measured(4.3, 0.2, _RO + '; ventricular CSF at 7 T'),
        _measured(1.05, None, _SP + ' at 7 T'),
        _assumed(1.05, 'CSF T2* = T2'),
    ),
    'mus': (
        _measured(1.5525, 0.0973, _JO + '; lateral gastrocnemius'),
        _measured(0.023, 0.001, _JO + '; lateral gastrocnemius'),
        _assumed(0.018, 'T2* = 0.8 T2'),
    ),
    'ves': (_measured(2.45, 0.11, _RA), _measured(0.025, 0.0048, _KR), _assumed(0.020, 'T2* = 0.8 T2')),
    'fat': (
        _measured(0.5831, 0.0221, _JO + '; subcutaneous fat of the knee'),
        _measured(0.0461, 0.0017, _JO + '; subcutaneous fat of the knee'),
        _assumed(0.037, 'T2* = 0.8 T2'),
    ),
    'mrw': (
        _measured(0.5487, 0.0118, _JO + '; femoral bone marrow'),
        _measured(0.0467, 0.0008, _JO + '; femoral bone marrow'),
        _assumed(0.037, 'T2* = 0.8 T2'),
    ),
    'skl': _SKULL,
    'lesion': (
        _assumed(1.19 * 1.51, 'white matter T1 times the lesion / white matter ratio 1.51 of ' + _WE),
        _assumed(0.069 * 1.61, 'white matter T2 times the lesion / white matter ratio 1.61 of ' + _WE),
        _assumed(0.069 * 1.61 * 0.8, 'T2* = 0.8 T2'),
    ),
}

BRAINWEB_TISSUES: Mapping[float, Mapping[str, TissueProperties]] = MappingProxyType(
    {1.5: _table(_RELAXATION_15), 3.0: _table(_RELAXATION_3), 7.0: _table(_RELAXATION_7)}
)
"""Tissue properties of the BrainWeb classes and of white matter lesions at 1.5 T, 3 T and 7 T.

Keys are the field strength [T] and the BrainWeb class name (`skl` skull, `gry` grey matter, `wht` white matter,
`csf` cerebrospinal fluid, `mrw` bone marrow, `dura` dura, `fat` fat, `fat2` fat and tissue, `mus` muscle,
`m-s` muscle and skin, `ves` vessels) or `lesion`.

Each value keeps its source. Values marked `assumed` are proxies: excised animal tissue, another tissue, another field
strength, or an assumption. Fat and marrow have the chemical shift `FAT_CHEMICAL_SHIFT_PPM`.
"""


def sample_tissue_table(
    tissues: Mapping[str, TissueProperties],
    classnames: Sequence[str],
    generators: Sequence[torch.Generator],
    field_strength: float,
    spread: float = 1.0,
    default_cv: float = 0.1,
    max_t2star_t2_ratio: float = 0.95,
) -> dict[str, torch.Tensor]:
    """Draw tissue properties for each sample.

    Each property of each class is drawn from a log-normal distribution with the literature mean and standard
    deviation. T2 is limited to T1, and T2' is limited such that T2* is at most `max_t2star_t2_ratio` T2.

    Parameters
    ----------
    tissues
        Properties of each class, for example ``BRAINWEB_TISSUES[3.0]``.
    classnames
        Classes to draw.
    generators
        One random number generator per sample.
    field_strength
        Field strength [T], used to convert the chemical shift to Hz.
    spread
        Factor applied to all standard deviations. Use values > 1 for more variation in training data, 0 for the mean
        values.
    default_cv
        Coefficient of variation used if no standard deviation is reported.
    max_t2star_t2_ratio
        Upper limit of T2* / T2.

    Returns
    -------
        Dictionary with `m0`, `r1` [1/s], `r2` [1/s], `r2prime` [1/s], `adc` [m^2/s] and `chemical_shift` [Hz],
        each with shape `(batch, classes)`.
    """
    if not 0 < max_t2star_t2_ratio < 1:
        raise ValueError('max_t2star_t2_ratio must be in (0, 1).')
    keys = ('m0', 't1', 't2', 't2star', 'adc')
    try:
        parameters = torch.tensor(
            [
                [getattr(tissues[name], key).log_normal_parameters(spread, default_cv) for key in keys]
                for name in classnames
            ],
            dtype=torch.float64,
        )  # (classes, properties, 2)
    except KeyError as e:
        raise KeyError(f'No tissue properties for class {e}.') from None
    noise = torch.stack([torch.randn(len(classnames), len(keys), generator=g, dtype=torch.float64) for g in generators])
    values = torch.exp(parameters[..., 0] + parameters[..., 1] * noise)  # (batch, classes, properties)
    m0, t1, t2, t2star, adc = values.unbind(-1)
    t2 = torch.minimum(t2, t1)
    r2 = 1 / t2
    r2prime = torch.maximum(1 / t2star - r2, r2 * (1 / max_t2star_t2_ratio - 1))
    shift_ppm = torch.tensor([tissues[name].chemical_shift_ppm for name in classnames], dtype=torch.float64)
    chemical_shift = (shift_ppm * 1e-6 * GAMMA_BAR * field_strength).expand(len(generators), -1)
    result = {'m0': m0, 'r1': 1 / t1, 'r2': r2, 'r2prime': r2prime, 'adc': adc, 'chemical_shift': chemical_shift}
    return {k: v.float() for k, v in result.items()}
