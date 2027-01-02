"""Tests for lightweight UI-independent reconstruction progress reporting."""

from collections.abc import Callable, Sequence
from functools import partial
from itertools import groupby

import pytest
import torch
from mr2.algorithms.optimizers.admm import ADMML2Status, _admm_l2
from mr2.algorithms.optimizers.OptimizerStatus import OptimizerStatus
from mr2.algorithms.optimizers.pdhg import PDHGStatus
from mr2.algorithms.reconstruction import (
    ConvDecoderReconstruction,
    DirectReconstruction,
    GaussianSplatReconstruction,
    GrappaReconstruction,
    LowRankReconstruction,
    PlugAndPlayReconstruction,
    Reconstruction,
    ReconstructionProgress,
    RegularizedIterativeSENSEReconstruction,
    TotalVariationRegularizedReconstruction,
)
from mr2.data import CsmData, DcfData, KData, KTrajectory
from mr2.nn.nets.ConvDecoder import ConvDecoder
from mr2.operators import DensityCompensationOp, FastFourierOp, FiniteDifferenceOp, FourierOp, IdentityOp
from mr2.utils import RandomGenerator, unsqueeze_at
from tests.algorithms.reconstruction.conftest import make_cartesian_kdata


def _stage_runs(events: Sequence[ReconstructionProgress]) -> list[tuple[str, list[ReconstructionProgress]]]:
    """Group contiguous progress events by stage name."""
    return [(stage, list(group)) for stage, group in groupby(events, key=lambda event: event.stage)]


def _assert_valid_progress(events: Sequence[ReconstructionProgress]) -> list[str]:
    """Assert scalar immutability and per-stage invariants, returning stage order."""
    stage_names: list[str] = []
    for stage, run in _stage_runs(events):
        stage_names.append(stage)
        previous_completed = -1
        for index, event in enumerate(run):
            assert isinstance(event, ReconstructionProgress)
            assert type(event.stage) is str
            assert type(event.completed) is int
            assert event.total is None or type(event.total) is int
            assert type(event.done) is bool
            assert event.completed >= 0
            assert event.completed >= previous_completed
            if event.total is not None:
                assert event.completed <= event.total
            is_last = index == len(run) - 1
            assert event.done is is_last
            previous_completed = event.completed
    return stage_names


def _undersampled_grappa_kdata(full: KData) -> KData:
    """Keep every second phase-encoding line as a Cartesian GRAPPA acquisition."""
    acquired = torch.ones(full.data.shape[-3:], dtype=torch.bool)
    acquired[..., 1::2, :] = False
    trajectory = KTrajectory.from_tensor(unsqueeze_at(full.traj.as_tensor()[..., acquired], dim=-2, n=2))
    return KData(header=full.header, data=unsqueeze_at(full.data[..., acquired], dim=-2, n=2), traj=trajectory)


def test_print_progress(cartesian_kdata: KData, capsys: pytest.CaptureFixture[str]) -> None:
    """Progress prints by default, including the actual step count at early completion."""
    recon = RegularizedIterativeSENSEReconstruction(fourier_op=IdentityOp(), csm=None, dcf=None, n_iterations=5)
    recon(cartesian_kdata)
    assert capsys.readouterr().out.splitlines() == [
        'initialization 0/1',
        'initialization 1/1 (done)',
        'cg 0/5',
        'cg 1/5',
        'cg 1/5 (done)',
    ]

    DirectReconstruction(cartesian_kdata, progress=None)(cartesian_kdata)
    assert capsys.readouterr().out == ''


def test_direct_setup_recalculation_and_execution(cartesian_kdata: KData) -> None:
    """Direct reconstruction reports only actual setup, recalculation and direct execution."""
    events: list[ReconstructionProgress] = []
    recon = DirectReconstruction(cartesian_kdata, progress=events.append)
    assert _assert_valid_progress(events) == ['fourier_op', 'dcf', 'csm']

    events.clear()
    result = recon(cartesian_kdata)
    assert _assert_valid_progress(events) == ['direct']
    assert events == [
        ReconstructionProgress('direct', 0, 1, False),
        ReconstructionProgress('direct', 1, 1, True),
    ]
    torch.testing.assert_close(result.data, DirectReconstruction(cartesian_kdata)(cartesian_kdata).data)

    # Recalculation covers Fourier+DCF, DCF alone, and CSM alone without nested 'direct'.
    events.clear()
    recon.recalculate_fourierop(cartesian_kdata)
    assert _assert_valid_progress(events) == ['fourier_op', 'dcf']

    events.clear()
    recon.recalculate_dcf(cartesian_kdata)
    assert _assert_valid_progress(events) == ['dcf']

    events.clear()
    recon.recalculate_csm(cartesian_kdata)
    assert _assert_valid_progress(events) == ['csm']

    # Disabling DCF skips DCF progress during recalculation.
    recon.dcf_method = None
    events.clear()
    recon.recalculate_fourierop(cartesian_kdata)
    assert _assert_valid_progress(events) == ['fourier_op']

    events.clear()
    recon.recalculate_dcf(cartesian_kdata)
    assert events == []

    # Precomputed operators emit no setup events.
    explicit_events: list[ReconstructionProgress] = []
    DirectReconstruction(
        cartesian_kdata,
        fourier_op=FourierOp.from_kdata(cartesian_kdata),
        dcf=DcfData.from_traj_voronoi(cartesian_kdata.traj),
        csm=CsmData.from_kdata_walsh(cartesian_kdata),
        progress=explicit_events.append,
    )
    assert explicit_events == []


def test_grappa_setup_recalculation_and_execution(fully_sampled_kdata: KData) -> None:
    """GRAPPA reports Fourier setup, kernel calibration, CSM, interpolation and reconstruction."""
    undersampled = _undersampled_grappa_kdata(fully_sampled_kdata)
    events: list[ReconstructionProgress] = []

    class CustomGrappa(GrappaReconstruction):
        calls = 0

        def interpolate(self, kdata: KData) -> torch.Tensor:
            self.calls += 1
            return super().interpolate(kdata)

    recon = CustomGrappa(undersampled, fully_sampled_kdata.data, (1, 3, 3), progress=events.append)
    assert recon.calls == 1
    assert _assert_valid_progress(events) == ['fourier_op', 'grappa_calibration', 'grappa_interpolation', 'csm']
    cal_run = _stage_runs(events)[1][1]
    n_kernels = len(recon.kernels)
    assert n_kernels > 0
    assert [e.completed for e in cal_run] == list(range(n_kernels + 1))
    assert all(e.total == n_kernels for e in cal_run)

    events.clear()
    recon(undersampled)
    assert recon.calls == 2
    assert _assert_valid_progress(events) == ['grappa_interpolation', 'grappa_reconstruction']
    interp_run = _stage_runs(events)[0][1]
    assert [e.completed for e in interp_run] == list(range(n_kernels + 1))

    events.clear()
    recon.recalculate_fourierop(undersampled)
    assert _assert_valid_progress(events) == ['fourier_op', 'grappa_calibration']

    events.clear()
    recon.recalculate_csm(undersampled)
    assert _assert_valid_progress(events) == ['grappa_interpolation', 'csm']

    # Fully sampled data has zero kernels to calibrate or interpolate.
    full_events: list[ReconstructionProgress] = []
    full_recon = GrappaReconstruction(
        fully_sampled_kdata, fully_sampled_kdata.data, (1, 3, 3), csm=None, progress=full_events.append
    )
    assert _assert_valid_progress(full_events) == ['fourier_op', 'grappa_calibration']
    assert _stage_runs(full_events)[1][1] == [ReconstructionProgress('grappa_calibration', 0, 0, True)]

    full_events.clear()
    full_recon(fully_sampled_kdata)
    assert _assert_valid_progress(full_events) == ['grappa_interpolation', 'grappa_reconstruction']
    assert _stage_runs(full_events)[0][1] == [ReconstructionProgress('grappa_interpolation', 0, 0, True)]

    # Failed recalibration does not falsely report completion.
    bad = undersampled.clone()
    bad.data = torch.cat((bad.data, bad.data), dim=-1)
    traj = bad.traj.as_tensor()
    bad.traj = KTrajectory.from_tensor(torch.cat((traj, traj), dim=-1))
    events.clear()
    with pytest.raises(ValueError, match='distinct samples'):
        recon.recalculate_fourierop(bad)
    assert not any(e.done for e in events)


@pytest.mark.parametrize(
    ('factory', 'stages'),
    [
        (partial(RegularizedIterativeSENSEReconstruction, n_iterations=0), ['cg']),
        (
            partial(
                TotalVariationRegularizedReconstruction,
                regularization_dim=(-2, -1),
                regularization_weight=0.1,
                initialization_iterations=0,
                max_iterations=0,
            ),
            ['cg_initialization', 'pdhg'],
        ),
        (partial(LowRankReconstruction, series_dim=0, regularization_weight=0.1, max_iterations=0), ['pdhg']),
        (partial(PlugAndPlayReconstruction, denoiser=lambda x: x, tau=1.0, max_iterations=0), ['admm']),
        (partial(ConvDecoderReconstruction, n_features=2, n_levels=1, latent_shape=(2, 2), max_iterations=0), ['adam']),
        (partial(GaussianSplatReconstruction, n_gaussians=12, max_iterations=0, seed=7), ['adam']),
    ],
    ids=['sense', 'tv', 'low_rank', 'plug_and_play', 'conv_decoder', 'gaussian_splat'],
)
def test_zero_iterations(factory: Callable[..., Reconstruction], stages: list[str]) -> None:
    """A zero budget emits a single completion event for each iterative stage."""
    data = make_cartesian_kdata(RandomGenerator(seed=0).randn_tensor((3, 1, 1, 8, 8), dtype=torch.complex64))
    events: list[ReconstructionProgress] = []
    recon = factory(fourier_op=FastFourierOp(), csm=None, dcf=None, progress=events.append)
    recon(data)
    assert _assert_valid_progress(events) == ['initialization', *stages]
    assert events[2:] == [ReconstructionProgress(stage, 0, 0, True) for stage in stages]


def test_iterative_sense_progress_and_early_convergence(cartesian_kdata: KData) -> None:
    """Iterative SENSE reports initialization and CG iterations, including early convergence."""
    events: list[ReconstructionProgress] = []
    recon = RegularizedIterativeSENSEReconstruction(
        cartesian_kdata,
        n_iterations=3,
        regularization_weight=0.5,
        regularization_op=FiniteDifferenceOp(dim=(-1, -2), mode='central'),
        progress=events.append,
    )
    assert _assert_valid_progress(events) == ['fourier_op', 'dcf', 'csm']

    events.clear()
    result = recon(cartesian_kdata)
    assert _assert_valid_progress(events) == ['initialization', 'cg']
    cg_run = _stage_runs(events)[1][1]
    assert [e.completed for e in cg_run] == [0, 1, 2, 3]
    assert all(e.total == 3 for e in cg_run)
    baseline = RegularizedIterativeSENSEReconstruction(
        fourier_op=recon.fourier_op,
        csm=recon.csm_op,
        dcf=recon.dcf_op,
        n_iterations=3,
        regularization_weight=0.5,
        regularization_op=FiniteDifferenceOp(dim=(-1, -2), mode='central'),
    )(cartesian_kdata)
    torch.testing.assert_close(result.data, baseline.data)

    # Early convergence after 1 iteration (identity normal equation starting from zeros).
    events.clear()
    RegularizedIterativeSENSEReconstruction(
        fourier_op=IdentityOp(), csm=None, dcf=None, n_iterations=5, progress=events.append
    )(cartesian_kdata)
    assert _assert_valid_progress(events) == ['initialization', 'cg']
    assert _stage_runs(events)[1][1] == [
        ReconstructionProgress('cg', 0, 5, False),
        ReconstructionProgress('cg', 1, 5, False),
        ReconstructionProgress('cg', 1, 5, True),
    ]

    # Early convergence at initial value (residual is already zero with identity operator and unit DCF).
    events.clear()
    recon_exact = RegularizedIterativeSENSEReconstruction(
        fourier_op=IdentityOp(),
        csm=None,
        dcf=DensityCompensationOp(torch.tensor(1.0)),
        n_iterations=5,
        progress=events.append,
    )
    recon_exact(cartesian_kdata)
    assert _assert_valid_progress(events) == ['initialization', 'cg']
    assert _stage_runs(events)[1][1] == [
        ReconstructionProgress('cg', 0, 5, False),
        ReconstructionProgress('cg', 0, 5, True),
    ]


def test_total_variation_separate_cg_and_pdhg_and_early_convergence(
    cartesian_kdata: KData, fully_sampled_kdata: KData
) -> None:
    """TV reports warm-start CG separately from PDHG, including early PDHG convergence."""
    undersampled = _undersampled_grappa_kdata(fully_sampled_kdata)
    events: list[ReconstructionProgress] = []
    recon = TotalVariationRegularizedReconstruction(
        undersampled,
        regularization_dim=(-2, -1),
        regularization_weight=0.1,
        initialization_iterations=2,
        max_iterations=3,
        progress=events.append,
    )
    assert _assert_valid_progress(events) == ['fourier_op', 'dcf', 'csm']

    events.clear()
    torch.manual_seed(0)
    result = recon(undersampled)
    assert _assert_valid_progress(events) == ['initialization', 'cg_initialization', 'pdhg']
    runs = dict(_stage_runs(events))
    assert [e.completed for e in runs['cg_initialization']] == [0, 1, 2]
    assert [e.completed for e in runs['pdhg']] == [0, 1, 2, 3]
    torch.manual_seed(0)
    baseline = TotalVariationRegularizedReconstruction(
        fourier_op=recon.fourier_op,
        csm=recon.csm_op,
        dcf=recon.dcf_op,
        regularization_dim=(-2, -1),
        regularization_weight=0.1,
        initialization_iterations=2,
        max_iterations=3,
    )(undersampled)
    torch.testing.assert_close(result.data, baseline.data)

    # Early PDHG convergence includes the final converged update (iteration 1 of 10).
    events.clear()
    recon_early = TotalVariationRegularizedReconstruction(
        fourier_op=IdentityOp(),
        csm=None,
        dcf=None,
        regularization_dim=(-2, -1),
        regularization_weight=0.1,
        initialization_iterations=1,
        max_iterations=10,
        tolerance=10.0,
        progress=events.append,
    )
    recon_early(cartesian_kdata)
    assert _assert_valid_progress(events) == ['initialization', 'cg_initialization', 'pdhg']
    assert _stage_runs(events)[2][1] == [
        ReconstructionProgress('pdhg', 0, 10, False),
        ReconstructionProgress('pdhg', 1, 10, False),
        ReconstructionProgress('pdhg', 1, 10, True),
    ]


def test_low_rank_progress_callback_stop_and_early_convergence() -> None:
    """LowRank reports PDHG progress, preserves callback stop and early convergence semantics."""
    data = make_cartesian_kdata(RandomGenerator(seed=0).randn_tensor((3, 1, 1, 4, 4), dtype=torch.complex64))

    # Returning False from progress must NOT stop iterations.
    events: list[ReconstructionProgress] = []

    def progress_returns_false(event: ReconstructionProgress) -> bool:
        events.append(event)
        return False

    recon = LowRankReconstruction(
        fourier_op=IdentityOp(),
        csm=None,
        dcf=None,
        series_dim=0,
        regularization_weight=0.1,
        max_iterations=3,
        progress=progress_returns_false,
    )
    recon(data)
    assert _assert_valid_progress(events) == ['initialization', 'pdhg']
    assert [e.completed for e in _stage_runs(events)[1][1]] == [0, 1, 2, 3]

    # Existing callback returning False stops both solver and progress.
    events.clear()
    statuses: list[PDHGStatus] = []

    def stop_on_second(status: PDHGStatus) -> bool:
        statuses.append(status)
        return len(statuses) < 2

    recon_stop = LowRankReconstruction(
        fourier_op=IdentityOp(),
        csm=None,
        dcf=None,
        series_dim=0,
        regularization_weight=0.1,
        max_iterations=5,
        callback=stop_on_second,
        progress=events.append,
    )
    recon_stop(data)
    assert len(statuses) == 2
    assert _assert_valid_progress(events) == ['initialization', 'pdhg']
    assert _stage_runs(events)[1][1] == [
        ReconstructionProgress('pdhg', 0, 5, False),
        ReconstructionProgress('pdhg', 1, 5, False),
        ReconstructionProgress('pdhg', 2, 5, False),
        ReconstructionProgress('pdhg', 2, 5, True),
    ]

    # Early tolerance convergence: callback keeps original behavior (not called on early return),
    # while progress includes the final converged update.
    events.clear()
    early_statuses: list[PDHGStatus] = []
    recon_early = LowRankReconstruction(
        fourier_op=IdentityOp(),
        csm=None,
        dcf=None,
        series_dim=0,
        regularization_weight=0.1,
        max_iterations=10,
        tolerance=10.0,
        callback=early_statuses.append,
        progress=events.append,
    )
    recon_early(data)
    assert early_statuses == []
    assert _assert_valid_progress(events) == ['initialization', 'pdhg']
    assert _stage_runs(events)[1][1] == [
        ReconstructionProgress('pdhg', 0, 10, False),
        ReconstructionProgress('pdhg', 1, 10, False),
        ReconstructionProgress('pdhg', 1, 10, True),
    ]


def test_plug_and_play_outer_admm_only_early_convergence_and_no_extra_residuals(cartesian_kdata: KData) -> None:
    """PnP tracks outer ADMM only, handles early convergence and callback stops, and skips unused dual residuals."""
    events: list[ReconstructionProgress] = []
    recon = PlugAndPlayReconstruction(
        fourier_op=FastFourierOp(),
        csm=None,
        dcf=None,
        denoiser=lambda x: 0.8 * x,
        tau=0.7,
        max_iterations=3,
        cg_max_iterations=5,
        progress=events.append,
    )
    recon(cartesian_kdata)
    assert _assert_valid_progress(events) == ['initialization', 'admm']
    assert [e.completed for e in _stage_runs(events)[1][1]] == [0, 1, 2, 3]

    # Early residual convergence counts the converged update and preserves callback.
    zero_kdata = cartesian_kdata.clone()
    zero_kdata.data = torch.zeros_like(cartesian_kdata.data)
    events.clear()
    statuses: list[ADMML2Status] = []
    PlugAndPlayReconstruction(
        fourier_op=IdentityOp(),
        csm=None,
        dcf=None,
        denoiser=lambda x: x,
        tau=1.0,
        max_iterations=5,
        tolerance=1e-5,
        callback=statuses.append,
        progress=events.append,
    )(zero_kdata)
    assert len(statuses) == 1
    assert _assert_valid_progress(events) == ['initialization', 'admm']
    assert _stage_runs(events)[1][1] == [
        ReconstructionProgress('admm', 0, 5, False),
        ReconstructionProgress('admm', 1, 5, False),
        ReconstructionProgress('admm', 1, 5, True),
    ]

    # Existing callback returning False stops ADMM and marks progress done.
    events.clear()
    stop_statuses: list[ADMML2Status] = []

    def stop_first(status: ADMML2Status) -> bool:
        stop_statuses.append(status)
        return False

    PlugAndPlayReconstruction(
        fourier_op=IdentityOp(),
        csm=None,
        dcf=None,
        denoiser=lambda x: 0.8 * x,
        tau=0.7,
        max_iterations=5,
        callback=stop_first,
        progress=events.append,
    )(cartesian_kdata)
    assert len(stop_statuses) == 1
    assert _assert_valid_progress(events) == ['initialization', 'admm']
    assert _stage_runs(events)[1][1] == [
        ReconstructionProgress('admm', 0, 5, False),
        ReconstructionProgress('admm', 1, 5, False),
        ReconstructionProgress('admm', 1, 5, True),
    ]

    # Progress-only with tolerance=0 does not trigger dual_residual (extra a.H calls) in _admm_l2.
    data = torch.tensor([2.0, 3.0], dtype=torch.float64)
    split = IdentityOp()
    adjoint_calls = 0
    original_adjoint = split.adjoint

    def counting_adjoint(x: torch.Tensor) -> tuple[torch.Tensor]:
        nonlocal adjoint_calls
        adjoint_calls += 1
        return original_adjoint(x)

    split.adjoint = counting_adjoint  # type: ignore[method-assign]
    _admm_l2(
        lambda x, **_: (0.8 * x,),
        IdentityOp(),
        data,
        split,
        torch.zeros_like(data),
        tau=0.7,
        max_iterations=3,
        tolerance=0.0,
        stopping_criterion='residual',
    )
    baseline_adjoint_calls = adjoint_calls

    adjoint_calls = 0
    progress_ticks: list[int] = []
    _admm_l2(
        lambda x, **_: (0.8 * x,),
        IdentityOp(),
        data,
        split,
        torch.zeros_like(data),
        tau=0.7,
        max_iterations=3,
        tolerance=0.0,
        stopping_criterion='residual',
        _on_iteration=progress_ticks.append,
    )
    assert progress_ticks == [1, 2, 3]
    assert adjoint_calls == baseline_adjoint_calls


def test_convdecoder_progress_no_extra_eval_and_retained_callbacks(
    fully_sampled_kdata: KData, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ConvDecoder progress skips extra generator passes while retained callbacks keep historical values."""
    single_coil = make_cartesian_kdata(fully_sampled_kdata.data[:, :1, :, :8, :8].to(torch.complex64))
    calls = 0
    original_forward = ConvDecoder.forward

    def counting_forward(self: ConvDecoder, x: torch.Tensor) -> torch.Tensor:
        nonlocal calls
        calls += 1
        return original_forward(self, x)

    monkeypatch.setattr(ConvDecoder, 'forward', counting_forward)

    # Baseline without progress or callback.
    torch.manual_seed(0)
    baseline = ConvDecoderReconstruction(
        fourier_op=FastFourierOp(), csm=None, dcf=None, n_features=2, n_levels=1, latent_shape=(2, 2), max_iterations=3
    )(single_coil)
    baseline_calls = calls

    # Progress-only must not add generator evaluations.
    calls = 0
    events: list[ReconstructionProgress] = []
    torch.manual_seed(0)
    with_progress = ConvDecoderReconstruction(
        fourier_op=FastFourierOp(),
        csm=None,
        dcf=None,
        n_features=2,
        n_levels=1,
        latent_shape=(2, 2),
        max_iterations=3,
        progress=events.append,
    )(single_coil)
    assert calls == baseline_calls
    torch.testing.assert_close(with_progress.data, baseline.data)
    assert _assert_valid_progress(events) == ['initialization', 'adam']
    assert [e.completed for e in _stage_runs(events)[1][1]] == [0, 1, 2, 3]

    # Retained callbacks keep distinct historical snapshots and support early stop.
    events.clear()
    statuses: list[OptimizerStatus] = []

    def stop_on_second(status: OptimizerStatus) -> bool:
        statuses.append(status)
        return len(statuses) < 2

    torch.manual_seed(0)
    stopped = ConvDecoderReconstruction(
        fourier_op=FastFourierOp(),
        csm=None,
        dcf=None,
        n_features=2,
        n_levels=1,
        latent_shape=(2, 2),
        max_iterations=5,
        callback=stop_on_second,
        progress=events.append,
    )(single_coil)
    assert len(statuses) == 2
    assert not torch.allclose(statuses[0].solution[0], statuses[1].solution[0])
    torch.testing.assert_close(stopped.data, statuses[1].solution[0])
    assert _assert_valid_progress(events) == ['initialization', 'adam']
    assert _stage_runs(events)[1][1] == [
        ReconstructionProgress('adam', 0, 5, False),
        ReconstructionProgress('adam', 1, 5, False),
        ReconstructionProgress('adam', 2, 5, False),
        ReconstructionProgress('adam', 2, 5, True),
    ]


@pytest.mark.parametrize('analytic', [False, True])
def test_gaussian_splat_progress_no_extra_render_and_retained_callbacks(
    fully_sampled_kdata: KData, analytic: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """GaussianSplat progress skips extra renders, reports deferred CSM, and preserves callback history."""
    render_calls = 0
    original_image_op = GaussianSplatReconstruction._image_op

    def counting_image_op(self: GaussianSplatReconstruction, kdata: KData):
        op = original_image_op(self, kdata)

        def hook(*_args: object) -> None:
            nonlocal render_calls
            render_calls += 1

        op.register_forward_hook(hook)
        return op

    monkeypatch.setattr(GaussianSplatReconstruction, '_image_op', counting_image_op)

    baseline = GaussianSplatReconstruction(
        fully_sampled_kdata, analytic=analytic, n_gaussians=12, max_iterations=3, seed=7
    )(fully_sampled_kdata)
    baseline_renders = render_calls

    render_calls = 0
    events: list[ReconstructionProgress] = []
    recon = GaussianSplatReconstruction(
        fully_sampled_kdata, analytic=analytic, n_gaussians=12, max_iterations=3, seed=7, progress=events.append
    )
    # Callable CSM is deferred until forward() in GaussianSplatReconstruction.
    assert _assert_valid_progress(events) == ['fourier_op', 'dcf']

    events.clear()
    with_progress = recon(fully_sampled_kdata)
    assert render_calls == baseline_renders
    torch.testing.assert_close(with_progress.data, baseline.data)
    assert _assert_valid_progress(events) == ['initialization', 'adam', 'csm']
    assert [e.completed for e in _stage_runs(events)[1][1]] == [0, 1, 2, 3]

    # fit() runs without CSM combination.
    events.clear()
    recon.fit(fully_sampled_kdata)
    assert _assert_valid_progress(events) == ['initialization', 'adam']

    # Retained callbacks keep distinct historical snapshots and support early stop.
    events.clear()
    history: list[OptimizerStatus] = []

    def stop_on_second(status: OptimizerStatus) -> bool:
        history.append(status)
        return len(history) < 2

    GaussianSplatReconstruction(
        fully_sampled_kdata,
        analytic=analytic,
        csm=None,
        n_gaussians=12,
        max_iterations=5,
        seed=7,
        callback=stop_on_second,
        progress=events.append,
    )(fully_sampled_kdata)
    assert len(history) == 2
    assert not torch.allclose(history[0].solution[0], history[1].solution[0])
    assert _assert_valid_progress(events) == ['fourier_op', 'dcf', 'initialization', 'adam']
    assert _stage_runs(events)[3][1] == [
        ReconstructionProgress('adam', 0, 5, False),
        ReconstructionProgress('adam', 1, 5, False),
        ReconstructionProgress('adam', 2, 5, False),
        ReconstructionProgress('adam', 2, 5, True),
    ]
