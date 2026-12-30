"""Physics, discrete adjoint, warm-start, I/O, and ensemble tests for new boundaries and structures."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

import venant
from venant._core import GRAVITY, _cuda_available, _metal_available

_METAL_SKIP = pytest.mark.skipif(not _metal_available(), reason="Metal backend unavailable")
_CUDA_SKIP = pytest.mark.skipif(not _cuda_available(), reason="CUDA backend unavailable")


def _normal_depth_analytic(q: float, width: float, side_slope: float, manning: float, slope: float) -> float:
    from scipy.optimize import brentq

    dp = 2.0 * np.hypot(1.0, side_slope)
    coeff = np.sqrt(slope) / manning

    def f(h: float) -> float:
        a = h * (width + side_slope * h)
        p = width + dp * h
        return float(a * (a / p) ** (2.0 / 3.0) * coeff - q)

    return float(brentq(f, 1e-6, 100.0, xtol=1e-13, rtol=1e-13))


def _scalar_loss(res: venant.Result) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    w_s = np.linspace(0.5, 1.5, res.stage.size).reshape(res.stage.shape)
    w_q = np.linspace(0.2, 0.8, res.discharge.size).reshape(res.discharge.shape)
    w_s[0, :] = 0.0
    w_q[0, :] = 0.0
    val = float(np.sum(w_s * res.stage) + 0.05 * np.sum(w_q * res.discharge))
    return val, w_s, 0.05 * w_q, np.zeros_like(res.final_area), np.zeros_like(res.final_discharge)


def _eval_loss(case: venant.Case, *, duration: float, sample_interval: float, backend: Any, scheme: Any) -> float:
    res = venant.solve(case, duration=duration, sample_interval=sample_interval, backend=backend, scheme=scheme)
    return _scalar_loss(res)[0]


def _fd_grad(
    case: venant.Case,
    table: str,
    col: str,
    idx: int,
    eps: float,
    *,
    duration: float,
    sample_interval: float,
    backend: Any,
    scheme: Any,
) -> float:
    cp = venant.Case(
        cells=case.cells.copy(),
        initial=case.initial.copy(),
        links=case.links.copy(),
        ports=case.ports.copy(),
        junctions=case.junctions.copy(),
        boundaries=case.boundaries.copy(),
        gauges=case.gauges.copy(),
        gauge_positions=case.gauge_positions.copy(),
        boundary_samples=case.boundary_samples.copy(),
        sources=case.sources.copy(),
        structures=case.structures.copy(),
    )
    cm = venant.Case(
        cells=case.cells.copy(),
        initial=case.initial.copy(),
        links=case.links.copy(),
        ports=case.ports.copy(),
        junctions=case.junctions.copy(),
        boundaries=case.boundaries.copy(),
        gauges=case.gauges.copy(),
        gauge_positions=case.gauge_positions.copy(),
        boundary_samples=case.boundary_samples.copy(),
        sources=case.sources.copy(),
        structures=case.structures.copy(),
    )
    getattr(cp, table)[col][idx] += eps
    getattr(cm, table)[col][idx] -= eps
    lp = _eval_loss(cp, duration=duration, sample_interval=sample_interval, backend=backend, scheme=scheme)
    lm = _eval_loss(cm, duration=duration, sample_interval=sample_interval, backend=backend, scheme=scheme)
    return (lp - lm) / (2.0 * eps)


# ---------------------------------------------------------------------------
# 1. Normal-depth boundary
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("scheme", ["first", "second"])
@pytest.mark.parametrize("side_slope", [0.0, 2.0])
def test_normal_boundary_exact_steady_uniform_flow(scheme: Any, side_slope: float) -> None:
    slope = 4e-4
    n_cells = 40
    dx = 100.0
    width = 25.0
    manning = 0.03
    q0 = 60.0
    h_n = _normal_depth_analytic(q0, width, side_slope, manning, slope)
    bed = slope * (n_cells - 1 - np.arange(n_cells, dtype=np.float64)) * dx

    net = venant.Network()
    net.add_reach(
        "ch",
        dx=dx,
        bed=bed,
        width=width,
        side_slope=side_slope,
        manning=manning,
        initial_stage=bed + 1.0,
    )
    net.add_pulse_boundary("ch", "left", "discharge", base=q0)
    net.add_normal_boundary("ch", "right", slope=slope)
    net.add_gauge("mid", "ch", 2000.0)
    net.add_gauge("out", "ch", 3950.0)

    net.warm_start()
    diags = net.inspect(duration=3600.0)
    assert not [d for d in diags if d.severity == "error"], diags

    res = net.solve(duration=3600.0, sample_interval=600.0, backend="cpu", scheme=scheme)
    assert res.volume_residual < 1e-12
    # 1st-order FV has an O(S0*dx) endpoint layer; 2nd-order MUSCL resolves normal depth to < 2e-3 m (0.1 mm steady).
    depth_tol = 6e-2 if scheme == "first" else 2e-3
    assert np.max(np.abs(res.depth[:, 0] - h_n)) < depth_tol
    assert np.max(np.abs(res.depth[:, 1] - h_n)) < depth_tol
    if scheme == "second":
        assert abs(float(res.depth[-1, 1]) - h_n) < 2e-4
        assert abs(float(res.discharge[-1, 0]) - q0) < 1e-2
        assert abs(float(res.discharge[-1, 1]) - q0) < 1e-2
    else:
        assert np.max(np.abs(res.discharge - q0)) < 3.0

    # Exact uniform initialization stays steady to < 1e-10 m (rectangular) / < 1e-5 m (trapezoidal) in 2nd-order MUSCL.
    if scheme == "second":
        exact = venant.Network()
        exact.add_reach(
            "ch",
            dx=dx,
            bed=bed,
            width=width,
            side_slope=side_slope,
            manning=manning,
            initial_stage=bed + h_n,
            initial_discharge=q0,
        )
        exact.add_pulse_boundary("ch", "left", "discharge", base=q0)
        exact.add_normal_boundary("ch", "right", slope=slope)
        exact.add_gauge("out", "ch", 3950.0)
        ex_res = exact.solve(duration=1800.0, sample_interval=600.0, backend="cpu", scheme="second")
        assert np.max(np.abs(ex_res.depth - h_n)) < (1e-10 if side_slope == 0.0 else 1e-5)
        assert np.max(np.abs(ex_res.discharge - q0)) < (1e-8 if side_slope == 0.0 else 1e-4)


def test_normal_boundary_flood_wave_transmission() -> None:
    slope = 5e-4
    dx = 100.0

    def build(n_cells: int, *, fixed_stage: bool = False) -> venant.Network:
        bed = slope * (n_cells - 1 - np.arange(n_cells, dtype=np.float64)) * dx
        h0 = _normal_depth_analytic(40.0, 30.0, 0.0, 0.03, slope)
        net = venant.Network()
        net.add_reach("r", dx=dx, bed=bed, width=30.0, manning=0.03, initial_stage=bed + h0)
        net.add_pulse_boundary("r", "left", "discharge", base=40.0, amplitude=80.0, start=0.0, duration=3600.0)
        if fixed_stage:
            net.add_pulse_boundary("r", "right", "stage", base=float(bed[-1]) + h0)
        else:
            net.add_normal_boundary("r", "right", slope=slope)
        net.add_gauge("check", "r", 3950.0)
        net.warm_start()
        return net

    short_res = build(40).solve(duration=7200.0, sample_interval=300.0, backend="cpu", scheme="second")
    fixed_res = build(40, fixed_stage=True).solve(
        duration=7200.0, sample_interval=300.0, backend="cpu", scheme="second"
    )
    long_res = build(160).solve(duration=7200.0, sample_interval=300.0, backend="cpu", scheme="second")

    assert short_res.volume_residual < 1e-12
    normal_err = abs(float(np.max(short_res.depth)) - float(np.max(long_res.depth)))
    fixed_err = abs(float(np.max(fixed_res.depth)) - float(np.max(long_res.depth)))
    assert normal_err < 0.25
    assert normal_err < 0.35 * fixed_err


def test_normal_boundary_validation_and_inspect() -> None:
    net = venant.Network()
    net.add_reach("r", dx=50.0, bed=0.0, width=10.0, manning=0.0, initial_stage=2.0, cells=10)
    with pytest.raises(ValueError, match="slope must be positive"):
        net.add_normal_boundary("r", "right", slope=0.0)
    with pytest.raises(ValueError, match="slope must be positive"):
        net.add_normal_boundary("r", "right", slope=-1e-4)

    net.add_pulse_boundary("r", "left", "discharge", base=10.0)
    net.add_normal_boundary("r", "right", slope=5e-4)
    diags = net.inspect(duration=600.0)
    assert any(d.code == "invalid_normal_boundary" and d.severity == "error" for d in diags)
    with pytest.raises(ValueError, match="Manning roughness"):
        net.solve(duration=600.0, sample_interval=300.0, backend="cpu")


# ---------------------------------------------------------------------------
# 2. Rating-curve boundary
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("scheme", ["first", "second"])
def test_rating_boundary_steady_and_extrapolation(scheme: Any) -> None:
    stages = [0.0, 1.0, 2.0, 3.0]
    discharges = [0.0, 20.0, 60.0, 120.0]

    for q_in, z_expected in [(40.0, 1.5), (150.0, 3.5)]:
        net = venant.Network()
        net.add_reach("r", dx=50.0, bed=0.0, width=20.0, manning=0.0, initial_stage=1.5, cells=20)
        net.add_pulse_boundary("r", "left", "discharge", base=q_in)
        net.add_rating_boundary("r", "right", stages, discharges)
        net.add_gauge("out", "r", 975.0)
        net.warm_start()

        diags = net.inspect(duration=3600.0)
        assert not [d for d in diags if d.severity == "error"], diags

        res = net.solve(duration=3600.0, sample_interval=600.0, backend="cpu", scheme=scheme)
        assert res.volume_residual < 1e-12
        assert abs(float(res.stage[-1, 0]) - z_expected) < 5e-3
        assert abs(float(res.discharge[-1, 0]) - q_in) < 1e-2


def test_rating_boundary_validation() -> None:
    net = venant.Network()
    net.add_reach("r", dx=50.0, bed=0.0, width=10.0, initial_stage=2.0, cells=5)
    with pytest.raises(ValueError, match="at least 2"):
        net.add_rating_boundary("r", "right", [1.0], [10.0])
    with pytest.raises(ValueError, match="strictly increasing"):
        net.add_rating_boundary("r", "right", [1.0, 1.0, 2.0], [0.0, 10.0, 20.0])
    with pytest.raises(ValueError, match="non-negative and non-decreasing"):
        net.add_rating_boundary("r", "right", [1.0, 2.0, 3.0], [0.0, 20.0, 10.0])


# ---------------------------------------------------------------------------
# 3. Inline weir
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("scheme", ["first", "second"])
@pytest.mark.parametrize("pool_stage", [1.5, 3.0])
def test_weir_lake_at_rest(scheme: Any, pool_stage: float) -> None:
    net = venant.Network()
    net.add_reach("up", dx=50.0, bed=0.0, width=20.0, manning=0.02, initial_stage=pool_stage, cells=10)
    net.add_reach("dn", dx=50.0, bed=0.0, width=20.0, manning=0.02, initial_stage=pool_stage, cells=10)
    net.add_wall("up", "left")
    net.add_weir("up", "dn", crest=2.0, width=15.0, discharge_coeff=0.6)
    net.add_wall("dn", "right")
    net.add_gauge("u", "up", 475.0)
    net.add_gauge("d", "dn", 25.0)

    res = net.solve(duration=600.0, sample_interval=100.0, backend="cpu", scheme=scheme)
    assert np.max(np.abs(res.stage - pool_stage)) < 1e-13
    assert np.max(np.abs(res.discharge)) < 1e-12
    assert res.volume_residual < 1e-14


def test_weir_free_and_submerged_overflow_and_reversal() -> None:
    crest = 2.0
    width = 12.0
    cd = 0.60
    q_in = 30.0
    h_free_analytic = (q_in / ((2.0 / 3.0) * cd * np.sqrt(2.0 * GRAVITY) * width)) ** (2.0 / 3.0)

    # Free overflow (tailwater below crest)
    net_free = venant.Network()
    net_free.add_reach("up", dx=40.0, bed=0.0, width=20.0, manning=0.02, initial_stage=3.0, cells=15)
    net_free.add_reach("dn", dx=40.0, bed=0.0, width=20.0, manning=0.02, initial_stage=1.2, cells=15)
    net_free.add_pulse_boundary("up", "left", "discharge", base=q_in)
    net_free.add_weir("up", "dn", crest=crest, width=width, discharge_coeff=cd)
    net_free.add_pulse_boundary("dn", "right", "stage", base=1.2)
    net_free.add_gauge("u", "up", 580.0)
    net_free.add_gauge("d", "dn", 20.0)
    net_free.warm_start()

    res_free = net_free.solve(duration=3600.0, sample_interval=600.0, backend="cpu", scheme="second")
    assert res_free.volume_residual < 1e-12
    assert abs(float(res_free.discharge[-1, 0]) - q_in) < 0.05
    assert abs(float(res_free.discharge[-1, 1]) - q_in) < 0.05
    assert abs((float(res_free.stage[-1, 0]) - crest) - h_free_analytic) < 0.02

    # Submerged overflow (tailwater above crest raises headwater above free-overflow head)
    net_sub = venant.Network()
    net_sub.add_reach("up", dx=40.0, bed=0.0, width=20.0, manning=0.02, initial_stage=3.5, cells=15)
    net_sub.add_reach("dn", dx=40.0, bed=0.0, width=20.0, manning=0.02, initial_stage=2.9, cells=15)
    net_sub.add_pulse_boundary("up", "left", "discharge", base=q_in)
    net_sub.add_weir("up", "dn", crest=crest, width=width, discharge_coeff=cd)
    net_sub.add_pulse_boundary("dn", "right", "stage", base=2.9)
    net_sub.add_gauge("u", "up", 580.0)
    net_sub.add_gauge("d", "dn", 20.0)
    net_sub.warm_start()

    res_sub = net_sub.solve(duration=3600.0, sample_interval=600.0, backend="cpu", scheme="second")
    assert res_sub.volume_residual < 1e-12
    assert float(res_sub.stage[-1, 0]) > crest + h_free_analytic + 0.05

    # Reverse flow when downstream stage exceeds upstream stage
    net_rev = venant.Network()
    net_rev.add_reach("up", dx=40.0, bed=0.0, width=20.0, manning=0.02, initial_stage=2.2, cells=10)
    net_rev.add_reach("dn", dx=40.0, bed=0.0, width=20.0, manning=0.02, initial_stage=3.2, cells=10)
    net_rev.add_pulse_boundary("up", "left", "stage", base=2.2)
    net_rev.add_weir("up", "dn", crest=crest, width=width, discharge_coeff=cd)
    net_rev.add_pulse_boundary("dn", "right", "stage", base=3.2)
    net_rev.add_gauge("u", "up", 380.0)
    res_rev = net_rev.solve(duration=1200.0, sample_interval=200.0, backend="cpu", scheme="second")
    assert res_rev.volume_residual < 1e-12
    assert float(res_rev.discharge[-1, 0]) < -10.0


def test_weir_dry_downstream_spillover() -> None:
    net = venant.Network()
    net.add_reach("up", dx=25.0, bed=0.0, width=10.0, manning=0.02, initial_stage=2.8, cells=12)
    net.add_reach("dn", dx=25.0, bed=0.0, width=10.0, manning=0.02, initial_stage=0.0, cells=12)
    net.add_wall("up", "left")
    net.add_weir("up", "dn", crest=1.5, width=8.0, discharge_coeff=0.6)
    net.add_wall("dn", "right")
    net.add_gauge("u", "up", 287.5)
    net.add_gauge("d", "dn", 12.5)

    res = net.solve(duration=300.0, sample_interval=50.0, backend="cpu", scheme="second")
    assert np.isfinite(res.stage).all()
    assert np.isfinite(res.discharge).all()
    assert res.volume_residual < 1e-12
    assert float(res.depth[-1, 1]) > 0.3


# ---------------------------------------------------------------------------
# 4. Inline sluice gate
# ---------------------------------------------------------------------------


def test_gate_closed_reflects_surge_zero_leakage() -> None:
    net = venant.Network()
    net.add_reach("up", dx=40.0, bed=0.0, width=15.0, manning=0.02, initial_stage=2.0, cells=10)
    net.add_reach("dn", dx=40.0, bed=0.0, width=15.0, manning=0.02, initial_stage=1.0, cells=10)
    net.add_pulse_boundary("up", "left", "discharge", base=0.0, amplitude=30.0, start=0.0, duration=300.0)
    net.add_gate("up", "dn", crest=0.0, width=10.0, opening=0.0, discharge_coeff=0.61)
    net.add_wall("dn", "right")
    net.add_gauge("u", "up", 380.0)
    net.add_gauge("d", "dn", 20.0)

    res = net.solve(duration=600.0, sample_interval=100.0, backend="cpu", scheme="second")
    assert res.volume_residual < 1e-12
    assert np.max(np.abs(res.stage[:, 1] - 1.0)) < 1e-13
    assert np.max(np.abs(res.discharge[:, 1])) < 1e-13
    assert float(res.stage[-1, 0]) > 2.2


def test_gate_free_and_submerged_orifice() -> None:
    width = 10.0
    opening = 0.5
    cd = 0.61
    q_in = 18.0
    h_free_analytic = (q_in / (cd * width * opening * np.sqrt(2.0 * GRAVITY))) ** 2

    # Free sluice discharge (low tailwater)
    net = venant.Network()
    net.add_reach("up", dx=40.0, bed=0.0, width=15.0, manning=0.02, initial_stage=2.5, cells=12)
    net.add_reach("dn", dx=40.0, bed=0.0, width=15.0, manning=0.02, initial_stage=0.25, cells=12)
    net.add_pulse_boundary("up", "left", "discharge", base=q_in)
    net.add_gate("up", "dn", crest=0.0, width=width, opening=opening, discharge_coeff=cd)
    net.add_pulse_boundary("dn", "right", "stage", base=0.25)
    net.add_gauge("u", "up", 460.0)
    net.add_gauge("d", "dn", 20.0)
    net.warm_start()

    res = net.solve(duration=3600.0, sample_interval=600.0, backend="cpu", scheme="second")
    assert res.volume_residual < 1e-12
    assert abs(float(res.discharge[-1, 0]) - q_in) < 0.05
    # With shallow tailwater (h2 = 0.25 < opening = 0.5), smoothstep(0.5) = 0.5 applies partial submergence
    assert float(res.stage[-1, 0]) >= h_free_analytic - 0.02

    # Fully submerged orifice: tailwater h2 = 2.0 > opening = 0.5 -> head diff dh = h1 - h2 = h_free_analytic
    net_sub = venant.Network()
    net_sub.add_reach("up", dx=40.0, bed=0.0, width=15.0, manning=0.02, initial_stage=4.0, cells=12)
    net_sub.add_reach("dn", dx=40.0, bed=0.0, width=15.0, manning=0.02, initial_stage=2.0, cells=12)
    net_sub.add_pulse_boundary("up", "left", "discharge", base=q_in)
    net_sub.add_gate("up", "dn", crest=0.0, width=width, opening=opening, discharge_coeff=cd)
    net_sub.add_pulse_boundary("dn", "right", "stage", base=2.0)
    net_sub.add_gauge("u", "up", 460.0)
    net_sub.add_gauge("d", "dn", 20.0)
    net_sub.warm_start()

    res_sub = net_sub.solve(duration=3600.0, sample_interval=600.0, backend="cpu", scheme="second")
    assert res_sub.volume_residual < 1e-12
    dh = float(res_sub.stage[-1, 0] - res_sub.stage[-1, 1])
    assert abs(dh - h_free_analytic) < 0.03


def test_gate_scheduled_opening_series_and_inspect() -> None:
    net = venant.Network()
    net.add_reach("up", dx=40.0, bed=0.0, width=15.0, manning=0.02, initial_stage=3.0, cells=10)
    net.add_reach("dn", dx=40.0, bed=0.0, width=15.0, manning=0.02, initial_stage=1.0, cells=10)
    net.add_pulse_boundary("up", "left", "stage", base=3.0)
    net.add_gate(
        "up",
        "dn",
        crest=0.5,
        width=10.0,
        times=[0.0, 100.0, 200.0, 500.0, 600.0],
        openings=[0.0, 0.0, 0.8, 0.8, 0.0],
        name="sluice_1",
    )
    net.add_pulse_boundary("dn", "right", "stage", base=1.0)
    net.add_gauge("d", "dn", 20.0)

    # Short series check
    diags_bad = net.inspect(duration=900.0)
    assert any(d.code == "structure_series_coverage" and d.severity == "error" for d in diags_bad)
    diags_ok = net.inspect(duration=600.0)
    assert not [d for d in diags_ok if d.severity == "error"], diags_ok

    res = net.solve(duration=600.0, sample_interval=100.0, backend="cpu", scheme="second")
    assert res.volume_residual < 1e-12
    # Closed at t=100 -> zero flow; open at t=400 -> strong discharge; closing at t=600 -> drops
    assert abs(float(res.discharge[1, 0])) < 1e-10
    assert float(res.discharge[4, 0]) > 15.0
    assert float(res.discharge[6, 0]) < float(res.discharge[4, 0])


# ---------------------------------------------------------------------------
# 5. Inline tide flap gate
# ---------------------------------------------------------------------------


def test_tide_gate_blocks_high_tide_and_drains_ebb() -> None:
    net = venant.Network()
    net.add_reach("basin", dx=40.0, bed=0.0, width=20.0, manning=0.02, initial_stage=2.0, cells=10)
    net.add_reach("estuary", dx=40.0, bed=0.0, width=20.0, manning=0.02, initial_stage=3.5, cells=10)
    net.add_wall("basin", "left")
    net.add_tide_gate("basin", "estuary", crest=0.5, width=10.0, opening=1.0, discharge_coeff=0.6)
    net.add_series_boundary(
        "estuary",
        "right",
        "stage",
        times=[0.0, 300.0, 400.0, 900.0],
        values=[3.5, 3.5, 1.0, 1.0],
    )
    net.add_gauge("b", "basin", 380.0)
    net.add_gauge("e", "estuary", 20.0)

    res = net.solve(duration=900.0, sample_interval=100.0, backend="cpu", scheme="second")
    assert res.volume_residual < 1e-12
    # High tide (t=0..300): flap closed -> zero backflow into basin, basin stage unchanged
    assert np.max(np.abs(res.stage[:4, 0] - 2.0)) < 1e-12
    assert np.max(np.abs(res.discharge[:4, 0])) < 1e-12
    # Ebb tide (t=400..900): estuary drops below 2.0 -> basin drains outward (Q > 0, stage drops)
    assert float(np.max(res.discharge[5:, 0])) > 10.0
    assert float(res.stage[-1, 0]) < 1.85


# ---------------------------------------------------------------------------
# 6. Checkpointed discrete adjoints vs finite differences (CPU, Metal, CUDA)
# ---------------------------------------------------------------------------


def _build_normal_and_rating_network() -> venant.Network:
    bed = 5e-4 * (19 - np.arange(20, dtype=np.float64)) * 50.0
    net = venant.Network()
    net.add_reach("r1", dx=50.0, bed=bed, width=20.0, side_slope=1.5, manning=0.03, initial_stage=bed + 2.0)
    net.add_pulse_boundary("r1", "left", "discharge", base=45.0, amplitude=25.0, start=0.0, duration=300.0)
    net.add_normal_boundary("r1", "right", slope=5e-4)
    net.add_gauge("g1", "r1", 500.0)
    net.add_gauge("g2", "r1", 975.0)
    return net


def _build_rating_network() -> venant.Network:
    net = venant.Network()
    net.add_reach("r1", dx=50.0, bed=0.0, width=20.0, manning=0.025, initial_stage=2.0, cells=16)
    net.add_pulse_boundary("r1", "left", "discharge", base=50.0, amplitude=90.0, start=0.0, duration=300.0)
    net.add_rating_boundary("r1", "right", [0.0, 1.5, 2.5], [5.0, 30.0, 80.0])
    net.add_gauge("g1", "r1", 400.0)
    net.add_gauge("g2", "r1", 775.0)
    return net


def _build_structures_network() -> venant.Network:
    net = venant.Network()
    net.add_reach("r0", dx=40.0, bed=0.0, width=16.0, manning=0.025, initial_stage=3.4, cells=8)
    net.add_reach("r1", dx=40.0, bed=0.0, width=16.0, manning=0.025, initial_stage=2.4, cells=8)
    net.add_reach("r2", dx=40.0, bed=0.0, width=16.0, manning=0.025, initial_stage=1.8, cells=8)
    net.add_reach("r3", dx=40.0, bed=0.0, width=16.0, manning=0.025, initial_stage=1.2, cells=8)
    net.add_pulse_boundary("r0", "left", "discharge", base=25.0, amplitude=10.0, start=0.0, duration=200.0)
    net.add_weir("r0", "r1", crest=1.5, width=10.0, discharge_coeff=0.60, name="w1")
    net.add_gate("r1", "r2", crest=0.5, width=10.0, opening=0.7, discharge_coeff=0.61, name="g1")
    net.add_tide_gate("r2", "r3", crest=0.2, width=10.0, opening=0.6, discharge_coeff=0.59, name="t1")
    net.add_pulse_boundary("r3", "right", "stage", base=1.2)
    net.add_gauge("m0", "r0", 200.0)
    net.add_gauge("m1", "r1", 200.0)
    net.add_gauge("m2", "r2", 200.0)
    net.add_gauge("m3", "r3", 200.0)
    return net


def _build_scheduled_gate_network() -> venant.Network:
    net = venant.Network()
    net.add_reach("up", dx=40.0, bed=0.0, width=15.0, manning=0.02, initial_stage=2.8, cells=8)
    net.add_reach("dn", dx=40.0, bed=0.0, width=15.0, manning=0.02, initial_stage=1.3, cells=8)
    net.add_pulse_boundary("up", "left", "stage", base=2.8)
    net.add_gate(
        "up",
        "dn",
        crest=0.4,
        width=10.0,
        times=[0.0, 120.0, 240.0],
        openings=[0.5, 0.9, 0.6],
        discharge_coeff=0.61,
        name="sg",
    )
    net.add_pulse_boundary("dn", "right", "stage", base=1.3)
    net.add_gauge("u", "up", 280.0)
    net.add_gauge("d", "dn", 40.0)
    return net


def _assert_grad_close(ad_val: float, fd_val: float, rtol: float, atol: float, label: str) -> None:
    assert np.isfinite(ad_val), f"{label} adjoint is nonfinite: {ad_val}"
    assert abs(ad_val - fd_val) <= atol + rtol * max(abs(ad_val), abs(fd_val)), (
        f"{label} mismatch: ad={ad_val:.8g}, fd={fd_val:.8g}"
    )


def _run_adjoint_suite(backend: Any, scheme: Any, *, eps: float, rtol: float, atol: float) -> None:
    duration = 240.0
    sample_interval = 60.0

    # A. Normal-depth boundary (slope + boundary-cell Manning n)
    c_norm = _build_normal_and_rating_network().to_case()
    _, v_norm = venant.case_value_and_grad(
        c_norm, _scalar_loss, duration=duration, sample_interval=sample_interval, backend=backend, scheme=scheme
    )
    fd_slope = _fd_grad(
        c_norm,
        "boundaries",
        "base",
        1,
        eps * 1e-3,
        duration=duration,
        sample_interval=sample_interval,
        backend=backend,
        scheme=scheme,
    )
    _assert_grad_close(float(v_norm.d_boundary_base[1]), fd_slope, rtol, atol, "normal slope")
    fd_n_out = _fd_grad(
        c_norm,
        "cells",
        "manning",
        19,
        eps * 1e-2,
        duration=duration,
        sample_interval=sample_interval,
        backend=backend,
        scheme=scheme,
    )
    _assert_grad_close(float(v_norm.d_manning[19]), fd_n_out, rtol, atol, "normal cell manning")

    # B. Rating-curve boundary (d_boundary_samples across active & extrapolated segments)
    c_rat = _build_rating_network().to_case()
    _, v_rat = venant.case_value_and_grad(
        c_rat, _scalar_loss, duration=duration, sample_interval=sample_interval, backend=backend, scheme=scheme
    )
    for k in range(len(c_rat.boundary_samples)):
        fd_q = _fd_grad(
            c_rat,
            "boundary_samples",
            "value",
            k,
            eps * 10.0,
            duration=duration,
            sample_interval=sample_interval,
            backend=backend,
            scheme=scheme,
        )
        _assert_grad_close(float(v_rat.d_boundary_samples[k]), fd_q, rtol, atol, f"rating sample[{k}]")

    # C. Weir + sluice gate + tide flap gate (crest, width, discharge_coeff, base)
    c_st = _build_structures_network().to_case()
    _, v_st = venant.case_value_and_grad(
        c_st, _scalar_loss, duration=duration, sample_interval=sample_interval, backend=backend, scheme=scheme
    )
    for s_idx, s_name in enumerate(("weir", "gate", "tide_gate")):
        for col, ad_arr, step in (
            ("crest", v_st.d_structure_crest, eps),
            ("width", v_st.d_structure_width, eps * 5.0),
            ("discharge_coeff", v_st.d_structure_coeff, eps),
            ("base", v_st.d_structure_base, eps),
        ):
            if s_name == "weir" and col == "base":
                assert float(ad_arr[s_idx]) == 0.0
                continue
            fd_val = _fd_grad(
                c_st,
                "structures",
                col,
                s_idx,
                step,
                duration=duration,
                sample_interval=sample_interval,
                backend=backend,
                scheme=scheme,
            )
            _assert_grad_close(float(ad_arr[s_idx]), fd_val, rtol, atol, f"{s_name}.{col}")

    # D. Scheduled gate opening series (d_boundary_samples)
    c_sg = _build_scheduled_gate_network().to_case()
    _, v_sg = venant.case_value_and_grad(
        c_sg, _scalar_loss, duration=duration, sample_interval=sample_interval, backend=backend, scheme=scheme
    )
    for k in range(len(c_sg.boundary_samples)):
        fd_open = _fd_grad(
            c_sg,
            "boundary_samples",
            "value",
            k,
            eps,
            duration=duration,
            sample_interval=sample_interval,
            backend=backend,
            scheme=scheme,
        )
        _assert_grad_close(float(v_sg.d_boundary_samples[k]), fd_open, rtol, atol, f"gate_series[{k}]")


@pytest.mark.parametrize("scheme", ["first", "second"])
def test_adjoint_boundaries_and_structures_cpu(scheme: Any) -> None:
    _run_adjoint_suite("cpu", scheme, eps=1e-6, rtol=2e-5, atol=1e-6)


@pytest.mark.metal
@_METAL_SKIP
@pytest.mark.parametrize("scheme", ["first", "second"])
def test_adjoint_boundaries_and_structures_metal(scheme: Any) -> None:
    _run_adjoint_suite("metal", scheme, eps=2e-3, rtol=3e-2, atol=2e-2)


@pytest.mark.cuda
@_CUDA_SKIP
@pytest.mark.parametrize("scheme", ["first", "second"])
def test_adjoint_boundaries_and_structures_cuda(scheme: Any) -> None:
    _run_adjoint_suite("cuda", scheme, eps=2e-3, rtol=3e-2, atol=2e-2)


@pytest.mark.cuda
@_CUDA_SKIP
@pytest.mark.parametrize("scheme", ["first", "second"])
def test_adjoint_boundaries_and_structures_cuda_fp64(scheme: Any) -> None:
    _run_adjoint_suite("cuda-fp64", scheme, eps=1e-6, rtol=2e-5, atol=1e-6)


# ---------------------------------------------------------------------------
# 7. Tabular I/O, Bundle save/load, Ensembles, and Batched ensemble_vjp
# ---------------------------------------------------------------------------


def test_tabular_and_bundle_roundtrip_boundaries_and_structures(tmp_path: Path) -> None:
    net = venant.Network()
    net.add_reach("r0", dx=50.0, bed=0.4, width=15.0, manning=0.025, initial_stage=3.2, cells=6)
    net.add_reach("r1", dx=50.0, bed=0.2, width=15.0, manning=0.025, initial_stage=2.4, cells=6)
    net.add_reach("r2", dx=50.0, bed=0.1, width=15.0, manning=0.025, initial_stage=1.8, cells=6)
    net.add_reach("r3", dx=50.0, bed=0.0, width=15.0, manning=0.025, initial_stage=1.5, cells=6)
    net.add_junction("r1", "right", "r2", "left", "r3", "left")
    net.add_pulse_boundary("r0", "left", "discharge", base=25.0)
    net.add_weir("r0", "r1", crest=1.5, width=10.0, discharge_coeff=0.58, name="main_weir")
    net.add_normal_boundary("r2", "right", slope=5e-4)
    net.add_rating_boundary("r3", "right", [0.0, 1.5, 3.0], [0.0, 20.0, 70.0])
    net.add_gauge("g0", "r0", 150.0)
    net.add_gauge("g2", "r2", 150.0)
    net.add_gauge("g3", "r3", 150.0)

    # Also test a scheduled gate + tide gate in a separate roundtrip network
    g_net = _build_scheduled_gate_network()

    for orig in (net, g_net):
        ref = orig.solve(duration=240.0, sample_interval=60.0, backend="cpu", scheme="second")

        tables = orig.to_tables()
        rebuilt = venant.Network.from_tables(**tables)
        res_tab = rebuilt.solve(duration=240.0, sample_interval=60.0, backend="cpu", scheme="second")
        np.testing.assert_allclose(res_tab.stage, ref.stage, rtol=0.0, atol=1e-14)
        np.testing.assert_allclose(res_tab.discharge, ref.discharge, rtol=0.0, atol=1e-14)

        bundle_dir = tmp_path / f"bundle_{len(orig._reaches)}"
        orig.save(bundle_dir)
        loaded = venant.Network.load(bundle_dir)
        res_bun = loaded.solve(duration=240.0, sample_interval=60.0, backend="cpu", scheme="second")
        np.testing.assert_allclose(res_bun.stage, ref.stage, rtol=0.0, atol=1e-14)
        np.testing.assert_allclose(res_bun.discharge, ref.discharge, rtol=0.0, atol=1e-14)


def test_ensemble_sweep_and_ensemble_vjp_with_structures() -> None:
    net1 = _build_structures_network()
    net2 = _build_structures_network()
    net2._cells[0]["manning"] *= 1.2

    ens = venant.solve_ensemble(
        [net1, net2],
        run_ids=["base", "rough"],
        duration=240.0,
        sample_interval=60.0,
        backend="cpu",
        scheme="second",
    )
    ref1 = net1.solve(duration=240.0, sample_interval=60.0, backend="cpu", scheme="second")
    ref2 = net2.solve(duration=240.0, sample_interval=60.0, backend="cpu", scheme="second")
    np.testing.assert_allclose(ens.results[0].stage, ref1.stage, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(ens.results[1].stage, ref2.stage, rtol=1e-4, atol=1e-4)

    sweep = venant.sweep_ensemble(
        net1,
        {"run_id": ["a", "b"], "manning_scale": [1.0, 1.3]},
        duration=240.0,
        sample_interval=60.0,
        backend="cpu",
        scheme="second",
    )
    assert sweep.stage.shape == (2, 5, 4)
    assert np.isfinite(sweep.stage).all()

    cot_s = [np.ones((5, 4), dtype=np.float64), 2.0 * np.ones((5, 4), dtype=np.float64)]
    vjps = venant.ensemble_vjp(
        [net1, net2],
        duration=240.0,
        sample_interval=60.0,
        cotangent_stage=cot_s,
        backend="cpu",
        scheme="second",
    )
    solo1 = net1.vjp(duration=240.0, sample_interval=60.0, cotangent_stage=cot_s[0], backend="cpu", scheme="second")
    np.testing.assert_allclose(vjps[0].d_structure_crest, solo1.d_structure_crest, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(vjps[0].d_structure_base, solo1.d_structure_base, rtol=1e-12, atol=1e-12)


@pytest.mark.metal
@_METAL_SKIP
def test_metal_forward_and_ensemble_vjp_with_structures() -> None:
    net1 = _build_structures_network()
    net2 = _build_rating_network()

    r_cpu = net1.solve(duration=240.0, sample_interval=60.0, backend="cpu", scheme="second")
    r_met = net1.solve(duration=240.0, sample_interval=60.0, backend="metal", scheme="second")
    np.testing.assert_allclose(r_met.stage, r_cpu.stage, rtol=2e-3, atol=2e-3)
    np.testing.assert_allclose(r_met.discharge, r_cpu.discharge, rtol=2e-3, atol=2e-2)

    cot1 = np.ones((5, 4), dtype=np.float64)
    cot2 = np.ones((5, 2), dtype=np.float64)
    vjps = venant.ensemble_vjp(
        [net1, net2],
        duration=240.0,
        sample_interval=60.0,
        cotangent_stage=[cot1, cot2],
        backend="metal",
        scheme="second",
    )
    solo1 = net1.vjp(duration=240.0, sample_interval=60.0, cotangent_stage=cot1, backend="cpu", scheme="second")
    solo2 = net2.vjp(duration=240.0, sample_interval=60.0, cotangent_stage=cot2, backend="cpu", scheme="second")
    np.testing.assert_allclose(vjps[0].d_structure_crest, solo1.d_structure_crest, rtol=1e-2, atol=1e-2)
    np.testing.assert_allclose(vjps[0].d_structure_base, solo1.d_structure_base, rtol=1e-2, atol=1e-2)
    np.testing.assert_allclose(vjps[1].d_boundary_samples, solo2.d_boundary_samples, rtol=1e-2, atol=1e-2)
