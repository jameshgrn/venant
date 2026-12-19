"""Regression tests for defects reproduced on the CPU FP64 backend at commit 2489a71.

Every test states the hydraulically correct behavior and asserts it. Cases the solver gets wrong today carry
`known_defect(...)`, a strict expected failure: the suite stays green while the defect exists, and the first run
after a fix reports an unexpected pass, at which point the marker comes off and the test moves to its topical file.
Unmarked parameters are controls. They pass today and show that the assertion itself is sound.

    uv run --no-sync pytest tests/test_known_defects.py              # expected failures plus passing controls
    uv run --no-sync pytest tests/test_known_defects.py --runxfail   # show each failure with its numbers

Only `AssertionError` counts as the expected failure, so an API change or a crash in a test still fails the suite.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy.optimize import brentq

import venant
from venant.mcp import handle_mcp_message

GRAVITY = 9.80665


def known_defect(summary: str) -> pytest.MarkDecorator:
    """Mark a case the solver gets wrong today; strict, so a fix cannot land without removing the marker."""
    return pytest.mark.xfail(strict=True, raises=AssertionError, reason=summary)


def _normal_depth(discharge: float, width: float, manning: float, slope: float) -> float:
    """Manning normal depth of a rectangular channel."""

    def excess(depth: float) -> float:
        area = width * depth
        radius = area / (width + 2.0 * depth)
        return area * radius ** (2.0 / 3.0) * np.sqrt(slope) / manning - discharge

    return float(brentq(excess, 1e-4, 50.0))


def _uniform_flow_reach(
    *,
    discharge: float,
    width: float,
    manning: float,
    slope: float,
    dx: float,
    length: float,
    bed_noise_m: float = 0.0,
) -> tuple[venant.Network, float]:
    """One rectangular reach started at Manning normal depth, with steady inflow and a normal-depth outlet."""
    cells = int(round(length / dx))
    x = (np.arange(cells) + 0.5) * dx
    bed = slope * (length - x)
    if bed_noise_m > 0.0:
        bed = bed + np.random.default_rng(1).normal(0.0, bed_noise_m, cells)
    depth = _normal_depth(discharge, width, manning, slope)
    net = venant.Network()
    net.add_reach(
        "main",
        dx=dx,
        bed=bed,
        width=width,
        side_slope=0.0,
        manning=manning,
        initial_stage=bed + depth,
        initial_discharge=discharge,
    )
    net.add_pulse_boundary("main", "left", "discharge", base=discharge)
    net.add_normal_boundary("main", "right", slope=slope)
    net.add_gauge("mid", "main", distance_m=length / 2.0)
    return net, depth


# --- Forward numerics ------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("scheme", ["first", "second"])
@pytest.mark.parametrize(
    "width_ratio",
    [
        2,
        5,
        pytest.param(10, marks=known_defect("still pool goes unstable beside a cell 10x narrower at the default CFL")),
        pytest.param(20, marks=known_defect("still pool goes unstable beside a cell 20x narrower at the default CFL")),
    ],
)
def test_still_pool_stays_still_beside_a_narrow_cell(width_ratio: int, scheme: venant.Scheme) -> None:
    """A closed, flat-bottomed pool 5 m deep with a 1 mm hump can only slosh by millimeters.

    One cell is `width_ratio` times narrower than the 50 m channel around it. The hump holds 15 m^3 of excess
    water and its long wave carries about 0.35 m^3/s, so the bounds of 5 mm and 2 m^3/s are five times the whole
    disturbance. At 2489a71 with the default CFL of 0.45, ratio 10 ends 0.84 m from rest with 109 m^3/s moving in
    the pool (first order) and 4.36 m from rest (second order); ratio 20 aborts with "Invalid CPU state" or
    "negative area". Mass is conserved throughout. CFL 0.20 is stable for every case except ratio 20 in first
    order. `inspect()` reports nothing.
    """
    cells = 40
    width = np.full(cells, 50.0)
    width[20] = 50.0 / width_ratio
    stage = np.full(cells, 5.0)
    stage[8:11] += 1.0e-3
    net = venant.Network()
    net.add_reach("pool", dx=100.0, bed=np.zeros(cells), width=width, side_slope=0.0, manning=0.03, initial_stage=stage)
    net.add_wall("pool", "left")
    net.add_wall("pool", "right")

    try:
        res = net.solve(duration=7200.0, sample_interval=600.0, backend="cpu", scheme=scheme)
    except RuntimeError as exc:
        raise AssertionError(f"solver aborted on a still pool: {exc}") from exc

    stage_error = float(np.max(np.abs(np.asarray(res.final_area) / width - 5.0)))
    peak_discharge = float(np.max(np.abs(res.final_discharge)))
    assert stage_error < 5.0e-3
    assert peak_discharge < 2.0


@pytest.mark.parametrize(
    "scheme",
    [
        pytest.param("first", marks=known_defect("first order: steady gauge discharge reads 3.77 for an inflow of 5")),
        "second",
    ],
)
def test_steady_uniform_flow_reports_the_inflow_at_a_gauge(scheme: venant.Scheme) -> None:
    """In steady flow the discharge through every cross-section equals the inflow, whatever the order of accuracy.

    Plane bed at 1e-3, 10 m wide, n = 0.035, 5 m^3/s, dx = 100 m. The mass budget closes to rounding, so the face
    flux is 5.000 everywhere; the gauge reads the cell momentum variable instead. At 2489a71 first order reports
    3.77 m^3/s (4.87 at dx = 10 m, 2.78 at dx = 200 m) with depth 16% below normal. Second order is exact here.
    """
    discharge = 5.0
    net, _ = _uniform_flow_reach(discharge=discharge, width=10.0, manning=0.035, slope=1.0e-3, dx=100.0, length=4000.0)

    res = net.solve(duration=12 * 3600.0, sample_interval=1800.0, backend="cpu", scheme=scheme)

    assert res.volume_residual < 1.0e-9
    assert float(res.discharge[-1, 0]) == pytest.approx(discharge, rel=0.01)


@pytest.mark.parametrize(
    "bed_noise_m",
    [
        0.0,
        pytest.param(0.05, marks=known_defect("second order: cell discharge off by 3.5% over a 5 cm rough bed")),
        pytest.param(0.20, marks=known_defect("second order: cell discharge off by 17% over a 20 cm rough bed")),
    ],
)
def test_steady_cell_discharge_is_uniform_over_an_irregular_bed(bed_noise_m: float) -> None:
    """Steady continuity makes discharge uniform along a reach, however irregular its bed.

    20 m wide, n = 0.03, mean slope 5e-4, 20 m^3/s, dx = 50 m, Gaussian bed noise, second order. At 2489a71 the
    stored cell discharge spans 19.30-20.08 m^3/s at 5 cm of noise and 18.16-23.39 at 20 cm, while the mass budget
    closes to 1e-15. Gauges, friction and `final_discharge` all read this cell variable.
    """
    discharge = 20.0
    net, _ = _uniform_flow_reach(
        discharge=discharge, width=20.0, manning=0.03, slope=5.0e-4, dx=50.0, length=10000.0, bed_noise_m=bed_noise_m
    )

    res = net.solve(duration=24 * 3600.0, sample_interval=1800.0, backend="cpu", scheme="second")

    interior = np.asarray(res.final_discharge)[10:-10]
    worst_relative_error = float(np.max(np.abs(interior / discharge - 1.0)))
    assert res.volume_residual < 1.0e-9
    assert worst_relative_error < 0.01


@pytest.mark.parametrize(
    ("discharge", "dx", "length"),
    [
        (5.0, 25.0, 4000.0),
        (5.0, 100.0, 4000.0),
        pytest.param(2.0, 90.0, 9000.0, marks=known_defect("second order: depth 5% low when S*dx/2 = 2.2 depths")),
        pytest.param(5.0, 200.0, 20000.0, marks=known_defect("second order: depth 9% low when S*dx/2 = 2.8 depths")),
        pytest.param(5.0, 500.0, 20000.0, marks=known_defect("second order: depth 28% low when S*dx/2 = 6.9 depths")),
    ],
)
def test_second_order_holds_normal_depth_on_a_steep_shallow_reach(discharge: float, dx: float, length: float) -> None:
    """Uniform flow at Manning normal depth is an exact steady solution on a plane bed at any grid spacing.

    Slope 0.01, 10 m wide, n = 0.035; normal depth is 0.36 m at 5 m^3/s (Froude 0.74) and 0.21 m at 2 m^3/s.
    Second order holds it to 0.00% at dx = 25 m and -0.85% at dx = 100 m. Once the half-cell bed drop S*dx/2
    exceeds the depth it does not: -5.0%, -8.6% and -28% at 2489a71, the last at a computed Froude number of 1.21.
    `inspect()` warns `steep_bed_step` for the two coarsest grids (bed drop above 1 m) and is silent at dx = 90 m.
    """
    width = 10.0
    net, normal_depth = _uniform_flow_reach(
        discharge=discharge, width=width, manning=0.035, slope=1.0e-2, dx=dx, length=length
    )

    res = net.solve(duration=6 * 3600.0, sample_interval=1800.0, backend="cpu", scheme="second")

    cells = len(res.final_area)
    middle = slice(cells // 4, 3 * cells // 4)
    depth = float(np.mean(np.asarray(res.final_area)[middle])) / width
    velocity = float(np.mean(np.asarray(res.final_discharge)[middle])) / (width * depth)
    assert depth == pytest.approx(normal_depth, rel=0.02)
    assert velocity / np.sqrt(GRAVITY * depth) < 1.0


# --- Inline structures -----------------------------------------------------------------------------------------------


def _solve_through_structure(kind: str, scheme: venant.Scheme) -> venant.Result:
    """Steady 60 m^3/s down a 10 m rectangular channel (n = 0.03, slope 5e-4) with `kind` at mid-length.

    Two 2 km reaches of 40 cells each. No structure here narrows or raises the flow section: `sill` is a weir
    with its crest at the bed across the full width; both bridges span the full width with no piers and a low
    chord 30 m above the bed, `bridge` at the default discharge coefficient of 0.8 and `lossless_bridge` at 1.
    Gauges sit 200 m either side of the structure.
    """
    slope, width, discharge, length, dx = 5.0e-4, 10.0, 60.0, 2000.0, 50.0
    x = (np.arange(int(length / dx)) + 0.5) * dx
    bed_up = slope * (2.0 * length - x)
    bed_dn = slope * (length - x)
    seam_bed = slope * length
    net = venant.Network()
    for name, bed in (("up", bed_up), ("dn", bed_dn)):
        net.add_reach(
            name,
            dx=dx,
            bed=bed,
            width=width,
            side_slope=0.0,
            manning=0.03,
            initial_stage=bed + 4.5,
            initial_discharge=discharge,
        )
    if kind == "link":
        net.add_link("up", "dn")
    elif kind == "sill":
        net.add_weir("up", "dn", crest=seam_bed, width=width)
    elif kind == "bridge":
        net.add_bridge("up", "dn", bed_elevation=seam_bed, width=width, low_chord=seam_bed + 30.0, pier_loss=0.0)
    elif kind == "lossless_bridge":
        net.add_bridge(
            "up",
            "dn",
            bed_elevation=seam_bed,
            width=width,
            low_chord=seam_bed + 30.0,
            pier_loss=0.0,
            discharge_coeff=1.0,
        )
    else:
        raise ValueError(f"unknown structure kind {kind!r}")
    net.add_pulse_boundary("up", "left", "discharge", base=discharge)
    net.add_normal_boundary("dn", "right", slope=slope)
    net.add_gauge("above", "up", distance_m=length - 200.0)
    net.add_gauge("below", "dn", distance_m=200.0)
    net.warm_start()
    return net.solve(duration=12 * 3600.0, sample_interval=1800.0, backend="cpu", scheme=scheme)


@pytest.mark.parametrize(
    ("kind", "scheme"),
    [
        ("link", "first"),
        ("link", "second"),
        ("sill", "first"),
        pytest.param("sill", "second", marks=known_defect("bed-level weir: cell above it holds 37 of 60 m^3/s")),
        pytest.param("bridge", "first", marks=known_defect("open bridge: adjacent cells hold 22 and 102 of 60 m^3/s")),
        pytest.param("bridge", "second", marks=known_defect("open bridge: adjacent cells hold 16 and 79 of 60 m^3/s")),
        pytest.param(
            "lossless_bridge", "first", marks=known_defect("Cd = 1 bridge: adjacent cells hold -7 and 87 of 60 m^3/s")
        ),
        pytest.param(
            "lossless_bridge", "second", marks=known_defect("Cd = 1 bridge: adjacent cells hold -4 and 78 of 60 m^3/s")
        ),
    ],
)
def test_cells_beside_an_inline_structure_carry_the_through_flow(kind: str, scheme: venant.Scheme) -> None:
    """At steady state the cells on either side of a structure carry the discharge that passes through it.

    The mass budget closes to rounding in every case, so 60 m^3/s crosses the structure face. At 2489a71 the
    stored discharge in the last cell above and the first cell below is 37.4 / 60.8 (bed-level weir, second order),
    21.9 / 101.9 and 16.0 / 78.6 (bridge at its default Cd of 0.8, first and second order) and -6.8 / 86.9 and
    -4.0 / 77.9 (bridge at Cd = 1): a steady river with a cell flowing upstream. The 2% tolerance leaves room for
    the separate 1.4% first-order offset pinned by `test_steady_uniform_flow_reports_the_inflow_at_a_gauge`.
    """
    discharge = 60.0

    res = _solve_through_structure(kind, scheme)

    cells_per_reach = len(res.final_discharge) // 2
    above = float(res.final_discharge[cells_per_reach - 1])
    below = float(res.final_discharge[cells_per_reach])
    assert res.volume_residual < 1.0e-9
    assert above == pytest.approx(discharge, rel=0.02)
    assert below == pytest.approx(discharge, rel=0.02)


@pytest.mark.parametrize("scheme", ["first", "second"])
@pytest.mark.parametrize(
    "kind",
    [
        pytest.param("sill", marks=known_defect("bed-level full-width weir raises upstream stage by 0.16-0.72 m")),
        pytest.param(
            "lossless_bridge", marks=known_defect("pier-free Cd = 1 bridge raises upstream stage 0.17-0.26 m")
        ),
    ],
)
def test_unobstructed_opening_adds_no_afflux(kind: str, scheme: venant.Scheme) -> None:
    """An opening as wide as the channel, with no sill, no piers and no deck in the water, is not an obstruction.

    The water surface 200 m upstream must match the same channel joined by a plain link. The approach velocity
    head is 9.2 cm, so the 2 cm tolerance is a fifth of the whole kinetic energy available to lose. At 2489a71 the
    bed-level weir adds 0.157 m (first order) and 0.716 m (second order); the Cd = 1 bridge adds 0.260 m and
    0.17 m, the second without reaching a steady state. The bridge at its default Cd adds 0.53 m, 3.7 times the
    head its own rating law implies.
    """
    reference_stage = float(_solve_through_structure("link", scheme).stage[-1, 0])

    stage = float(_solve_through_structure(kind, scheme).stage[-1, 0])

    assert stage - reference_stage == pytest.approx(0.0, abs=0.02)


@pytest.mark.parametrize(
    "discharge",
    [
        12.0,
        pytest.param(22.0, marks=known_defect("gate lip 14 cm into the flow lowers upstream stage by 6.4 cm")),
        pytest.param(30.0, marks=known_defect("gate lip 41 cm into the flow lowers upstream stage by 16.8 cm")),
    ],
)
def test_gate_never_passes_more_than_the_same_weir_ungated(discharge: float) -> None:
    """Lowering a gate over a weir obstructs it, so the upstream pool can only rise.

    Frictionless 10 m channel ending in a weir (crest 0, Cd 0.61) with a free drop below, against the same weir
    under a gate open 1.0 m. At 12 m^3/s the pool is 0.763 m deep, the lip is clear of the water and the two agree.
    At 22 and 30 m^3/s the ungated pool is 1.143 m and 1.405 m deep, so the lip is in the flow; at 2489a71 the
    gated pool is 1.078 m and 1.237 m, lower than with no gate at all.
    """
    cells = 20

    def pool_depth(*, gated: bool) -> float:
        net = venant.Network()
        net.add_reach("pool", dx=50.0, bed=np.zeros(cells), width=10.0, manning=0.0, initial_stage=1.5)
        net.add_reach("tail", dx=50.0, bed=np.full(cells, -3.0), width=10.0, manning=0.0, initial_stage=-2.5)
        net.add_pulse_boundary("pool", "left", "discharge", base=discharge)
        net.add_pulse_boundary("tail", "right", "stage", base=-2.5)
        if gated:
            net.add_gate("pool", "tail", crest=0.0, width=10.0, opening=1.0, discharge_coeff=0.61)
        else:
            net.add_weir("pool", "tail", crest=0.0, width=10.0, discharge_coeff=0.61)
        res = net.solve(duration=16000.0, sample_interval=2000.0, backend="cpu")
        return float(res.final_area[cells - 1]) / 10.0

    ungated = pool_depth(gated=False)
    gated = pool_depth(gated=True)

    assert gated >= ungated - 1.0e-3


# --- Ensembles and continuation --------------------------------------------------------------------------------------


def _flood_reach(*, manning: float = 0.030, pulse_amplitude: float = 0.0) -> venant.Network:
    """20 km trapezoidal reach at 150 m^3/s base flow, warm-started, with an optional flood pulse from 1 h to 5 h."""
    bed = np.linspace(5.0, 0.0, 100)
    net = venant.Network()
    net.add_reach("main", dx=200.0, bed=bed, width=50.0, side_slope=2.0, manning=manning, initial_stage=bed + 2.0)
    net.add_pulse_boundary(
        "main", "left", "discharge", base=150.0, amplitude=pulse_amplitude, start=3600.0, duration=14400.0
    )
    net.add_normal_boundary("main", "right", slope=2.5e-4)
    net.add_gauge("mid", "main", distance_m=10000.0)
    net.warm_start()
    return net


@pytest.mark.parametrize(
    ("member", "manning_scale"),
    [
        (0, 1.0),
        pytest.param(1, 2.0, marks=known_defect("sweep member starts 1.39 m below its own steady stage")),
    ],
)
def test_sweep_member_matches_the_same_network_solved_alone(member: int, manning_scale: float) -> None:
    """A sweep member with doubled roughness is the doubled-roughness river, not a transient toward it.

    Inflow is constant, so a network built with n = 0.06 and warm-started sits at its steady stage for the whole
    run. At 2489a71 the `manning_scale = 2` member inherits the base network's warm start instead: it begins
    1.39 m below that stage and is still 0.29 m away after 6 h, so early ensemble spread is spin-up.
    """
    duration, sample_interval = 6 * 3600.0, 1800.0
    ensemble = venant.sweep_ensemble(
        _flood_reach(),
        {"run_id": ["base", "rough"], "manning_scale": [1.0, 2.0]},
        duration=duration,
        sample_interval=sample_interval,
        backend="cpu",
        scheme="second",
    )

    alone = _flood_reach(manning=0.030 * manning_scale).solve(
        duration=duration, sample_interval=sample_interval, backend="cpu", scheme="second"
    )

    stage_gap = float(np.max(np.abs(ensemble.results[member].stage[:, 0] - alone.stage[:, 0])))
    assert stage_gap < 0.01


@pytest.mark.parametrize(
    "pulse_amplitude",
    [
        0.0,
        pytest.param(500.0, marks=known_defect("hot start replays forcing from t = 0: 2.16 m and 350 m^3/s low")),
    ],
)
def test_hot_start_continues_the_forcing_where_the_first_run_stopped(pulse_amplitude: float) -> None:
    """Two hours, `set_state_from_result`, two more hours must equal four continuous hours.

    With constant inflow it does. With a 500 m^3/s pulse that starts at 1 h, the second leg at 2489a71 restarts
    the forcing clock at zero and replays the first two hours of the hydrograph: mid-reach stage runs up to 2.16 m
    and discharge up to 350 m^3/s below the continuous run. `solve()` has no start time to say otherwise. Shifting
    the pulse start back by two hours by hand closes both gaps to 1e-12, so the state hand-off itself is exact.
    """

    def run(net: venant.Network, hours: float) -> venant.Result:
        return net.solve(duration=hours * 3600.0, sample_interval=600.0, backend="cpu", scheme="second")

    continuous = run(_flood_reach(pulse_amplitude=pulse_amplitude), 4.0)

    net = _flood_reach(pulse_amplitude=pulse_amplitude)
    first_leg = run(net, 2.0)
    net.set_state_from_result(first_leg)
    second_leg = run(net, 2.0)

    second_half = slice(len(first_leg.stage) - 1, None)
    stage_gap = float(np.max(np.abs(second_leg.stage[:, 0] - continuous.stage[second_half, 0])))
    discharge_gap = float(np.max(np.abs(second_leg.discharge[:, 0] - continuous.discharge[second_half, 0])))
    assert stage_gap < 0.01
    assert discharge_gap < 1.0


# --- Adjoint ---------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("scheme", "bed_noise_m"),
    [
        ("first", 0.0),
        ("second", 1.0e-3),
        pytest.param("second", 0.0, marks=known_defect("plane bed, supercritical: bed gradient off by up to 0.40")),
    ],
)
def test_bed_gradient_matches_finite_differences_on_a_steep_plane_bed(
    scheme: venant.Scheme, bed_noise_m: float
) -> None:
    """The discrete adjoint of gauge stage with respect to bed elevation agrees with central differences.

    Thirty 10 m cells at a 1% grade, Froude 1.3, a rising inflow, 10 s. First order agrees to 1e-8, and so does
    second order once the bed carries 1 mm of noise. On the plane from `np.linspace`, second order at 2489a71
    returns 0.402 for cell 8 against one-sided differences of 0.576 and 1.024, and is wrong at cells 7-10 by up to
    0.40. Second-order supercritical flow has a kink at a plane bed: one-sided differences disagree by up to 0.61.
    When the bed steps are exactly equal in floating point the adjoint returns the mean of the two sides; the
    steps of `np.linspace` differ in the last bit, and it returns neither.
    """
    cells, depth, step = 30, 0.3, 1.0e-7
    x = np.arange(cells, dtype=float)
    plane = np.linspace(3.0, 0.0, cells)
    bed = plane + bed_noise_m * np.random.default_rng(3).normal(size=cells)
    duration = 10.0

    def reach(bed_m: np.ndarray) -> venant.Network:
        net = venant.Network()
        net.add_reach(
            "chute",
            dx=10.0,
            bed=bed_m,
            width=8.0 + 0.05 * x + 0.001 * x**2,
            manning=0.02,
            initial_stage=bed_m + depth,
            initial_discharge=6.0 + 0.01 * x,
        )
        net.add_pulse_boundary("chute", "left", "discharge", base=6.0, amplitude=4.0, start=2.0, duration=40.0)
        net.add_normal_boundary("chute", "right", slope=0.1)
        net.add_gauge("mid", "chute", distance_m=85.0)
        return net

    def final_stage(bed_m: np.ndarray) -> float:
        res = reach(bed_m).solve(duration=duration, sample_interval=duration, backend="cpu", scheme=scheme)
        return float(res.stage[-1, 0])

    cotangent = np.array([[0.0], [1.0]])  # samples at t = 0 and t = 10 s, one gauge
    gradient = np.asarray(
        reach(bed)
        .vjp(duration=duration, sample_interval=duration, backend="cpu", scheme=scheme, cotangent_stage=cotangent)
        .d_bed
    )

    central = np.empty(cells)
    for i in range(cells):
        nudge = np.zeros(cells)
        nudge[i] = step
        central[i] = (final_stage(bed + nudge) - final_stage(bed - nudge)) / (2.0 * step)

    worst = float(np.max(np.abs(gradient - central)))
    assert worst < 1.0e-4


@pytest.mark.parametrize(
    ("kind", "setting"),
    [
        ("gate", 0.05),
        ("pump", 0.05),
        pytest.param("gate", 0.0, marks=known_defect("closed gate returns zero gradient; opening it 1 mm gives 0.86")),
        pytest.param("pump", 0.0, marks=known_defect("stopped pump returns zero gradient; starting it gives 0.30")),
    ],
)
def test_gradient_at_a_closed_structure_matches_opening_it(kind: str, setting: float) -> None:
    """The sensitivity to a gate opening or pump speed is the response to nudging it open, including from shut.

    Loss is downstream gauge stage summed over a 60 s run. At a 5 cm opening or 5% speed the adjoint matches a
    one-sided difference to 0.05%. At exactly zero it returns 0.0 at 2489a71, while opening the gate by 1 mm gives
    0.863 per meter (the forward model ignores openings of 1e-5 m and below) and starting the pump gives 0.299 per
    unit speed at every step down to 1e-6. A bounded optimizer that starts from shut never leaves.
    """
    step, duration, sample_interval = 1.0e-3, 60.0, 20.0
    x = np.arange(8, dtype=float)

    def pools(value: float) -> venant.Network:
        net = venant.Network()
        net.add_reach(
            "upper",
            dx=30.0,
            bed=0.5 - 0.01 * x - 0.0007 * x**2,
            width=10.0 + 0.13 * x + 0.004 * x**2,
            manning=0.03,
            initial_stage=2.4 - 0.003 * x,
        )
        net.add_reach(
            "lower",
            dx=30.0,
            bed=-0.01 * x - 0.0006 * x**2,
            width=11.0 + 0.11 * x + 0.003 * x**2,
            manning=0.03,
            initial_stage=1.6 - 0.002 * x,
        )
        net.add_pulse_boundary("upper", "left", "discharge", base=2.0)
        net.add_pulse_boundary("lower", "right", "stage", base=1.58)
        if kind == "gate":
            net.add_gate("upper", "lower", crest=0.4, width=6.0, opening=value)
        else:
            net.add_pump("upper", "lower", intake_elevation=0.6, capacity=5.0, speed=value)
        net.add_gauge("above", "upper", distance_m=100.0)
        net.add_gauge("below", "lower", distance_m=70.0)
        return net

    def loss(value: float) -> float:
        res = pools(value).solve(duration=duration, sample_interval=sample_interval, backend="cpu", scheme="second")
        return float(np.sum(res.stage[:, 1]))

    cotangent = np.zeros((4, 2))  # four samples, gauges `above` and `below`
    cotangent[:, 1] = 1.0
    gradient = float(
        pools(setting)
        .vjp(
            duration=duration,
            sample_interval=sample_interval,
            backend="cpu",
            scheme="second",
            cotangent_stage=cotangent,
        )
        .d_structure_base[0]
    )

    one_sided = (loss(setting + step) - loss(setting)) / step
    assert gradient == pytest.approx(one_sided, rel=0.02)


# --- Preprocessing and API defaults ----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "banks",
    [
        (300.0, 320.1),
        pytest.param(None, marks=known_defect("no bank stations: conveyance falls 8-fold as the floodplain wets")),
    ],
)
def test_transect_conveyance_never_falls_as_stage_rises(banks: tuple[float, float] | None) -> None:
    """Adding water to a cross-section cannot reduce the discharge it conveys at a given slope.

    A 20 m by 3 m channel between two flat 300 m floodplains, n = 0.035. With bank stations declared the section
    is split into three conveyance zones and K rises monotonically (3,001 m^3/s at bankfull). Without them
    `from_transect` at 2489a71 builds one zone: the floodplain's 600 m of wetted perimeter arrives before its area
    does, and K falls from 2,322 at 2.9 m to 359 at 3.0 m.
    """
    stations = np.array([-0.1, 0.0, 300.0, 300.1, 320.0, 320.1, 620.1, 620.2])
    elevations = np.array([8.0, 3.0, 3.0, 0.0, 0.0, 3.0, 3.0, 8.0])

    section = venant.CrossSection.from_transect(stations, elevations, manning=0.035, banks=banks)

    conveyance = np.asarray(section.conveyance(np.linspace(0.1, 6.0, 300)))
    largest_fall = float(np.max(-np.diff(conveyance)))
    assert largest_fall <= 1.0e-6 * float(conveyance.max())


@pytest.mark.parametrize("builder", ["add_reach", "from_tables"])
@known_defect("omitting manning builds a frictionless reach and inspect() reports nothing")
def test_reach_built_without_a_roughness_is_not_silently_frictionless(builder: str) -> None:
    """Leaving out Manning's n must not quietly mean n = 0.

    At 2489a71 `add_reach` and `from_tables` fill a missing `manning` with zeros, `inspect()` returns no
    diagnostics for the result, and the river runs frictionless. `from_hydrography` defaults to 0.03. Refusing to
    build, applying a physical default, or warning from `inspect()` would each satisfy this test.
    """
    bed = np.linspace(1.0, 0.0, 20)
    try:
        if builder == "add_reach":
            net = venant.Network()
            net.add_reach("main", dx=100.0, bed=bed, width=20.0, initial_stage=bed + 2.0)
            net.add_pulse_boundary("main", "left", "discharge", base=20.0)
            net.add_pulse_boundary("main", "right", "stage", base=2.0)
        else:
            net = venant.Network.from_tables(
                {
                    "reach": ["main"] * len(bed),
                    "dx": np.full(len(bed), 100.0),
                    "bed": bed,
                    "width": np.full(len(bed), 20.0),
                    "initial_stage": bed + 2.0,
                },
                boundaries={
                    "reach": ["main", "main"],
                    "end": ["left", "right"],
                    "kind": ["discharge", "stage"],
                    "base": [20.0, 2.0],
                },
            )
    except ValueError:
        return

    frictionless = bool(np.all(net.to_case().cells["manning"] == 0.0))
    warned = len(net.inspect(duration=3600.0)) > 0
    assert warned or not frictionless, "reach is frictionless by omission and inspect() is silent"


# --- MCP server ------------------------------------------------------------------------------------------------------


def _mcp_solve_with_sql(sql: str) -> dict[str, Any]:
    """Run a one-minute solve through the MCP `venant_solve` tool and return its decoded reply."""
    pytest.importorskip("duckdb")
    pytest.importorskip("pyarrow")
    cells = 8
    reply = handle_mcp_message(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "venant_solve",
                "arguments": {
                    "tables": {
                        "cells": {
                            "reach": ["main"] * cells,
                            "dx": [50.0] * cells,
                            "bed": [0.2] * cells,
                            "width": [10.0] * cells,
                            "manning": [0.03] * cells,
                            "initial_stage": [2.2] * cells,
                        },
                        "boundaries": {
                            "reach": ["main", "main"],
                            "end": ["left", "right"],
                            "kind": ["discharge", "stage"],
                            "base": [6.0, 2.2],
                        },
                        "gauges": {"name": ["mid"], "reach": ["main"], "distance_m": [200.0]},
                    },
                    "duration": 60.0,
                    "sample_interval": 60.0,
                    "backend": "cpu",
                    "sql": sql,
                },
            },
        }
    )
    assert reply is not None
    return json.loads(reply["result"]["content"][0]["text"])


def test_mcp_solve_sql_answers_queries_over_the_result() -> None:
    """Control for the two tests below: the `sql` argument exists to summarize the solve it rides on."""
    payload = _mcp_solve_with_sql("SELECT COUNT(*) AS samples FROM res")

    assert payload["query_rows"] == [{"samples": 2}]


@known_defect("MCP venant_solve: the sql argument reads any local file the server can")
def test_mcp_solve_sql_cannot_read_local_files(tmp_path: Path) -> None:
    """An MCP client is steered by whatever text its model has read, so the tool must not hand it the filesystem.

    At 2489a71 `sql` goes to a default `duckdb.connect()` after a type check, and the reply carries the file's
    contents. `glob()` lists directories the same way.
    """
    secret = tmp_path / "secret.txt"
    secret.write_text("canary-7f3a")

    payload = _mcp_solve_with_sql(f"SELECT content FROM read_text('{secret}')")

    assert "canary-7f3a" not in json.dumps(payload)


@known_defect("MCP venant_solve: the sql argument writes files anywhere the server can")
def test_mcp_solve_sql_cannot_write_local_files(tmp_path: Path) -> None:
    """Same boundary as the read test. At 2489a71 `COPY ... TO` creates the file and reports one row written."""
    target = tmp_path / "written.csv"

    _mcp_solve_with_sql(f"COPY (SELECT 42 AS answer) TO '{target}'")

    assert not target.exists()
