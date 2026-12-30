"""Unit, edge, error, and physics tests for the `venant` Python API."""

from __future__ import annotations

import multiprocessing
import sys
import time
from typing import Any, Literal, cast

import numpy as np
import pytest

import venant


def _trapezoidal_stage(bed: np.ndarray, width: np.ndarray, side_slope: np.ndarray, area: np.ndarray) -> np.ndarray:
    return bed + 2.0 * area / (width + np.sqrt(width * width + 4.0 * side_slope * area))


def test_struct_dtypes_and_missing_library(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    sizes = (
        venant.CELL_DTYPE.itemsize,
        venant.STATE_DTYPE.itemsize,
        venant.LINKS_DTYPE.itemsize,
        venant.PORT_DTYPE.itemsize,
        venant.JUNCTION_DTYPE.itemsize,
        venant.BOUNDARY_DTYPE.itemsize,
        venant.BOUNDARY_SAMPLE_DTYPE.itemsize,
        venant.SAMPLE_DTYPE.itemsize,
    )
    assert sizes == (64, 16, 8, 8, 12, 48, 16, 16)

    missing_lib = tmp_path / "does_not_exist.dylib"
    monkeypatch.setenv("VENANT_LIB", str(missing_lib))
    with pytest.raises(FileNotFoundError, match="cmake --build build"):
        venant.sample_times(60.0, 30.0)


@pytest.mark.parametrize("scheme", ["first", "second"])
def test_lake_at_rest_nonprismatic(scheme: Literal["first", "second"]) -> None:
    count = 193
    i = np.arange(count, dtype=np.float64)
    x = (i - 96.0) / 22.0
    bed = 0.60 + 1.65 * np.exp(-x * x) + 0.18 * np.cos(0.71 * i)
    width = 9.0 + 2.3 * np.sin(0.13 * i)
    side_slope = 0.7 + 0.3 * np.cos(0.21 * i)
    initial_stage = np.maximum(1.9, bed)

    net = venant.Network()
    net.add_reach(
        "lake",
        dx=32.0,
        bed=bed,
        width=width,
        side_slope=side_slope,
        manning=0.033,
        initial_stage=initial_stage,
        initial_discharge=0.0,
    )
    net.add_wall("lake", "left")
    net.add_wall("lake", "right")
    net.add_reach_gauges("lake")

    case = net.to_case()
    assert len(case.gauges) == count

    result = net.solve(
        duration=1200.0,
        sample_interval=120.0,
        backend="cpu",
        scheme=scheme,
    )
    final_stage = _trapezoidal_stage(bed, width, side_slope, result.final_area)
    stage_drift = float(np.max(np.abs(final_stage - initial_stage)))
    gauge_drift = float(np.max(np.abs(result.stage[-1] - initial_stage)))

    assert stage_drift < 1e-12
    assert gauge_drift < 1e-12
    assert float(np.max(np.abs(result.final_discharge))) < 1e-10
    assert result.volume_residual < 1e-12


def _bumped_stage(cells: int) -> np.ndarray:
    """A pool 5 m deep with a 1 mm hump over three cells."""
    stage = np.full(cells, 5.0)
    stage[8:11] += 1.0e-3
    return stage


def _cell_20_differs(value: float, cell_20: float) -> np.ndarray:
    values = np.full(40, value)
    values[20] = cell_20
    return values


@pytest.mark.parametrize("scheme", ["first", "second"])
@pytest.mark.parametrize("width_ratio", [2, 5, 10, 20, 50])
def test_still_pool_stays_still_beside_a_narrow_cell(width_ratio: int, scheme: venant.Scheme) -> None:
    """A closed, flat-bottomed pool 5 m deep with a 1 mm hump can only slosh by millimeters.

    One cell is `width_ratio` times narrower than the 50 m channel around it. The hump holds 15 m^3 of excess
    water and its long wave carries about 0.35 m^3/s, so the bounds of 5 mm and 2 m^3/s are five times the whole
    disturbance. A face that exchanges water at the mean width of its two cells makes the narrow cell's stage react
    (ratio + 1) / 2 times faster than the time step allows: at the default CFL of 0.45, ratio 10 then ends 0.84 m
    from rest in first order and 4.36 m in second order, and ratio 20 aborts.
    """
    width = _cell_20_differs(50.0, 50.0 / width_ratio)
    net = venant.Network()
    net.add_reach(
        "pool", dx=100.0, bed=np.zeros(40), width=width, side_slope=0.0, manning=0.03, initial_stage=_bumped_stage(40)
    )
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


def _still_pool_layout(layout: str) -> venant.Network:
    """Walled pools 5 m deep with a 1 mm hump, each with a different change of section at cell 20."""
    net = venant.Network()
    if layout == "tabulated narrow cell":
        sections = [venant.CrossSection.from_trapezoid(50.0, 0.0, 0.03)] * 40
        sections[20] = venant.CrossSection.from_trapezoid(2.5, 0.0, 0.03)
        net.add_reach("pool", dx=100.0, bed=np.zeros(40), section=sections, initial_stage=_bumped_stage(40))
    elif layout == "narrow reach between serial links":
        net.add_reach("pool", dx=100.0, bed=np.zeros(20), width=50.0, manning=0.03, initial_stage=_bumped_stage(20))
        net.add_reach("narrow", dx=100.0, bed=np.zeros(1), width=2.5, manning=0.03, initial_stage=np.full(1, 5.0))
        net.add_reach("lower", dx=100.0, bed=np.zeros(19), width=50.0, manning=0.03, initial_stage=np.full(19, 5.0))
        net.add_link("pool", "narrow")
        net.add_link("narrow", "lower")
        net.add_wall("pool", "left")
        net.add_wall("lower", "right")
        for reach in ("pool", "narrow", "lower"):
            net.add_reach_gauges(reach)
        return net
    else:
        geometry: dict[str, Any] = {
            "narrow cell on a sill": {"bed": _cell_20_differs(0.0, 1.0), "width": _cell_20_differs(50.0, 2.5)},
            "narrow cell in a slot": {"bed": _cell_20_differs(0.0, -3.0), "width": _cell_20_differs(50.0, 2.5)},
            "rectangular cell between trapezoids": {
                "width": _cell_20_differs(50.0, 2.5),
                "side_slope": _cell_20_differs(2.0, 0.0),
            },
            "narrow leveed cell among storage cells": {
                "width": _cell_20_differs(10.0, 2.0),
                "storage_depth": 2.0,
                "storage_slope": _cell_20_differs(50.0, 0.0),
            },
            "storage on alternate cells": {
                "width": 10.0,
                "storage_depth": 2.0,
                "storage_slope": np.tile([150.0, 0.0], 20),
            },
        }[layout]
        geometry.setdefault("bed", np.zeros(40))
        geometry.setdefault("side_slope", 0.0)
        net.add_reach("pool", dx=100.0, manning=0.03, initial_stage=_bumped_stage(40), **geometry)
    net.add_wall("pool", "left")
    net.add_wall("pool", "right")
    net.add_reach_gauges("pool")
    return net


@pytest.mark.parametrize("scheme", ["first", "second"])
@pytest.mark.parametrize(
    "layout",
    [
        "tabulated narrow cell",
        "narrow cell on a sill",
        "narrow cell in a slot",
        "rectangular cell between trapezoids",
        "narrow leveed cell among storage cells",
        "storage on alternate cells",
        "narrow reach between serial links",
    ],
)
def test_still_pool_stays_still_across_a_change_of_section(layout: str, scheme: venant.Scheme) -> None:
    """The narrow-cell pool for the other changes of section an interior face can carry, with the same bounds.

    Every layout but one goes unstable at the default CFL when the face exchanges water at its cells' mean
    impedance: tabulated sections, a 20:1 cell on a sill or in a slot, a rectangular cell between side-slope-2
    trapezoids, a leveed cell five times narrower among storage cells, and a one-cell reach between serial links.
    Storage on alternate cells is stable under that face and guards the other direction: a face that rescales the
    exchange by top width alone counts a storage contrast twice and drifts 15 mm from rest in second order.
    """
    net = _still_pool_layout(layout)
    try:
        res = net.solve(duration=7200.0, sample_interval=300.0, backend="cpu", scheme=scheme)
    except RuntimeError as exc:
        raise AssertionError(f"solver aborted on a still pool: {exc}") from exc

    excursion = float(np.max(np.abs(np.asarray(res.stage) - 5.0)))
    peak_discharge = float(np.max(np.abs(res.final_discharge)))
    assert excursion < 5.0e-3
    assert peak_discharge < 2.0


@pytest.mark.parametrize("jump", ["stage", "discharge"])
@pytest.mark.parametrize("contrast", ["width", "side slope", "storage", "tabulated width"])
def test_interior_face_solves_the_two_section_riemann_problem(contrast: str, jump: str) -> None:
    """One inviscid first-order step across a change of section matches the face's exact linearized solution.

    Discharge and head are continuous at the face, and each side's outgoing characteristic carries
    dQ = -/+ (g A / c) dH with that side's impedance Y = g A / c. The face discharge is then
    Q* = Q_L - Y_L (Y_R dH - dQ) / (Y_L + Y_R), and the momentum fluxes are Q_L u_L + (u_L - c_L)(Q* - Q_L) on the
    left and Q_R u_R - (u_R + c_R)(Q_R - Q*) on the right. Every other face sits between equal states, so the two
    cells next to the face recover all three. A 1 mm stage step tests the impedances; a 1 m^3/s discharge step
    with flowing water tests how the face weights the two discharges and the wave speeds u -/+ c.
    """
    left = {"width": 50.0, "side_slope": 0.0, "storage_slope": 0.0}
    right = dict(left)
    if contrast in ("width", "tabulated width"):
        right["width"] = 2.5
    elif contrast == "side slope":
        left["side_slope"] = 2.0
        right["width"] = 2.5
    else:
        # The same 10 m channel on both sides; 300 m of overbank storage above 2 m on the left only.
        left["width"] = right["width"] = 10.0
        left["storage_slope"] = 50.0
    d_eta, q_left = (1.0e-3, 0.0) if jump == "stage" else (0.0, 1.0)

    def column(key: str) -> np.ndarray:
        return np.array([left[key]] * 3 + [right[key]] * 3)

    net = venant.Network()
    stage = np.array([5.0 + d_eta] * 3 + [5.0] * 3)
    discharge = np.array([q_left] * 3 + [0.0] * 3)
    if contrast == "tabulated width":
        sections = [venant.CrossSection.from_trapezoid(left["width"], 0.0, 0.0)] * 3
        sections += [venant.CrossSection.from_trapezoid(right["width"], 0.0, 0.0)] * 3
        net.add_reach(
            "r", dx=100.0, bed=np.zeros(6), section=sections, initial_stage=stage, initial_discharge=discharge
        )
    else:
        net.add_reach(
            "r",
            dx=100.0,
            bed=np.zeros(6),
            width=column("width"),
            side_slope=column("side_slope"),
            storage_depth=2.0,
            storage_slope=column("storage_slope"),
            manning=0.0,
            initial_stage=stage,
            initial_discharge=discharge,
        )
    net.add_wall("r", "left")
    net.add_wall("r", "right")
    area0 = net._initial[0]["area"].copy()
    dt = 0.5
    res = net.solve(duration=dt, sample_interval=dt, max_step=dt, backend="cpu", scheme="first")
    assert res.steps == 1
    area = np.asarray(res.final_area)
    q = np.asarray(res.final_discharge)

    def side(geometry: dict[str, float], depth: float, flow: float) -> tuple[float, float, float]:
        conveyance = depth * (geometry["width"] + geometry["side_slope"] * depth)
        dead = 2.0 * geometry["storage_slope"] * max(0.0, depth - 2.0)
        top = geometry["width"] + 2.0 * geometry["side_slope"] * depth + dead
        u = flow / conveyance
        return conveyance, u, float(np.sqrt((venant.GRAVITY * conveyance + u * u * dead) / top))

    a_l, u_l, c_l = side(left, 5.0 + d_eta, q_left)
    a_r, u_r, c_r = side(right, 5.0, 0.0)
    y_l, y_r = venant.GRAVITY * a_l / c_l, venant.GRAVITY * a_r / c_r
    d_head = -d_eta + (u_r * u_r - u_l * u_l) / (2.0 * venant.GRAVITY)
    q_star = q_left - y_l * (y_r * d_head - (0.0 - q_left)) / (y_l + y_r)
    left_momentum = q_left * u_l + (u_l - c_l) * (q_star - q_left)
    right_momentum = -(u_r + c_r) * (0.0 - q_star)

    # Cells 2 and 3 sit on either side of the face; their other faces pass q_left and zero unchanged.
    np.testing.assert_allclose(q_left - 100.0 * (area[2] - area0[2]) / dt, q_star, rtol=1e-7)
    np.testing.assert_allclose(100.0 * (area[3] - area0[3]) / dt, q_star, rtol=1e-7)
    np.testing.assert_allclose(q_left * u_l - 100.0 * (q[2] - q_left) / dt, left_momentum, rtol=1e-7)
    np.testing.assert_allclose(100.0 * q[3] / dt, right_momentum, rtol=1e-7)


def test_steady_uniform_manning_second_order() -> None:
    count = 100
    dx = 10.0
    width = 12.0
    side_slope = 0.5
    manning = 0.030
    slope = 5e-4
    normal_depth = 2.0

    a0 = normal_depth * (width + side_slope * normal_depth)
    perimeter = width + 2.0 * normal_depth * np.sqrt(1.0 + side_slope * side_slope)
    q0 = a0 * (a0 / perimeter) ** (2.0 / 3.0) * np.sqrt(slope) / manning

    i = np.arange(count, dtype=np.float64)
    bed = slope * (count - (i + 0.5)) * dx
    initial_stage = bed + normal_depth

    net = venant.Network()
    net.add_reach(
        "channel",
        dx=dx,
        bed=bed,
        width=width,
        side_slope=side_slope,
        manning=manning,
        initial_stage=initial_stage,
        initial_discharge=q0,
    )
    net.add_pulse_boundary("channel", "left", "discharge", base=q0)
    net.add_pulse_boundary("channel", "right", "stage", base=normal_depth)
    net.add_gauge("mid", "channel", 0.5 * count * dx)

    result = net.solve(
        duration=600.0,
        sample_interval=120.0,
        backend="cpu",
        scheme="second",
        cpu_threads=1,
    )
    final_depth = (
        _trapezoidal_stage(
            bed,
            np.full(count, width),
            np.full(count, side_slope),
            result.final_area,
        )
        - bed
    )
    depth_drift = float(np.max(np.abs(final_depth - normal_depth)))

    assert depth_drift < 2e-4
    assert result.volume_residual < 1e-12


def test_discordant_junction_series_and_interpolated_gauges() -> None:
    net = venant.Network()
    net.add_reach(
        "a",
        dx=40.0,
        bed=0.6,
        width=8.0,
        side_slope=0.5,
        manning=0.03,
        initial_stage=2.5,
        cells=24,
    )
    net.add_reach(
        "b",
        dx=25.0,
        bed=0.3,
        width=14.0,
        side_slope=0.5,
        manning=0.03,
        initial_stage=2.5,
        cells=36,
    )
    net.add_reach(
        "c",
        dx=50.0,
        bed=0.0,
        width=22.0,
        side_slope=0.5,
        manning=0.03,
        initial_stage=2.5,
        cells=30,
    )
    net.add_junction("a", "right", "b", "right", "c", "left")
    net.add_series_boundary(
        "a",
        "left",
        "discharge",
        times=[0.0, 300.0, 900.0, 1800.0],
        values=[0.0, 12.0, 12.0, 4.0],
    )
    net.add_wall("b", "left")
    net.add_pulse_boundary("c", "right", "stage", base=2.5)

    # Cell 9 center = 380.0 m, cell 10 center = 420.0 m; 400.0 m is their exact midpoint and the
    # face between them. 360.0 m and 440.0 m are the faces on the far sides of cells 9 and 10.
    net.add_gauge("a_c9", "a", 380.0)
    net.add_gauge("a_mid", "a", 400.0)
    net.add_gauge("a_c10", "a", 420.0)
    net.add_reach_gauges("b", distances_m=[0.0, 450.0, 900.0], prefix="b_")
    net.add_gauge("a_f9", "a", 360.0)
    net.add_gauge("a_f11", "a", 440.0)

    case = net.to_case()
    assert case.cells["cfl_dx"][23] == 25.0
    assert case.cells["cfl_dx"][59] == 25.0
    assert case.cells["cfl_dx"][60] == 25.0

    result = net.solve(
        duration=1800.0,
        sample_interval=180.0,
        backend="cpu",
        scheme="second",
    )
    assert result.gauge_names == ("a_c9", "a_mid", "a_c10", "b_0", "b_1", "b_2", "a_f9", "a_f11")
    assert result.stage.shape == (len(result.times), 8)
    assert result.discharge.shape == (len(result.times), 8)
    assert result.gross_boundary_volume > 0.0
    assert result.volume_residual < 1e-12

    # Stage is linear between cell centres. Discharge is the face mass flux, linear between the
    # faces of the cell that holds the gauge, so a centre reads the mean of its cell's faces.
    np.testing.assert_allclose(result.stage[:, 1], 0.5 * (result.stage[:, 0] + result.stage[:, 2]), atol=1e-12)
    q = result.discharge
    np.testing.assert_allclose(q[:, 0], 0.5 * (q[:, 6] + q[:, 1]), atol=1e-12)
    np.testing.assert_allclose(q[:, 2], 0.5 * (q[:, 1] + q[:, 7]), atol=1e-12)


def test_network_validation_errors() -> None:
    net = venant.Network()
    with pytest.raises(ValueError, match="exactly one"):
        net.add_reach("bad1", dx=10.0, bed=0.0, width=5.0, initial_stage=1.0, initial_area=5.0, cells=4)
    with pytest.raises(ValueError, match="exactly one"):
        net.add_reach("bad2", dx=10.0, bed=0.0, width=5.0, cells=4)
    with pytest.raises(ValueError, match="width"):
        net.add_reach("bad3", dx=10.0, bed=0.0, width=-1.0, initial_stage=1.0, cells=4)
    with pytest.raises(ValueError, match="dx"):
        net.add_reach("bad4", dx=-10.0, bed=0.0, width=5.0, initial_stage=1.0, cells=4)
    with pytest.raises(ValueError, match="bed"):
        net.add_reach("bad5", dx=10.0, bed=2.0, width=5.0, initial_stage=1.0, cells=4)

    net.add_reach("r1", dx=10.0, bed=0.0, width=5.0, initial_stage=1.0, cells=4)
    net.add_reach("r2", dx=10.0, bed=0.0, width=5.0, initial_stage=1.0, cells=4)
    net.add_reach("r3", dx=10.0, bed=0.0, width=5.0, initial_stage=1.0, cells=4)
    with pytest.raises(ValueError, match="both left and right"):
        net.add_junction("r1", "left", "r2", "left", "r3", "left")
    with pytest.raises(ValueError, match="unassigned"):
        net.to_case()
    with pytest.raises(ValueError, match="strictly increasing"):
        net.add_series_boundary("r1", "left", "discharge", times=[0.0, 10.0, 10.0], values=[0.0, 1.0, 2.0])
    with pytest.raises(ValueError, match="distance"):
        net.add_gauge("bad_g", "r1", 99.0)


def test_open_port_mass_balance() -> None:
    dry = venant.Network()
    dry.add_reach("r", dx=50.0, bed=0.0, width=1.0, initial_area=[0.0, 2.0, 2.0, 2.0])
    dry.add_pulse_boundary("r", "left", "stage", base=2.0)
    dry.add_wall("r", "right")
    res = dry.solve(duration=60.0, sample_interval=30.0, backend="cpu", scheme="first")
    assert np.isfinite(res.final_discharge).all() and np.min(res.final_area) >= 0
    assert res.volume_residual < 1e-5

    supercritical = venant.Network()
    supercritical.add_reach(
        "r",
        dx=50.0,
        bed=0.0,
        width=1.0,
        initial_area=1.0,
        initial_discharge=5.0,
        cells=4,
    )
    supercritical.add_pulse_boundary("r", "left", "stage", base=1.0)
    supercritical.add_wall("r", "right")
    res = supercritical.solve(duration=60.0, sample_interval=30.0, backend="cpu", scheme="first")
    assert np.isfinite(res.final_discharge).all() and np.min(res.final_area) >= 0
    assert res.volume_residual < 1e-5


@pytest.mark.metal
def test_metal_cpu_fp64_parity() -> None:
    net = venant.Network()
    net.add_reach("main", dx=40.0, bed=0.5, width=10.0, side_slope=0.5, manning=0.03, initial_stage=2.5, cells=40)
    net.add_reach("trib", dx=25.0, bed=0.4, width=8.0, side_slope=0.5, manning=0.03, initial_stage=2.5, cells=40)
    net.add_reach("tail", dx=50.0, bed=0.0, width=16.0, side_slope=0.5, manning=0.03, initial_stage=2.5, cells=40)
    net.add_junction("main", "right", "trib", "right", "tail", "left")
    net.add_pulse_boundary("main", "left", "discharge", base=10.0, amplitude=15.0, start=60.0, duration=600.0)
    net.add_pulse_boundary("trib", "left", "discharge", base=5.0)
    net.add_pulse_boundary("tail", "right", "stage", base=2.5)
    net.add_gauge("main_mid", "main", 800.0)
    net.add_gauge("tail_mid", "tail", 1000.0)

    cpu_res = net.solve(duration=1800.0, sample_interval=180.0, backend="cpu", scheme="second")
    try:
        metal_res = net.solve(duration=1800.0, sample_interval=180.0, backend="metal", scheme="second")
    except RuntimeError as exc:
        if "no Metal device available" in str(exc) or "Metal backend is unavailable" in str(exc):
            cast(Any, pytest.skip)("no Metal device available")
        raise

    assert metal_res.device
    assert metal_res.volume_residual < 1e-5
    assert float(np.max(np.abs(metal_res.stage - cpu_res.stage))) < 0.02
    assert float(np.max(np.abs(metal_res.final_area - cpu_res.final_area))) < 0.5

    bad = venant.Network()
    bad.add_reach("r", dx=50.0, bed=0.0, width=1.0, initial_area=1.0, initial_discharge=5.0, cells=4)
    bad.add_pulse_boundary("r", "left", "stage", base=1.0)
    bad.add_wall("r", "right")
    res = bad.solve(duration=60.0, sample_interval=30.0, backend="metal", scheme="second")
    assert np.isfinite(res.final_discharge).all() and np.min(res.final_area) >= 0
    assert res.volume_residual < 1e-5


@pytest.mark.cuda
def test_cuda_cpu_fp64_parity() -> None:
    net = venant.Network()
    net.add_reach("main", dx=40.0, bed=0.5, width=10.0, side_slope=0.5, manning=0.03, initial_stage=2.5, cells=40)
    net.add_reach("trib", dx=25.0, bed=0.4, width=8.0, side_slope=0.5, manning=0.03, initial_stage=2.5, cells=40)
    net.add_reach("tail", dx=50.0, bed=0.0, width=16.0, side_slope=0.5, manning=0.03, initial_stage=2.5, cells=40)
    net.add_junction("main", "right", "trib", "right", "tail", "left")
    net.add_pulse_boundary("main", "left", "discharge", base=10.0, amplitude=15.0, start=60.0, duration=600.0)
    net.add_pulse_boundary("trib", "left", "discharge", base=5.0)
    net.add_pulse_boundary("tail", "right", "stage", base=2.5)
    net.add_gauge("main_mid", "main", 800.0)
    net.add_gauge("tail_mid", "tail", 1000.0)

    cpu_res = net.solve(duration=1800.0, sample_interval=180.0, backend="cpu", scheme="second")
    try:
        cuda_res = net.solve(duration=1800.0, sample_interval=180.0, backend="cuda", scheme="second")
        cuda64_res = net.solve(duration=1800.0, sample_interval=180.0, backend="cuda-fp64", scheme="second")
    except RuntimeError as exc:
        if "no CUDA device available" in str(exc) or "CUDA backend is unavailable" in str(exc):
            cast(Any, pytest.skip)("no CUDA device available")
        raise

    assert "CUDA" in cuda_res.device
    assert cuda_res.volume_residual < 1e-5
    assert float(np.max(np.abs(cuda_res.stage - cpu_res.stage))) < 0.02
    assert cuda64_res.volume_residual < 1e-11
    assert float(np.max(np.abs(cuda64_res.stage - cpu_res.stage))) < 1e-9

    bad = venant.Network()
    bad.add_reach("r", dx=50.0, bed=0.0, width=1.0, initial_area=1.0, initial_discharge=5.0, cells=4)
    bad.add_pulse_boundary("r", "left", "stage", base=1.0)
    bad.add_wall("r", "right")
    res = bad.solve(duration=60.0, sample_interval=30.0, backend="cuda", scheme="second")
    assert np.isfinite(res.final_discharge).all() and np.min(res.final_area) >= 0
    assert res.volume_residual < 1e-5


def test_agentic_end_to_end_workflow(tmp_path) -> None:
    stations = np.array([0.0, 4.0, 24.0, 28.0])
    elevations = np.array([5.0, 1.0, 1.0, 5.0])
    sec = venant.fit_transect(stations, elevations, stage_range=(2.0, 4.5), manning=0.028)

    bed = np.linspace(2.0, 0.5, 20)
    net = venant.Network()
    net.add_reach(
        "main",
        dx=100.0,
        bed=bed,
        width=sec.width_m,
        side_slope=sec.side_slope,
        manning=sec.manning,
        initial_stage=bed + 0.2,
    )
    net.add_series_boundary("main", "left", "discharge", times=[0.0, 600.0], values=[25.0, 35.0])
    net.add_pulse_boundary("main", "right", "stage", base=2.8)
    net.add_gauge("mid", "main", 1000.0)

    net.warm_start()
    diags = net.inspect(duration=600.0)
    assert not [d for d in diags if d.severity == "error"]

    bundle = net.save(tmp_path / "case_bundle")
    loaded = venant.Network.load(bundle)
    ens = venant.sweep_ensemble(
        loaded,
        {"run_id": ["low_n", "high_n"], "manning_scale": [0.85, 1.15]},
        duration=600.0,
        sample_interval=120.0,
        backend="cpu",
        scheme="second",
    )
    assert ens.stage.shape == (2, 6, 1)
    assert float(ens.stage[1, -1, 0]) > float(ens.stage[0, -1, 0])


def test_auto_backend_crossover_and_fallback(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    import venant._core as core

    orig_cuda = core._cuda_available()
    orig_metal = core._metal_available()
    monkeypatch.setattr(core, "_METAL_DEVICE_AVAILABLE", True)
    monkeypatch.setattr(core, "_CUDA_DEVICE_AVAILABLE", False)
    fake_metallib = tmp_path / "dummy.metallib"
    fake_metallib.write_bytes(b"stub")

    assert venant.AUTO_GPU_MIN_CELLS == {"first": 1024, "second": 640}
    assert isinstance(venant.__version__, str) and len(venant.__version__) > 0
    for name in (
        "BRIDGE_STRUCTURE",
        "CULVERT_STRUCTURE",
        "PUMP_STRUCTURE",
        "STORAGE_LAW_BREACH",
        "STORAGE_LAW_CULVERT",
        "STORAGE_LAW_ORIFICE",
        "STORAGE_LAW_WEIR",
        "STORAGE_LINK_BASIN",
        "STORAGE_LINK_RIVER",
        "STRUCTURE_FLAG_CIRCULAR",
        "total_area_from_depth",
    ):
        assert name in venant.__all__
        assert hasattr(venant, name)
    fake_pkg = tmp_path / "pkg_venant"
    fake_pkg.mkdir()
    fake_lib_name = "libvenant_c.dylib" if sys.platform == "darwin" else "libvenant_c.so"
    (fake_pkg / fake_lib_name).write_bytes(b"stub")
    (fake_pkg / "venant.metallib").write_bytes(b"stub")
    monkeypatch.setattr(core, "_native_search_dirs", lambda: [fake_pkg])
    monkeypatch.delenv("VENANT_LIB", raising=False)
    monkeypatch.delenv("VENANT_METALLIB", raising=False)
    assert core._resolve_library_path() == fake_pkg / fake_lib_name
    assert core._resolve_metallib_path(None) == str(fake_pkg / "venant.metallib").encode("utf-8")
    monkeypatch.undo()
    monkeypatch.setattr(core, "_METAL_DEVICE_AVAILABLE", True)
    monkeypatch.setattr(core, "_CUDA_DEVICE_AVAILABLE", False)
    assert venant.resolve_backend("auto", cell_count=639, scheme="second", metallib=fake_metallib) == "cpu"
    assert venant.resolve_backend("auto", cell_count=640, scheme="second", metallib=fake_metallib) == "metal"
    assert venant.resolve_backend("auto", cell_count=1023, scheme="first", metallib=fake_metallib) == "cpu"
    assert venant.resolve_backend("auto", cell_count=1024, scheme="first", metallib=fake_metallib) == "metal"
    assert (
        venant.resolve_backend("auto", cell_count=1024, scheme="first", metallib=tmp_path / "missing.metallib") == "cpu"
    )
    monkeypatch.setenv("VENANT_METALLIB", str(tmp_path / "missing.metallib"))
    assert venant.resolve_backend("auto", cell_count=1024, scheme="first") == "cpu"
    monkeypatch.delenv("VENANT_METALLIB", raising=False)
    assert venant.resolve_backend("cpu", cell_count=5000, scheme="second", metallib=fake_metallib) == "cpu"
    assert venant.resolve_backend("metal", cell_count=10, scheme="second", metallib=fake_metallib) == "metal"
    assert venant.resolve_backend("cuda", cell_count=10, scheme="second") == "cuda"
    assert venant.resolve_backend("cuda-fp64", cell_count=10, scheme="second") == "cuda-fp64"

    monkeypatch.setattr(core, "_METAL_DEVICE_AVAILABLE", False)
    assert venant.resolve_backend("auto", cell_count=640, scheme="second", metallib=fake_metallib) == "cpu"

    monkeypatch.setattr(core, "_CUDA_DEVICE_AVAILABLE", True)
    assert venant.resolve_backend("auto", cell_count=639, scheme="second") == "cpu"
    assert venant.resolve_backend("auto", cell_count=640, scheme="second") == "cuda"
    monkeypatch.setattr(core, "_CUDA_DEVICE_AVAILABLE", orig_cuda)
    monkeypatch.setattr(core, "_METAL_DEVICE_AVAILABLE", orig_metal)

    with pytest.raises(ValueError, match="unknown backend"):
        venant.resolve_backend(cast(Any, "vulkan"), cell_count=100)
    with pytest.raises(ValueError, match="unknown scheme"):
        venant.resolve_backend("auto", cell_count=100, scheme=cast(Any, "third"))
    with pytest.raises(ValueError, match="non-negative"):
        venant.resolve_backend("auto", cell_count=-1)

    small = venant.Network()
    small.add_reach("r", dx=25.0, bed=0.0, width=10.0, manning=0.03, initial_stage=2.0, cells=40)
    small.add_pulse_boundary("r", "left", "discharge", base=15.0)
    small.add_pulse_boundary("r", "right", "stage", base=2.0)
    small.add_gauge("mid", "r", 500.0)

    small_res = small.solve(duration=120.0, sample_interval=60.0)
    assert small_res.device.startswith("CPU FP64")

    small_ens = venant.sweep_ensemble(
        small,
        {"manning_scale": [0.9, 1.1]},
        duration=120.0,
        sample_interval=60.0,
    )
    assert small_ens.device.startswith("CPU FP64")

    large = venant.Network()
    large.add_reach("r", dx=10.0, bed=0.0, width=10.0, manning=0.03, initial_stage=2.0, cells=700)
    large.add_pulse_boundary("r", "left", "discharge", base=15.0)
    large.add_pulse_boundary("r", "right", "stage", base=2.0)
    large.add_gauge("mid", "r", 3500.0)

    auto_large = large.solve(duration=60.0, sample_interval=30.0)
    cpu_large = large.solve(duration=60.0, sample_interval=30.0, backend="cpu")
    assert float(np.max(np.abs(auto_large.stage - cpu_large.stage))) < 1e-3

    # Verify CUDA/Metal vs headless fallback matches actual device availability.
    has_gpu = orig_cuda
    if not has_gpu:
        try:
            large.solve(duration=60.0, sample_interval=30.0, backend="metal")
            has_gpu = True
        except RuntimeError as exc:
            if "no Metal device available" in str(exc) or "Metal backend is unavailable" in str(exc):
                has_gpu = False
            else:
                raise

    if has_gpu:
        assert not auto_large.device.startswith("CPU")
        scaled_ens = venant.sweep_ensemble(
            small,
            {"manning_scale": np.linspace(0.9, 1.1, 20)},
            duration=60.0,
            sample_interval=30.0,
        )
        assert not scaled_ens.device.startswith("CPU")
    else:
        assert auto_large.device.startswith("CPU FP64")
        assert core._metal_available() is False


@pytest.mark.parametrize(
    "backend",
    [
        pytest.param("metal", marks=pytest.mark.metal),
        pytest.param("cuda", marks=pytest.mark.cuda),
        pytest.param("cuda-fp64", marks=pytest.mark.cuda),
    ],
)
@pytest.mark.parametrize("scheme", ["first", "second"])
def test_device_vjp_series_and_lateral(backend: venant.Backend, scheme: venant.Scheme) -> None:
    n = venant.Network()
    x = np.arange(10)
    n.add_reach(
        "r",
        dx=25,
        bed=0.03 * x,
        width=10.0,
        manning=0.03,
        initial_stage=3.0 + 0.01 * x,
        initial_discharge=12.0,
        storage_depth=2.0,
        storage_slope=0.25,
    )
    n.add_series_boundary("r", "left", "discharge", times=[0, 70], values=[12, 18])
    n.add_pulse_boundary("r", "right", "stage", base=3.1)
    n.add_lateral_series("r", times=[0, 15, 70], values=[1, 3, 2])
    n.add_gauge("g", "r", 84)
    options = dict(duration=70, sample_interval=35, scheme=scheme, cotangent_stage=np.ones((3, 1)))
    ref = n.vjp(backend="cpu", **options)
    try:
        computed = n.vjp(backend=backend, **options)
    except RuntimeError as exc:
        if "unavailable" in str(exc) or "no Metal device" in str(exc) or "no CUDA device" in str(exc):
            cast(Any, pytest.skip)(str(exc))
        raise
    np.testing.assert_allclose(computed.forward.stage, ref.forward.stage, atol=2e-5)
    np.testing.assert_allclose(computed.d_boundary_samples, ref.d_boundary_samples, atol=3e-4, rtol=0.01)
    assert np.isfinite(computed.d_bed).all()


def test_alternating_cpu_tile_counts() -> None:
    x = np.arange(4127)
    net = venant.Network()
    net.add_reach("r", dx=30, bed=0.04 * np.sin(x * 0.13), width=11, initial_stage=2 + 0.02 * np.cos(x * 0.15))
    net.add_wall("r", "left")
    net.add_wall("r", "right")
    case = net.to_case()
    ref = venant.solve(case, duration=24, sample_interval=12, backend="cpu", scheme="second", cpu_threads=1)
    for idx, n in enumerate((2, 4, 2, 5, 3)):
        if idx == 2:
            time.sleep(0.015)
        out = venant.solve(case, duration=24, sample_interval=12, backend="cpu", scheme="second", cpu_threads=n)
        np.testing.assert_array_equal(out.final_area, ref.final_area)
        np.testing.assert_array_equal(out.final_discharge, ref.final_discharge)


def _fork_child_solve(conn: Any) -> None:
    x = np.arange(4127)
    net = venant.Network()
    net.add_reach("r", dx=30, bed=0.04 * np.sin(x * 0.13), width=11, initial_stage=2 + 0.02 * np.cos(x * 0.15))
    net.add_wall("r", "left")
    net.add_wall("r", "right")
    out = venant.solve(net.to_case(), duration=12, sample_interval=12, backend="cpu", scheme="second", cpu_threads=4)
    conn.send(float(np.sum(out.final_area)))
    conn.close()


def test_linux_fork_after_multitile_cpu_solve() -> None:
    if not sys.platform.startswith("linux"):
        pytest.skip("fork-after-threads WorkerPool check targets Linux")
    x = np.arange(4127)
    net = venant.Network()
    net.add_reach("r", dx=30, bed=0.04 * np.sin(x * 0.13), width=11, initial_stage=2 + 0.02 * np.cos(x * 0.15))
    net.add_wall("r", "left")
    net.add_wall("r", "right")
    parent_out = venant.solve(
        net.to_case(), duration=12, sample_interval=12, backend="cpu", scheme="second", cpu_threads=4
    )
    ctx = multiprocessing.get_context("fork")
    recv_conn, send_conn = ctx.Pipe(duplex=False)
    proc = ctx.Process(target=_fork_child_solve, args=(send_conn,))
    proc.start()
    send_conn.close()
    proc.join(timeout=15.0)
    if proc.is_alive():
        proc.kill()
        proc.join()
        pytest.fail("forked child deadlocked in CPU WorkerPool")
    assert proc.exitcode == 0
    assert recv_conn.recv() == pytest.approx(float(np.sum(parent_out.final_area)))
    recv_conn.close()


@pytest.mark.parametrize(
    "backend",
    [
        "cpu",
        pytest.param("metal", marks=pytest.mark.metal),
        pytest.param("cuda", marks=pytest.mark.cuda),
        pytest.param("cuda-fp64", marks=pytest.mark.cuda),
    ],
)
def test_stationary_second_order_courant_limit(backend: venant.Backend) -> None:
    net = venant.Network()
    net.add_reach("r", dx=20, cells=33, bed=0, width=5, initial_stage=2)
    net.add_wall("r", "left")
    net.add_wall("r", "right")
    for requested in (0.25, 0.45, 0.5):
        try:
            out = net.solve(duration=100, sample_interval=100, cfl=requested, scheme="second", backend=backend)
        except RuntimeError as exc:
            if "unavailable" in str(exc) or "no Metal device" in str(exc) or "no CUDA device" in str(exc):
                pytest.skip(str(exc))
            raise
        assert out.steps == np.ceil(100 * np.sqrt(2 * venant.GRAVITY) / (20 * min(requested, 0.45)))
        np.testing.assert_array_equal(out.final_area, 10)

    mixed = venant.Network()
    for name, dx in (("a", 20), ("b", 40)):
        mixed.add_reach(name, dx=dx, cells=8, bed=0, width=5, initial_stage=2)
    mixed.add_link("a", "b")
    mixed.add_wall("a", "left")
    mixed.add_wall("b", "right")
    out = mixed.solve(duration=100, sample_interval=100, scheme="second", backend=backend)
    assert out.steps == np.ceil(100 * np.sqrt(2 * venant.GRAVITY) / (20 * 0.40))
