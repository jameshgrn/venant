"""Second-order reconstruction of reach-end cells.

A cell with a port on one side (junction, boundary or structure) and a cell on the other has only a one-sided
difference, which no limiter can check. Across a change of section that difference is not a gradient: extrapolated
to the port face, area and velocity each moved the wrong way and their product, the face discharge, came out far
off. A one-cell reach of 607 m behind a 223 m channel held its stage 100 mm high, and a normal-depth outlet behind a
width change of 3% held it 74 mm low. Such a cell now takes the limited slopes of its only neighbour, computed from
that neighbour's two sides as an interior cell computes them.

Each case is compared with the same network whose end reach, or every cell, is split into eight cells with the
parent's geometry, which is the right reference for reaches defined with one section each.
"""

from __future__ import annotations

import numpy as np
import pytest

import venant
from venant._core import _metal_available

Q0 = 2000.0
STAGE = 0.5
SIDE = 2.5
MANNING = 0.028


def _area(width: float, depth: float) -> float:
    return (width + SIDE * depth) * depth


def _normal_slope(width: float, bed: float) -> float:
    """Friction slope that holds STAGE at Q0 in a trapezoid of this width and bed."""
    depth = STAGE - bed
    radius = _area(width, depth) / (width + 2.0 * depth * np.sqrt(1.0 + SIDE**2))
    return float((Q0 * MANNING / (_area(width, depth) * radius ** (2.0 / 3.0))) ** 2)


def _equal_area_bed(narrow: float, wide: float, narrow_bed: float) -> float:
    """Bed of the wide section whose area at STAGE equals the narrow section's on narrow_bed."""
    target = _area(narrow, STAGE - narrow_bed)
    depth = (-wide + np.sqrt(wide**2 + 4.0 * SIDE * target)) / (2.0 * SIDE)
    return float(STAGE - depth)


def _end_reach(
    cells_b: int, port: str, *, width_a: float, width_b: float, bed_a: float, bed_b: float
) -> tuple[venant.Network, int]:
    """Reach A (seven 345 m cells) -> serial link -> reach B (295 m in cells_b cells) -> port, steady Q0.

    Returns the network and the number of gauges in A (one per cell, then one per cell of B).
    """
    net = venant.Network()

    def reach(name: str, count: int, dx: float, bed: float, width: float, discharge: float) -> None:
        net.add_reach(
            name,
            dx=dx,
            bed=np.full(count, bed),
            width=width,
            side_slope=SIDE,
            manning=MANNING,
            initial_stage=np.full(count, STAGE),
            initial_discharge=discharge,
        )

    reach("A", 7, 345.0, bed_a, width_a, Q0)
    reach("B", cells_b, 295.0 / cells_b, bed_b, width_b, Q0)
    net.add_link("A", "B")
    net.add_series_boundary("A", "left", "discharge", times=[0.0, 1.0e7], values=[Q0, Q0])
    if port == "junction":
        reach("C", 2, 224.3, -8.58, 491.5, Q0)
        reach("D", 2, 175.2, -8.57, 661.1, 0.0)
        net.add_junction("B", "right", "C", "left", "D", "right")
        net.add_wall("D", "left")
        net.add_series_boundary("C", "right", "stage", times=[0.0, 1.0e7], values=[STAGE, STAGE])
    elif port == "stage":
        net.add_series_boundary("B", "right", "stage", times=[0.0, 1.0e7], values=[STAGE, STAGE])
    else:
        net.add_normal_boundary("B", "right", _normal_slope(width_b, bed_b))
    net.add_reach_gauges("A")
    net.add_reach_gauges("B")
    return net, 7


def _steady_end_reach(
    cells_b: int, port: str, *, width_a: float, width_b: float, bed_a: float, bed_b: float, hours: float
) -> tuple[float, float, float]:
    """Stage in A's cell beside the link, mean stage in B, and mean discharge stored in B, at steady state."""
    net, n_a = _end_reach(cells_b, port, width_a=width_a, width_b=width_b, bed_a=bed_a, bed_b=bed_b)
    res = net.solve(duration=hours * 3600.0, sample_interval=3600.0, backend="cpu", scheme="second")
    stage = np.asarray(res.stage)[-1]
    discharge = np.asarray(res.discharge)[-1]
    return float(stage[n_a - 1]), float(np.mean(stage[n_a:])), float(np.mean(discharge[n_a:]))


@pytest.mark.parametrize("port", ["junction", "stage"])
def test_one_cell_reach_behind_a_change_of_section_matches_eight_cells(port: str) -> None:
    """A 295 m reach of 607 m width behind a 223 m channel, as one cell and as eight cells (2.7:1 expansion)."""
    one = _steady_end_reach(1, port, width_a=223.4, width_b=607.1, bed_a=-8.62, bed_b=-8.57, hours=12.0)
    eight = _steady_end_reach(8, port, width_a=223.4, width_b=607.1, bed_a=-8.62, bed_b=-8.57, hours=12.0)
    stage_error_b = abs(one[1] - eight[1])
    stage_error_a = abs(one[0] - eight[0])
    stored_discharge_error = abs(one[2] - Q0)
    assert stage_error_b < 1.0e-3
    assert stage_error_a < 1.0e-3
    assert stored_discharge_error < 10.0


@pytest.mark.parametrize(
    ("layout", "port"),
    [
        ("width 3%", "normal"),
        ("equal area", "normal"),
        ("equal area", "stage"),
        ("bed step 1 m", "normal"),
    ],
)
def test_small_change_of_section_reaches_no_port_face(layout: str, port: str) -> None:
    """Changes of section that a contrast threshold would miss, with the port's state fixed when the answer is right.

    A normal-depth port takes the face width and bed directly, so it answers at first order: 3% narrower upstream
    held its stage 74 mm low. The equal-area pair has a narrow deep section beside a wide shallow one (widths 500
    and 600 m), the same area at the held stage. The normal slope gives STAGE at Q0 for B's own section.
    """
    deep = -8.6
    if layout == "width 3%":
        width_a, width_b, bed_a, bed_b = 0.97 * 607.1, 607.1, deep, deep
    elif layout == "equal area":
        width_a, width_b, bed_a, bed_b = 500.0, 600.0, deep, _equal_area_bed(500.0, 600.0, deep)
    else:
        width_a, width_b, bed_a, bed_b = 607.1, 607.1, deep, deep + 1.0
    one = _steady_end_reach(1, port, width_a=width_a, width_b=width_b, bed_a=bed_a, bed_b=bed_b, hours=48.0)
    eight = _steady_end_reach(8, port, width_a=width_a, width_b=width_b, bed_a=bed_a, bed_b=bed_b, hours=48.0)
    stage_error_b = abs(one[1] - eight[1])
    stage_error_a = abs(one[0] - eight[0])
    assert stage_error_b < 2.0e-3
    assert stage_error_a < 2.0e-3


def _one_reach_with_a_wide_end_cell(split: int, wide_first: bool) -> np.ndarray:
    """One reach of eight 345 m cells, 223.4 m wide except one end cell of 607.1 m; steady Q0, stage held."""
    widths = np.array([223.4] * 7 + [607.1])
    if wide_first:
        widths = widths[::-1]
    count = 8 * split
    net = venant.Network()
    net.add_reach(
        "r",
        dx=345.0 / split,
        bed=np.full(count, -8.6),
        width=np.repeat(widths, split),
        side_slope=SIDE,
        manning=MANNING,
        initial_stage=np.full(count, STAGE),
        initial_discharge=Q0,
    )
    net.add_series_boundary("r", "left", "discharge", times=[0.0, 1.0e7], values=[Q0, Q0])
    net.add_series_boundary("r", "right", "stage", times=[0.0, 1.0e7], values=[STAGE, STAGE])
    for j in range(8):
        net.add_gauge(f"c{j}", "r", 345.0 * (j + 0.5))
    res = net.solve(duration=12 * 3600.0, sample_interval=3600.0, backend="cpu", scheme="second")
    return np.asarray(res.stage)[-1]


@pytest.mark.parametrize("wide_first", [False, True])
def test_wide_end_cell_inside_one_reach_matches_eight_cells(wide_first: bool) -> None:
    """The same defect without a link: the end cell's only neighbour, in its own reach, differs in width."""
    one = _one_reach_with_a_wide_end_cell(1, wide_first)
    eight = _one_reach_with_a_wide_end_cell(8, wide_first)
    worst_stage_error = float(np.max(np.abs(one - eight)))
    assert worst_stage_error < 2.0e-3


def _tidal_dead_end(split: int) -> tuple[np.ndarray, np.ndarray]:
    """A (7 x 345 m, 223.4 m wide) -> link -> B (295 m, 607.1 m wide) -> wall, tide on A. Stage in B, Q at the link."""
    net = venant.Network()
    net.add_reach(
        "A",
        dx=345.0 / split,
        bed=np.full(7 * split, -8.62),
        width=223.4,
        side_slope=SIDE,
        manning=MANNING,
        initial_stage=np.full(7 * split, STAGE),
        initial_discharge=0.0,
    )
    net.add_reach(
        "B",
        dx=295.0 / split,
        bed=np.full(split, -8.57),
        width=607.1,
        side_slope=SIDE,
        manning=MANNING,
        initial_stage=np.full(split, STAGE),
        initial_discharge=0.0,
    )
    net.add_link("A", "B")
    times = np.arange(0.0, 26 * 3600.0, 600.0)
    net.add_series_boundary("A", "left", "stage", times=times, values=STAGE + 0.5 * np.sin(2 * np.pi * times / 44712.0))
    net.add_wall("B", "right")
    net.add_gauge("link", "A", 7 * 345.0 - 1.0)
    net.add_gauge("dead_end", "B", 147.5)
    res = net.solve(duration=24 * 3600.0, sample_interval=900.0, backend="cpu", scheme="second")
    return np.asarray(res.stage)[:, 1], np.asarray(res.discharge)[:, 0]


def test_tidal_dead_end_behind_a_change_of_section_matches_eight_cells() -> None:
    """The case that rules out keeping the one-sided slope wherever the far side trends the same way.

    Storage makes the velocity fall cell by cell toward the dead end, so the channel's own velocity slope is about
    0.4 of the jump at the link. Keeping 87% of the one-sided slope there left 305 mm and 153 m^3/s rms, as bad as
    the unlimited slope (284 mm, 151 m^3/s), against a peak discharge of 29 m^3/s at the link.
    """
    stage_one, discharge_one = _tidal_dead_end(1)
    stage_eight, discharge_eight = _tidal_dead_end(8)
    dead_end_stage_error = float(np.max(np.abs(stage_one - stage_eight)))
    link_discharge_rms_error = float(np.sqrt(np.mean((discharge_one - discharge_eight) ** 2)))
    assert dead_end_stage_error < 0.03
    assert link_discharge_rms_error < 15.0


def _tapered_reach(dx: float) -> tuple[np.ndarray, np.ndarray]:
    """19.2 km reach widening from 150 to 300 m, bed slope 1e-4, flood pulse in, tidal stage out; 12 h."""
    length = 19200.0
    count = int(round(length / dx))
    x = (np.arange(count) + 0.5) * dx
    bed = 1e-4 * (length - x)
    net = venant.Network()
    net.add_reach(
        "r",
        dx=dx,
        bed=bed,
        width=150.0 + 150.0 * x / length,
        side_slope=2.0,
        manning=0.03,
        initial_stage=bed + 4.0,
        initial_discharge=300.0,
    )
    net.add_series_boundary(
        "r",
        "left",
        "discharge",
        times=[0.0, 3 * 3600.0, 9 * 3600.0, 15 * 3600.0, 1.0e6],
        values=[300.0, 300.0, 1200.0, 300.0, 300.0],
    )
    times = np.arange(0.0, 14 * 3600.0, 600.0)
    net.add_series_boundary("r", "right", "stage", times=times, values=4.0 + 0.5 * np.sin(2 * np.pi * times / 44712.0))
    net.add_gauge("inlet", "r", 250.0)
    net.add_gauge("outlet", "r", length - 250.0)
    res = net.solve(duration=12 * 3600.0, sample_interval=900.0, backend="cpu", scheme="second")
    return np.asarray(res.stage), np.asarray(res.discharge)


def test_tapered_reach_keeps_second_order_at_its_ends() -> None:
    """Guard: reach-end cells of a smooth reach must keep a second-order slope.

    At dx = 400 m against dx = 50 m (after 4 h of spin-up) the end gauges are off by about 1.3 m^3/s and 0.3 mm.
    Zero slopes at the end cells put them off by 46 to 50 m^3/s and 4.1 mm: a first-order end cell on a sloped bed
    loses half a cell of bed gravity and stores 4 to 5% less discharge.
    """
    coarse_stage, coarse_discharge = _tapered_reach(400.0)
    fine_stage, fine_discharge = _tapered_reach(50.0)
    spin_up = 16
    end_stage_error = float(np.max(np.abs(coarse_stage - fine_stage)[spin_up:]))
    end_discharge_error = float(np.max(np.abs(coarse_discharge - fine_discharge)[spin_up:]))
    assert end_stage_error < 1.0e-3
    assert end_discharge_error < 5.0


@pytest.mark.parametrize("scheme", ["first", "second"])
def test_still_water_stays_still_at_a_reach_end_behind_a_change_of_section(scheme: venant.Scheme) -> None:
    """Lake at rest across a link into a one-cell reach 2.7 times wider, on a stepped and sloped bed."""
    net = venant.Network()
    net.add_reach(
        "A",
        dx=345.0,
        bed=-8.4 - 0.03 * np.arange(7),
        width=223.4,
        side_slope=SIDE,
        manning=MANNING,
        initial_stage=np.full(7, STAGE),
    )
    net.add_reach("B", dx=295.0, bed=[-9.5], width=607.1, side_slope=SIDE, manning=MANNING, initial_stage=[STAGE])
    net.add_link("A", "B")
    net.add_wall("A", "left")
    net.add_wall("B", "right")
    net.add_reach_gauges("A")
    net.add_reach_gauges("B")
    res = net.solve(duration=6 * 3600.0, sample_interval=3600.0, backend="cpu", scheme=scheme)
    stage_drift = float(np.max(np.abs(np.asarray(res.stage) - STAGE)))
    discharge = float(np.max(np.abs(np.asarray(res.discharge))))
    assert stage_drift < 1.0e-11
    assert discharge < 1.0e-9


def _far_cell_network(orientation: str) -> venant.Network:
    """Reach A of seven cells with curved width, side slope and bed (so no limiter sits on its kink) and a one-cell
    reach B of 607 m width, joined by a link. "down": inflow -> A -> B -> varying held stage, so B's port is on its
    right. "up": inflow -> B -> A -> held stage, so B's port is on its left. Either way both end cells of the network
    are reach ends with a far cell."""
    net = venant.Network()
    i = np.arange(7)
    if orientation == "down":
        bed, stage, b_bed, b_stage = -8.40 - 0.03 * i - 0.001 * i**2, 0.5 + 0.004 * i, -8.65, 0.5
    else:
        bed = -8.65 - 0.03 * (i + 1) - 0.001 * (i + 1) ** 2
        stage, b_bed, b_stage = 0.53 - 0.004 * (i + 1), -8.62, 0.53
    net.add_reach(
        "A",
        dx=345.0,
        bed=bed,
        width=223.4 * (1 + 0.02 * i + 0.002 * i**2),
        side_slope=2.5 + 0.01 * i + 0.001 * i**2,
        manning=MANNING,
        initial_stage=stage,
        initial_discharge=1500.0,
    )
    net.add_reach(
        "B",
        dx=295.0,
        bed=[b_bed],
        width=607.1,
        side_slope=SIDE,
        manning=MANNING,
        initial_stage=[b_stage],
        initial_discharge=1500.0,
    )
    flow_times, flow = [0.0, 1800.0, 3600.0, 1.0e6], [1500.0, 2200.0, 1800.0, 1800.0]
    stage_times, stage_values = [0.0, 1200.0, 2400.0, 3600.0, 1.0e6], [0.5, 0.65, 0.45, 0.55, 0.55]
    upstream, downstream = ("A", "B") if orientation == "down" else ("B", "A")
    net.add_link(upstream, downstream)
    net.add_series_boundary(upstream, "left", "discharge", times=flow_times, values=flow)
    net.add_series_boundary(downstream, "right", "stage", times=stage_times, values=stage_values)
    net.add_gauge("b", "B", 147.5)
    return net


@pytest.mark.parametrize("orientation", ["down", "up"])
@pytest.mark.parametrize("backend", ["cpu", pytest.param("metal", marks=pytest.mark.metal)])
def test_gradient_through_an_end_cell_reaches_its_far_cell(backend: venant.Backend, orientation: str) -> None:
    """d(objective)/d(bed, width) at every cell includes the paths through each end cell's slopes to its far cell.

    The CPU adjoint is checked against central differences at a fixed time step; the device adjoint against the CPU
    adjoint, relative to the largest gradient (single precision). "down" and "up" put B's far cell on either side
    of it, so both directions of the device adjoint's path to a far cell are used; dropping either moves the device
    gradients by 1.4% to 180% of the largest.
    """
    if backend == "metal" and not _metal_available():
        pytest.skip("Metal backend unavailable")
    net = _far_cell_network(orientation)
    weights = np.array([[1.0], [0.4], [-0.3], [1.1], [0.7], [-0.5], [0.9]])
    cpu = net.vjp(
        duration=3600.0,
        sample_interval=600.0,
        backend="cpu",
        scheme="second",
        max_step=6.0,
        cotangent_stage=weights,
        cotangent_discharge=1e-3 * weights,
    )
    if backend == "cpu":
        case = net.to_case()
        for field, step in (("bed", 1e-5), ("width", 1e-4)):
            original = case.cells[field].copy()
            central = np.empty(len(original))
            for cell in range(len(original)):
                losses = []
                for sign in (1.0, -1.0):
                    case.cells[field] = original
                    case.cells[field][cell] = original[cell] + sign * step
                    raw = venant.solve(
                        case, duration=3600.0, sample_interval=600.0, backend="cpu", scheme="second", max_step=6.0
                    )
                    out = net._interpolate_result(case, raw)
                    losses.append(float(np.sum(out.stage * weights) + np.sum(out.discharge * 1e-3 * weights)))
                central[cell] = (losses[0] - losses[1]) / (2.0 * step)
            case.cells[field] = original
            adjoint = np.asarray(getattr(cpu, "d_" + field))
            relative_error = float(np.max(np.abs(adjoint - central)) / np.max(np.abs(central)))
            assert relative_error < 1e-5, field
    else:
        device = net.vjp(
            duration=3600.0,
            sample_interval=600.0,
            backend=backend,
            scheme="second",
            max_step=6.0,
            cotangent_stage=weights,
            cotangent_discharge=1e-3 * weights,
        )
        for field in ("bed", "width"):
            reference = np.asarray(getattr(cpu, "d_" + field))
            relative_error = float(
                np.max(np.abs(np.asarray(getattr(device, "d_" + field)) - reference)) / np.max(np.abs(reference))
            )
            assert relative_error < 5e-3, field


def _two_reach_ring() -> venant.Network:
    """Two one-cell reaches joined into a ring by two serial links, so each cell is the other's neighbour on both
    sides and the cell two along from either is itself."""
    net = venant.Network()
    net.add_reach(
        "A",
        dx=300.0,
        bed=[-6.0],
        width=220.0,
        side_slope=2.5,
        manning=MANNING,
        initial_stage=[0.60],
        initial_discharge=300.0,
    )
    net.add_reach(
        "B",
        dx=260.0,
        bed=[-6.4],
        width=310.0,
        side_slope=2.2,
        manning=MANNING,
        initial_stage=[0.35],
        initial_discharge=300.0,
    )
    net.add_link("A", "B")
    net.add_link("B", "A")
    net.add_gauge("a", "A", 150.0)
    net.add_gauge("b", "B", 130.0)
    return net


@pytest.mark.metal
def test_device_adjoint_on_a_ring_of_two_cells_matches_the_cpu() -> None:
    """The device adjoint adds each cell's reconstruction once on a ring of two cells.

    Counting the cell two along from a cell, which there is the cell itself, as a reach end's far cell added its own
    stencil twice more and left the device gradient 0.1% of the largest gradient away from the CPU adjoint; correct,
    the two agree to single-precision roundoff (1e-6).
    """
    if not _metal_available():
        pytest.skip("Metal backend unavailable")
    net = _two_reach_ring()
    weights = np.random.default_rng(3).normal(size=(7, 2))
    cpu = net.vjp(
        duration=1800.0,
        sample_interval=300.0,
        backend="cpu",
        scheme="second",
        max_step=3.0,
        cotangent_stage=weights,
        cotangent_discharge=1e-3 * weights,
    )
    device = net.vjp(
        duration=1800.0,
        sample_interval=300.0,
        backend="metal",
        scheme="second",
        max_step=3.0,
        cotangent_stage=weights,
        cotangent_discharge=1e-3 * weights,
    )
    for field in ("bed", "width"):
        reference = np.asarray(getattr(cpu, "d_" + field))
        relative_error = float(
            np.max(np.abs(np.asarray(getattr(device, "d_" + field)) - reference)) / np.max(np.abs(reference))
        )
        assert relative_error < 1e-4, field


MIRROR_DX = np.array([210.0, 340.0, 180.0, 400.0, 260.0, 310.0, 150.0, 380.0, 230.0])


def _mirror_reach(mirrored: bool) -> venant.Network:
    """One reach of nine cells with uneven spacing and curved bed, width and side slope between two held stages, or
    the same reach stored in reverse with the two boundaries swapped."""
    index = np.arange(MIRROR_DX.size)
    bed = -6.0 - 0.05 * index - 0.004 * index**2 + 0.15 * np.sin(1.3 * index)
    width = 180.0 * (1 + 0.06 * index + 0.01 * index**2) * (1 + 0.2 * np.cos(0.9 * index))
    side = 2.0 + 0.05 * index + 0.1 * np.sin(0.7 * index)
    stage = 0.80 - 0.02 * index
    order = slice(None, None, -1) if mirrored else slice(None)
    dx = MIRROR_DX[order]
    net = venant.Network()
    net.add_reach(
        "R",
        dx=dx,
        bed=bed[order],
        width=width[order],
        side_slope=side[order],
        manning=0.03,
        initial_stage=stage[order],
        initial_discharge=0.0,
    )
    times = [0.0, 900.0, 1800.0, 2700.0, 3600.0, 1.0e6]
    upstream, downstream = [0.80, 1.10, 0.90, 1.20, 1.00, 1.00], [0.62, 0.50, 0.75, 0.55, 0.60, 0.60]
    left, right = (downstream, upstream) if mirrored else (upstream, downstream)
    net.add_series_boundary("R", "left", "stage", times=times, values=left)
    net.add_series_boundary("R", "right", "stage", times=times, values=right)
    for k, x in enumerate(np.cumsum(dx) - 0.5 * dx):
        net.add_gauge(f"g{k}", "R", float(x))
    return net


@pytest.mark.parametrize(
    ("backend", "stage_tolerance", "discharge_tolerance"),
    [("cpu", 1e-12, 1e-8), pytest.param("metal", 1e-5, 2e-2, marks=pytest.mark.metal)],
)
def test_mirror_image_reach_gives_the_mirrored_solution(
    backend: venant.Backend, stage_tolerance: float, discharge_tolerance: float
) -> None:
    """A reach and its mirror image agree at roundoff, so the left and right reach-end branches compute the same.

    Both end cells are reach ends with a far cell; storing the reach in reverse moves each end to the other branch.
    Uneven spacing makes a swapped spacing pair in one branch visible (4 mm and 8 m^3/s); flows reach 3,400 m^3/s.
    Tolerances are double-precision roundoff on `cpu` and single-precision roundoff on `metal`.
    """
    if backend == "metal" and not _metal_available():
        pytest.skip("Metal backend unavailable")
    plain = _mirror_reach(False).solve(duration=3600.0, sample_interval=300.0, backend=backend, scheme="second")
    mirror = _mirror_reach(True).solve(duration=3600.0, sample_interval=300.0, backend=backend, scheme="second")
    stage_asymmetry = float(np.max(np.abs(np.asarray(plain.stage) - np.asarray(mirror.stage)[:, ::-1])))
    discharge_asymmetry = float(np.max(np.abs(np.asarray(plain.discharge) + np.asarray(mirror.discharge)[:, ::-1])))
    assert stage_asymmetry < stage_tolerance
    assert discharge_asymmetry < discharge_tolerance


def _end_reach_stored_first() -> venant.Network:
    """The one-cell end reach comes first in memory, so its only neighbour sits seven cells away."""
    net = venant.Network()
    net.add_reach(
        "B",
        dx=295.0,
        bed=[-8.57],
        width=607.1,
        side_slope=SIDE,
        manning=MANNING,
        initial_stage=[STAGE],
        initial_discharge=Q0,
    )
    net.add_reach(
        "A",
        dx=345.0,
        bed=np.full(7, -8.62),
        width=223.4,
        side_slope=SIDE,
        manning=MANNING,
        initial_stage=np.full(7, STAGE),
        initial_discharge=Q0,
    )
    net.add_link("A", "B")
    net.add_series_boundary("A", "left", "discharge", times=[0.0, 1.0e6], values=[Q0, Q0])
    net.add_series_boundary("B", "right", "stage", times=[0.0, 1.0e6], values=[STAGE, STAGE])
    net.add_reach_gauges("A")
    net.add_reach_gauges("B")
    return net


def _wavy_reach() -> venant.Network:
    net = venant.Network()
    x = np.arange(12)
    net.add_reach(
        "C",
        dx=300.0,
        bed=-6.0 - 0.02 * x,
        width=400.0 + 30.0 * np.sin(x),
        side_slope=2.0,
        manning=0.03,
        initial_stage=np.full(12, STAGE),
        initial_discharge=900.0,
    )
    net.add_series_boundary("C", "left", "discharge", times=[0.0, 1.0e6], values=[900.0, 900.0])
    net.add_series_boundary("C", "right", "stage", times=[0.0, 1.0e6], values=[STAGE, STAGE])
    net.add_reach_gauges("C")
    return net


@pytest.mark.parametrize(
    ("backend", "cpu_threads"),
    [("cpu", 1), ("cpu", 4), pytest.param("metal", 0, marks=pytest.mark.metal)],
)
def test_ensemble_members_reconstruct_from_their_own_cells(backend: venant.Backend, cpu_threads: int) -> None:
    """An end cell's far cell, two cells along its links, never lies in another member of a packed ensemble."""
    if backend == "metal" and not _metal_available():
        pytest.skip("Metal backend unavailable")
    networks = [_end_reach_stored_first(), _wavy_reach()]
    ens = venant.solve_ensemble(
        networks,
        duration=3600.0,
        sample_interval=600.0,
        max_step=5.0,
        backend=backend,
        scheme="second",
        cpu_threads=cpu_threads,
    )
    for member, net in enumerate(networks):
        solo = net.solve(
            duration=3600.0,
            sample_interval=600.0,
            max_step=5.0,
            backend=backend,
            scheme="second",
            cpu_threads=cpu_threads,
        )
        np.testing.assert_array_equal(ens.results[member].stage, solo.stage)
        np.testing.assert_array_equal(ens.results[member].discharge, solo.discharge)
