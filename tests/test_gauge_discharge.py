"""What a gauge reports: the face mass flux at its position, from the state at the sample time.

A cell stores its area and a discharge that is the scheme's momentum variable. In steady flow the conserved quantity
is the mass flux through the faces, uniform along a reach, and the stored discharge differs from it by the face's
numerical dissipation (`Result.final_discharge` is that stored variable, the state a hot start resumes from). A gauge
reports its cell's stage and the face mass flux linear between the two faces of the cell that holds it, evaluated
from the state at the sample time as stage is. `Result.final_flux` is each cell's face-mean flux at the final state,
what a gauge at the cell centre reports, and `final_profile` uses it.

Every test here checks a reading against a truth that does not come from the scheme: steady continuity, a prescribed
inflow, a junction or structure that conserves mass, a mirror image, a continuous run, or central differences.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.optimize import brentq

import venant
from venant._core import _metal_available

BACKENDS = ["cpu", pytest.param("cpu-fp32"), pytest.param("metal", marks=pytest.mark.metal)]


def _skip_without(backend: str) -> None:
    if backend == "metal" and not _metal_available():
        pytest.skip("Metal backend unavailable")


def _normal_depth(discharge: float, width: float, manning: float, slope: float) -> float:
    def excess(depth: float) -> float:
        area = width * depth
        return area * (area / (width + 2.0 * depth)) ** (2.0 / 3.0) * np.sqrt(slope) / manning - discharge

    return float(brentq(excess, 1e-4, 50.0))


def _uniform_flow_reach(
    *, discharge: float, width: float, manning: float, slope: float, dx: float, length: float, bed_noise_m: float = 0.0
) -> venant.Network:
    """One rectangular reach started at Manning normal depth, with steady inflow and a normal-depth outlet."""
    cells = int(round(length / dx))
    x = (np.arange(cells) + 0.5) * dx
    bed = slope * (length - x)
    if bed_noise_m > 0.0:
        bed = bed + np.random.default_rng(1).normal(0.0, bed_noise_m, cells)
    net = venant.Network()
    net.add_reach(
        "main",
        dx=dx,
        bed=bed,
        width=width,
        side_slope=0.0,
        manning=manning,
        initial_stage=bed + _normal_depth(discharge, width, manning, slope),
        initial_discharge=discharge,
    )
    net.add_pulse_boundary("main", "left", "discharge", base=discharge)
    net.add_normal_boundary("main", "right", slope=slope)
    return net


@pytest.mark.parametrize("scheme", ["first", "second"])
def test_steady_uniform_flow_reports_the_inflow_at_a_gauge(scheme: venant.Scheme) -> None:
    """In steady flow the discharge through every cross-section equals the inflow, whatever the order of accuracy.

    Plane bed at 1e-3, 10 m wide, n = 0.035, 5 m^3/s, dx = 100 m. The face flux is 5.000 everywhere. Before gauges
    read the face flux, first order reported the stored discharge, 3.77 m^3/s (4.87 at dx = 10 m, 2.78 at dx = 200 m).
    The depth is still 16% below normal in first order; `test_known_defects.py` pins that.
    """
    net = _uniform_flow_reach(discharge=5.0, width=10.0, manning=0.035, slope=1.0e-3, dx=100.0, length=4000.0)
    net.add_gauge("mid", "main", distance_m=2000.0)

    res = net.solve(duration=12 * 3600.0, sample_interval=1800.0, backend="cpu", scheme=scheme)

    assert res.volume_residual < 1.0e-9
    assert float(res.discharge[-1, 0]) == pytest.approx(5.0, rel=1e-6)


@pytest.mark.parametrize("bed_noise_m", [0.0, 0.05, 0.20])
def test_steady_flow_over_an_irregular_bed_reports_the_inflow_along_the_reach(bed_noise_m: float) -> None:
    """Steady continuity makes the reported discharge uniform along a reach, however irregular its bed.

    20 m wide, n = 0.03, mean slope 5e-4, 20 m^3/s, dx = 50 m, Gaussian bed noise, second order. Where the limiter
    leaves a bed step at a face, the stored discharge (`final_discharge`, the momentum variable) differs from the face
    flux: it spans 19.31-20.08 m^3/s at 5 cm of noise and 18.05-23.01 at 20 cm. Gauges at cell centres and at faces,
    `final_flux` and the profile all report the face flux, the inflow.
    """
    length = 10000.0
    net = _uniform_flow_reach(
        discharge=20.0, width=20.0, manning=0.03, slope=5.0e-4, dx=50.0, length=length, bed_noise_m=bed_noise_m
    )
    distances = np.linspace(500.0, length - 500.0, 37)
    for k, distance in enumerate(distances):
        net.add_gauge(f"g{k}", "main", distance_m=float(distance))

    res = net.solve(duration=24 * 3600.0, sample_interval=1800.0, backend="cpu", scheme="second")

    interior = slice(10, -10)
    gauge_error = float(np.max(np.abs(res.discharge[-1] / 20.0 - 1.0)))
    flux_error = float(np.max(np.abs(np.asarray(res.final_flux)[interior] / 20.0 - 1.0)))
    profile = res.final_profile(net)
    assert res.volume_residual < 1.0e-9
    assert gauge_error < 1e-6
    assert flux_error < 1e-6
    np.testing.assert_array_equal(profile.discharge_m3s, res.final_flux)


def _ring_of_two_cells() -> venant.Network:
    """Two one-cell reaches of one section joined into a ring, frictionless and in uniform flow: each face carries
    the circulating 300 m^3/s exactly and nothing changes."""
    net = venant.Network()
    for name, dx in (("A", 300.0), ("B", 260.0)):
        net.add_reach(
            name,
            dx=dx,
            bed=[-6.0],
            width=220.0,
            side_slope=2.5,
            manning=0.0,
            initial_stage=[0.6],
            initial_discharge=300.0,
        )
    net.add_link("A", "B")
    net.add_link("B", "A")
    for name, reach, distance in (("a0", "A", 0.0), ("a1", "A", 75.0), ("a2", "A", 150.0), ("a3", "A", 300.0)):
        net.add_gauge(name, reach, distance)
    net.add_gauge("b1", "B", 200.0)
    return net


@pytest.mark.parametrize("scheme", ["first", "second"])
def test_gauges_on_a_ring_of_two_cells_read_the_circulating_discharge(scheme: venant.Scheme) -> None:
    """On a ring of two cells each cell's left face is the other's right face; both read 300 m^3/s at every sample."""
    res = _ring_of_two_cells().solve(duration=3600.0, sample_interval=600.0, backend="cpu", scheme=scheme)
    np.testing.assert_allclose(res.discharge, 300.0, rtol=1e-13)


def _between_two_ports(dx: list[float], bed: list[float], width: list[float], discharge: float) -> venant.Network:
    """A reach of one or two cells between an inflow and a held stage, gauged at both ends, inside and at faces."""
    net = venant.Network()
    net.add_reach(
        "r",
        dx=dx,
        bed=bed,
        width=width,
        side_slope=1.5,
        manning=0.03,
        initial_stage=[3.0] * len(dx),
        initial_discharge=discharge,
    )
    net.add_pulse_boundary("r", "left", "discharge", base=discharge)
    net.add_pulse_boundary("r", "right", "stage", base=2.9)
    length = float(np.sum(dx))
    for k, distance in enumerate(np.linspace(0.0, length, 7)):
        net.add_gauge(f"g{k}", "r", float(distance))
    return net


@pytest.mark.parametrize("scheme", ["first", "second"])
@pytest.mark.parametrize(
    "cells",
    [
        pytest.param(([150.0, 230.0], [1.0, 0.85], [30.0, 42.0]), id="two_cells"),
        pytest.param(([180.0], [1.0], [30.0]), id="one_cell_with_two_port_faces"),
    ],
)
def test_gauges_between_two_ports_read_the_inflow(
    cells: tuple[list[float], list[float], list[float]], scheme: venant.Scheme
) -> None:
    """Steady flow through one or two cells between two ports carries the 40 m^3/s inflow through every face.

    The stored discharge is 38.2 and 38.4 m^3/s in the two cells (first order; 38.5 and 39.3 in second) and 37.9 in
    the single cell, whose two faces are both ports.
    """
    discharge = 40.0
    res = _between_two_ports(*cells, discharge=discharge).solve(
        duration=4 * 3600.0, sample_interval=1800.0, backend="cpu", scheme=scheme
    )
    np.testing.assert_allclose(res.discharge[-1], discharge, rtol=1e-12)
    assert float(np.max(np.abs(np.asarray(res.final_discharge) - discharge))) > 0.5


SERIES_TIMES = [0.0, 600.0, 1500.0, 2400.0, 3600.0]
SERIES_INFLOW = [20.0, 55.0, 80.0, 35.0, 30.0]
JUNCTION_DX = 120.0 + 10.0 * np.sin(np.arange(10))


def _sloping_reach(net: venant.Network, name: str, cells: int, top: float, discharge: float, width: float) -> float:
    x = np.arange(cells)
    bed = top - 0.02 * x - 0.001 * x**2
    net.add_reach(
        name,
        dx=JUNCTION_DX[:cells],
        bed=bed,
        width=width + 0.5 * x,
        side_slope=1.2,
        manning=0.03,
        initial_stage=bed + 2.5,
        initial_discharge=discharge,
    )
    return float(np.sum(JUNCTION_DX[:cells]))


def _junction_network() -> venant.Network:
    """A series inflow onto reach a, which joins b at a junction into c. The initial discharge (12 m^3/s) differs
    from the inflow at t = 0 (20 m^3/s), so a gauge reading the stored discharge cannot pass."""
    net = venant.Network()
    length_a = _sloping_reach(net, "a", 8, 3.0, 12.0, 25.0)
    length_b = _sloping_reach(net, "b", 6, 3.0, 9.0, 25.0)
    _sloping_reach(net, "c", 10, 2.6, 21.0, 40.0)
    net.add_junction("a", "right", "b", "right", "c", "left")
    net.add_series_boundary("a", "left", "discharge", times=SERIES_TIMES, values=SERIES_INFLOW)
    net.add_pulse_boundary("b", "left", "discharge", base=9.0)
    net.add_pulse_boundary("c", "right", "stage", base=4.3)
    net.add_gauge("a_inflow", "a", 0.0)
    net.add_gauge("a_junction", "a", length_a)
    net.add_gauge("b_junction", "b", length_b)
    net.add_gauge("c_junction", "c", 0.0)
    return net


@pytest.mark.parametrize("scheme", ["first", "second"])
@pytest.mark.parametrize("backend", BACKENDS)
def test_port_gauges_read_the_inflow_and_conserve_mass_at_the_junction(
    backend: venant.Backend, scheme: venant.Scheme
) -> None:
    """At every sample, the first and the last included, a gauge at an inflow port reads the prescribed inflow, and
    gauges at the three faces of a junction read fluxes that sum to zero. Tolerances are roundoff of each precision.
    """
    _skip_without(backend)
    res = _junction_network().solve(duration=3600.0, sample_interval=300.0, backend=backend, scheme=scheme)
    tolerance = 1e-12 if backend == "cpu" else 2e-5
    inflow = np.interp(res.times, SERIES_TIMES, SERIES_INFLOW)
    np.testing.assert_allclose(res.discharge[:, 0], inflow, rtol=0.0, atol=tolerance * 100.0)
    junction_balance = res.discharge[:, 1] + res.discharge[:, 2] - res.discharge[:, 3]
    np.testing.assert_allclose(junction_balance, 0.0, rtol=0.0, atol=tolerance * 100.0)


def _weir_network() -> venant.Network:
    net = venant.Network()
    length_up = _sloping_reach(net, "up", 8, 3.0, 30.0, 25.0)
    _sloping_reach(net, "dn", 8, 2.2, 30.0, 25.0)
    net.add_series_boundary("up", "left", "discharge", times=SERIES_TIMES, values=SERIES_INFLOW)
    net.add_pulse_boundary("dn", "right", "stage", base=3.8)
    net.add_weir("up", "dn", crest=3.6, width=20.0)
    net.add_gauge("above", "up", length_up)
    net.add_gauge("below", "dn", 0.0)
    net.add_gauge("above_cell", "up", length_up - 30.0)
    return net


@pytest.mark.parametrize("scheme", ["first", "second"])
@pytest.mark.parametrize("backend", BACKENDS)
def test_gauges_at_an_inline_structure_read_the_discharge_through_it(
    backend: venant.Backend, scheme: venant.Scheme
) -> None:
    """The two faces of an inline weir pass the same mass flux, so gauges on them agree at every sample, unsteady
    flow included, to roundoff."""
    _skip_without(backend)
    res = _weir_network().solve(duration=3600.0, sample_interval=300.0, backend=backend, scheme=scheme)
    assert float(np.min(res.discharge[:, 0])) > 10.0
    np.testing.assert_allclose(res.discharge[:, 0], res.discharge[:, 1], rtol=1e-13 if backend == "cpu" else 1e-6)


@pytest.mark.parametrize("scheme", ["first", "second"])
def test_gauges_at_a_lateral_source_add_its_inflow_across_the_cell(scheme: venant.Scheme) -> None:
    """In steady flow the cell holding a 6 m^3/s point source passes 30 m^3/s through its left face and 36 through
    its right, so a gauge there reads 30 + 6 times its position in the cell, and the cell below reads 36."""
    x = np.arange(10)
    bed = 3.0 - 0.02 * x
    net = venant.Network()
    net.add_reach(
        "r",
        dx=100.0,
        bed=bed,
        width=25.0,
        side_slope=1.2,
        manning=0.03,
        initial_stage=bed + 2.0,
        initial_discharge=30.0,
    )
    net.add_pulse_boundary("r", "left", "discharge", base=30.0)
    net.add_pulse_boundary("r", "right", "stage", base=4.8)
    net.add_lateral_pulse("r", base=6.0, distance_m=450.0)
    distances = [350.0, 400.0, 425.0, 450.0, 480.0, 500.0, 550.0]
    for k, distance in enumerate(distances):
        net.add_gauge(f"g{k}", "r", distance)

    res = net.solve(duration=6 * 3600.0, sample_interval=1800.0, backend="cpu", scheme=scheme)

    position_in_source_cell = np.clip((np.array(distances) - 400.0) / 100.0, 0.0, 1.0)
    np.testing.assert_allclose(res.discharge[-1], 30.0 + 6.0 * position_in_source_cell, rtol=1e-12)


MIRROR_DX = np.array([210.0, 340.0, 180.0, 400.0, 260.0, 310.0, 150.0, 380.0, 230.0])
MIRROR_DISTANCES = [0.0, 60.0, 210.0, 333.0, 900.0, 1641.0, 2370.0, 2460.0]


def _mirror_reach(mirrored: bool) -> venant.Network:
    """The reach of `test_reach_end_slopes.py` between two held stages, or the same reach stored in reverse, gauged
    off the cell centres, at faces and at both ends."""
    index = np.arange(MIRROR_DX.size)
    bed = -6.0 - 0.05 * index - 0.004 * index**2 + 0.15 * np.sin(1.3 * index)
    width = 180.0 * (1 + 0.06 * index + 0.01 * index**2) * (1 + 0.2 * np.cos(0.9 * index))
    side = 2.0 + 0.05 * index + 0.1 * np.sin(0.7 * index)
    stage = 0.80 - 0.02 * index
    order = slice(None, None, -1) if mirrored else slice(None)
    net = venant.Network()
    net.add_reach(
        "R",
        dx=MIRROR_DX[order],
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
    length = float(MIRROR_DX.sum())
    for k, distance in enumerate(MIRROR_DISTANCES):
        net.add_gauge(f"g{k}", "R", length - distance if mirrored else distance)
    return net


@pytest.mark.parametrize("scheme", ["first", "second"])
@pytest.mark.parametrize(
    ("backend", "tolerance"), [("cpu", 1e-8), pytest.param("metal", 2e-2, marks=pytest.mark.metal)]
)
def test_mirror_image_reach_reports_the_mirrored_gauge_discharge(
    backend: venant.Backend, tolerance: float, scheme: venant.Scheme
) -> None:
    """A gauge at x on a reach and at L - x on its mirror image read opposite discharges, so the two faces of a cell
    swap correctly when the reach is stored reversed (flows reach 3,400 m^3/s; roundoff of each precision)."""
    _skip_without(backend)
    plain = _mirror_reach(False).solve(duration=3600.0, sample_interval=300.0, backend=backend, scheme=scheme)
    mirror = _mirror_reach(True).solve(duration=3600.0, sample_interval=300.0, backend=backend, scheme=scheme)
    assert float(np.max(np.abs(plain.discharge))) > 1000.0
    assert float(np.max(np.abs(plain.discharge + mirror.discharge))) < tolerance


def _flood_reach(amplitude: float = 500.0) -> venant.Network:
    """20 km trapezoidal reach, warm-started at 150 m^3/s, with a flood pulse from 1 h to 5 h, gauged at both ends,
    mid-reach and off a cell centre."""
    bed = np.linspace(5.0, 0.0, 100)
    net = venant.Network()
    net.add_reach("main", dx=200.0, bed=bed, width=50.0, side_slope=2.0, manning=0.030, initial_stage=bed + 2.0)
    net.add_pulse_boundary("main", "left", "discharge", base=150.0, amplitude=amplitude, start=3600.0, duration=14400.0)
    net.add_normal_boundary("main", "right", slope=2.5e-4)
    for name, distance in (("in", 0.0), ("mid", 10000.0), ("off", 10130.0), ("out", 20000.0)):
        net.add_gauge(name, "main", distance_m=distance)
    net.warm_start()
    return net


@pytest.mark.parametrize("scheme", ["first", "second"])
@pytest.mark.parametrize("backend", BACKENDS)
def test_split_run_reports_the_continuous_discharge(backend: venant.Backend, scheme: venant.Scheme) -> None:
    """Two hours, `set_state_from_result`, two more hours must report what four continuous hours report.

    The hand-over falls on the flood's rising limb. A run's last sample and the next leg's first sample are the
    sample the continuous run reports at that time: the same flux of the same state at the same forcing time. A
    discharge read from the step that ends at a sample would differ at the seam by 1.2e-3 m^3/s, because the leg
    that starts there has no step before it. After the seam the legs agree to roundoff of each precision.
    """
    _skip_without(backend)

    def run(net: venant.Network, hours: float) -> venant.Result:
        return net.solve(duration=hours * 3600.0, sample_interval=600.0, backend=backend, scheme=scheme)

    continuous = run(_flood_reach(), 4.0)
    net = _flood_reach()
    first_leg = run(net, 2.0)
    net.set_state_from_result(first_leg)
    second_leg = run(net, 2.0)

    seam = len(first_leg.times) - 1
    np.testing.assert_array_equal(first_leg.discharge, continuous.discharge[: seam + 1])
    np.testing.assert_array_equal(first_leg.stage, continuous.stage[: seam + 1])
    if backend == "cpu":
        np.testing.assert_array_equal(second_leg.discharge[0], continuous.discharge[seam])
        stage_tolerance, discharge_tolerance = 1e-9, 1e-7
    else:
        stage_tolerance, discharge_tolerance = 1e-5, 2e-3
    assert float(np.max(np.abs(second_leg.stage - continuous.stage[seam:]))) < stage_tolerance
    assert float(np.max(np.abs(second_leg.discharge - continuous.discharge[seam:]))) < discharge_tolerance


SERIES_LEG_S = 900.0
SAMPLE_S = 300.0
LEG_INFLOW = np.array([140.0, 150.0, 170.0, 210.0, 260.0, 300.0, 290.0, 260.0])


def _series_inflow_reach(inflow: np.ndarray) -> venant.Network:
    bed = np.linspace(4.0, 0.0, 40)
    net = venant.Network()
    net.add_reach("main", dx=250.0, bed=bed, width=40.0, side_slope=1.5, manning=0.030, initial_stage=bed + 2.0)
    net.add_series_boundary("main", "left", "discharge", times=np.arange(len(inflow)) * SAMPLE_S, values=inflow)
    net.add_normal_boundary("main", "right", slope=1.0e-4)
    net.add_gauge("mid", "main", distance_m=4130.0)
    net.add_gauge("out", "main", distance_m=10000.0)
    net.warm_start()
    return net


def test_hot_start_vjp_carries_a_discharge_cotangent_across_the_seam() -> None:
    """The adjoint of a second leg pulls gauge discharge back to the seam state and to the forcing it saw.

    The second leg's first sample is the flux of the state the first leg handed over, so its discharge cotangent
    reaches `d_initial_area` and `d_initial_discharge` of the second leg directly. Both, and a series sample, are
    checked against central differences.
    """

    def solve(net: venant.Network) -> venant.Result:
        return net.solve(duration=SERIES_LEG_S, sample_interval=SAMPLE_S, backend="cpu", scheme="second")

    first_leg = solve(_series_inflow_reach(LEG_INFLOW))
    weights = np.random.default_rng(11).normal(size=(4, 2))

    def second_leg(inflow: np.ndarray) -> venant.Network:
        net = _series_inflow_reach(inflow)
        net.set_state_from_result(first_leg)
        return net

    net = second_leg(LEG_INFLOW)
    vjp = net.vjp(
        duration=SERIES_LEG_S, sample_interval=SAMPLE_S, backend="cpu", scheme="second", cotangent_discharge=weights
    )
    assert vjp.d_boundary_samples[:3].tolist() == [0.0, 0.0, 0.0]

    def loss(case: venant.Case, inflow_net: venant.Network) -> float:
        raw = venant.solve(case, duration=SERIES_LEG_S, sample_interval=SAMPLE_S, backend="cpu", scheme="second")
        return float(np.sum(weights * inflow_net._interpolate_result(case, raw).discharge))

    case = net.to_case()
    direction = np.random.default_rng(5).normal(size=len(case.initial))
    for field, gradient in (("area", vjp.d_initial_area), ("discharge", vjp.d_initial_discharge)):
        base = case.initial[field].copy()
        losses = []
        for sign in (1.0, -1.0):
            case.initial[field] = base + sign * 1e-6 * direction
            losses.append(loss(case, net))
        case.initial[field] = base
        assert float(gradient @ direction) == pytest.approx((losses[0] - losses[1]) / 2e-6, rel=1e-5), field

    bump = np.zeros_like(LEG_INFLOW)
    bump[5] = 1e-3
    plus, minus = second_leg(LEG_INFLOW + bump), second_leg(LEG_INFLOW - bump)
    central = (loss(plus.to_case(), plus) - loss(minus.to_case(), minus)) / 2e-3
    assert vjp.d_boundary_samples[5] == pytest.approx(central, rel=1e-5)


@pytest.mark.parametrize("scheme", ["first", "second"])
@pytest.mark.parametrize("backend", ["cpu", pytest.param("metal", marks=pytest.mark.metal)])
def test_profile_discharge_at_a_cell_centre_equals_a_gauge_there(
    backend: venant.Backend, scheme: venant.Scheme
) -> None:
    """A profile reports, at each cell centre, what a gauge there reports at the final sample, and its velocity
    divides that discharge by the final area of the same state. Gauge velocity agrees with it to the rounding of
    the sampled stage (single precision on `metal`)."""
    _skip_without(backend)
    net = _flood_reach()
    net.add_reach_gauges("main", prefix="c")
    res = net.solve(duration=3 * 3600.0, sample_interval=1800.0, backend=backend, scheme=scheme)
    profile = res.final_profile(net)
    centre_gauges = res.discharge[-1, 4:]
    np.testing.assert_array_equal(profile.discharge_m3s, centre_gauges)
    np.testing.assert_array_equal(profile.discharge_m3s, res.final_flux)
    np.testing.assert_allclose(profile.velocity_ms, profile.discharge_m3s / profile.conveyance_area_m2, rtol=1e-14)
    np.testing.assert_allclose(res.velocity[-1, 4:], profile.velocity_ms, rtol=1e-12 if backend == "cpu" else 1e-6)


def test_ensemble_velocity_divides_each_members_discharge_by_its_area() -> None:
    """An ensemble member's gauge velocity is its gauge discharge over the area of the stage sampled with it."""
    nets = [_flood_reach(), _flood_reach(amplitude=250.0)]
    ensemble = venant.solve_ensemble(nets, duration=3 * 3600.0, sample_interval=1800.0, backend="cpu", scheme="second")
    for member, net in zip(ensemble.results, nets):
        alone = net.solve(duration=3 * 3600.0, sample_interval=1800.0, backend="cpu", scheme="second")
        np.testing.assert_array_equal(member.discharge, alone.discharge)
        np.testing.assert_allclose(member.velocity, member.discharge / member.conveyance_area, rtol=1e-14)
    np.testing.assert_allclose(
        ensemble.velocity, np.stack([m.discharge / m.conveyance_area for m in ensemble.results]), rtol=1e-14
    )


# --- Adjoint ---------------------------------------------------------------------------------------------------------

ADJ_DURATION, ADJ_SAMPLE, ADJ_MAX_STEP = 90.0, 30.0, 2.0


def _port_network() -> venant.Network:
    """Curved reaches (the limiter has no kink to sit on) with an inflow, a held stage, a junction, a weir and a
    rating curve, gauged at each kind of port, inside the end cells and off a cell centre."""
    net = venant.Network()
    for name, cells, top, width, discharge in (
        ("a", 7, 2.30, 14.0, 6.0),
        ("b", 6, 2.32, 12.0, 5.0),
        ("c", 8, 1.90, 18.0, 11.0),
        ("d", 6, 1.20, 18.0, 11.0),
    ):
        x = np.arange(cells)
        net.add_reach(
            name,
            dx=55.0,
            bed=top - 0.004 * x - 0.0004 * x**2,
            width=width + 0.3 * x + 0.01 * x**2,
            manning=0.03 + 0.0004 * x,
            side_slope=1.0 + 0.01 * x + 0.001 * x**2,
            initial_stage=(4.1 if name != "d" else 3.2) - 0.002 * x,
            initial_discharge=discharge,
        )
    net.add_junction("a", "right", "b", "right", "c", "left")
    net.add_pulse_boundary("a", "left", "discharge", base=6.0, amplitude=3.0, start=0.0, duration=200.0)
    net.add_series_boundary("b", "left", "stage", times=[0.0, 100.0], values=[4.12, 4.05])
    net.add_weir("c", "d", crest=2.9, width=16.0)
    net.add_rating_boundary("d", "right", stages=[1.5, 2.5, 3.5, 4.5], discharges=[0.5, 6.0, 20.0, 45.0])
    for name, reach, distance in (
        ("a_inflow", "a", 0.0),
        ("a_off_centre", "a", 181.5),
        ("a_junction", "a", 385.0),
        ("b_stage", "b", 0.0),
        ("c_weir", "c", 430.0),
        ("d_weir", "d", 0.0),
        ("d_rating_cell", "d", 318.0),
        ("d_rating", "d", 330.0),
    ):
        net.add_gauge(name, reach, distance)
    return net


def _tabulated_network() -> venant.Network:
    """A compound tabulated section between an inflow and a normal-depth outlet. The initial depth sits off the
    table's bins: at a bin edge the table's depth inversion takes half its derivative (a midpoint subgradient)."""
    x = np.array([0.0, 8.0, 15.0, 20.0, 30.0, 40.0, 45.0, 52.0, 60.0])
    z = np.array([4.0, 2.6, 2.2, 0.4, 0.0, 0.5, 2.3, 2.8, 4.0])
    section = venant.CrossSection.from_transect(
        x, z, manning=(0.08, 0.025, 0.10), banks=(15.0, 45.0), max_depth=8.0, bins=40
    )
    cells = 10
    bed = np.linspace(1.2, 0.7, cells) + 0.01 * np.sin(np.arange(cells))
    net = venant.Network()
    net.add_reach(
        "main",
        dx=50.0,
        bed=bed,
        section=section,
        initial_stage=bed + 3.37 + 0.013 * np.cos(np.arange(cells)),
        initial_discharge=150.0,
    )
    net.add_pulse_boundary("main", "left", "discharge", base=150.0, amplitude=40.0, start=10.0, duration=120.0)
    net.add_normal_boundary("main", "right", slope=5e-4)
    for name, distance in (("inflow", 0.0), ("off_centre", 212.0), ("normal", 500.0), ("normal_cell", 480.0)):
        net.add_gauge(name, "main", distance)
    return net


NETWORKS = {"ports": _port_network, "tabulated": _tabulated_network}
FRAMES = {"first_sample": slice(0, 1), "between": slice(1, -1), "last_sample": slice(-1, None)}


def _discharge_weights(net: venant.Network, frames: slice) -> np.ndarray:
    shape = (int(ADJ_DURATION / ADJ_SAMPLE) + 1, len(net._gauges))
    weights = np.zeros(shape)
    weights[frames] = np.random.default_rng(5).normal(size=shape)[frames]
    return weights


def _directions(case: venant.Case) -> list[tuple[str, np.ndarray, str]]:
    tables = [
        ("bed", case.cells, "bed"),
        ("width", case.cells, "width"),
        ("manning", case.cells, "manning"),
        ("initial_area", case.initial, "area"),
        ("initial_discharge", case.initial, "discharge"),
        ("boundary_base", case.boundaries, "base"),
        ("boundary_samples", case.boundary_samples, "value"),
        ("structure_crest", case.structures, "crest"),
        ("n_main", case.cell_sections, "n_main"),
    ]
    return [(name, table, field) for name, table, field in tables if len(table)]


@pytest.mark.parametrize("frames", list(FRAMES))
@pytest.mark.parametrize("scheme", ["first", "second"])
@pytest.mark.parametrize("network", list(NETWORKS))
def test_discharge_cotangents_match_central_differences(network: str, scheme: venant.Scheme, frames: str) -> None:
    """Gauge discharge cotangents at the first sample, between, and at the last sample (which no step follows),
    pulled back on the CPU to every parameter, agree with central differences."""
    net = NETWORKS[network]()
    weights = _discharge_weights(net, FRAMES[frames])
    vjp = net.vjp(
        duration=ADJ_DURATION,
        sample_interval=ADJ_SAMPLE,
        max_step=ADJ_MAX_STEP,
        backend="cpu",
        scheme=scheme,
        cotangent_discharge=weights,
    )
    case = net.to_case()

    def loss() -> float:
        raw = venant.solve(
            case, duration=ADJ_DURATION, sample_interval=ADJ_SAMPLE, max_step=ADJ_MAX_STEP, backend="cpu", scheme=scheme
        )
        return float(np.sum(weights * net._interpolate_result(case, raw).discharge))

    for name, table, field in _directions(case):
        direction = np.random.default_rng(13).normal(size=len(table))
        base = table[field].copy()
        losses = []
        for sign in (1.0, -1.0):
            table[field] = base + sign * 1e-7 * direction
            losses.append(loss())
        table[field] = base
        central = (losses[0] - losses[1]) / 2e-7
        adjoint = float(getattr(vjp, "d_" + name) @ direction)
        assert adjoint == pytest.approx(central, rel=1e-4, abs=1e-5), name


@pytest.mark.metal
@pytest.mark.parametrize("frames", list(FRAMES))
@pytest.mark.parametrize("scheme", ["first", "second"])
@pytest.mark.parametrize("network", list(NETWORKS))
def test_device_discharge_cotangents_match_the_cpu(network: str, scheme: venant.Scheme, frames: str) -> None:
    """The Metal adjoint seeds the faces of the step that starts at each sample, and a zero-length tick after the
    last step for the last sample; it matches the CPU tape to single-precision roundoff. Second order through the
    tabulated section's interior faces runs to 2e-3 in `n_main`, whose effect on the face goes through the
    conveyance-weighted momentum coefficient."""
    _skip_without("metal")
    net = NETWORKS[network]()
    weights = _discharge_weights(net, FRAMES[frames])
    cpu, metal = (
        net.vjp(
            duration=ADJ_DURATION,
            sample_interval=ADJ_SAMPLE,
            max_step=ADJ_MAX_STEP,
            backend=backend,
            scheme=scheme,
            cotangent_discharge=weights,
        )
        for backend in ("cpu", "metal")
    )
    tolerance = 1e-5 if scheme == "first" else (5e-3 if network == "tabulated" else 1e-3)
    for name, _, _ in _directions(net.to_case()):
        reference = np.asarray(getattr(cpu, "d_" + name))
        difference = float(np.linalg.norm(np.asarray(getattr(metal, "d_" + name)) - reference))
        assert difference <= tolerance * max(float(np.linalg.norm(reference)), 1e-6), name


@pytest.mark.metal
@pytest.mark.parametrize("paged", [False, True])
@pytest.mark.parametrize("steps", [47, 48, 49])
def test_device_last_sample_cotangent_at_a_full_checkpoint_window(
    steps: int, paged: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The zero-length tick that carries the last sample's cotangent replays in the frame after a full window of 24
    steps, so 48 steps need no extra checkpoint; resident and paged checkpoints both."""
    _skip_without("metal")
    net = _port_network()
    duration = ADJ_MAX_STEP * steps
    weights = np.zeros((2, len(net._gauges)))
    weights[-1] = np.random.default_rng(3).normal(size=len(net._gauges))
    weights[0] = np.random.default_rng(4).normal(size=len(net._gauges))
    cpu = net.vjp(
        duration=duration,
        sample_interval=duration,
        max_step=ADJ_MAX_STEP,
        backend="cpu",
        scheme="second",
        cotangent_discharge=weights,
    )
    assert cpu.forward.steps == steps
    if paged:
        monkeypatch.setenv("VENANT_TRACE_BUDGET_BYTES", "1")
    metal = net.vjp(
        duration=duration,
        sample_interval=duration,
        max_step=ADJ_MAX_STEP,
        backend="metal",
        scheme="second",
        cotangent_discharge=weights,
    )
    for name in ("bed", "initial_area", "initial_discharge", "boundary_base", "structure_crest"):
        reference = np.asarray(getattr(cpu, "d_" + name))
        relative = float(
            np.linalg.norm(np.asarray(getattr(metal, "d_" + name)) - reference) / np.linalg.norm(reference)
        )
        assert relative < 1e-3, name
