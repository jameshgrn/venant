"""Unit, physics, and error tests for `venant._hydraulics`."""

from __future__ import annotations

import numpy as np
import pytest

import venant
from venant._hydraulics import FittedSection, fit_transect, transect_properties, warm_start_network


def _trapezoidal_stage(bed: np.ndarray, width: np.ndarray, side_slope: np.ndarray, area: np.ndarray) -> np.ndarray:
    return bed + 2.0 * area / (width + np.sqrt(width * width + 4.0 * side_slope * area))


def _reach_stage_and_discharge(net: venant.Network, reach: str) -> tuple[np.ndarray, np.ndarray]:
    idx = list(net._reaches).index(reach)
    cells = net._cells[idx]
    state = net._initial[idx]
    stage = _trapezoidal_stage(cells["bed"], cells["width"], cells["side_slope"], state["area"])
    return stage, state["discharge"].copy()


def test_transect_properties_and_exact_trapezoid_recovery() -> None:
    bed = 1.5
    width = 20.0
    side_slope = 1.5
    manning = 0.028
    bank_height = 6.0

    stations = np.array(
        [0.0, side_slope * bank_height, side_slope * bank_height + width, 2.0 * side_slope * bank_height + width],
        dtype=np.float64,
    )
    elevations = np.array([bed + bank_height, bed, bed, bed + bank_height], dtype=np.float64)

    scalar_a, scalar_t, scalar_k = transect_properties(stations, elevations, 4.0, manning=manning)
    assert scalar_a.shape == (1,)
    assert scalar_t.shape == (1,)
    assert scalar_k.shape == (1,)
    h = 4.0 - bed
    expected_a = h * (width + side_slope * h)
    expected_t = width + 2.0 * side_slope * h
    expected_p = width + 2.0 * h * np.hypot(1.0, side_slope)
    expected_k = expected_a * (expected_a / expected_p) ** (2.0 / 3.0) / manning
    np.testing.assert_allclose(scalar_a[0], expected_a, rtol=1e-12)
    np.testing.assert_allclose(scalar_t[0], expected_t, rtol=1e-12)
    np.testing.assert_allclose(scalar_k[0], expected_k, rtol=1e-12)

    fitted = fit_transect(stations, elevations, stage_range=(2.0, 6.0), manning=manning)
    assert isinstance(fitted, FittedSection)
    assert fitted.max_area_rel_error < 1e-6
    assert fitted.max_conveyance_rel_error < 1e-6
    assert fitted.bed_m < 2.0 - 0.02
    assert fitted.width_m >= 0.5
    assert fitted.side_slope >= 0.0
    assert fitted.manning > 0.0
    assert fitted.bed_m == pytest.approx(bed, abs=1e-6)
    assert fitted.width_m == pytest.approx(width, rel=1e-6)
    assert fitted.side_slope == pytest.approx(side_slope, abs=1e-6)
    assert fitted.manning == pytest.approx(manning, rel=1e-6)

    as_dict = fitted.to_dict()
    assert set(as_dict) == {
        "bed_m",
        "width_m",
        "side_slope",
        "manning",
        "max_area_rel_error",
        "max_conveyance_rel_error",
    }


def test_compound_floodway_piecewise_roughness_and_levee() -> None:
    # Left floodplain [0, 40], main channel [40, 100], right floodplain [100, 180] behind levee at x=100, z=6.0
    stations = np.array([0.0, 35.0, 40.0, 50.0, 90.0, 100.0, 105.0, 180.0], dtype=np.float64)
    elevations = np.array([10.0, 5.0, 5.0, 0.0, 0.0, 6.0, 4.5, 9.0], dtype=np.float64)
    roughness = np.array([[0.0, 0.065], [40.0, 0.028], [100.0, 0.070]], dtype=np.float64)
    levee = (100.0, 6.0)

    a_low, t_low, _ = transect_properties(stations, elevations, [5.5], manning=roughness, levee=levee)
    a_high, t_high, _ = transect_properties(stations, elevations, [6.2], manning=roughness, levee=levee)
    assert t_low[0] < 70.0
    assert t_high[0] > 100.0
    assert a_high[0] > a_low[0]

    fitted = fit_transect(stations, elevations, stage_range=(2.0, 7.5), manning=roughness, levee=levee)
    assert fitted.max_area_rel_error < 0.15
    assert fitted.bed_m < 2.0 - 0.02
    assert fitted.width_m >= 0.5
    assert fitted.side_slope >= 0.0
    assert fitted.manning > 0.0


def test_transect_validation_errors() -> None:
    with pytest.raises(ValueError, match="equal length"):
        transect_properties([0.0, 10.0], [1.0], [2.0], manning=0.03)
    with pytest.raises(ValueError, match="monotonically"):
        transect_properties([0.0, 10.0, 5.0], [1.0, 0.0, 1.0], [2.0], manning=0.03)
    with pytest.raises(ValueError, match="positive"):
        transect_properties([0.0, 10.0], [0.0, 0.0], [2.0], manning=-0.03)
    with pytest.raises(ValueError, match="stations_m\\[0\\]"):
        transect_properties([0.0, 10.0], [0.0, 0.0], [2.0], manning=[[1.0, 0.03]])
    with pytest.raises(ValueError, match="dry"):
        fit_transect([0.0, 10.0], [5.0, 5.0], stage_range=(2.0, 4.0), manning=0.03)


@pytest.mark.parametrize(
    ("name", "discharge", "sea_level", "mouth_depth"),
    [
        ("m1_backwater", 6_200.0, 0.0, 24.0),
        ("m2_drawdown", 42_000.0, 0.0, 24.0),
    ],
)
def test_warm_start_coastal_m1_and_m2_zero_transient(
    name: str,
    discharge: float,
    sea_level: float,
    mouth_depth: float,
) -> None:
    count = 140
    length = 140_000.0
    dx = length / count
    slope = 4.5e-5
    width = 533.0
    manning = 0.025
    distance_from_mouth = length * (1.0 - (np.arange(count) + 0.5) / count)
    bed = sea_level - mouth_depth + slope * distance_from_mouth

    net = venant.Network()
    net.add_reach(
        name,
        dx=dx,
        bed=bed,
        width=width,
        side_slope=0.0,
        manning=manning,
        initial_stage=np.full(count, 2.0),
        initial_discharge=0.0,
    )
    net.add_pulse_boundary(name, "left", "discharge", base=discharge)
    net.add_pulse_boundary(name, "right", "stage", base=sea_level)
    net.add_reach_gauges(name)

    ret = warm_start_network(net)
    assert ret is None

    init_stage, init_q = _reach_stage_and_discharge(net, name)
    np.testing.assert_allclose(init_q, discharge, rtol=1e-12)
    if name == "m1_backwater":
        assert np.all(np.diff(init_stage) < 0.0)
    else:
        assert np.all(init_stage > bed)

    result = net.solve(duration=3600.0, sample_interval=600.0, backend="cpu", scheme="second")
    max_transient = float(np.max(np.abs(result.stage[-1] - result.stage[0])))
    assert max_transient < 0.01
    assert float(np.max(result.froude)) < 1.0


def test_warm_start_confluence_tree() -> None:
    q_a = 120.0
    q_b = 80.0
    stage_out = 4.0

    net = venant.Network()
    dx = 50.0
    n_cells = 40
    x_trib = (n_cells - (np.arange(n_cells) + 0.5)) * dx
    x_main = (n_cells - (np.arange(n_cells) + 0.5)) * dx

    net.add_reach(
        "trib_a",
        dx=dx,
        bed=1.0 + 2e-4 * x_trib,
        width=30.0,
        side_slope=1.0,
        manning=0.03,
        initial_stage=3.0,
        cells=n_cells,
    )
    net.add_reach(
        "trib_b",
        dx=dx,
        bed=1.2 + 2e-4 * x_trib,
        width=25.0,
        side_slope=1.0,
        manning=0.03,
        initial_stage=3.0,
        cells=n_cells,
    )
    net.add_reach(
        "main",
        dx=dx,
        bed=0.2 + 2e-4 * x_main,
        width=50.0,
        side_slope=1.0,
        manning=0.028,
        initial_stage=3.0,
        cells=n_cells,
    )
    net.add_junction("trib_a", "right", "trib_b", "right", "main", "left")
    net.add_pulse_boundary("trib_a", "left", "discharge", base=q_a)
    net.add_pulse_boundary("trib_b", "left", "discharge", base=q_b)
    net.add_pulse_boundary("main", "right", "stage", base=stage_out)
    net.add_reach_gauges("trib_a")
    net.add_reach_gauges("trib_b")
    net.add_reach_gauges("main")

    warm_start_network(net)

    s_a, qa_arr = _reach_stage_and_discharge(net, "trib_a")
    s_b, qb_arr = _reach_stage_and_discharge(net, "trib_b")
    s_m, qm_arr = _reach_stage_and_discharge(net, "main")

    np.testing.assert_allclose(qa_arr, q_a, rtol=1e-12)
    np.testing.assert_allclose(qb_arr, q_b, rtol=1e-12)
    np.testing.assert_allclose(qm_arr, q_a + q_b, rtol=1e-12)
    assert abs(float(s_a[-1] - s_m[0])) < 0.05
    assert abs(float(s_b[-1] - s_m[0])) < 0.05

    result = net.solve(duration=3600.0, sample_interval=600.0, backend="cpu", scheme="second")
    max_transient = float(np.max(np.abs(result.stage[-1] - result.stage[0])))
    assert max_transient < 0.015
    assert result.volume_residual < 1e-11


def test_warm_start_split_rejoin_loop() -> None:
    q_in = 150.0
    stage_out = 3.5

    net = venant.Network()
    dx = 50.0
    n_cells = 30
    net.add_reach("inflow", dx=dx, bed=0.6, width=40.0, side_slope=0.5, manning=0.025, initial_stage=2.0, cells=n_cells)
    # Branch 1 is wider & smoother than Branch 2, so it must carry more of the split discharge.
    net.add_reach(
        "branch_wide", dx=dx, bed=0.5, width=35.0, side_slope=0.5, manning=0.022, initial_stage=2.0, cells=n_cells
    )
    net.add_reach(
        "branch_narrow", dx=dx, bed=0.5, width=15.0, side_slope=0.5, manning=0.038, initial_stage=2.0, cells=n_cells
    )
    net.add_reach("outlet", dx=dx, bed=0.3, width=45.0, side_slope=0.5, manning=0.025, initial_stage=2.0, cells=n_cells)

    net.add_junction("inflow", "right", "branch_wide", "left", "branch_narrow", "left")
    net.add_junction("branch_wide", "right", "branch_narrow", "right", "outlet", "left")
    net.add_pulse_boundary("inflow", "left", "discharge", base=q_in)
    net.add_pulse_boundary("outlet", "right", "stage", base=stage_out)
    net.add_reach_gauges("inflow")
    net.add_reach_gauges("branch_wide")
    net.add_reach_gauges("branch_narrow")
    net.add_reach_gauges("outlet")

    warm_start_network(net)

    s_in, q_in_arr = _reach_stage_and_discharge(net, "inflow")
    s_w, q_w_arr = _reach_stage_and_discharge(net, "branch_wide")
    s_n, q_n_arr = _reach_stage_and_discharge(net, "branch_narrow")
    _, q_out_arr = _reach_stage_and_discharge(net, "outlet")

    q_w = float(q_w_arr[0])
    q_n = float(q_n_arr[0])
    assert q_w > q_n > 0.0
    assert q_w + q_n == pytest.approx(q_in, rel=1e-10)
    np.testing.assert_allclose(q_in_arr, q_in, rtol=1e-10)
    np.testing.assert_allclose(q_out_arr, q_in, rtol=1e-10)
    assert abs(float(s_w[0] - s_n[0])) < 0.02
    assert abs(float(s_in[-1] - s_w[0])) < 0.02

    result = net.solve(duration=3600.0, sample_interval=600.0, backend="cpu", scheme="second")
    max_transient = float(np.max(np.abs(result.stage[-1] - result.stage[0])))
    assert max_transient < 0.02
    assert result.volume_residual < 1e-11


def test_warm_start_distributary_t0_and_errors() -> None:
    # Distributary network (like Lower Mississippi) + t0 series/pulse evaluation
    net = venant.Network()
    net.add_reach("upper", dx=100.0, bed=0.0, width=50.0, manning=0.025, initial_stage=1.0, cells=20)
    net.add_reach("lower", dx=100.0, bed=0.0, width=40.0, manning=0.025, initial_stage=1.0, cells=20)
    net.add_reach("side_pass", dx=100.0, bed=0.0, width=20.0, manning=0.025, initial_stage=1.0, cells=10)
    net.add_junction("upper", "right", "lower", "left", "side_pass", "left")
    net.add_series_boundary("upper", "left", "discharge", times=[0.0, 100.0], values=[100.0, 200.0])
    net.add_pulse_boundary("side_pass", "right", "discharge", base=20.0, amplitude=40.0, start=0.0, duration=100.0)
    net.add_pulse_boundary("lower", "right", "stage", base=4.0)
    net.add_reach_gauges("side_pass")

    # At t0=50.0: upper Q=150, side_pass Q=20 + 40*(4*0.5*0.5)^2 = 60, lower Q=90
    warm_start_network(net, t0=50.0)
    _, q_u = _reach_stage_and_discharge(net, "upper")
    _, q_l = _reach_stage_and_discharge(net, "lower")
    _, q_s = _reach_stage_and_discharge(net, "side_pass")
    assert q_u[0] == pytest.approx(150.0)
    assert q_s[0] == pytest.approx(60.0)
    assert q_l[0] == pytest.approx(90.0)

    # Error: no stage boundary
    no_stage = venant.Network()
    no_stage.add_reach("r", dx=50.0, bed=0.0, width=10.0, initial_stage=2.0, cells=5)
    no_stage.add_pulse_boundary("r", "left", "discharge", base=10.0)
    no_stage.add_wall("r", "right")
    with pytest.raises(ValueError, match="at least one stage boundary"):
        warm_start_network(no_stage)

    # Error: inconsistent overdetermined discharge BCs with a stage boundary present
    inconsistent = venant.Network()
    inconsistent.add_reach("a", dx=50.0, bed=0.0, width=10.0, initial_stage=2.0, cells=5)
    inconsistent.add_reach("b", dx=50.0, bed=0.0, width=10.0, initial_stage=2.0, cells=5)
    inconsistent.add_reach("c", dx=50.0, bed=0.0, width=10.0, initial_stage=2.0, cells=5)
    inconsistent.add_junction("a", "right", "b", "right", "c", "left")
    inconsistent.add_pulse_boundary("a", "left", "discharge", base=10.0)
    inconsistent.add_pulse_boundary("b", "left", "discharge", base=15.0)
    inconsistent.add_pulse_boundary("c", "right", "discharge", base=12.0)
    inconsistent.add_reach("d", dx=50.0, bed=0.0, width=10.0, initial_stage=2.0, cells=5)
    inconsistent.add_pulse_boundary("d", "left", "discharge", base=5.0)
    inconsistent.add_pulse_boundary("d", "right", "stage", base=2.0)
    before_d = inconsistent._initial[3].copy()
    with pytest.raises(ValueError, match="inconsistent steady discharge"):
        warm_start_network(inconsistent)
    np.testing.assert_array_equal(inconsistent._initial[3], before_d)

    # Error: disconnected component without any stage boundary
    disconnected = venant.Network()
    disconnected.add_reach("wet", dx=50.0, bed=0.0, width=10.0, initial_stage=2.0, cells=4)
    disconnected.add_pulse_boundary("wet", "left", "discharge", base=5.0)
    disconnected.add_pulse_boundary("wet", "right", "stage", base=2.0)
    disconnected.add_reach("isolated", dx=50.0, bed=0.0, width=10.0, initial_stage=2.0, cells=4)
    disconnected.add_wall("isolated", "left")
    disconnected.add_wall("isolated", "right")
    with pytest.raises(ValueError, match="could not reach"):
        warm_start_network(disconnected)


def test_warm_start_negative_discharge_and_critical_floor() -> None:
    # Right-to-left flow (Q < 0): stage at left, inflow from right toward left
    net = venant.Network()
    count = 30
    dx = 50.0
    bed = 0.0002 * (np.arange(count) + 0.5) * dx
    net.add_reach("rev", dx=dx, bed=bed, width=20.0, side_slope=0.5, manning=0.025, initial_stage=2.0, cells=count)
    net.add_pulse_boundary("rev", "left", "stage", base=3.0)
    net.add_pulse_boundary("rev", "right", "discharge", base=-60.0)
    net.add_reach_gauges("rev")

    warm_start_network(net)
    stages, qs = _reach_stage_and_discharge(net, "rev")
    np.testing.assert_allclose(qs, -60.0, rtol=1e-12)
    assert np.all(np.diff(stages) > 0.0)
    result = net.solve(duration=1800.0, sample_interval=300.0, backend="cpu", scheme="second")
    assert float(np.max(np.abs(result.stage[-1] - result.stage[0]))) < 0.01
    assert float(np.max(result.froude)) < 1.0

    # Steep channel where normal depth is supercritical: warm_start_network clamps every cell >= 1.05 * h_c (Fr < 1)
    steep = venant.Network()
    steep_bed = 0.02 * (20 - (np.arange(20) + 0.5)) * 20.0
    steep.add_reach("steep", dx=20.0, bed=steep_bed, width=5.0, manning=0.015, initial_stage=steep_bed + 1.0, cells=20)
    steep.add_pulse_boundary("steep", "left", "discharge", base=15.0)
    steep.add_pulse_boundary("steep", "right", "stage", base=float(steep_bed[-1]) + 0.1)
    warm_start_network(steep)
    steep_stages, steep_qs = _reach_stage_and_discharge(steep, "steep")
    steep_depths = steep_stages - steep_bed
    h_crit = (15.0**2 / (venant.GRAVITY * 5.0**2)) ** (1.0 / 3.0)
    assert np.all(steep_depths >= 1.05 * h_crit - 1e-12)
    steep_fr = (np.abs(steep_qs) / (5.0 * steep_depths)) / np.sqrt(venant.GRAVITY * steep_depths)
    assert float(np.max(steep_fr)) < 1.0


def test_native_warm_start_reverse_flow_and_empty_reach() -> None:
    from venant._hydraulics import _integrate_reach

    cells = np.zeros(4, dtype=venant.CELL_DTYPE)
    cells["width"] = [10, 8, 13, 11]
    cells["dx"] = [14, 17, 12, 18]
    cells["side_slope"] = 0.5
    cells["bed"] = [0, 0.1, 0.05, 0.2]
    stages, far = _integrate_reach(cells, 0, 2.5, -31, np.zeros(4))
    h = stages - cells["bed"]
    head = stages + (31 / (h * (cells["width"] + 0.5 * h))) ** 2 / (2 * 9.80665)
    np.testing.assert_allclose(head, head[0], rtol=0, atol=2e-11)
    assert abs(stages[-1] - far) < 2e-11
    with pytest.raises(ValueError, match="empty"):
        _integrate_reach(cells[:0], 0, 2.5, -31, np.zeros(0))


@pytest.mark.parametrize("storage_slope", [0.0, 2.5])
@pytest.mark.parametrize("scheme", ["first", "second"])
def test_moving_equilibrium_variable_section(scheme: venant.Scheme, storage_slope: float) -> None:
    width = np.array([11.0, 11, 9, 8, 10, 12, 12])
    depth = np.array([2.1, 2.1, 2.05, 2.0, 2.06, 2.2, 2.2])
    q = 28.0
    storage_depth = 1.6
    a_conv = depth * width
    over = np.maximum(0.0, depth - storage_depth)
    area = a_conv + storage_slope * over * over
    eta = 3.0 - (q / a_conv) ** 2 / (2 * venant.GRAVITY)
    net = venant.Network()
    net.add_reach(
        "r",
        dx=32,
        bed=eta - depth,
        width=width,
        manning=0,
        storage_depth=storage_depth,
        storage_slope=storage_slope,
        initial_area=area,
        initial_discharge=q,
    )
    net.add_pulse_boundary("r", "left", "discharge", base=q)
    net.add_pulse_boundary("r", "right", "stage", base=float(eta[-1]))
    result = net.solve(duration=200, sample_interval=50, backend="cpu", scheme=scheme)
    if scheme == "first":
        np.testing.assert_allclose(result.final_area, area, atol=1e-10, rtol=0)
        np.testing.assert_allclose(result.final_discharge, q, atol=1e-10, rtol=0)
    else:
        np.testing.assert_allclose(result.final_area, area, atol=0.15, rtol=0)
        np.testing.assert_allclose(result.final_discharge, q, rtol=0.03, atol=0)


def test_reverse_warm_start_tree_avoids_dense_svd(monkeypatch: pytest.MonkeyPatch) -> None:
    def reject_dense_solve(*args, **kwargs):
        raise AssertionError("tree flow balance is triangular")

    net = venant.Network()
    for name in ("trunk", "a", "b"):
        net.add_reach(name, cells=4, dx=50, width=10, bed=0, initial_stage=3)
    net.add_junction("trunk", "right", "a", "left", "b", "left")
    net.add_pulse_boundary("trunk", "left", "stage", base=3.0)
    net.add_pulse_boundary("a", "right", "discharge", base=-12)
    net.add_pulse_boundary("b", "right", "discharge", base=-7)
    net.add_lateral_pulse("a", base=2)
    monkeypatch.setattr(np.linalg, "svd", reject_dense_solve)
    net.warm_start()
    np.testing.assert_allclose(net.to_case().initial["discharge"][:4], -21)


def test_warm_start_perched_dry_tributary_zero_area() -> None:
    net = venant.Network()
    net.add_reach("up", cells=10, dx=40.0, bed=0.2, width=20.0, manning=0.03, initial_stage=2.0)
    net.add_reach("dn", cells=10, dx=40.0, bed=0.0, width=24.0, manning=0.03, initial_stage=2.0)
    # Tributary bed (3.5..4.5 m) sits well above the ~2.0 m mainstem water surface with zero inflow.
    trib_bed = np.linspace(4.5, 3.5, 8)
    net.add_reach("perched", dx=40.0, bed=trib_bed, width=8.0, manning=0.03, initial_stage=trib_bed + 0.5)
    net.add_junction("up", "right", "perched", "right", "dn", "left")
    net.add_pulse_boundary("up", "left", "discharge", base=45.0)
    net.add_wall("perched", "left")
    net.add_pulse_boundary("dn", "right", "stage", base=2.0)
    net.warm_start()
    case = net.to_case()
    np.testing.assert_array_equal(case.initial["area"][20:], 0.0)
    np.testing.assert_array_equal(case.initial["discharge"][20:], 0.0)


def test_rough_channel_asymmetric_crest_does_not_grow() -> None:
    # Asymmetric local peak (l = +2, r = -1) in a rough trapezoidal channel at rest:
    # hydraulic_slope must clip opposite-sign slopes to zero so the crest drains monotonically.
    net = venant.Network()
    stg0 = np.array([1.0, 1.0, 1.0, 3.0, 2.0, 1.0, 1.0, 1.0])
    net.add_reach(
        "r", dx=20.0, bed=0.0, width=10.0, side_slope=0.5, manning=0.03, initial_stage=stg0, initial_discharge=0.0
    )
    net.add_wall("r", "left")
    net.add_wall("r", "right")
    net.add_reach_gauges("r")
    res = net.solve(duration=4.0, sample_interval=1.0, max_step=0.2, backend="cpu", scheme="second", cfl=0.45)
    assert float(np.max(res.stage[1:])) < 3.0
    assert float(np.min(res.stage)) >= 1.0 - 1e-12


@pytest.mark.parametrize("scheme", ["first", "second"])
def test_stoker_wet_bed_dam_break_conserves_shock_speed(scheme: venant.Scheme) -> None:
    # Exact subcritical Stoker wet-bed bore (h_L = 1.45 m, h_R = 1.0 m, Fr < 0.4 everywhere).
    # Flat prismatic faces must stay strictly momentum-conservative to capture the Rankine-Hugoniot shock speed.
    from scipy.optimize import brentq

    g = venant.GRAVITY
    h_l, h_r = 1.45, 1.0
    c_l, c_r = np.sqrt(g * h_l), np.sqrt(g * h_r)

    def shock_residual(c_star: float) -> float:
        h_star = c_star * c_star / g
        s_shock = np.sqrt(0.5 * g * h_star * (h_star + h_r) / h_r)
        u_star_shock = s_shock * (1.0 - h_r / h_star)
        u_star_rare = 2.0 * (c_l - c_star)
        return float(u_star_shock - u_star_rare)

    c_star = float(brentq(shock_residual, c_r * 1.0001, c_l * 0.9999, xtol=1e-13))
    h_star = c_star * c_star / g
    u_star = 2.0 * (c_l - c_star)
    s_shock = float(np.sqrt(0.5 * g * h_star * (h_star + h_r) / h_r))

    n_cells = 400
    dx = 1.0
    x = (np.arange(n_cells, dtype=np.float64) + 0.5) * dx
    x0 = 200.0
    t_eval = 20.0

    net = venant.Network()
    net.add_reach(
        "bore",
        dx=dx,
        bed=0.0,
        width=10.0,
        manning=0.0,
        initial_stage=np.where(x < x0, h_l, h_r),
        initial_discharge=0.0,
    )
    net.add_wall("bore", "left")
    net.add_wall("bore", "right")
    net.add_reach_gauges("bore")
    res = net.solve(duration=t_eval, sample_interval=t_eval, backend="cpu", scheme=scheme)

    h_num = res.depth[-1]
    u_num = res.velocity[-1]
    x_shock_exact = x0 + s_shock * t_eval
    # Shock midpoint (h crosses 0.5 * (h_star + h_r)) tracks Rankine-Hugoniot speed.
    cross = np.where(h_num[x > x0] < 0.5 * (h_star + h_r))[0]
    assert len(cross) > 0
    x_shock_num = float(x[x > x0][cross[0]])
    assert abs(x_shock_num - x_shock_exact) <= 2.0 * dx

    # Post-shock star plateau between rarefaction tail (u_star - c_star) and shock S.
    plateau = (x > x0 + (u_star - c_star) * t_eval + 15.0) & (x < x_shock_exact - 15.0)
    assert np.count_nonzero(plateau) >= 10
    assert float(np.mean(h_num[plateau])) == pytest.approx(h_star, abs=2e-3)
    assert float(np.mean(u_num[plateau])) == pytest.approx(u_star, abs=5e-3)
