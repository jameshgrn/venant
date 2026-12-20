"""Behavioral and edge-case tests for QoL helpers: backends/doctor, hot-start, profiles, repr/summary, and CLI sweep."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
import json
from pathlib import Path

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import venant
from venant import cli


def _make_two_reach_storage_network(*, constant_q: float = 120.0) -> venant.Network:
    net = venant.Network()
    bed_up = np.linspace(5.0, 4.0, 20)
    bed_dn = np.linspace(4.0, 3.0, 20)
    net.add_reach("up", dx=200.0, bed=bed_up, width=30.0, side_slope=2.0, manning=0.03, initial_stage=bed_up + 2.0)
    net.add_reach("dn", dx=200.0, bed=bed_dn, width=30.0, side_slope=2.0, manning=0.03, initial_stage=bed_dn + 2.0)
    net.add_link("up", "dn")
    net.add_pulse_boundary("up", "left", "discharge", base=constant_q, amplitude=0.0)
    net.add_normal_boundary("dn", "right", slope=2.5e-4)
    curve = venant.StorageCurve(elevations=np.array([4.0, 12.0]), volumes=np.array([0.0, 8.0e6]))
    net.add_storage_cell("polder", curve=curve, initial_volume=5000.0)
    net.add_levee_link("up", "polder", crest=5.2, length=100.0, distance_m=2000.0, kind="weir", discharge_coeff=0.6)
    net.add_gauge("g_up", "up", distance_m=2000.0)
    net.add_gauge("g_dn", "dn", distance_m=2000.0)
    return net


def test_backends_and_doctor_report_cpu_and_structure() -> None:
    avail = venant.backends()
    assert "cpu" in avail
    assert "cpu-fp32" in avail

    info = venant.doctor()
    assert info["ok"] is True
    assert info["backends"]["cpu"] is True
    assert "cpu" in info["available_backends"]
    assert info["library_path"] is not None
    assert info["library_error"] is None
    assert isinstance(info["cuda_device_count"], int)
    assert isinstance(info["optional_packages"]["pyarrow"], bool)


def test_set_state_from_result_hot_start_matches_continuous_run() -> None:
    net_full = _make_two_reach_storage_network(constant_q=260.0)
    res_full = net_full.solve(duration=1200.0, sample_interval=300.0, backend="cpu", scheme="second", cfl=0.45)

    net_split = _make_two_reach_storage_network(constant_q=260.0)
    res_part1 = net_split.solve(duration=600.0, sample_interval=300.0, backend="cpu", scheme="second", cfl=0.45)
    net_split.set_state_from_result(res_part1)
    res_part2 = net_split.solve(duration=600.0, sample_interval=300.0, backend="cpu", scheme="second", cfl=0.45)

    np.testing.assert_allclose(res_part2.final_area, res_full.final_area, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(res_part2.final_discharge, res_full.final_discharge, rtol=1e-6, atol=1e-5)
    np.testing.assert_allclose(res_part2.storage_final_volume, res_full.storage_final_volume, rtol=1e-6, atol=1e-4)
    assert res_part2.storage_final_volume[0] > 5000.0


def test_set_state_from_result_validation_and_dry_zeroing() -> None:
    net = _make_two_reach_storage_network()
    res = net.solve(duration=60.0, sample_interval=60.0, backend="cpu", scheme="second")

    # Wrong cell count
    bad_len = replace(res, final_area=res.final_area[:-1], final_discharge=res.final_discharge[:-1])
    with pytest.raises(ValueError, match="network cell count"):
        net.set_state_from_result(bad_len)

    # Negative area
    neg_area = res.final_area.copy()
    neg_area[0] = -0.1
    with pytest.raises(ValueError, match="negative"):
        net.set_state_from_result(replace(res, final_area=neg_area))

    # Non-finite discharge
    nan_q = res.final_discharge.copy()
    nan_q[0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        net.set_state_from_result(replace(res, final_discharge=nan_q))

    # Storage name mismatch
    with pytest.raises(ValueError, match="storage_names"):
        net.set_state_from_result(replace(res, storage_names=("other_basin",)))

    # Dry cell zeroes discharge cleanly
    dry_a = res.final_area.copy()
    dry_q = res.final_discharge.copy()
    dry_a[3] = 0.0
    dry_q[3] = 12.5
    net.set_state_from_result(replace(res, final_area=dry_a, final_discharge=dry_q))
    assert net._initial[0]["area"][3] == 0.0
    assert net._initial[0]["discharge"][3] == 0.0


# --- Hot-start clock -------------------------------------------------------------------------------------------------
#
# Each network below has one input that depends on time, with its event under way at 900 s. A run handed over at
# 900 s has to continue that event, not start it again.

HANDOFF_S = 900.0
SAMPLE_S = 300.0
SERIES_TIMES_S = np.array([0.0, 300.0, 600.0, 900.0, 1200.0, 1500.0, 1800.0])
SERIES_INFLOW = np.array([150.0, 150.0, 300.0, 450.0, 600.0, 400.0, 250.0])
EPOCH = "2024-05-01T00:00:00Z"


def _add_sloping_reach(net: venant.Network, name: str, bed_high: float, bed_low: float, cells: int) -> None:
    bed = np.linspace(bed_high, bed_low, cells)
    net.add_reach(name, dx=200.0, bed=bed, width=30.0, side_slope=2.0, manning=0.03, initial_stage=bed + 2.0)


def _single_reach(epoch: str | None = None) -> venant.Network:
    """A 4 km reach with a gauge on the center of cell 10. The caller adds both boundaries."""
    net = venant.Network(epoch=epoch)
    _add_sloping_reach(net, "main", 5.0, 4.0, 20)
    net.add_gauge("mid", "main", distance_m=2100.0)
    return net


def _steady_reach(inflow: float = 150.0) -> venant.Network:
    """`_single_reach` with constant inflow and a normal-depth outlet."""
    net = _single_reach()
    net.add_pulse_boundary("main", "left", "discharge", base=inflow)
    net.add_normal_boundary("main", "right", slope=2.5e-4)
    return net


def _gated_reaches() -> venant.Network:
    """Two 2 km reaches at constant inflow. The caller joins `up` to `dn` with a structure."""
    net = venant.Network()
    _add_sloping_reach(net, "up", 5.0, 4.5, 10)
    _add_sloping_reach(net, "dn", 4.5, 4.0, 10)
    net.add_pulse_boundary("up", "left", "discharge", base=150.0)
    net.add_normal_boundary("dn", "right", slope=2.5e-4)
    net.add_gauge("mid", "up", distance_m=1500.0)
    return net


def _discharge_pulse_network(epoch: str | None = None) -> venant.Network:
    net = _single_reach(epoch)
    net.add_pulse_boundary("main", "left", "discharge", base=150.0, amplitude=400.0, start=450.0, duration=1800.0)
    net.add_normal_boundary("main", "right", slope=2.5e-4)
    return net


def _series_inflow_network(inflow: np.ndarray) -> venant.Network:
    net = _single_reach()
    net.add_series_boundary("main", "left", "discharge", times=SERIES_TIMES_S, values=inflow)
    net.add_normal_boundary("main", "right", slope=2.5e-4)
    return net


def _boundary_series_network() -> venant.Network:
    net = _single_reach()
    net.add_series_boundary("main", "left", "discharge", times=SERIES_TIMES_S, values=SERIES_INFLOW)
    outlet_stage = np.array([6.0, 6.0, 6.1, 6.3, 6.5, 6.4, 6.2])
    net.add_series_boundary("main", "right", "stage", times=SERIES_TIMES_S, values=outlet_stage)
    return net


def _outlet_slope_pulse_network() -> venant.Network:
    net = _single_reach()
    net.add_pulse_boundary("main", "left", "discharge", base=150.0)
    net.add_normal_boundary("main", "right", slope=2.5e-4, amplitude=-1.5e-4, start=450.0, duration=1800.0)
    net.add_gauge("low", "main", distance_m=3500.0)
    return net


def _lateral_inflow_network() -> venant.Network:
    """A lateral series spread over three cells, which share one span of samples, and a point pulse."""
    net = _steady_reach()
    net.add_lateral_series(
        "main",
        times=np.array([0.0, 600.0, 1200.0, 1800.0]),
        values=np.array([0.0, 0.0, 200.0, 50.0]),
        start_m=800.0,
        end_m=1400.0,
    )
    net.add_lateral_pulse("main", base=5.0, amplitude=100.0, start=600.0, duration=900.0, distance_m=1700.0)
    return net


def _gate_schedule_network() -> venant.Network:
    net = _gated_reaches()
    net.add_gate(
        "up",
        "dn",
        crest=4.5,
        width=25.0,
        times=np.array([0.0, 600.0, 1200.0, 1800.0]),
        openings=np.array([1.5, 1.5, 0.4, 0.4]),
    )
    return net


def _gate_pulse_network() -> venant.Network:
    net = _gated_reaches()
    net.add_gate("up", "dn", crest=4.5, width=25.0, opening=1.2, amplitude=-0.9, start=450.0, duration=1800.0)
    return net


def _pump_speed_pulse_network() -> venant.Network:
    net = _gated_reaches()
    net.add_pump(
        "up", "dn", intake_elevation=4.6, capacity=150.0, speed=1.0, amplitude=-0.8, start=450.0, duration=1800.0
    )
    return net


def _growing_breach_network() -> venant.Network:
    net = _steady_reach(inflow=260.0)
    curve = venant.StorageCurve(elevations=np.array([3.0, 12.0]), volumes=np.array([0.0, 4.0e6]))
    net.add_storage_cell("polder", curve=curve, initial_volume=1000.0)
    net.add_levee_link(
        "main",
        "polder",
        crest=7.2,
        width=0.0,
        distance_m=1100.0,
        kind="breach",
        final_crest=5.2,
        final_width=40.0,
        breach_start=300.0,
        breach_duration=1200.0,
    )
    return net


def _curves_beside_a_pulse_network() -> venant.Network:
    """A discharge pulse on a network whose other tables hold coordinates that are not times.

    The rating curve, the pump head curve, the gate's sensor control curve and the storage curve all live in the
    sample table that time series use, and a culvert link keeps its roughness in the field a breach uses for its
    start time. A hot start has to move the pulse and leave every one of them alone.
    """
    net = venant.Network()
    _add_sloping_reach(net, "up", 5.0, 4.5, 10)
    _add_sloping_reach(net, "dn", 4.5, 4.0, 10)
    net.add_pulse_boundary("up", "left", "discharge", base=150.0, amplitude=300.0, start=450.0, duration=1800.0)
    net.add_rating_boundary(
        "dn", "right", stages=np.array([4.0, 5.0, 6.0, 8.0]), discharges=np.array([0.0, 40.0, 150.0, 600.0])
    )
    net.add_pump(
        "up", "dn", intake_elevation=4.6, heads=np.array([0.0, 1.0, 3.0]), discharges=np.array([120.0, 90.0, 20.0])
    )
    net.add_gate(
        "up",
        "dn",
        crest=4.5,
        width=20.0,
        sensor=("up", 1500.0),
        control_stages=np.array([6.0, 7.5]),
        control_values=np.array([0.3, 1.6]),
    )
    curve = venant.StorageCurve(elevations=np.array([3.0, 12.0]), volumes=np.array([0.0, 4.0e6]))
    net.add_storage_cell("polder", curve=curve, initial_volume=1000.0)
    net.add_levee_link("up", "polder", crest=5.6, width=3.0, distance_m=900.0, kind="culvert", opening=1.2)
    net.add_gauge("mid", "up", distance_m=1500.0)
    return net


def _solve(net: venant.Network, duration: float) -> venant.Result:
    return net.solve(duration=duration, sample_interval=SAMPLE_S, backend="cpu", scheme="second")


def _warm_started_flood_reach() -> venant.Network:
    """20 km trapezoidal reach, warm-started at 150 m^3/s, with a 500 m^3/s flood pulse from 1 h to 5 h."""
    bed = np.linspace(5.0, 0.0, 100)
    net = venant.Network()
    net.add_reach("main", dx=200.0, bed=bed, width=50.0, side_slope=2.0, manning=0.030, initial_stage=bed + 2.0)
    net.add_pulse_boundary("main", "left", "discharge", base=150.0, amplitude=500.0, start=3600.0, duration=14400.0)
    net.add_normal_boundary("main", "right", slope=2.5e-4)
    net.add_gauge("mid", "main", distance_m=10000.0)
    net.warm_start()
    return net


def test_hot_start_continues_the_forcing_where_the_first_run_stopped() -> None:
    """Two hours, `set_state_from_result`, two more hours must equal four continuous hours.

    The pulse starts at 1 h, so the hand-over at 2 h falls on its rising limb. At 2489a71 the second leg restarted
    the forcing clock at zero and replayed the first two hours of the hydrograph: mid-reach stage ran up to 2.16 m
    and discharge up to 350 m^3/s below the continuous run.
    """

    def run(net: venant.Network, hours: float) -> venant.Result:
        return net.solve(duration=hours * 3600.0, sample_interval=600.0, backend="cpu", scheme="second")

    continuous = run(_warm_started_flood_reach(), 4.0)

    net = _warm_started_flood_reach()
    first_leg = run(net, 2.0)
    net.set_state_from_result(first_leg)
    second_leg = run(net, 2.0)

    second_half = slice(len(first_leg.stage) - 1, None)
    stage_gap = float(np.max(np.abs(second_leg.stage[:, 0] - continuous.stage[second_half, 0])))
    discharge_gap = float(np.max(np.abs(second_leg.discharge[:, 0] - continuous.discharge[second_half, 0])))
    assert stage_gap < 1e-9
    assert discharge_gap < 1e-7


@pytest.mark.parametrize(
    "build",
    [
        _discharge_pulse_network,
        _boundary_series_network,
        _outlet_slope_pulse_network,
        _lateral_inflow_network,
        _gate_schedule_network,
        _gate_pulse_network,
        _pump_speed_pulse_network,
        _growing_breach_network,
        _curves_beside_a_pulse_network,
    ],
    ids=[
        "discharge_pulse",
        "discharge_and_stage_series",
        "outlet_slope_pulse",
        "lateral_series_and_pulse",
        "gate_opening_series",
        "gate_opening_pulse",
        "pump_speed_pulse",
        "breach_growth",
        "curves_beside_a_pulse",
    ],
)
def test_hot_start_continues_every_time_dependent_input(build: Callable[[], venant.Network]) -> None:
    """900 s, `set_state_from_result`, 900 s more must equal 1800 continuous seconds for every input that varies.

    The hand-off falls on a sample time of the continuous run, so both runs take the same steps and agree to
    roundoff. Handing over the same state with the clock put back to zero replays the first 900 s of forcing and
    ends at least 0.1 m from the continuous run. That replay is what every hot start did before the network
    carried a start time.
    """
    continuous = _solve(build(), 2.0 * HANDOFF_S)

    net = build()
    first_leg = _solve(net, HANDOFF_S)
    net.set_state_from_result(first_leg)
    second_leg = _solve(net, HANDOFF_S)

    seam = len(first_leg.times) - 1
    assert net.start_time == HANDOFF_S
    np.testing.assert_array_equal(second_leg.times, continuous.times[seam:])
    np.testing.assert_allclose(second_leg.stage, continuous.stage[seam:], rtol=0.0, atol=1e-9)
    np.testing.assert_allclose(second_leg.discharge, continuous.discharge[seam:], rtol=0.0, atol=1e-7)
    np.testing.assert_allclose(second_leg.final_area, continuous.final_area, rtol=0.0, atol=1e-8)
    np.testing.assert_allclose(second_leg.final_discharge, continuous.final_discharge, rtol=0.0, atol=1e-7)
    np.testing.assert_allclose(second_leg.storage_volume, continuous.storage_volume[seam:], rtol=0.0, atol=1e-6)

    net.set_state_from_result(first_leg, start_time=0.0)
    replayed = _solve(net, HANDOFF_S)
    replay_gap = float(np.max(np.abs(replayed.stage - continuous.stage[seam:])))
    assert replay_gap > 0.1


def test_start_time_zero_restarts_the_clock_on_the_handed_over_state() -> None:
    """`start_time=0.0` keeps the handed-over state and evaluates the forcing from its beginning.

    The reference is a newly built network, whose clock is at zero, assembled into a case that then receives the
    first leg's end state. The gauge sits on a cell center, so raw and network gauge columns are the same numbers.
    """
    net = _discharge_pulse_network()
    first_leg = _solve(net, HANDOFF_S)
    net.set_state_from_result(first_leg, start_time=0.0)
    restarted = _solve(net, HANDOFF_S)

    case = _discharge_pulse_network().to_case()
    case.initial["area"] = first_leg.final_area
    case.initial["discharge"] = first_leg.final_discharge
    reference = venant.solve(case, duration=HANDOFF_S, sample_interval=SAMPLE_S, backend="cpu", scheme="second")

    assert net.start_time == 0.0
    np.testing.assert_array_equal(restarted.times, reference.times)
    np.testing.assert_array_equal(restarted.stage, reference.stage)
    np.testing.assert_array_equal(restarted.discharge, reference.discharge)


def test_hot_start_clock_accumulates_over_chained_legs() -> None:
    """Three legs joined end to end report one time axis and match the single run."""
    continuous = _solve(_discharge_pulse_network(), 1800.0)

    net = _discharge_pulse_network()
    legs: list[venant.Result] = []
    for expected_start in (0.0, 600.0, 1200.0):
        assert net.start_time == expected_start
        legs.append(_solve(net, 600.0))
        net.set_state_from_result(legs[-1])
    assert net.start_time == 1800.0

    times = np.concatenate([legs[0].times, legs[1].times[1:], legs[2].times[1:]])
    stage = np.concatenate([legs[0].stage, legs[1].stage[1:], legs[2].stage[1:]])
    np.testing.assert_array_equal(times, continuous.times)
    np.testing.assert_allclose(stage, continuous.stage, rtol=0.0, atol=1e-9)


@pytest.mark.parametrize(
    ("sample_interval", "expected_times"),
    [
        (300.0, [0.0, 300.0, 600.0, 900.0, 1000.0]),
        (700.0, [0.0, 700.0, 1000.0]),
        (2500.0, [0.0, 1000.0]),
    ],
)
def test_last_sample_time_is_the_end_of_the_run(sample_interval: float, expected_times: list[float]) -> None:
    """A result's last sample is the end of its run whatever the sample interval, so it can serve as the clock."""
    np.testing.assert_array_equal(venant.sample_times(1000.0, sample_interval), expected_times)

    net = _discharge_pulse_network()
    result = net.solve(duration=1000.0, sample_interval=sample_interval, backend="cpu", scheme="second")
    net.set_state_from_result(result)
    assert net.start_time == 1000.0


def test_hot_start_vjp_differentiates_the_continued_leg() -> None:
    """The adjoint of a second leg sees the forcing its forward run saw.

    Inflow is a series with a sample every 300 s and the leg covers 900 s to 1800 s. Samples at 0, 300 and 600 s
    cannot reach it, so their gradients are exactly zero. With the clock replayed from zero, the samples at 1200,
    1500 and 1800 s would be the ones to drop out. The sample at 1500 s is checked against central differences.
    """
    first_leg = _solve(_series_inflow_network(SERIES_INFLOW), HANDOFF_S)

    def second_leg_network(inflow: np.ndarray) -> venant.Network:
        net = _series_inflow_network(inflow)
        net.set_state_from_result(first_leg)
        return net

    def summed_stage(inflow: np.ndarray) -> float:
        return float(np.sum(_solve(second_leg_network(inflow), HANDOFF_S).stage))

    net = second_leg_network(SERIES_INFLOW)
    forward = _solve(net, HANDOFF_S)
    vjp = net.vjp(
        duration=HANDOFF_S,
        sample_interval=SAMPLE_S,
        backend="cpu",
        scheme="second",
        cotangent_stage=np.ones_like(forward.stage),
    )

    np.testing.assert_array_equal(vjp.forward.times, forward.times)
    np.testing.assert_array_equal(vjp.forward.stage, forward.stage)
    assert vjp.d_boundary_samples.shape == SERIES_INFLOW.shape
    np.testing.assert_array_equal(vjp.d_boundary_samples[:3], 0.0)
    assert np.all(vjp.d_boundary_samples[3:6] > 1.0e-3)

    step = 1.0e-2
    bump = np.zeros_like(SERIES_INFLOW)
    bump[5] = step
    central_difference = (summed_stage(SERIES_INFLOW + bump) - summed_stage(SERIES_INFLOW - bump)) / (2.0 * step)
    assert vjp.d_boundary_samples[5] == pytest.approx(central_difference, rel=1.0e-6)


def test_ensembles_follow_the_hot_start_clock() -> None:
    """Sweeps and packed ensembles of a hot-started network continue its clock and match the single solve."""
    first_leg = _solve(_discharge_pulse_network(), HANDOFF_S)
    net = _discharge_pulse_network()
    twin = _discharge_pulse_network()
    net.set_state_from_result(first_leg)
    twin.set_state_from_result(first_leg)
    alone = _solve(net, HANDOFF_S)

    sweep = venant.sweep_ensemble(
        net, {"manning_scale": [1.0]}, duration=HANDOFF_S, sample_interval=SAMPLE_S, backend="cpu", scheme="second"
    )
    pair = venant.solve_ensemble(
        [net, twin], duration=HANDOFF_S, sample_interval=SAMPLE_S, backend="cpu", scheme="second"
    )
    for ensemble in (sweep, pair):
        np.testing.assert_array_equal(ensemble.times, alone.times)
        np.testing.assert_allclose(ensemble.results[-1].stage, alone.stage, rtol=0.0, atol=1e-9)

    with pytest.raises(ValueError, match="same start_time"):
        venant.solve_ensemble(
            [net, _discharge_pulse_network()],
            duration=HANDOFF_S,
            sample_interval=SAMPLE_S,
            backend="cpu",
            scheme="second",
        )


def test_inspect_checks_series_coverage_from_the_start_time() -> None:
    """After a hand-over at 900 s, a series that ends at 1800 s covers a 900 s run and not a 1200 s one."""
    net = _series_inflow_network(SERIES_INFLOW)
    net.set_state_from_result(_solve(net, HANDOFF_S))

    def coverage_errors(duration: float) -> list[venant.Diagnostic]:
        return [d for d in net.inspect(duration=duration) if d.code == "boundary_series_coverage"]

    assert coverage_errors(900.0) == []
    too_long = coverage_errors(1200.0)
    assert len(too_long) == 1
    assert "does not span [900, 2100] s" in too_long[0].message
    with pytest.raises(ValueError, match="must cover the simulation time"):
        _solve(net, 1200.0)


def test_hot_start_clock_survives_table_and_bundle_round_trips(tmp_path: Path) -> None:
    net = _growing_breach_network()
    net.set_state_from_result(_solve(net, HANDOFF_S))
    expected = _solve(net, HANDOFF_S)

    from_tables = venant.Network.from_tables(**net.to_tables())
    bundle_dir = net.save(tmp_path / "second_leg")
    from_bundle = venant.Network.load(bundle_dir)

    manifest = json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["start_time_s"] == HANDOFF_S
    for rebuilt in (from_tables, from_bundle):
        assert rebuilt.start_time == HANDOFF_S
        result = _solve(rebuilt, HANDOFF_S)
        np.testing.assert_array_equal(result.times, expected.times)
        np.testing.assert_allclose(result.stage, expected.stage, rtol=0.0, atol=1e-9)
        np.testing.assert_allclose(result.storage_volume, expected.storage_volume, rtol=0.0, atol=1e-6)


def test_cli_solve_continues_a_hot_started_bundle(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """`venant solve` on a bundle saved after a hand-over runs the second leg, not the first one again."""
    net = _discharge_pulse_network()
    net.set_state_from_result(_solve(net, HANDOFF_S))
    expected = _solve(net, HANDOFF_S)
    bundle_dir = net.save(tmp_path / "second_leg")

    exit_code = cli.main(
        [
            "solve",
            str(bundle_dir),
            "--duration",
            str(HANDOFF_S),
            "--sample-interval",
            str(SAMPLE_S),
            "--backend",
            "cpu",
            "--sql",
            "SELECT MIN(time_s) AS first_s, MAX(time_s) AS last_s, MAX(stage_m) AS peak_stage FROM res",
        ]
    )
    assert exit_code == 0
    row = json.loads(capsys.readouterr().out)["query_rows"][0]
    assert (row["first_s"], row["last_s"]) == (HANDOFF_S, 2.0 * HANDOFF_S)
    assert row["peak_stage"] == pytest.approx(float(np.max(expected.stage)), abs=1e-9)


def test_bundle_start_time_is_optional_and_validated(tmp_path: Path) -> None:
    """A network that was never hot-started writes no `start_time_s`, and a manifest without it starts at zero."""
    bundle_dir = _discharge_pulse_network().save(tmp_path / "cold")
    manifest_path = bundle_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert "start_time_s" not in manifest
    assert venant.Network.load(bundle_dir).start_time == 0.0

    manifest["start_time_s"] = 450
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    assert venant.Network.load(bundle_dir).start_time == 450.0

    for bad_value in ("soon", True, float("nan")):
        manifest["start_time_s"] = bad_value
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        with pytest.raises(ValueError, match="start_time_s"):
            venant.Network.load(bundle_dir)


def test_hot_start_clock_and_epochs() -> None:
    """Timestamps continue across a hand-over, and a result on another epoch needs an explicit start time."""
    net = _discharge_pulse_network(EPOCH)
    first_leg = _solve(net, HANDOFF_S)
    net.set_state_from_result(first_leg)
    second_leg = _solve(net, HANDOFF_S)
    first_stamps, second_stamps = first_leg.timestamps, second_leg.timestamps
    assert first_stamps is not None and second_stamps is not None
    assert second_stamps[0] == first_stamps[-1] == np.datetime64("2024-05-01T00:15:00")
    assert second_stamps[-1] == np.datetime64("2024-05-01T00:30:00")

    net.set_state_from_result(first_leg, start_time="2024-05-01T00:10:00Z")
    assert net.start_time == 600.0
    net.set_state_from_result(first_leg, start_time=first_stamps[-1])
    assert net.start_time == HANDOFF_S

    next_day = _discharge_pulse_network("2024-05-02T00:00:00Z")
    without_epoch = _discharge_pulse_network()
    for other in (next_day, without_epoch):
        state_before = other.to_case().initial.copy()
        with pytest.raises(ValueError, match="differs from network epoch"):
            other.set_state_from_result(first_leg)
        assert other.start_time == 0.0
        np.testing.assert_array_equal(other.to_case().initial, state_before)
    next_day.set_state_from_result(first_leg, start_time=first_stamps[-1])
    assert next_day.start_time == HANDOFF_S - 86400.0


def test_start_time_argument_validation() -> None:
    net = _discharge_pulse_network()
    first_leg = _solve(net, HANDOFF_S)
    state_before = net.to_case().initial.copy()

    with pytest.raises(ValueError, match="network has no epoch"):
        net.set_state_from_result(first_leg, start_time="2024-05-01T00:10:00Z")
    with pytest.raises(ValueError, match="start_time must be finite"):
        net.set_state_from_result(first_leg, start_time=float("inf"))
    with pytest.raises(TypeError, match="start_time must be numeric seconds"):
        net.set_state_from_result(first_leg, start_time=True)
    with pytest.raises(ValueError, match="must end in a finite sample time"):
        net.set_state_from_result(replace(first_leg, times=np.empty(0)))
    with pytest.raises(AttributeError):
        setattr(net, "start_time", HANDOFF_S)

    assert net.start_time == 0.0
    np.testing.assert_array_equal(net.to_case().initial, state_before)


def test_warm_start_defaults_to_the_start_time(tmp_path: Path) -> None:
    """After a hand-over, `warm_start()` builds the steady state for the forcing at the clock, not at zero.

    The pulse carries 375 m^3/s at the 900 s hand-over and 150 m^3/s at zero, so the steady discharge tells the two
    apart. `venant warm-start` follows the bundle's start time in the same way, and neither moves the clock.
    """
    first_leg = _solve(_discharge_pulse_network(), HANDOFF_S)

    def hot_started() -> venant.Network:
        net = _discharge_pulse_network()
        net.set_state_from_result(first_leg)
        return net

    by_default, at_the_clock, at_zero = hot_started(), hot_started(), hot_started()
    by_default.warm_start()
    at_the_clock.warm_start(t0=HANDOFF_S)
    at_zero.warm_start(t0=0.0)

    assert by_default.start_time == HANDOFF_S
    np.testing.assert_array_equal(by_default.to_case().initial, at_the_clock.to_case().initial)
    np.testing.assert_allclose(by_default.to_case().initial["discharge"], 375.0, rtol=1e-9)
    np.testing.assert_allclose(at_zero.to_case().initial["discharge"], 150.0, rtol=1e-9)

    bundle_dir = hot_started().save(tmp_path / "second_leg")
    for label, time_args, steady_discharge in (("default", [], 375.0), ("zero", ["--t0", "0"], 150.0)):
        warm_dir = tmp_path / f"warm_{label}"
        assert cli.main(["warm-start", str(bundle_dir), "--out", str(warm_dir), *time_args]) == 0
        warmed = venant.Network.load(warm_dir)
        assert warmed.start_time == HANDOFF_S
        np.testing.assert_allclose(warmed.to_case().initial["discharge"], steady_discharge, rtol=1e-9)


def test_final_profile_parametric_and_tabulated_duckdb_exports() -> None:
    xs = venant.CrossSection.from_transect(
        np.array([0.0, 20.0, 30.0, 50.0, 60.0, 80.0]),
        np.array([6.0, 4.0, 0.0, 0.0, 4.0, 6.0]),
        manning=(0.06, 0.03, 0.06),
        banks=(20.0, 60.0),
    )
    net = venant.Network()
    bed_a = np.linspace(3.0, 2.5, 10)
    bed_b = np.linspace(2.5, 2.0, 10)
    net.add_reach(
        "trap",
        dx=150.0,
        bed=bed_a,
        width=25.0,
        side_slope=2.0,
        manning=0.03,
        storage_depth=2.5,
        storage_slope=10.0,
        initial_stage=bed_a + 2.0,
    )
    net.add_reach("survey", dx=150.0, bed=bed_b, section=xs, initial_stage=bed_b + 2.0)
    net.add_link("trap", "survey")
    net.add_pulse_boundary("trap", "left", "discharge", base=120.0, amplitude=0.0)
    net.add_normal_boundary("survey", "right", slope=3.3e-4)
    net.add_gauge("g_trap", "trap", distance_m=750.0)
    net.add_gauge("g_surv", "survey", distance_m=750.0)

    res = net.solve(duration=600.0, sample_interval=300.0, backend="cpu", scheme="second")
    prof = res.final_profile(net)

    assert len(prof) == 20
    assert prof.time_s == pytest.approx(600.0)
    assert list(prof.reach[:10]) == ["trap"] * 10
    assert list(prof.reach[10:]) == ["survey"] * 10
    assert prof.distance_m[0] == pytest.approx(75.0)
    assert prof.distance_m[9] == pytest.approx(1425.0)
    assert np.all(prof.depth_m > 0.0)
    assert np.all(prof.stage_m == pytest.approx(prof.bed_m + prof.depth_m))
    assert np.all(prof.froude > 0.0)
    assert "Profile(reaches=2, cells=20" in repr(prof)

    # Tabular & DuckDB zero-copy query round-trip
    tbl = prof.to_arrow()
    assert tbl.num_rows == 20
    assert "froude" in tbl.column_names
    df = prof.to_dataframe()
    assert len(df) == 20
    pl_df = prof.to_polars()
    assert pl_df.height == 20

    con = duckdb.connect()
    try:
        rows = con.sql(
            "SELECT reach, COUNT(*) AS n, MAX(stage_m) AS max_z FROM prof GROUP BY reach ORDER BY reach"
        ).fetchall()
    finally:
        con.close()
    assert [(r[0], r[1]) for r in rows] == [("survey", 10), ("trap", 10)]

    # Mismatched network raises ValueError
    other_net = venant.Network()
    other_net.add_reach("only", cells=5, dx=100.0, bed=0.0, width=10.0, manning=0.03, initial_stage=1.0)
    with pytest.raises(ValueError, match="does not match network cell count"):
        res.final_profile(other_net)


def test_network_summary_and_reprs() -> None:
    empty = venant.Network()
    empty_s = empty.summary()
    assert empty_s["reaches"] == 0
    assert empty_s["cells"] == 0
    assert empty_s["min_dx_m"] == 0.0
    assert "Network(reaches=0, cells=0" in repr(empty)

    net = _make_two_reach_storage_network()
    s = net.summary()
    assert s["reaches"] == 2
    assert s["cells"] == 40
    assert s["total_length_m"] == pytest.approx(8000.0)
    assert s["min_dx_m"] == pytest.approx(200.0)
    assert s["max_dx_m"] == pytest.approx(200.0)
    assert s["serial_links"] == 1
    assert s["storage_cells"] == 1
    assert s["storage_links"] == 1
    assert s["gauges"] == 2
    assert "Network(reaches=2, cells=40, length=8.00 km, dx=200 m, storage=1, gauges=2)" == repr(net)

    res = net.solve(duration=120.0, sample_interval=60.0, backend="cpu", scheme="second")
    assert "Result(device=" in repr(res)
    assert "storage=1" in repr(res)

    ens = venant.sweep_ensemble(
        net,
        {"run_id": ["a", "b"], "manning_scale": [0.9, 1.1]},
        duration=120.0,
        sample_interval=60.0,
        backend="cpu",
        scheme="second",
    )
    assert "EnsembleResult(members=2," in repr(ens)


def test_cli_doctor_and_sweep(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    # doctor command
    rc_doc = cli.main(["doctor"])
    assert rc_doc == 0
    doc_payload = json.loads(capsys.readouterr().out)
    assert doc_payload["ok"] is True
    assert "cpu" in doc_payload["available_backends"]

    # Save bundle + test CSV, JSON, and Parquet sweep inputs
    net = _make_two_reach_storage_network(constant_q=260.0)
    bundle_dir = net.save(tmp_path / "bundle")

    csv_path = tmp_path / "params.csv"
    csv_path.write_text("run_id,manning_scale\nlow_n,0.85\nhigh_n,1.15\n", encoding="utf-8")
    out_pq = tmp_path / "ens.parquet"
    rc_csv = cli.main(
        [
            "sweep",
            str(bundle_dir),
            str(csv_path),
            "--duration",
            "2400",
            "--sample-interval",
            "800",
            "--backend",
            "cpu",
            "--cpu-threads",
            "2",
            "--output",
            str(out_pq),
            "--sql",
            "SELECT run_id, MAX(stage_m) AS peak_stage FROM ens WHERE time_s > 0 GROUP BY run_id ORDER BY run_id",
        ]
    )
    assert rc_csv == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload["members"] == 2
    assert payload["run_ids"] == ["low_n", "high_n"]
    assert out_pq.is_file()
    assert pq.read_table(out_pq).num_rows == 2 * 4 * 2  # 2 runs x 4 times x 2 gauges
    qrows = {r["run_id"]: r["peak_stage"] for r in payload["query_rows"]}
    assert qrows["high_n"] > qrows["low_n"]

    # JSON parameter table
    json_path = tmp_path / "params.json"
    json_path.write_text(json.dumps([{"run_id": "j1", "manning_scale": 1.0}]), encoding="utf-8")
    rc_json = cli.main(
        ["sweep", str(bundle_dir), str(json_path), "--duration", "60", "--sample-interval", "60", "--backend", "cpu"]
    )
    assert rc_json == 0
    assert json.loads(capsys.readouterr().out)["run_ids"] == ["j1"]

    # Parquet parameter table
    pq_params = tmp_path / "params.parquet"
    pq.write_table(pa.table({"run_id": ["p1"], "manning_scale": [1.0]}), pq_params)
    rc_pq = cli.main(
        ["sweep", str(bundle_dir), str(pq_params), "--duration", "60", "--sample-interval", "60", "--backend", "cpu"]
    )
    assert rc_pq == 0
    assert json.loads(capsys.readouterr().out)["run_ids"] == ["p1"]

    # Error handling: unsupported extension
    bad_ext = tmp_path / "params.txt"
    bad_ext.write_text("run_id,manning_scale\na,1.0\n", encoding="utf-8")
    rc_bad = cli.main(["sweep", str(bundle_dir), str(bad_ext), "--duration", "60", "--sample-interval", "60"])
    assert rc_bad == 1
    assert json.loads(capsys.readouterr().out)["ok"] is False


def test_cli_sweep_warm_start_matches_the_python_keyword(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """`venant sweep --warm-start` runs `sweep_ensemble(..., warm_start=True)`; without it members share the state."""
    bundle_dir = _make_two_reach_storage_network(constant_q=260.0).save(tmp_path / "bundle")
    csv_path = tmp_path / "params.csv"
    csv_path.write_text("run_id,manning_scale\nlow_n,0.85\nhigh_n,1.15\n", encoding="utf-8")
    params = {"run_id": ["low_n", "high_n"], "manning_scale": [0.85, 1.15]}

    stages: dict[bool, np.ndarray] = {}
    for warm_start in (False, True):
        out_pq = tmp_path / f"ens_{warm_start}.parquet"
        argv = ["sweep", str(bundle_dir), str(csv_path), "--duration", "1200", "--sample-interval", "600"]
        argv += ["--backend", "cpu", "--output", str(out_pq), *(["--warm-start"] if warm_start else [])]
        assert cli.main(argv) == 0
        assert json.loads(capsys.readouterr().out)["ok"] is True
        expected = venant.sweep_ensemble(
            venant.Network.load(bundle_dir),
            params,
            duration=1200.0,
            sample_interval=600.0,
            warm_start=warm_start,
            backend="cpu",
        )
        stages[warm_start] = pq.read_table(out_pq)["stage_m"].to_numpy()
        np.testing.assert_array_equal(stages[warm_start], expected.to_arrow()["stage_m"].to_numpy())

    assert float(np.max(np.abs(stages[True] - stages[False]))) > 0.01
