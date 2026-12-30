"""Physics, discrete adjoint, warm-start, bundle I/O, and ensemble tests for Structures v2 + RTC."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

import venant


def _two_reach_net(
    *,
    n_cells: int = 12,
    dx: float = 50.0,
    bed_up: float = 1.0,
    bed_dn: float = 0.0,
    stage_up: float = 3.0,
    stage_dn: float = 1.5,
    width: float = 10.0,
    manning: float = 0.025,
    q_in: float | None = None,
    stage_left: float | None = None,
    stage_right: float | None = None,
) -> venant.Network:
    net = venant.Network()
    net.add_reach(
        "up",
        dx=dx,
        bed=np.full(n_cells, bed_up),
        width=width,
        manning=manning,
        initial_stage=stage_up,
    )
    net.add_reach(
        "dn",
        dx=dx,
        bed=np.full(n_cells, bed_dn),
        width=width,
        manning=manning,
        initial_stage=stage_dn,
    )
    if q_in is not None:
        net.add_pulse_boundary("up", "left", "discharge", base=q_in)
    elif stage_left is not None:
        net.add_pulse_boundary("up", "left", "stage", base=stage_left)
    else:
        net.add_wall("up", "left")

    if stage_right is not None:
        net.add_pulse_boundary("dn", "right", "stage", base=stage_right)
    else:
        net.add_wall("dn", "right")

    net.add_gauge("g_up", "up", distance_m=(n_cells - 1) * dx)
    net.add_gauge("g_dn", "dn", distance_m=dx)
    return net


# ---------------------------------------------------------------------------
# 1. Culverts (box & circular, inlet + outlet control, sloped lake-at-rest)
# ---------------------------------------------------------------------------


def test_culvert_sloped_lake_at_rest() -> None:
    """Sloped circular and box culverts preserve flat lake-at-rest both above and below sill."""
    for stage in (1.2, 2.8):
        for circular in (False, True):
            net = _two_reach_net(bed_up=1.0, bed_dn=0.4, stage_up=stage, stage_dn=stage)
            if circular:
                net.add_culvert("up", "dn", invert_up=1.5, invert_dn=0.8, diameter=1.6, length=25.0, barrels=2)
            else:
                net.add_culvert("up", "dn", invert_up=1.5, invert_dn=0.8, span=2.0, height=1.2, length=25.0, barrels=2)
            res = net.solve(duration=600.0, sample_interval=120.0, backend="cpu", scheme="second")
            assert np.max(np.abs(res.stage - stage)) < 1e-11
            assert np.max(np.abs(res.discharge)) < 1e-11


def test_culvert_outlet_friction_and_multi_barrel_and_reverse() -> None:
    """Long rough culvert conveys less than short smooth one; multi-barrel scales; reverse flow works."""
    q_vals: list[float] = []
    for length, manning, barrels in ((5.0, 0.012, 1), (120.0, 0.030, 1), (120.0, 0.030, 3)):
        net = _two_reach_net(bed_up=0.0, bed_dn=0.0, stage_up=3.2, stage_dn=1.0, stage_left=3.2, stage_right=1.0)
        net.add_culvert(
            "up",
            "dn",
            invert_up=0.0,
            invert_dn=0.0,
            diameter=1.4,
            length=length,
            manning=manning,
            barrels=barrels,
        )
        res = net.solve(duration=900.0, sample_interval=300.0, backend="cpu", scheme="second")
        q_vals.append(float(res.discharge[-1, 1]))
    q_short_1, q_long_1, q_long_3 = q_vals
    assert q_short_1 > q_long_1 > 0.0
    assert q_long_3 > 2.0 * q_long_1

    # Reverse flow when downstream stage exceeds upstream stage.
    net_rev = _two_reach_net(bed_up=0.0, bed_dn=0.0, stage_up=1.0, stage_dn=2.8, stage_left=1.0, stage_right=2.8)
    net_rev.add_culvert("up", "dn", invert_up=0.0, span=2.5, height=1.5, length=20.0)
    res_rev = net_rev.solve(duration=600.0, sample_interval=200.0, backend="cpu", scheme="second")
    assert float(res_rev.discharge[-1, 0]) < -1.0


# ---------------------------------------------------------------------------
# 2. Bridges (free opening, pier loss, pressure flow, deck overtopping)
# ---------------------------------------------------------------------------


def test_bridge_pier_loss_pressure_and_deck_overtopping() -> None:
    """Bridge preserves lake-at-rest, reduces flow with pier loss, and adds deck overflow above deck crest."""
    # Lake at rest
    net_lar = _two_reach_net(bed_up=0.0, bed_dn=0.0, stage_up=2.5, stage_dn=2.5)
    net_lar.add_bridge("up", "dn", bed_elevation=0.0, width=6.0, low_chord=3.0, deck_crest=3.6, deck_width=10.0)
    res_lar = net_lar.solve(duration=400.0, sample_interval=100.0, backend="cpu", scheme="second")
    assert np.max(np.abs(res_lar.stage - 2.5)) < 1e-11
    assert np.max(np.abs(res_lar.discharge)) < 1e-11

    # Pier loss reduces free-surface conveyance
    q_pier: list[float] = []
    for k_pier in (0.0, 2.0):
        net = _two_reach_net(bed_up=0.0, bed_dn=0.0, stage_up=2.4, stage_dn=1.6, stage_left=2.4, stage_right=1.6)
        net.add_bridge("up", "dn", bed_elevation=0.0, width=6.0, low_chord=3.5, pier_loss=k_pier)
        res = net.solve(duration=600.0, sample_interval=200.0, backend="cpu", scheme="second")
        q_pier.append(float(res.discharge[-1, 1]))
    assert q_pier[0] > q_pier[1] > 0.0

    # Submerged low chord + road deck overtopping adds extra discharge vs no deck overtopping
    q_over: list[float] = []
    for deck_width in (0.0, 12.0):
        net = _two_reach_net(bed_up=0.0, bed_dn=0.0, stage_up=4.6, stage_dn=2.0, stage_left=4.6, stage_right=2.0)
        net.add_bridge(
            "up",
            "dn",
            bed_elevation=0.0,
            width=5.0,
            low_chord=2.8,
            deck_crest=3.4,
            deck_width=deck_width,
            pier_loss=0.3,
        )
        res = net.solve(duration=600.0, sample_interval=200.0, backend="cpu", scheme="second")
        q_over.append(float(res.discharge[-1, 1]))
    assert q_over[1] > q_over[0] > 0.0


# ---------------------------------------------------------------------------
# 3. Pumps (uphill lift, Q(dH) curve, intake shutoff, time pulse)
# ---------------------------------------------------------------------------


def test_pump_uphill_lift_head_curve_and_intake_shutoff() -> None:
    """Pump lifts water uphill against gravity, respects Q(dH) head curve, and shuts off at dry intake."""
    # Uphill pumping from sump (stage 1.5 m) to higher canal (stage 4.0 m) in a closed-wall pair
    net = _two_reach_net(bed_up=0.0, bed_dn=2.5, stage_up=1.5, stage_dn=4.0)
    net.add_pump(
        "up",
        "dn",
        intake_elevation=0.5,
        heads=[0.0, 2.0, 4.0, 6.0],
        discharges=[12.0, 9.0, 4.0, 0.0],
        shutoff_depth=0.25,
    )
    diags = net.inspect(duration=600.0)
    assert not [d for d in diags if d.severity == "error"], diags
    res = net.solve(duration=600.0, sample_interval=150.0, backend="cpu", scheme="second")
    # Sump falls, upper canal rises, and total water mass is conserved!
    assert float(res.stage[-1, 0]) < 1.5 - 0.1
    assert float(res.stage[-1, 1]) > 4.0 + 0.1
    assert abs(res.volume_residual) < 1e-8

    # Low-water intake shutoff: stage_up <= intake_elevation -> zero pumping
    net_dry = _two_reach_net(bed_up=0.0, bed_dn=2.5, stage_up=0.4, stage_dn=4.0)
    net_dry.add_pump("up", "dn", intake_elevation=0.5, capacity=10.0, shutoff_depth=0.2, max_head=6.0)
    res_dry = net_dry.solve(duration=300.0, sample_interval=100.0, backend="cpu", scheme="second")
    assert np.max(np.abs(res_dry.discharge)) < 1e-11
    assert np.max(np.abs(res_dry.stage[:, 1] - 4.0)) < 1e-11


# ---------------------------------------------------------------------------
# 4. Parallel compound structures & port validation
# ---------------------------------------------------------------------------


def test_parallel_compound_dam_and_validation() -> None:
    """Parallel weir + gate + pump sharing (port_a, port_b) sum cleanly and conserve mass."""
    net_single = _two_reach_net(bed_up=0.0, bed_dn=0.0, stage_up=3.2, stage_dn=1.2)
    net_single.add_weir("up", "dn", crest=2.0, width=6.0, name="spillway")
    res_single = net_single.solve(duration=400.0, sample_interval=100.0, backend="cpu", scheme="second")

    net_comp = _two_reach_net(bed_up=0.0, bed_dn=0.0, stage_up=3.2, stage_dn=1.2)
    net_comp.add_weir("up", "dn", crest=2.0, width=6.0, name="spillway")
    net_comp.add_gate("up", "dn", crest=0.5, width=4.0, opening=0.8, name="sluice")
    net_comp.add_pump("up", "dn", intake_elevation=0.2, capacity=5.0, shutoff_depth=0.2, name="booster")
    res_comp = net_comp.solve(duration=400.0, sample_interval=100.0, backend="cpu", scheme="second")

    assert float(res_comp.stage[-1, 1]) > float(res_single.stage[-1, 1]) + 0.05
    assert abs(res_comp.volume_residual) < 1e-8

    case = net_comp.to_case()
    assert list(case.structures["group_count"]) == [3, 0, 0]

    # Reversed orientation on an already-assigned structure pair must fail.
    with pytest.raises(ValueError, match="already assigned"):
        net_comp.add_weir("dn", "up", upstream_end="left", downstream_end="right", crest=2.0, width=4.0)


# ---------------------------------------------------------------------------
# 5. On-device Sensor-Driven RTC (gate + pump + remote sensor)
# ---------------------------------------------------------------------------


def test_sensor_rtc_gate_and_pump() -> None:
    """Remote sensor-RTC gate opens on rising upstream stage; RTC pump drains sump above trigger."""

    # Fixed small gate vs remote-sensor RTC gate responding to incoming flood pulse
    def make_gate_net(use_rtc: bool) -> venant.Network:
        net = venant.Network()
        net.add_reach("up", dx=50.0, bed=np.full(16, 0.0), width=10.0, manning=0.025, initial_stage=2.0)
        net.add_reach("dn", dx=50.0, bed=np.full(12, 0.0), width=10.0, manning=0.025, initial_stage=1.5)
        net.add_pulse_boundary("up", "left", "discharge", base=10.0, amplitude=45.0, start=50.0, duration=400.0)
        net.add_pulse_boundary("dn", "right", "stage", base=1.5)
        if use_rtc:
            net.add_gate(
                "up",
                "dn",
                crest=0.5,
                width=8.0,
                sensor=("up", 250.0),
                control_stages=[2.0, 2.3, 3.2],
                control_values=[0.2, 0.2, 1.8],
                name="rtc_gate",
            )
        else:
            net.add_gate("up", "dn", crest=0.5, width=8.0, opening=0.2, name="fixed_gate")
        net.add_gauge("sensor_g", "up", distance_m=250.0)
        net.add_gauge("dn_g", "dn", distance_m=100.0)
        return net

    res_fixed = make_gate_net(False).solve(duration=800.0, sample_interval=80.0, backend="cpu", scheme="second")
    res_rtc = make_gate_net(True).solve(duration=800.0, sample_interval=80.0, backend="cpu", scheme="second")
    # RTC gate opens as upstream wave arrives, lowering peak upstream stage and raising peak downstream flow.
    assert float(np.max(res_rtc.stage[:, 0])) < float(np.max(res_fixed.stage[:, 0])) - 0.1
    assert float(np.max(res_rtc.discharge[:, 1])) > float(np.max(res_fixed.discharge[:, 1])) + 5.0

    # Sensor-RTC pump: turns ON when sump > 1.8 m, shuts OFF below 1.2 m
    net_p = _two_reach_net(bed_up=0.0, bed_dn=2.0, stage_up=2.2, stage_dn=3.0)
    net_p.add_pump(
        "up",
        "dn",
        intake_elevation=0.3,
        capacity=15.0,
        sensor=("up", 200.0),
        control_stages=[1.2, 1.8],
        control_values=[0.0, 1.0],
        shutoff_depth=0.2,
    )
    res_p = net_p.solve(duration=900.0, sample_interval=150.0, backend="cpu", scheme="second")
    assert float(res_p.stage[-1, 0]) < 1.85
    assert float(res_p.stage[-1, 1]) > 3.2
    assert abs(res_p.volume_residual) < 1e-8


# ---------------------------------------------------------------------------
# 6. Warm-start, Tabular/Bundle Round-Trip, and Ensembles
# ---------------------------------------------------------------------------


def test_warm_start_culvert_bridge_and_compound() -> None:
    """Native steady GVF warm_start converges across culvert, bridge, and parallel weir+gate."""
    net = venant.Network()
    net.add_reach("r1", dx=50.0, bed=np.linspace(1.2, 1.0, 10), width=10.0, manning=0.025, initial_stage=3.5)
    net.add_reach("r2", dx=50.0, bed=np.linspace(0.9, 0.7, 10), width=10.0, manning=0.025, initial_stage=3.0)
    net.add_reach("r3", dx=50.0, bed=np.linspace(0.6, 0.4, 10), width=10.0, manning=0.025, initial_stage=2.5)
    net.add_reach("r4", dx=50.0, bed=np.linspace(0.4, 0.2, 10), width=10.0, manning=0.025, initial_stage=2.0)
    net.add_pulse_boundary("r1", "left", "discharge", base=18.0)
    net.add_pulse_boundary("r4", "right", "stage", base=2.0)
    net.add_culvert("r1", "r2", invert_up=1.0, invert_dn=0.9, diameter=2.0, length=20.0, barrels=2)
    net.add_bridge("r2", "r3", bed_elevation=0.65, width=7.0, low_chord=3.2, pier_loss=0.25)
    net.add_weir("r3", "r4", crest=1.6, width=6.0, name="w_main")
    net.add_gate("r3", "r4", crest=0.6, width=4.0, opening=0.8, name="g_aux")
    net.add_gauge("g1", "r1", distance_m=250.0)
    net.add_gauge("g4", "r4", distance_m=250.0)

    net.warm_start()
    res = net.solve(duration=600.0, sample_interval=200.0, backend="cpu", scheme="second")
    # Steady warm-start should stay close to initial discharge everywhere.
    assert abs(float(res.discharge[-1, 0]) - 18.0) < 0.5
    assert abs(float(res.discharge[-1, 1]) - 18.0) < 0.5


def test_bundle_roundtrip_and_ensemble_structures_v2(tmp_path: Path) -> None:
    """Save/load Parquet bundle and sweep_ensemble preserve all structure kinds, parallel groups, and RTC."""
    net = venant.Network()
    net.add_reach("r1", dx=50.0, bed=np.full(10, 0.6), width=10.0, manning=0.025, initial_stage=3.2)
    net.add_reach("r2", dx=50.0, bed=np.full(10, 0.4), width=10.0, manning=0.025, initial_stage=2.6)
    net.add_reach("r3", dx=50.0, bed=np.full(10, 0.2), width=10.0, manning=0.025, initial_stage=2.0)
    net.add_reach("r4", dx=50.0, bed=np.full(10, 0.0), width=10.0, manning=0.025, initial_stage=1.8)
    net.add_pulse_boundary("r1", "left", "discharge", base=20.0, amplitude=15.0, start=40.0, duration=300.0)
    net.add_pulse_boundary("r4", "right", "stage", base=1.8)
    net.add_culvert("r1", "r2", invert_up=0.6, invert_dn=0.45, diameter=1.8, length=25.0, barrels=2, name="c1")
    net.add_bridge(
        "r2",
        "r3",
        bed_elevation=0.3,
        width=6.5,
        low_chord=2.8,
        deck_crest=3.3,
        deck_width=8.0,
        pier_loss=0.2,
        name="b1",
    )
    net.add_weir("r3", "r4", crest=1.4, width=5.0, name="w1")
    net.add_gate(
        "r3",
        "r4",
        crest=0.4,
        width=4.0,
        sensor=("r2", 200.0),
        control_stages=[1.8, 2.6, 3.4],
        control_values=[0.3, 0.9, 1.6],
        name="g_rtc",
    )
    net.add_pump(
        "r3",
        "r4",
        intake_elevation=0.2,
        heads=[-1.0, 0.5, 2.5],
        discharges=[6.0, 4.0, 0.5],
        sensor=("r3", 150.0),
        control_stages=[1.5, 2.3],
        control_values=[0.2, 1.0],
        shutoff_depth=0.2,
        name="p_rtc",
    )
    net.add_gauge("g1", "r1", distance_m=250.0)
    net.add_gauge("g4", "r4", distance_m=250.0)

    bundle = tmp_path / "struct_v2_bundle"
    net.save(bundle)
    reloaded = venant.Network.load(bundle)

    res_orig = net.solve(duration=500.0, sample_interval=100.0, backend="cpu", scheme="second")
    res_load = reloaded.solve(duration=500.0, sample_interval=100.0, backend="cpu", scheme="second")
    np.testing.assert_allclose(res_load.stage, res_orig.stage, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(res_load.discharge, res_orig.discharge, atol=1e-12, rtol=1e-12)

    # Ensemble sweep verifies sensor_cell & rtc_first_sample offsets across packed members.
    ens_id = venant.sweep_ensemble(
        net,
        {"run_id": ["a", "b"], "manning_scale": [1.0, 1.0]},
        duration=500.0,
        sample_interval=100.0,
        backend="cpu",
        scheme="second",
    )
    np.testing.assert_allclose(ens_id.results[0].stage, res_orig.stage, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(ens_id.results[1].stage, res_orig.stage, atol=1e-12, rtol=1e-12)

    ens = venant.sweep_ensemble(
        net,
        {"run_id": ["low", "base", "high"], "manning_scale": [0.85, 1.0, 1.15]},
        duration=500.0,
        sample_interval=100.0,
        backend="cpu",
        scheme="second",
    )
    np.testing.assert_allclose(ens.results[1].stage, res_orig.stage, atol=1e-4, rtol=1e-4)
    assert not np.allclose(ens.results[0].stage, ens.results[2].stage)


# ---------------------------------------------------------------------------
# 7. Exact Discrete Adjoints (CPU FD-verified + Metal parity)
# ---------------------------------------------------------------------------


def _build_adjoint_v2_network() -> venant.Network:
    """Rich multi-reach network exercising culvert, bridge, parallel compound dam, pump curve, and remote RTC."""
    net = venant.Network()
    # Non-uniform curved bed and stage profiles so no flat-surface or constant-slope minmod ties occur at t=0.
    s = np.arange(8, dtype=np.float64)
    net.add_reach(
        "r1",
        dx=40.0,
        bed=np.linspace(1.35, 1.12, 8),
        width=9.0,
        manning=0.024,
        initial_stage=np.linspace(3.40, 3.30, 8) + 0.03 * np.sin(0.7 * s + 0.2),
    )
    net.add_reach(
        "r2",
        dx=40.0,
        bed=np.linspace(0.95, 0.78, 8),
        width=9.5,
        manning=0.027,
        initial_stage=np.linspace(2.80, 2.70, 8) + 0.03 * np.sin(0.7 * s + 0.9),
    )
    net.add_reach(
        "r3",
        dx=40.0,
        bed=np.linspace(0.62, 0.44, 8),
        width=10.0,
        manning=0.026,
        initial_stage=np.linspace(2.30, 2.20, 8) + 0.03 * np.sin(0.7 * s + 1.6),
    )
    net.add_reach(
        "r4",
        dx=40.0,
        bed=np.linspace(0.25, 0.10, 8),
        width=10.5,
        manning=0.025,
        initial_stage=np.linspace(1.92, 1.85, 8) + 0.03 * np.sin(0.7 * s + 2.3),
    )
    net.add_pulse_boundary("r1", "left", "discharge", base=16.0, amplitude=12.0, start=20.0, duration=180.0)
    net.add_pulse_boundary("r4", "right", "stage", base=1.85)

    # Structure 0: sloped circular culvert
    net.add_culvert(
        "r1",
        "r2",
        invert_up=1.10,
        invert_dn=0.90,
        diameter=1.65,
        length=22.0,
        manning=0.015,
        barrels=2,
        name="culv",
    )
    # Structure 1: bridge with pier loss + active deck overtopping
    net.add_bridge(
        "r2",
        "r3",
        bed_elevation=0.72,
        width=5.5,
        low_chord=2.15,
        deck_crest=2.50,
        deck_width=7.0,
        pier_loss=0.35,
        name="brdg",
    )
    # Structures 2, 3, 4: parallel compound dam (weir + remote-sensor RTC gate + Q(dH) & RTC pump)
    net.add_weir("r3", "r4", crest=1.55, width=4.5, name="dam_weir")
    net.add_gate(
        "r3",
        "r4",
        crest=0.55,
        width=3.8,
        sensor=("r2", 140.0),  # remote sensor in r2!
        control_stages=[2.0, 3.4],
        control_values=[0.35, 1.25],
        name="dam_gate_rtc",
    )
    net.add_pump(
        "r3",
        "r4",
        intake_elevation=0.45,
        heads=[-1.5, 0.5, 2.5],
        discharges=[7.5, 4.2, 0.4],
        sensor=("r3", 100.0),
        control_stages=[1.6, 2.9],
        control_values=[0.25, 0.95],
        efficiency=0.92,
        shutoff_depth=0.30,
        name="dam_pump_rtc",
    )

    net.add_gauge("g_r2", "r2", distance_m=180.0)
    net.add_gauge("g_r3", "r3", distance_m=180.0)
    net.add_gauge("g_r4", "r4", distance_m=140.0)
    return net


def _fd_loss(
    case: venant.Case,
    duration: float,
    sample_interval: float,
    scheme: venant.Scheme,
    weights_s: np.ndarray,
    weights_q: np.ndarray,
) -> float:
    res = venant.solve(case, duration=duration, sample_interval=sample_interval, backend="cpu", scheme=scheme)
    return float(np.sum(res.stage[1:] * weights_s) + np.sum(res.discharge[1:] * weights_q))


@pytest.mark.parametrize("scheme", ["first", "second"])
def test_adjoint_structures_v2_and_rtc_cpu(scheme: venant.Scheme) -> None:
    """CPU discrete adjoint matches central finite differences for all structure kinds, parallel groups, curves, and RTC sensors."""
    net = _build_adjoint_v2_network()
    case = net.to_case()
    duration = 160.0
    sample_interval = 40.0
    n_times = len(venant.sample_times(duration, sample_interval))
    n_gauges = len(case.gauges)
    rng = np.random.default_rng(7)
    w_s = rng.uniform(0.5, 1.5, size=(n_times - 1, n_gauges))
    w_q = rng.uniform(-0.08, 0.08, size=(n_times - 1, n_gauges))
    cot_s = np.zeros((n_times, n_gauges), dtype=np.float64)
    cot_q = np.zeros((n_times, n_gauges), dtype=np.float64)
    cot_s[1:] = w_s
    cot_q[1:] = w_q

    vjp = venant.case_vjp(
        case,
        duration=duration,
        sample_interval=sample_interval,
        cotangent_stage=cot_s,
        cotangent_discharge=cot_q,
        backend="cpu",
        scheme=scheme,
    )

    eps = 1e-6

    def check_scalar(grad_val: float, mutate: Any, label: str) -> None:
        c_p = venant.Case(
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
            cell_sections=case.cell_sections.copy(),
            section_tables=case.section_tables.copy(),
            section_bins=case.section_bins.copy(),
        )
        c_m = venant.Case(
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
            cell_sections=case.cell_sections.copy(),
            section_tables=case.section_tables.copy(),
            section_bins=case.section_bins.copy(),
        )
        mutate(c_p, +eps)
        mutate(c_m, -eps)
        fd = (
            _fd_loss(c_p, duration, sample_interval, scheme, w_s, w_q)
            - _fd_loss(c_m, duration, sample_interval, scheme, w_s, w_q)
        ) / (2.0 * eps)
        scale = max(1.0, abs(fd), abs(grad_val))
        assert abs(grad_val - fd) / scale < 1e-5, f"{label}: ad={grad_val:.8e}, fd={fd:.8e}"

    # Check all 5 structures (culvert, bridge, parallel weir, parallel RTC gate, parallel pump)
    for sid in range(len(case.structures)):
        check_scalar(
            float(vjp.d_structure_crest[sid]),
            lambda c, d, s=sid: c.structures["crest"].__setitem__(s, c.structures["crest"][s] + d),
            f"struct[{sid}].crest",
        )
        check_scalar(
            float(vjp.d_structure_coeff[sid]),
            lambda c, d, s=sid: c.structures["discharge_coeff"].__setitem__(s, c.structures["discharge_coeff"][s] + d),
            f"struct[{sid}].coeff",
        )
        if sid != 0:  # circular culvert requires width == base; test width & base jointly below
            check_scalar(
                float(vjp.d_structure_width[sid]),
                lambda c, d, s=sid: c.structures["width"].__setitem__(s, c.structures["width"][s] + d),
                f"struct[{sid}].width",
            )
        if sid == 1:  # bridge low_chord in base
            check_scalar(
                float(vjp.d_structure_base[sid]),
                lambda c, d, s=sid: c.structures["base"].__setitem__(s, c.structures["base"][s] + d),
                f"struct[{sid}].base",
            )

    # Circular culvert directional derivative d(diameter) = d_width + d_base
    check_scalar(
        float(vjp.d_structure_width[0] + vjp.d_structure_base[0]),
        lambda c, d: (
            c.structures["width"].__setitem__(0, c.structures["width"][0] + d),
            c.structures["base"].__setitem__(0, c.structures["base"][0] + d),
        ),
        "struct[0].diameter",
    )

    # Check ALL boundary_samples entries (RTC gate curve + pump Q(dH) curve + RTC pump curve)
    for k in range(len(case.boundary_samples)):
        check_scalar(
            float(vjp.d_boundary_samples[k]),
            lambda c, d, idx=k: c.boundary_samples["value"].__setitem__(idx, c.boundary_samples["value"][idx] + d),
            f"sample[{k}]",
        )
    assert np.linalg.norm(vjp.d_boundary_samples) > 1e-3

    # Check remote RTC sensor cells (initial area and bed elevation!)
    for sid in (3, 4):
        sc = int(case.structures["sensor_cell"][sid])
        check_scalar(
            float(vjp.d_initial_area[sc]),
            lambda c, d, idx=sc: c.initial["area"].__setitem__(idx, c.initial["area"][idx] + d),
            f"sensor[{sc}].area",
        )
        check_scalar(
            float(vjp.d_bed[sc]),
            lambda c, d, idx=sc: c.cells["bed"].__setitem__(idx, c.cells["bed"][idx] + d),
            f"sensor[{sc}].bed",
        )


@pytest.mark.metal
@pytest.mark.parametrize("scheme", ["first", "second"])
def test_forward_and_adjoint_structures_v2_and_rtc_metal(scheme: venant.Scheme) -> None:
    """Metal forward and discrete adjoint match CPU across culverts, bridges, parallel dam, pump curves, and sensor-RTC."""
    net = _build_adjoint_v2_network()
    case = net.to_case()
    duration = 160.0
    sample_interval = 40.0
    n_times = len(venant.sample_times(duration, sample_interval))
    n_gauges = len(case.gauges)
    rng = np.random.default_rng(11)
    cot_s = np.zeros((n_times, n_gauges), dtype=np.float64)
    cot_q = np.zeros((n_times, n_gauges), dtype=np.float64)
    cot_s[1:] = rng.uniform(0.5, 1.5, size=(n_times - 1, n_gauges))
    cot_q[1:] = rng.uniform(-0.08, 0.08, size=(n_times - 1, n_gauges))

    vjp_cpu = venant.case_vjp(
        case,
        duration=duration,
        sample_interval=sample_interval,
        cotangent_stage=cot_s,
        cotangent_discharge=cot_q,
        backend="cpu",
        scheme=scheme,
    )
    vjp_gpu = venant.case_vjp(
        case,
        duration=duration,
        sample_interval=sample_interval,
        cotangent_stage=cot_s,
        cotangent_discharge=cot_q,
        backend="metal",
        scheme=scheme,
    )

    np.testing.assert_allclose(vjp_gpu.forward.stage, vjp_cpu.forward.stage, rtol=1e-3, atol=2e-3)
    np.testing.assert_allclose(vjp_gpu.forward.discharge, vjp_cpu.forward.discharge, rtol=2e-3, atol=2e-2)

    for attr in (
        "d_structure_crest",
        "d_structure_width",
        "d_structure_coeff",
        "d_structure_base",
        "d_boundary_samples",
        "d_initial_area",
        "d_bed",
    ):
        g_cpu = getattr(vjp_cpu, attr)
        g_gpu = getattr(vjp_gpu, attr)
        denom = max(1e-6, float(np.linalg.norm(g_cpu)))
        rel = float(np.linalg.norm(g_gpu - g_cpu)) / denom
        assert rel < 2e-2, f"{attr} Metal vs CPU mismatch: rel={rel:.4e}, cpu={g_cpu}, gpu={g_gpu}"


@pytest.mark.cuda
@pytest.mark.parametrize("backend", ["cuda", "cuda-fp64"])
@pytest.mark.parametrize("scheme", ["first", "second"])
def test_forward_and_adjoint_structures_v2_and_rtc_cuda(backend: venant.Backend, scheme: venant.Scheme) -> None:
    """CUDA FP32/FP64 forward and discrete adjoint match CPU across culverts, bridges, parallel dam, pump curves, and sensor-RTC."""
    if not venant._core._cuda_available():
        pytest.skip("CUDA GPU device not available")

    net = _build_adjoint_v2_network()
    case = net.to_case()
    duration = 160.0
    sample_interval = 40.0
    n_times = len(venant.sample_times(duration, sample_interval))
    n_gauges = len(case.gauges)
    rng = np.random.default_rng(11)
    cot_s = np.zeros((n_times, n_gauges), dtype=np.float64)
    cot_q = np.zeros((n_times, n_gauges), dtype=np.float64)
    cot_s[1:] = rng.uniform(0.5, 1.5, size=(n_times - 1, n_gauges))
    cot_q[1:] = rng.uniform(-0.08, 0.08, size=(n_times - 1, n_gauges))

    vjp_cpu = venant.case_vjp(
        case,
        duration=duration,
        sample_interval=sample_interval,
        cotangent_stage=cot_s,
        cotangent_discharge=cot_q,
        backend="cpu",
        scheme=scheme,
    )
    vjp_gpu = venant.case_vjp(
        case,
        duration=duration,
        sample_interval=sample_interval,
        cotangent_stage=cot_s,
        cotangent_discharge=cot_q,
        backend=backend,
        scheme=scheme,
    )

    if backend == "cuda-fp64":
        np.testing.assert_allclose(vjp_gpu.forward.stage, vjp_cpu.forward.stage, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(vjp_gpu.forward.discharge, vjp_cpu.forward.discharge, rtol=1e-9, atol=1e-9)
    else:
        np.testing.assert_allclose(vjp_gpu.forward.stage, vjp_cpu.forward.stage, rtol=1e-3, atol=2e-3)
        np.testing.assert_allclose(vjp_gpu.forward.discharge, vjp_cpu.forward.discharge, rtol=2e-3, atol=2e-2)

    tol_g = 1e-8 if backend == "cuda-fp64" else 2e-2
    for attr in (
        "d_structure_crest",
        "d_structure_width",
        "d_structure_coeff",
        "d_structure_base",
        "d_boundary_samples",
        "d_initial_area",
        "d_bed",
    ):
        g_cpu = getattr(vjp_cpu, attr)
        g_gpu = getattr(vjp_gpu, attr)
        denom = max(1e-6, float(np.linalg.norm(g_cpu)))
        rel = float(np.linalg.norm(g_gpu - g_cpu)) / denom
        assert rel < tol_g, f"{attr} {backend} vs CPU mismatch: rel={rel:.4e}, cpu={g_cpu}, gpu={g_gpu}"
