"""Tests for batched ensemble simulation and table-driven parameter sweeps."""

from __future__ import annotations

import dataclasses
from typing import Any, cast

import duckdb
import numpy as np
import polars as pl
import pyarrow as pa
import pytest
import xarray as xr

import venant
from venant._ensemble import EnsembleResult, solve_ensemble, sweep_ensemble


def _make_junction_network() -> venant.Network:
    """Build a 3-reach network with discordant dx, series+pulse+wall boundaries, and interpolated gauges."""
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
    net.add_pulse_boundary("b", "left", "discharge", base=2.0, amplitude=3.0, start=120.0, duration=480.0)
    net.add_pulse_boundary("c", "right", "stage", base=2.5)

    # Mix cell-center and interpolated gauges across reaches
    net.add_gauge("a_c9", "a", 380.0)
    net.add_gauge("a_mid", "a", 400.0)
    net.add_gauge("b_mid", "b", 450.0)
    net.add_gauge("c_mid", "c", 750.0)
    return net


def _make_single_reach_network(*, cells: int = 20, with_wall: bool = False) -> venant.Network:
    net = venant.Network()
    net.add_reach(
        "main",
        dx=50.0,
        bed=0.5,
        width=10.0,
        side_slope=0.5,
        manning=0.03,
        initial_stage=2.5,
        cells=cells,
    )
    net.add_pulse_boundary("main", "left", "discharge", base=8.0, amplitude=6.0, start=0.0, duration=600.0)
    if with_wall:
        net.add_wall("main", "right")
    else:
        net.add_pulse_boundary("main", "right", "stage", base=2.5)
    net.add_gauge("g0", "main", 225.0)
    net.add_gauge("g1", "main", 500.0)
    return net


def test_bit_exact_identical_twins() -> None:
    net = _make_junction_network()
    single = net.solve(duration=1800.0, sample_interval=180.0, backend="cpu", scheme="second")
    ens = solve_ensemble(
        [net, net, net],
        duration=1800.0,
        sample_interval=180.0,
        backend="cpu",
        scheme="second",
    )

    assert isinstance(ens, EnsembleResult)
    assert ens.run_ids == ("run_0", "run_1", "run_2")
    assert len(ens.results) == 3
    assert ens.steps == single.steps
    assert ens.total_volume_residual < 1e-12

    for member in ens.results:
        assert member.stations == single.stations
        assert np.array_equal(member.times, single.times)
        assert np.array_equal(member.stage, single.stage)
        assert np.array_equal(member.discharge, single.discharge)
        assert np.array_equal(member.final_area, single.final_area)
        assert np.array_equal(member.final_discharge, single.final_discharge)


def test_sweep_duckdb_calibration_and_exports_and_immutability() -> None:
    base_net = _make_junction_network()
    # Snapshot internal buffers to verify zero mutation
    cells_snap = [arr.copy() for arr in base_net._cells]
    init_snap = [arr.copy() for arr in base_net._initial]
    bounds_snap = list(base_net._boundaries)
    samples_snap = [arr.copy() for arr in base_net._boundary_samples]

    con = duckdb.connect()
    scales = [0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4]
    params_rel = con.sql(
        "SELECT 'm_' || CAST(i AS VARCHAR) AS run_id, scale AS manning_scale "
        "FROM (VALUES " + ", ".join(f"({i}, {s})" for i, s in enumerate(scales)) + ") AS t(i, scale)"
    )

    observed = base_net.solve(duration=1200.0, sample_interval=120.0, backend="cpu", scheme="second")

    ens_res = sweep_ensemble(
        base_net,
        params_rel,
        duration=1200.0,
        sample_interval=120.0,
        backend="cpu",
        scheme="second",
    )

    # Base network must remain completely untouched
    for a, b in zip(base_net._cells, cells_snap):
        assert np.array_equal(a, b)
    for a, b in zip(base_net._initial, init_snap):
        assert np.array_equal(a, b)
    assert base_net._boundaries == bounds_snap
    for a, b in zip(base_net._boundary_samples, samples_snap):
        assert np.array_equal(a, b)

    t_count = len(observed.times)
    g_count = len(observed.stations)
    assert ens_res.run_ids == tuple(f"m_{i}" for i in range(8))
    assert ens_res.stage.shape == (8, t_count, g_count)
    assert ens_res.depth.shape == (8, t_count, g_count)
    assert ens_res.discharge.shape == (8, t_count, g_count)
    assert ens_res.velocity.shape == (8, t_count, g_count)
    assert ens_res.froude.shape == (8, t_count, g_count)
    assert ens_res.times.shape == (t_count,)

    # Direct DuckDB SQL calibration query over EnsembleResult via __arrow_c_stream__
    ranked = con.sql(
        """
        SELECT
            e.run_id,
            SQRT(AVG(POWER(e.stage_m - o.stage_m, 2))) AS rmse
        FROM ens_res e
        JOIN observed o
          ON e.time_s = o.time_s AND e.gauge = o.gauge
        GROUP BY e.run_id
        ORDER BY rmse ASC
        """
    ).fetchall()
    assert len(ranked) == 8
    assert ranked[0][0] == "m_3"
    # Shared global CFL dt across packed realizations differs slightly from standalone solve
    assert ranked[0][1] < 1e-5
    assert ranked[0][1] < 0.01 * ranked[1][1]

    # Verify Arrow, Pandas, Polars, and xarray exports
    arrow_tbl = ens_res.to_arrow()
    expected_cols = [
        "run_id",
        "time_s",
        "gauge",
        "reach",
        "distance_m",
        "bed_m",
        "stage_m",
        "depth_m",
        "discharge_m3_s",
        "velocity_m_s",
        "froude",
    ]
    assert arrow_tbl.column_names == expected_cols
    assert arrow_tbl.schema.field("run_id").type == pa.string()
    assert arrow_tbl.schema.field("run_id").nullable is False
    assert arrow_tbl.num_rows == 8 * t_count * g_count

    pdf = ens_res.to_dataframe()
    assert list(pdf.columns) == expected_cols
    assert len(pdf) == 8 * t_count * g_count

    pl_df = ens_res.to_polars()
    assert isinstance(pl_df, pl.DataFrame)
    assert pl_df.columns == expected_cols
    assert pl_df.height == 8 * t_count * g_count

    ds = ens_res.to_xarray()
    assert isinstance(ds, xr.Dataset)
    assert ds["stage"].dims == ("run", "time", "gauge")
    assert dict(ds.sizes) == {"run": 8, "time": t_count, "gauge": g_count}
    assert list(ds.coords["run"].to_numpy()) == list(ens_res.run_ids)
    np.testing.assert_allclose(ds["stage"].to_numpy(), ens_res.stage)
    np.testing.assert_allclose(ds["discharge"].to_numpy(), ens_res.discharge)
    np.testing.assert_allclose(ds["depth"].to_numpy(), ens_res.depth)
    np.testing.assert_allclose(ds["velocity"].to_numpy(), ens_res.velocity)
    np.testing.assert_allclose(ds["froude"].to_numpy(), ens_res.froude)


def test_sweep_all_supported_parameter_columns() -> None:
    base_net = _make_junction_network()
    params = {
        "run_id": ["baseline", "perturbed"],
        "manning": [0.03, 0.04],
        "manning:b": [0.03, 0.05],
        "bed_offset": [0.0, 0.5],
        "bed_offset:c": [0.0, 1.0],
        "width_scale": [1.0, 1.5],
        "width_scale:a": [1.0, 2.0],
        "inflow_scale": [1.0, 1.25],
        "boundary_scale:c:right": [1.0, 1.1],
    }

    ens = sweep_ensemble(
        base_net,
        params,
        duration=360.0,
        sample_interval=180.0,
        backend="cpu",
        scheme="second",
    )
    baseline_ref = base_net.solve(duration=360.0, sample_interval=180.0, backend="cpu", scheme="second")

    # Row 0 matches baseline closely (shared global CFL dt is governed by Row 1's faster wave speed)
    np.testing.assert_allclose(ens.results[0].stage, baseline_ref.stage, atol=1e-4)
    np.testing.assert_allclose(ens.results[0].discharge, baseline_ref.discharge, atol=1e-3)

    # Row 1 shifts bed_m while keeping initial water depth unchanged, and scales width_m
    ds = ens.to_xarray()
    assert ds["bed_m"].dims == ("run", "gauge")
    assert ds["width_m"].dims == ("run", "gauge")
    np.testing.assert_allclose(ens.depth[1, 0], ens.depth[0, 0], atol=1e-12)
    # Gauges: a_c9, a_mid (reach a: bed +0.5, width *2.0), b_mid (reach b: bed +0.5, width *1.5), c_mid (reach c: bed +1.0)
    np.testing.assert_allclose(
        [s.bed_m for s in ens.results[1].stations],
        [1.1, 1.1, 0.8, 1.0],
    )
    np.testing.assert_allclose(
        [s.width_m for s in ens.results[1].stations],
        [16.0, 16.0, 21.0, 33.0],
    )
    # Initial stage shifted by exact bed offset
    np.testing.assert_allclose(ens.stage[1, 0] - ens.stage[0, 0], [0.5, 0.5, 0.5, 1.0], atol=1e-12)


def test_heterogeneous_ensemble_and_validation_errors() -> None:
    net1 = _make_single_reach_network(cells=16)
    net2 = _make_single_reach_network(cells=24)
    net2.add_gauge("g2", "main", 800.0)

    het = solve_ensemble(
        [net1, net2],
        run_ids=["short", "long"],
        duration=300.0,
        sample_interval=150.0,
        backend="cpu",
        scheme="second",
    )
    assert het.results[0].stage.shape == (3, 2)
    assert het.results[1].stage.shape == (3, 3)

    with pytest.raises(ValueError, match="uniform gauge count"):
        _ = het.stage
    with pytest.raises(ValueError, match="uniform gauge count"):
        _ = het.depth
    with pytest.raises(ValueError, match="uniform gauge count"):
        _ = het.discharge
    with pytest.raises(ValueError, match="uniform gauge count"):
        _ = het.velocity
    with pytest.raises(ValueError, match="uniform gauge count"):
        _ = het.froude
    with pytest.raises(ValueError, match="uniform gauge count"):
        het.to_xarray()

    # Heterogeneous Arrow/DataFrame/DuckDB exports work cleanly
    tbl = het.to_arrow()
    assert tbl.num_rows == 3 * 2 + 3 * 3
    con = duckdb.connect()
    counts = con.sql("SELECT run_id, COUNT(*) FROM het GROUP BY run_id ORDER BY run_id").fetchall()
    assert counts == [("long", 9), ("short", 6)]

    # Same gauge count but different gauge names must fail in to_xarray()
    net_renamed = _make_single_reach_network(cells=16)
    net_renamed_2 = venant.Network()
    net_renamed_2.add_reach("main", dx=50.0, bed=0.5, width=10.0, initial_stage=2.5, cells=16)
    net_renamed_2.add_pulse_boundary("main", "left", "discharge", base=8.0)
    net_renamed_2.add_pulse_boundary("main", "right", "stage", base=2.5)
    net_renamed_2.add_gauge("other_a", "main", 225.0)
    net_renamed_2.add_gauge("other_b", "main", 500.0)
    het_names = solve_ensemble([net_renamed, net_renamed_2], duration=120.0, sample_interval=60.0, backend="cpu")
    with pytest.raises(ValueError, match="uniform gauge names"):
        het_names.to_xarray()

    # Empty networks & invalid run_ids
    with pytest.raises(ValueError, match="must not be empty"):
        solve_ensemble([], duration=60.0, sample_interval=60.0, backend="cpu")
    with pytest.raises(ValueError, match="unique"):
        solve_ensemble([net1, net1], run_ids=["dup", "dup"], duration=60.0, sample_interval=60.0, backend="cpu")
    with pytest.raises(ValueError, match="length"):
        solve_ensemble([net1, net1], run_ids=["only_one"], duration=60.0, sample_interval=60.0, backend="cpu")
    with pytest.raises(ValueError, match="non-empty"):
        solve_ensemble([net1], run_ids=[""], duration=60.0, sample_interval=60.0, backend="cpu")

    # sweep_ensemble validation errors
    with pytest.raises(ValueError, match="unsupported parameter column"):
        sweep_ensemble(net1, {"unknown_col": [1.0]}, duration=60.0, sample_interval=60.0, backend="cpu")
    with pytest.raises(ValueError, match="must not be empty"):
        sweep_ensemble(net1, {"manning_scale": []}, duration=60.0, sample_interval=60.0, backend="cpu")
    with pytest.raises(ValueError, match="> 0.0"):
        sweep_ensemble(net1, {"manning_scale": [0.0]}, duration=60.0, sample_interval=60.0, backend="cpu")
    with pytest.raises(ValueError, match="> 0.0"):
        sweep_ensemble(net1, {"width_scale": [-1.0]}, duration=60.0, sample_interval=60.0, backend="cpu")
    with pytest.raises(ValueError, match=">= 0.0"):
        sweep_ensemble(net1, {"manning": [-0.01]}, duration=60.0, sample_interval=60.0, backend="cpu")
    with pytest.raises(ValueError, match="unknown reach"):
        sweep_ensemble(net1, {"manning:nope": [0.03]}, duration=60.0, sample_interval=60.0, backend="cpu")

    wall_net = _make_single_reach_network(cells=16, with_wall=True)
    with pytest.raises(ValueError, match="wall boundary"):
        sweep_ensemble(
            wall_net, {"boundary_scale:main:right": [1.0]}, duration=60.0, sample_interval=60.0, backend="cpu"
        )
    junc_net = _make_junction_network()
    with pytest.raises(ValueError, match="not a boundary"):
        sweep_ensemble(junc_net, {"boundary_scale:a:right": [1.0]}, duration=60.0, sample_interval=60.0, backend="cpu")


@pytest.mark.metal
def test_metal_ensemble_parity() -> None:
    base_net = _make_junction_network()
    scales = np.linspace(0.75, 1.35, 16)
    params = {
        "run_id": [f"r_{i}" for i in range(16)],
        "manning_scale": scales,
    }

    cpu_ens = sweep_ensemble(
        base_net,
        params,
        duration=1200.0,
        sample_interval=240.0,
        backend="cpu",
        scheme="second",
    )
    try:
        metal_ens = sweep_ensemble(
            base_net,
            params,
            duration=1200.0,
            sample_interval=240.0,
            backend="metal",
            scheme="second",
        )
    except RuntimeError as exc:
        if "no Metal device available" in str(exc):
            cast(Any, pytest.skip)("no Metal device available")
        raise

    assert metal_ens.device
    assert metal_ens.stage.shape == cpu_ens.stage.shape
    assert metal_ens.total_volume_residual < 1e-4
    assert float(np.max(np.abs(metal_ens.stage - cpu_ens.stage))) < 0.02
    assert float(np.max(np.abs(metal_ens.discharge - cpu_ens.discharge))) < 0.25


def test_sweep_series_offsets_when_lateral_precedes_boundary() -> None:
    def channel(q: float) -> venant.Network:
        net = venant.Network()
        net.add_reach("r", cells=8, dx=30, width=10, bed=0, initial_stage=2)
        net.add_lateral_series("r", times=[0, 60], values=[1, 2], name="runoff")
        net.add_series_boundary("r", "left", "discharge", times=[0, 60], values=[q, q])
        net.add_pulse_boundary("r", "right", "stage", base=2)
        net.add_gauge("g", "r", 40)
        return net

    sweep = sweep_ensemble(channel(5), {"inflow_scale": [1.0, 2.0]}, duration=60, sample_interval=30, backend="cpu")
    reference = solve_ensemble([channel(5), channel(10)], duration=60, sample_interval=30, backend="cpu")
    np.testing.assert_allclose(sweep.stage, reference.stage, atol=1e-12)
    np.testing.assert_allclose(sweep.discharge, reference.discharge, atol=1e-12)


@pytest.mark.cuda
def test_cuda_shard_order_and_mass() -> None:
    net = _make_junction_network()
    scales = [1.0, 1.15, 0.82, 0.93, 1.23]
    try:
        runs = sweep_ensemble(
            net, {"inflow_scale": scales}, duration=120, max_step=0.7, sample_interval=60, backend="cuda-fp64"
        )
    except RuntimeError as exc:
        if "no CUDA device" in str(exc) or "unavailable" in str(exc):
            cast(Any, pytest.skip)("no CUDA device available")
        raise
    from venant._core import _get_library

    if _get_library().venant_cuda_device_count() >= 2:
        assert "devices 0+1" in runs.device
    assert runs.total_volume_residual < 1e-10
    for k, factor in enumerate(scales):
        solo = sweep_ensemble(
            net, {"inflow_scale": [factor]}, duration=120, max_step=0.7, sample_interval=60, backend="cuda-fp64"
        )
        np.testing.assert_allclose(runs.stage[k], solo.stage[0], rtol=1e-10)
        np.testing.assert_allclose(runs.results[k].final_discharge, solo.results[0].final_discharge, rtol=1e-10)


def test_cpu_ensemble_parallel_workers_match_solo_and_fp32() -> None:
    net = _make_junction_network()
    net.add_storage_cell("polder", elevations=[0.0, 6.0], volumes=[0.0, 60_000.0], initial_volume=500.0, rainfall=0.5)
    net.add_levee_link("c", "polder", crest=2.1, length=60.0, start_m=200.0, end_m=450.0, name="lev")
    scales = np.linspace(0.8, 1.25, 6)
    params = {"run_id": [f"m{i}" for i in range(6)], "manning_scale": scales}

    ens_fp64 = sweep_ensemble(
        net, params, duration=600.0, sample_interval=120.0, backend="cpu", scheme="second", cpu_threads=4
    )
    assert "workers" in ens_fp64.device
    assert ens_fp64.total_volume_residual < 1e-11
    for k, scale in enumerate(scales):
        solo = sweep_ensemble(
            net,
            {"manning_scale": [float(scale)]},
            duration=600.0,
            sample_interval=120.0,
            backend="cpu",
            scheme="second",
            cpu_threads=1,
        )
        assert np.array_equal(ens_fp64.results[k].stage, solo.results[0].stage)
        assert np.array_equal(ens_fp64.results[k].discharge, solo.results[0].discharge)
        assert np.array_equal(ens_fp64.results[k].storage_volume, solo.results[0].storage_volume)

    ens_fp32 = sweep_ensemble(
        net, params, duration=600.0, sample_interval=120.0, backend="cpu-fp32", scheme="second", cpu_threads=4
    )
    assert "workers" in ens_fp32.device
    np.testing.assert_allclose(ens_fp32.stage, ens_fp64.stage, atol=2e-3, rtol=2e-3)
    for r32, r64 in zip(ens_fp32.results, ens_fp64.results, strict=True):
        np.testing.assert_allclose(r32.storage_volume, r64.storage_volume, atol=5.0, rtol=2e-3)


@pytest.mark.metal
def test_metal_storage_ensemble_parallel_parity() -> None:
    net = venant.Network()
    net.add_reach("main", dx=50.0, bed=np.linspace(1.0, 0.0, 20), width=12.0, manning=0.03, initial_stage=2.6)
    net.add_pulse_boundary("main", "left", "discharge", base=25.0, amplitude=35.0, start=30.0, duration=240.0)
    net.add_pulse_boundary("main", "right", "stage", base=2.0)
    net.add_gauge("mid", "main", distance_m=500.0)
    net.add_storage_cell("fp1", elevations=[0.2, 5.0], volumes=[0.0, 48_000.0], initial_volume=400.0, rainfall=0.8)
    net.add_storage_cell("fp2", elevations=[0.0, 5.0], volumes=[0.0, 40_000.0], initial_volume=100.0, rainfall=0.2)
    net.add_levee_link("main", "fp1", crest=2.0, length=80.0, start_m=300.0, end_m=500.0, name="lev")
    net.add_storage_link("fp1", "fp2", crest=1.2, width=8.0, kind="orifice", opening=0.6, name="orif")

    # 48 members => 96 storage cells and >200 storage links (exercises parallel 256-thread storage_step).
    scales = np.linspace(0.8, 1.25, 48)
    params = {"run_id": [f"m{i:02d}" for i in range(48)], "manning_scale": scales}
    cpu_ens = sweep_ensemble(
        net, params, duration=360.0, sample_interval=120.0, backend="cpu", scheme="second", cpu_threads=4
    )
    try:
        metal_ens = sweep_ensemble(net, params, duration=360.0, sample_interval=120.0, backend="metal", scheme="second")
    except RuntimeError as exc:
        if "no Metal device available" in str(exc):
            cast(Any, pytest.skip)("no Metal device available")
        raise

    assert metal_ens.total_volume_residual < 1e-3
    np.testing.assert_allclose(metal_ens.stage, cpu_ens.stage, atol=2e-2, rtol=2e-2)
    for rm, rc in zip(metal_ens.results, cpu_ens.results, strict=True):
        np.testing.assert_allclose(rm.storage_stage, rc.storage_stage, atol=2e-2, rtol=2e-2)
        np.testing.assert_allclose(rm.storage_volume, rc.storage_volume, atol=15.0, rtol=2e-2)


def _flood_reach(*, manning: float = 0.030) -> venant.Network:
    """20 km trapezoidal reach at a constant 150 m^3/s, warm-started."""
    bed = np.linspace(5.0, 0.0, 100)
    net = venant.Network()
    net.add_reach("main", dx=200.0, bed=bed, width=50.0, side_slope=2.0, manning=manning, initial_stage=bed + 2.0)
    net.add_pulse_boundary("main", "left", "discharge", base=150.0)
    net.add_normal_boundary("main", "right", slope=2.5e-4)
    net.add_gauge("mid", "main", distance_m=10000.0)
    net.warm_start()
    return net


@pytest.mark.parametrize(("member", "manning_scale"), [(0, 1.0), (1, 2.0)])
def test_sweep_member_matches_the_same_network_solved_alone(member: int, manning_scale: float) -> None:
    """With `warm_start=True`, a sweep member with doubled roughness is the doubled-roughness river.

    Inflow is constant, so a network built with n = 0.06 and warm-started sits at its steady stage for the whole
    run, and so does the member. Left on the base network's warm start, the `manning_scale = 2` member begins
    1.39 m below that stage and is still 0.29 m away after 6 h, so early ensemble spread is spin-up.
    """
    duration, sample_interval = 6 * 3600.0, 1800.0
    ensemble = sweep_ensemble(
        _flood_reach(),
        {"run_id": ["base", "rough"], "manning_scale": [1.0, 2.0]},
        duration=duration,
        sample_interval=sample_interval,
        warm_start=True,
        backend="cpu",
        scheme="second",
    )

    alone = _flood_reach(manning=0.030 * manning_scale).solve(
        duration=duration, sample_interval=sample_interval, backend="cpu", scheme="second"
    )

    stage_gap = float(np.max(np.abs(ensemble.results[member].stage[:, 0] - alone.stage[:, 0])))
    assert stage_gap < 0.01


def test_sweep_members_start_from_the_base_state_by_default() -> None:
    """Without `warm_start`, every member starts from the base network's initial state.

    That shared start suits a hot-started or observed base state. After `warm_start()` on the base it leaves the
    doubled-roughness member 1.39 m below its own steady stage at the first sample.
    """
    ensemble = sweep_ensemble(
        _flood_reach(), {"manning_scale": [1.0, 2.0]}, duration=1800.0, sample_interval=1800.0, backend="cpu"
    )
    own_steady = _flood_reach(manning=0.060).solve(duration=1800.0, sample_interval=1800.0, backend="cpu")

    base_start, rough_start = (float(result.stage[0, 0]) for result in ensemble.results)
    assert rough_start == base_start
    assert float(own_steady.stage[0, 0]) - rough_start > 1.0


def _two_reach_network(
    *,
    tabulated: bool = False,
    n_up: float = 0.030,
    n_dn: float = 0.035,
    zones: tuple[float, float, float] = (0.06, 0.03, 0.08),
    offset_up: float = 0.0,
    offset_dn: float = 0.0,
    width_up: float = 40.0,
    width_dn: float = 50.0,
    inflow_scale: float = 1.0,
    outlet_scale: float = 1.0,
    runoff_scale: float = 1.0,
    spring_scale: float = 1.0,
) -> venant.Network:
    """Linked reaches `up` and `dn`, started 2 m deep and so far from their steady state.

    Series inflow, a fixed-stage outlet, a series runoff spread over `up`, and a pulse spring at a point on `dn`,
    which is a compound three-zone section when `tabulated`. The defaults are a sweep's base network. Each keyword
    is the quantity one sweep column changes, so the keywords build the network that a parameter row describes.
    """
    bed_up = np.linspace(6.0, 5.0, 20) + offset_up
    bed_dn = np.linspace(5.0, 4.0, 20) + offset_dn
    net = venant.Network()
    net.add_reach("up", dx=200.0, bed=bed_up, width=width_up, side_slope=2.0, manning=n_up, initial_stage=bed_up + 2.0)
    if tabulated:
        section = venant.CrossSection.from_transect(
            [0.0, 20.0, 80.0, 85.0, 105.0, 110.0, 190.0, 210.0],
            [6.0, 3.2, 3.0, 0.0, 0.0, 3.0, 3.3, 7.0],
            manning=(0.06, 0.03, 0.08),
            banks=(80.0, 110.0),
            max_depth=8.0,
            bins=40,
        )
        n_left, n_main, n_right = zones
        net.add_reach(
            "dn",
            dx=200.0,
            bed=bed_dn,
            section=section,
            n_left=n_left,
            n_main=n_main,
            n_right=n_right,
            initial_stage=bed_dn + 2.0,
        )
    else:
        net.add_reach(
            "dn", dx=200.0, bed=bed_dn, width=width_dn, side_slope=2.0, manning=n_dn, initial_stage=bed_dn + 2.0
        )
    net.add_link("up", "dn")
    net.add_series_boundary(
        "up", "left", "discharge", times=[0.0, 3600.0], values=[80.0 * inflow_scale, 140.0 * inflow_scale]
    )
    net.add_pulse_boundary("dn", "right", "stage", base=8.0 * outlet_scale)
    net.add_lateral_series(
        "up",
        times=[0.0, 3600.0],
        values=[10.0 * runoff_scale, 20.0 * runoff_scale],
        start_m=1000.0,
        end_m=3000.0,
        name="runoff",
    )
    net.add_lateral_pulse("dn", base=5.0 * spring_scale, distance_m=1500.0, name="spring")
    net.add_gauge("g_up", "up", distance_m=2000.0)
    net.add_gauge("g_dn", "dn", distance_m=2000.0)
    return net


@pytest.mark.parametrize(
    ("tabulated", "column", "values", "rows"),
    [
        pytest.param(
            False, "manning_scale", (1.0, 1.3), ({}, {"n_up": 0.030 * 1.3, "n_dn": 0.035 * 1.3}), id="manning_scale"
        ),
        pytest.param(
            False,
            "manning",
            (0.03, 0.045),
            ({"n_up": 0.03, "n_dn": 0.03}, {"n_up": 0.045, "n_dn": 0.045}),
            id="manning",
        ),
        pytest.param(False, "manning:dn", (0.035, 0.05), ({}, {"n_dn": 0.05}), id="manning:dn"),
        pytest.param(False, "bed_offset", (0.0, 0.4), ({}, {"offset_up": 0.4, "offset_dn": 0.4}), id="bed_offset"),
        pytest.param(False, "bed_offset:up", (0.0, 0.4), ({}, {"offset_up": 0.4}), id="bed_offset:up"),
        pytest.param(False, "width_scale", (1.0, 1.25), ({}, {"width_up": 50.0, "width_dn": 62.5}), id="width_scale"),
        pytest.param(False, "width_scale:up", (1.0, 1.25), ({}, {"width_up": 50.0}), id="width_scale:up"),
        pytest.param(False, "inflow_scale", (1.0, 1.4), ({}, {"inflow_scale": 1.4}), id="inflow_scale"),
        pytest.param(
            False, "boundary_scale:dn:right", (1.0, 1.05), ({}, {"outlet_scale": 1.05}), id="boundary_scale:dn:right"
        ),
        pytest.param(
            False,
            "lateral_scale",
            (1.0, 1.5),
            ({}, {"runoff_scale": 1.5, "spring_scale": 1.5}),
            id="lateral_scale",
        ),
        pytest.param(False, "source_scale:runoff", (1.0, 0.5), ({}, {"runoff_scale": 0.5}), id="source_scale:runoff"),
        pytest.param(
            True,
            "manning_scale",
            (1.0, 1.3),
            ({}, {"n_up": 0.030 * 1.3, "zones": (0.06 * 1.3, 0.03 * 1.3, 0.08 * 1.3)}),
            id="tabulated-manning_scale",
        ),
        pytest.param(
            True,
            "manning",
            (0.03, 0.045),
            ({"n_up": 0.03, "zones": (0.03, 0.03, 0.03)}, {"n_up": 0.045, "zones": (0.045, 0.045, 0.045)}),
            id="tabulated-manning",
        ),
        pytest.param(
            True,
            "manning:dn",
            (0.03, 0.05),
            ({"zones": (0.03, 0.03, 0.03)}, {"zones": (0.05, 0.05, 0.05)}),
            id="tabulated-manning:dn",
        ),
        pytest.param(True, "n_left", (0.06, 0.09), ({}, {"zones": (0.09, 0.03, 0.08)}), id="n_left"),
        pytest.param(True, "n_main", (0.03, 0.04), ({}, {"zones": (0.06, 0.04, 0.08)}), id="n_main"),
        pytest.param(True, "n_right", (0.08, 0.12), ({}, {"zones": (0.06, 0.03, 0.12)}), id="n_right"),
        pytest.param(True, "n_left_scale", (1.0, 1.5), ({}, {"zones": (0.06 * 1.5, 0.03, 0.08)}), id="n_left_scale"),
        pytest.param(True, "n_main_scale", (1.0, 0.8), ({}, {"zones": (0.06, 0.03 * 0.8, 0.08)}), id="n_main_scale"),
        pytest.param(True, "n_right_scale", (1.0, 1.2), ({}, {"zones": (0.06, 0.03, 0.08 * 1.2)}), id="n_right_scale"),
        pytest.param(True, "n_left:dn", (0.06, 0.09), ({}, {"zones": (0.09, 0.03, 0.08)}), id="n_left:dn"),
        pytest.param(True, "n_main:dn", (0.03, 0.04), ({}, {"zones": (0.06, 0.04, 0.08)}), id="n_main:dn"),
        pytest.param(True, "n_right:dn", (0.08, 0.12), ({}, {"zones": (0.06, 0.03, 0.12)}), id="n_right:dn"),
    ],
)
def test_warm_started_sweep_member_is_its_own_network_warm_started(
    tabulated: bool, column: str, values: tuple[float, float], rows: tuple[dict[str, Any], dict[str, Any]]
) -> None:
    """With `warm_start=True`, each member is the network its parameter row describes, warm-started on its own.

    One case per supported column. The base starts 2 m deep, far from steady, so a member left on the base state
    misses its network by 1.2-2 m. The two rows of each case put the steady stage at a gauge 6 mm to 0.4 m apart,
    so a member warm-started for parameters it does not run with misses by at least that. Sweep and
    `solve_ensemble` pack the same solve and agree bit for bit, except by 3e-13 where `lateral_scale` multiplies
    the source scale instead of the series values. The base network is left as it was.
    """
    base = _two_reach_network(tabulated=tabulated)
    base_case = base.to_case()

    sweep = sweep_ensemble(
        base,
        {column: list(values)},
        duration=600.0,
        sample_interval=300.0,
        warm_start=True,
        backend="cpu",
        scheme="second",
    )

    networks = [_two_reach_network(tabulated=tabulated, **row) for row in rows]
    for net in networks:
        net.warm_start()
    reference = solve_ensemble(networks, duration=600.0, sample_interval=300.0, backend="cpu", scheme="second")

    for member, alone in zip(sweep.results, reference.results, strict=True):
        for name in ("stage", "discharge", "final_area", "final_discharge"):
            np.testing.assert_allclose(getattr(member, name), getattr(alone, name), rtol=0.0, atol=1.0e-9)
    steady_shift = float(np.max(np.abs(sweep.results[1].stage[0] - sweep.results[0].stage[0])))
    assert steady_shift > 1.0e-3
    after = base.to_case()
    for table in dataclasses.fields(venant.Case):
        assert np.array_equal(getattr(after, table.name), getattr(base_case, table.name)), table.name


def _ramp_reach(scale: float = 1.0) -> venant.Network:
    """10 km trapezoidal reach whose inflow rises by 200 m^3/s an hour from 100 m^3/s, times `scale`."""
    bed = np.linspace(5.0, 0.0, 50)
    net = venant.Network()
    net.add_reach("main", dx=200.0, bed=bed, width=50.0, side_slope=2.0, manning=0.030, initial_stage=bed + 2.0)
    net.add_series_boundary(
        "main", "left", "discharge", times=[0.0, 3600.0, 7200.0], values=[100.0 * scale, 300.0 * scale, 500.0 * scale]
    )
    net.add_normal_boundary("main", "right", slope=5.0e-4)
    net.add_gauge("mid", "main", distance_m=5000.0)
    return net


def test_warm_started_sweep_evaluates_the_forcing_at_the_start_time() -> None:
    """A hot-started base keeps its clock, and each member's steady state uses the forcing at that time.

    After a one-hour first leg the members start at t = 3600 s from their own steady states at 300 and 450 m^3/s,
    not at the 100 and 150 m^3/s of t = 0 or the 500 and 750 m^3/s of t = 7200 s (the series read on the clock of
    the case tables, which starts at 3600 s), and match the same networks hot-started and warm-started alone.
    """
    base = _ramp_reach()
    base.warm_start()
    first_leg = base.solve(duration=3600.0, sample_interval=1800.0, backend="cpu")
    base.set_state_from_result(first_leg)

    sweep = sweep_ensemble(
        base, {"inflow_scale": [1.0, 1.5]}, duration=1800.0, sample_interval=900.0, warm_start=True, backend="cpu"
    )

    networks = [_ramp_reach(scale) for scale in (1.0, 1.5)]
    for net in networks:
        net.set_state_from_result(first_leg)
        net.warm_start()
    reference = solve_ensemble(networks, duration=1800.0, sample_interval=900.0, backend="cpu")

    for scale, member, alone in zip((1.0, 1.5), sweep.results, reference.results, strict=True):
        assert member.times[0] == 3600.0
        assert float(member.discharge[0, 0]) == pytest.approx(300.0 * scale)
        np.testing.assert_allclose(member.stage, alone.stage, rtol=0.0, atol=1.0e-9)
        np.testing.assert_allclose(member.discharge, alone.discharge, rtol=0.0, atol=1.0e-9)


def test_warm_started_sweep_names_the_member_whose_steady_state_fails() -> None:
    """A member whose steady state cannot be solved stops the sweep before the dispatch, and the error names it."""
    params = {"run_id": ["sloped", "flat"], "boundary_scale:main:right": [1.0, 0.0]}

    with pytest.raises(ValueError, match=r"warm start of sweep member 'flat' failed: .*positive slope"):
        sweep_ensemble(_flood_reach(), params, duration=60.0, sample_interval=60.0, warm_start=True, backend="cpu")
