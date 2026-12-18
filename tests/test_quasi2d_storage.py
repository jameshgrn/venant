"""Physics, DEM hypsometry, breach, bundle I/O, ensemble, and discrete adjoint tests for Quasi-2D storage cells."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

import venant


# ---------------------------------------------------------------------------
# 1. DEM Hypsometric StorageCurve
# ---------------------------------------------------------------------------


def test_storage_curve_from_dem_accuracy_and_nodata() -> None:
    """StorageCurve.from_dem matches analytical ramp volume, handles flat DEMs and nodata, and inverts cleanly."""
    # Sloping ramp from z=1.0 to z=5.0 over 100x20 pixels (each 10 m^2 -> total area 20,000 m^2)
    z_1d = np.linspace(1.0, 5.0, 100)
    dem = np.tile(z_1d[:, None], (1, 20))
    # Inject NaN and nodata sentinel pixels that must be ignored
    dem_padded = np.pad(dem, ((0, 2), (0, 0)), constant_values=-9999.0)
    dem_padded[-1, :5] = np.nan

    curve = venant.StorageCurve.from_dem(dem_padded, cell_area_m2=10.0, bins=40, nodata=-9999.0)
    assert curve.floor_m == pytest.approx(1.0)
    # Exact discrete sum at z=5.0: 10.0 * sum(5.0 - dem)
    expected_full = float(10.0 * np.sum(5.0 - dem))
    assert curve.volume(5.0) == pytest.approx(expected_full, rel=1e-12)
    assert curve.volume(0.5) == 0.0
    # Linear extrapolation above top elevation (full basin area = 2000 * 10 = 20000 m^2)
    assert curve.volume(6.0) == pytest.approx(expected_full + 20000.0 * 1.0, rel=1e-2)
    for z in (1.5, 2.7, 4.1, 6.2):
        assert curve.stage(curve.volume(z)) == pytest.approx(z, rel=1e-11, abs=1e-11)

    # Flat polder DEM produces a valid 2-knot curve
    flat = venant.StorageCurve.from_dem(np.full((5, 5), 2.5), cell_area_m2=4.0)
    assert flat.floor_m == pytest.approx(2.5)
    assert flat.volume(3.5) == pytest.approx(100.0)


# ---------------------------------------------------------------------------
# 2. Lake-at-rest, flood attenuation, drainage, and exact mass conservation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("scheme", ["first", "second"])
def test_quasi2d_lake_at_rest_and_flood_attenuation(scheme: venant.Scheme) -> None:
    """Quasi-2D floodplain preserves lake-at-rest and conserves combined 1D+0D mass during overtopping & return flow."""
    # Lake at rest across river + 2 connected basins
    net_lar = venant.Network()
    net_lar.add_reach("main", dx=50.0, bed=np.full(12, 0.0), width=12.0, manning=0.025, initial_stage=3.0)
    net_lar.add_wall("main", "left")
    net_lar.add_wall("main", "right")
    net_lar.add_gauge("mid", "main", distance_m=300.0)
    net_lar.add_storage_cell("b1", elevations=[0.5, 2.0, 5.0], volumes=[0.0, 15000.0, 75000.0], initial_stage=3.0)
    net_lar.add_storage_cell("b2", elevations=[1.0, 4.0], volumes=[0.0, 45000.0], initial_stage=3.0)
    net_lar.add_levee_link("main", "b1", crest=2.0, length=120.0, start_m=150.0, end_m=450.0)
    net_lar.add_storage_link("b1", "b2", crest=2.2, width=20.0, kind="weir")
    res_lar = net_lar.solve(duration=400.0, sample_interval=100.0, backend="cpu", scheme=scheme)
    assert np.max(np.abs(res_lar.stage - 3.0)) < 1e-11
    assert np.max(np.abs(res_lar.storage_stage - 3.0)) < 1e-11
    assert res_lar.volume_residual < 1e-11

    # Flood pulse overtopping levee into dry floodplain, then draining back into river as pulse recedes
    def build_flood(with_floodplain: bool) -> venant.Network:
        net = venant.Network()
        net.add_reach("main", dx=50.0, bed=np.linspace(0.6, 0.0, 16), width=10.0, manning=0.025, initial_stage=1.8)
        net.add_pulse_boundary("main", "left", "discharge", base=12.0, amplitude=75.0, start=40.0, duration=300.0)
        net.add_pulse_boundary("main", "right", "stage", base=1.6)
        net.add_gauge("dn", "main", distance_m=700.0)
        if with_floodplain:
            net.add_storage_cell(
                "polder", elevations=[1.0, 2.2, 5.0], volumes=[0.0, 1200.0, 12000.0], initial_volume=0.0
            )
            net.add_levee_link("main", "polder", crest=2.2, length=150.0, start_m=200.0, end_m=450.0)
        return net

    res_1d = build_flood(False).solve(duration=1200.0, sample_interval=60.0, backend="cpu", scheme=scheme)
    res_q2d = build_flood(True).solve(duration=1200.0, sample_interval=60.0, backend="cpu", scheme=scheme)

    assert res_q2d.storage_names == ("polder",)
    # Floodplain fills above the 2.2 m crest during flood peak, attenuates downstream crest, then drains back as river recedes.
    peak_vol = float(np.max(res_q2d.storage_volume[:, 0]))
    end_vol = float(res_q2d.storage_volume[-1, 0])
    assert peak_vol > 2000.0
    assert end_vol < peak_vol - 100.0
    assert float(np.max(res_q2d.stage[:, 0])) < float(np.max(res_1d.stage[:, 0])) - 0.05
    assert res_q2d.volume_residual < 1e-10


# ---------------------------------------------------------------------------
# 3. Inter-cell floodplain cascade & tiny-basin stability
# ---------------------------------------------------------------------------


def test_polder_cascade_and_tiny_basin_stability() -> None:
    """Cascade across weir, orifice, and culvert links routes sequentially; tiny basin stays oscillation-free."""
    net = venant.Network()
    net.add_reach("main", dx=50.0, bed=np.full(10, 0.0), width=12.0, manning=0.025, initial_stage=3.5)
    net.add_pulse_boundary("main", "left", "stage", base=3.5)
    net.add_pulse_boundary("main", "right", "stage", base=3.5)
    net.add_gauge("mid", "main", distance_m=250.0)

    # Polder 1 (tiny 10 m^2 surface area next to wide 50 m levee -> stress-tests equilibrium cap!)
    net.add_storage_cell("p1", elevations=[1.0, 5.0], volumes=[0.0, 40.0], initial_volume=0.0)
    net.add_storage_cell("p2", elevations=[1.0, 5.0], volumes=[0.0, 400.0], initial_volume=0.0)
    net.add_storage_cell("p3", elevations=[1.0, 5.0], volumes=[0.0, 400.0], initial_volume=0.0)
    net.add_levee_link("main", "p1", crest=2.0, length=50.0, distance_m=250.0, kind="weir")
    net.add_storage_link("p1", "p2", crest=2.0, width=4.0, kind="orifice", opening=0.8)
    net.add_storage_link("p2", "p3", crest=2.0, width=2.0, kind="culvert", opening=1.2, culvert_length=30.0)

    res = net.solve(duration=600.0, sample_interval=30.0, backend="cpu", scheme="second")
    assert np.isfinite(res.storage_volume).all()
    assert np.min(res.storage_volume) >= 0.0
    # Tiny p1 equilibrates smoothly near 3.5 m without overshooting river stage!
    assert float(np.max(res.storage_stage[:, 0])) <= 3.51
    # Sequential cascade: p1 sits smoothly between crest (10 m^3) and river (25 m^3) while routing into p2 -> p3
    assert 10.0 < float(res.storage_volume[-1, 0]) <= 25.1
    assert float(res.storage_volume[-1, 1]) > float(res.storage_volume[-1, 2]) > 50.0
    assert res.volume_residual < 1e-10


# ---------------------------------------------------------------------------
# 4. Time-evolving levee breach & co-located rainfall + lateral source mass balance
# ---------------------------------------------------------------------------


def test_levee_breach_and_colocated_rainfall_mass_conservation() -> None:
    """Breach holds water before breach_start, opens smoothly after; rainfall + lateral source conserve mass."""
    net = venant.Network()
    net.add_reach("main", dx=50.0, bed=np.full(12, 0.0), width=12.0, manning=0.025, initial_stage=3.5)
    net.add_pulse_boundary("main", "left", "discharge", base=40.0)
    net.add_pulse_boundary("main", "right", "stage", base=3.2)
    net.add_lateral_pulse("main", base=5.0, distance_m=275.0, name="trib_in")
    net.add_gauge("dn", "main", distance_m=500.0)

    net.add_storage_cell("polder", elevations=[0.5, 4.5], volumes=[0.0, 80000.0], initial_volume=0.0, rainfall=0.0)
    net.add_levee_link(
        "main",
        "polder",
        crest=5.0,
        width=0.0,
        distance_m=275.0,
        kind="breach",
        final_crest=1.5,
        final_width=20.0,
        breach_start=120.0,
        breach_duration=180.0,
        name="main_breach",
    )

    res = net.solve(duration=600.0, sample_interval=60.0, backend="cpu", scheme="second")
    # Before breach_start (t=0, 60, 120): completely dry polder
    assert float(res.storage_volume[0, 0]) == 0.0
    assert float(res.storage_volume[1, 0]) == 0.0
    assert float(res.storage_volume[2, 0]) == 0.0
    # After breach opens: rapid inundation
    assert float(res.storage_volume[-1, 0]) > 5000.0
    assert res.volume_residual < 1e-10

    # Storage rainfall draining into river cell with co-located lateral source
    net_r = venant.Network()
    net_r.add_reach("main", dx=50.0, bed=np.full(10, 0.0), width=10.0, manning=0.025, initial_stage=2.0)
    net_r.add_wall("main", "left")
    net_r.add_wall("main", "right")
    net_r.add_lateral_pulse("main", base=3.0, distance_m=225.0, name="lat_coloc")
    net_r.add_gauge("mid", "main", distance_m=225.0)
    net_r.add_storage_cell("rain_basin", elevations=[1.5, 4.5], volumes=[0.0, 15000.0], initial_stage=2.5, rainfall=4.0)
    net_r.add_levee_link("main", "rain_basin", crest=2.1, length=25.0, distance_m=225.0)
    res_r = net_r.solve(duration=300.0, sample_interval=60.0, backend="cpu", scheme="second")
    assert res_r.volume_residual < 1e-10
    assert res_r.boundary_volume == pytest.approx((3.0 + 4.0) * 300.0, rel=1e-9)


# ---------------------------------------------------------------------------
# 5. Bundle Round-Trip & Ensembles
# ---------------------------------------------------------------------------


def test_quasi2d_bundle_roundtrip_and_ensembles(tmp_path: Path) -> None:
    """Save/load Parquet bundle, sweep_ensemble, and solve_ensemble preserve Quasi-2D storage cells and links."""
    dem = np.linspace(0.8, 4.2, 50)[:, None] + np.zeros((1, 10))
    curve = venant.StorageCurve.from_dem(dem, cell_area_m2=25.0, bins=16)

    net = venant.Network()
    net.add_reach("main", dx=50.0, bed=np.linspace(0.5, 0.0, 12), width=10.0, manning=0.025, initial_stage=2.6)
    net.add_pulse_boundary("main", "left", "discharge", base=25.0, amplitude=30.0, start=30.0, duration=200.0)
    net.add_pulse_boundary("main", "right", "stage", base=2.0)
    net.add_gauge("mid", "main", distance_m=300.0)

    net.add_storage_cell("fp1", curve=curve, initial_stage=1.6, rainfall=1.5)
    net.add_storage_cell("fp2", elevations=[0.6, 3.6], volumes=[0.0, 24000.0], initial_volume=500.0)
    net.add_levee_link("main", "fp1", crest=2.0, length=80.0, start_m=150.0, end_m=350.0, name="lev1")
    net.add_levee_link(
        "main",
        "fp1",
        crest=3.2,
        width=0.5,
        distance_m=425.0,
        kind="breach",
        final_crest=1.8,
        final_width=12.0,
        breach_start=80.0,
        breach_duration=120.0,
        name="br1",
    )
    net.add_storage_link("fp1", "fp2", crest=1.5, width=6.0, kind="orifice", opening=0.7, name="orif1")

    bundle = tmp_path / "q2d_bundle"
    net.save(bundle)
    reloaded = venant.Network.load(bundle)

    res_orig = net.solve(duration=360.0, sample_interval=60.0, backend="cpu", scheme="second")
    res_load = reloaded.solve(duration=360.0, sample_interval=60.0, backend="cpu", scheme="second")
    np.testing.assert_allclose(res_load.stage, res_orig.stage, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(res_load.storage_stage, res_orig.storage_stage, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(res_load.storage_volume, res_orig.storage_volume, atol=1e-12, rtol=1e-12)
    assert res_load.storage_names == ("fp1", "fp2")

    ens_id = venant.sweep_ensemble(
        net,
        {"run_id": ["a", "b"], "manning_scale": [1.0, 1.0]},
        duration=360.0,
        sample_interval=60.0,
        backend="cpu",
        scheme="second",
    )
    for member in ens_id.results:
        assert member.storage_names == ("fp1", "fp2")
        np.testing.assert_allclose(member.storage_stage, res_orig.storage_stage, atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(member.storage_volume, res_orig.storage_volume, atol=1e-12, rtol=1e-12)

    ens_multi = venant.solve_ensemble(
        [net, reloaded], duration=360.0, sample_interval=60.0, backend="cpu", scheme="second"
    )
    np.testing.assert_allclose(ens_multi.results[1].storage_volume, res_orig.storage_volume, atol=1e-12, rtol=1e-12)


def test_storage_tabular_arrow_duckdb_and_xarray_exports() -> None:
    """Result and EnsembleResult export storage hydrographs to dict, Arrow, DuckDB, Pandas, Polars, and xarray."""
    import duckdb
    import pandas as pd
    import polars as pl

    net = venant.Network(epoch="2025-05-01T00:00:00Z")
    net.add_reach("main", dx=50.0, bed=np.linspace(0.5, 0.0, 10), width=10.0, manning=0.025, initial_stage=2.6)
    net.add_pulse_boundary("main", "left", "discharge", base=25.0)
    net.add_pulse_boundary("main", "right", "stage", base=2.2)
    net.add_gauge("mid", "main", distance_m=250.0)
    net.add_storage_cell("fp1", elevations=[0.8, 4.0], volumes=[0.0, 16000.0], initial_stage=1.8, rainfall=1.0)
    net.add_storage_cell("fp2", elevations=[0.6, 4.0], volumes=[0.0, 12000.0], initial_volume=200.0)
    net.add_levee_link("main", "fp1", crest=2.1, length=40.0, distance_m=250.0)
    net.add_storage_link("fp1", "fp2", crest=1.2, width=5.0, kind="orifice", opening=0.5)

    res = net.solve(duration=180.0, sample_interval=60.0, backend="cpu", scheme="second")
    arrow_tbl = res.storage_to_arrow()
    assert arrow_tbl.column_names == ["timestamp", "time_s", "storage", "stage_m", "volume_m3"]
    assert arrow_tbl.num_rows == len(res.times) * 2
    assert arrow_tbl.schema.metadata is not None
    assert arrow_tbl.schema.metadata[b"epoch"] == b"2025-05-01T00:00:00Z"

    con = duckdb.connect()
    try:
        rows = con.sql(
            "SELECT storage, MAX(stage_m) AS peak_stage, MAX(volume_m3) AS peak_vol "
            "FROM arrow_tbl GROUP BY storage ORDER BY storage"
        ).fetchall()
    finally:
        con.close()
    assert [r[0] for r in rows] == ["fp1", "fp2"]
    assert rows[0][1] == pytest.approx(float(np.max(res.storage_stage[:, 0])))
    assert rows[1][2] == pytest.approx(float(np.max(res.storage_volume[:, 1])))

    df_pd = res.storage_to_dataframe()
    assert isinstance(df_pd, pd.DataFrame)
    assert list(df_pd.columns) == ["timestamp", "time_s", "storage", "stage_m", "volume_m3"]
    assert len(df_pd) == len(res.times) * 2

    df_pl = res.storage_to_polars()
    assert isinstance(df_pl, pl.DataFrame)
    assert df_pl.columns == ["timestamp", "time_s", "storage", "stage_m", "volume_m3"]
    assert df_pl.height == len(res.times) * 2

    ds = res.to_xarray()
    assert list(ds.coords["storage"].values) == ["fp1", "fp2"]
    np.testing.assert_allclose(ds["storage_stage"].values, res.storage_stage)
    np.testing.assert_allclose(ds["storage_volume"].values, res.storage_volume)

    # Empty storage case returns typed 0-row tables and omits xarray storage dim.
    net_1d = venant.Network()
    net_1d.add_reach("r", dx=50.0, bed=0.0, width=10.0, initial_stage=2.0, cells=6)
    net_1d.add_wall("r", "left")
    net_1d.add_wall("r", "right")
    net_1d.add_gauge("g", "r", distance_m=150.0)
    res_1d = net_1d.solve(duration=60.0, sample_interval=30.0, backend="cpu")
    empty_arrow = res_1d.storage_to_arrow()
    assert empty_arrow.column_names == ["time_s", "storage", "stage_m", "volume_m3"]
    assert empty_arrow.num_rows == 0
    assert res_1d.storage_to_dataframe().empty
    assert res_1d.storage_to_polars().height == 0
    assert "storage" not in res_1d.to_xarray().coords

    # Ensemble storage exports + DuckDB aggregation + xarray 3D storage vars.
    ens = venant.sweep_ensemble(
        net,
        {"run_id": ["low_n", "high_n"], "manning_scale": [0.9, 1.1]},
        duration=180.0,
        sample_interval=60.0,
        backend="cpu",
    )
    ens_arrow = ens.storage_to_arrow()
    assert ens_arrow.column_names == ["run_id", "timestamp", "time_s", "storage", "stage_m", "volume_m3"]
    assert ens_arrow.num_rows == 2 * len(res.times) * 2
    assert len(ens.storage_to_dataframe()) == ens_arrow.num_rows
    assert ens.storage_to_polars().height == ens_arrow.num_rows

    con = duckdb.connect()
    try:
        ens_rows = con.sql(
            "SELECT run_id, COUNT(DISTINCT storage) AS n_basins FROM ens_arrow GROUP BY run_id ORDER BY run_id"
        ).fetchall()
    finally:
        con.close()
    assert ens_rows == [("high_n", 2), ("low_n", 2)]

    ens_ds = ens.to_xarray()
    assert ens_ds["storage_volume"].dims == ("run", "time", "storage")
    assert ens_ds["storage_volume"].shape == (2, len(res.times), 2)

    # Heterogeneous storage cells across ensemble members fail fast in to_xarray().
    net_no_epoch = venant.Network()
    net_no_epoch.add_reach("r", dx=50.0, bed=0.0, width=10.0, initial_stage=2.0, cells=6)
    net_no_epoch.add_wall("r", "left")
    net_no_epoch.add_wall("r", "right")
    net_no_epoch.add_gauge("g", "r", distance_m=150.0)
    net_no_epoch.add_storage_cell("only_one", elevations=[0.0, 4.0], volumes=[0.0, 4000.0], initial_volume=100.0)
    net_no_epoch.add_levee_link("r", "only_one", crest=1.5, length=10.0, distance_m=150.0)
    het_ens = venant.solve_ensemble([net_1d, net_no_epoch], duration=60.0, sample_interval=30.0, backend="cpu")
    with pytest.raises(ValueError, match="uniform storage names"):
        het_ens.to_xarray()
    assert het_ens.storage_to_arrow().num_rows == 3

    from dataclasses import replace

    bad_res = replace(res, storage_stage=np.empty((0, 0), dtype=np.float64))
    with pytest.raises(ValueError, match="storage arrays must have shape"):
        bad_res.storage_to_dict()


# ---------------------------------------------------------------------------
# 6. Exact Discrete Adjoints (CPU FD-verified + Metal Parity)
# ---------------------------------------------------------------------------


def _build_adjoint_q2d_network() -> venant.Network:
    """Smooth curved-profile network with river levee weir, time-evolving breach, rainfall, and inter-basin orifice."""
    s = np.arange(10, dtype=np.float64)
    net = venant.Network()
    net.add_reach(
        "main",
        dx=45.0,
        bed=np.linspace(0.65, 0.15, 10),
        width=10.5,
        manning=0.026,
        initial_stage=np.linspace(3.10, 2.75, 10) + 0.03 * np.sin(0.7 * s + 0.3),
    )
    net.add_pulse_boundary("main", "left", "discharge", base=28.0, amplitude=18.0, start=20.0, duration=140.0)
    net.add_pulse_boundary("main", "right", "stage", base=2.70)
    net.add_gauge("g_up", "main", distance_m=120.0)
    net.add_gauge("g_dn", "main", distance_m=360.0)

    net.add_storage_cell(
        "fp1", elevations=[0.8, 2.2, 4.6], volumes=[0.0, 9000.0, 39000.0], initial_stage=2.05, rainfall=2.5
    )
    net.add_storage_cell(
        "fp2", elevations=[0.6, 2.0, 4.4], volumes=[0.0, 8000.0, 32000.0], initial_stage=1.55, rainfall=1.2
    )
    # Link 0: river-to-fp1 weir at cell 3
    net.add_levee_link("main", "fp1", crest=2.15, length=35.0, distance_m=150.0, discharge_coeff=0.58, name="lev_weir")
    # Link 1: river-to-fp1 time-evolving breach at cell 6 (active during [15, 135] s!)
    net.add_levee_link(
        "main",
        "fp1",
        crest=2.55,
        width=2.0,
        distance_m=285.0,
        discharge_coeff=0.60,
        kind="breach",
        final_crest=1.75,
        final_width=16.0,
        breach_start=15.0,
        breach_duration=120.0,
        name="lev_breach",
    )
    # Link 2: fp1-to-fp2 orifice
    net.add_storage_link(
        "fp1", "fp2", crest=1.45, width=8.0, discharge_coeff=0.62, kind="orifice", opening=0.75, name="fp_orif"
    )
    return net


def _q2d_loss(
    case: venant.Case,
    duration: float,
    sample_interval: float,
    scheme: venant.Scheme,
    w_s: np.ndarray,
    w_q: np.ndarray,
    w_ss: np.ndarray,
    w_sv: np.ndarray,
) -> float:
    res = venant.solve(case, duration=duration, sample_interval=sample_interval, backend="cpu", scheme=scheme)
    return float(
        np.sum(res.stage[1:] * w_s)
        + np.sum(res.discharge[1:] * w_q)
        + np.sum(res.storage_stage * w_ss)
        + np.sum(res.storage_volume * w_sv)
    )


@pytest.mark.parametrize("scheme", ["first", "second"])
def test_adjoint_quasi2d_storage_cpu(scheme: venant.Scheme) -> None:
    """CPU discrete adjoint matches central finite differences for storage initial volumes, rainfall, links, and river cells."""
    net = _build_adjoint_q2d_network()
    case = net.to_case()
    duration = 120.0
    sample_interval = 30.0
    n_times = len(venant.sample_times(duration, sample_interval))
    n_gauges = len(case.gauges)
    n_storage = len(case.storage_cells)

    rng = np.random.default_rng(23)
    w_s = rng.uniform(0.4, 1.2, size=(n_times - 1, n_gauges))
    w_q = rng.uniform(-0.05, 0.05, size=(n_times - 1, n_gauges))
    w_ss = rng.uniform(0.5, 1.5, size=(n_times, n_storage))
    w_sv = rng.uniform(1e-4, 4e-4, size=(n_times, n_storage))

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
        cotangent_storage_stage=w_ss,
        cotangent_storage_volume=w_sv,
        backend="cpu",
        scheme=scheme,
    )

    eps = 1e-5

    def clone_case() -> venant.Case:
        return venant.Case(**{f: getattr(case, f).copy() for f in case.__dataclass_fields__})

    def check(grad_val: float, mutate: Any, label: str) -> None:
        cp, cm = clone_case(), clone_case()
        mutate(cp, +eps)
        mutate(cm, -eps)
        fd = (
            _q2d_loss(cp, duration, sample_interval, scheme, w_s, w_q, w_ss, w_sv)
            - _q2d_loss(cm, duration, sample_interval, scheme, w_s, w_q, w_ss, w_sv)
        ) / (2.0 * eps)
        scale = max(1.0, abs(fd), abs(grad_val))
        assert abs(grad_val - fd) / scale < 1e-5, f"{label}: ad={grad_val:.8e}, fd={fd:.8e}"

    for s in range(n_storage):
        check(
            float(vjp.d_storage_initial[s]),
            lambda c, d, idx=s: c.storage_cells["initial_volume"].__setitem__(
                idx, c.storage_cells["initial_volume"][idx] + d
            ),
            f"storage[{s}].initial_volume",
        )
        check(
            float(vjp.d_storage_rainfall[s]),
            lambda c, d, idx=s: c.storage_cells["rainfall"].__setitem__(idx, c.storage_cells["rainfall"][idx] + d),
            f"storage[{s}].rainfall",
        )

    for li in range(len(case.storage_links)):
        check(
            float(vjp.d_storage_link_crest[li]),
            lambda c, d, idx=li: c.storage_links["crest"].__setitem__(idx, c.storage_links["crest"][idx] + d),
            f"link[{li}].crest",
        )
        check(
            float(vjp.d_storage_link_width[li]),
            lambda c, d, idx=li: c.storage_links["width"].__setitem__(idx, c.storage_links["width"][idx] + d),
            f"link[{li}].width",
        )
        check(
            float(vjp.d_storage_link_coeff[li]),
            lambda c, d, idx=li: c.storage_links["discharge_coeff"].__setitem__(
                idx, c.storage_links["discharge_coeff"][idx] + d
            ),
            f"link[{li}].coeff",
        )

    # Check river cells hosting the levee weir (cell 3) and breach (cell 6)
    for ci in (3, 6):
        check(
            float(vjp.d_initial_area[ci]),
            lambda c, d, idx=ci: c.initial["area"].__setitem__(idx, c.initial["area"][idx] + d),
            f"river[{ci}].initial_area",
        )
        check(
            float(vjp.d_bed[ci]),
            lambda c, d, idx=ci: c.cells["bed"].__setitem__(idx, c.cells["bed"][idx] + d),
            f"river[{ci}].bed",
        )


@pytest.mark.metal
@pytest.mark.parametrize("scheme", ["first", "second"])
def test_forward_and_adjoint_quasi2d_storage_metal(scheme: venant.Scheme) -> None:
    """Metal forward and discrete adjoint match CPU across Quasi-2D storage cells, breach, rainfall, and inter-basin links."""
    net = _build_adjoint_q2d_network()
    case = net.to_case()
    duration = 120.0
    sample_interval = 30.0
    n_times = len(venant.sample_times(duration, sample_interval))
    n_gauges = len(case.gauges)
    n_storage = len(case.storage_cells)

    rng = np.random.default_rng(29)
    cot_s = np.zeros((n_times, n_gauges), dtype=np.float64)
    cot_q = np.zeros((n_times, n_gauges), dtype=np.float64)
    cot_s[1:] = rng.uniform(0.4, 1.2, size=(n_times - 1, n_gauges))
    cot_q[1:] = rng.uniform(-0.05, 0.05, size=(n_times - 1, n_gauges))
    cot_ss = rng.uniform(0.5, 1.5, size=(n_times, n_storage))
    cot_sv = rng.uniform(1e-4, 4e-4, size=(n_times, n_storage))

    vjp_cpu = venant.case_vjp(
        case,
        duration=duration,
        sample_interval=sample_interval,
        cotangent_stage=cot_s,
        cotangent_discharge=cot_q,
        cotangent_storage_stage=cot_ss,
        cotangent_storage_volume=cot_sv,
        backend="cpu",
        scheme=scheme,
    )
    vjp_gpu = venant.case_vjp(
        case,
        duration=duration,
        sample_interval=sample_interval,
        cotangent_stage=cot_s,
        cotangent_discharge=cot_q,
        cotangent_storage_stage=cot_ss,
        cotangent_storage_volume=cot_sv,
        backend="metal",
        scheme=scheme,
    )

    np.testing.assert_allclose(vjp_gpu.forward.stage, vjp_cpu.forward.stage, rtol=1e-3, atol=2e-3)
    np.testing.assert_allclose(vjp_gpu.forward.storage_stage, vjp_cpu.forward.storage_stage, rtol=1e-3, atol=2e-3)
    np.testing.assert_allclose(vjp_gpu.forward.storage_volume, vjp_cpu.forward.storage_volume, rtol=2e-3, atol=5.0)
    assert vjp_gpu.forward.volume_residual < 1e-4

    for attr in (
        "d_storage_initial",
        "d_storage_rainfall",
        "d_storage_link_crest",
        "d_storage_link_width",
        "d_storage_link_coeff",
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
def test_forward_and_adjoint_quasi2d_storage_cuda(backend: venant.Backend, scheme: venant.Scheme) -> None:
    """CUDA FP32/FP64 forward and discrete adjoint match CPU across Quasi-2D storage cells, breach, rainfall, and inter-basin links."""
    if not venant._core._cuda_available():
        pytest.skip("CUDA GPU device not available")

    net = _build_adjoint_q2d_network()
    case = net.to_case()
    duration = 120.0
    sample_interval = 30.0
    n_times = len(venant.sample_times(duration, sample_interval))
    n_gauges = len(case.gauges)
    n_storage = len(case.storage_cells)

    rng = np.random.default_rng(29)
    cot_s = np.zeros((n_times, n_gauges), dtype=np.float64)
    cot_q = np.zeros((n_times, n_gauges), dtype=np.float64)
    cot_s[1:] = rng.uniform(0.4, 1.2, size=(n_times - 1, n_gauges))
    cot_q[1:] = rng.uniform(-0.05, 0.05, size=(n_times - 1, n_gauges))
    cot_ss = rng.uniform(0.5, 1.5, size=(n_times, n_storage))
    cot_sv = rng.uniform(1e-4, 4e-4, size=(n_times, n_storage))

    vjp_cpu = venant.case_vjp(
        case,
        duration=duration,
        sample_interval=sample_interval,
        cotangent_stage=cot_s,
        cotangent_discharge=cot_q,
        cotangent_storage_stage=cot_ss,
        cotangent_storage_volume=cot_sv,
        backend="cpu",
        scheme=scheme,
    )
    vjp_gpu = venant.case_vjp(
        case,
        duration=duration,
        sample_interval=sample_interval,
        cotangent_stage=cot_s,
        cotangent_discharge=cot_q,
        cotangent_storage_stage=cot_ss,
        cotangent_storage_volume=cot_sv,
        backend=backend,
        scheme=scheme,
    )

    if backend == "cuda-fp64":
        np.testing.assert_allclose(vjp_gpu.forward.stage, vjp_cpu.forward.stage, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(vjp_gpu.forward.storage_stage, vjp_cpu.forward.storage_stage, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(
            vjp_gpu.forward.storage_volume, vjp_cpu.forward.storage_volume, rtol=1e-10, atol=1e-8
        )
        assert vjp_gpu.forward.volume_residual < 1e-10
    else:
        np.testing.assert_allclose(vjp_gpu.forward.stage, vjp_cpu.forward.stage, rtol=1e-3, atol=2e-3)
        np.testing.assert_allclose(vjp_gpu.forward.storage_stage, vjp_cpu.forward.storage_stage, rtol=1e-3, atol=2e-3)
        np.testing.assert_allclose(vjp_gpu.forward.storage_volume, vjp_cpu.forward.storage_volume, rtol=2e-3, atol=5.0)
        assert vjp_gpu.forward.volume_residual < 1e-4

    tol_g = 1e-8 if backend == "cuda-fp64" else 2e-2
    for attr in (
        "d_storage_initial",
        "d_storage_rainfall",
        "d_storage_link_crest",
        "d_storage_link_width",
        "d_storage_link_coeff",
        "d_initial_area",
        "d_bed",
    ):
        g_cpu = getattr(vjp_cpu, attr)
        g_gpu = getattr(vjp_gpu, attr)
        denom = max(1e-6, float(np.linalg.norm(g_cpu)))
        rel = float(np.linalg.norm(g_gpu - g_cpu)) / denom
        assert rel < tol_g, f"{attr} {backend} vs CPU mismatch: rel={rel:.4e}, cpu={g_cpu}, gpu={g_gpu}"
