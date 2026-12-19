"""Behavioral and edge-case tests for QoL helpers: backends/doctor, hot-start, profiles, repr/summary, and CLI sweep."""

from __future__ import annotations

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
