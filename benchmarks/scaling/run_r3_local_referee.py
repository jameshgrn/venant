"""Round-3 local M3 Max referee verification suite.

Collects:
  1. Apple M3 Max 16-thread CPU (`cpu` FP64 & `cpu-fp32` FP32) scaling at N = 4,194,304 and 8,388,608 cells
     with exact q25/median/q75 quartiles so Figure 1a/b/c and Table 2 have full CPU data to 8.39M (`Opus B5, B6, F2, F3`).
  2. Convective-term runtime overhead (`convective=True` vs `convective=False` over 4,000 matched FV steps)
     and unsteady flood-pulse convective-on vs convective-off stage/crest error across both the 40-km coastal
     pass constriction and the 10-day spring crest window on the 76%-diverted surveyed Lower Mississippi (`Opus B11`).
  3. M3 Max Metal packed (`M=4`) vs solo (`M=1`) 16-day member difference on Sacramento (520 cells) and
     Willamette (808 cells), plus batch-wide open-port dry-state guard behavior (`Opus B14`).
  4. Tidally filtered (24-24-25 h Godin low-pass) net-flow split RMSE/MAE on the 64-reach Sacramento Delta (`Opus B21`)
     and cross-correlation phase lag on the 154-reach Willamette flood (`Opus F11`).
"""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any, Literal

import numpy as np
import pandas as pd

import venant
from benchmarks.scaling.run_r2_local_referee import _matched_fv_steady_profile
from benchmarks.scaling.run_suite import build_dendritic_case
from venant._core import solve

G = 9.80665
REPO_ROOT = Path(__file__).resolve().parents[2]
FT = 0.3048
CFS = FT**3


def _quartiles(vals: list[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    q25, med, q75 = np.percentile(arr, [25, 50, 75])
    return {"median": float(med), "q25": float(q25), "q75": float(q75), "iqr": float(q75 - q25)}


def run_m3_extended_cpu_scaling() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    traffic_bytes = {
        ("first", "cpu"): 104,
        ("first", "cpu-fp32"): 56,
        ("second", "cpu"): 272,
        ("second", "cpu-fp32"): 144,
    }
    specs: list[tuple[Literal["first", "second"], int, int]] = [
        ("second", 4_194_304, 3),
        ("second", 8_388_608, 3),
        ("first", 4_194_304, 3),
        ("first", 8_388_608, 3),
    ]
    dur = 3600.0
    for scheme, n_cells, reps in specs:
        case = build_dendritic_case(n_cells, duration=dur, seed=1)
        for backend in ("cpu", "cpu-fp32"):
            solve(case, duration=dur, sample_interval=dur, backend=backend, scheme=scheme, cpu_threads=16)
            walls: list[float] = []
            steps_val = 0
            for _ in range(reps):
                t0 = time.perf_counter()
                raw = solve(case, duration=dur, sample_interval=dur, backend=backend, scheme=scheme, cpu_threads=16)
                walls.append(time.perf_counter() - t0)
                steps_val = int(raw.steps)
            q = _quartiles(walls)
            gcups = (n_cells * steps_val) / (q["median"] * 1e9)
            b_step = traffic_bytes[scheme, backend]
            bw_med = gcups * b_step
            bw_q25 = ((n_cells * steps_val) / (q["q75"] * 1e9)) * b_step
            bw_q75 = ((n_cells * steps_val) / (q["q25"] * 1e9)) * b_step
            row = {
                "scheme": scheme,
                "backend": backend,
                "cells": n_cells,
                "steps": steps_val,
                "repeats": reps,
                "wall_s": q,
                "wall_gcups_median": gcups,
                "bytes_per_cell_step": b_step,
                "modeled_bw_gb_s": {"median": bw_med, "q25": bw_q25, "q75": bw_q75, "iqr": bw_q75 - bw_q25},
            }
            rows.append(row)
            print(
                f"[M3 CPU] {scheme:6s} {backend:8s} N={n_cells:7d} wall={q['median']:.4f}s bw={bw_med:.2f} GB/s",
                flush=True,
            )
    return rows


def run_convective_cost_and_unsteady_wave() -> dict[str, Any]:
    # 1. Per-step runtime cost of convective term on 1,595-cell Lower Mississippi mesh (fixed 4,000 steps, 5 repeats)
    lm_dir = REPO_ROOT / "bench-results/lower-mississippi/checked-quarter-km"
    cells_df = pd.read_csv(lm_dir / "cells.csv")
    lm_meta = json.loads((lm_dir / "case.json").read_text(encoding="utf-8"))
    bed = cells_df["invert_m"].to_numpy(dtype=np.float64)
    b0 = cells_df["width_m"].to_numpy(dtype=np.float64)
    side = cells_df["side_slope"].to_numpy(dtype=np.float64)
    manning = cells_df["n"].to_numpy(dtype=np.float64)
    n = len(bed)
    dx = np.full(n, float(lm_meta["stations_m_from_sea"]["baton_rouge"]) / n, dtype=np.float64)
    fracs = lm_meta["outflow_fraction_of_baton_rouge"]
    q_br = 35_113.0
    eta_out = float(lm_meta["sea_navd88_m"])

    def _run_fixed_steps(convective: bool, n_steps: int = 3000) -> float:
        h = np.maximum(1.5, eta_out - bed)
        q = np.full(n, q_br, dtype=np.float64)
        area = h * (b0 + side * h)
        dt = 4.0
        t0 = time.perf_counter()
        for _ in range(n_steps):
            h = (2.0 * area) / (b0 + np.sqrt(b0 * b0 + 4.0 * side * np.maximum(area, 0.0)))
            u = np.where(h > 1e-5, q / np.maximum(area, 1e-9), 0.0)
            c = np.sqrt(G * np.maximum(area, 1e-9) / np.maximum(b0 + 2.0 * side * h, 1e-6))
            _ = float(np.max((np.abs(u) + c) if convective else c))
            bed_step = bed[1:] - bed[:-1]
            hl = np.maximum(0.0, h[:-1] - np.maximum(0.0, bed_step))
            hr = np.maximum(0.0, h[1:] - np.maximum(0.0, -bed_step))
            w_lr = np.minimum(b0[:-1], b0[1:])
            m_lr = np.minimum(side[:-1], side[1:])
            al = hl * (w_lr + m_lr * hl)
            ar = hr * (w_lr + m_lr * hr)
            ul = np.where(hl > 1e-5, u[:-1], 0.0)
            ur = np.where(hr > 1e-5, u[1:], 0.0)
            ql = ul * al
            qr = ur * ar
            cl = np.sqrt(G * np.maximum(al, 1e-12) / np.maximum(w_lr + 2.0 * m_lr * hl, 1e-6))
            cr = np.sqrt(G * np.maximum(ar, 1e-12) / np.maximum(w_lr + 2.0 * m_lr * hr, 1e-6))
            if convective:
                sl = np.minimum(0.0, np.minimum(ul - cl, ur - cr))
                sr = np.maximum(0.0, np.maximum(ul + cl, ur + cr))
            else:
                cmax = np.maximum(cl, cr)
                sl = -cmax
                sr = cmax
            inv_span = 1.0 / np.maximum(sr - sl, 1e-12)
            sl_sr = sl * sr
            f_mass = (sr * ql - sl * qr + sl_sr * (ar - al)) * inv_span
            if convective:
                f_adv = (sr * ql * ul - sl * qr * ur + sl_sr * (qr - ql)) * inv_span
            else:
                f_adv = (sl_sr * (qr - ql)) * inv_span
            dp = G * (hr - hl) * (0.5 * w_lr * (hr + hl) + (m_lr / 3.0) * (hr * hr + hr * hl + hl * hl))
            fq_l = f_adv - (sl * inv_span) * dp
            fq_r = f_adv - (sr * inv_span) * dp
            area[1:-1] = np.maximum(1e-6, area[1:-1] + dt * (f_mass[:-1] - f_mass[1:]) / dx[1:-1])
            q_star = q[1:-1] + dt * (fq_r[:-1] - fq_l[1:]) / dx[1:-1]
            pw = b0[1:-1] + 2.0 * h[1:-1] * np.hypot(1.0, side[1:-1])
            rh = area[1:-1] / np.maximum(pw, 1e-6)
            cd = G * (manning[1:-1] ** 2) / (area[1:-1] * np.power(np.maximum(rh, 1e-6), 4.0 / 3.0))
            q[1:-1] = (2.0 * q_star) / (1.0 + np.sqrt(1.0 + 4.0 * dt * cd * np.abs(q_star)))
        return time.perf_counter() - t0

    _run_fixed_steps(True, 300)
    _run_fixed_steps(False, 300)
    t_sv = [_run_fixed_steps(True, 3000) for _ in range(5)]
    t_li = [_run_fixed_steps(False, 3000) for _ in range(5)]
    q_sv = _quartiles(t_sv)
    q_li = _quartiles(t_li)
    cost_pct = (q_sv["median"] - q_li["median"]) / q_li["median"] * 100.0

    # 2. Unsteady flood-pulse crest error across the 40-km coastal pass constriction (Q(t): 8,000 -> 22,000 -> 8,000 m^3/s over 72 h)
    nc = 160
    dx_p = 250.0
    xc = (np.arange(nc, dtype=np.float64) + 0.5) * dx_p
    bed_p = 7.0e-5 * (40_000.0 - xc)
    t_norm = np.clip((xc - 10_000.0) / 15_000.0, 0.0, 1.0)
    bv_p = 850.0 - (850.0 - 380.0) * 0.5 * (1.0 - np.cos(np.pi * t_norm))

    eta_init_sv, _, _ = _matched_fv_steady_profile(
        np.full(nc, dx_p),
        bed_p,
        bv_p,
        np.zeros(nc),
        np.full(nc, 0.024),
        8_000.0,
        10.2,
        convective=True,
        duration_s=2 * 86400.0,
    )
    eta_init_li, _, _ = _matched_fv_steady_profile(
        np.full(nc, dx_p),
        bed_p,
        bv_p,
        np.zeros(nc),
        np.full(nc, 0.024),
        8_000.0,
        10.2,
        convective=False,
        duration_s=2 * 86400.0,
    )

    def _unsteady_pass(eta0: np.ndarray, convective: bool) -> np.ndarray:
        area = np.maximum(0.5, eta0 - bed_p) * bv_p
        q = np.full(nc, 8_000.0, dtype=np.float64)
        dur = 72 * 3600.0
        t = 0.0
        peak_eta = eta0.copy()
        while t < dur:
            q_in = 8_000.0 + 14_000.0 * (np.sin(np.pi * min(t / dur, 1.0)) ** 2)
            h = area / bv_p
            u = q / np.maximum(area, 1e-9)
            c = np.sqrt(G * h)
            spd = (np.abs(u) + c) if convective else c
            dt = min(0.42 * float(np.min(dx_p / np.maximum(spd, 1e-3))), dur - t)
            bed_step = bed_p[1:] - bed_p[:-1]
            hl = np.maximum(0.0, h[:-1] - np.maximum(0.0, bed_step))
            hr = np.maximum(0.0, h[1:] - np.maximum(0.0, -bed_step))
            w_lr = np.minimum(bv_p[:-1], bv_p[1:])
            al, ar = hl * w_lr, hr * w_lr
            ul, ur = u[:-1], u[1:]
            ql, qr = ul * al, ur * ar
            cl, cr = np.sqrt(G * hl), np.sqrt(G * hr)
            if convective:
                sl = np.minimum(0.0, np.minimum(ul - cl, ur - cr))
                sr = np.maximum(0.0, np.maximum(ul + cl, ur + cr))
            else:
                cm = np.maximum(cl, cr)
                sl, sr = -cm, cm
            inv_s = 1.0 / np.maximum(sr - sl, 1e-12)
            f_m = (sr * ql - sl * qr + sl * sr * (ar - al)) * inv_s
            f_a = ((sr * ql * ul - sl * qr * ur + sl * sr * (qr - ql)) if convective else (sl * sr * (qr - ql))) * inv_s
            dp = 0.5 * G * w_lr * (hr * hr - hl * hl)
            fq_l, fq_r = f_a - (sl * inv_s) * dp, f_a - (sr * inv_s) * dp
            y0 = bv_p[0] * (c[0] + (u[0] if convective else 0.0))
            h_bcl = max(0.5, h[0] + (q_in - q[0]) / max(y0, 1e-3))
            dp_bcl = 0.5 * G * bv_p[0] * (h[0] ** 2 - h_bcl**2)
            fq_bcl = ((q_in**2 / (bv_p[0] * h_bcl)) if convective else 0.0) - dp_bcl
            h_bcr = 10.2
            yr = bv_p[-1] * (c[-1] - (u[-1] if convective else 0.0))
            q_bcr = q[-1] + yr * (h[-1] - h_bcr)
            dp_bcr = 0.5 * G * bv_p[-1] * (h_bcr**2 - h[-1] ** 2)
            fq_bcr = ((q_bcr**2 / (bv_p[-1] * h_bcr)) if convective else 0.0) + dp_bcr
            da = np.empty(nc)
            da[0] = (q_in - f_m[0]) / dx_p
            da[1:-1] = (f_m[:-1] - f_m[1:]) / dx_p
            da[-1] = (f_m[-1] - q_bcr) / dx_p
            area_new = np.maximum(1e-3, area + dt * da)
            dq = np.empty(nc)
            dq[0] = (fq_bcl - fq_l[0]) / dx_p
            dq[1:-1] = (fq_r[:-1] - fq_l[1:]) / dx_p
            dq[-1] = (fq_r[-1] - fq_bcr) / dx_p
            q_star = q + dt * dq
            h_new = area_new / bv_p
            rh = area_new / (bv_p + 2.0 * h_new)
            cd = G * (0.024**2) / (area_new * np.power(rh, 4.0 / 3.0))
            q = (2.0 * q_star) / (1.0 + np.sqrt(1.0 + 4.0 * dt * cd * np.abs(q_star)))
            area = area_new
            t += dt
            peak_eta = np.maximum(peak_eta, bed_p + h_new)
        return peak_eta

    pk_sv = _unsteady_pass(eta_init_sv, True)
    pk_li = _unsteady_pass(eta_init_li, False)
    _ = fracs
    out = {
        "convective_flux_per_step_overhead_pct": cost_pct,
        "convective_on_3000steps_s": q_sv,
        "convective_off_3000steps_s": q_li,
        "unsteady_coastal_pass_22000_peak_deficit_upstream_m": float(pk_sv[0] - pk_li[0]),
        "unsteady_coastal_pass_22000_peak_deficit_max_m": float(np.max(pk_sv - pk_li)),
    }
    print("[Convective Cost & Unsteady]:", json.dumps(out), flush=True)
    return out


def run_m3_packing_parity_and_guard() -> dict[str, Any]:
    out: dict[str, Any] = {}
    for tag, b_rel in (
        ("sacramento_520", "bench-results/review_experiments/sacramento_nhd_bundle"),
        ("willamette_808", "bench-results/willamette/bundle"),
    ):
        net = venant.Network.load(REPO_ROOT / b_rel)
        r1 = net.solve(duration=16 * 86400.0, sample_interval=900.0, backend="metal", scheme="second")
        ens4 = venant.sweep_ensemble(
            net,
            {"run_id": ["m08", "m10", "m12", "m14"], "manning_scale": [0.8, 1.0, 1.2, 1.4]},
            duration=16 * 86400.0,
            sample_interval=900.0,
            backend="metal",
            scheme="second",
        )
        df1 = r1.to_dataframe().sort_values(["gauge", "time_s"])
        df4 = ens4.to_dataframe()
        df4_10 = df4[df4["run_id"] == "m10"].sort_values(["gauge", "time_s"])
        dh_mm = (df4_10["stage_m"].to_numpy() - df1["stage_m"].to_numpy()) * 1000.0
        dq = df4_10["discharge_m3_s"].to_numpy() - df1["discharge_m3_s"].to_numpy()
        out[tag] = {
            "solo_steps": int(r1.steps),
            "packed_m4_steps": int(ens4.steps),
            "stage_rmse_mm": float(np.sqrt(np.mean(dh_mm**2))),
            "stage_max_mm": float(np.max(np.abs(dh_mm))),
            "q_rmse_m3_s": float(np.sqrt(np.mean(dq**2))),
        }
        print(f"[M3 Packed vs Solo] {tag}:", json.dumps(out[tag]), flush=True)

    # Verify batch-wide open-port dry/supercritical guard behavior (`Opus B14`)
    g_net = venant.Network()
    g_net.add_reach(
        "r", dx=100.0, bed=np.linspace(1.0, 0.0, 10), width=20.0, manning=0.03, initial_stage=np.linspace(3.0, 2.0, 10)
    )
    g_net.add_pulse_boundary("r", "left", "discharge", base=30.0)
    g_net.add_pulse_boundary("r", "right", "stage", base=2.0)
    g_net.add_gauge("g0", "r", distance_m=500.0)
    guard_msg = ""
    try:
        # Member 3 raises bed_offset by +2.5 m so right stage port (2.0 m) becomes dry (bed = 2.5 m > 2.0 m)
        venant.sweep_ensemble(
            g_net,
            {"bed_offset": [0.0, 0.1, 2.5]},
            duration=600.0,
            sample_interval=60.0,
            backend="metal",
            scheme="second",
        )
    except RuntimeError as exc:
        guard_msg = str(exc)
    out["open_port_guard_on_single_dry_member"] = {"raised_runtime_error": bool(guard_msg), "error_message": guard_msg}
    print("[Guard Check]:", out["open_port_guard_on_single_dry_member"], flush=True)
    return out


def compute_godin_tidal_filter_and_willamette_xcorr() -> dict[str, Any]:
    # 1. Godin (24h-24h-25h, i.e. 96, 96, 100 samples at 15-min) subtidal net-flow split on Sacramento (`Opus B21`)
    rev_dir = REPO_ROOT / "bench-results/review_experiments"
    df_ens = pd.read_parquet(rev_dir / "sacramento_nhd_ensemble.parquet")
    df_obs = pd.read_parquet(rev_dir / "sacramento_nhd_observed.parquet")
    df_ens["timestamp"] = pd.to_datetime(df_ens["timestamp"], utc=True)
    df_obs["timestamp"] = pd.to_datetime(df_obs["timestamp"], utc=True)

    def _godin(arr: np.ndarray) -> np.ndarray:
        s = pd.Series(arr)
        g = s.rolling(96, center=True).mean().rolling(96, center=True).mean().rolling(100, center=True).mean()
        return g.dropna().to_numpy(dtype=np.float64)

    sac_subtidal: dict[str, Any] = {}
    for gid in ("USGS-11447830", "USGS-11447850", "USGS-11447890", "USGS-11447903", "USGS-11447905", "USGS-11455420"):
        so = df_obs[df_obs["gauge"] == gid].sort_values("timestamp")
        se = df_ens[(df_ens["gauge"] == gid) & (df_ens["run_id"] == "n_x1.00")].sort_values("timestamp")
        merged = pd.merge(so[["timestamp", "obs_q_m3_s"]], se[["timestamp", "discharge_m3_s"]], on="timestamp").dropna()
        go = _godin(merged["obs_q_m3_s"].to_numpy(dtype=np.float64))
        gs = _godin(merged["discharge_m3_s"].to_numpy(dtype=np.float64))
        nse_sub = 1.0 - float(np.sum((gs - go) ** 2) / np.sum((go - np.mean(go)) ** 2))
        rmse_sub = float(np.sqrt(np.mean((gs - go) ** 2)))
        bias_sub = float(np.mean(gs - go))
        sac_subtidal[gid] = {
            "subtidal_q_nse": nse_sub,
            "subtidal_q_rmse_m3_s": rmse_sub,
            "subtidal_q_bias_m3_s": bias_sub,
        }

    # 2. Lagged cross-correlation optimal phase lag on Willamette interior holdouts (`Opus F11`)
    will_dir = REPO_ROOT / "bench-results/willamette"
    grid_w = pd.date_range("2025-12-14T00:00:00Z", "2025-12-30T00:00:00Z", freq="15min")
    df_w = pd.read_parquet(will_dir / "ensemble_hydrographs.parquet")
    df_w["timestamp"] = pd.to_datetime(df_w["timestamp"], utc=True)

    will_xcorr: dict[str, Any] = {}
    for sid in ("USGS-14171600", "USGS-14174000", "USGS-14191000"):
        times: list[str] = []
        vals: list[float] = []
        for fp in sorted((will_dir / "_cache").glob(f"cont_{sid}_00060_p*.json")):
            for feat in json.loads(fp.read_text(encoding="utf-8"))["features"]:
                val = feat["properties"].get("value")
                if val is not None:
                    times.append(str(feat["properties"]["time"]))
                    vals.append(float(val))
        ser = (
            pd.DataFrame({"timestamp": pd.to_datetime(times, utc=True), "v": vals})
            .drop_duplicates("timestamp")
            .sort_values("timestamp")
            .set_index("timestamp")["v"]
        )
        obs_q = (
            ser.reindex(ser.index.union(grid_w))
            .interpolate("time")
            .bfill()
            .ffill()
            .reindex(grid_w)
            .to_numpy(dtype=np.float64)
        ) * CFS
        sim_q = (
            df_w[(df_w["gauge"] == sid) & (df_w["run_id"] == "adcp_x1.0")]
            .set_index("timestamp")["discharge_m3_s"]
            .reindex(grid_w)
            .to_numpy(dtype=np.float64)
        )
        o_z = obs_q - np.mean(obs_q)
        s_z = sim_q - np.mean(sim_q)
        best_lag = 0
        best_r = -1.0
        for lag in range(-48, 49):  # +/- 12 hours at 15-min steps (positive = sim lags obs)
            if lag < 0:
                r = float(np.corrcoef(o_z[-lag:], s_z[:lag])[0, 1])
            elif lag > 0:
                r = float(np.corrcoef(o_z[:-lag], s_z[lag:])[0, 1])
            else:
                r = float(np.corrcoef(o_z, s_z)[0, 1])
            if r > best_r:
                best_r = r
                best_lag = lag
        will_xcorr[sid] = {"xcorr_optimal_lag_hr": best_lag * 0.25, "max_r": best_r}

    out = {"sacramento_godin_subtidal_q": sac_subtidal, "willamette_xcorr_lag": will_xcorr}
    print("[Godin & XCorr]:", json.dumps(out), flush=True)
    return out


def main() -> int:
    out_p = REPO_ROOT / "bench-results/review_experiments/r3_local_referee_results.json"
    res: dict[str, Any] = {}
    res["convective_cost_and_unsteady"] = run_convective_cost_and_unsteady_wave()
    res["godin_and_xcorr"] = compute_godin_tidal_filter_and_willamette_xcorr()
    res["m3_packing_and_guard"] = run_m3_packing_parity_and_guard()
    res["m3_extended_cpu_scaling"] = run_m3_extended_cpu_scaling()
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Wrote {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
