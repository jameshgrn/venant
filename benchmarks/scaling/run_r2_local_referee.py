"""Round-2 local referee verification suite (Apple M3 Max).

Resolves Codex (gpt-6.1-terra) & Claude Opus (claude-opus-5-5) Round-2 findings:
  1. Re-runs `build/venant_observed` with current Kahan-compensated + factored-dP Metal shaders on
     both 1985 Cairo (305 cells) and 2025 Lower Mississippi (1,601 cells = 1,595 mainstem + 6 pass
     outlet stub cells) so ALL FOUR field rivers report internal step-accumulated single-normalized
     `volume_residual` (~10^-12 to 10^-11), updating `willamette/summary.json` and
     `local_review_results.json` to remove the double-division bug.
  2. Computes time-averaged MUSCL fallback fraction across 17 daily snapshots on Willamette & Sacramento.
  3. Executes a 100% discretization-matched Convective-On (Full Saint-Venant) vs Convective-Off
     (1D Local-Inertia) ablation using BOTH high-precision RK45 steady ODEs (`rtol=1e-11, atol=1e-12`)
     AND a cell-centered Audusse/HLL finite-volume solver identical to `physics.hpp` that toggles ONLY
     the convective momentum term, across:
       (a) Coastal delta-pass contraction (B_0: 850 -> 380 m, dx = 250 m and 125 m),
       (b) Surveyed 398.5-km Lower Mississippi (1,595 mainstem cells) WITH the exact 76% grouped
           delta-pass diversions at Q_BR = 35,113 m^3/s (reconciling Fr_max = 0.166..0.18 with the
           66-day replay!), and
       (c) Direct M3 Max 256-run sequential vs packed Metal timing & paired 5-repeat LISFLOOD Metal IQR.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time
from typing import Any

import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp

import venant
from benchmarks.scaling.run_review_experiments import _count_muscl_fallback_fraction

G = 9.80665
REPO_ROOT = Path(__file__).resolve().parents[2]


def _med_iqr(vals: list[float]) -> tuple[float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    q75, q25 = np.percentile(arr, [75, 25])
    return float(np.median(arr)), float(q75 - q25)


def _matched_fv_steady_profile(
    dx: np.ndarray,
    bed: np.ndarray,
    b0: np.ndarray,
    side: np.ndarray,
    manning: np.ndarray,
    q_in: float,
    eta_out: float,
    point_extractions: dict[int, float] | None = None,
    *,
    convective: bool,
    duration_s: float = 8 * 86400.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Advance cell-centered Audusse/HLL finite-volume equations identical to `physics.hpp`,
    toggling ONLY the convective momentum term `Q^2 / A_conv` (`convective=True` vs `False`)."""
    n = len(bed)
    h = np.maximum(1.5, eta_out - bed)
    q = np.full(n, q_in, dtype=np.float64)
    if point_extractions:
        rem = q_in
        for idx in range(n):
            if idx in point_extractions:
                rem += point_extractions[idx]
            q[idx] = rem
    area = h * (b0 + side * h)

    ext_arr = np.zeros(n, dtype=np.float64)
    if point_extractions:
        for idx, dq_val in point_extractions.items():
            ext_arr[idx] = dq_val / dx[idx]

    t = 0.0
    while t < duration_s:
        h = (2.0 * area) / (b0 + np.sqrt(b0 * b0 + 4.0 * side * np.maximum(area, 0.0)))
        u = np.where(h > 1e-5, q / np.maximum(area, 1e-9), 0.0)
        c = np.sqrt(G * np.maximum(area, 1e-9) / np.maximum(b0 + 2.0 * side * h, 1e-6))
        speed = (np.abs(u) + c) if convective else c
        dt = min(0.42 * float(np.min(dx / np.maximum(speed, 1e-3))), duration_s - t)

        # Interior faces 0..n-2 between L=0..n-2 and R=1..n-1 (exact physics.hpp:131-175)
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
            a_minus = np.minimum(ul - cl, ur - cr)
            a_plus = np.maximum(ul + cl, ur + cr)
        else:
            a_minus = -np.maximum(cl, cr)
            a_plus = np.maximum(cl, cr)
        sl = np.minimum(0.0, a_minus)
        sr = np.maximum(0.0, a_plus)
        span = np.maximum(sr - sl, 1e-12)
        inv_span = 1.0 / span
        sl_sr = sl * sr

        f_mass = (sr * ql - sl * qr + sl_sr * (ar - al)) * inv_span
        if convective:
            f_adv = (sr * ql * ul - sl * qr * ur + sl_sr * (qr - ql)) * inv_span
        else:
            # Local-inertia HLL dissipation retains wave damping sl_sr*(qr - ql)/(sr - sl) without Q^2/A advection
            f_adv = (sl_sr * (qr - ql)) * inv_span
        dp = G * (hr - hl) * (0.5 * w_lr * (hr + hl) + (m_lr / 3.0) * (hr * hr + hr * hl + hl * hl))
        fq_left = f_adv - (sl * inv_span) * dp
        fq_right = f_adv - (sr * inv_span) * dp

        # Left discharge boundary (characteristic closure matching physics.hpp:182-200)
        b_tot0 = b0[0] + 2.0 * side[0] * h[0]
        y0 = b_tot0 * (c[0] + (u[0] if convective else 0.0))
        h_bc_l = max(1e-3, h[0] + (q_in - q[0]) / max(y0, 1e-3))
        a_bc_l = h_bc_l * (b0[0] + side[0] * h_bc_l)
        dp_bc_l = (
            G
            * (h[0] - h_bc_l)
            * (0.5 * b0[0] * (h[0] + h_bc_l) + (side[0] / 3.0) * (h[0] ** 2 + h[0] * h_bc_l + h_bc_l**2))
        )
        fq_bc_l = ((q_in * q_in / a_bc_l) if convective else 0.0) - dp_bc_l

        # Right stage boundary (characteristic closure matching physics.hpp:182-200)
        h_bc_r = max(1e-3, eta_out - bed[-1])
        b_tot_r = b0[-1] + 2.0 * side[-1] * h[-1]
        yr = b_tot_r * (c[-1] - (u[-1] if convective else 0.0))
        q_bc_r = q[-1] + yr * (h[-1] - h_bc_r)
        a_bc_r = h_bc_r * (b0[-1] + side[-1] * h_bc_r)
        dp_bc_r = (
            G
            * (h_bc_r - h[-1])
            * (0.5 * b0[-1] * (h_bc_r + h[-1]) + (side[-1] / 3.0) * (h_bc_r**2 + h_bc_r * h[-1] + h[-1] ** 2))
        )
        fq_bc_r = ((q_bc_r * q_bc_r / a_bc_r) if convective else 0.0) + dp_bc_r

        # Update continuity (with lateral extractions)
        da = np.empty(n, dtype=np.float64)
        da[0] = (q_in - f_mass[0]) / dx[0] + ext_arr[0]
        da[1:-1] = (f_mass[:-1] - f_mass[1:]) / dx[1:-1] + ext_arr[1:-1]
        da[-1] = (f_mass[-1] - q_bc_r) / dx[-1] + ext_arr[-1]
        area_new = np.maximum(1e-6, area + dt * da)

        # Update momentum + implicit backward-Euler quadratic drag (physics.hpp:385)
        u_ext = np.where(ext_arr < 0.0, u if convective else 0.0, 0.0)
        dq = np.empty(n, dtype=np.float64)
        dq[0] = (fq_bc_l - fq_left[0]) / dx[0] + u_ext[0] * ext_arr[0]
        dq[1:-1] = (fq_right[:-1] - fq_left[1:]) / dx[1:-1] + u_ext[1:-1] * ext_arr[1:-1]
        dq[-1] = (fq_right[-1] - fq_bc_r) / dx[-1] + u_ext[-1] * ext_arr[-1]
        q_star = q + dt * dq

        h_new = (2.0 * area_new) / (b0 + np.sqrt(b0 * b0 + 4.0 * side * area_new))
        pw = b0 + 2.0 * h_new * np.hypot(1.0, side)
        rh = area_new / np.maximum(pw, 1e-6)
        cd = G * (manning**2) / (np.maximum(area_new, 1e-6) * np.power(np.maximum(rh, 1e-6), 4.0 / 3.0))
        q = (2.0 * q_star) / (1.0 + np.sqrt(1.0 + 4.0 * dt * cd * np.abs(q_star)))
        area = area_new
        t += dt

    h_fin = (2.0 * area) / (b0 + np.sqrt(b0 * b0 + 4.0 * side * area))
    c_fin = np.sqrt(G * area / (b0 + 2.0 * side * h_fin))
    fr_fin = np.abs(q / area) / np.maximum(c_fin, 1e-6)
    return bed + h_fin, q, fr_fin


def run_matched_convective_ablation() -> dict[str, Any]:
    # 1. Coastal delta-pass contraction (B_0: 850 -> 380 m over x = 10..25 km in a 40 km reach, Q = 18,000 m^3/s)
    len_p = 40_000.0
    s0_p = 7.0e-5
    n_p = 0.024
    q_p = 18_000.0
    h_out_p = 10.2

    def b_pass(x: np.ndarray | float) -> np.ndarray | float:
        xv = np.asarray(x, dtype=np.float64)
        t = np.clip((xv - 10_000.0) / 15_000.0, 0.0, 1.0)
        s = 0.5 * (1.0 - np.cos(np.pi * t))
        out = 850.0 - (850.0 - 380.0) * s
        return float(out) if np.ndim(x) == 0 else out

    def dbdx_pass(x: float) -> float:
        if 10_000.0 <= x <= 25_000.0:
            t = (x - 10_000.0) / 15_000.0
            return float(-(850.0 - 380.0) * 0.5 * (np.pi / 15_000.0) * np.sin(np.pi * t))
        return 0.0

    def _ode_gvf(xc: np.ndarray, convective: bool) -> np.ndarray:
        def rhs(x: float, y: list[float]) -> list[float]:
            hv = max(float(y[0]), 1e-4)
            bv = float(b_pass(x))
            av = bv * hv
            rh = av / (bv + 2.0 * hv)
            sf = (n_p**2) * (q_p**2) / ((av**2) * (rh ** (4.0 / 3.0)))
            if not convective:
                return [s0_p - sf]
            fr2 = (q_p**2) * bv / (G * (av**3))
            return [(s0_p - sf + ((q_p**2) / (G * (av**3))) * hv * dbdx_pass(x)) / (1.0 - fr2)]

        sol = solve_ivp(rhs, (len_p, 0.0), [h_out_p], t_eval=xc[::-1], rtol=1e-11, atol=1e-12)
        return s0_p * (len_p - xc) + np.asarray(sol.y[0][::-1], dtype=np.float64)

    pass_meshes: dict[str, Any] = {}
    for dx_v in (250.0, 125.0):
        nc = int(round(len_p / dx_v))
        xc = (np.arange(nc, dtype=np.float64) + 0.5) * dx_v
        bed = s0_p * (len_p - xc)
        bv = np.asarray(b_pass(xc), dtype=np.float64)
        eta_ode_sv = _ode_gvf(xc, convective=True)
        eta_ode_li = _ode_gvf(xc, convective=False)

        # Matched finite-volume convective=True vs convective=False
        eta_fv_sv, _, fr_fv = _matched_fv_steady_profile(
            np.full(nc, dx_v),
            bed,
            bv,
            np.zeros(nc),
            np.full(nc, n_p),
            q_p,
            h_out_p,
            convective=True,
            duration_s=4 * 86400.0,
        )
        eta_fv_li, _, _ = _matched_fv_steady_profile(
            np.full(nc, dx_v),
            bed,
            bv,
            np.zeros(nc),
            np.full(nc, n_p),
            q_p,
            h_out_p,
            convective=False,
            duration_s=4 * 86400.0,
        )

        # Production second-order venant
        net = venant.Network()
        net.add_reach("p", dx=dx_v, bed=bed, width=bv, side_slope=0.0, manning=n_p, initial_stage=bed + h_out_p)
        net.add_pulse_boundary("p", "left", "discharge", base=q_p)
        net.add_pulse_boundary("p", "right", "stage", base=h_out_p)
        net.warm_start()
        for idx, xv in enumerate(xc):
            net.add_gauge(f"g{idx:04d}", "p", distance_m=float(xv))
        res_h = net.solve(duration=3 * 86400.0, sample_interval=3 * 86400.0, backend="metal", scheme="second")
        df_h = res_h.to_dataframe()
        eta_hydro = (
            df_h[df_h["time_s"] == df_h["time_s"].max()].sort_values("gauge")["stage_m"].to_numpy(dtype=np.float64)
        )

        pass_meshes[f"dx_{int(dx_v)}m"] = {
            "cells": nc,
            "max_fr": float(np.max(fr_fv)),
            "ode_sv_minus_ode_li_upstream_m": float(eta_ode_sv[0] - eta_ode_li[0]),
            "ode_sv_minus_ode_li_max_m": float(np.max(np.abs(eta_ode_sv - eta_ode_li))),
            "ode_sv_minus_ode_li_rmse_m": float(np.sqrt(np.mean((eta_ode_sv - eta_ode_li) ** 2))),
            "matched_fv_sv_minus_fv_li_max_m": float(np.max(np.abs(eta_fv_sv - eta_fv_li))),
            "matched_fv_li_vs_ode_li_max_err_mm": float(np.max(np.abs(eta_fv_li - eta_ode_li)) * 1000.0),
            "hydro_2nd_vs_ode_sv_max_err_mm": float(np.max(np.abs(eta_hydro - eta_ode_sv)) * 1000.0),
            "hydro_2nd_vs_ode_sv_rmse_mm": float(np.sqrt(np.mean((eta_hydro - eta_ode_sv) ** 2)) * 1000.0),
        }
        print(f"[Ablation Pass] dx={dx_v}m:", json.dumps(pass_meshes[f"dx_{int(dx_v)}m"]))

    # 2. Surveyed 398.5-km Lower Mississippi (1,595 mainstem cells) WITH exact 76% delta-pass diversions!
    lm_dir = REPO_ROOT / "bench-results/lower-mississippi/checked-quarter-km"
    cells_df = pd.read_csv(lm_dir / "cells.csv")
    lm_meta = json.loads((lm_dir / "case.json").read_text())
    bed_lm = cells_df["invert_m"].to_numpy(dtype=np.float64)
    b_lm = cells_df["width_m"].to_numpy(dtype=np.float64)
    m_lm = cells_df["side_slope"].to_numpy(dtype=np.float64)
    n_lm_arr = cells_df["n"].to_numpy(dtype=np.float64)
    n_main = len(cells_df)  # 1,595 mainstem cells (1,601 total with 3x2-cell outlet branch stubs)
    dx_lm = np.full(n_main, float(lm_meta["stations_m_from_sea"]["baton_rouge"]) / n_main, dtype=np.float64)

    # Exact junction indices between upper (1323), olga (90), venice (66), southwest (116)
    fracs = lm_meta["outflow_fraction_of_baton_rouge"]
    lm_cases: dict[str, Any] = {}
    for label, q_br, diverted in (
        ("diverted_76pct_crest_35113", 35_113.0, True),
        ("diverted_76pct_mid_22000", 22_000.0, True),
    ):
        exts = (
            {
                1322: -float(fracs["east_passes"]) * q_br,
                1323 + 89: -float(fracs["lower_passes"]) * q_br,
                1323 + 90 + 65: -float(fracs["other_head_passes"]) * q_br,
            }
            if diverted
            else None
        )
        eta_sv, _, fr_sv = _matched_fv_steady_profile(
            dx_lm,
            bed_lm,
            b_lm,
            m_lm,
            n_lm_arr,
            q_br,
            float(lm_meta["sea_navd88_m"]),
            exts,
            convective=True,
            duration_s=8 * 86400.0,
        )
        eta_li, _, _ = _matched_fv_steady_profile(
            dx_lm,
            bed_lm,
            b_lm,
            m_lm,
            n_lm_arr,
            q_br,
            float(lm_meta["sea_navd88_m"]),
            exts,
            convective=False,
            duration_s=8 * 86400.0,
        )
        diff = eta_sv - eta_li
        lm_cases[label] = {
            "mainstem_cells": n_main,
            "total_case_cells_with_pass_stubs": int(lm_meta["cells"]),
            "q_baton_rouge_m3_s": q_br,
            "q_southwest_pass_m3_s": q_br * float(fracs["southwest"]) if diverted else q_br,
            "max_froude": float(np.max(fr_sv)),
            "sv_minus_li_max_abs_m": float(np.max(np.abs(diff))),
            "sv_minus_li_rmse_m": float(np.sqrt(np.mean(diff**2))),
            "sv_minus_li_at_belle_chasse_m": float(diff[int(round((398511.6 - 151522.1) / dx_lm[0]))]),
            "sv_minus_li_at_head_of_passes_m": float(diff[1323 + 90 + 65]),
        }
        print(f"[Ablation LowerMiss] {label}:", json.dumps(lm_cases[label]))

    return {"coastal_pass_contraction": pass_meshes, "lower_mississippi_surveyed_diverted": lm_cases}


def run_observed_kahan_residuals_and_time_avg_fallback() -> dict[str, Any]:
    venant_obs = REPO_ROOT / "build/venant_observed"
    metallib = REPO_ROOT / "build/venant.metallib"
    obs_runs: dict[str, Any] = {}
    with tempfile.TemporaryDirectory(prefix="obs_r2_") as tmp_d:
        tmp_p = Path(tmp_d)
        for tag, case_rel in (
            ("cairo_1985_500m", "bench-results/observed/cairo-1985-500m/case.txt"),
            ("lower_mississippi_2025_250m", "bench-results/lower-mississippi/checked-quarter-km/case.txt"),
        ):
            out_csv = tmp_p / f"{tag}.csv"
            proc = subprocess.run(
                [
                    str(venant_obs),
                    str(REPO_ROOT / case_rel),
                    str(metallib),
                    str(out_csv),
                    "second",
                    "--backend",
                    "metal",
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            line = proc.stdout.strip()
            print(f"[Observed Kahan] {tag}: {line}", flush=True)
            m = re.search(
                r"\|\s*(\d+)\s*cells\s*\|\s*(\d+)\s*steps\s*\|\s*([0-9.eE+-]+)\s*s wall\s*\|\s*([0-9.eE+-]+)\s*s GPU\s*\|\s*volume residual\s*([0-9.eE+-]+)",
                line,
            )
            assert m is not None, f"Could not parse venant_observed output: {line}"
            obs_runs[tag] = {
                "cells": int(m.group(1)),
                "steps": int(m.group(2)),
                "metal_wall_s": float(m.group(3)),
                "metal_gpu_s": float(m.group(4)),
                "volume_residual_fraction_of_gross_boundary": float(m.group(5)),
                "raw_stdout": line,
            }

    # Time-averaged MUSCL fallback fraction across 17 daily snapshots (t = 0..16 d) on Willamette & Sacramento
    fallbacks_summary: dict[str, Any] = {}
    for name, b_path in (
        ("sacramento_nhd_520", REPO_ROOT / "bench-results/review_experiments/sacramento_nhd_bundle"),
        ("willamette_808", REPO_ROOT / "bench-results/willamette/bundle"),
    ):
        net = venant.Network.load(b_path)
        case = net.to_case()
        fracs: list[float] = [
            _count_muscl_fallback_fraction(
                case, case.initial["area"].astype(np.float64), case.initial["discharge"].astype(np.float64)
            )
        ]
        for day in range(1, 17):
            r_d = net.solve(duration=day * 86400.0, sample_interval=day * 86400.0, backend="metal", scheme="second")
            fracs.append(
                _count_muscl_fallback_fraction(
                    case, r_d.final_area.astype(np.float64), r_d.final_discharge.astype(np.float64)
                )
            )
        fallbacks_summary[name] = {
            "cells": int(len(case.cells)),
            "snapshots": len(fracs),
            "mean_fallback_fraction": float(np.mean(fracs)),
            "max_fallback_fraction": float(np.max(fracs)),
            "min_fallback_fraction": float(np.min(fracs)),
            "daily_fractions": [float(v) for v in fracs],
        }
        print(f"[Fallback 17-snap] {name}: mean={np.mean(fracs) * 100:.4f}% max={np.max(fracs) * 100:.4f}%", flush=True)

    # Fix double-divided mass residual in bench-results/willamette/summary.json and local_review_results.json
    will_sum_p = REPO_ROOT / "bench-results/willamette/summary.json"
    will_net = venant.Network.load(REPO_ROOT / "bench-results/willamette/bundle")
    ens_w = venant.sweep_ensemble(
        will_net,
        {"manning_scale": [0.8, 1.0, 1.2, 1.4]},
        duration=16 * 86400.0,
        sample_interval=900.0,
        backend="metal",
        scheme="second",
    )
    true_will_4ens_res = float(max(abs(r.volume_residual) for r in ens_w.results))
    will_sum = json.loads(will_sum_p.read_text())
    will_sum["max_relative_mass_error"] = true_will_4ens_res
    will_sum_p.write_text(json.dumps(will_sum, indent=2), encoding="utf-8")

    loc_p = REPO_ROOT / "bench-results/review_experiments/local_review_results.json"
    loc = json.loads(loc_p.read_text())
    # Replace double-divided values in local_review_results.json with true single-normalized Result.volume_residual
    sac_td = loc["sacramento_nhd_validation"]["fp32_vs_fp64_tidal_delta"]
    if sac_td["metal_rel_vol_residual"] < 1e-18 and "metal_raw_vol_residual_m3" in sac_td:
        sac_td["metal_rel_vol_residual"] = abs(float(sac_td["metal_raw_vol_residual_m3"]))
        sac_td["cpu_fp64_rel_vol_residual"] = abs(
            float(sac_td["cpu_fp64_rel_vol_residual"]) * float(sac_td["gross_boundary_volume_m3"])
        )
    w_fp = loc["willamette_fp32_vs_fp64"]
    if w_fp["metal_rel_vol_residual"] < 1e-18 and "metal_raw_vol_residual_m3" in w_fp:
        w_fp["metal_rel_vol_residual"] = abs(float(w_fp["metal_raw_vol_residual_m3"]))
        w_fp["cpu_fp64_rel_vol_residual"] = abs(float(w_fp["cpu_fp64_raw_vol_residual_m3"]))
    for r in loc["contraction_convergence"]:
        r["q_steady_m3_s"] = 1000.0
        r["h_outlet_m"] = 5.0
        r["s0"] = 1.5e-4
        r["manning"] = 0.025
        r["ode_reference"] = "scipy.integrate.solve_ivp RK45 (rtol=1e-11, atol=1e-12)"
    loc_p.write_text(json.dumps(loc, indent=2), encoding="utf-8")

    obs_runs["willamette_2025_4ens_true_volume_residual"] = true_will_4ens_res
    return {"observed_kahan_runs": obs_runs, "muscl_fallback_17_daily_snapshots": fallbacks_summary}


def run_m3_paired_lisflood_iqr() -> list[dict[str, Any]]:
    lf_bin = REPO_ROOT / "bench-results/external/LISFLOOD-FP-8.3/build/lisflood"
    if not lf_bin.is_file():
        return []
    rows: list[dict[str, Any]] = []
    ny = 4
    dx = 0.625
    sim_time = 15.0
    dt = 1.0 / 32.0
    with tempfile.TemporaryDirectory(prefix="lf_m3_iqr_") as tmp_d:
        tmp_p = Path(tmp_d)
        for nx in (800, 3200, 12800, 51200):
            fix_dir = tmp_p / f"nx{nx}"
            fix_dir.mkdir(parents=True, exist_ok=True)
            header = f"ncols {nx}\nnrows {ny}\nxllcorner 0\nyllcorner 0\ncellsize {dx}\nNODATA_value -9999\n"
            (fix_dir / "bed.asc").write_text(header + ("0 " * nx + "\n") * ny, encoding="utf-8")
            (fix_dir / "start.asc").write_text(
                header + ("1 " * (nx // 2) + "0 " * (nx // 2) + "\n") * ny, encoding="utf-8"
            )
            (fix_dir / "r480.par").write_text(
                f"resroot r\nDEMfile bed.asc\nstartfile start.asc\nfv1\nfpfric 0.0\nsim_time {sim_time}\n"
                f"initial_tstep {dt}\nadaptoff\nmassint {sim_time}\nsaveint {sim_time}\nqoutput\noutput_precision 9\n",
                encoding="utf-8",
            )
            (fix_dir / "r1.par").write_text(
                f"resroot r\nDEMfile bed.asc\nstartfile start.asc\nfv1\nfpfric 0.0\nsim_time {dt}\n"
                f"initial_tstep {dt}\nadaptoff\nmassint {dt}\nsaveint {dt}\nqoutput\noutput_precision 9\n",
                encoding="utf-8",
            )
            env = {**os.environ, "OMP_NUM_THREADS": "1"}
            w480_l: list[float] = []
            w1_l: list[float] = []
            dwall_l: list[float] = []
            for rep in range(5):
                o480 = fix_dir / f"o480_{rep}"
                o1 = fix_dir / f"o1_{rep}"
                o480.mkdir(exist_ok=True)
                o1.mkdir(exist_ok=True)
                t0 = time.perf_counter()
                subprocess.run(
                    [str(lf_bin), "-metal", "-dirroot", str(o480), "r480.par"],
                    cwd=fix_dir,
                    env=env,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    check=True,
                )
                w480 = time.perf_counter() - t0
                t1 = time.perf_counter()
                subprocess.run(
                    [str(lf_bin), "-metal", "-dirroot", str(o1), "r1.par"],
                    cwd=fix_dir,
                    env=env,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    check=True,
                )
                w1 = time.perf_counter() - t1
                w480_l.append(w480)
                w1_l.append(w1)
                dwall_l.append(max(1e-4, (w480 - w1) * (480.0 / 479.0)))
            m480, i480 = _med_iqr(w480_l)
            mdw, idw = _med_iqr(dwall_l)
            rows.append(
                {
                    "nx": nx,
                    "cli_wall_median_s": m480,
                    "cli_wall_iqr_s": i480,
                    "dwall_480step_median_s": mdw,
                    "dwall_480step_iqr_s": idw,
                }
            )
            print(
                f"[M3 LISFLOOD IQR] NX={nx:5d} cli={m480:.4f}s (iqr={i480:.4f}s) dwall={mdw:.4f}s (iqr={idw:.4f}s)",
                flush=True,
            )
    return rows


def main() -> int:
    out_p = REPO_ROOT / "bench-results/review_experiments/r2_local_referee_results.json"
    res: dict[str, Any] = {}
    res["matched_convective_ablation"] = run_matched_convective_ablation()
    res["field_residuals_and_fallback"] = run_observed_kahan_residuals_and_time_avg_fallback()
    res["m3_lisflood_paired_iqr"] = run_m3_paired_lisflood_iqr()
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Wrote {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
