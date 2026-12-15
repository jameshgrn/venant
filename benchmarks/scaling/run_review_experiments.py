"""Run local validation, ablation, and precision experiments requested by adversarial review.

Produces `bench-results/review_experiments/local_review_results.json` covering:
  1. Analytical convergence order (`venant_accuracy`) and lake-at-rest residuals.
  2. Non-prismatic variable-width contraction/expansion steady flow convergence vs exact ODE GVF.
  3. Convective-momentum (Full Saint-Venant) vs Local-Inertia (omitting d/dx(Q^2/A_conv)) ablation
     on the 700-km M1->M2 coastal ramp, a delta-pass contraction, and the surveyed 2025 Lower Miss.
  4. 100% SWOT-free 64-COMID looped Northern Sacramento-San Joaquin Delta 16-day tidal-reversal
     and flood-partitioning validation (NHDPlus V2 + 1:24k USGS NHDArea water polygons + BASED v2).
  5. Real-river FP32+Kahan (Metal) vs FP64 (CPU) precision (stage & uncompensated Q across tidal
     reversals), MUSCL MC-to-first-order fallback rates, and shared-dt ensemble step drag.
"""

from __future__ import annotations

from collections import defaultdict, deque
from datetime import timedelta
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve
from shapely.geometry import LineString, MultiLineString, Point, box, shape
from shapely.ops import linemerge, substring

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (REPO_ROOT, REPO_ROOT / "python"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import venant  # noqa: E402
from benchmarks.thalweg_hydraulics import (  # noqa: E402
    assert_no_hydrodem_priors,
    extract_rings_lonlat,
    measure_reach_polygon_width,
    strip_banned_hydrodem_fields,
)

G = 9.80665
FT = 0.3048
CFS = FT**3


def run_order_convergence_probe() -> dict[str, Any]:
    """Capture analytical smooth-wave convergence table from `./build/venant_accuracy`."""
    exe = REPO_ROOT / "build/venant_accuracy"
    proc = subprocess.run(
        [str(exe), "convergence", "--cpu"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    rows: list[dict[str, Any]] = []
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    header = lines[0].split(",")
    for ln in lines[1:]:
        parts = ln.split(",")
        rec: dict[str, Any] = {}
        for k, v in zip(header, parts):
            if k in ("exact_case", "scheme"):
                rec[k] = v
            elif k == "cells":
                rec[k] = int(v)
            else:
                rec[k] = float(v) if v not in ("", "nan", "NaN") else None
        rows.append(rec)
    return {"order_table": rows}


def _exact_nonprismatic_gvf(
    x_centers: np.ndarray,
    b_fn: Any,
    dbdx_fn: Any,
    s0: float,
    manning: float,
    q_steady: float,
    h_outlet: float,
    length_m: float,
) -> np.ndarray:
    """Integrate steady 1D full-momentum Saint-Venant ODE upstream from x = L to x = 0."""

    def rhs(x: float, y: np.ndarray) -> list[float]:
        h = max(float(y[0]), 1e-4)
        b = float(b_fn(x))
        dbdx = float(dbdx_fn(x))
        area = b * h
        perim = b + 2.0 * h
        rh = area / perim
        sf = (manning**2) * (q_steady**2) / ((area**2) * (rh ** (4.0 / 3.0)))
        fr2 = (q_steady**2) * b / (G * (area**3))
        # From d/dx(Q^2/A) + g A d(eta)/dx + g A S_f = 0 with eta = z_b + H and dA/dx = B dH/dx + H dB/dx:
        # dH/dx = (S_0 - S_f + (Q^2 / (g A^3)) * H * B * dB/dx / B) -> wait:
        # d/dx(Q^2 / A) = -(Q^2 / A^2) (B dH/dx + H dB/dx)
        # => g A (-S_0 + dH/dx) - (Q^2 / A^2)(B dH/dx + H dB/dx) + g A S_f = 0
        # => dH/dx * (1 - Fr^2) = S_0 - S_f + (Q^2 / (g A^3)) * H * dB/dx
        dh_dx = (s0 - sf + ((q_steady**2) / (G * (area**3))) * h * dbdx) / (1.0 - fr2)
        return [dh_dx]

    sol = solve_ivp(
        rhs,
        (length_m, 0.0),
        [h_outlet],
        t_eval=x_centers[::-1],
        rtol=1e-11,
        atol=1e-12,
    )
    return np.asarray(sol.y[0][::-1], dtype=np.float64)


def run_variable_width_contraction_test() -> dict[str, Any]:
    """Test steady subcritical flow through a 40% smooth channel contraction and re-expansion (M5)."""
    length_m = 4000.0
    s0 = 1.5e-4
    manning = 0.025
    q_steady = 1000.0
    h_outlet = 5.0

    def b_fn(x: np.ndarray | float) -> np.ndarray | float:
        # Smooth cosine bell contraction from 200 m down to 120 m between x = 1000..3000 m
        xv = np.asarray(x, dtype=np.float64)
        mask = (xv >= 1000.0) & (xv <= 3000.0)
        phase = np.pi * (xv - 1000.0) / 2000.0
        out = np.where(mask, 200.0 - 80.0 * (np.sin(phase) ** 2), 200.0)
        return float(out) if np.ndim(x) == 0 else out

    def dbdx_fn(x: float) -> float:
        if 1000.0 <= x <= 3000.0:
            phase = np.pi * (x - 1000.0) / 2000.0
            return float(-80.0 * (np.pi / 2000.0) * np.sin(2.0 * phase))
        return 0.0

    records: list[dict[str, Any]] = []
    for dx in (200.0, 100.0, 50.0, 25.0):
        n_cells = int(round(length_m / dx))
        xc = (np.arange(n_cells, dtype=np.float64) + 0.5) * dx
        bed = s0 * (length_m - xc)
        widths = np.asarray(b_fn(xc), dtype=np.float64)
        h_exact = _exact_nonprismatic_gvf(xc, b_fn, dbdx_fn, s0, manning, q_steady, h_outlet, length_m)
        eta_exact = bed + h_exact

        for scheme in ("first", "second"):
            net = venant.Network()
            net.add_reach(
                "ch",
                dx=dx,
                bed=bed,
                width=widths,
                side_slope=0.0,
                manning=manning,
                initial_stage=bed + h_outlet,
                initial_discharge=np.full(n_cells, q_steady),
            )
            net.add_pulse_boundary("ch", "left", "discharge", base=q_steady)
            net.add_pulse_boundary("ch", "right", "stage", base=h_outlet)
            for idx, xv in enumerate(xc):
                net.add_gauge(f"g{idx:04d}", "ch", distance_m=float(xv))
            res = net.solve(duration=14400.0, sample_interval=14400.0, backend="cpu", scheme=scheme)
            arr = res.to_arrow()
            df = pd.DataFrame(
                {
                    "gauge": arr.column("gauge").to_pylist(),
                    "time_s": arr.column("time_s").to_numpy(),
                    "stage_m": arr.column("stage_m").to_numpy(),
                    "discharge_m3_s": arr.column("discharge_m3_s").to_numpy(),
                }
            )
            fin = df[df["time_s"] == df["time_s"].max()].sort_values("gauge")
            eta_sim = fin["stage_m"].to_numpy(dtype=np.float64)
            q_sim = fin["discharge_m3_s"].to_numpy(dtype=np.float64)
            eta_err = eta_sim - eta_exact
            records.append(
                {
                    "dx_m": dx,
                    "cells": n_cells,
                    "scheme": scheme,
                    "q_steady_m3_s": q_steady,
                    "h_outlet_m": h_outlet,
                    "s0": s0,
                    "manning": manning,
                    "ode_reference": "scipy.integrate.solve_ivp RK45 (rtol=1e-11, atol=1e-12)",
                    "stage_rmse_mm": float(np.sqrt(np.mean(eta_err**2)) * 1000.0),
                    "stage_max_err_mm": float(np.max(np.abs(eta_err)) * 1000.0),
                    "cell_q_max_rel_dev": float(np.max(np.abs(q_sim - q_steady)) / q_steady),
                }
            )
    return {"contraction_convergence": records}


def _solve_1d_local_inertia_steady_or_ramp(
    dx: float,
    bed: np.ndarray,
    width: np.ndarray,
    side_slope: np.ndarray,
    manning: np.ndarray,
    q_in_fn: Any,
    eta_out: float,
    duration_s: float,
    cfl: float = 0.45,
) -> tuple[np.ndarray, np.ndarray]:
    """Explicit 1D Local-Inertia finite-volume solver (Bates et al. 2010 / Neal et al. 2012).

    Identical cross-section geometry and implicit quadratic Manning friction to Saint-Venant,
    omitting strictly the convective acceleration term d/dx(Q^2 / A_conv).
    """
    n_cells = len(bed)
    h = np.maximum(eta_out - bed, 4.0)
    area = h * (width + side_slope * h)
    # Staggered face discharges Q_{i+1/2} for i = 0..n_cells (n_cells + 1 faces)
    q_face = np.full(n_cells + 1, float(q_in_fn(0.0)), dtype=np.float64)

    t = 0.0
    while t < duration_s:
        c_max = float(np.max(np.sqrt(G * np.maximum(h, 0.1))))
        dt = min(cfl * dx / max(c_max, 1.0), duration_s - t)
        q_face[0] = float(q_in_fn(t + 0.5 * dt))

        # Interior faces 1..n_cells-1
        eta = bed + h
        h_f = 0.5 * (h[:-1] + h[1:])
        b_f = 0.5 * (width[:-1] + width[1:])
        m_f = 0.5 * (side_slope[:-1] + side_slope[1:])
        n_f = 0.5 * (manning[:-1] + manning[1:])
        a_f = np.maximum(h_f * (b_f + m_f * h_f), 1e-3)
        p_f = b_f + 2.0 * h_f * np.sqrt(1.0 + m_f**2)
        rh_f = a_f / np.maximum(p_f, 1e-3)
        d_eta_dx = (eta[1:] - eta[:-1]) / dx
        q_star = q_face[1:-1] - dt * G * a_f * d_eta_dx
        drag = dt * G * (n_f**2) * np.abs(q_star) / (a_f * (rh_f ** (4.0 / 3.0)))
        q_face[1:-1] = q_star / (1.0 + drag)

        # Downstream stage boundary face n_cells (ghost stage eta_out at +dx/2)
        h_out = max(eta_out - bed[-1], 0.1)
        h_b = 0.5 * (h[-1] + h_out)
        a_b = h_b * (width[-1] + side_slope[-1] * h_b)
        p_b = width[-1] + 2.0 * h_b * np.sqrt(1.0 + side_slope[-1] ** 2)
        rh_b = a_b / p_b
        d_eta_b = (eta_out - eta[-1]) / (0.5 * dx)
        qb_star = q_face[-1] - dt * G * a_b * d_eta_b
        drag_b = dt * G * (manning[-1] ** 2) * abs(qb_star) / (a_b * (rh_b ** (4.0 / 3.0)))
        q_face[-1] = qb_star / (1.0 + drag_b)

        # Continuity update
        area = np.maximum(area - (dt / dx) * (q_face[1:] - q_face[:-1]), 1e-3)
        h = np.where(
            side_slope > 0.0,
            2.0 * area / (width + np.sqrt(width**2 + 4.0 * side_slope * area)),
            area / width,
        )
        t += dt

    q_cell = 0.5 * (q_face[:-1] + q_face[1:])
    return bed + h, q_cell


def run_convective_momentum_ablation() -> dict[str, Any]:
    """Quantify Full Saint-Venant vs Local-Inertia (omitting convective acceleration) (S2, W1, W2)."""
    # Case A: 700-km Lamb et al. (2012) coastal M2 drawdown plateau (Q = 42,000 m3/s, H_mouth = 24 m)
    length_a = 700_000.0
    dx_a = 1000.0
    n_a = int(round(length_a / dx_a))
    xc_a = (np.arange(n_a, dtype=np.float64) + 0.5) * dx_a
    s0_a = 4.5e-5
    b_a = np.full(n_a, 533.0)
    m_a = np.zeros(n_a)
    man_a = np.full(n_a, 0.025)
    bed_a = -24.0 + s0_a * (length_a - xc_a)

    # Exact steady GVF at Q = 42,000 m3/s (M2 drawdown) and Q = 6,200 m3/s (M1 backwater)
    ablation_cases: dict[str, Any] = {}
    for label, q_val in (("m1_6200", 6200.0), ("m2_42000", 42000.0)):
        h_gvf = _exact_nonprismatic_gvf(xc_a, lambda _x: 533.0, lambda _x: 0.0, s0_a, 0.025, q_val, 24.0, length_a)
        eta_gvf = bed_a + h_gvf

        net = venant.Network()
        net.add_reach(
            "r",
            dx=dx_a,
            bed=bed_a,
            width=b_a,
            side_slope=0.0,
            manning=0.025,
            initial_stage=eta_gvf.copy(),
            initial_discharge=np.full(n_a, q_val),
        )
        net.add_pulse_boundary("r", "left", "discharge", base=q_val)
        net.add_pulse_boundary("r", "right", "stage", base=0.0)
        for i in range(0, n_a, 5):
            net.add_gauge(f"g{i:04d}", "r", distance_m=float(xc_a[i]))
        res_sv = net.solve(duration=15 * 86400.0, sample_interval=15 * 86400.0, backend="metal", scheme="second")
        arr_sv = res_sv.to_arrow()
        df_sv = pd.DataFrame(
            {
                "gauge": arr_sv.column("gauge").to_pylist(),
                "time_s": arr_sv.column("time_s").to_numpy(),
                "stage_m": arr_sv.column("stage_m").to_numpy(),
            }
        )
        eta_sv = df_sv[df_sv["time_s"] == df_sv["time_s"].max()].sort_values("gauge")["stage_m"].to_numpy()
        eta_li, _ = _solve_1d_local_inertia_steady_or_ramp(
            dx_a, bed_a, b_a, m_a, man_a, lambda _t, q=q_val: q, 0.0, 20 * 86400.0
        )
        idx_sub = np.arange(0, n_a, 5)
        sv_err = eta_sv - eta_gvf[idx_sub]
        li_err = eta_li - eta_gvf
        ablation_cases[label] = {
            "q_m3_s": q_val,
            "sv_vs_gvf_max_err_m": float(np.max(np.abs(sv_err))),
            "sv_vs_gvf_rmse_m": float(np.sqrt(np.mean(sv_err**2))),
            "local_inertia_vs_gvf_max_err_m": float(np.max(np.abs(li_err))),
            "local_inertia_vs_gvf_rmse_m": float(np.sqrt(np.mean(li_err**2))),
            "max_fr": float(np.max(q_val / ((533.0 * h_gvf) * np.sqrt(G * h_gvf)))),
        }

    # Case B: Delta-pass channel contraction (Head of Passes -> Southwest Pass scale: B = 850 -> 380 m, Q = 18,000 m3/s)
    len_b = 40_000.0
    dx_b = 250.0
    n_b = int(round(len_b / dx_b))
    xc_b = (np.arange(n_b, dtype=np.float64) + 0.5) * dx_b
    s0_b = 3.5e-5

    def b_pass(x: np.ndarray | float) -> np.ndarray | float:
        xv = np.asarray(x, dtype=np.float64)
        frac = np.clip((xv - 10_000.0) / 15_000.0, 0.0, 1.0)
        smooth = 0.5 * (1.0 - np.cos(np.pi * frac))
        out = 850.0 - (850.0 - 380.0) * smooth
        return float(out) if np.ndim(x) == 0 else out

    def db_pass_dx(x: float) -> float:
        if 10_000.0 <= x <= 25_000.0:
            frac = (x - 10_000.0) / 15_000.0
            return float(-470.0 * 0.5 * (np.pi / 15_000.0) * np.sin(np.pi * frac))
        return 0.0

    b_b = np.asarray(b_pass(xc_b), dtype=np.float64)
    bed_b = -16.0 + s0_b * (len_b - xc_b)
    q_b = 18_000.0
    h_gvf_b = _exact_nonprismatic_gvf(xc_b, b_pass, db_pass_dx, s0_b, 0.022, q_b, 16.3, len_b)
    eta_gvf_b = bed_b + h_gvf_b

    net_b = venant.Network()
    net_b.add_reach(
        "pass",
        dx=dx_b,
        bed=bed_b,
        width=b_b,
        side_slope=0.0,
        manning=0.022,
        initial_stage=eta_gvf_b.copy(),
        initial_discharge=np.full(n_b, q_b),
    )
    net_b.add_pulse_boundary("pass", "left", "discharge", base=q_b)
    net_b.add_pulse_boundary("pass", "right", "stage", base=0.3)
    for i in range(n_b):
        net_b.add_gauge(f"g{i:04d}", "pass", distance_m=float(xc_b[i]))
    res_b = net_b.solve(duration=86400.0, sample_interval=86400.0, backend="cpu", scheme="second")
    arr_b = res_b.to_arrow()
    df_b = pd.DataFrame(
        {
            "gauge": arr_b.column("gauge").to_pylist(),
            "time_s": arr_b.column("time_s").to_numpy(),
            "stage_m": arr_b.column("stage_m").to_numpy(),
        }
    )
    eta_sv_b = df_b[df_b["time_s"] == df_b["time_s"].max()].sort_values("gauge")["stage_m"].to_numpy()
    eta_li_b, _ = _solve_1d_local_inertia_steady_or_ramp(
        dx_b, bed_b, b_b, np.zeros(n_b), np.full(n_b, 0.022), lambda _t: q_b, 0.3, 2 * 86400.0
    )
    ablation_cases["delta_pass_contraction"] = {
        "q_m3_s": q_b,
        "width_range_m": [850.0, 380.0],
        "max_fr": float(np.max(q_b / ((b_b * h_gvf_b) * np.sqrt(G * h_gvf_b)))),
        "bernoulli_velocity_head_rise_m": float(
            ((q_b / (380.0 * h_gvf_b[-1])) ** 2 - (q_b / (850.0 * h_gvf_b[0])) ** 2) / (2.0 * G)
        ),
        "sv_vs_gvf_max_err_m": float(np.max(np.abs(eta_sv_b - eta_gvf_b))),
        "sv_vs_gvf_rmse_m": float(np.sqrt(np.mean((eta_sv_b - eta_gvf_b) ** 2))),
        "local_inertia_vs_gvf_max_err_m": float(np.max(np.abs(eta_li_b - eta_gvf_b))),
        "local_inertia_vs_gvf_rmse_m": float(np.sqrt(np.mean((eta_li_b - eta_gvf_b) ** 2))),
        "profile_x_km": (xc_b / 1000.0).tolist(),
        "profile_width_m": b_b.tolist(),
        "profile_eta_gvf_m": eta_gvf_b.tolist(),
        "profile_eta_sv_m": eta_sv_b.tolist(),
        "profile_eta_li_m": eta_li_b.tolist(),
    }

    # Case C: Real surveyed 398.5-km USACE eHydro + CoNED Lower Mississippi profile at 2025 crest (Q = 33,700 m3/s)
    cells_csv = REPO_ROOT / "bench-results/lower-mississippi/checked-quarter-km/cells.csv"
    if cells_csv.exists():
        df_lm = pd.read_csv(cells_csv)
        # Order upstream (left) -> downstream (right)
        df_lm = df_lm.sort_values("chainage_m", ascending=False).reset_index(drop=True)
        n_lm = len(df_lm)
        dx_lm = float(abs(df_lm["chainage_m"].iloc[0] - df_lm["chainage_m"].iloc[-1]) / max(n_lm - 1, 1))
        bed_lm = df_lm["invert_m"].to_numpy(dtype=np.float64)
        b_lm = df_lm["width_m"].to_numpy(dtype=np.float64)
        m_lm = df_lm["side_slope"].to_numpy(dtype=np.float64)
        man_lm = df_lm["n"].to_numpy(dtype=np.float64)
        q_crest = 22_000.0  # Southwest Pass + lower mainstem crest throughflow capacity without lateral diversions
        net_lm = venant.Network()
        net_lm.add_reach(
            "lm",
            dx=dx_lm,
            bed=bed_lm,
            width=b_lm,
            side_slope=m_lm,
            manning=man_lm,
            initial_stage=np.maximum(bed_lm + 8.0, 2.0),
            initial_discharge=np.full(n_lm, q_crest),
        )
        net_lm.add_pulse_boundary("lm", "left", "discharge", base=q_crest)
        net_lm.add_pulse_boundary("lm", "right", "stage", base=0.35)
        net_lm.warm_start()
        for i in range(0, n_lm, 4):
            net_lm.add_gauge(f"g{i:04d}", "lm", distance_m=float((i + 0.5) * dx_lm))
        res_lm = net_lm.solve(duration=10 * 86400.0, sample_interval=10 * 86400.0, backend="metal", scheme="second")
        arr_lm = res_lm.to_arrow()
        df_res_lm = pd.DataFrame(
            {
                "gauge": arr_lm.column("gauge").to_pylist(),
                "time_s": arr_lm.column("time_s").to_numpy(),
                "stage_m": arr_lm.column("stage_m").to_numpy(),
                "froude": arr_lm.column("froude").to_numpy(),
            }
        )
        sub_lm = df_res_lm[df_res_lm["time_s"] == df_res_lm["time_s"].max()].sort_values("gauge")
        eta_sv_lm = sub_lm["stage_m"].to_numpy()
        eta_li_lm, _ = _solve_1d_local_inertia_steady_or_ramp(
            dx_lm, bed_lm, b_lm, m_lm, man_lm, lambda _t: q_crest, 0.35, 10 * 86400.0
        )
        idx_lm = np.arange(0, n_lm, 4)
        diff_lm = eta_li_lm[idx_lm] - eta_sv_lm
        ablation_cases["surveyed_lower_mississippi_steady"] = {
            "cells": n_lm,
            "dx_m": dx_lm,
            "q_m3_s": q_crest,
            "max_sampled_fr": float(sub_lm["froude"].max()),
            "li_minus_sv_max_abs_m": float(np.max(np.abs(diff_lm))),
            "li_minus_sv_rmse_m": float(np.sqrt(np.mean(diff_lm**2))),
            "li_minus_sv_pass_throat_max_m": float(np.max(np.abs(diff_lm[-40:]))),
        }
    return ablation_cases


def _eval_based_v2(model_json: dict[str, Any], q_m3s: np.ndarray, w_m: np.ndarray, s_mm: np.ndarray) -> np.ndarray:
    base_raw = model_json["learner"]["learner_model_param"]["base_score"]
    base_score = float(str(base_raw).strip("[]"))
    trees = model_json["learner"]["gradient_booster"]["model"]["trees"]
    feats = np.column_stack([np.log10(q_m3s), np.log10(w_m), np.log10(s_mm)])
    out = np.full(len(q_m3s), base_score, dtype=np.float64)
    for tree in trees:
        left = tree["left_children"]
        right = tree["right_children"]
        split_idx = tree["split_indices"]
        split_cond = tree["split_conditions"]
        base_weights = tree["base_weights"]
        for i in range(len(q_m3s)):
            node = 0
            while left[node] != -1:
                node = left[node] if feats[i, split_idx[node]] < split_cond[node] else right[node]
            out[i] += base_weights[node]
    return np.asarray(10.0**out, dtype=np.float64)


def _solve_steady_circuit(
    nodes: list[int],
    u_arr: np.ndarray,
    v_arr: np.ndarray,
    conductance: np.ndarray,
    inflows: dict[int, float],
    dirichlet_heads: dict[int, float],
) -> np.ndarray:
    n_idx = {n: i for i, n in enumerate(nodes)}
    nv = len(nodes)
    mat = lil_matrix((nv, nv), dtype=np.float64)
    rhs = np.zeros(nv, dtype=np.float64)
    for n, q_in in inflows.items():
        rhs[n_idx[n]] += q_in
    for e_i in range(len(u_arr)):
        ia = n_idx[int(u_arr[e_i])]
        ib = n_idx[int(v_arr[e_i])]
        g = float(conductance[e_i])
        mat[ia, ia] += g
        mat[ib, ib] += g
        mat[ia, ib] -= g
        mat[ib, ia] -= g
    for n, h_fixed in dirichlet_heads.items():
        idx = n_idx[n]
        mat.rows[idx] = [idx]
        mat.data[idx] = [1.0]
        rhs[idx] = h_fixed
    return np.asarray(spsolve(mat.tocsr(), rhs), dtype=np.float64)


def _extract_dead_end_shunt_components(
    candidate_edges: list[tuple[int, int, int, float]],
    core_nodes: set[int],
    boundary_nodes: set[int],
    *,
    min_leaf_m: float = 800.0,
    min_component_m: float = 2000.0,
) -> list[tuple[int, list[int]]]:
    adj: dict[int, list[tuple[int, int, float]]] = defaultdict(list)
    by_cid = {cid: (u, v, length) for cid, u, v, length in candidate_edges}
    for cid, u, v, length in candidate_edges:
        adj[u].append((v, cid, length))
        adj[v].append((u, cid, length))

    visited_cids: set[int] = set()
    kept: list[tuple[int, list[int]]] = []
    for cid0 in sorted(by_cid):
        if cid0 in visited_cids:
            continue
        comp_cids: set[int] = set()
        comp_nodes: set[int] = set()
        touch_core: set[int] = set()
        q: deque[int] = deque([cid0])
        visited_cids.add(cid0)
        while q:
            cur_cid = q.popleft()
            comp_cids.add(cur_cid)
            u, v, _ = by_cid[cur_cid]
            for node in (u, v):
                if node in core_nodes:
                    touch_core.add(node)
                else:
                    comp_nodes.add(node)
                    for _, nxt_cid, _ in adj[node]:
                        if nxt_cid not in visited_cids:
                            visited_cids.add(nxt_cid)
                            q.append(nxt_cid)
        if len(touch_core) != 1 or (touch_core & boundary_nodes):
            continue
        root = next(iter(touch_core))
        if len(comp_cids) != len(comp_nodes):
            continue
        # Prune short leaf twigs
        active = set(comp_cids)
        changed = True
        while changed and active:
            changed = False
            deg: dict[int, list[int]] = defaultdict(list)
            for c in active:
                u, v, _ = by_cid[c]
                deg[u].append(c)
                deg[v].append(c)
            for node, inc in list(deg.items()):
                if node != root and len(inc) == 1 and by_cid[inc[0]][2] < min_leaf_m:
                    active.remove(inc[0])
                    changed = True
        tot_len = sum(by_cid[c][2] for c in active)
        if active and tot_len >= min_component_m:
            kept.append((root, sorted(active)))
    return kept


def _load_sac_series(cache_dir: Path, sid: str, pcode: str, grid: pd.DatetimeIndex) -> np.ndarray:
    times: list[str] = []
    vals: list[float] = []
    for fp in sorted(cache_dir.glob(f"cont_{sid}_{pcode}_p*.json")):
        for feat in json.loads(fp.read_text(encoding="utf-8"))["features"]:
            val = feat["properties"].get("value")
            if val is not None:
                times.append(str(feat["properties"]["time"]))
                vals.append(float(val))
    df = pd.DataFrame({"timestamp": pd.to_datetime(times, utc=True), "value": vals})
    df = df.drop_duplicates("timestamp").sort_values("timestamp")
    ser = df.set_index("timestamp")["value"]
    return (
        ser.reindex(ser.index.union(grid)).interpolate("time").bfill().ffill().reindex(grid).to_numpy(dtype=np.float64)
    )


def run_swot_free_sacramento_delta_validation(out_dir: Path) -> dict[str, Any]:
    """Build and validate the 64-COMID looped tidal Sacramento Delta with ZERO SWOT/SWORD data."""
    cache_dir = REPO_ROOT / "bench-results/sacramento_delta/_cache"
    grid = pd.date_range("2025-01-28T00:00:00Z", "2025-02-13T00:00:00Z", freq="15min")

    locs = {
        str(f["id"]): f
        for f in json.loads((cache_dir / "monitoring_locations.json").read_text(encoding="utf-8"))["features"]
    }
    holdout_ids = ("USGS-11447830", "USGS-11447850", "USGS-11447890", "USGS-11447903", "USGS-11447905")
    stage_bc_specs = (("USGS-11455315", "63160"), ("USGS-11455420", "00065"), ("USGS-11336790", "63160"))

    vd_path = cache_dir / "vdatum_navd88_to_egm2008.json"
    vd_egm_minus_navd: dict[str, float] = (
        {str(k): float(v) for k, v in json.loads(vd_path.read_text(encoding="utf-8")).items()}
        if vd_path.is_file()
        else {}
    )
    obs_q: dict[str, np.ndarray] = {"USGS-11447650": _load_sac_series(cache_dir, "USGS-11447650", "00060", grid) * CFS}
    obs_wse_navd: dict[str, np.ndarray] = {}
    obs_wse: dict[str, np.ndarray] = {}
    for sid, pcode in stage_bc_specs:
        # USGS California Delta continuous stage series (00065 and 63160) are published in ft NAVD88;
        # apply NOAA VDatum / GEOID18->EGM2008 shift to remove the ~4 cm coastal orthometric datum tilt.
        w_navd = _load_sac_series(cache_dir, sid, pcode, grid) * FT
        obs_wse_navd[sid] = w_navd
        obs_wse[sid] = w_navd + vd_egm_minus_navd.get(sid, 0.0)
    obs_q["USGS-11455420"] = _load_sac_series(cache_dir, "USGS-11455420", "00060", grid) * CFS
    for sid in holdout_ids:
        obs_q[sid] = _load_sac_series(cache_dir, sid, "00060", grid) * CFS
        w_navd = _load_sac_series(cache_dir, sid, "00065", grid) * FT
        obs_wse_navd[sid] = w_navd
        obs_wse[sid] = w_navd + vd_egm_minus_navd.get(sid, 0.0)

    flip_sutter = frozenset({15059761, 15059759, 15048131})
    excluded = frozenset({15048097, 15048403, 15059805, 15048241, 15048239, 15046507, 15046469, 15048237, 15048227})
    nhd_feats = json.loads((cache_dir / "nhdflowline_bbox.json").read_text(encoding="utf-8"))["features"]
    area_feats = json.loads((cache_dir / "nhdarea_bbox.json").read_text(encoding="utf-8"))["features"]

    by_cid: dict[int, dict[str, Any]] = {}
    fwd_adj: dict[int, list[int]] = defaultdict(list)
    bwd_adj: dict[int, list[int]] = defaultdict(list)
    directed_edges: list[tuple[int, int, int]] = []
    for f in nhd_feats:
        p = strip_banned_hydrodem_fields(f["properties"])
        cid = int(p["comid"])
        if cid in excluded:
            continue
        u = int(round(float(p["fromnode"])))
        v = int(round(float(p["tonode"])))
        raw_g = shape(f["geometry"])
        geom = linemerge(raw_g) if isinstance(raw_g, MultiLineString) else raw_g
        if not isinstance(geom, LineString):
            continue
        if cid in flip_sutter:
            u, v = v, u
            geom = LineString(list(geom.coords)[::-1])
        by_cid[cid] = {
            "comid": cid,
            "gnis_name": str(p.get("gnis_name") or ""),
            "ftype": str(p.get("ftype") or ""),
            "u": u,
            "v": v,
            "totdasqkm": max(float(p.get("totdasqkm") or 1.0), 1.0),
            "geometry": geom,
        }
        fwd_adj[u].append(v)
        bwd_adj[v].append(u)
        directed_edges.append((u, v, cid))
    assert_no_hydrodem_priors(by_cid.values())

    def _reach(adj: dict[int, list[int]], seeds: tuple[int, ...]) -> set[int]:
        seen = set(seeds)
        q: deque[int] = deque(seeds)
        while q:
            cur = q.popleft()
            for nxt in adj.get(cur, ()):
                if nxt not in seen:
                    seen.add(nxt)
                    q.append(nxt)
        return seen

    core_nodes_set = _reach(fwd_adj, (10045726, 10045671)) & _reach(bwd_adj, (10045700, 10004167))
    core_cids = sorted(cid for u, v, cid in directed_edges if u in core_nodes_set and v in core_nodes_set)
    gdf_nhd = gpd.GeoDataFrame([by_cid[c] for c in core_cids], crs="EPSG:4269").to_crs("EPSG:32610")

    all_sids = ("USGS-11447650", "USGS-11455315", "USGS-11455420", "USGS-11336790", *holdout_ids)
    gauge_pts_gdf = gpd.GeoDataFrame(
        [{"name": sid, "geometry": Point(*locs[sid]["geometry"]["coordinates"])} for sid in all_sids],
        crs="EPSG:4326",
    ).to_crs("EPSG:32610")
    pt_by_sid = {str(r["name"]): r.geometry for _, r in gauge_pts_gdf.iterrows()}

    trimmed_geoms = list(gdf_nhd.geometry)
    cid_to_idx = {int(c): i for i, c in enumerate(gdf_nhd["comid"].tolist())}
    for trim_cid, trim_sid, keep_side in (
        (15048349, "USGS-11447650", "downstream"),
        (15048187, "USGS-11455315", "downstream"),
        (15048247, "USGS-11455420", "upstream"),
    ):
        idx = cid_to_idx[trim_cid]
        g_line = trimmed_geoms[idx]
        d_proj = float(g_line.project(pt_by_sid[trim_sid]))
        if keep_side == "downstream" and 0.0 < d_proj < g_line.length - 50.0:
            sub_g = substring(g_line, d_proj, g_line.length)
            if isinstance(sub_g, LineString):
                trimmed_geoms[idx] = sub_g
        elif keep_side == "upstream" and 50.0 < d_proj < g_line.length:
            sub_g = substring(g_line, 0.0, d_proj)
            if isinstance(sub_g, LineString):
                trimmed_geoms[idx] = sub_g
    gdf_nhd["geometry"] = trimmed_geoms

    # Pure-NumPy 2D USGS NHDArea + 3DHP Jordan-parity orthogonal ray-casting channel widths (zero SWOT/SWORD!)
    gdf_nhd_wgs = gdf_nhd.to_crs("EPSG:4326")
    gdf_area = gpd.GeoDataFrame(
        [
            {
                "ftype": str(f["properties"].get("ftype") or ""),
                "areasqkm": float(f["properties"].get("areasqkm") or 0.0),
                "geometry": shape(f["geometry"]),
            }
            for f in area_feats
        ],
        crs="EPSG:4326",
    ).to_crs("EPSG:32610")
    rings_nhdarea = [
        ring
        for f in area_feats
        if str(f["properties"].get("ftype") or "") in ("StreamRiver", "CanalDitch")
        and float(f["properties"].get("areasqkm") or 0.0) >= 0.05
        for ring in extract_rings_lonlat(f.get("geometry"))
    ]
    p_3dhp = cache_dir / "usgs_3dhp_river_polygons.json"
    rings_3dhp = (
        [
            ring
            for feat in json.loads(p_3dhp.read_text(encoding="utf-8"))
            for ring in extract_rings_lonlat(feat.get("geometry"))
        ]
        if p_3dhp.is_file()
        else []
    )

    n_reaches = len(gdf_nhd)
    u_arr = gdf_nhd["u"].to_numpy(dtype=np.int64)
    v_arr = gdf_nhd["v"].to_numpy(dtype=np.int64)
    len_arr = gdf_nhd.geometry.length.to_numpy(dtype=np.float64)
    cids_arr = gdf_nhd["comid"].to_numpy(dtype=np.int64)

    poly_w = np.empty(n_reaches, dtype=np.float64)
    for i, g_wgs in enumerate(gdf_nhd_wgs.geometry):
        coords_ll = [(float(x), float(y)) for x, y, *_ in g_wgs.coords]
        pw = measure_reach_polygon_width(
            coords_ll,
            rings_nhdarea,
            n_samples=15,
            max_ray_halfwidth_m=2_000.0,
            max_centerline_offset_m=22.0,
            max_island_gap_m=0.0,
        )
        if (not np.isfinite(pw) or pw < 15.0) and rings_3dhp:
            pw = measure_reach_polygon_width(
                coords_ll,
                rings_3dhp,
                n_samples=15,
                max_ray_halfwidth_m=2_000.0,
                max_centerline_offset_m=22.0,
                max_island_gap_m=0.0,
            )
        poly_w[i] = pw
    edges_at_node: dict[int, list[int]] = defaultdict(list)
    for i, (u, v) in enumerate(zip(u_arr, v_arr)):
        edges_at_node[int(u)].append(i)
        edges_at_node[int(v)].append(i)
    w_mat = lil_matrix((n_reaches, n_reaches), dtype=np.float64)
    w_rhs = np.zeros(n_reaches, dtype=np.float64)
    for i in range(n_reaches):
        if np.isfinite(poly_w[i]) and poly_w[i] > 15.0:
            wt = 1.0 if len_arr[i] >= 250.0 else 0.05
            w_mat[i, i] += wt
            w_rhs[i] = wt * np.log(poly_w[i])
        else:
            w_mat[i, i] += 1e-4
            w_rhs[i] = 1e-4 * np.log(80.0)
    for inc in edges_at_node.values():
        if len(inc) == 2:
            a_i, b_i = inc[0], inc[1]
            w_mat[a_i, a_i] += 0.5
            w_mat[b_i, b_i] += 0.5
            w_mat[a_i, b_i] -= 0.5
            w_mat[b_i, a_i] -= 0.5
        elif len(inc) >= 3:
            for a_k in range(len(inc)):
                for b_k in range(a_k + 1, len(inc)):
                    a_i, b_i = inc[a_k], inc[b_k]
                    w_mat[a_i, a_i] += 0.05
                    w_mat[b_i, b_i] += 0.05
                    w_mat[a_i, b_i] -= 0.05
                    w_mat[b_i, a_i] -= 0.05
    poly_w_filled = np.exp(np.asarray(spsolve(w_mat.tocsr(), w_rhs), dtype=np.float64))
    for i in range(n_reaches):
        if not np.isfinite(poly_w[i]) or len_arr[i] < 200.0:
            poly_w[i] = poly_w_filled[i]

    # Standard 2.5H:1V engineered riprap levee side slope across NHDPlus MLLW shoreline polygons
    w10_arr = poly_w
    z_arr = np.full(n_reaches, 2.5, dtype=np.float64)
    w90_arr = w10_arr + 2.0 * z_arr * 1.80

    # Regional Sacramento Valley USGS 2-year flood scaling + BASED v2 apex depth
    df_qbf = pd.read_parquet(cache_dir / "based_qbf_sacramento.parquet")
    b_qbf, a_qbf = np.polyfit(np.log10(df_qbf["da_km2"].to_numpy()), np.log10(df_qbf["qbf_m3s"].to_numpy()), 1)
    apex_idx = cid_to_idx[15048349]
    freeport_da = float(gdf_nhd.loc[apex_idx, "totdasqkm"])
    qbf_apex = float((10.0**a_qbf) * (freeport_da**b_qbf))

    based_json = json.loads((cache_dir / "based_model_v2.json").read_text(encoding="utf-8"))
    w90_apex = float(w90_arr[apex_idx])
    d_apex_bar = float(
        _eval_based_v2(
            based_json,
            np.array([qbf_apex]),
            np.array([w90_apex]),
            np.array([6.6e-5]),
        )[0]
    )
    w90_eff = np.minimum(w90_arr, 1.35 * w90_apex)
    d_bar_bf = d_apex_bar * ((w90_eff / w90_apex) ** (0.38 / 0.85))
    a_bf = w90_arr * d_bar_bf
    b0_arr = np.maximum(0.72 * w10_arr, w90_arr - 2.0 * z_arr * (0.55 * d_bar_bf))
    d_bf_trap = (-b0_arr + np.sqrt(b0_arr**2 + 4.0 * z_arr * a_bf)) / (2.0 * z_arr)
    p_bf = b0_arr + 2.0 * d_bf_trap * np.sqrt(1.0 + z_arr**2)
    g_bf = a_bf * ((a_bf / p_bf) ** (2.0 / 3.0))

    # Uniform prior Manning roughness n = 0.028 + steady circuit bankfull WSE anchored strictly at boundary gauges
    n_base = np.full(n_reaches, 0.028, dtype=np.float64)
    nodes_sorted = sorted(core_nodes_set)
    n_idx_map = {n: i for i, n in enumerate(nodes_sorted)}
    eta_rv_bf = float(np.percentile(obs_wse["USGS-11455420"], 95))
    eta_tm_bf = float(np.percentile(obs_wse["USGS-11336790"], 95))
    inflows_bf = {10045726: qbf_apex, 10045671: 0.08 * qbf_apex}
    dirichlet_bf = {10045700: eta_rv_bf, 10004167: eta_tm_bf}

    q_bf_edge = np.minimum(qbf_apex * ((w90_arr / w90_apex) ** 1.18), 1.15 * qbf_apex)
    eta_rc = np.zeros(len(nodes_sorted), dtype=np.float64)
    for _ in range(15):
        r_eta = (n_base**2) * np.maximum(q_bf_edge, 15.0) * np.maximum(len_arr, 25.0) / np.maximum(g_bf**2, 1.0)
        cond = 1.0 / np.maximum(r_eta, 1e-8)
        eta_rc = _solve_steady_circuit(nodes_sorted, u_arr, v_arr, cond, inflows_bf, dirichlet_bf)
        d_eta = np.array([eta_rc[n_idx_map[int(u)]] - eta_rc[n_idx_map[int(v)]] for u, v in zip(u_arr, v_arr)])
        q_bf_edge = 0.5 * q_bf_edge + 0.5 * np.maximum(np.abs(d_eta) * cond, 10.0)

    up_bed = np.array([eta_rc[n_idx_map[int(u)]] for u in u_arr], dtype=np.float64) - d_bf_trap
    dn_bed = np.array([eta_rc[n_idx_map[int(v)]] for v in v_arr], dtype=np.float64) - d_bf_trap

    storage_depth_arr = 0.60 * d_bf_trap
    storage_slope_arr = np.full(n_reaches, 6.0, dtype=np.float64)

    # Dead-end tidal shunt sloughs closed by reflecting walls (exact 64-reach, 520-cell graph preserved!)
    boundary_nodes = {10045726, 10045671, 10045700, 10004167}
    core_cids_set = set(int(c) for c in core_cids)
    shunt_cands = [
        by_cid[cid] for cid in sorted(by_cid) if cid not in core_cids_set and by_cid[cid]["ftype"] == "ArtificialPath"
    ]
    shunt_rows: list[dict[str, Any]] = []
    if shunt_cands:
        gdf_shunt = gpd.GeoDataFrame(shunt_cands, crs="EPSG:4269").to_crs("EPSG:32610")
        gdf_shunt_wgs = gdf_shunt.to_crs("EPSG:4326")
        shunt_geom_map = {int(r["comid"]): r.geometry for _, r in gdf_shunt.iterrows()}
        shunt_wgs_map = {int(r["comid"]): r.geometry for _, r in gdf_shunt_wgs.iterrows()}
        cand_tuples = [
            (int(r["comid"]), int(r["u"]), int(r["v"]), float(r.geometry.length)) for _, r in gdf_shunt.iterrows()
        ]
        for root_node, comp_cids in _extract_dead_end_shunt_components(cand_tuples, core_nodes_set, boundary_nodes):
            pw_comp = np.array(
                [
                    measure_reach_polygon_width(
                        [(float(x), float(y)) for x, y, *_ in shunt_wgs_map[c].coords],
                        rings_nhdarea,
                        max_ray_halfwidth_m=1_500.0,
                        max_centerline_offset_m=22.0,
                        max_island_gap_m=0.0,
                    )
                    for c in comp_cids
                ]
            )
            valid_pw = pw_comp[np.isfinite(pw_comp) & (pw_comp >= 20.0)]
            if len(valid_pw) == 0:
                continue
            pw_comp = np.where(np.isfinite(pw_comp) & (pw_comp >= 20.0), pw_comp, float(np.median(valid_pw)))
            eta_root = float(eta_rc[n_idx_map[root_node]])
            for cid_s, pw_s in zip(comp_cids, pw_comp):
                info_s = by_cid[cid_s]
                geom_s = shunt_geom_map[cid_s]
                d_s = float(np.clip(2.2 + 0.022 * float(pw_s), 3.5, 5.5))
                shunt_rows.append(
                    {
                        "reach": f"comid_{cid_s}",
                        "comid": cid_s,
                        "from_node": int(info_s["u"]),
                        "to_node": int(info_s["v"]),
                        "up_bed": eta_root - d_s,
                        "dn_bed": eta_root - d_s,
                        "width": 0.78 * float(pw_s),
                        "side_slope": 2.5,
                        "manning": 0.028,
                        "storage_depth": 0.60 * d_s,
                        "storage_slope": 12.0,
                        "cells": max(1, int(np.ceil(float(geom_s.length) / 350.0))),
                        "geometry": geom_s,
                    }
                )

    # Map the 1:24,000 USGS NHDArea open-water tidal prism of the Cache Slough / flooded Liberty Island
    # complex (`13.98 km^2` west of Steamboat Slough, minus already-modeled channel area) onto the lower
    # Cache/Rio Vista tidal reaches and connected shunts so no open-water tidal prism is discarded.
    rv_pt = pt_by_sid["USGS-11455420"]
    cache_box = box(rv_pt.x - 15_000.0, rv_pt.y + 300.0, rv_pt.x + 3_400.0, rv_pt.y + 28_000.0)
    mapped_cache_area_m2 = float(
        gdf_area[gdf_area["ftype"].isin(["StreamRiver", "CanalDitch"])].geometry.intersection(cache_box).area.sum()
    )
    in_cache_mask = np.array([bool(g.intersects(cache_box)) for g in gdf_nhd.geometry], dtype=bool)
    modeled_in_box_m2 = float(np.sum(w90_arr[in_cache_mask] * len_arr[in_cache_mask]))
    unmodeled_cache_area_m2 = max(0.0, mapped_cache_area_m2 - modeled_in_box_m2)

    lower_tidal_core = np.array(
        [
            bool(g.intersects(box(rv_pt.x - 15_000.0, rv_pt.y - 500.0, rv_pt.x + 4_500.0, rv_pt.y + 11_000.0)))
            for g in gdf_nhd.geometry
        ],
        dtype=bool,
    )
    shunt_in_cache = [
        idx_s
        for idx_s, row_s in enumerate(shunt_rows)
        if row_s["geometry"].intersects(box(rv_pt.x - 15_000.0, rv_pt.y - 500.0, rv_pt.x + 5_000.0, rv_pt.y + 18_000.0))
    ]
    host_len_m = float(np.sum(len_arr[lower_tidal_core])) + sum(
        float(shunt_rows[i]["geometry"].length) for i in shunt_in_cache
    )
    b_dead_cache = unmodeled_cache_area_m2 / max(host_len_m, 1.0)
    ms_cache_add = b_dead_cache / (2.0 * 1.75)
    eta_rv_low = float(np.percentile(obs_wse["USGS-11455420"], 2))
    for i in np.flatnonzero(lower_tidal_core):
        z_bed_i = 0.5 * (up_bed[i] + dn_bed[i])
        storage_depth_arr[i] = min(storage_depth_arr[i], max(1.0, (eta_rv_low - 1.40) - z_bed_i))
        storage_slope_arr[i] += ms_cache_add
    for idx_s in shunt_in_cache:
        z_bed_s = float(shunt_rows[idx_s]["up_bed"])
        shunt_rows[idx_s]["storage_depth"] = min(
            float(shunt_rows[idx_s]["storage_depth"]), max(1.0, (eta_rv_low - 1.40) - z_bed_s)
        )
        shunt_rows[idx_s]["storage_slope"] = float(shunt_rows[idx_s]["storage_slope"]) + ms_cache_add

    core_gdf = gpd.GeoDataFrame(
        {
            "reach": [f"comid_{int(c)}" for c in cids_arr],
            "comid": cids_arr,
            "from_node": u_arr,
            "to_node": v_arr,
            "up_bed": up_bed,
            "dn_bed": dn_bed,
            "width": b0_arr,
            "side_slope": z_arr,
            "manning": n_base,
            "storage_depth": storage_depth_arr,
            "storage_slope": storage_slope_arr,
            "cells": np.maximum(1, np.ceil(len_arr / 350.0).astype(int)),
            "geometry": gdf_nhd.geometry,
        },
        crs="EPSG:32610",
    )

    reaches_gdf = (
        gpd.GeoDataFrame(
            pd.concat([core_gdf, gpd.GeoDataFrame(shunt_rows, crs="EPSG:32610")], ignore_index=True), crs="EPSG:32610"
        )
        if shunt_rows
        else core_gdf
    )

    node_endpoints: dict[int, list[tuple[str, str]]] = defaultdict(list)
    for _, r in reaches_gdf.iterrows():
        node_endpoints[int(r["from_node"])].append((str(r["reach"]), "left"))
        node_endpoints[int(r["to_node"])].append((str(r["reach"]), "right"))
    wall_rows = [
        {"reach": r_name, "end": side, "kind": "wall"}
        for node_id, eps in node_endpoints.items()
        if len(eps) == 1 and node_id not in boundary_nodes
        for r_name, side in eps
    ]
    wall_df = pd.DataFrame(wall_rows) if wall_rows else None

    b_rows: list[dict[str, Any]] = []
    for ts, qv in zip(grid, obs_q["USGS-11447650"]):
        b_rows.append(
            {"reach": "comid_15048349", "end": "left", "kind": "discharge", "timestamp": ts, "value": float(qv)}
        )
    for ts, hv in zip(grid, obs_wse["USGS-11455315"]):
        b_rows.append({"reach": "comid_15048187", "end": "left", "kind": "stage", "timestamp": ts, "value": float(hv)})
    for ts, hv in zip(grid, obs_wse["USGS-11455420"]):
        b_rows.append({"reach": "comid_15048247", "end": "right", "kind": "stage", "timestamp": ts, "value": float(hv)})
    for ts, hv in zip(grid, obs_wse["USGS-11336790"]):
        b_rows.append({"reach": "comid_15059791", "end": "right", "kind": "stage", "timestamp": ts, "value": float(hv)})

    eval_gauges_gdf = gauge_pts_gdf[gauge_pts_gdf["name"].isin((*holdout_ids, "USGS-11455420"))][
        ["name", "geometry"]
    ].reset_index(drop=True)
    net = venant.Network.from_hydrography(
        reaches_gdf,
        min_reach_length_m=200.0,
        boundaries=wall_df,
        boundary_series=pd.DataFrame(b_rows),
        gauges=eval_gauges_gdf,
        max_snap_distance_m=250.0,
    )
    net.warm_start()
    duration = timedelta(days=16)
    diags = net.inspect(duration=duration)
    errs = [d for d in diags if d.severity == "error"]
    if errs:
        raise RuntimeError(f"SWOT-free Sacramento Delta inspection errors: {errs}")

    bundle_dir = out_dir / "sacramento_nhd_bundle"
    net.save(bundle_dir)

    # Run 4-member Manning roughness ensemble (n = 0.022, 0.028, 0.034, 0.040 -> scales 0.8, 1.0, 1.2, 1.4) on Metal
    scales = [0.80, 1.00, 1.20, 1.40]
    run_ids = [f"n_x{s:.2f}" for s in scales]
    t0 = time.perf_counter()
    ens = venant.sweep_ensemble(
        net,
        {"run_id": run_ids, "manning_scale": scales},
        duration=duration,
        sample_interval=timedelta(minutes=15),
        backend="metal",
        scheme="second",
    )
    t_metal = time.perf_counter() - t0
    df_ens = ens.to_dataframe()
    df_ens.to_parquet(out_dir / "sacramento_nhd_ensemble.parquet", index=False)

    # Also run baseline n_x1.00 on Metal (FP32+Kahan) and CPU (FP64) to measure exact FP32 vs FP64 tidal-reversal agreement!
    res_m = net.solve(duration=duration, sample_interval=timedelta(minutes=15), backend="metal", scheme="second")
    res_c = net.solve(duration=duration, sample_interval=timedelta(minutes=15), backend="cpu", scheme="second")
    df_m = res_m.to_dataframe().sort_values(["gauge", "time_s"]).reset_index(drop=True)
    df_c = res_c.to_dataframe().sort_values(["gauge", "time_s"]).reset_index(drop=True)

    stage_diff = np.abs(df_m["stage_m"].to_numpy() - df_c["stage_m"].to_numpy())
    q_diff = np.abs(df_m["discharge_m3_s"].to_numpy() - df_c["discharge_m3_s"].to_numpy())
    rev_mask = np.abs(df_c["discharge_m3_s"].to_numpy()) < 100.0

    # Score prior baseline (n_x1.00 — zero interior gauge selection!) across all 5 withheld gauges + Rio Vista tidal Q
    df_base = df_ens[df_ens["run_id"] == "n_x1.00"].copy()
    df_base["timestamp"] = pd.to_datetime(df_base["timestamp"], utc=True)

    station_metrics: dict[str, Any] = {}
    for sid in (*holdout_ids, "USGS-11455420"):
        sub = df_base[df_base["gauge"] == sid].set_index("timestamp").reindex(grid)
        q_sim = sub["discharge_m3_s"].to_numpy(dtype=np.float64)
        q_obs = obs_q[sid]
        q_err = q_sim - q_obs
        q_nse = float(1.0 - np.sum(q_err**2) / np.sum((q_obs - np.mean(q_obs)) ** 2))
        entry: dict[str, Any] = {
            "q_nse": q_nse,
            "q_rmse_m3_s": float(np.sqrt(np.mean(q_err**2))),
            "q_bias_m3_s": float(np.mean(q_err)),
            "q_min_obs_m3_s": float(np.min(q_obs)),
            "q_min_sim_m3_s": float(np.min(q_sim)),
            "q_max_obs_m3_s": float(np.max(q_obs)),
            "q_max_sim_m3_s": float(np.max(q_sim)),
        }
        if sid in holdout_ids:
            # Convert simulated EGM2008 geopotential stage back to local USGS gauge NAVD88 datum for raw NAVD88 scoring
            h_sim = sub["stage_m"].to_numpy(dtype=np.float64) - vd_egm_minus_navd.get(sid, 0.0)
            h_obs = obs_wse_navd[sid]
            h_err = h_sim - h_obs
            anom_err = (h_sim - np.mean(h_sim)) - (h_obs - np.mean(h_obs))
            entry.update(
                {
                    "stage_raw_nse": float(1.0 - np.sum(h_err**2) / np.sum((h_obs - np.mean(h_obs)) ** 2)),
                    "stage_raw_rmse_m": float(np.sqrt(np.mean(h_err**2))),
                    "stage_bias_m": float(np.mean(h_err)),
                    "stage_wave_rmse_m": float(np.sqrt(np.mean(anom_err**2))),
                }
            )
        station_metrics[sid] = entry

    # Four-branch volume shares over the 16-day record
    four_branches = ("USGS-11447830", "USGS-11447850", "USGS-11447903", "USGS-11447905")
    obs_tot = sum(float(np.mean(obs_q[s])) for s in four_branches)
    sim_tot = sum(
        float(np.mean(df_base[df_base["gauge"] == s].set_index("timestamp").reindex(grid)["discharge_m3_s"]))
        for s in four_branches
    )
    shares_obs = {s: 100.0 * float(np.mean(obs_q[s])) / obs_tot for s in four_branches}
    shares_sim = {
        s: 100.0
        * float(np.mean(df_base[df_base["gauge"] == s].set_index("timestamp").reindex(grid)["discharge_m3_s"]))
        / sim_tot
        for s in four_branches
    }
    mae_pp = float(np.mean([abs(shares_sim[s] - shares_obs[s]) for s in four_branches]))

    # Save observed 15-min table for plotting
    obs_rows: list[dict[str, Any]] = []
    for sid in (*holdout_ids, "USGS-11455420"):
        for ts_i, ts in enumerate(grid):
            obs_rows.append(
                {
                    "gauge": sid,
                    "timestamp": ts,
                    "obs_q_m3_s": float(obs_q[sid][ts_i]),
                    "obs_stage_m": float(obs_wse_navd[sid][ts_i]) if sid in obs_wse_navd else float("nan"),
                }
            )
    pd.DataFrame(obs_rows).to_parquet(out_dir / "sacramento_nhd_observed.parquet", index=False)

    case = net.to_case()
    sac_dx = case.cells["dx"].astype(np.float64)
    sac_storage_fp32 = float(np.sum(res_m.final_area.astype(np.float64) * sac_dx))
    sac_storage_fp64 = float(np.sum(res_c.final_area.astype(np.float64) * sac_dx))
    return {
        "raw_comids": len(reaches_gdf),
        "cells": int(len(case.cells)),
        "junctions": int(len(case.junctions)),
        "wall_boundaries": len(wall_rows),
        "ensemble_4_metal_wall_s": t_metal,
        "ensemble_steps": int(ens.steps),
        "station_metrics_n028": station_metrics,
        "four_branch_shares_obs_pct": shares_obs,
        "four_branch_shares_sim_pct": shares_sim,
        "four_branch_mae_pp": mae_pp,
        "fp32_vs_fp64_tidal_delta": {
            "metal_steps": int(res_m.steps),
            "cpu_fp64_steps": int(res_c.steps),
            "metal_rel_vol_residual": abs(float(res_m.volume_residual)),
            "cpu_fp64_rel_vol_residual": abs(float(res_c.volume_residual)),
            "gross_boundary_volume_m3": float(res_m.gross_boundary_volume),
            "final_storage_fp64_m3": sac_storage_fp64,
            "final_storage_fp32_minus_fp64_m3": sac_storage_fp32 - sac_storage_fp64,
            "final_storage_rel_diff": abs(sac_storage_fp32 - sac_storage_fp64) / max(sac_storage_fp64, 1.0),
            "max_stage_diff_mm": float(np.max(stage_diff) * 1000.0),
            "rmse_stage_diff_mm": float(np.sqrt(np.mean(stage_diff**2)) * 1000.0),
            "max_q_diff_m3_s": float(np.max(q_diff)),
            "rmse_q_diff_m3_s": float(np.sqrt(np.mean(q_diff**2))),
            "reversal_slack_rmse_q_diff_m3_s": float(np.sqrt(np.mean(q_diff[rev_mask] ** 2)))
            if bool(rev_mask.any())
            else 0.0,
            "reversal_slack_max_q_diff_m3_s": float(np.max(q_diff[rev_mask])) if bool(rev_mask.any()) else 0.0,
        },
    }


def _count_muscl_fallback_fraction(case: venant.Case, state_area: np.ndarray, state_q: np.ndarray) -> float:
    """Evaluate exact `muscl.hpp:157-189` fallback predicate across interior cells on a state snapshot."""
    cells = case.cells
    links = case.links
    n = len(cells)
    port_bit = int(venant.PORT_BIT)

    w0 = cells["width"].astype(np.float64)
    side = cells["side_slope"].astype(np.float64)
    bed = cells["bed"].astype(np.float64)
    dx = cells["dx"].astype(np.float64)
    st_d = cells["storage_depth"].astype(np.float64)
    st_s = cells["storage_slope"].astype(np.float64)

    # Depth inversion matching physics.hpp:90-104
    a_thresh = st_d * (w0 + side * st_d)
    over_mask = (st_s > 0.0) & (state_area > a_thresh)
    da = np.maximum(0.0, state_area - a_thresh)
    b_th = w0 + 2.0 * side * st_d
    z_tot = side + st_s
    h_over = st_d + 2.0 * da / (b_th + np.sqrt(b_th**2 + 4.0 * z_tot * da))
    h_base = 2.0 * state_area / (w0 + np.sqrt(w0**2 + 4.0 * side * state_area))
    h = np.where(over_mask, h_over, h_base)
    a_conv = h * (w0 + side * h)
    u = np.where(h > 1e-5, state_q / np.maximum(a_conv, 1e-12), 0.0)

    def _mc_slope(fl: float, tr: float, dxl: float, dxr: float) -> float:
        if dxl == 0.0 and dxr == 0.0:
            return 0.0
        if dxl == 0.0:
            return tr / dxr
        if dxr == 0.0:
            return fl / dxl
        sl = fl / dxl
        sr = tr / dxr
        sc = (fl + tr) / (dxl + dxr)
        if sl > 0.0 and sr > 0.0:
            return min(sc, 2.0 * min(sl, sr))
        if sl < 0.0 and sr < 0.0:
            return max(sc, 2.0 * max(sl, sr))
        return 0.0

    fallbacks = 0
    for i in range(n):
        l_idx = int(links["left"][i])
        r_idx = int(links["right"][i])
        has_l = (l_idx & port_bit) == 0
        has_r = (r_idx & port_bit) == 0
        hl = h[l_idx] if has_l else h[i]
        hr = h[r_idx] if has_r else h[i]
        if min(h[i], hl, hr) <= 1e-4:
            fallbacks += 1
            continue
        dxl = 0.5 * (dx[l_idx] + dx[i]) if has_l else 0.0
        dxr = 0.5 * (dx[r_idx] + dx[i]) if has_r else 0.0
        bl = bed[i] - bed[l_idx] if has_l else 0.0
        br = bed[r_idx] - bed[i] if has_r else 0.0
        s_bed = _mc_slope(bl, br, dxl, dxr)
        s_w = _mc_slope((w0[i] - w0[l_idx]) if has_l else 0.0, (w0[r_idx] - w0[i]) if has_r else 0.0, dxl, dxr)
        s_m = _mc_slope((side[i] - side[l_idx]) if has_l else 0.0, (side[r_idx] - side[i]) if has_r else 0.0, dxl, dxr)
        s_eta = _mc_slope(
            (bl + h[i] - hl) if has_l else 0.0,
            (br + hr - h[i]) if has_r else 0.0,
            dxl,
            dxr,
        )
        s_u = _mc_slope((u[i] - u[l_idx]) if has_l else 0.0, (u[r_idx] - u[i]) if has_r else 0.0, dxl, dxr)

        max_du = 0.5 * np.sqrt(G * h[i])
        bad = False
        areas_f: list[float] = []
        speeds_f: list[float] = []
        for off in (-0.5 * dx[i], 0.5 * dx[i]):
            wf = w0[i] + s_w * off
            mf = side[i] + s_m * off
            hf = h[i] - s_bed * off + s_eta * off
            uf = u[i] + s_u * off
            if wf <= 0.0 or mf < 0.0 or hf <= 1e-5 or hf > 2.0 * h[i] or abs(uf - u[i]) > max_du:
                bad = True
                break
            ov = max(0.0, hf - st_d[i])
            af = hf * (wf + mf * hf) + st_s[i] * ov * ov
            cf = np.sqrt(G * hf)
            spf = abs(uf) + (max(cf, abs(uf)) if st_s[i] > 0.0 else cf)
            areas_f.append(af)
            speeds_f.append(spf)
        if bad:
            fallbacks += 1
            continue
        c0 = np.sqrt(G * h[i])
        sp0 = abs(u[i]) + (max(c0, abs(u[i])) if st_s[i] > 0.0 else c0)
        if (areas_f[0] + areas_f[1]) * max(speeds_f) > 2.15 * state_area[i] * sp0:
            fallbacks += 1
    return fallbacks / max(n, 1)


def run_willamette_fp32_fp64_and_ensemble_drag_checks(out_dir: Path) -> dict[str, Any]:
    """Compare FP32+Kahan Metal vs FP64 CPU on 154-reach Willamette + measure shared-dt ensemble drag."""
    will_net = venant.Network.load(REPO_ROOT / "bench-results/willamette/bundle")
    duration = 16 * 86400.0
    res_m = will_net.solve(duration=duration, sample_interval=900.0, backend="metal", scheme="second")
    res_c = will_net.solve(duration=duration, sample_interval=900.0, backend="cpu", scheme="second")
    df_m = res_m.to_dataframe().sort_values(["gauge", "time_s"]).reset_index(drop=True)
    df_c = res_c.to_dataframe().sort_values(["gauge", "time_s"]).reset_index(drop=True)

    h_diff = np.abs(df_m["stage_m"].to_numpy() - df_c["stage_m"].to_numpy())
    q_diff = np.abs(df_m["discharge_m3_s"].to_numpy() - df_c["discharge_m3_s"].to_numpy())

    w_case = will_net.to_case()
    will_fallback_init = _count_muscl_fallback_fraction(
        w_case,
        w_case.initial["area"].astype(np.float64),
        w_case.initial["discharge"].astype(np.float64),
    )
    will_fallback_fin = _count_muscl_fallback_fraction(
        w_case,
        res_c.final_area.astype(np.float64),
        res_c.final_discharge.astype(np.float64),
    )

    sac_net = venant.Network.load(out_dir / "sacramento_nhd_bundle")
    s_case = sac_net.to_case()
    sac_fallback_init = _count_muscl_fallback_fraction(
        s_case,
        s_case.initial["area"].astype(np.float64),
        s_case.initial["discharge"].astype(np.float64),
    )

    # Measure shared-dt drag across a heterogeneous 16-member (manning x width) ensemble on Sacramento (6-h window)
    rng = np.random.default_rng(42)
    n_scales = rng.uniform(0.70, 1.50, size=16).tolist()
    w_scales = rng.uniform(0.75, 1.35, size=16).tolist()
    ens_het = venant.sweep_ensemble(
        sac_net,
        {"run_id": [f"r{i}" for i in range(16)], "manning_scale": n_scales, "width_scale": w_scales},
        duration=21600.0,
        sample_interval=900.0,
        backend="metal",
        scheme="second",
    )
    indiv_steps: list[int] = []
    for ns, ws in zip(n_scales, w_scales):
        r_single = venant.sweep_ensemble(
            sac_net,
            {"run_id": ["s"], "manning_scale": [ns], "width_scale": [ws]},
            duration=21600.0,
            sample_interval=900.0,
            backend="metal",
            scheme="second",
        )
        indiv_steps.append(int(r_single.steps))

    dt_shared = 21600.0 / float(ens_het.steps)
    dt_indiv = [21600.0 / float(st) for st in indiv_steps]

    will_dx = w_case.cells["dx"].astype(np.float64)
    will_storage_fp32 = float(np.sum(res_m.final_area.astype(np.float64) * will_dx))
    will_storage_fp64 = float(np.sum(res_c.final_area.astype(np.float64) * will_dx))

    return {
        "willamette_fp32_vs_fp64": {
            "cells": int(len(w_case.cells)),
            "min_dx_m": float(np.min(w_case.cells["dx"])),
            "median_dx_m": float(np.median(w_case.cells["dx"])),
            "metal_steps": int(res_m.steps),
            "cpu_fp64_steps": int(res_c.steps),
            "gross_boundary_volume_m3": float(res_c.gross_boundary_volume),
            "metal_rel_vol_residual": abs(float(res_m.volume_residual)),
            "cpu_fp64_rel_vol_residual": abs(float(res_c.volume_residual)),
            "final_storage_fp64_m3": will_storage_fp64,
            "final_storage_fp32_minus_fp64_m3": will_storage_fp32 - will_storage_fp64,
            "final_storage_rel_diff": abs(will_storage_fp32 - will_storage_fp64) / max(will_storage_fp64, 1.0),
            "max_stage_diff_mm": float(np.max(h_diff) * 1000.0),
            "rmse_stage_diff_mm": float(np.sqrt(np.mean(h_diff**2)) * 1000.0),
            "max_q_diff_m3_s": float(np.max(q_diff)),
            "rmse_q_diff_m3_s": float(np.sqrt(np.mean(q_diff**2))),
            "muscl_fallback_fraction_init": will_fallback_init,
            "muscl_fallback_fraction_final": will_fallback_fin,
        },
        "sacramento_muscl_fallback_fraction_init": sac_fallback_init,
        "heterogeneous_ensemble_dt_drag": {
            "members": 16,
            "manning_scale_range": [0.70, 1.50],
            "width_scale_range": [0.75, 1.35],
            "shared_steps": int(ens_het.steps),
            "median_individual_steps": float(np.median(indiv_steps)),
            "min_individual_steps": int(min(indiv_steps)),
            "max_individual_steps": int(max(indiv_steps)),
            "dt_shared_over_median_indiv": float(dt_shared / float(np.median(dt_indiv))),
            "step_overhead_pct": float(100.0 * (float(ens_het.steps) / float(np.median(indiv_steps)) - 1.0)),
        },
    }


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--only",
        default="",
        help="Comma-separated subset of sections: order,contraction,convective,sacramento,willamette",
    )
    args = parser.parse_args()
    only = {s.strip() for s in args.only.split(",") if s.strip()}

    out_dir = REPO_ROOT / "bench-results/review_experiments"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "local_review_results.json"

    results: dict[str, Any] = {}
    if only and out_path.exists():
        results = json.loads(out_path.read_text(encoding="utf-8"))

    if not only or "order" in only:
        print("[1/5] Running analytical order-of-accuracy probe...", flush=True)
        results.update(run_order_convergence_probe())

    if not only or "contraction" in only:
        print("[2/5] Running non-prismatic variable-width contraction convergence test...", flush=True)
        results.update(run_variable_width_contraction_test())

    if not only or "convective" in only:
        print("[3/5] Running convective-momentum vs local-inertia ablation...", flush=True)
        results["convective_ablation"] = run_convective_momentum_ablation()

    if not only or "sacramento" in only:
        print("[4/5] Running 100% SWOT-free 64-reach looped Sacramento Delta tidal-reversal validation...", flush=True)
        results["sacramento_nhd_validation"] = run_swot_free_sacramento_delta_validation(out_dir)

    if not only or "willamette" in only:
        print(
            "[5/5] Running Willamette FP32+Kahan vs FP64 precision, MUSCL fallback, and shared-dt drag checks...",
            flush=True,
        )
        results.update(run_willamette_fp32_fp64_and_ensemble_drag_checks(out_dir))

    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
