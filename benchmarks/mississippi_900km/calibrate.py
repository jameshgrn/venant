"""Joint all-data GPU ES-MDA calibration and validation of the 923-km Lower Mississippi model.

Assimilates:
  - Daily-averaged WSE across 16 mainstem USACE/USGS/NOAA gauges (912.1 -> 14.8 km),
  - Daily-averaged mainstem discharge across 6 interior gauges (875.3 -> 134.0 km), and
  - 2,231 real Collection-D SWOT L2_HR_RiverSP 5-km WSE super-observations (49 overpasses)
over the 168-day Dec 15, 2024 – Jun 1, 2025 low-to-flood cycle on Apple Silicon Metal.

Saves a self-contained `venant.Network` bundle (`baseline_bundle/`) ready for bed-perturbation
experiments, full hourly diagnostics (`posterior_state.npz`, `calibration_summary.json`), and
validation figures (`mississippi_900km_validation.png` / `.pdf`).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (REPO_ROOT, REPO_ROOT / "python"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import venant  # noqa: E402
from benchmarks.mississippi_900km.model import (  # noqa: E402
    BED_KNOTS_KM,
    DAY_S,
    HOUR_S,
    MAINSTEM_GAUGES,
    MANNING_KNOTS_KM,
    N_CELLS,
    PriorGeometry,
    build_network,
    build_survey_prior_geometry,
    load_forcing_and_observations,
    member_channel_arrays,
    sample_informed_prior,
    unconstrained_to_physical,
)

DEFAULT_INPUTS_DIR = REPO_ROOT / "bench-results/mississippi_900km/inputs"
DEFAULT_OUT_DIR = REPO_ROOT / "bench-results/mississippi_900km/calibrated"


def nse_score(sim: np.ndarray, obs: np.ndarray) -> float:
    mask = np.isfinite(obs) & np.isfinite(sim)
    if int(np.sum(mask)) < 10:
        return float("nan")
    s_m = sim[mask]
    o_m = obs[mask]
    denom = float(np.sum((o_m - np.mean(o_m)) ** 2))
    if denom <= 1e-12:
        return float("nan")
    return float(1.0 - np.sum((s_m - o_m) ** 2) / denom)


def extract_swot_predictions(
    ens_stage_swot: np.ndarray,
    obs_t_sec: np.ndarray,
    obs_bin: np.ndarray,
) -> np.ndarray:
    """Interpolate hourly ensemble stage (N_e, N_t, 184) to exact SWOT overpass times -> (M, N_e)."""
    f_idx = obs_t_sec / HOUR_S
    i0 = np.clip(np.floor(f_idx).astype(np.int64), 0, ens_stage_swot.shape[1] - 2)
    w1 = f_idx - i0
    s0 = ens_stage_swot[:, i0, obs_bin]
    s1 = ens_stage_swot[:, i0 + 1, obs_bin]
    return ((1.0 - w1)[None, :] * s0 + w1[None, :] * s1).T


def build_assimilation_dataset(forcing: dict[str, Any]) -> dict[str, Any]:
    """Assemble daily gauge WSE, daily interior Q, and SWOT 5-km WSE observation vector & sigmas."""
    n_hours = len(forcing["grid_times_s"])
    n_days = (n_hours - 1) // 24

    # 1. Daily mean WSE at all 16 mainstem gauges (skipping spinup day 0..1)
    wse_specs: list[tuple[int, int]] = []  # (gauge_idx, day_idx)
    y_wse_list: list[float] = []
    sig_wse_list: list[float] = []
    for g_idx, (g_name, g_km) in enumerate(MAINSTEM_GAUGES):
        obs_arr = forcing["obs_wse_gauges"].get(g_name)
        if obs_arr is None:
            continue
        # Temporal block inflation: ~166 correlated daily samples share ~5-day structural error
        base_sd = 0.16 if g_km < 200.0 else 0.22
        inflated_sd = base_sd * np.sqrt(6.0)
        for d in range(2, n_days):
            chunk = obs_arr[d * 24 : (d + 1) * 24]
            if int(np.sum(np.isfinite(chunk))) >= 16:
                wse_specs.append((g_idx, d))
                y_wse_list.append(float(np.nanmean(chunk)))
                sig_wse_list.append(float(inflated_sd))

    # 2. Daily mean Q at 6 interior discharge stations (excluding upstream boundary Arkansas City)
    q_gauge_names = ("greenville", "vicksburg", "natchez", "tarbert_ldg", "baton_rouge", "belle_chasse")
    name_to_idx = {nm: idx for idx, (nm, _) in enumerate(MAINSTEM_GAUGES)}
    q_specs: list[tuple[int, int]] = []
    y_q_list: list[float] = []
    sig_q_list: list[float] = []
    for g_name in q_gauge_names:
        obs_q = forcing["obs_q_gauges"].get(g_name)
        if obs_q is None:
            continue
        g_idx = name_to_idx[g_name]
        inflated_q_sd = 950.0 * np.sqrt(6.0)
        for d in range(2, n_days):
            chunk = obs_q[d * 24 : (d + 1) * 24]
            if int(np.sum(np.isfinite(chunk))) >= 16:
                q_specs.append((g_idx, d))
                y_q_list.append(float(np.nanmean(chunk)))
                sig_q_list.append(float(inflated_q_sd))

    # 3. Real Collection-D SWOT 5-km super-observations across 49 overpasses
    obs_cycle = forcing["obs_cycle"]
    obs_pass = forcing["obs_pass"]
    obs_wse = forcing["obs_wse"]
    obs_mad = forcing["obs_mad"]
    obs_npts = forcing["obs_npts"]

    pass_counts = np.zeros_like(obs_npts)
    for cyc_u, pas_u in set(zip(obs_cycle.tolist(), obs_pass.tolist())):
        pm = (obs_cycle == cyc_u) & (obs_pass == pas_u)
        pass_counts[pm] = float(np.sum(pm))
    sig_swot = np.sqrt(pass_counts * (0.22**2) + 0.08**2 + (1.4826 * obs_mad / np.sqrt(obs_npts)) ** 2)

    y_obs = np.concatenate(
        [
            np.asarray(y_wse_list, dtype=np.float64),
            np.asarray(y_q_list, dtype=np.float64),
            obs_wse,
        ]
    )
    sigma_obs = np.concatenate(
        [
            np.asarray(sig_wse_list, dtype=np.float64),
            np.asarray(sig_q_list, dtype=np.float64),
            sig_swot,
        ]
    )
    return {
        "n_days": n_days,
        "wse_specs": wse_specs,
        "q_specs": q_specs,
        "y_obs": y_obs,
        "sigma_obs": sigma_obs,
        "n_wse_obs": len(y_wse_list),
        "n_q_obs": len(y_q_list),
        "n_swot_obs": len(obs_wse),
    }


def evaluate_forward_operator(
    ens: venant.EnsembleResult,
    forcing: dict[str, Any],
    assim: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    """Extract ensemble predictions (M_total, N_e) matching assim['y_obs'] + raw SWOT (M_swot, N_e)."""
    stage_g = ens.stage[:, :, : len(MAINSTEM_GAUGES)]  # (N_e, N_t, 16)
    q_g = ens.discharge[:, :, : len(MAINSTEM_GAUGES)]  # (N_e, N_t, 16)
    stage_swot = ens.stage[:, :, len(MAINSTEM_GAUGES) :]  # (N_e, N_t, 184)

    n_ens = stage_g.shape[0]
    n_days = int(assim["n_days"])

    # Reshape first n_days*24 hours into daily means: (N_e, n_days, 16)
    stage_daily = stage_g[:, : n_days * 24, :].reshape(n_ens, n_days, 24, -1).mean(axis=2)
    q_daily = q_g[:, : n_days * 24, :].reshape(n_ens, n_days, 24, -1).mean(axis=2)

    wse_rows = [stage_daily[:, d, g_idx] for g_idx, d in assim["wse_specs"]]
    q_rows = [q_daily[:, d, g_idx] for g_idx, d in assim["q_specs"]]
    g_wse = np.vstack(wse_rows) if wse_rows else np.empty((0, n_ens), dtype=np.float64)
    g_q = np.vstack(q_rows) if q_rows else np.empty((0, n_ens), dtype=np.float64)
    g_swot = extract_swot_predictions(stage_swot, forcing["obs_t_sec"], forcing["obs_bin"])

    return np.vstack([g_wse, g_q, g_swot]), g_swot


def score_single_result(
    res: venant.Result,
    forcing: dict[str, Any],
) -> dict[str, Any]:
    """Compute comprehensive hourly WSE, Q, and SWOT 5-km metrics over the 168-day run."""
    # Skip first 48 hours of GVF spin-up when scoring unsteady hydrograph fit
    s_slice = slice(48, None)
    wse_scores: list[dict[str, Any]] = []
    q_scores: list[dict[str, Any]] = []

    for idx, (g_name, g_km) in enumerate(MAINSTEM_GAUGES):
        obs_h = forcing["obs_wse_gauges"].get(g_name)
        if obs_h is not None:
            sim_h = res.stage[s_slice, idx]
            oh = obs_h[s_slice]
            m = np.isfinite(oh) & np.isfinite(sim_h)
            if int(np.sum(m)) >= 48:
                err = sim_h[m] - oh[m]
                wse_scores.append(
                    {
                        "gauge": g_name,
                        "x_km": g_km,
                        "n_hours": int(np.sum(m)),
                        "rmse_m": float(np.sqrt(np.mean(err**2))),
                        "bias_m": float(np.mean(err)),
                        "unbiased_sd_m": float(np.std(err)),
                        "nse": nse_score(sim_h, oh),
                        "obs_peak_m": float(np.max(oh[m])),
                        "sim_peak_m": float(np.max(sim_h[m])),
                        "peak_err_m": float(np.max(sim_h[m]) - np.max(oh[m])),
                    }
                )

        obs_q = forcing["obs_q_gauges"].get(g_name)
        if obs_q is not None:
            sim_q = res.discharge[s_slice, idx]
            oq = obs_q[s_slice]
            mq = np.isfinite(oq) & np.isfinite(sim_q)
            if int(np.sum(mq)) >= 48:
                q_err = sim_q[mq] - oq[mq]
                q_scores.append(
                    {
                        "gauge": g_name,
                        "x_km": g_km,
                        "n_hours": int(np.sum(mq)),
                        "rmse_m3s": float(np.sqrt(np.mean(q_err**2))),
                        "rel_rmse_pct": float(100.0 * np.sqrt(np.mean(q_err**2)) / np.mean(oq[mq])),
                        "bias_m3s": float(np.mean(q_err)),
                        "nse": nse_score(sim_q, oq),
                        "obs_peak_m3s": float(np.max(oq[mq])),
                        "sim_peak_m3s": float(np.max(sim_q[mq])),
                    }
                )

    stage_swot = res.stage[None, :, len(MAINSTEM_GAUGES) :]
    swot_pred = extract_swot_predictions(stage_swot, forcing["obs_t_sec"], forcing["obs_bin"])[:, 0]
    swot_err = swot_pred - forcing["obs_wse"]
    return {
        "wse_gauges": wse_scores,
        "q_gauges": q_scores,
        "swot_rmse_m": float(np.sqrt(np.mean(swot_err**2))),
        "swot_bias_m": float(np.mean(swot_err)),
        "swot_mad_sd_m": float(1.4826 * np.median(np.abs(swot_err - np.median(swot_err)))),
        "median_gauge_wse_rmse_m": float(np.median([r["rmse_m"] for r in wse_scores])),
        "mean_gauge_wse_rmse_m": float(np.mean([r["rmse_m"] for r in wse_scores])),
    }


def render_validation_figure(
    out_png: Path,
    out_pdf: Path,
    *,
    geom: PriorGeometry,
    forcing: dict[str, Any],
    adcp_df: pd.DataFrame,
    prior_res: venant.Result,
    post_res: venant.Result,
    prior_ch: dict[str, np.ndarray],
    post_ch: dict[str, np.ndarray],
    post_scores: dict[str, Any],
) -> None:
    """Render 8-panel publication diagnostic of the 923-km Lower Mississippi digital twin."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 8.5,
            "axes.labelsize": 8.5,
            "xtick.labelsize": 7.8,
            "ytick.labelsize": 7.8,
            "legend.fontsize": 7.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.8,
            "pdf.fonttype": 42,
        }
    )

    fig = plt.figure(figsize=(11.2, 9.6))
    gs = fig.add_gridspec(3, 3, height_ratios=[1.12, 1.0, 1.0], hspace=0.38, wspace=0.28)

    ax_prof = fig.add_subplot(gs[0, :2])
    ax_bed = fig.add_subplot(gs[0, 2])

    prior_col = "#969696"
    post_col = "#1d4ed8"
    obs_col = "#111827"
    swot_col = "#d97706"

    bin_km = forcing["bin_centers_km"]
    days = forcing["grid_times_s"] / DAY_S
    n_g = len(MAINSTEM_GAUGES)

    # Low-flow snapshot (Day 5: 2024-12-20) & Flood-crest snapshot (Day 140: 2025-05-04)
    idx_low = min(5 * 24, len(days) - 1)
    idx_crest = min(140 * 24, len(days) - 1)

    # --- Panel a: 923-km WSE profiles (low flow & flood crest) vs gauges & SWOT bins ---
    ax_prof.plot(
        bin_km, prior_res.stage[idx_crest, n_g:], color=prior_col, ls="--", lw=1.1, label="Survey prior (crest / low)"
    )
    ax_prof.plot(bin_km, prior_res.stage[idx_low, n_g:], color=prior_col, ls="--", lw=1.1)
    ax_prof.plot(bin_km, post_res.stage[idx_crest, n_g:], color=post_col, lw=1.7, label="Calibrated 923-km model")
    ax_prof.plot(bin_km, post_res.stage[idx_low, n_g:], color=post_col, lw=1.7)
    ax_prof.plot(
        geom.cell_x_km,
        post_ch["z_hyd_bed"],
        color="#5c4033",
        lw=1.2,
        alpha=0.85,
        label="Calibrated hydraulic mean bed",
    )

    # Overlay SWOT passes within +/- 4 days of low flow and flood crest
    low_swot = np.abs(forcing["obs_t_sec"] - idx_low * HOUR_S) <= 4.5 * DAY_S
    crest_swot = np.abs(forcing["obs_t_sec"] - idx_crest * HOUR_S) <= 4.5 * DAY_S
    ax_prof.scatter(
        bin_km[forcing["obs_bin"][low_swot]],
        forcing["obs_wse"][low_swot],
        s=10,
        facecolors="none",
        edgecolors=swot_col,
        lw=0.75,
        zorder=5,
        label="Real SWOT 5-km super-obs",
    )
    ax_prof.scatter(
        bin_km[forcing["obs_bin"][crest_swot]],
        forcing["obs_wse"][crest_swot],
        s=10,
        facecolors="none",
        edgecolors=swot_col,
        lw=0.75,
        zorder=5,
    )

    # Overlay all available simultaneous gauge WSE readings at low flow and flood crest
    wse_g_list = [(nm, g_km) for nm, g_km in MAINSTEM_GAUGES if nm in forcing["obs_wse_gauges"]]
    gx = [g_km for _, g_km in wse_g_list]
    gh_low = [forcing["obs_wse_gauges"][nm][idx_low] for nm, _ in wse_g_list]
    gh_crest = [forcing["obs_wse_gauges"][nm][idx_crest] for nm, _ in wse_g_list]
    ax_prof.scatter(gx, gh_low, s=20, color=obs_col, marker="o", zorder=6, label="15 USACE/USGS/NOAA WSE gauges")
    ax_prof.scatter(gx, gh_crest, s=20, color=obs_col, marker="o", zorder=6)

    ax_prof.axvline(513.4, color="#cbd5e1", ls=":", lw=0.9)
    ax_prof.text(518.0, -19.5, "ORCS (513 km)", fontsize=7.0, color="#475569", rotation=90, va="bottom")
    ax_prof.axvline(381.4, color="#cbd5e1", ls=":", lw=0.9)
    ax_prof.text(386.0, -19.5, "Baton Rouge", fontsize=7.0, color="#475569", rotation=90, va="bottom")
    ax_prof.set_xlim(925.0, -20.0)
    ax_prof.set_ylim(-24.0, 46.0)
    ax_prof.set_xlabel("SWORD river distance from mouth (km)")
    ax_prof.set_ylabel("Elevation (m EGM2008)")
    ax_prof.legend(loc="upper right", frameon=False, ncol=2)
    ax_prof.text(-0.08, 1.06, "a", transform=ax_prof.transAxes, fontsize=10, fontweight="bold", va="top")

    # --- Panel b: Hydraulic depth A/W profile & ADCP benchmarks ---
    ax_bed.plot(geom.cell_x_km, prior_ch["h_hyd_p50"], color=prior_col, ls="--", lw=1.1, label="Survey prior $H_{50}$")
    ax_bed.plot(geom.cell_x_km, post_ch["h_hyd_p50"], color=post_col, lw=1.6, label="Calibrated $H_{50}$")
    rel_adcp = adcp_df[(adcp_df["x_km"] <= 920.0) & (adcp_df["n_adcp"] >= 7)]
    ax_bed.scatter(
        rel_adcp["x_km"],
        rel_adcp["H_p50_m"],
        s=26,
        color=obs_col,
        zorder=6,
        label="USGS ADCP A/W",
    )
    ax_bed.set_xlim(925.0, -20.0)
    ax_bed.set_ylim(6.0, 27.0)
    ax_bed.set_xlabel("SWORD river distance (km)")
    ax_bed.set_ylabel("Median hydraulic depth A/W (m)")
    ax_bed.legend(loc="upper left", frameon=False)
    ax_bed.text(-0.16, 1.06, "b", transform=ax_bed.transAxes, fontsize=10, fontweight="bold", va="top")

    # --- Panels c-h: 6 representative hydrograph stations from 912 km to 134 km ---
    panel_stations = [
        ("c", "arkansas_city", "Arkansas City (912 km)", "wse"),
        ("d", "vicksburg", "Vicksburg (723 km)", "both"),
        ("e", "natchez", "Natchez (593 km)", "both"),
        ("f", "red_river_ldg", "Red River Ldg / Tarbert (493 km)", "wse"),
        ("g", "baton_rouge", "Baton Rouge (381 km)", "both"),
        ("h", "belle_chasse", "Belle Chasse (134 km)", "both"),
    ]
    name_to_idx = {nm: i for i, (nm, _) in enumerate(MAINSTEM_GAUGES)}
    wse_map = {r["gauge"]: r for r in post_scores["wse_gauges"]}
    q_map = {r["gauge"]: r for r in post_scores["q_gauges"]}

    for k, (lbl, g_key, title_str, mode) in enumerate(panel_stations):
        r_i = 1 + k // 3
        c_i = k % 3
        ax = fig.add_subplot(gs[r_i, c_i])
        g_idx = name_to_idx[g_key]
        obs_h = forcing["obs_wse_gauges"][g_key]
        ax.plot(days, obs_h, color=obs_col, lw=1.0, alpha=0.88, label="Observed WSE")
        ax.plot(days, prior_res.stage[:, g_idx], color=prior_col, ls="--", lw=0.95, label="Prior")
        ax.plot(days, post_res.stage[:, g_idx], color=post_col, lw=1.35, label="Calibrated")

        sc = wse_map.get(g_key)
        stat_txt = f"WSE RMSE={sc['rmse_m']:.2f}m, NSE={sc['nse']:.2f}" if sc else ""
        q_lookup = "tarbert_ldg" if g_key == "red_river_ldg" else g_key
        if (mode == "both" or g_key == "red_river_ldg") and q_lookup in q_map:
            qs = q_map[q_lookup]
            stat_txt += f"\nQ RMSE={qs['rmse_m3s']:,.0f} m³/s (NSE={qs['nse']:.2f})"

        ax.set_title(title_str, fontsize=8.5, pad=4)
        ax.text(0.03, 0.95, stat_txt, transform=ax.transAxes, fontsize=6.9, color=post_col, va="top")
        ax.set_xlim(0.0, float(days[-1]))
        if r_i == 2:
            ax.set_xlabel("Days since 2024-12-15")
        if c_i == 0:
            ax.set_ylabel("WSE (m EGM2008)")
        if k == 0:
            ax.legend(loc="lower right", frameon=False, fontsize=6.8)
        ax.text(-0.16, 1.08, lbl, transform=ax.transAxes, fontsize=10, fontweight="bold", va="top")

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def recover_physical_params_from_bundle(
    bundle_dir: Path,
    geom: PriorGeometry,
    forcing: dict[str, Any],
) -> dict[str, Any]:
    """Recover exact physical calibration parameters from a saved `baseline_bundle/`."""
    cells_df = pd.read_parquet(bundle_dir / "cells.parquet").sort_values("cell_index")
    bseries_df = pd.read_parquet(bundle_dir / "boundary_series.parquet")
    sseries_df = pd.read_parquet(bundle_dir / "source_series.parquet")

    bed_saved = cells_df["bed"].to_numpy(float)
    manning_saved = cells_df["manning"].to_numpy(float)
    st_depth_saved = cells_df["storage_depth"].to_numpy(float)
    st_slope_saved = cells_df["storage_slope"].to_numpy(float)

    bed_delta_knots, _, _, _ = np.linalg.lstsq(geom.bed_basis, bed_saved - geom.bed_invert_m, rcond=None)
    n_knots, _, _, _ = np.linalg.lstsq(geom.manning_basis, manning_saved / geom.manning_rel_factor, rcond=None)
    bankfull_offset_m = float(np.median(st_depth_saved - np.maximum(geom.wse_p50_m - bed_saved, 3.5)))
    storage_slope_upper = float(np.median(st_slope_saved / geom.batture_weight))

    inflow_saved = bseries_df[bseries_df["end"] == "left"].sort_values("time_s")["value"].to_numpy(float)
    ark_inflow_scale = float(np.median(inflow_saved / np.maximum(forcing["q_arkansas_city"], 1.0)))

    yaz_saved = sseries_df[sseries_df["name"] == "yazoo_river"].sort_values("time_s")["value"].to_numpy(float)
    upper_gain_scale = float(np.median(yaz_saved / np.maximum(forcing["q_yazoo"], 1.0)))

    orcc_saved = -sseries_df[sseries_df["name"] == "old_river_control"].sort_values("time_s")["value"].to_numpy(float)
    valid_orcc = forcing["q_orcc_outflow"] > 500.0
    orcc_scale = float(np.median(orcc_saved[valid_orcc] / forcing["q_orcc_outflow"][valid_orcc]))

    # Recover f_upper_delta and f_lower_delta from early low-flow period (boh_excess == 0 => rem_frac == 1)
    q_in = ark_inflow_scale * forcing["q_arkansas_city"]
    q_post_orcc_est = np.maximum(
        q_in[0]
        + upper_gain_scale * (forcing["q_upper_ungauged"][0] + forcing["q_yazoo"][0] + forcing["q_big_black"][0])
        - orcc_scale * forcing["q_orcc_outflow"][0],
        2_500.0,
    )
    east_0 = -float(sseries_df[sseries_df["name"] == "east_passes"].sort_values("time_s")["value"].iloc[0])
    bap_0 = -float(sseries_df[sseries_df["name"] == "baptiste_collette"].sort_values("time_s")["value"].iloc[0])
    ven_0 = -float(sseries_df[sseries_df["name"] == "venice_passes"].sort_values("time_s")["value"].iloc[0])
    hop_0 = -float(sseries_df[sseries_df["name"] == "head_of_passes"].sort_values("time_s")["value"].iloc[0])

    f_upper_delta = (east_0 + bap_0) / q_post_orcc_est
    f_lower_delta = (ven_0 + hop_0) / q_post_orcc_est
    return {
        "bed_delta_knots": bed_delta_knots,
        "n_knots": n_knots,
        "bankfull_offset_m": bankfull_offset_m,
        "storage_slope_upper": storage_slope_upper,
        "ark_inflow_scale": ark_inflow_scale,
        "upper_gain_scale": upper_gain_scale,
        "orcc_scale": orcc_scale,
        "f_upper_delta": f_upper_delta,
        "f_lower_delta": f_lower_delta,
    }


def run_calibration(
    inputs_dir: Path,
    out_dir: Path,
    *,
    ensemble_size: int = 64,
    rounds: int = 4,
    backend: venant.Backend = "metal",
    seed: int = 2025,
    finalize_from_bundle: bool = False,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    geom = build_survey_prior_geometry(inputs_dir)
    forcing = load_forcing_and_observations(inputs_dir)
    assim = build_assimilation_dataset(forcing)
    adcp_df = pd.read_csv(inputs_dir / "adcp_benchmarks.csv")
    duration_s = float(forcing["grid_times_s"][-1])

    print(
        f"Loaded 923-km domain ({N_CELLS} cells, {duration_s / DAY_S:.1f} days) | "
        f"Assimilating {assim['n_wse_obs']} daily gauge WSE + {assim['n_q_obs']} daily Q + "
        f"{assim['n_swot_obs']} SWOT 5-km super-obs = {len(assim['y_obs'])} total obs.",
        flush=True,
    )

    rng = np.random.default_rng(seed)
    u_ens = sample_informed_prior(ensemble_size, rng)
    u_prior_med = np.median(u_ens, axis=1)
    phys_prior = unconstrained_to_physical(u_prior_med)

    bundle_dir = out_dir / "baseline_bundle"
    total_wall_s = 0.0
    total_gpu_s = 0.0

    if finalize_from_bundle and (bundle_dir / "cells.parquet").exists():
        print(f"Finalizing evaluation and figures from existing bundle {bundle_dir}...", flush=True)
        phys_post = recover_physical_params_from_bundle(bundle_dir, geom, forcing)
        net_prior = build_network(geom, forcing, phys_prior)
        net_post = venant.Network.load(bundle_dir)
        u_post_med = u_prior_med.copy()
    else:
        raw_geom = 2.0 ** np.arange(rounds - 1, -1, -1, dtype=np.float64)
        alphas = raw_geom * float(np.sum(1.0 / raw_geom))

        for step in range(rounds):
            phys = unconstrained_to_physical(u_ens)
            t_w0 = time.perf_counter()
            nets = [
                build_network(
                    geom,
                    forcing,
                    {k: (v[:, j] if v.ndim == 2 and v.shape[0] > 1 else float(v.ravel()[j])) for k, v in phys.items()},
                )
                for j in range(ensemble_size)
            ]
            warm_s = time.perf_counter() - t_w0

            if step == 0:
                diags = nets[0].inspect(duration=duration_s)
                errs = [d for d in diags if d.severity == "error"]
                if errs:
                    raise RuntimeError(f"member[0] failed pre-flight inspection: {errs}")

            t_s0 = time.perf_counter()
            ens = venant.solve_ensemble(
                nets,
                duration=duration_s,
                sample_interval=HOUR_S,
                backend=backend,
                scheme="second",
            )
            wall_s = time.perf_counter() - t_s0
            total_wall_s += wall_s
            total_gpu_s += ens.gpu_seconds

            g_pred, g_swot = evaluate_forward_operator(ens, forcing, assim)
            wse_n = int(assim["n_wse_obs"])
            swot_rmse = float(np.sqrt(np.mean((np.median(g_swot, axis=1) - forcing["obs_wse"]) ** 2)))
            gauge_daily_rmse = float(
                np.sqrt(np.mean((np.median(g_pred[:wse_n], axis=1) - assim["y_obs"][:wse_n]) ** 2))
            )

            print(
                f"[Round {step + 1}/{rounds}] {ensemble_size} runs in {wall_s:.2f}s "
                f"(gpu={ens.gpu_seconds:.2f}s, warm={warm_s:.2f}s) | "
                f"16-gauge daily WSE RMSE={gauge_daily_rmse:.3f}m | SWOT 5-km RMSE={swot_rmse:.3f}m",
                flush=True,
            )

            u_ens = venant.eki_update(
                u_ens,
                g_pred,
                assim["y_obs"],
                assim["sigma_obs"],
                alpha=float(alphas[step]),
                svd_tol=0.03,
                max_step=1.4,
                rng=rng,
            )

        u_post_med = np.median(u_ens, axis=1)
        phys_post = unconstrained_to_physical(u_post_med)
        net_prior = build_network(geom, forcing, phys_prior)
        net_post = build_network(geom, forcing, phys_post)
        net_post.save(bundle_dir)

    t_eval = time.perf_counter()
    eval_ens = venant.solve_ensemble(
        [net_prior, net_post],
        duration=duration_s,
        sample_interval=HOUR_S,
        backend=backend,
        scheme="second",
        run_ids=["prior_median", "posterior_median"],
    )
    print(f"[Final Eval] Solved prior & posterior median twins in {time.perf_counter() - t_eval:.2f}s", flush=True)
    prior_res, post_res = eval_ens.results[0], eval_ens.results[1]

    prior_scores = score_single_result(prior_res, forcing)
    post_scores = score_single_result(post_res, forcing)

    prior_ch = member_channel_arrays(geom, phys_prior)
    post_ch = member_channel_arrays(geom, phys_post)

    print("\n=== POSTERIOR 923-KM HYDROGRAPH VALIDATION (168 DAYS, HOURLY) ===", flush=True)
    for r in post_scores["wse_gauges"]:
        print(
            f"  WSE {r['gauge']:17s} (x={r['x_km']:6.1f} km): RMSE={r['rmse_m']:5.3f} m | "
            f"bias={r['bias_m']:+6.3f} m | NSE={r['nse']:6.3f} | peak_err={r['peak_err_m']:+5.2f} m",
            flush=True,
        )
    for r in post_scores["q_gauges"]:
        print(
            f"    Q {r['gauge']:17s} (x={r['x_km']:6.1f} km): RMSE={r['rmse_m3s']:6.0f} m3/s "
            f"({r['rel_rmse_pct']:4.1f}%) | bias={r['bias_m3s']:+6.0f} m3/s | NSE={r['nse']:6.3f}",
            flush=True,
        )
    print(
        f"  SWOT 5-km WSE ({assim['n_swot_obs']} bins, 49 passes): "
        f"prior RMSE={prior_scores['swot_rmse_m']:.3f} m -> posterior RMSE={post_scores['swot_rmse_m']:.3f} m",
        flush=True,
    )

    out_png = out_dir / "mississippi_900km_validation.png"
    out_pdf = out_dir / "mississippi_900km_validation.pdf"

    np.savez_compressed(
        out_dir / "posterior_state.npz",
        u_ens=u_ens,
        u_prior_med=u_prior_med,
        u_post_med=u_post_med,
        cell_x_km=geom.cell_x_km,
        cell_dist_m=geom.cell_dist_m,
        bed_m=post_ch["bed"],
        width_m=post_ch["width"],
        side_slope=post_ch["side_slope"],
        manning=post_ch["manning"],
        storage_depth_m=post_ch["storage_depth"],
        storage_slope=post_ch["storage_slope"],
        h_hyd_p50_m=post_ch["h_hyd_p50"],
        z_hyd_bed_m=post_ch["z_hyd_bed"],
        thalweg_m=geom.thalweg_m,
        post_stage=post_res.stage,
        post_discharge=post_res.discharge,
        post_velocity=post_res.velocity,
    )

    render_validation_figure(
        out_png,
        out_pdf,
        geom=geom,
        forcing=forcing,
        adcp_df=adcp_df,
        prior_res=prior_res,
        post_res=post_res,
        prior_ch=prior_ch,
        post_ch=post_ch,
        post_scores=post_scores,
    )

    summary = {
        "ensemble_size": ensemble_size,
        "rounds": rounds,
        "duration_days": duration_s / DAY_S,
        "n_cells": N_CELLS,
        "total_ensemble_wall_s": total_wall_s,
        "total_gpu_s": total_gpu_s,
        "prior_scores": prior_scores,
        "posterior_scores": post_scores,
        "posterior_parameters": {
            "bed_knots_km": BED_KNOTS_KM.tolist(),
            "bed_delta_knots_m": np.asarray(phys_post["bed_delta_knots"]).tolist(),
            "manning_knots_km": MANNING_KNOTS_KM.tolist(),
            "manning_knots_s_m13": np.asarray(phys_post["n_knots"]).tolist(),
            "bankfull_offset_m": float(phys_post["bankfull_offset_m"]),
            "storage_slope_upper": float(phys_post["storage_slope_upper"]),
            "ark_inflow_scale": float(phys_post["ark_inflow_scale"]),
            "upper_gain_scale": float(phys_post["upper_gain_scale"]),
            "orcc_scale": float(phys_post["orcc_scale"]),
            "f_upper_delta": float(phys_post["f_upper_delta"]),
            "f_lower_delta": float(phys_post["f_lower_delta"]),
            "southwest_pass_throughflow_frac": float(
                1.0 - float(phys_post["f_upper_delta"]) - float(phys_post["f_lower_delta"])
            ),
        },
        "baseline_bundle": str(bundle_dir),
        "validation_figure_png": str(out_png),
        "validation_figure_pdf": str(out_pdf),
    }
    (out_dir / "calibration_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nSaved calibrated bundle to {bundle_dir} and figure to {out_png}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs-dir", type=Path, default=DEFAULT_INPUTS_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--ensemble-size", type=int, default=64)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--backend", default="metal", choices=("auto", "metal", "cpu", "cpu-fp32"))
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--finalize-from-bundle", action="store_true")
    args = parser.parse_args()
    run_calibration(
        args.inputs_dir,
        args.out_dir,
        ensemble_size=args.ensemble_size,
        rounds=args.rounds,
        backend=args.backend,
        seed=args.seed,
        finalize_from_bundle=args.finalize_from_bundle,
    )


if __name__ == "__main__":
    main()
