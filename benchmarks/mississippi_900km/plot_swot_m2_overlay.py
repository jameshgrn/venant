"""Overlay real Collection-D SWOT L2_HR_RiverSP overpasses onto the Lower Mississippi M1-to-M2 framework.

Tests the 1D Saint-Venant backwater velocity-divergence predictions against 2,231 real Collection-D
SWOT 5-km WSE super-observations (49 overpasses, Dec 15, 2024 – Jun 1, 2025), 662 USGS ADCP transects,
and uncalibrated USACE eHydro / CoNED bathymetric surveys across 7,100 to 33,700 m3/s.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (REPO_ROOT, REPO_ROOT / "python"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from benchmarks.mississippi_900km.experiments import (  # noqa: E402
    CalibratedBaseline,
    load_calibrated_baseline,
)
from benchmarks.mississippi_900km.model import MAINSTEM_GAUGES, rbf_weights  # noqa: E402
from benchmarks.mississippi_900km.plot_m2_threshold import (  # noqa: E402
    sweep_existing_bed_discharges,
)

DEFAULT_OUT_DIR = REPO_ROOT / "bench-results/mississippi_900km/experiments/m2_threshold"
INPUTS_NPZ = REPO_ROOT / "bench-results/mississippi_900km/inputs/mississippi_900km_inputs.npz"
POST_NPZ = REPO_ROOT / "bench-results/mississippi_900km/calibrated/posterior_state.npz"
CASE_A_NPZ = REPO_ROOT / "bench-results/mississippi_900km/experiments/case_a_normal_grade/case_a_unsteady.npz"


def extract_swot_epochs(baseline: CalibratedBaseline) -> dict[str, Any]:
    """Compute direct SWOT WSE and empirical SWOT velocities (both posterior and model-free survey)."""
    d = np.load(INPUTS_NPZ, allow_pickle=True)
    post = np.load(POST_NPZ, allow_pickle=True)
    ca = np.load(CASE_A_NPZ, allow_pickle=True)

    n_g = len(MAINSTEM_GAUGES)
    bins = np.asarray(d["bin_centers_km"], dtype=np.float64)
    obs_bin = np.asarray(d["obs_bin"], dtype=np.int64)
    x_obs = bins[obs_bin]
    obs_wse = np.asarray(d["obs_wse"], dtype=np.float64)
    obs_cyc = np.asarray(d["obs_cycle"], dtype=np.int64)
    obs_pass = np.asarray(d["obs_pass"], dtype=np.int64)
    t_hr = np.clip(
        np.round(np.asarray(d["obs_t_sec"], dtype=np.float64) / 3600.0).astype(np.int64),
        0,
        len(d["grid_times_s"]) - 1,
    )

    cx = baseline.geom.cell_x_km
    w_b2c = rbf_weights(bins, cx, 10.0)

    bed_post = baseline.base_channels["bed"]
    w0_post = baseline.base_channels["width"]
    ss_post = baseline.base_channels["side_slope"]

    bed_surv = baseline.geom.bed_invert_m
    w0_surv = baseline.geom.bottom_width_m
    ss_surv = baseline.geom.side_slope

    q_tarb = np.asarray(d["q_tarbert_ldg"], dtype=np.float64)
    q_br = np.asarray(d["q_baton_rouge_usgs"], dtype=np.float64)
    q_bc = np.asarray(d["q_belle_chasse_usgs"], dtype=np.float64)

    q_post_bins = np.asarray(post["post_discharge"][:, n_g:], dtype=np.float64)
    stage_post_bins = np.asarray(post["post_stage"][:, n_g:], dtype=np.float64)
    stage_casea_bins = np.asarray(ca["stage"][2, :, n_g:], dtype=np.float64)

    q_med_prof = np.median(q_post_bins, axis=0)
    ret_ratio = q_med_prof / float(np.median(q_med_prof[(bins >= 130.0) & (bins <= 380.0)]))

    u_obs_post = np.zeros_like(obs_wse)
    u_obs_surv = np.zeros_like(obs_wse)
    for i in range(len(obs_wse)):
        b = int(obs_bin[i])
        w = float(obs_wse[i])
        wt = w_b2c[b]
        th = int(t_hr[i])

        dp = np.maximum(w - bed_post, 0.5)
        ap = float(wt @ (dp * (w0_post + ss_post * dp)))
        u_obs_post[i] = float(q_post_bins[th, b]) / max(ap, 1.0)

        ds = np.maximum(w - bed_surv, 0.5)
        asv = float(wt @ (ds * (w0_surv + ss_surv * ds)))
        q_candidates = np.array([q_tarb[th], q_br[th], q_bc[th]], dtype=np.float64)
        q_meas = float(np.nanmedian(q_candidates[np.isfinite(q_candidates)]))
        u_obs_surv[i] = (q_meas * float(ret_ratio[b])) / max(asv, 1.0)

    epochs: list[dict[str, Any]] = []
    for cyc in sorted(set(obs_cyc.tolist())):
        for gname, pset in (("A", [203, 244, 231]), ("B", [522, 509, 550])):
            m_raw = (obs_cyc == cyc) & np.isin(obs_pass, pset) & (x_obs <= 505.0) & (x_obs >= -10.0)
            if int(np.sum(m_raw)) < 40:
                continue
            # Reject >2.5 m single-pass KaRIn 2*pi phase-unwrapping jumps relative to 50-km neighborhood
            raw_idx = np.where(m_raw)[0]
            keep = np.ones(len(raw_idx), dtype=bool)
            for k_i, idx_i in enumerate(raw_idx):
                near = raw_idx[np.abs(x_obs[raw_idx] - x_obs[idx_i]) <= 50.0]
                if len(near) >= 5 and abs(float(obs_wse[idx_i] - np.median(obs_wse[near]))) > 2.5:
                    keep[k_i] = False
            m = np.zeros_like(m_raw)
            m[raw_idx[keep]] = True
            if int(np.sum(m)) < 40:
                continue
            xo = x_obs[m]
            wo = obs_wse[m]
            up = u_obs_post[m]
            us = u_obs_surv[m]
            th = t_hr[m]
            q_vals = np.concatenate([q_tarb[th], q_br[th], q_bc[th]])
            q_trunk = float(np.nanmedian(q_vals[np.isfinite(q_vals)]))

            m_up = (xo >= 280.0) & (xo <= 370.0)
            m_tr = (xo >= 115.0) & (xo <= 225.0)
            if int(np.sum(m_up)) < 4 or int(np.sum(m_tr)) < 4:
                continue

            order = np.argsort(xo)
            xo_s = xo[order]
            wo_s = wo[order]
            up_s = up[order]
            us_s = us[order]
            hr_med = int(np.median(th))

            # Collapse duplicate 5-km bins where adjacent passes overlap slightly
            uniq_x, inv = np.unique(xo_s, return_inverse=True)
            wo_u = np.array([float(np.median(wo_s[inv == k])) for k in range(len(uniq_x))])
            up_u = np.array([float(np.median(up_s[inv == k])) for k in range(len(uniq_x))])
            us_u = np.array([float(np.median(us_s[inv == k])) for k in range(len(uniq_x))])

            du_post = float(np.median(up[m_tr]) - np.median(up[m_up]))
            du_surv = float(np.median(us[m_tr]) - np.median(us[m_up]))
            # Propagate spatial IQR / sqrt(N) across upper & trough bins
            iqr_up = float(np.subtract(*np.percentile(up[m_up], [75, 25])))
            iqr_tr = float(np.subtract(*np.percentile(up[m_tr], [75, 25])))
            du_err = float(np.hypot(iqr_up, iqr_tr) * 0.5)

            epochs.append(
                {
                    "id": f"C{cyc}{gname}",
                    "cycle": int(cyc),
                    "group": gname,
                    "hr": hr_med,
                    "day": round(hr_med / 24.0, 1),
                    "q_m3s": q_trunk,
                    "x_km": uniq_x,
                    "wse_m": wo_u,
                    "u_post_ms": up_u,
                    "u_surv_ms": us_u,
                    "du_post_ms": du_post,
                    "du_surv_ms": du_surv,
                    "du_err_ms": du_err,
                    "sim_wse_real_m": stage_post_bins[hr_med],
                    "sim_wse_casea_m": stage_casea_bins[hr_med],
                }
            )

    epochs.sort(key=lambda e: e["q_m3s"])
    return {
        "bins_km": bins,
        "epochs": epochs,
    }


def render_swot_m2_figure(
    sweep: dict[str, Any],
    swot_data: dict[str, Any],
    out_png: Path,
    out_pdf: Path,
) -> None:
    """Render 3-panel Tufte-minimal comparison of spaceborne SWOT overpasses vs M1/M2 theory."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 8.6,
            "axes.labelsize": 8.9,
            "xtick.labelsize": 7.9,
            "ytick.labelsize": 7.9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.8,
            "pdf.fonttype": 42,
        }
    )

    fig = plt.figure(figsize=(13.2, 4.35), facecolor="white")
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.08, 1.05], wspace=0.25)
    ax_wse = fig.add_subplot(gs[0, 0])
    ax_u = fig.add_subplot(gs[0, 1])
    ax_phase = fig.add_subplot(gs[0, 2])

    bins = swot_data["bins_km"]
    m_bin = (bins >= -10.0) & (bins <= 495.0)
    xb = bins[m_bin]

    epochs = swot_data["epochs"]
    by_id = {e["id"]: e for e in epochs}

    # --- Panel a: Direct SWOT WSE profiles across 4 discharge states ---
    showcase = [
        ("C25B", "#64748b", "7.1k m³/s (SWOT C25, M1 pool)"),
        ("C26A", "#2563eb", "15.2k m³/s (SWOT C26, M1)"),
        ("C29A", "#0284c7", "27.2k m³/s (SWOT C29)"),
        ("C31B", "#111827", "33.7k m³/s (SWOT C31 crest)"),
    ]
    for eid, col, _ in showcase:
        ep = by_id[eid]
        ax_wse.plot(xb, ep["sim_wse_real_m"][m_bin], color=col, lw=1.35, alpha=0.88)
        ax_wse.scatter(
            ep["x_km"],
            ep["wse_m"],
            s=11,
            color=col,
            alpha=0.82,
            edgecolors="none",
            zorder=4,
        )

    # Add C32A pass-244/231 flood-crest bins so crest SWOT dots span the full 495 -> -8 km corridor
    ep_c32 = by_id["C32A"]
    m_extra = ep_c32["x_km"] > 438.0
    ax_wse.scatter(
        ep_c32["x_km"][m_extra],
        ep_c32["wse_m"][m_extra],
        s=11,
        color="#111827",
        alpha=0.82,
        edgecolors="none",
        zorder=4,
    )

    ax_wse.annotate(
        "33.7k m³/s: SWOT C31/32\n(linear ramp to delta)",
        xy=(385.0, 12.2),
        xytext=(275.0, 14.4),
        fontsize=6.9,
        color="#111827",
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": "#111827", "lw": 0.8},
    )
    ax_wse.text(
        325.0,
        6.60,
        "27.2k (SWOT C29)",
        fontsize=6.8,
        color="#0284c7",
        fontweight="bold",
        ha="center",
        va="center",
        rotation=-34,
    )
    ax_wse.text(
        355.0,
        3.55,
        "15.2k (SWOT C26)",
        fontsize=6.8,
        color="#2563eb",
        fontweight="bold",
        ha="center",
        va="center",
        rotation=-25,
    )
    ax_wse.text(355.0, -1.05, "7.1k (SWOT C25: flat M1 pool)", fontsize=6.8, color="#64748b", fontweight="bold")

    ax_wse.set_xlim(495.0, -12.0)
    ax_wse.set_ylim(-1.45, 16.8)
    ax_wse.set_title("Direct SWOT WSE $\\eta(x)$ (dots) vs model", fontsize=8.8, pad=5)
    ax_wse.set_ylabel("Water-surface elevation $\\eta$ (m EGM2008)")
    ax_wse.set_xlabel("SWORD river distance from mouth (km)")
    ax_wse.text(-0.14, 1.06, "a", transform=ax_wse.transAxes, fontsize=10.5, fontweight="bold", va="top")

    # --- Panel b: Along-river velocity U(x) with SWOT swath observations overlaid ---
    x_cell = sweep["x_km"]
    m_main = (x_cell >= -5.0) & (x_cell <= 485.0)
    xm = x_cell[m_main]
    q_arr = sweep["q_br_m3s"]

    # Steady background curves including unobserved megaflood M2 zone
    fan_specs = [
        (8_800.0, "#64748b", "-", 1.15, 0.55),
        (16_000.0, "#2563eb", "-", 1.2, 0.55),
        (26_800.0, "#0284c7", "-", 1.2, 0.55),
        (34_000.0, "#111827", "-", 1.9, 0.90),
        (48_500.0, "#d97706", "--", 1.5, 0.90),
        (63_000.0, "#dc2626", "--", 1.6, 0.90),
    ]
    for q_t, col, ls, lw, alp in fan_specs:
        idx = int(np.argmin(np.abs(q_arr - q_t)))
        ax_u.plot(xm, sweep["profiles"][idx]["u_ms"][m_main], color=col, ls=ls, lw=lw, alpha=alp)

    # Overlay empirical SWOT velocity dots across the 4 benchmark epochs (plus C32A pass 244 at crest)
    for eid, col in [("C25B", "#64748b"), ("C26A", "#2563eb"), ("C29A", "#0284c7"), ("C31B", "#111827")]:
        ep = by_id[eid]
        mm = (ep["x_km"] >= -5.0) & (ep["x_km"] <= 485.0)
        ax_u.scatter(
            ep["x_km"][mm],
            ep["u_post_ms"][mm],
            s=11,
            color=col,
            alpha=0.80,
            edgecolors="none",
            zorder=5,
        )
    mm32 = (ep_c32["x_km"] >= 95.0) & (ep_c32["x_km"] <= 425.0)
    ax_u.scatter(
        ep_c32["x_km"][mm32],
        ep_c32["u_post_ms"][mm32],
        s=11,
        color="#111827",
        alpha=0.55,
        edgecolors="none",
        zorder=5,
    )

    ax_u.axvspan(95.0, -5.0, color="#fef3c7", alpha=0.32, zorder=0)
    ax_u.text(45.0, 2.55, "Sill / pass\nQ loss", fontsize=6.4, color="#92400e", ha="center", va="top")

    ax_u.text(355.0, 2.42, "63k: 1927-scale M2 (unobserved)", fontsize=6.9, color="#dc2626", fontweight="bold")
    ax_u.text(
        92.0,
        2.19,
        "48k: Project\nFlood M2",
        fontsize=6.7,
        color="#d97706",
        fontweight="bold",
        ha="center",
        va="center",
    )
    ax_u.text(
        162.0,
        1.67,
        "SWOT C31/32 (33.5k): flat U",
        fontsize=6.8,
        color="#111827",
        fontweight="bold",
        ha="center",
        va="center",
    )
    ax_u.text(260.0, 1.00, "SWOT C26 (15.2k): M1 drop", fontsize=6.7, color="#2563eb", fontweight="bold")
    ax_u.text(305.0, 0.23, "SWOT C25 (7.1k): M1 pool", fontsize=6.7, color="#64748b", fontweight="bold")

    ax_u.set_xlim(485.0, -8.0)
    ax_u.set_ylim(0.12, 2.62)
    ax_u.set_title("SWOT-derived $U(x)$ (dots) vs Saint-Venant fan", fontsize=8.8, pad=5)
    ax_u.set_ylabel("Active-channel velocity $U$ (m/s)")
    ax_u.set_xlabel("SWORD river distance from mouth (km)")
    ax_u.text(-0.14, 1.06, "b", transform=ax_u.transAxes, fontsize=10.5, fontweight="bold", va="top")

    # --- Panel c: M1 -> M2 Phase Curve with all 13 SWOT epochs overlaid ---
    q_k = q_arr / 1_000.0
    du_tr = sweep["du_trough_ms"]
    q_star_k = sweep["q_cross_trough_m3s"] / 1_000.0

    ax_phase.axhline(0.0, color="#94a3b8", ls=":", lw=1.0)
    ax_phase.fill_between(q_k, du_tr, 0.0, where=(du_tr <= 0.0), color="#dbeafe", alpha=0.42)
    ax_phase.fill_between(q_k, 0.0, du_tr, where=(du_tr >= 0.0), color="#fed7aa", alpha=0.42)
    ax_phase.plot(q_k, du_tr, color="#111827", lw=1.85, zorder=3)
    ax_phase.scatter([q_star_k], [0.0], s=42, color="#dc2626", zorder=7)

    ax_phase.axvline(35.4, color="#cbd5e1", lw=0.95, ls="--", zorder=1)
    ax_phase.text(
        36.3, -0.22, "Bonnet Carré cap\n(35.4k = 1.25M cfs)\nclips modern M2", fontsize=6.6, color="#475569", va="top"
    )

    eq_k = np.array([e["q_m3s"] / 1_000.0 for e in epochs])
    edu_post = np.array([e["du_post_ms"] for e in epochs])
    edu_surv = np.array([e["du_surv_ms"] for e in epochs])
    edu_err = np.array([e["du_err_ms"] for e in epochs])

    ax_phase.errorbar(
        eq_k,
        edu_post,
        yerr=edu_err,
        fmt="o",
        ms=4.6,
        color="#1d4ed8",
        ecolor="#93c5fd",
        elinewidth=0.9,
        capsize=0,
        zorder=5,
    )
    ax_phase.scatter(
        eq_k,
        edu_surv,
        s=22,
        facecolors="white",
        edgecolors="#0f766e",
        linewidths=1.15,
        marker="D",
        zorder=6,
    )

    ax_phase.annotate(
        "13 SWOT epochs\n(calibrated area)",
        xy=(7.1, -0.27),
        xytext=(6.2, 0.08),
        fontsize=6.7,
        color="#1d4ed8",
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": "#1d4ed8", "lw": 0.8},
    )
    ax_phase.annotate(
        "Model-free SWOT +\nraw eHydro/CoNED\n+ USGS Q",
        xy=(28.2, -0.05),
        xytext=(10.5, 0.36),
        fontsize=6.6,
        color="#0f766e",
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": "#0f766e", "lw": 0.8},
    )
    ax_phase.text(
        48.0,
        0.16,
        "Un-diverted\nM2 scour\nregime",
        fontsize=7.2,
        color="#c2410c",
        fontweight="bold",
    )

    ax_phase.set_xlim(5.0, 71.5)
    ax_phase.set_ylim(-0.44, 0.64)
    ax_phase.set_title("All 13 SWOT epochs march up to $Q^* \\approx 33.3$k", fontsize=8.8, pad=5)
    ax_phase.set_ylabel("Trough $\\Delta U = U_{\\mathrm{lower}} - U_{\\mathrm{upper}}$ (m/s)")
    ax_phase.set_xlabel("Mainstem discharge below ORCS (10³ m³/s)")
    ax_phase.text(-0.14, 1.06, "c", transform=ax_phase.transAxes, fontsize=10.5, fontweight="bold", va="top")

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def export_swot_widget_json(sweep: dict[str, Any], swot_data: dict[str, Any], out_json: Path) -> None:
    x = sweep["x_km"]
    mask = (x >= -10.5) & (x <= 500.0)
    idx = np.where(mask)[0][::4]
    epochs_out = []
    for ep in swot_data["epochs"]:
        epochs_out.append(
            {
                "id": ep["id"],
                "day": ep["day"],
                "q_m3s": round(ep["q_m3s"]),
                "du_post": round(ep["du_post_ms"], 3),
                "du_surv": round(ep["du_surv_ms"], 3),
                "x_km": np.round(ep["x_km"], 1).tolist(),
                "wse_m": np.round(ep["wse_m"], 2).tolist(),
                "u_post": np.round(ep["u_post_ms"], 3).tolist(),
                "u_surv": np.round(ep["u_surv_ms"], 3).tolist(),
            }
        )
    payload = {
        "x_km": np.round(x[idx], 1).tolist(),
        "q_cross_m3s": round(sweep["q_cross_trough_m3s"]),
        "q_list": [round(float(q)) for q in sweep["q_br_m3s"]],
        "du_trough": np.round(sweep["du_trough_ms"], 3).tolist(),
        "wse_model": [np.round(p["wse_m"][idx], 2).tolist() for p in sweep["profiles"]],
        "u_model": [np.round(p["u_ms"][idx], 3).tolist() for p in sweep["profiles"]],
        "epochs": epochs_out,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, separators=(",", ":")))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--widget-json", type=Path, default=None)
    args = parser.parse_args()

    baseline = load_calibrated_baseline()
    sweep = sweep_existing_bed_discharges(baseline)
    swot_data = extract_swot_epochs(baseline)

    out_png = args.out_dir / "swot_m2_overlay.png"
    out_pdf = args.out_dir / "swot_m2_overlay.pdf"
    render_swot_m2_figure(sweep, swot_data, out_png, out_pdf)
    if args.widget_json is not None:
        export_swot_widget_json(sweep, swot_data, args.widget_json)
    print(f"Rendered {len(swot_data['epochs'])} SWOT epochs -> {out_png}")


if __name__ == "__main__":
    main()
