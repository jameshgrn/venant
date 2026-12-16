"""Unsteady 168-day simulation and visual comparison of Case A:
continuing the Mississippi's normal alluvial bed grade straight to the mouth under fixed 0 m sea level.

Compares three controlled 923-km x 168-day unsteady 2nd-order Saint-Venant runs:
  1. real_bed_real_gulf : Calibrated modern bed (-23.5 m trough + -10.4 m mouth bar) + observed NOAA tide/surge
  2. real_bed_fixed_0m  : Calibrated modern bed + downstream water level fixed at 0.00 m EGM2008
  3. case_a_normal_0m   : Upper-river normal grade (S_0 = 4.83e-5) projected straight to the mouth (-25.5 m)
                          preserving bank-to-bank top width W_50, with downstream water level fixed at 0.00 m
"""

from __future__ import annotations

import argparse
import copy
from dataclasses import replace
import json
from pathlib import Path
import sys
import time
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (REPO_ROOT, REPO_ROOT / "python"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import venant  # noqa: E402
from benchmarks.mississippi_900km.experiments import (  # noqa: E402
    CalibratedBaseline,
    load_calibrated_baseline,
)
from benchmarks.mississippi_900km.model import (  # noqa: E402
    DAY_S,
    HOUR_S,
    MAINSTEM_GAUGES,
    build_network,
    rbf_weights,
)
from benchmarks.mississippi_900km.plot_normal_grade import (  # noqa: E402
    fill_channel_preserving_top_width,
)

DEFAULT_OUT_DIR = REPO_ROOT / "bench-results/mississippi_900km/experiments/case_a_normal_grade"


def run_case_a_suite(
    baseline: CalibratedBaseline,
    *,
    backend: venant.Backend = "cpu-fp32",
) -> dict[str, Any]:
    x = baseline.geom.cell_x_km
    zh_real = baseline.base_channels["z_hyd_bed"]

    # Fit upper-river normal alluvial bed slope (450..850 km, upstream of coastal backwater)
    m_up = (x >= 450.0) & (x <= 850.0)
    s_up, _ = np.polyfit(x[m_up], zh_real[m_up], 1)  # 0.0483 m/km

    z_513 = float(np.interp(513.0, x[::-1], zh_real[::-1]))
    taper = 1.0 / (1.0 + np.exp((x - 513.0) / 10.0))
    zh_case_a = (1.0 - taper) * zh_real + taper * (z_513 + s_up * (x - 513.0))

    bed_a, w0_a, ss_a, _ = fill_channel_preserving_top_width(baseline, zh_case_a)
    geom_case_a = replace(baseline.geom, bottom_width_m=w0_a, side_slope=ss_a)

    forcing_0m = copy.deepcopy(baseline.forcing)
    forcing_0m["wse_pilots_east_egm08"] = np.zeros_like(
        baseline.forcing["wse_pilots_east_egm08"],
        dtype=np.float64,
    )

    net_real_gulf = build_network(baseline.geom, baseline.forcing, baseline.phys_post)
    net_real_0m = build_network(baseline.geom, forcing_0m, baseline.phys_post)
    net_case_a_0m = build_network(
        geom_case_a,
        forcing_0m,
        baseline.phys_post,
        bed_override_m=bed_a,
        preserve_bankfull_elevation=True,
    )

    duration_s = float(baseline.forcing["grid_times_s"][-1])
    run_ids = ["real_bed_real_gulf", "real_bed_fixed_0m", "case_a_normal_0m"]
    nets = [net_real_gulf, net_real_0m, net_case_a_0m]
    for rid, net in zip(run_ids, nets, strict=True):
        diags = net.inspect(duration=duration_s)
        errs = [d for d in diags if d.severity == "error"]
        if errs:
            raise RuntimeError(f"{rid} failed pre-flight inspection: {errs}")

    t0 = time.perf_counter()
    ens = venant.solve_ensemble(
        nets,
        duration=duration_s,
        sample_interval=HOUR_S,
        backend=backend,
        scheme="second",
        run_ids=run_ids,
    )
    wall_s = time.perf_counter() - t0
    print(
        f"Solved 3 unsteady 168-day runs in {wall_s:.2f}s (device={ens.device}, steps={ens.steps})",
        flush=True,
    )

    return {
        "ens": ens,
        "wall_s": wall_s,
        "s_upper_m_per_km": float(s_up),
        "zh_real": zh_real,
        "zh_case_a": zh_case_a,
    }


def render_case_a_figure(
    baseline: CalibratedBaseline,
    suite: dict[str, Any],
    out_png: Path,
    out_pdf: Path,
) -> None:
    """Render 6-panel Tufte-minimal figure dedicated strictly to Case A vs Real Bed."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 8.6,
            "axes.labelsize": 8.8,
            "xtick.labelsize": 7.9,
            "ytick.labelsize": 7.9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.8,
            "pdf.fonttype": 42,
        }
    )

    fig = plt.figure(figsize=(11.2, 8.2), facecolor="white")
    gs = fig.add_gridspec(2, 3, height_ratios=[1.12, 1.0], hspace=0.35, wspace=0.27)

    ax_bed = fig.add_subplot(gs[0, 0])
    ax_u = fig.add_subplot(gs[0, 1])
    ax_qs = fig.add_subplot(gs[0, 2])

    ens: venant.EnsembleResult = suite["ens"]
    x_cell = baseline.geom.cell_x_km
    bin_km = baseline.forcing["bin_centers_km"]
    days = baseline.forcing["grid_times_s"] / DAY_S
    n_g = len(MAINSTEM_GAUGES)

    c_tides = "#94a3b8"  # Light slate: real bed + real Gulf tides/surge
    c_real0 = "#1e293b"  # Charcoal: real bed + fixed 0 m sea level
    c_casea = "#1d4ed8"  # River blue: Case A normal grade + fixed 0 m sea level

    idx_real_gulf = ens.run_ids.index("real_bed_real_gulf")
    idx_real_0m = ens.run_ids.index("real_bed_fixed_0m")
    idx_case_a = ens.run_ids.index("case_a_normal_0m")

    lo_win = slice(4 * 24, 11 * 24)  # Dec 19-26 low flow (Q_BR ~ 6,200 m3/s)
    hi_win = slice(136 * 24, 144 * 24)  # Apr 30-May 8 Spring 2025 flood crest (Q_BR ~ 35,400 m3/s)

    smooth_cell = rbf_weights(x_cell, x_cell, 6.0)
    zh_real_sm = smooth_cell @ suite["zh_real"]
    zh_case_a = suite["zh_case_a"]

    # --- Panel a: Lower 580 km Bed & Unsteady Flood-Crest / Low-Flow WSE ---
    m_cell = x_cell <= 580.0
    m_bin = bin_km <= 580.0
    xb = bin_km[m_bin]

    wse_hi_real0 = np.median(ens.stage[idx_real_0m, hi_win, n_g:], axis=0)[m_bin]
    wse_hi_casea = np.median(ens.stage[idx_case_a, hi_win, n_g:], axis=0)[m_bin]
    wse_lo_real0 = np.median(ens.stage[idx_real_0m, lo_win, n_g:], axis=0)[m_bin]
    wse_lo_casea = np.median(ens.stage[idx_case_a, lo_win, n_g:], axis=0)[m_bin]

    # Shade the two geomorphic differences between Case A and Real bed:
    # 1) Interior scour bowl (real bed deeper than projected line, ~140-230 km)
    # 2) Distal mouth-bar wedge (real bed shoaled +15 m above projected line, <120 km)
    xc = x_cell[m_cell]
    zr = zh_real_sm[m_cell]
    za = zh_case_a[m_cell]
    ax_bed.fill_between(xc, za, zr, where=(zr > za), color="#fde68a", alpha=0.45)
    ax_bed.fill_between(xc, zr, za, where=(za > zr), color="#bfdbfe", alpha=0.45)

    ax_bed.axhline(0.0, color="#cbd5e1", ls=":", lw=0.85)
    ax_bed.plot(xc, zr, color=c_real0, lw=1.75)
    ax_bed.plot(xc, za, color=c_casea, lw=1.75, ls="--")

    ax_bed.plot(xb, wse_hi_real0, color=c_real0, lw=1.6)
    ax_bed.plot(xb, wse_hi_casea, color=c_casea, lw=1.6, ls="--")
    ax_bed.plot(xb, wse_lo_real0, color=c_real0, lw=1.0, alpha=0.7)
    ax_bed.plot(xb, wse_lo_casea, color=c_casea, lw=1.0, ls="--", alpha=0.7)
    ax_bed.scatter([-10.4], [0.0], s=24, color="#0f172a", zorder=6)

    for xm_k, lm_k in [(513.4, "ORCS"), (381.4, "BR"), (177.6, "NOLA")]:
        ax_bed.axvline(xm_k, color="#f1f5f9", lw=0.8, zorder=0)
        ax_bed.text(xm_k - 4.0, 22.8, lm_k, fontsize=6.8, color="#64748b", rotation=90, va="top")

    ax_bed.text(355.0, 14.5, "Flood-crest WSE", fontsize=7.3, color=c_real0, fontweight="bold")
    ax_bed.text(445.0, 2.3, "Low-flow WSE", fontsize=7.0, color="#475569")
    ax_bed.annotate(
        "Mouth-bar wedge (+15 m\nabove normal grade)",
        xy=(45.0, -16.2),
        xytext=(250.0, -9.2),
        fontsize=6.9,
        color="#92400e",
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": "#b45309", "lw": 0.85},
    )
    ax_bed.annotate(
        "Real trough (-22.4 m)",
        xy=(175.0, -22.3),
        xytext=(550.0, -18.5),
        fontsize=7.1,
        color=c_real0,
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": c_real0, "lw": 0.85},
    )
    ax_bed.annotate(
        "Case A: normal grade\n(S = 4.8e-5 -> -25.5 m)",
        xy=(50.0, -22.8),
        xytext=(550.0, -25.8),
        fontsize=7.0,
        color=c_casea,
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": c_casea, "lw": 0.85},
    )

    ax_bed.set_xlim(575.0, -24.0)
    ax_bed.set_ylim(-27.8, 24.0)
    ax_bed.set_title("Bed & WSE (downstream fixed at 0 m)", fontsize=8.7, pad=4)
    ax_bed.set_ylabel("Elevation (m EGM2008)")
    ax_bed.set_xlabel("SWORD river distance (km)")
    ax_bed.text(-0.15, 1.06, "a", transform=ax_bed.transAxes, fontsize=10.5, fontweight="bold", va="top")

    # --- Panel b: Undivided mainstem velocity U(x) (495 -> 45 km) at Low Flow & Flood Crest ---
    m_main = (bin_km >= 45.0) & (bin_km <= 495.0)
    xm_u = bin_km[m_main]
    sm_u = rbf_weights(xm_u, xm_u, 8.0)

    u_hi_real0 = sm_u @ np.median(ens.velocity[idx_real_0m, hi_win, n_g:], axis=0)[m_main]
    u_hi_casea = sm_u @ np.median(ens.velocity[idx_case_a, hi_win, n_g:], axis=0)[m_main]
    u_lo_real0 = sm_u @ np.median(ens.velocity[idx_real_0m, lo_win, n_g:], axis=0)[m_main]
    u_lo_casea = sm_u @ np.median(ens.velocity[idx_case_a, lo_win, n_g:], axis=0)[m_main]

    ax_u.plot(xm_u, u_hi_real0, color=c_real0, lw=1.75)
    ax_u.plot(xm_u, u_hi_casea, color=c_casea, lw=1.75, ls="--")
    ax_u.plot(xm_u, u_lo_real0, color=c_real0, lw=1.2, alpha=0.78)
    ax_u.plot(xm_u, u_lo_casea, color=c_casea, lw=1.2, ls="--", alpha=0.78)

    ax_u.annotate(
        "Case A crest: peaks at 180 km,\nthen M1 drop (<150 km)",
        xy=(175.0, 1.78),
        xytext=(345.0, 1.88),
        fontsize=7.0,
        color=c_casea,
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": c_casea, "lw": 0.9},
    )
    ax_u.annotate(
        "Real bed crest: flat U (~1.4 m/s)\nall the way across trough",
        xy=(135.0, 1.38),
        xytext=(345.0, 1.06),
        fontsize=7.0,
        color=c_real0,
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": c_real0, "lw": 0.85},
    )
    ax_u.text(470.0, 0.42, "Low flow: M1 ponding on both beds", fontsize=7.0, color="#475569")

    ax_u.set_xlim(495.0, 35.0)
    ax_u.set_ylim(0.32, 2.08)
    ax_u.set_title("Cross-sectional velocity U (495 -> 45 km)", fontsize=8.7, pad=4)
    ax_u.set_ylabel("Velocity U (m/s)")
    ax_u.set_xlabel("SWORD river distance (km)")
    ax_u.text(-0.15, 1.06, "b", transform=ax_u.transAxes, fontsize=10.5, fontweight="bold", va="top")

    # --- Panel c: Flood-crest sand transport capacity (U / U_BR)^5 ---
    ref_band = (xm_u >= 360.0) & (xm_u <= 430.0)
    qs_real0 = (u_hi_real0 / float(np.median(u_hi_real0[ref_band]))) ** 5
    qs_casea = (u_hi_casea / float(np.median(u_hi_casea[ref_band]))) ** 5

    ax_qs.axhline(1.0, color="#cbd5e1", ls=":", lw=0.85)
    ax_qs.fill_between(
        xm_u, qs_real0, qs_casea, where=(qs_casea > qs_real0) & (xm_u >= 130.0), color="#bfdbfe", alpha=0.4
    )
    ax_qs.fill_between(
        xm_u, qs_casea, qs_real0, where=(qs_real0 > qs_casea) & (xm_u <= 150.0), color="#fde68a", alpha=0.45
    )
    ax_qs.plot(xm_u, qs_real0, color=c_real0, lw=1.75)
    ax_qs.plot(xm_u, qs_casea, color=c_casea, lw=1.75, ls="--")

    ax_qs.annotate(
        "Case A peak at 180 km\n(scours NOLA deeper)",
        xy=(178.0, 0.96),
        xytext=(355.0, 1.56),
        fontsize=7.0,
        color=c_casea,
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": c_casea, "lw": 0.85},
    )
    ax_qs.annotate(
        "Case A drops to 0.10x (<100 km)\n-> dumps sand to build mouth bar",
        xy=(60.0, 0.12),
        xytext=(275.0, 1.12),
        fontsize=7.0,
        color="#92400e",
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": "#b45309", "lw": 0.85},
    )
    ax_qs.text(350.0, 2.02, "Real bed: steady bypass across trough", fontsize=7.0, color=c_real0, fontweight="bold")

    ax_qs.set_xlim(495.0, 35.0)
    ax_qs.set_ylim(0.0, 2.30)
    ax_qs.set_title(r"Flood-crest sand capacity $(U / U_{\mathrm{BR}})^5$", fontsize=8.7, pad=4)
    ax_qs.set_ylabel("Relative sand capacity ratio")
    ax_qs.set_xlabel("SWORD river distance (km)")
    ax_qs.text(-0.15, 1.06, "c", transform=ax_qs.transAxes, fontsize=10.5, fontweight="bold", va="top")

    # --- Panels d-f: 168-day Unsteady Stage Hydrographs at Baton Rouge, New Orleans, Belle Chasse ---
    name_to_idx = {nm: i for i, (nm, _) in enumerate(MAINSTEM_GAUGES)}
    panels = [
        ("d", "baton_rouge", "Baton Rouge (381 km)"),
        ("e", "new_orleans", "New Orleans / Carrollton (178 km)"),
        ("f", "belle_chasse", "Belle Chasse (134 km)"),
    ]
    for col_i, (p_lbl, g_key, title_s) in enumerate(panels):
        ax = fig.add_subplot(gs[1, col_i])
        gi = name_to_idx[g_key]
        h_gulf = ens.stage[idx_real_gulf, :, gi]
        h_real0 = ens.stage[idx_real_0m, :, gi]
        h_casea = ens.stage[idx_case_a, :, gi]

        ax.plot(days, h_gulf, color=c_tides, lw=0.95, alpha=0.75, label="Real bed + real Gulf tide")
        ax.plot(days, h_real0, color=c_real0, lw=1.45, label="Real bed + fixed 0 m")
        ax.plot(days, h_casea, color=c_casea, lw=1.55, ls="--", label="Case A normal grade + 0 m")

        d_crest = float(np.max(h_casea[48:]) - np.max(h_real0[48:]))
        d_low = float(np.min(h_casea[48:]) - np.min(h_real0[48:]))
        ax.text(
            0.04,
            0.94,
            f"Case A Δcrest = {d_crest:+.2f} m\nCase A Δlow = {d_low:+.2f} m",
            transform=ax.transAxes,
            fontsize=7.1,
            color=c_casea,
            va="top",
            fontweight="bold",
        )
        if col_i == 0:
            ax.legend(loc="lower right", frameon=False, fontsize=6.6)
            ax.set_ylabel("Stage / WSE (m EGM2008)")
        ax.set_title(title_s, fontsize=8.7, pad=4)
        ax.set_xlim(0.0, float(days[-1]))
        ax.set_xlabel("Days since 2024-12-15")
        ax.text(-0.15, 1.06, p_lbl, transform=ax.transAxes, fontsize=10.5, fontweight="bold", va="top")

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def export_case_a_widget_json(baseline: CalibratedBaseline, suite: dict[str, Any], out_json: Path) -> None:
    ens: venant.EnsembleResult = suite["ens"]
    n_g = len(MAINSTEM_GAUGES)
    bin_km = baseline.forcing["bin_centers_km"]
    x_cell = baseline.geom.cell_x_km
    days = baseline.forcing["grid_times_s"] / DAY_S

    # Interpolate smoothed beds onto bin_km (580 -> -10 km)
    m_bin = bin_km <= 580.0
    xb = bin_km[m_bin]
    smooth_cell = rbf_weights(x_cell, x_cell, 6.0)
    zr_b = np.interp(xb, x_cell[::-1], (smooth_cell @ suite["zh_real"])[::-1])
    za_b = np.interp(xb, x_cell[::-1], suite["zh_case_a"][::-1])

    idx_real_gulf = ens.run_ids.index("real_bed_real_gulf")
    idx_real_0m = ens.run_ids.index("real_bed_fixed_0m")
    idx_case_a = ens.run_ids.index("case_a_normal_0m")

    sm_b = rbf_weights(xb, xb, 8.0)
    wins = {
        "low": slice(4 * 24, 11 * 24),
        "median": slice(55 * 24, 61 * 24),
        "crest": slice(136 * 24, 144 * 24),
    }
    profiles: dict[str, Any] = {}
    for k, sl in wins.items():
        profiles[k] = {
            "wse_real0": np.round(np.median(ens.stage[idx_real_0m, sl, n_g:], axis=0)[m_bin], 2).tolist(),
            "wse_casea": np.round(np.median(ens.stage[idx_case_a, sl, n_g:], axis=0)[m_bin], 2).tolist(),
            "u_real0": np.round(sm_b @ np.median(ens.velocity[idx_real_0m, sl, n_g:], axis=0)[m_bin], 3).tolist(),
            "u_casea": np.round(sm_b @ np.median(ens.velocity[idx_case_a, sl, n_g:], axis=0)[m_bin], 3).tolist(),
        }

    # Downsample hydrographs every 6 hours (673 samples) for fast interactive plotting
    step_h = 6
    name_to_idx = {nm: i for i, (nm, _) in enumerate(MAINSTEM_GAUGES)}
    gauges_out: dict[str, Any] = {}
    for g_key in ("baton_rouge", "donaldsonville", "new_orleans", "belle_chasse", "venice"):
        gi = name_to_idx[g_key]
        gauges_out[g_key] = {
            "real_gulf": np.round(ens.stage[idx_real_gulf, ::step_h, gi], 2).tolist(),
            "real_0m": np.round(ens.stage[idx_real_0m, ::step_h, gi], 2).tolist(),
            "case_a_0m": np.round(ens.stage[idx_case_a, ::step_h, gi], 2).tolist(),
        }

    payload = {
        "x_km": np.round(xb, 2).tolist(),
        "bed_real": np.round(zr_b, 2).tolist(),
        "bed_casea": np.round(za_b, 2).tolist(),
        "profiles": profiles,
        "days": np.round(days[::step_h], 2).tolist(),
        "gauges": gauges_out,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--backend", default="cpu-fp32", choices=("auto", "metal", "cpu", "cpu-fp32"))
    parser.add_argument("--widget-json", type=Path, default=None)
    parser.add_argument("--replot-only", action="store_true")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cache_npz = args.out_dir / "case_a_unsteady.npz"
    baseline = load_calibrated_baseline()
    if args.replot_only and cache_npz.exists():
        with np.load(cache_npz) as z:
            fake_ens = type(
                "CachedEns",
                (),
                {
                    "run_ids": [str(r) for r in z["run_ids"].tolist()],
                    "stage": z["stage"],
                    "velocity": z["velocity"],
                },
            )()
            suite = {
                "ens": fake_ens,
                "wall_s": float(z["wall_s"]),
                "s_upper_m_per_km": float(z["s_upper_m_per_km"]),
                "zh_real": z["zh_real"],
                "zh_case_a": z["zh_case_a"],
            }
    else:
        suite = run_case_a_suite(baseline, backend=args.backend)
        ens = suite["ens"]
        np.savez_compressed(
            cache_npz,
            run_ids=np.array(ens.run_ids),
            stage=ens.stage,
            velocity=ens.velocity,
            wall_s=suite["wall_s"],
            s_upper_m_per_km=suite["s_upper_m_per_km"],
            zh_real=suite["zh_real"],
            zh_case_a=suite["zh_case_a"],
        )

    out_png = args.out_dir / "case_a_normal_grade.png"
    out_pdf = args.out_dir / "case_a_normal_grade.pdf"
    render_case_a_figure(baseline, suite, out_png, out_pdf)
    if args.widget_json is not None:
        export_case_a_widget_json(baseline, suite, args.widget_json)
    print(f"Saved {out_png}", flush=True)


if __name__ == "__main__":
    main()
