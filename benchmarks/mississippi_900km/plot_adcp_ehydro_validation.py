"""Render 3-panel non-circular field validation of coastal backwater M1->M2 crossover and trough bed breathing.

Uses zero SWOT water-surface elevations and zero calibrated cross-sections in the observational marks:
  - Panel a: Direct boat-mounted USGS ADCP cross-sectional velocity contrast (U_lower - U_upper) / U_upper
             across 4 paired upper-reach vs. scour-trough gauge corridors (Lower Mississippi, Alabama,
             Apalachicola, Sacramento; N = 1,461 visits) compared with 1D Saint-Venant predictions.
  - Panel b: Stage-controlled boat-ADCP live cross-sectional bed-elevation anomaly dz_b = -(A_ADCP - A_static(eta))/W
             across N = 303 visits at USGS 07374525 Belle Chasse (km 134), bounding static-bed area error (<2%).
  - Panel c: Co-registered 6-epoch USACE eHydro 3x3-ft multibeam bed-elevation change dz_b(t) (~400,000 matched
             LWRP07 soundings per survey in New Orleans Harbor Sheet 3, ~km 145) across the Oct 2024 - Oct 2025
             flood cycle, capturing winter M1 sand-sheet infill (+0.75 m) and May 2025 crest evacuation (-1.98 m).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")

import matplotlib.dates as mdates
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_VAL_JSON = REPO_ROOT / "bench-results/multi_river_m2/inputs/adcp_ehydro_validation.json"
DEFAULT_EHYDRO_JSON = REPO_ROOT / "bench-results/multi_river_m2/inputs/ehydro_2025_multibeam_series.json"
DEFAULT_COMPACT_JSON = Path(
    os.environ.get(
        "VENANT_MULTI_RIVER_COMPACT_JSON",
        str(REPO_ROOT / "bench-results/multi_river_m2/multi_river_12_compact.json"),
    )
)
DEFAULT_OUT_DIR = REPO_ROOT / "bench-results/multi_river_m2/figures"


def bin_paired_adcp_velocity_ratio(
    up_visits: list[dict[str, Any]],
    lo_visits: list[dict[str, Any]],
    q_bf: float,
    q_bins_norm: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute quantile-binned active-channel (U_lo - U_up) / U_up across normalized discharge bins."""
    w_up_all = np.array([float(v["w_m"]) for v in up_visits], dtype=np.float64)
    w_lo_all = np.array([float(v["w_m"]) for v in lo_visits], dtype=np.float64)
    w_up_lim = 1.60 * float(np.median(w_up_all))
    w_lo_lim = 1.60 * float(np.median(w_lo_all))

    up_keep = [v for v in up_visits if float(v["w_m"]) <= w_up_lim]
    lo_keep = [v for v in lo_visits if float(v["w_m"]) <= w_lo_lim]

    up_q = np.array([float(v["q_ref_m3s"]) / q_bf for v in up_keep], dtype=np.float64)
    up_u = np.array([float(v["u_ms"]) for v in up_keep], dtype=np.float64)
    lo_q = np.array([float(v["q_ref_m3s"]) / q_bf for v in lo_keep], dtype=np.float64)
    lo_u = np.array([float(v["u_ms"]) for v in lo_keep], dtype=np.float64)

    q_mid: list[float] = []
    r_med: list[float] = []
    r_lo: list[float] = []
    r_hi: list[float] = []

    for b0, b1 in zip(q_bins_norm[:-1], q_bins_norm[1:]):
        mu = (up_q >= b0) & (up_q < b1) & (up_u > 0.08)
        ml = (lo_q >= b0) & (lo_q < b1) & (lo_u > 0.05)
        if int(np.sum(mu)) >= 3 and int(np.sum(ml)) >= 3:
            uu_50 = float(np.median(up_u[mu]))
            ul_25, ul_50, ul_75 = (float(np.percentile(lo_u[ml], p)) for p in (25, 50, 75))
            uu_25, uu_75 = (float(np.percentile(up_u[mu], p)) for p in (25, 75))
            rel_50 = (ul_50 - uu_50) / uu_50
            # Propagate half-IQR spread of upper & lower velocity distributions
            sig_ul = 0.5 * (ul_75 - ul_25) / uu_50
            sig_uu = 0.5 * (uu_75 - uu_25) * (ul_50 / (uu_50**2))
            half_iqr = float(np.hypot(sig_ul, sig_uu))
            qc = 0.5 * (float(np.median(up_q[mu])) + float(np.median(lo_q[ml])))
            q_mid.append(qc)
            r_med.append(rel_50)
            r_lo.append(rel_50 - half_iqr)
            r_hi.append(rel_50 + half_iqr)

    return np.asarray(q_mid), np.asarray(r_med), np.asarray(r_lo), np.asarray(r_hi)


def render_validation_figure(
    val_data: dict[str, Any],
    eh_data: dict[str, Any],
    comp_data: dict[str, Any],
    out_png: Path,
    out_pdf: Path,
) -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 8.0,
            "axes.labelsize": 8.4,
            "xtick.labelsize": 7.4,
            "ytick.labelsize": 7.4,
            "axes.linewidth": 0.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    fig = plt.figure(figsize=(13.2, 4.15), dpi=300)
    gs = gridspec.GridSpec(
        1,
        4,
        figure=fig,
        width_ratios=[1.08, 1.02, 0.11, 1.15],
        wspace=0.27,
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[0, 3])

    for ax in (ax_a, ax_b, ax_c):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    by_site = {s["site_no"]: s for s in val_data["sites"]}
    comp_map = {r["slug"]: r for r in comp_data["rivers"]}

    # ------------------------------------------------------------------
    # Panel a: Direct boat-ADCP velocity contrast across 4 rivers
    # ------------------------------------------------------------------
    ax_a.axhline(0.0, color="#334155", lw=0.85, ls="--", zorder=1)
    ax_a.axvline(1.0, color="#64748b", lw=0.75, ls=":", zorder=1)
    ax_a.text(
        1.42,
        0.03,
        "$M_2$ ($U_{\\mathrm{lower}} > U_{\\mathrm{upper}}$)",
        fontsize=6.1,
        color="#1e3a8a",
        ha="right",
        va="bottom",
    )
    ax_a.text(
        1.42,
        -0.03,
        "$M_1$ ($U_{\\mathrm{lower}} < U_{\\mathrm{upper}}$)",
        fontsize=6.1,
        color="#64748b",
        ha="right",
        va="top",
    )

    pairs = [
        (
            "mississippi",
            "Mississippi (BR vs. Belle Chasse, $N=656$)",
            by_site["07374000"]["visits"],
            by_site["07374525"]["visits"],
            "#0f172a",
            "o",
            np.array([0.10, 0.32, 0.50, 0.68, 0.86, 1.15]),
            True,
        ),
        (
            "alabama",
            "Alabama (Claiborne vs. Choctaw Bl., $N=104$)",
            [*by_site["02428401"]["visits"], *by_site["02429500"]["visits"]],
            by_site["02429540"]["visits"],
            "#1d4ed8",
            "s",
            np.array([0.04, 0.16, 0.35, 0.72, 1.35]),
            True,
        ),
        (
            "apalachicola",
            "Apalachicola (Blountstown vs. Wewa., $N=233$)",
            by_site["02358700"]["visits"],
            by_site["02358754"]["visits"],
            "#0f766e",
            "^",
            np.array([0.10, 0.30, 0.52, 0.78, 1.15]),
            True,
        ),
        (
            "apalachicola",
            "Apalachicola (Blountstown vs. Sumatra, $N=261$)",
            by_site["02358700"]["visits"],
            by_site["02359170"]["visits"],
            "#b45309",
            "D",
            np.array([0.10, 0.30, 0.52, 0.78, 1.15]),
            False,
        ),
    ]

    for slug, label, v_up, v_lo, col, mk, bins, draw_model in pairs:
        r = comp_map[slug]
        q_bf = float(r["q_bf"])
        if draw_model:
            qg_norm = np.asarray(r["q_grid"], dtype=np.float64) / q_bf
            rdu_mod = np.asarray(r["rel_du_grid"], dtype=np.float64)
            keep_m = qg_norm <= 1.42
            ax_a.plot(qg_norm[keep_m], rdu_mod[keep_m], color=col, lw=0.95, ls="--", alpha=0.50, zorder=2)

        qm, rm, rlo, rhi = bin_paired_adcp_velocity_ratio(v_up, v_lo, q_bf, bins)
        if len(qm) > 0:
            yerr = np.vstack([rm - rlo, rhi - rm])
            ax_a.errorbar(
                qm,
                rm,
                yerr=yerr,
                fmt=mk,
                ms=4.8,
                color=col,
                ecolor=col,
                elinewidth=0.9,
                capsize=1.8,
                alpha=0.92,
                lw=1.2,
                linestyle="-",
                label=label,
                zorder=4,
            )

    ax_a.set_xlim(0.0, 1.45)
    ax_a.set_ylim(-0.56, 0.44)
    ax_a.legend(frameon=False, fontsize=5.85, loc="upper left", labelspacing=0.22, handletextpad=0.35)
    ax_a.set_xlabel("Normalized discharge $Q / Q_{\\mathrm{bf}}$")
    ax_a.set_ylabel("In-situ boat-ADCP $\\Delta U_{\\mathrm{ADCP}} / U_{\\mathrm{ADCP,upper}}$")
    ax_a.text(-0.17, 1.05, "a", transform=ax_a.transAxes, fontsize=10.5, fontweight="bold", va="top")

    # ------------------------------------------------------------------
    # Panel b: Stage-controlled live ADCP bed anomaly at Belle Chasse
    # ------------------------------------------------------------------
    bc = by_site["07374525"]
    pts_bc = bc["scour"]["points"]
    q_bf_ms = float(comp_map["mississippi"]["q_bf"])
    q_bc = np.array([float(p["q_m3s"]) / q_bf_ms for p in pts_bc], dtype=np.float64)
    dz_bc = np.array([float(p["dz_bed_m"]) for p in pts_bc], dtype=np.float64)
    h_med_bc = float(bc["h_p50_m"])  # 21.1 m

    ax_b.axhline(0.0, color="#334155", lw=0.85, ls="--", zorder=1)
    ax_b.axvline(1.01, color="#1d4ed8", lw=0.8, ls=":", zorder=1)
    ax_b.axvline(1.06, color="#b91c1c", lw=0.9, ls="-.", zorder=1)
    ax_b.axhspan(-0.63, 0.63, color="#f1f5f9", alpha=0.85, zorder=0)
    ax_b.text(
        0.05, 0.56, "$\\pm 3\\%$ wetted-area band ($H = 21.1$ m)", fontsize=5.9, color="#475569", ha="left", va="top"
    )

    ax_b.scatter(
        q_bc,
        dz_bc,
        s=13,
        color="#64748b",
        alpha=0.38,
        edgecolors="none",
        label="Belle Chasse boat ADCP ($N=303$)",
        zorder=2,
    )

    # Quantile bins of live bed elevation anomaly
    bc_bins = np.array([0.08, 0.30, 0.48, 0.66, 0.85, 1.12])
    bq_m, bdz_50, bdz_25, bdz_75 = [], [], [], []
    for b0, b1 in zip(bc_bins[:-1], bc_bins[1:]):
        m = (q_bc >= b0) & (q_bc < b1)
        if int(np.sum(m)) >= 8:
            bq_m.append(float(np.median(q_bc[m])))
            bdz_25.append(float(np.percentile(dz_bc[m], 25)))
            bdz_50.append(float(np.median(dz_bc[m])))
            bdz_75.append(float(np.percentile(dz_bc[m], 75)))
    bq_arr = np.asarray(bq_m)
    b50_arr = np.asarray(bdz_50)
    ax_b.errorbar(
        bq_arr,
        b50_arr,
        yerr=np.vstack([b50_arr - np.asarray(bdz_25), np.asarray(bdz_75) - b50_arr]),
        fmt="o-",
        ms=5.2,
        color="#0f172a",
        ecolor="#0f172a",
        elinewidth=1.0,
        capsize=2.2,
        lw=1.35,
        label="Binned median & IQR ($-0.20$ m at $Q_{\\mathrm{bf}}$)",
        zorder=4,
    )
    ax_b.text(
        1.04,
        -1.28,
        "Bonnet Carré\ncap ($1.06\\,Q_{\\mathrm{bf}}$)",
        fontsize=5.85,
        color="#b91c1c",
        ha="right",
        va="bottom",
    )

    ax_b.set_xlim(0.02, 1.16)
    ax_b.set_ylim(-1.40, 1.40)
    ax_b.set_xlabel("Lower Mississippi discharge $Q / Q_{\\mathrm{bf}}$")
    ax_b.set_ylabel("Stage-controlled ADCP bed shift $\\Delta z_b$ (m)")
    ax_b.legend(frameon=False, fontsize=5.95, loc="lower left", labelspacing=0.22, handletextpad=0.35)
    ax_b.text(-0.18, 1.05, "b", transform=ax_b.transAxes, fontsize=10.5, fontweight="bold", va="top")

    # Twin right axis showing equivalent % cross-sectional area perturbation (-dz / 21.1 m * 100)
    ax_b_pct = ax_b.twinx()
    ax_b_pct.spines["top"].set_visible(False)
    ax_b_pct.set_ylim(-1.40, 1.40)
    pct_ticks = np.array([-6.0, -3.0, 0.0, 3.0, 6.0])
    ax_b_pct.set_yticks(-pct_ticks * h_med_bc / 100.0)
    ax_b_pct.set_yticklabels([f"{p:+.0f}%" for p in pct_ticks], fontsize=6.9, color="#475569")
    ax_b_pct.set_ylabel("Live scour $\\Delta A / A_{\\mathrm{static}}$ (%)", fontsize=7.6, color="#475569")

    # ------------------------------------------------------------------
    # Panel c: 6-epoch repeat USACE eHydro 3x3-ft multibeam bed breathing
    # ------------------------------------------------------------------
    ms_eh = eh_data["mississippi_mr56_no3"]
    dates = [pd.Timestamp(r["date"]) for r in ms_eh]
    dz_all = np.array([float(r["dz_p50_m"]) for r in ms_eh], dtype=np.float64)
    dz_core = np.array([float(r["dz_thalweg_p50_m"]) for r in ms_eh], dtype=np.float64)
    q_eh_norm = np.array([float(r["q_m3s"]) / q_bf_ms for r in ms_eh], dtype=np.float64)

    ax_c.axhline(0.0, color="#334155", lw=0.85, ls="--", zorder=1)

    # Background discharge normalized trace on twin axis
    ax_cq = ax_c.twinx()
    ax_cq.spines["top"].set_visible(False)
    ax_cq.fill_between(dates, 0.0, q_eh_norm, color="#93c5fd", alpha=0.18, zorder=0)
    ax_cq.plot(dates, q_eh_norm, color="#3b82f6", lw=0.95, ls=":", alpha=0.80, zorder=1)
    ax_cq.set_ylim(0.0, 1.35)
    ax_cq.set_yticks([0.0, 0.5, 1.0])
    ax_cq.set_yticklabels(["0", "0.5", "1.0"], fontsize=6.9, color="#2563eb")
    ax_cq.set_ylabel("Survey-day $Q / Q_{\\mathrm{bf}}$", fontsize=7.6, color="#2563eb")

    ax_c.plot(
        dates,
        dz_all,
        "o-",
        ms=5.0,
        lw=1.35,
        color="#334155",
        label="Full trough ($z_0 \\leq -10$ m, $N\\approx 3.9\\times 10^5$)",
        zorder=4,
    )
    ax_c.plot(
        dates,
        dz_core,
        "D-",
        ms=5.2,
        lw=1.5,
        color="#1d4ed8",
        label="Deep thalweg ($z_0 \\leq -15$ m, $-1.98$ m flush)",
        zorder=5,
    )

    # Direct physical phase annotations
    ax_c.annotate(
        "Winter $M_1$ infill\n($+0.75$ m, SWOT C25/26)",
        xy=(dates[1], float(dz_core[1])),
        xytext=(dates[0] - pd.Timedelta(days=6), 1.05),
        fontsize=5.9,
        color="#0f172a",
        arrowprops={"arrowstyle": "->", "lw": 0.65, "color": "#475569"},
        ha="left",
        va="center",
    )
    ax_c.annotate(
        "Crest evacuation\n($-1.98$ m, SWOT C31/32)",
        xy=(dates[4], float(dz_core[4])),
        xytext=(dates[3] - pd.Timedelta(days=18), -1.48),
        fontsize=5.9,
        color="#1e3a8a",
        arrowprops={"arrowstyle": "->", "lw": 0.65, "color": "#1d4ed8"},
        ha="center",
        va="top",
    )

    ax_c.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    ax_c.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
    ax_c.set_ylim(-1.95, 1.76)
    ax_c.legend(frameon=False, fontsize=5.8, loc="upper right", labelspacing=0.22, handletextpad=0.35)
    ax_c.set_xlabel("USACE eHydro multibeam survey date (NO Harbor Sheet 3)")
    ax_c.set_ylabel("Co-registered LWRP07 bed change $\\Delta z_b$ (m)")
    ax_c.text(-0.17, 1.05, "c", transform=ax_c.transAxes, fontsize=10.5, fontweight="bold", va="top")

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--val-json", type=Path, default=DEFAULT_VAL_JSON)
    parser.add_argument("--ehydro-json", type=Path, default=DEFAULT_EHYDRO_JSON)
    parser.add_argument("--compact-json", type=Path, default=DEFAULT_COMPACT_JSON)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    for path, label, flag, env_var in (
        (args.val_json, "ADCP validation JSON", "--val-json", None),
        (args.ehydro_json, "eHydro multibeam series JSON", "--ehydro-json", None),
        (
            args.compact_json,
            "Multi-river compact JSON",
            "--compact-json",
            "VENANT_MULTI_RIVER_COMPACT_JSON",
        ),
    ):
        if not path.exists():
            hint = f"Pass {flag} or set {env_var}." if env_var else f"Pass {flag}."
            raise FileNotFoundError(f"{label} not found: {path}. {hint}")

    val_data = json.loads(args.val_json.read_text(encoding="utf-8"))
    eh_data = json.loads(args.ehydro_json.read_text(encoding="utf-8"))
    comp_data = json.loads(args.compact_json.read_text(encoding="utf-8"))

    render_validation_figure(
        val_data,
        eh_data,
        comp_data,
        args.out_dir / "adcp_ehydro_validation.png",
        args.out_dir / "adcp_ehydro_validation.pdf",
    )
    print(f"Saved non-circular ADCP + repeat-eHydro validation figure to {args.out_dir / 'adcp_ehydro_validation.png'}")


if __name__ == "__main__":
    main()
