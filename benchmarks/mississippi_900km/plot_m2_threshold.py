"""Discharge sweep on the existing calibrated Lower Mississippi bed to locate M1-to-M2 transition.

Sweeps steady mainstem discharge below ORCS from 5,000 to 70,000 m3/s on the existing calibrated
923-km bed (with downstream water surface fixed at 0.00 m EGM2008) to identify the exact
crossover discharge Q* where spatial velocity divergence flips from M1 ponding (dU/dx < 0)
to M2 convective acceleration (dU/dx > 0).
"""

from __future__ import annotations

import argparse
import copy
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
from benchmarks.mississippi_900km.model import build_network, rbf_weights  # noqa: E402

DEFAULT_OUT_DIR = REPO_ROOT / "bench-results/mississippi_900km/experiments/m2_threshold"


def sweep_existing_bed_discharges(baseline: CalibratedBaseline) -> dict[str, Any]:
    x = baseline.geom.cell_x_km
    ch = baseline.base_channels
    sm = rbf_weights(x, x, 10.0)

    hr_ref = 140 * 24
    f_base = copy.deepcopy(baseline.forcing)
    f_base["wse_pilots_east_egm08"] = np.zeros_like(f_base["wse_pilots_east_egm08"])

    # 19 discharge levels spanning 5,000 to 70,000 m3/s below ORCS
    scales = np.linspace(0.20, 2.72, 19)
    q_br_list: list[float] = []
    du_trough_list: list[float] = []
    du_sill_list: list[float] = []
    profiles: list[dict[str, Any]] = []

    w0 = ch["width"]
    ss = ch["side_slope"]
    sd = ch["storage_depth"]
    ssl = ch["storage_slope"]
    a_bf = sd * (w0 + ss * sd)
    w_bf = w0 + 2.0 * ss * sd
    s_comp = ss + 0.5 * ssl

    band_up = (x >= 280.0) & (x <= 370.0)
    band_tr = (x >= 120.0) & (x <= 210.0)
    band_si = (x >= 55.0) & (x <= 115.0)

    for sc in scales:
        f = copy.deepcopy(f_base)
        for key in (
            "q_arkansas_city",
            "q_upper_ungauged",
            "q_yazoo",
            "q_big_black",
            "q_homochitto",
            "q_orcc_outflow",
        ):
            f[key] = f[key] * float(sc)

        net = build_network(baseline.geom, f, baseline.phys_post)
        net.warm_start(t0=hr_ref * 3600.0)
        case = net.to_case()
        areas = np.asarray(case.initial["area"], dtype=np.float64)
        qs = np.asarray(case.initial["discharge"], dtype=np.float64)

        d = np.where(
            areas <= a_bf,
            (-w0 + np.sqrt(np.maximum(w0 * w0 + 4.0 * ss * areas, 0.0))) / np.maximum(2.0 * ss, 1e-9),
            sd
            + (-w_bf + np.sqrt(np.maximum(w_bf * w_bf + 4.0 * s_comp * (areas - a_bf), 0.0)))
            / np.maximum(2.0 * s_comp, 1e-9),
        )
        wse = ch["bed"] + d
        a_act = d * (w0 + ss * d)
        u_act = sm @ (qs / np.maximum(a_act, 1.0))

        q_br = float(np.median(qs[(x >= 150.0) & (x <= 380.0)]))
        u_up = float(np.median(u_act[band_up]))
        u_tr = float(np.median(u_act[band_tr]))
        u_si = float(np.median(u_act[band_si]))

        q_br_list.append(q_br)
        du_trough_list.append(u_tr - u_up)
        du_sill_list.append(u_si - u_up)
        profiles.append(
            {
                "q_br_m3s": q_br,
                "wse_m": wse,
                "u_ms": u_act,
                "u_up_ms": u_up,
                "u_tr_ms": u_tr,
                "u_si_ms": u_si,
            }
        )

    q_arr = np.asarray(q_br_list)
    du_tr_arr = np.asarray(du_trough_list)
    du_si_arr = np.asarray(du_sill_list)
    q_cross_trough = float(np.interp(0.0, du_tr_arr, q_arr))
    q_cross_sill = float(np.interp(0.0, du_si_arr, q_arr))

    return {
        "x_km": x,
        "z_hyd_smooth_m": rbf_weights(x, x, 6.0) @ ch["z_hyd_bed"],
        "q_br_m3s": q_arr,
        "du_trough_ms": du_tr_arr,
        "du_sill_ms": du_si_arr,
        "q_cross_trough_m3s": q_cross_trough,
        "q_cross_sill_m3s": q_cross_sill,
        "profiles": profiles,
    }


def render_m2_threshold_figure(sweep: dict[str, Any], out_png: Path, out_pdf: Path) -> None:
    """Render 2-panel Tufte-minimal figure of the M1 -> M2 discharge crossover on the existing bed."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 8.8,
            "axes.labelsize": 9.0,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.8,
            "pdf.fonttype": 42,
        }
    )

    fig = plt.figure(figsize=(10.6, 4.4), facecolor="white")
    gs = fig.add_gridspec(1, 2, wspace=0.25)
    ax_u = fig.add_subplot(gs[0, 0])
    ax_phase = fig.add_subplot(gs[0, 1])

    x = sweep["x_km"]
    m_main = (x >= 45.0) & (x <= 485.0)
    xm = x[m_main]
    q_arr = sweep["q_br_m3s"]

    # Pick 5 clean target discharges across the fan
    targets = [
        (10_500.0, "#64748b", "--", 1.3, "10.3k m³/s (M1 ponding)"),
        (20_600.0, "#2563eb", "--", 1.4, "20.6k m³/s (mean flow, M1)"),
        (34_200.0, "#111827", "-", 2.1, "34.3k m³/s (crossover ≈ Bonnet Carré cap)"),
        (46_500.0, "#d97706", "-", 1.6, "46.9k m³/s (un-diverted Project Flood, M2)"),
        (63_000.0, "#dc2626", "-", 1.75, "63.1k m³/s (1927-scale megaflood, strong M2)"),
    ]

    for q_t, col, ls, lw, _ in targets:
        idx = int(np.argmin(np.abs(q_arr - q_t)))
        prof = sweep["profiles"][idx]
        ax_u.plot(xm, prof["u_ms"][m_main], color=col, ls=ls, lw=lw)

    # Direct labels placed strictly in open whitespace
    ax_u.text(340.0, 2.41, "63k m³/s: strong M2 acceleration", fontsize=7.3, color="#dc2626", fontweight="bold")
    ax_u.text(
        98.0,
        2.09,
        "48k m³/s: M2 onset\n(Project Flood)",
        fontsize=7.0,
        color="#d97706",
        fontweight="bold",
        ha="center",
        va="center",
    )
    ax_u.annotate(
        "~33.3k m³/s (1.17M cfs): flat U (M1/M2 boundary)",
        xy=(165.0, 1.50),
        xytext=(318.0, 1.27),
        fontsize=7.2,
        color="#111827",
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": "#111827", "lw": 0.9},
    )
    ax_u.text(245.0, 0.82, "19.6k m³/s: M1 deceleration", fontsize=7.1, color="#2563eb")
    ax_u.text(245.0, 0.30, "8.8k m³/s: deep M1 ponding", fontsize=7.1, color="#64748b")

    ax_u.set_xlim(485.0, 35.0)
    ax_u.set_ylim(0.20, 2.62)
    ax_u.set_title("Velocity $U(x)$ on existing bed across discharge", fontsize=8.9, pad=5)
    ax_u.set_ylabel("Active-channel velocity $U$ (m/s)")
    ax_u.set_xlabel("SWORD river distance from mouth (km)")
    ax_u.text(-0.13, 1.06, "a", transform=ax_u.transAxes, fontsize=10.5, fontweight="bold", va="top")

    # --- Panel b: M1 <-> M2 Phase Curve (Delta U vs Q_BR) ---
    q_k = q_arr / 1_000.0
    du_tr = sweep["du_trough_ms"]
    du_si = sweep["du_sill_ms"]
    q_star_k = sweep["q_cross_trough_m3s"] / 1_000.0
    q_star_cfs = sweep["q_cross_trough_m3s"] * 35.3147 / 1e6

    ax_phase.axhline(0.0, color="#94a3b8", ls=":", lw=1.0)
    ax_phase.fill_between(q_k, du_tr, 0.0, where=(du_tr <= 0.0), color="#dbeafe", alpha=0.45)
    ax_phase.fill_between(q_k, 0.0, du_tr, where=(du_tr >= 0.0), color="#fed7aa", alpha=0.45)

    ax_phase.plot(q_k, du_tr, color="#111827", lw=1.9)
    ax_phase.plot(q_k, du_si, color="#c2410c", lw=1.5, ls="--")
    ax_phase.scatter([q_star_k], [0.0], s=38, color="#dc2626", zorder=6)

    # Vertical benchmark discharges
    for q_mark, lbl_m, y_txt in [
        (20.0, "Mean annual\n(20k)", 0.83),
        (35.4, "2025 crest &\nBonnet Carré cap\n(35.4k = 1.25M cfs)", -0.18),
        (46.5, "Un-diverted\nProject Flood", 0.83),
    ]:
        ax_phase.axvline(q_mark, color="#e2e8f0", lw=0.85, zorder=0)
        ax_phase.text(q_mark + 0.7, y_txt, lbl_m, fontsize=6.8, color="#475569", va="top")

    ax_phase.text(7.2, -0.13, "M1 backwater\n(decelerating)", fontsize=7.5, color="#1d4ed8", fontweight="bold")
    ax_phase.text(
        53.0, 0.10, "M2 drawdown\n(accelerating /\nbed scour)", fontsize=7.5, color="#c2410c", fontweight="bold"
    )
    ax_phase.annotate(
        "Into sill (85 km)",
        xy=(58.5, 0.61),
        xytext=(52.5, 0.58),
        fontsize=7.0,
        color="#c2410c",
        fontweight="bold",
        ha="right",
        arrowprops={"arrowstyle": "->", "color": "#c2410c", "lw": 0.85},
    )
    ax_phase.annotate(
        "Into trough (165 km)",
        xy=(61.0, 0.44),
        xytext=(54.5, 0.30),
        fontsize=7.0,
        color="#111827",
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": "#111827", "lw": 0.85},
    )

    ax_phase.set_xlim(5.0, 71.5)
    ax_phase.set_ylim(-0.44, 0.88)
    ax_phase.set_title(
        f"M1 → M2 crossover at $Q^*$ ≈ {q_star_k:.1f}k m³/s ({q_star_cfs:.2f}M cfs)", fontsize=8.9, pad=5
    )
    ax_phase.set_ylabel("Downstream $\\Delta U = U_{\\mathrm{lower}} - U_{\\mathrm{upper}}$ (m/s)")
    ax_phase.set_xlabel("Mainstem discharge below ORCS (10³ m³/s)")
    ax_phase.text(-0.13, 1.06, "b", transform=ax_phase.transAxes, fontsize=10.5, fontweight="bold", va="top")

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def export_slider_json(sweep: dict[str, Any], out_json: Path) -> None:
    x = sweep["x_km"]
    mask = (x >= -10.5) & (x <= 510.0)
    idx = np.where(mask)[0][::4]
    payload = {
        "x_km": np.round(x[idx], 1).tolist(),
        "bed_m": np.round(sweep["z_hyd_smooth_m"][idx], 2).tolist(),
        "q_cross_m3s": round(sweep["q_cross_trough_m3s"]),
        "q_list": [round(float(q)) for q in sweep["q_br_m3s"]],
        "du_trough": np.round(sweep["du_trough_ms"], 3).tolist(),
        "du_sill": np.round(sweep["du_sill_ms"], 3).tolist(),
        "wse": [np.round(p["wse_m"][idx], 2).tolist() for p in sweep["profiles"]],
        "u": [np.round(p["u_ms"][idx], 3).tolist() for p in sweep["profiles"]],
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
    out_png = args.out_dir / "existing_bed_m2_threshold.png"
    out_pdf = args.out_dir / "existing_bed_m2_threshold.pdf"
    render_m2_threshold_figure(sweep, out_png, out_pdf)
    if args.widget_json is not None:
        export_slider_json(sweep, args.widget_json)
    print(
        f"Crossover Q* (trough) = {sweep['q_cross_trough_m3s']:,.0f} m3/s "
        f"({sweep['q_cross_trough_m3s'] * 35.3147 / 1e6:.2f}M cfs) | "
        f"Q* (sill) = {sweep['q_cross_sill_m3s']:,.0f} m3/s | Saved {out_png}"
    )


if __name__ == "__main__":
    main()
