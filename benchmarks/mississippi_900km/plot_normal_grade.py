"""Visual comparison of normal-grade Mississippi bed counterfactuals under fixed 0 m sea level.

Solves 1D steady Saint-Venant GVF (`venant.Network.warm_start`) across the calibrated 923-km
Lower Mississippi at low, median, and flood-crest discharges with downstream water surface
pinned strictly at 0.00 m EGM2008, comparing:
  1. Calibrated modern bed (-23.7 m backwater scour trough + -10.4 m mouth bar)
  2. Upper-river normal grade (S_0 = 4.83e-5) projected straight seaward to the coast
  3. Planar delta grade (S_0 = 2.01e-5) from ORCS (513 km) to a normal-depth mouth (-10.6 m)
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

import venant  # noqa: E402
from benchmarks.mississippi_900km.experiments import (  # noqa: E402
    CalibratedBaseline,
    load_calibrated_baseline,
)
from benchmarks.mississippi_900km.model import rbf_weights  # noqa: E402

DEFAULT_OUT_DIR = REPO_ROOT / "bench-results/mississippi_900km/experiments/normal_grade"


def fill_channel_preserving_top_width(
    baseline: CalibratedBaseline,
    target_z_hyd_m: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Adjust trapezoid invert and bottom width to hit target_z_hyd_m while keeping W_50 bank width fixed."""
    bed0 = baseline.base_channels["bed"]
    w0_0 = baseline.base_channels["width"]
    ss_0 = baseline.base_channels["side_slope"]
    sd_0 = baseline.base_channels["storage_depth"]
    z_bankfull = bed0 + sd_0

    wse50 = baseline.geom.wse_p50_m
    d0 = np.maximum(wse50 - bed0, 2.5)
    w_top50 = w0_0 + 2.0 * ss_0 * d0

    h_target = np.maximum(wse50 - np.asarray(target_z_hyd_m, dtype=np.float64), 3.0)
    ss_eff = np.minimum(ss_0, 0.20 * w_top50 / h_target)
    disc = np.maximum(w_top50 * w_top50 - 4.0 * ss_eff * w_top50 * h_target, 0.0)
    d_new = np.where(
        ss_eff > 1e-6,
        (w_top50 - np.sqrt(disc)) / np.maximum(2.0 * ss_eff, 1e-12),
        h_target,
    )
    bed_new = wse50 - d_new
    w0_new = np.maximum(w_top50 - 2.0 * ss_eff * d_new, 100.0)
    sd_new = np.maximum(z_bankfull - bed_new, 2.5)
    return bed_new, w0_new, ss_eff, sd_new


def solve_steady_profile_fixed_sea_level(
    baseline: CalibratedBaseline,
    *,
    bed_m: np.ndarray,
    width_m: np.ndarray,
    side_slope: np.ndarray,
    storage_depth_m: np.ndarray,
    hour_idx: int,
    downstream_wse_m: float = 0.0,
) -> dict[str, np.ndarray]:
    """Solve exact 1D steady Saint-Venant GVF across 923 km with fixed downstream sea level."""
    f = baseline.forcing
    phys = baseline.phys_post
    ssl = baseline.base_channels["storage_slope"]
    manning = baseline.base_channels["manning"]

    net = venant.Network()
    net.add_reach(
        "mississippi",
        dx=baseline.geom.dx_m,
        bed=bed_m,
        width=width_m,
        side_slope=side_slope,
        manning=manning,
        storage_depth=storage_depth_m,
        storage_slope=ssl,
        initial_stage=np.maximum(baseline.geom.wse_p50_m, bed_m + 3.0),
    )

    q_ark = float(phys["ark_inflow_scale"]) * float(f["q_arkansas_city"][hour_idx])
    q_ung = float(phys["upper_gain_scale"]) * float(f["q_upper_ungauged"][hour_idx])
    q_yaz = float(f["q_yazoo"][hour_idx])
    q_bb = float(f["q_big_black"][hour_idx])
    q_hom = float(f["q_homochitto"][hour_idx])
    q_orcc = float(phys["orcc_scale"]) * float(f["q_orcc_outflow"][hour_idx])

    net.add_pulse_boundary("mississippi", "left", "discharge", base=q_ark)
    net.add_pulse_boundary("mississippi", "right", "stage", base=downstream_wse_m)

    net.add_lateral_pulse(
        "mississippi",
        base=q_ung,
        start_m=(912.14 - 890.0) * 1e3,
        end_m=(912.14 - 400.0) * 1e3,
        name="ungauged",
    )
    net.add_lateral_pulse("mississippi", base=q_yaz, distance_m=(912.14 - 726.0) * 1e3, name="yazoo")
    net.add_lateral_pulse("mississippi", base=q_bb, distance_m=(912.14 - 675.0) * 1e3, name="big_black")
    net.add_lateral_pulse("mississippi", base=q_hom, distance_m=(912.14 - 555.0) * 1e3, name="homochitto")
    net.add_lateral_pulse("mississippi", base=-q_orcc, distance_m=(912.14 - 513.4) * 1e3, name="orcc")

    q_below_orcs = max(q_ark + q_ung + q_yaz + q_bb + q_hom - q_orcc, 1000.0)
    net.add_lateral_pulse(
        "mississippi",
        base=-float(phys["f_upper_delta"]) * q_below_orcs,
        start_m=(912.14 - 50.0) * 1e3,
        end_m=(912.14 - 18.0) * 1e3,
        name="upper_delta",
    )
    net.add_lateral_pulse(
        "mississippi",
        base=-float(phys["f_lower_delta"]) * q_below_orcs,
        start_m=(912.14 - 15.0) * 1e3,
        end_m=(912.14 - 2.0) * 1e3,
        name="lower_delta",
    )

    net.warm_start()
    case = net.to_case()
    areas = np.asarray(case.initial["area"], dtype=np.float64)
    qs = np.asarray(case.initial["discharge"], dtype=np.float64)

    a_bf = storage_depth_m * (width_m + side_slope * storage_depth_m)
    w_bf = width_m + 2.0 * side_slope * storage_depth_m
    s_comp = side_slope + 0.5 * ssl
    d = np.where(
        areas <= a_bf,
        (-width_m + np.sqrt(np.maximum(width_m * width_m + 4.0 * side_slope * areas, 0.0)))
        / np.maximum(2.0 * side_slope, 1e-12),
        storage_depth_m
        + (-w_bf + np.sqrt(np.maximum(w_bf * w_bf + 4.0 * s_comp * (areas - a_bf), 0.0)))
        / np.maximum(2.0 * s_comp, 1e-12),
    )
    wse = bed_m + d
    a_active = d * (width_m + side_slope * d)
    w_active = width_m + 2.0 * side_slope * d
    h_hyd = a_active / np.maximum(w_active, 1.0)
    u_active = qs / np.maximum(a_active, 1.0)
    froude = np.abs(u_active) / np.sqrt(9.80665 * np.maximum(h_hyd, 0.1))

    # Smooth 8-km reach-scale velocity & sand capacity to separate backwater trend from 1-km bar riffles
    smooth = rbf_weights(baseline.geom.cell_x_km, baseline.geom.cell_x_km, 8.0)
    u_smooth = smooth @ u_active
    x = baseline.geom.cell_x_km
    # Normalize relative to the Baton Rouge / St. Francisville reach entrance (360..440 km, below ORCS)
    u_ref = float(np.median(u_smooth[(x >= 360.0) & (x <= 440.0)]))
    qs_ratio = (np.maximum(u_smooth, 0.05) / max(u_ref, 0.1)) ** 5

    return {
        "wse_m": wse,
        "depth_m": d,
        "h_hyd_m": h_hyd,
        "discharge_m3s": qs,
        "u_raw_ms": u_active,
        "u_smooth_ms": u_smooth,
        "froude": froude,
        "sand_cap_ratio": qs_ratio,
    }


def compute_all_profiles(baseline: CalibratedBaseline) -> dict[str, Any]:
    x = baseline.geom.cell_x_km
    zh_base = baseline.base_channels["z_hyd_bed"]

    # Fit upper-river normal bed slope (450..850 km, upstream of coastal backwater zone)
    m_up = (x >= 450.0) & (x <= 850.0)
    s_up, _ = np.polyfit(x[m_up], zh_base[m_up], 1)  # 0.0483 m/km

    z_513 = float(np.interp(513.0, x[::-1], zh_base[::-1]))
    taper = 1.0 / (1.0 + np.exp((x - 513.0) / 10.0))

    # Case A: Upper normal grade projected straight seaward to coast (S_0 = 4.83e-5 -> z_mouth = -23.7 m)
    z_line_a = z_513 + s_up * (x - 513.0)
    zh_a = (1.0 - taper) * zh_base + taper * z_line_a

    # Case B: Planar grade from ORCS (513 km, -0.48 m) to normal-depth mouth (-10.6 m, S = 2.0e-5, no trough)
    z_line_b = np.interp(x, [-10.86, 513.0], [-10.8, z_513])
    zh_b = (1.0 - taper) * zh_base + taper * z_line_b

    bed_specs = {
        "real": (
            baseline.base_channels["bed"],
            baseline.base_channels["width"],
            baseline.base_channels["side_slope"],
            baseline.base_channels["storage_depth"],
            zh_base,
        ),
        "upper_projected": (*fill_channel_preserving_top_width(baseline, zh_a), zh_a),
        "planar_no_trough": (*fill_channel_preserving_top_width(baseline, zh_b), zh_b),
    }

    flow_regimes = {
        "low": ("Low flow (6,200 m³/s)", 6 * 24),
        "median": ("Median flow (19,800 m³/s)", 58 * 24),
        "crest": ("Flood crest (35,400 m³/s)", 140 * 24),
    }

    out: dict[str, Any] = {
        "x_km": x,
        "s_upper_m_per_km": float(s_up),
        "beds": {},
        "regimes": {},
    }
    smooth_bed = rbf_weights(x, x, 6.0)
    for b_key, (bed_m, w0_m, ss_m, sd_m, zh_m) in bed_specs.items():
        out["beds"][b_key] = {
            "z_hyd_m": zh_m,
            "z_hyd_smooth_m": smooth_bed @ zh_m,
        }
    for f_key, (f_label, hr_idx) in flow_regimes.items():
        out["regimes"][f_key] = {"label": f_label, "hour_idx": hr_idx, "runs": {}}
        for b_key, (bed_m, w0_m, ss_m, sd_m, _) in bed_specs.items():
            out["regimes"][f_key]["runs"][b_key] = solve_steady_profile_fixed_sea_level(
                baseline,
                bed_m=bed_m,
                width_m=w0_m,
                side_slope=ss_m,
                storage_depth_m=sd_m,
                hour_idx=hr_idx,
                downstream_wse_m=0.0,
            )
    return out


def render_figure(data: dict[str, Any], out_png: Path, out_pdf: Path) -> None:
    """Render Tufte-minimal 4-panel figure (no editorial headlines, direct curve labels)."""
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

    fig = plt.figure(figsize=(10.6, 7.6), facecolor="white")
    gs = fig.add_gridspec(2, 2, hspace=0.32, wspace=0.25)

    ax_prof = fig.add_subplot(gs[0, 0])
    ax_u_lo = fig.add_subplot(gs[0, 1])
    ax_u_hi = fig.add_subplot(gs[1, 0])
    ax_qs = fig.add_subplot(gs[1, 1])

    x = data["x_km"]
    mask = (x >= -10.86) & (x <= 600.0)
    xm = x[mask]

    c_real = "#1f2937"  # Charcoal slate
    c_proj = "#1d4ed8"  # River blue
    c_plan = "#c2410c"  # Ochre / rust

    zh_real = data["beds"]["real"]["z_hyd_smooth_m"][mask]
    zh_proj = data["beds"]["upper_projected"]["z_hyd_m"][mask]
    zh_plan = data["beds"]["planar_no_trough"]["z_hyd_m"][mask]

    wse_hi_real = data["regimes"]["crest"]["runs"]["real"]["wse_m"][mask]
    wse_hi_proj = data["regimes"]["crest"]["runs"]["upper_projected"]["wse_m"][mask]
    wse_hi_plan = data["regimes"]["crest"]["runs"]["planar_no_trough"]["wse_m"][mask]

    # --- Panel a: Beds & Flood-Crest WSE with fixed 0 m sea level ---
    ax_prof.fill_between(xm, zh_real, zh_plan, where=(zh_plan > zh_real), color="#fed7aa", alpha=0.32)
    ax_prof.axhline(0.0, color="#94a3b8", ls=":", lw=0.9)

    # Bed profiles
    ax_prof.plot(xm, zh_real, color=c_real, lw=1.75)
    ax_prof.plot(xm, zh_proj, color=c_proj, lw=1.55, ls="--")
    ax_prof.plot(xm, zh_plan, color=c_plan, lw=1.75)

    # Flood-crest WSE profiles
    ax_prof.plot(xm, wse_hi_real, color=c_real, lw=1.55)
    ax_prof.plot(xm, wse_hi_proj, color=c_proj, lw=1.35, ls="--")
    ax_prof.plot(xm, wse_hi_plan, color=c_plan, lw=1.65)
    ax_prof.scatter([-10.4], [0.0], s=26, color="#0f172a", zorder=6)

    # Reference landmarks placed above all curves
    for x_mark, lbl_mark in [(513.4, "ORCS"), (381.4, "Baton Rouge"), (177.6, "New Orleans")]:
        ax_prof.axvline(x_mark, color="#e2e8f0", lw=0.8, zorder=0)
        ax_prof.text(x_mark - 4.0, 29.5, lbl_mark, fontsize=6.9, color="#64748b", rotation=90, va="top")

    # Direct labels placed strictly in open whitespace (zero curve crossings)
    ax_prof.text(370.0, 22.8, "Planar WSE (+7.7 m at NOLA)", fontsize=7.4, color=c_plan, fontweight="bold")
    ax_prof.text(320.0, 10.8, "Real & projected crest WSE", fontsize=7.3, color=c_real)
    ax_prof.text(355.0, -2.0, "Planar bed (no trough, S = 2.0e-5)", fontsize=7.2, color=c_plan, fontweight="bold")
    ax_prof.annotate(
        "Mouth bar (-10.4 m)",
        xy=(20.0, -10.3),
        xytext=(215.0, -10.8),
        fontsize=7.0,
        color=c_real,
        arrowprops={"arrowstyle": "->", "color": c_real, "lw": 0.85},
    )
    ax_prof.annotate(
        "Real scour trough (-22.4 m)",
        xy=(175.0, -22.4),
        xytext=(545.0, -19.5),
        fontsize=7.2,
        color=c_real,
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": c_real, "lw": 0.9},
    )
    ax_prof.annotate(
        "Upper grade projected (S = 4.8e-5 -> -25.5 m)",
        xy=(65.0, -22.0),
        xytext=(545.0, -26.5),
        fontsize=7.1,
        color=c_proj,
        arrowprops={"arrowstyle": "->", "color": c_proj, "lw": 0.9},
    )
    ax_prof.annotate(
        "Fixed 0 m sea level",
        xy=(-10.4, 0.3),
        xytext=(115.0, 5.5),
        fontsize=7.0,
        color="#334155",
        arrowprops={"arrowstyle": "->", "color": "#475569", "lw": 0.85},
    )

    ax_prof.set_xlim(580.0, -24.0)
    ax_prof.set_ylim(-28.5, 30.5)
    ax_prof.set_ylabel("Bed & flood-crest WSE (m EGM2008)")
    ax_prof.set_xlabel("SWORD river distance from mouth (km)")
    ax_prof.text(-0.13, 1.05, "a", transform=ax_prof.transAxes, fontsize=10.5, fontweight="bold", va="top")

    # Undivided mainstem corridor below ORCS (495 km) and above birdfoot bifurcations (40 km)
    m_main = (x >= 40.0) & (x <= 495.0)
    x_main = x[m_main]

    # --- Panel b: Low-flow active velocity U(x) (6,200 m3/s) ---
    u_lo_real = data["regimes"]["low"]["runs"]["real"]["u_smooth_ms"][m_main]
    u_lo_proj = data["regimes"]["low"]["runs"]["upper_projected"]["u_smooth_ms"][m_main]
    u_lo_plan = data["regimes"]["low"]["runs"]["planar_no_trough"]["u_smooth_ms"][m_main]

    ax_u_lo.plot(x_main, u_lo_real, color=c_real, lw=1.75)
    ax_u_lo.plot(x_main, u_lo_proj, color=c_proj, lw=1.55, ls="--")
    ax_u_lo.plot(x_main, u_lo_plan, color=c_plan, lw=1.75)

    ax_u_lo.text(215.0, 1.06, "Planar no-trough bed", fontsize=7.4, color=c_plan, fontweight="bold")
    ax_u_lo.annotate(
        "Upper grade projected\n(M1 ponding)",
        xy=(180.0, 0.66),
        xytext=(455.0, 0.52),
        fontsize=7.1,
        color=c_proj,
        arrowprops={"arrowstyle": "->", "color": c_proj, "lw": 0.85},
    )
    ax_u_lo.annotate(
        "Real scoured bed (M1 ponding traps sand)",
        xy=(155.0, 0.50),
        xytext=(455.0, 0.34),
        fontsize=7.2,
        color=c_real,
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": c_real, "lw": 0.85},
    )

    ax_u_lo.set_xlim(495.0, 30.0)
    ax_u_lo.set_ylim(0.26, 1.34)
    ax_u_lo.set_title("Low flow (6,200 m³/s below ORCS)", fontsize=8.8, pad=4)
    ax_u_lo.set_ylabel("Active-channel velocity U (m/s)")
    ax_u_lo.set_xlabel("SWORD river distance from mouth (km)")
    ax_u_lo.text(-0.13, 1.05, "b", transform=ax_u_lo.transAxes, fontsize=10.5, fontweight="bold", va="top")

    # --- Panel c: Flood-crest active velocity U(x) (35,400 m3/s) ---
    u_hi_real = data["regimes"]["crest"]["runs"]["real"]["u_smooth_ms"][m_main]
    u_hi_proj = data["regimes"]["crest"]["runs"]["upper_projected"]["u_smooth_ms"][m_main]
    u_hi_plan = data["regimes"]["crest"]["runs"]["planar_no_trough"]["u_smooth_ms"][m_main]

    ax_u_hi.plot(x_main, u_hi_real, color=c_real, lw=1.75)
    ax_u_hi.plot(x_main, u_hi_proj, color=c_proj, lw=1.55, ls="--")
    ax_u_hi.plot(x_main, u_hi_plan, color=c_plan, lw=1.8)

    ax_u_hi.annotate(
        "M2 drawdown (+62% U)\nexcavates scour trough",
        xy=(112.0, 1.74),
        xytext=(295.0, 1.83),
        fontsize=7.4,
        color=c_plan,
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": c_plan, "lw": 1.05},
    )
    ax_u_hi.annotate(
        "Upper grade projected (flat U)",
        xy=(265.0, 1.43),
        xytext=(330.0, 1.60),
        fontsize=7.2,
        color=c_proj,
        arrowprops={"arrowstyle": "->", "color": c_proj, "lw": 0.85},
    )
    ax_u_hi.annotate(
        "Real scoured bed (flat U)",
        xy=(155.0, 1.16),
        xytext=(265.0, 0.90),
        fontsize=7.3,
        color=c_real,
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": c_real, "lw": 0.9},
    )

    ax_u_hi.set_xlim(495.0, 30.0)
    ax_u_hi.set_ylim(0.84, 2.02)
    ax_u_hi.set_title("Flood crest (35,400 m³/s below ORCS)", fontsize=8.8, pad=4)
    ax_u_hi.set_ylabel("Active-channel velocity U (m/s)")
    ax_u_hi.set_xlabel("SWORD river distance from mouth (km)")
    ax_u_hi.text(-0.13, 1.05, "c", transform=ax_u_hi.transAxes, fontsize=10.5, fontweight="bold", va="top")

    # --- Panel d: Flood-crest Engelund-Hansen sand capacity ratio (U / U_BR)^5 ---
    qs_hi_real = data["regimes"]["crest"]["runs"]["real"]["sand_cap_ratio"][m_main]
    qs_hi_proj = data["regimes"]["crest"]["runs"]["upper_projected"]["sand_cap_ratio"][m_main]
    qs_hi_plan = data["regimes"]["crest"]["runs"]["planar_no_trough"]["sand_cap_ratio"][m_main]

    ax_qs.axhline(1.0, color="#94a3b8", ls=":", lw=0.9)
    ax_qs.fill_between(x_main, 1.0, qs_hi_plan, where=(qs_hi_plan > 1.0), color="#fed7aa", alpha=0.35)
    ax_qs.plot(x_main, qs_hi_real, color=c_real, lw=1.75)
    ax_qs.plot(x_main, qs_hi_proj, color=c_proj, lw=1.55, ls="--")
    ax_qs.plot(x_main, qs_hi_plan, color=c_plan, lw=1.8)

    ax_qs.annotate(
        "Planar bed: up to 8.4x sand capacity\n(intense erosion carves trough)",
        xy=(104.0, 8.35),
        xytext=(455.0, 7.8),
        fontsize=7.3,
        color=c_plan,
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": c_plan, "lw": 1.0},
    )
    ax_qs.annotate(
        "Upper grade projected (~0.5-1.3x)",
        xy=(265.0, 0.70),
        xytext=(465.0, 3.6),
        fontsize=7.1,
        color=c_proj,
        arrowprops={"arrowstyle": "->", "color": c_proj, "lw": 0.85},
    )
    ax_qs.annotate(
        "Real bed (~0.2-1.0x, no erosional spike)",
        xy=(225.0, 0.32),
        xytext=(465.0, 5.4),
        fontsize=7.1,
        color=c_real,
        arrowprops={"arrowstyle": "->", "color": c_real, "lw": 0.85},
    )

    ax_qs.set_xlim(495.0, 30.0)
    ax_qs.set_ylim(0.0, 9.8)
    ax_qs.set_title(r"Flood-crest sand transport capacity $(U / U_{\mathrm{BR}})^5$", fontsize=8.8, pad=4)
    ax_qs.set_ylabel("Relative sand capacity ratio")
    ax_qs.set_xlabel("SWORD river distance from mouth (km)")
    ax_qs.text(-0.13, 1.05, "d", transform=ax_qs.transAxes, fontsize=10.5, fontweight="bold", va="top")

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def export_widget_json(data: dict[str, Any], out_json: Path) -> None:
    """Export downsampled (every 4 km, 600 -> -10 km) profiles for interactive widget."""
    x = data["x_km"]
    mask = (x >= -10.86) & (x <= 600.0)
    idx = np.where(mask)[0][::4]
    if idx[-1] != np.where(mask)[0][-1]:
        idx = np.append(idx, np.where(mask)[0][-1])

    payload: dict[str, Any] = {
        "x_km": np.round(x[idx], 2).tolist(),
        "beds": {
            k: np.round(data["beds"][k]["z_hyd_smooth_m"][idx], 2).tolist()
            for k in ("real", "upper_projected", "planar_no_trough")
        },
        "regimes": {},
    }
    for r_key in ("low", "median", "crest"):
        payload["regimes"][r_key] = {
            "label": data["regimes"][r_key]["label"],
            "wse": {
                k: np.round(data["regimes"][r_key]["runs"][k]["wse_m"][idx], 2).tolist()
                for k in ("real", "upper_projected", "planar_no_trough")
            },
            "u": {
                k: np.round(data["regimes"][r_key]["runs"][k]["u_smooth_ms"][idx], 3).tolist()
                for k in ("real", "upper_projected", "planar_no_trough")
            },
            "qs": {
                k: np.round(data["regimes"][r_key]["runs"][k]["sand_cap_ratio"][idx], 2).tolist()
                for k in ("real", "upper_projected", "planar_no_trough")
            },
        }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--widget-json", type=Path, default=None)
    args = parser.parse_args()

    baseline = load_calibrated_baseline()
    data = compute_all_profiles(baseline)
    out_png = args.out_dir / "normal_grade_fixed_sea_level.png"
    out_pdf = args.out_dir / "normal_grade_fixed_sea_level.pdf"
    render_figure(data, out_png, out_pdf)
    if args.widget_json is not None:
        export_widget_json(data, args.widget_json)
    print(f"Saved {out_png}")


if __name__ == "__main__":
    main()
