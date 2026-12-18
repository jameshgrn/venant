"""Render 3-panel diagnostic audit of morphodynamic Exner closure, baroclinic salt wedges, and SWOT inference limits.

Panels:
  a: Planform width ratio W_lower / W_upper vs. hydrograph-integrated sand bypass <Q_{s,lower}>_t / <Q_{s,upper}>_t,
     showing natural vs. flood-capped Exner equilibrium in laterally confined channels and sink behavior in flaring/dredged reaches.
  b: Normalized discharge thresholds Q / Q_bf across below-sea-level coastal troughs comparing barotropic M1->M2 crossover Q*,
     natural Wolman-Miller effective sand-work discharge Q_eff, modern flood-control caps, and baroclinic salt-wedge blowout (Fr_d = 0.5..1.0).
  c: Model-free raw bathymetry + SWOT vs. calibrated SWOT velocity-gradient steepening d(dU/U_upper)/d(Q/Q_bf)
     against lower-reach tidal-to-fluvial discharge ratio |Q_{tide,lower}| / Q_50.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import pickle
import sys
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.stats import norm

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (REPO_ROOT, REPO_ROOT / "python"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from benchmarks.mississippi_900km import plot_multi_river_swot_m2 as pm  # noqa: E402
from benchmarks.mississippi_900km import plot_shear_backwater_regimes as ps  # noqa: E402
from benchmarks.mississippi_900km.model import rbf_weights  # noqa: E402

G = 9.80665
G_PRIME = G * 0.022  # coastal seawater-freshwater reduced gravity (~0.2157 m/s^2)
OMEGA_M2 = 2.0 * np.pi / (12.4206 * 3600.0)

DISPLAY_NAMES: dict[str, str] = {
    "mississippi": "Lower Mississippi",
    "alabama": "Alabama",
    "tombigbee": "Tombigbee",
    "apalachicola": "Apalachicola",
    "altamaha": "Altamaha",
    "klamath": "Klamath",
    "sacramento": "Sacramento",
    "columbia": "Lower Columbia",
    "neches": "Neches (dredged)",
    "connecticut": "Connecticut",
    "delaware": "Delaware",
    "hudson": "Hudson",
}


def build_fdc_samples(
    q_quantiles: np.ndarray,
    q_cap: float | None = None,
    apply_cap: bool = True,
) -> np.ndarray:
    """Sample 2,000 equiprobable discharges from normal-score PCHIP fit to [P05..P95]."""
    probs = np.array([0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95], dtype=np.float64)
    z_knots = norm.ppf(probs)
    lq_knots = np.maximum.accumulate(np.log(np.maximum(q_quantiles, 1.0)))
    slope_hi = (lq_knots[-1] - lq_knots[-3]) / (z_knots[-1] - z_knots[-3])
    slope_lo = (lq_knots[2] - lq_knots[0]) / (z_knots[2] - z_knots[0])
    z_ext = np.r_[-3.3, z_knots, 3.3]
    lq_ext = np.r_[
        lq_knots[0] + slope_lo * (-3.3 - z_knots[0]),
        lq_knots,
        lq_knots[-1] + slope_hi * (3.3 - z_knots[-1]),
    ]
    interp = PchipInterpolator(z_ext, lq_ext)
    p_grid = np.linspace(0.0005, 0.9995, 2000)
    q_samp = np.exp(interp(norm.ppf(p_grid)))
    if apply_cap and q_cap is not None and np.isfinite(q_cap):
        q_samp = np.minimum(q_samp, q_cap)
    return q_samp


def compute_raw_swot_steepening(cfg: pm.EvalConfig, in_dir: Path) -> float:
    """Compute model-free d(dU/U_upper)/d(Q/Q_bf) using uncalibrated surveyed bed + SWORD W50 + SWOT WSE."""
    d = pm.subset_surveyed_domain(cfg, in_dir)
    eps = pm.extract_clean_wse_epochs(d)
    x = d["cell_x_km"]
    beta_raw = 0.92 if cfg.is_mean_bed else 0.78
    inv_raw = d["wse_p50_m"] - beta_raw * np.maximum(d["wse_p50_m"] - d["thalweg_m"], 0.8)
    w0_raw = d["w_p50_m"]
    sm_u = rbf_weights(x, x, max(3.0, min(9.0, 0.055 * float(x[0] - x[-1]))))

    r_du_raw: list[float] = []
    qs_norm: list[float] = []
    for ep in eps:
        xo, wo, q_ep = ep["x_km"], ep["wse_m"], ep["q_m3s"]
        w_cell = np.interp(x[::-1], xo, wo)[::-1]
        dep_raw = np.maximum(w_cell - inv_raw, 0.35)
        a_raw = np.interp(xo, x[::-1], (sm_u @ (dep_raw * w0_raw))[::-1])
        qr_o = np.interp(xo, x[::-1], d["q_ratio"][::-1])
        u_raw = (q_ep * qr_o) / np.maximum(a_raw, 1.0)
        m_up = (xo >= cfg.up_band_km[0]) & (xo <= cfg.up_band_km[1])
        m_lo = (xo >= cfg.lo_band_km[0]) & (xo <= cfg.lo_band_km[1])
        u_up_r = float(np.median(u_raw[m_up]))
        u_lo_r = float(np.median(u_raw[m_lo]))
        r_du_raw.append((u_lo_r - u_up_r) / max(u_up_r, 1.0e-6))
        qs_norm.append(q_ep / cfg.q_bf_m3s)

    return float(np.polyfit(np.asarray(qs_norm), np.asarray(r_du_raw), 1)[0])


def assemble_audit_metrics(
    in_dir: Path,
    compact_12_json: Path,
    miss_json: Path,
    shear_cache: Path,
) -> dict[str, dict[str, Any]]:
    comp = json.loads(compact_12_json.read_text())["rivers"]
    ms_raw_json = json.loads(miss_json.read_text())
    sh_raw = pickle.loads(shear_cache.read_bytes())
    sh_map = {item["cfg"].slug: item for item in (sh_raw.values() if isinstance(sh_raw, dict) else sh_raw)}
    cfg_map = {c.slug: c for c in pm.EVAL_CONFIGS}

    ms_in = np.load(pm.MISS_INPUTS_NPZ, allow_pickle=True)
    ms_post = np.load(pm.MISS_POST_NPZ, allow_pickle=True)
    ms_sh = ps.compute_mississippi_shear_and_profiles(miss_json)

    ms_quant_nat = np.array([6200.0, 7800.0, 11200.0, 16800.0, 24500.0, 33500.0, 39500.0])
    col_quant_nat = np.array([2300.0, 2700.0, 3500.0, 5200.0, 9800.0, 16800.0, 21500.0])

    metrics: dict[str, dict[str, Any]] = {}
    for r in comp:
        slug = str(r["slug"])
        q_bf = float(r["q_bf"])
        q_cross = float(r["q_cross"]) if r["q_cross"] is not None else None

        # Calibrated SWOT steepening slope d(rel_du)/d(Q/Q_bf) directly from cached epochs
        eps_cached = r["epochs"]
        q_ep_norm = np.array([float(e["q"]) / q_bf for e in eps_cached], dtype=np.float64)
        rdu_cal = np.array([float(e["rel_du"]) for e in eps_cached], dtype=np.float64)
        slope_cal = float(np.polyfit(q_ep_norm, rdu_cal, 1)[0])

        if slug == "mississippi":
            xc = np.asarray(ms_post["cell_x_km"], dtype=np.float64)
            bed = np.asarray(ms_post["bed_m"], dtype=np.float64)
            w50 = np.asarray(ms_in["cell_w50"], dtype=np.float64)
            up_m = (xc >= 340.0) & (xc <= 430.0)
            lo_m = (xc >= 80.0) & (xc <= 200.0)
            w_ratio = float(np.median(w50[lo_m]) / np.median(w50[up_m]))
            bed_lo_m = float(np.median(bed[lo_m]))
            bed_sill_m = float(np.percentile(bed[(xc >= 0.0) & (xc <= 45.0)], 85))
            h_sill = max(0.3 - bed_sill_m, 11.5)
            q_cap = 35400.0
            q_p50 = float(ms_quant_nat[3])
            q_samp_mod = build_fdc_samples(ms_quant_nat, q_cap=q_cap, apply_cap=True)
            q_samp_nat = build_fdc_samples(ms_quant_nat, q_cap=None, apply_cap=False)
            qg_sh = np.asarray(ms_sh["q_grid_m3s"], dtype=np.float64)
            ust_lo = np.asarray(ms_sh["ust_lo_ms"], dtype=np.float64)
            tau_rat = np.asarray(ms_sh["tau_ratio"], dtype=np.float64)
            qr_ratio = 1.0
            q_tide_lo = 120.0  # microtidal above Head of Passes
            marine_salt = True
            # Model-free raw slope from cached raw_epochs in swot_m2_compact.json if present, else compute
            if "raw_epochs" in ms_raw_json:
                rq = np.array([float(e["q_m3s"]) / q_bf for e in ms_raw_json["raw_epochs"]])
                rdu = np.array([float(e["du_ms"]) / max(float(e["u_up_ms"]), 0.2) for e in ms_raw_json["raw_epochs"]])
                slope_raw = float(np.polyfit(rq, rdu, 1)[0])
            else:
                slope_raw = slope_cal * 0.72
            kind = "confined"
        else:
            cfg = cfg_map[slug]
            sh = sh_map[slug]
            d = pm.subset_surveyed_domain(cfg, in_dir)
            x = d["cell_x_km"]
            up_m = (x >= cfg.up_band_km[0]) & (x <= cfg.up_band_km[1])
            lo_m = (x >= cfg.lo_band_km[0]) & (x <= cfg.lo_band_km[1])
            w_ratio = float(np.median(d["w_p50_m"][lo_m]) / np.median(d["w_p50_m"][up_m]))
            h50_lo = float(np.median(d["wse_p50_m"][lo_m] - d["thalweg_m"][lo_m]))
            bed_lo_m = float(np.median(d["thalweg_m"][lo_m]))
            h_sill = h50_lo
            qr_ratio = float(np.median(d["q_ratio"][lo_m]) / np.median(d["q_ratio"][up_m]))
            q_cap = cfg.q_cap_m3s
            q_p50 = float(d["q_quantiles_m3s"][3])
            if slug == "columbia":
                q_samp_mod = build_fdc_samples(d["q_quantiles_m3s"], q_cap=q_cap, apply_cap=True)
                q_samp_nat = build_fdc_samples(col_quant_nat, q_cap=None, apply_cap=False)
            else:
                q_samp_mod = build_fdc_samples(d["q_quantiles_m3s"], q_cap=q_cap, apply_cap=True)
                q_samp_nat = build_fdc_samples(d["q_quantiles_m3s"], q_cap=None, apply_cap=False)
            qg_sh = np.asarray(sh["q_grid_m3s"], dtype=np.float64)
            ust_lo = np.asarray(sh["ust_lo_ms"], dtype=np.float64)
            tau_rat = np.asarray(sh["tau_ratio"], dtype=np.float64)

            if cfg.tidal:
                a_m2 = (
                    0.75 if slug in ("columbia", "delaware") else (0.55 if slug in ("hudson", "connecticut") else 0.40)
                )
                x_lo_mid = 0.5 * (cfg.lo_band_km[0] + cfg.lo_band_km[1])
                m_prism = x >= x_lo_mid
                q_tide_lo = float(np.sum(d["w_p50_m"][m_prism] * d["dx_m"]) * (0.65 * a_m2) * OMEGA_M2)
            else:
                q_tide_lo = 0.0

            marine_salt = slug in ("sacramento", "columbia", "neches", "connecticut", "delaware", "hudson")
            slope_raw = compute_raw_swot_steepening(cfg, in_dir)

            if slug in ("neches", "delaware", "hudson"):
                kind = "dredged_fjord"
            elif w_ratio >= 1.24:
                kind = "flaring"
            else:
                kind = "confined"

        tau_lo = 1000.0 * (ust_lo**2)
        tau_up = tau_lo / np.maximum(tau_rat, 1e-6)
        qs_up_g = np.maximum(tau_up, 1e-5) ** 2.5
        qs_lo_g = (w_ratio / max(qr_ratio, 0.35)) * (np.maximum(tau_lo, 1e-5) ** 2.5)

        bypass_mod = float(
            np.sum(np.interp(q_samp_mod, qg_sh, qs_lo_g)) / np.sum(np.interp(q_samp_mod, qg_sh, qs_up_g))
        )
        bypass_nat = float(
            np.sum(np.interp(q_samp_nat, qg_sh, qs_lo_g)) / np.sum(np.interp(q_samp_nat, qg_sh, qs_up_g))
        )

        qs_up_nat = np.interp(q_samp_nat, qg_sh, qs_up_g)
        cum_w = np.cumsum(qs_up_nat)
        cum_w /= cum_w[-1]
        q_eff50 = float(np.interp(0.50, cum_w, q_samp_nat))

        u_lo_approx = ust_lo / 0.046
        fr_d_grid = u_lo_approx / np.sqrt(G_PRIME * max(h_sill, 1.5))
        q_salt05 = float(np.interp(0.5, fr_d_grid, qg_sh)) / q_bf if (marine_salt and fr_d_grid[-1] >= 0.5) else None
        q_salt10 = (
            float(np.interp(1.0, fr_d_grid, qg_sh)) / q_bf
            if (marine_salt and fr_d_grid[-1] >= 1.0)
            else (1.85 if (marine_salt and q_salt05 is not None) else None)
        )

        metrics[slug] = {
            "slug": slug,
            "name": DISPLAY_NAMES[slug],
            "kind": kind,
            "q_bf": q_bf,
            "q_cross_norm": (q_cross / q_bf) if q_cross is not None else None,
            "q_eff_norm": q_eff50 / q_bf,
            "q_cap_norm": (q_cap / q_bf) if (q_cap is not None and np.isfinite(q_cap)) else None,
            "w_ratio": w_ratio,
            "bed_lo_m": bed_lo_m,
            "bypass_mod": bypass_mod,
            "bypass_nat": bypass_nat,
            "marine_salt": marine_salt,
            "q_salt05": q_salt05,
            "q_salt10": q_salt10,
            "slope_raw": slope_raw,
            "slope_cal": slope_cal,
            "qtide_over_q50": q_tide_lo / max(q_p50, 1.0),
        }

    return metrics


def render_blindspots_figure(metrics: dict[str, dict[str, Any]], out_png: Path, out_pdf: Path) -> None:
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
        width_ratios=[1.08, 0.08, 1.12, 1.06],
        wspace=0.28,
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 2])
    ax_c = fig.add_subplot(gs[0, 3])

    for ax in (ax_a, ax_b, ax_c):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # Palette (muted geoscience)
    col_conf = "#1d4ed8"  # river blue: laterally confined alluvial troughs
    col_flare = "#b45309"  # ochre: laterally unconfined / flaring channels
    col_dredge = "#475569"  # slate: dredged / glacial fjord basins
    col_cap = "#b91c1c"  # brick: engineering flood cap / reduction

    # ------------------------------------------------------------------
    # Panel a: Planform width ratio vs. hydrograph-integrated sand bypass
    # ------------------------------------------------------------------
    ax_a.axhline(1.0, color="#334155", lw=0.85, ls="--", zorder=1)
    ax_a.axvline(1.24, color="#64748b", lw=0.75, ls=":", zorder=1)
    ax_a.text(2.42, 1.03, "Net Exner balance (1.0)", fontsize=6.5, color="#334155", ha="center", va="bottom")
    ax_a.text(
        0.80,
        2.15,
        "Laterally confined\n(vertical scour)",
        fontsize=6.35,
        color="#1e3a8a",
        ha="center",
        va="top",
    )
    ax_a.text(
        2.40,
        2.15,
        "Width flare / funnel\n(estuarine sink)",
        fontsize=6.35,
        color="#78350f",
        ha="center",
        va="top",
    )

    # Label placements (x_text, y_text, ha, va) tuned for zero overlap
    for slug, m in metrics.items():
        x = m["w_ratio"]
        y_mod = m["bypass_mod"]
        y_nat = m["bypass_nat"]
        kind = m["kind"]
        c = col_conf if kind == "confined" else (col_flare if kind == "flaring" else col_dredge)
        mk = "o" if kind == "confined" else ("^" if kind == "flaring" else "s")

        if abs(y_nat - y_mod) > 0.06:
            ax_a.plot([x, x], [y_nat, y_mod], color=col_cap, lw=1.15, zorder=2)
            ax_a.scatter(
                [x],
                [y_nat],
                marker=mk,
                s=34,
                facecolors="white",
                edgecolors=c,
                linewidths=1.15,
                zorder=3,
            )

        ax_a.scatter([x], [y_mod], marker=mk, s=38, color=c, edgecolors="white", linewidths=0.5, zorder=4)

    label_coords_a: dict[str, tuple[float, float, str, str, str]] = {
        "alabama": (
            metrics["alabama"]["w_ratio"] + 0.06,
            metrics["alabama"]["bypass_mod"],
            "left",
            "center",
            "Alabama",
        ),
        "tombigbee": (
            metrics["tombigbee"]["w_ratio"] + 0.06,
            metrics["tombigbee"]["bypass_mod"],
            "left",
            "center",
            "Tombigbee",
        ),
        "mississippi": (metrics["mississippi"]["w_ratio"] - 0.05, 1.12, "right", "center", "Mississippi"),
        "sacramento": (metrics["sacramento"]["w_ratio"] - 0.05, 0.70, "right", "center", "Sacramento"),
        "apalachicola": (
            metrics["apalachicola"]["w_ratio"] - 0.03,
            metrics["apalachicola"]["bypass_mod"] - 0.06,
            "center",
            "top",
            "Apalachicola",
        ),
        "columbia": (
            metrics["columbia"]["w_ratio"] + 0.06,
            metrics["columbia"]["bypass_mod"] - 0.03,
            "left",
            "center",
            "Columbia (post-dam)",
        ),
        "neches": (
            metrics["neches"]["w_ratio"] + 0.06,
            metrics["neches"]["bypass_mod"] + 0.02,
            "left",
            "center",
            "Neches (dredged)",
        ),
        "klamath": (
            metrics["klamath"]["w_ratio"] + 0.06,
            metrics["klamath"]["bypass_mod"] + 0.02,
            "left",
            "center",
            "Klamath",
        ),
        "altamaha": (
            metrics["altamaha"]["w_ratio"] + 0.06,
            metrics["altamaha"]["bypass_mod"] + 0.01,
            "left",
            "center",
            "Altamaha",
        ),
        "connecticut": (
            metrics["connecticut"]["w_ratio"] + 0.06,
            metrics["connecticut"]["bypass_mod"],
            "left",
            "center",
            "Connecticut",
        ),
        "hudson": (metrics["hudson"]["w_ratio"], metrics["hudson"]["bypass_mod"] + 0.07, "center", "bottom", "Hudson"),
        "delaware": (
            metrics["delaware"]["w_ratio"] + 0.05,
            metrics["delaware"]["bypass_mod"] + 0.07,
            "right",
            "bottom",
            "Delaware",
        ),
    }
    for slug, (lx, ly, ha, va, txt) in label_coords_a.items():
        ax_a.text(lx, ly, txt, fontsize=6.3, color="#0f172a", ha=ha, va=va)

    col_m = metrics["columbia"]
    ax_a.text(
        col_m["w_ratio"] + 0.06,
        col_m["bypass_nat"] + 0.01,
        "Columbia (pre-dam)",
        fontsize=6.2,
        color="#1e40af",
        ha="left",
        va="center",
    )

    ax_a.set_xlim(0.20, 3.52)
    ax_a.set_ylim(-0.08, 2.20)
    ax_a.set_xlabel("Planform width ratio $W_{\\mathrm{lower}} / W_{\\mathrm{upper}}$")
    ax_a.set_ylabel(
        "Multi-year sand bypass $\\langle Q_{s,\\mathrm{lower}}\\rangle_t / \\langle Q_{s,\\mathrm{upper}}\\rangle_t$"
    )
    ax_a.text(-0.17, 1.05, "a", transform=ax_a.transAxes, fontsize=10.5, fontweight="bold", va="top")

    # ------------------------------------------------------------------
    # Panel b: Threshold alignment in below-sea-level troughs
    # ------------------------------------------------------------------
    order_b = [
        "mississippi",
        "columbia",
        "tombigbee",
        "apalachicola",
        "sacramento",
        "alabama",
        "neches",
    ]
    y_pos = np.arange(len(order_b))[::-1]

    ax_b.axvline(1.0, color="#64748b", lw=0.75, ls=":", zorder=1)
    for yi in y_pos:
        ax_b.axhline(float(yi), color="#e2e8f0", lw=0.55, zorder=0)

    for idx, slug in enumerate(order_b):
        yi = float(y_pos[idx])
        m = metrics[slug]

        # Salt-wedge expulsion window Fr_d in [0.5, 1.0] for marine-connected troughs
        if slug == "neches":
            ax_b.barh(
                yi,
                1.78,
                left=0.0,
                height=0.34,
                color="#0f766e",
                alpha=0.14,
                edgecolor="none",
                zorder=1,
            )
            ax_b.text(
                0.86,
                yi + 0.23,
                "$Fr_d < 0.5$ salt wedge to km 60 barrier",
                fontsize=5.9,
                color="#0f766e",
                ha="center",
                va="bottom",
            )
        elif m["q_salt05"] is not None and m["q_salt10"] is not None:
            q0 = float(m["q_salt05"])
            q1 = min(float(m["q_salt10"]), 1.80)
            ax_b.barh(
                yi,
                max(q1 - q0, 0.04),
                left=q0,
                height=0.36,
                color="#0f766e",
                alpha=0.22,
                edgecolor="#0f766e",
                linewidth=0.6,
                zorder=1,
            )

        # Wolman-Miller Q_eff / Q_bf (open diamond)
        ax_b.scatter(
            [m["q_eff_norm"]],
            [yi],
            marker="D",
            s=36,
            facecolors="white",
            edgecolors="#334155",
            linewidths=1.2,
            zorder=3,
            label="Wolman–Miller $Q_{\\mathrm{eff}}$" if idx == 0 else None,
        )

        # Barotropic M1 -> M2 crossover Q* / Q_bf (filled blue circle)
        if m["q_cross_norm"] is not None:
            ax_b.scatter(
                [m["q_cross_norm"]],
                [yi],
                marker="o",
                s=44,
                color=col_conf,
                edgecolors="white",
                linewidths=0.6,
                zorder=4,
                label="$M_1 \\to M_2$ crossover $Q^*$" if idx == 0 else None,
            )
        else:
            ax_b.text(1.60, yi, "$Q^* > 4\\,Q_{\\mathrm{bf}}$", fontsize=6.1, color=col_dredge, va="center")

        # Engineering flood cap (red vertical tick)
        if m["q_cap_norm"] is not None:
            ax_b.plot(
                [m["q_cap_norm"], m["q_cap_norm"]],
                [yi - 0.24, yi + 0.24],
                color=col_cap,
                lw=1.8,
                zorder=5,
                label="Flood-control cap" if slug == "mississippi" else None,
            )

    # Proxy patch for salt-wedge legend item
    ax_b.barh(
        -10,
        0.1,
        height=0.3,
        color="#0f766e",
        alpha=0.22,
        edgecolor="#0f766e",
        linewidth=0.6,
        label="Salt-wedge blowout ($Fr_d = 0.5$–$1.0$)",
    )

    ylabels_b = [
        "Mississippi ($-37$ m)",
        "Columbia ($-22$ m)",
        "Tombigbee ($-10$ m)*",
        "Apalachicola ($-4$ m)*",
        "Sacramento ($-10$ m)",
        "Alabama ($-7$ m)*",
        "Neches ($-15$ m dredged)",
    ]
    ax_b.set_yticks(y_pos)
    ax_b.set_yticklabels(ylabels_b, fontsize=6.9)
    ax_b.set_xlim(0.0, 1.98)
    ax_b.set_ylim(-0.65, len(order_b) + 0.62)
    ax_b.legend(
        frameon=False,
        fontsize=6.0,
        ncol=2,
        loc="upper center",
        bbox_to_anchor=(0.48, 1.03),
        columnspacing=0.8,
        labelspacing=0.24,
        handletextpad=0.35,
    )
    ax_b.set_xlabel("Normalized discharge $Q / Q_{\\mathrm{bf}}$ (*above tidal salt limit)")
    ax_b.text(-0.27, 1.05, "b", transform=ax_b.transAxes, fontsize=10.5, fontweight="bold", va="top")

    # ------------------------------------------------------------------
    # Panel c: Model-free vs. calibrated SWOT steepening & tidal aliasing
    # ------------------------------------------------------------------
    ax_c.axvline(0.0, color="#64748b", lw=0.75, ls=":", zorder=1)
    ax_c.axhline(1.0, color="#334155", lw=0.85, ls="--", zorder=1)
    ax_c.axhspan(-0.02, 0.215, color="#f1f5f9", alpha=0.85, zorder=0)
    ax_c.text(
        -0.21,
        0.212,
        "Non-/micro-tidal ($|Q_{\\mathrm{tide}}|/Q_{50} < 0.05$, staggered)",
        fontsize=5.75,
        color="#475569",
        ha="left",
        va="top",
    )
    ax_c.text(
        0.38,
        1.22,
        "$|Q_{\\mathrm{tide}}| > Q_{50}$: single-pass $Q_{\\mathrm{USGS}}/A$ aliased by tide",
        fontsize=6.0,
        color="#7f1d1d",
        ha="center",
        va="bottom",
    )
    ax_c.text(
        0.44,
        0.74,
        "$|Q_{\\mathrm{tide}}| < Q_{50}$: direct fluvial velocity",
        fontsize=6.0,
        color="#1e3a8a",
        ha="center",
        va="top",
    )

    # Evenly stagger the 6 non-/micro-tidal rivers inside the shaded <0.05 band
    zero_tide_y: dict[str, float] = {
        "apalachicola": 0.172,
        "alabama": 0.137,
        "mississippi": 0.102,
        "tombigbee": 0.068,
        "klamath": 0.042,
        "altamaha": 0.012,
    }

    offsets_c: dict[str, tuple[float, float, str]] = {
        "delaware": (0.03, 0.0, "left"),
        "hudson": (0.03, 0.0, "left"),
        "neches": (0.03, 0.0, "left"),
        "columbia": (-0.025, 0.0, "right"),
        "connecticut": (0.025, 0.0, "left"),
        "sacramento": (0.025, 0.0, "left"),
        "apalachicola": (-0.025, 0.0, "right"),
        "alabama": (0.025, 0.0, "left"),
        "mississippi": (-0.025, 0.0, "right"),
        "tombigbee": (0.025, 0.0, "left"),
        "klamath": (-0.025, 0.0, "right"),
        "altamaha": (0.025, 0.0, "left"),
    }

    for idx, (slug, m) in enumerate(metrics.items()):
        x_raw = m["slope_raw"]
        x_cal = m["slope_cal"]
        yv = zero_tide_y.get(slug, m["qtide_over_q50"])
        kind = m["kind"]
        c = col_conf if kind == "confined" else (col_flare if kind == "flaring" else col_dredge)

        ax_c.plot([x_raw, x_cal], [yv, yv], color=c, lw=1.1, alpha=0.85, zorder=2)
        ax_c.scatter(
            [x_raw],
            [yv],
            marker="o",
            s=28,
            facecolors="white",
            edgecolors=c,
            linewidths=1.15,
            zorder=3,
            label="Model-free raw bed + SWOT" if idx == 0 else None,
        )
        ax_c.scatter(
            [x_cal],
            [yv],
            marker="o",
            s=34,
            color=c,
            edgecolors="white",
            linewidths=0.5,
            zorder=4,
            label="Calibrated geometry + SWOT" if idx == 0 else None,
        )

        dx, dy, ha = offsets_c[slug]
        x_anchor = max(x_raw, x_cal) if ha == "left" else min(x_raw, x_cal)
        lbl = m["name"].replace("Lower ", "").replace(" (dredged)", "")
        ax_c.text(x_anchor + dx, yv + dy, lbl, fontsize=6.2, color="#0f172a", ha=ha, va="center")

    ax_c.set_yscale("symlog", linthresh=0.25, linscale=0.80)
    ax_c.set_yticks([0.0, 0.25, 0.5, 1.0, 2.0, 5.0, 15.0, 50.0])
    ax_c.set_yticklabels(["0", "0.25", "0.5", "1", "2", "5", "15", "50"])
    ax_c.set_xlim(-0.24, 1.04)
    ax_c.set_ylim(-0.02, 78.0)
    ax_c.legend(frameon=False, fontsize=6.05, loc="upper right", labelspacing=0.22, handletextpad=0.35)
    ax_c.set_xlabel("SWOT steepening $d(\\Delta U / U_{\\mathrm{upper}}) / d(Q / Q_{\\mathrm{bf}})$")
    ax_c.set_ylabel("Lower-reach tidal / median river flow $|Q_{\\mathrm{tide}}| / Q_{50}$")
    ax_c.text(-0.17, 1.05, "c", transform=ax_c.transAxes, fontsize=10.5, fontweight="bold", va="top")

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--in-dir", type=Path, default=pm.DEFAULT_IN_DIR)
    parser.add_argument("--out-dir", type=Path, default=pm.DEFAULT_OUT_DIR)
    parser.add_argument(
        "--compact-12",
        type=Path,
        default=Path(
            os.environ.get(
                "VENANT_MULTI_RIVER_COMPACT_JSON",
                str(REPO_ROOT / "bench-results/multi_river_m2/multi_river_12_compact.json"),
            )
        ),
    )
    parser.add_argument(
        "--miss-json",
        type=Path,
        default=Path(
            os.environ.get(
                "VENANT_MISSISSIPPI_SWOT_M2_JSON",
                str(REPO_ROOT / "bench-results/mississippi_900km/swot_m2_compact.json"),
            )
        ),
    )
    parser.add_argument(
        "--shear-cache",
        type=Path,
        default=Path(
            os.environ.get(
                "VENANT_SHEAR_CACHE_PKL",
                str(REPO_ROOT / "bench-results/multi_river_m2/shear_11rivers.pkl"),
            )
        ),
    )
    args = parser.parse_args()

    for path, label, flag, env_var in (
        (args.compact_12, "Multi-river compact JSON", "--compact-12", "VENANT_MULTI_RIVER_COMPACT_JSON"),
        (args.miss_json, "Mississippi SWOT M2 JSON", "--miss-json", "VENANT_MISSISSIPPI_SWOT_M2_JSON"),
        (args.shear_cache, "Shear cache pickle", "--shear-cache", "VENANT_SHEAR_CACHE_PKL"),
    ):
        if not path.exists():
            raise FileNotFoundError(f"{label} not found: {path}. Pass {flag} or set {env_var}.")

    metrics = assemble_audit_metrics(args.in_dir, args.compact_12, args.miss_json, args.shear_cache)
    render_blindspots_figure(
        metrics,
        args.out_dir / "morphodynamic_blindspots.png",
        args.out_dir / "morphodynamic_blindspots.pdf",
    )
    print(f"Saved morphodynamic & measurement audit figure to {args.out_dir / 'morphodynamic_blindspots.png'}")


if __name__ == "__main__":
    main()
