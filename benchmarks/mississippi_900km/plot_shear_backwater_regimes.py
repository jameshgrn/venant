"""Analyze and plot boundary shear stress, shear velocity, Shields/Rouse thresholds, and scour-trough flushing.

Builds a 3-panel publication-grade figure across all 12 surveyed-bed US coastal rivers:
  - Panel a: Downstream shear velocity u_{*,lower} (and 250-um quartz Rouse number P = w_s / [kappa u_*])
             vs. literature bankfull discharge Q / Q_bf, separating immobile dredged/fjord troughs,
             low-flow Rouse suspension collapse (P > 2.5), bankfull P <= 1 full suspension, and Klamath gravel arrest.
  - Panel b: Downstream-to-upstream bed shear-stress ratio tau_{b,lower} / tau_{b,upper} vs. Q / Q_bf,
             including unsteady M2+K1 tidal RMS bed shear stress at Q_bf in tidal estuaries.
  - Panel c: Longitudinal Lower Mississippi (0..430 km) bed shear stress tau_b(x) = rho C_f U^2 across
             SWOT overpasses C25B (7.1k), C26A (15.2k), and C31B (33.7k ~ Q_bf) plus un-diverted M2 flood (56k),
             showing low-flow Rouse rainout into the scour trough and high-flow sheet-flow evacuation over the sill.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import pickle
import sys
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (REPO_ROOT, REPO_ROOT / "python"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import venant  # noqa: E402
from benchmarks.mississippi_900km import plot_multi_river_swot_m2 as pm  # noqa: E402
from benchmarks.mississippi_900km.model import rbf_weights  # noqa: E402

G = 9.80665
RHO = 1000.0
R_SUB = 1.65
KAPPA = 0.41
T_M2 = 12.4206 * 3600.0
OMEGA_M2 = 2.0 * np.pi / T_M2


def settling_velocity_dietrich(d_m: float, nu: float = 1.0e-6) -> float:
    """Dietrich (1982) settling velocity (m/s) for natural quartz grains (CSF=0.7, P=3.5)."""
    d_star = (R_SUB * G * (d_m**3)) / (nu**2)
    ld = np.log10(d_star)
    lw = -3.76715 + 1.92944 * ld - 0.09815 * (ld**2) - 0.00575 * (ld**3) + 0.00056 * (ld**4)
    return float(((R_SUB * G * nu) * (10.0**lw)) ** (1.0 / 3.0))


WS_250UM = settling_velocity_dietrich(2.5e-4)
USTAR_CRIT_250UM = float(np.sqrt(0.040 * R_SUB * G * 2.5e-4))  # ~1.27 cm/s (0.16 Pa)
USTAR_P25_250UM = WS_250UM / (2.5 * KAPPA)  # ~2.97 cm/s (0.88 Pa)
USTAR_P10_250UM = WS_250UM / KAPPA  # ~7.42 cm/s (5.51 Pa)
USTAR_CRIT_35MM = float(np.sqrt(0.045 * R_SUB * G * 0.035))  # ~16.0 cm/s (25.5 Pa)


def section_cf_and_rh(
    dep: np.ndarray, w0: np.ndarray, ss: np.ndarray, n_vec: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Compute hydraulic radius R_h (m) and dimensionless drag coefficient C_f = g n^2 / R_h^(1/3)."""
    d_safe = np.maximum(dep, 0.35)
    area = d_safe * (w0 + ss * d_safe)
    perim = w0 + 2.0 * d_safe * np.sqrt(1.0 + ss**2)
    rh = area / np.maximum(perim, 1.0)
    cf = G * (n_vec**2) / np.maximum(rh ** (1.0 / 3.0), 0.25)
    return cf, rh


def solve_unsteady_tidal_rms_shear(
    d: dict[str, Any],
    geom: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    n_vec: np.ndarray,
    q_ref: float,
) -> tuple[float, float]:
    """Compute subtidal RMS shear velocity u_{*,rms,lo} (m/s) and RMS stress ratio under M2+K1 tide at `q_ref`."""
    cfg: pm.EvalConfig = d["cfg"]
    x = d["cell_x_km"]
    inv, w0, ss, sd, ssl = geom
    qr = d["q_ratio"]
    dists = d["cell_dist_m"]

    up_idx = np.where((x >= cfg.up_band_km[0]) & (x <= cfg.up_band_km[1]))[0]
    lo_idx = np.where((x >= cfg.lo_band_km[0]) & (x <= cfg.lo_band_km[1]))[0]
    g_idx = np.unique(np.r_[up_idx[:: max(1, len(up_idx) // 6)], lo_idx[:: max(1, len(lo_idx) // 6)]])

    a_m2 = 0.75 if cfg.slug in ("columbia", "delaware") else (0.55 if cfg.slug in ("hudson", "connecticut") else 0.45)
    a_k1 = 0.35 if cfg.slug in ("columbia", "sacramento") else 0.18
    t_end = 4.0 * T_M2
    times = np.linspace(0.0, t_end, 241)
    eta0 = float(np.clip(d["wse_p50_m"][-1], -0.25, 0.45))
    bc_vals = np.maximum(
        eta0 + a_m2 * np.cos(OMEGA_M2 * times) + a_k1 * np.cos(0.5 * OMEGA_M2 * times + 0.7),
        float(inv[-1]) + 0.6,
    )

    net = venant.Network()
    net.add_reach(
        "main",
        dx=float(d["dx_m"]),
        bed=inv.tolist(),
        width=w0.tolist(),
        side_slope=ss.tolist(),
        manning=n_vec.tolist(),
        storage_depth=sd.tolist(),
        storage_slope=ssl.tolist(),
        initial_stage=np.maximum(d["wse_p50_m"], inv + 1.2).tolist(),
    )
    net.add_pulse_boundary("main", "left", "discharge", base=float(q_ref * qr[0]))
    net.add_series_boundary("main", "right", "stage", times=times.tolist(), values=bc_vals.tolist())
    dq = np.diff(q_ref * qr)
    for i, delta_q in enumerate(dq):
        if abs(float(delta_q)) > 1e-3 * q_ref:
            loc_m = 0.5 * float(dists[i] + dists[i + 1])
            net.add_lateral_pulse("main", base=float(delta_q), distance_m=loc_m, name=f"l_{i}")
    for gi in g_idx:
        net.add_gauge(f"g_{gi}", "main", distance_m=float(dists[gi]))

    net.warm_start()
    res = net.solve(duration=t_end, sample_interval=600.0, backend="cpu", scheme="second")
    t_out = np.asarray(res.times)
    m_last = t_out >= (t_end - 2.0 * T_M2)
    st_g = np.asarray(res.stage)[m_last]
    vel_g = np.asarray(res.velocity)[m_last]

    dep_g = np.maximum(st_g - inv[g_idx][None, :], 0.35)
    cf_g, _ = section_cf_and_rh(dep_g, w0[g_idx][None, :], ss[g_idx][None, :], n_vec[g_idx][None, :])
    tau_rms_g = RHO * np.mean(cf_g * (vel_g**2), axis=0)
    ust_rms_g = np.sqrt(tau_rms_g / RHO)

    is_up = np.isin(g_idx, up_idx)
    is_lo = np.isin(g_idx, lo_idx)
    tau_up_med = float(np.median(tau_rms_g[is_up]))
    tau_lo_med = float(np.median(tau_rms_g[is_lo]))
    ust_lo_med = float(np.median(ust_rms_g[is_lo]))
    return ust_lo_med, tau_lo_med / max(tau_up_med, 1e-9)


def compute_river_shear_curves(cfg: pm.EvalConfig, in_dir: Path) -> dict[str, Any]:
    d = pm.subset_surveyed_domain(cfg, in_dir)
    wse_epochs = pm.extract_clean_wse_epochs(d)
    geom, _, manning = pm.calibrate_surveyed_corridor(d, wse_epochs)
    rc_dn = pm.fit_empirical_tailwater_rating(d, wse_epochs)

    x = d["cell_x_km"]
    inv, w0, ss, _, _ = geom
    qr = d["q_ratio"]
    len_km = float(x[0] - x[-1])
    sm_len = max(3.0, min(9.0, 0.055 * len_km))
    sm_u = rbf_weights(x, x, sm_len)

    qq = d["q_quantiles_m3s"]
    q_min = max(18.0, 0.55 * float(qq[0]))
    q_grid = np.geomspace(q_min, cfg.q_sweep_max_m3s, 21)

    up_m = (x >= cfg.up_band_km[0]) & (x <= cfg.up_band_km[1])
    lo_m = (x >= cfg.lo_band_km[0]) & (x <= cfg.lo_band_km[1])

    ust_lo_grid: list[float] = []
    tau_ratio_grid: list[float] = []
    for qv in q_grid:
        wse_s, u_s = pm.solve_steady_state(d, geom, manning, float(qv), rc_dn(float(qv)), sm_u=sm_u)
        dep_s = np.maximum(wse_s - inv, 0.35)
        cf_s, _ = section_cf_and_rh(dep_s, w0, ss, manning)
        ust_s = np.sqrt(cf_s) * u_s
        tau_s = RHO * (ust_s**2)
        ust_lo_grid.append(float(np.median(ust_s[lo_m])))
        tau_ratio_grid.append(float(np.median(tau_s[lo_m]) / max(np.median(tau_s[up_m]), 1e-9)))

    ep_q: list[float] = []
    ep_ust_lo: list[float] = []
    ep_tau_ratio: list[float] = []
    for ep in wse_epochs:
        xo, wo, q_ep = ep["x_km"], ep["wse_m"], ep["q_m3s"]
        w_cell = np.interp(x[::-1], xo, wo)[::-1]
        dep_c = np.maximum(w_cell - inv, 0.35)
        area_sm = sm_u @ (dep_c * (w0 + ss * dep_c))
        cf_c, _ = section_cf_and_rh(dep_c, w0, ss, manning)
        cf_sm = sm_u @ cf_c

        area_o = np.interp(xo, x[::-1], area_sm[::-1])
        cf_o = np.interp(xo, x[::-1], cf_sm[::-1])
        qr_o = np.interp(xo, x[::-1], qr[::-1])
        uo = (q_ep * qr_o) / np.maximum(area_o, 1.0)
        usto = np.sqrt(np.maximum(cf_o, 1e-6)) * uo
        tauo = RHO * (usto**2)

        m_up = (xo >= cfg.up_band_km[0]) & (xo <= cfg.up_band_km[1])
        m_lo = (xo >= cfg.lo_band_km[0]) & (xo <= cfg.lo_band_km[1])
        ep_q.append(q_ep)
        ep_ust_lo.append(float(np.median(usto[m_lo])))
        ep_tau_ratio.append(float(np.median(tauo[m_lo]) / max(np.median(tauo[m_up]), 1e-9)))

    tidal_rms: tuple[float, float] | None = None
    if cfg.tidal:
        q_eval_bf = min(cfg.q_bf_m3s, cfg.q_cap_m3s) if cfg.q_cap_m3s is not None else cfg.q_bf_m3s
        tidal_rms = solve_unsteady_tidal_rms_shear(d, geom, manning, q_eval_bf)

    return {
        "cfg": cfg,
        "q_grid_m3s": q_grid,
        "ust_lo_ms": np.asarray(ust_lo_grid),
        "tau_ratio": np.asarray(tau_ratio_grid),
        "ep_q_m3s": np.asarray(ep_q),
        "ep_ust_lo_ms": np.asarray(ep_ust_lo),
        "ep_tau_ratio": np.asarray(ep_tau_ratio),
        "tidal_rms_bf": tidal_rms,
    }


def compute_mississippi_shear_and_profiles(miss_json: Path) -> dict[str, Any]:
    ms = json.loads(miss_json.read_text())
    post = np.load(pm.MISS_POST_NPZ, allow_pickle=True)

    xc = np.asarray(post["cell_x_km"], dtype=np.float64)
    bed = np.asarray(post["bed_m"], dtype=np.float64)
    w0 = np.asarray(post["width_m"], dtype=np.float64)
    ss = np.asarray(post["side_slope"], dtype=np.float64)
    n_c = np.asarray(post["manning"], dtype=np.float64)

    xm = np.asarray(ms["x_km"], dtype=np.float64)
    ql = np.asarray(ms["q_list"], dtype=np.float64)
    wse_m = np.asarray(ms["wse_model"], dtype=np.float64)
    u_m = np.asarray(ms["u_model"], dtype=np.float64)

    bed_i = np.interp(xm[::-1], xc[::-1], bed[::-1])[::-1]
    w0_i = np.interp(xm[::-1], xc[::-1], w0[::-1])[::-1]
    ss_i = np.interp(xm[::-1], xc[::-1], ss[::-1])[::-1]
    n_i = np.interp(xm[::-1], xc[::-1], n_c[::-1])[::-1]

    up_m = (xm >= 280.0) & (xm <= 370.0)
    lo_m = (xm >= 115.0) & (xm <= 225.0)

    ust_lo_grid: list[float] = []
    tau_ratio_grid: list[float] = []
    for i in range(len(ql)):
        dep = np.maximum(wse_m[i] - bed_i, 1.0)
        cf, _ = section_cf_and_rh(dep, w0_i, ss_i, n_i)
        ust = np.sqrt(cf) * u_m[i]
        tau = RHO * (ust**2)
        ust_lo_grid.append(float(np.median(ust[lo_m])))
        tau_ratio_grid.append(float(np.median(tau[lo_m]) / max(np.median(tau[up_m]), 1e-9)))

    ep_q: list[float] = []
    ep_ust_lo: list[float] = []
    ep_tau_ratio: list[float] = []
    swot_epochs_tau: dict[str, dict[str, Any]] = {}
    for e in ms["epochs"]:
        xe = np.asarray(e["x_km"], dtype=np.float64)
        ue = np.asarray(e["u_post"], dtype=np.float64)
        we = np.asarray(e["wse_m"], dtype=np.float64)
        b_e = np.interp(xe, xm[::-1], bed_i[::-1])
        w_e = np.interp(xe, xm[::-1], w0_i[::-1])
        s_e = np.interp(xe, xm[::-1], ss_i[::-1])
        n_e = np.interp(xe, xm[::-1], n_i[::-1])
        dep_e = np.maximum(we - b_e, 1.0)
        cf_e, _ = section_cf_and_rh(dep_e, w_e, s_e, n_e)
        ust_e = np.sqrt(cf_e) * ue
        tau_e = RHO * (ust_e**2)
        m_up = (xe >= 280.0) & (xe <= 370.0)
        m_lo = (xe >= 115.0) & (xe <= 225.0)
        ep_q.append(float(e["q_m3s"]))
        ep_ust_lo.append(float(np.median(ust_e[m_lo])))
        ep_tau_ratio.append(float(np.median(tau_e[m_lo]) / max(np.median(tau_e[m_up]), 1e-9)))
        if e["id"] in ("C25B", "C26A", "C31B"):
            swot_epochs_tau[e["id"]] = {"x_km": xe, "tau_pa": tau_e, "q_m3s": float(e["q_m3s"])}

    sm_long = rbf_weights(xm, xm, 12.0)

    def _tau_curve(q_target: float) -> tuple[float, np.ndarray]:
        idx = int(np.argmin(np.abs(ql - q_target)))
        dep_p = np.maximum(wse_m[idx] - bed_i, 1.0)
        cf_p, _ = section_cf_and_rh(dep_p, w0_i, ss_i, n_i)
        tau_sm = sm_long @ (RHO * cf_p * (u_m[idx] ** 2))
        return float(ql[idx]), tau_sm

    cfg = pm.EvalConfig(
        slug="mississippi",
        short_name="Lower Mississippi (LA)",
        survey_label="CoNED + eHydro ES-MDA",
        x_min_km=-10.0,
        x_max_km=500.0,
        is_mean_bed=False,
        tidal=False,
        up_band_km=(280.0, 370.0),
        lo_band_km=(115.0, 225.0),
        flare_below_km=95.0,
        flare_label="",
        q_sweep_max_m3s=70126.0,
        q_bf_m3s=33000.0,
        q_bf_cite="Hudson & Kesel (2000); Nittrouer et al. (2012)",
        q_cap_m3s=35400.0,
        q_cap_label="Bonnet Carré",
    )

    return {
        "cfg": cfg,
        "q_grid_m3s": ql,
        "ust_lo_ms": np.asarray(ust_lo_grid),
        "tau_ratio": np.asarray(tau_ratio_grid),
        "ep_q_m3s": np.asarray(ep_q),
        "ep_ust_lo_ms": np.asarray(ep_ust_lo),
        "ep_tau_ratio": np.asarray(ep_tau_ratio),
        "tidal_rms_bf": None,
        "x_long_km": xm,
        "curve_c25": _tau_curve(7111.0),
        "curve_c26": _tau_curve(15178.0),
        "curve_c31": _tau_curve(33691.0),
        "curve_proj": _tau_curve(55689.0),
        "swot_epochs_tau": swot_epochs_tau,
    }


def render_shear_figure(rivers: dict[str, dict[str, Any]], out_png: Path, out_pdf: Path) -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 8.6,
            "axes.labelsize": 9.0,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.8,
            "pdf.fonttype": 42,
        }
    )

    fig = plt.figure(figsize=(14.4, 4.55), facecolor="white")
    # Explicit spacer column between Panel a (with twin right Rouse axis) and Panel b prevents label collisions
    gs = fig.add_gridspec(1, 4, width_ratios=[1.12, 0.13, 1.08, 1.08], wspace=0.22)
    ax_ust = fig.add_subplot(gs[0, 0])
    ax_rat = fig.add_subplot(gs[0, 2])
    ax_ms = fig.add_subplot(gs[0, 3])

    fleet_styles: list[tuple[str, str, str, str, str]] = [
        ("klamath", "#92400e", "-", "D", "Klamath (gravel)"),
        ("alabama", "#c2410c", "-", "s", "Alabama"),
        ("sacramento", "#0284c7", "-", "o", "Sacramento"),
        ("mississippi", "#111827", "-", "o", "Lower Mississippi"),
        ("apalachicola", "#d97706", "-", "o", "Apalachicola"),
        ("tombigbee", "#9a3412", "-", "^", "Tombigbee"),
        ("columbia", "#1d4ed8", "-.", "s", "Lower Columbia"),
        ("altamaha", "#a16207", "--", "v", "Altamaha"),
        ("connecticut", "#0f766e", ":", "^", "Connecticut"),
        ("neches", "#475569", ":", "D", "Neches (dredged)"),
        ("delaware", "#64748b", ":", "v", "Delaware"),
        ("hudson", "#94a3b8", ":", "o", "Hudson (fjord)"),
    ]

    # --- Panel a: Downstream shear velocity u_{*,lower} (cm/s) & 250-um Rouse number P vs Q / Q_bf ---
    u_crit_cm = USTAR_CRIT_250UM * 100.0
    u_p25_cm = USTAR_P25_250UM * 100.0
    u_p10_cm = USTAR_P10_250UM * 100.0
    u_grv_cm = USTAR_CRIT_35MM * 100.0

    ax_ust.axhspan(0.08, u_crit_cm, color="#f1f5f9", alpha=0.65, zorder=0)
    ax_ust.axhspan(u_p10_cm, 28.0, color="#fed7aa", alpha=0.18, zorder=0)
    ax_ust.axhline(u_crit_cm, color="#94a3b8", ls=":", lw=0.9)
    ax_ust.axhline(u_p25_cm, color="#64748b", ls="--", lw=0.9)
    ax_ust.axhline(u_p10_cm, color="#c2410c", ls="--", lw=1.0, alpha=0.85)
    ax_ust.axhline(u_grv_cm, color="#92400e", ls=":", lw=0.9, alpha=0.80)
    ax_ust.axvline(1.0, color="#475569", ls="--", lw=0.9, alpha=0.75)

    for slug, col, ls_code, mk, lbl in fleet_styles:
        r = rivers[slug]
        cfg: pm.EvalConfig = r["cfg"]
        x_bf = r["q_grid_m3s"] / cfg.q_bf_m3s
        y_cm = np.clip(r["ust_lo_ms"] * 100.0, 0.085, 27.0)
        lw = 2.0 if slug == "mississippi" else 1.4

        if cfg.q_cap_m3s is not None:
            cap_r = cfg.q_cap_m3s / cfg.q_bf_m3s
            m_o = x_bf <= cap_r * 1.06
            ax_ust.plot(x_bf[m_o], y_cm[m_o], color=col, lw=lw, ls=ls_code, alpha=0.92)
            ax_ust.plot(x_bf[~m_o], y_cm[~m_o], color=col, lw=1.2, ls="--", alpha=0.58)
        else:
            ax_ust.plot(x_bf, y_cm, color=col, lw=lw, ls=ls_code, alpha=0.88)

        eq = r["ep_q_m3s"] / cfg.q_bf_m3s
        eu = np.clip(r["ep_ust_lo_ms"] * 100.0, 0.085, 27.0)
        vis = eq <= 2.45
        ax_ust.scatter(
            eq[vis],
            eu[vis],
            s=18 if slug == "mississippi" else 11,
            marker=mk,
            color=col,
            alpha=0.65,
            edgecolors="none",
            label=lbl,
        )

        if r["tidal_rms_bf"] is not None:
            ust_rms_ms, _ = r["tidal_rms_bf"]
            qx_t = min(1.0, cfg.q_cap_m3s / cfg.q_bf_m3s) if cfg.q_cap_m3s is not None else 1.0
            ax_ust.scatter(
                [qx_t],
                [ust_rms_ms * 100.0],
                s=34,
                marker=mk,
                facecolors="white",
                edgecolors=col,
                linewidths=1.25,
                zorder=8,
            )

    ax_ust.set_yscale("log")
    ax_ust.set_xlim(0.0, 2.50)
    ax_ust.set_ylim(0.08, 28.0)
    ax_ust.set_yticks([0.1, 0.3, 1.0, 3.0, 10.0, 20.0])
    ax_ust.set_yticklabels(["0.1", "0.3", "1", "3", "10", "20"])

    pill = {"boxstyle": "round,pad=0.12", "facecolor": "white", "edgecolor": "none", "alpha": 0.86}
    ax_ust.text(
        2.46,
        u_grv_cm * 1.08,
        "35-mm gravel $\\tau_{*c}$",
        fontsize=6.1,
        color="#92400e",
        ha="right",
        va="bottom",
        bbox=pill,
    )
    ax_ust.text(
        2.46,
        u_p10_cm * 1.08,
        "Full sand suspension ($P=1$)",
        fontsize=6.2,
        color="#c2410c",
        fontweight="bold",
        ha="right",
        va="bottom",
        bbox=pill,
    )
    ax_ust.text(
        2.46,
        u_p25_cm * 1.07,
        "Suspension onset ($P=2.5$)",
        fontsize=6.1,
        color="#475569",
        ha="right",
        va="bottom",
        bbox=pill,
    )
    ax_ust.text(
        2.46,
        u_crit_cm * 0.88,
        "250-µm immobile ($\\tau_* < \\tau_{*c}$)",
        fontsize=6.0,
        color="#64748b",
        ha="right",
        va="top",
        bbox=pill,
    )

    ax_rouse = ax_ust.twinx()
    ax_rouse.set_yscale("log")
    ax_rouse.set_ylim(0.08, 28.0)
    ax_rouse.spines["top"].set_visible(False)
    ax_rouse.spines["left"].set_visible(False)
    ax_rouse.spines["bottom"].set_visible(False)
    ax_rouse.spines["right"].set_color("#94a3b8")
    ax_rouse.spines["right"].set_linewidth(0.75)
    p_ticks = [0.5, 1.0, 2.5, 6.0, 25.0]
    ax_rouse.set_yticks([(WS_250UM / (KAPPA * pt)) * 100.0 for pt in p_ticks])
    ax_rouse.set_yticklabels(["0.5", "1.0", "2.5", "6", "25"], fontsize=7.3, color="#475569")
    ax_rouse.tick_params(axis="y", colors="#64748b", length=3, pad=2)
    ax_rouse.set_ylabel("250-µm sand Rouse number $P = w_s / (\\kappa u_*)$", fontsize=8.2, color="#475569", labelpad=5)

    ax_ust.set_ylabel("Downstream shear velocity $u_{*,\\mathrm{lower}}$ (cm/s)")
    ax_ust.set_xlabel("Literature bankfull-normalized discharge $Q / Q_{\\mathrm{bf}}$")
    ax_ust.text(-0.14, 1.05, "a", transform=ax_ust.transAxes, fontsize=10.5, fontweight="bold", va="top")

    # --- Panel b: Downstream / upstream bed shear-stress ratio tau_{b,lo} / tau_{b,up} vs Q / Q_bf ---
    ax_rat.axhline(1.0, color="#dc2626", ls=":", lw=1.05)
    ax_rat.axvline(1.0, color="#475569", ls="--", lw=0.9, alpha=0.75)
    ax_rat.axhspan(1.0, 2.38, color="#fed7aa", alpha=0.18, zorder=0)
    ax_rat.axhspan(0.0, 1.0, color="#dbeafe", alpha=0.16, zorder=0)

    for slug, col, ls_code, mk, lbl in fleet_styles:
        r = rivers[slug]
        cfg = r["cfg"]
        x_bf = r["q_grid_m3s"] / cfg.q_bf_m3s
        y_tr = r["tau_ratio"]
        lw = 2.0 if slug == "mississippi" else 1.4

        if cfg.q_cap_m3s is not None:
            cap_r = cfg.q_cap_m3s / cfg.q_bf_m3s
            m_o = x_bf <= cap_r * 1.06
            ax_rat.plot(x_bf[m_o], y_tr[m_o], color=col, lw=lw, ls=ls_code, alpha=0.92)
            ax_rat.plot(x_bf[~m_o], y_tr[~m_o], color=col, lw=1.2, ls="--", alpha=0.58)
        else:
            ax_rat.plot(x_bf, y_tr, color=col, lw=lw, ls=ls_code, alpha=0.88)

        eq = r["ep_q_m3s"] / cfg.q_bf_m3s
        et = r["ep_tau_ratio"]
        vis = (eq <= 2.35) & (et <= 2.12)
        ax_rat.scatter(
            eq[vis],
            et[vis],
            s=18 if slug == "mississippi" else 11,
            marker=mk,
            color=col,
            alpha=0.65,
            edgecolors="none",
            label=lbl,
        )

        if r["tidal_rms_bf"] is not None:
            _, tr_rms = r["tidal_rms_bf"]
            qx_t = min(1.0, cfg.q_cap_m3s / cfg.q_bf_m3s) if cfg.q_cap_m3s is not None else 1.0
            ax_rat.scatter(
                [qx_t],
                [min(tr_rms, 2.10)],
                s=34,
                marker=mk,
                facecolors="white",
                edgecolors=col,
                linewidths=1.25,
                zorder=8,
            )

    ax_rat.scatter(
        [],
        [],
        s=32,
        marker="o",
        facecolors="white",
        edgecolors="#475569",
        linewidths=1.2,
        label="Open: river + $M_2$ tide RMS",
    )
    ax_rat.legend(
        frameon=False,
        fontsize=5.8,
        loc="upper left",
        ncol=2,
        columnspacing=0.6,
        handletextpad=0.28,
        labelspacing=0.22,
    )
    ax_rat.text(
        2.31,
        1.03,
        "$\\tau_{b,\\mathrm{lower}} = \\tau_{b,\\mathrm{upper}}$",
        fontsize=6.6,
        color="#dc2626",
        fontweight="bold",
        ha="right",
        va="bottom",
        bbox=pill,
    )
    ax_rat.set_xlim(0.0, 2.35)
    ax_rat.set_ylim(0.0, 2.38)
    ax_rat.set_ylabel("Bed shear-stress ratio $\\tau_{b,\\mathrm{lower}} / \\tau_{b,\\mathrm{upper}}$")
    ax_rat.set_xlabel("Literature bankfull-normalized discharge $Q / Q_{\\mathrm{bf}}$")
    ax_rat.text(-0.14, 1.05, "b", transform=ax_rat.transAxes, fontsize=10.5, fontweight="bold", va="top")

    # --- Panel c: Longitudinal Lower Mississippi (0..430 km) SWOT + Saint-Venant bed shear stress ---
    ms_r = rivers["mississippi"]
    xm = ms_r["x_long_km"]
    m_dom = (xm >= 0.0) & (xm <= 430.0)
    xp = xm[m_dom]

    tau_p25 = RHO * (USTAR_P25_250UM**2)  # ~0.88 Pa
    tau_p10 = RHO * (USTAR_P10_250UM**2)  # ~5.51 Pa

    ax_ms.axhspan(0.0, tau_p25, color="#dbeafe", alpha=0.25, zorder=0)
    ax_ms.axhspan(tau_p10, 14.5, color="#fed7aa", alpha=0.18, zorder=0)
    ax_ms.axvspan(130.0, 0.0, color="#fef3c7", alpha=0.30, zorder=0)
    ax_ms.axhline(tau_p25, color="#64748b", ls="--", lw=0.85)
    ax_ms.axhline(tau_p10, color="#c2410c", ls="--", lw=0.95, alpha=0.85)

    _, t_c25 = ms_r["curve_c25"]
    _, t_c26 = ms_r["curve_c26"]
    _, t_c31 = ms_r["curve_c31"]
    _, t_prj = ms_r["curve_proj"]

    ax_ms.plot(
        xp, t_c25[m_dom], color="#64748b", lw=1.45, label="SWOT C25 ($7.1\\mathrm{k}$, $0.22\\,Q_{\\mathrm{bf}}$)"
    )
    ax_ms.plot(
        xp, t_c26[m_dom], color="#2563eb", lw=1.5, label="SWOT C26 ($15.2\\mathrm{k}$, $0.46\\,Q_{\\mathrm{bf}}$)"
    )
    ax_ms.plot(
        xp, t_c31[m_dom], color="#111827", lw=1.85, label="SWOT C31 ($33.7\\mathrm{k} \\approx Q_{\\mathrm{bf}}$)"
    )
    ax_ms.plot(xp, t_prj[m_dom], color="#c2410c", lw=1.65, ls="--", label="Un-diverted $M_2$ flood ($55.7\\mathrm{k}$)")

    sw_map = ms_r["swot_epochs_tau"]
    for eid, col in [("C25B", "#64748b"), ("C26A", "#2563eb"), ("C31B", "#111827")]:
        if eid in sw_map:
            se = sw_map[eid]
            m_s = (se["x_km"] >= 0.0) & (se["x_km"] <= 430.0)
            ax_ms.scatter(se["x_km"][m_s], se["tau_pa"][m_s], s=12, color=col, alpha=0.82, edgecolors="none", zorder=5)

    ax_ms.text(
        215.0,
        0.22,
        "$P > 2.5$: sand rains out in trough",
        fontsize=6.1,
        color="#1e3a8a",
        ha="center",
        va="bottom",
    )
    ax_ms.text(
        422.0,
        tau_p10 + 0.25,
        "$P \\leq 1$ ($5.5$ Pa): full suspension",
        fontsize=6.1,
        color="#c2410c",
        fontweight="bold",
        ha="left",
        va="bottom",
        bbox=pill,
    )
    ax_ms.text(
        65.0,
        13.9,
        "Adverse sill\n($S_0 < 0$)",
        fontsize=6.1,
        color="#92400e",
        ha="center",
        va="top",
    )

    ax_ms.set_xlim(435.0, 0.0)
    ax_ms.set_ylim(0.0, 14.5)
    ax_ms.legend(frameon=False, fontsize=6.05, loc="upper left", labelspacing=0.24, handletextpad=0.35)
    ax_ms.set_ylabel("Active-channel bed shear stress $\\tau_b = \\rho C_f U^2$ (Pa)")
    ax_ms.set_xlabel("Lower Mississippi distance from mouth (km)")
    ax_ms.text(-0.14, 1.05, "c", transform=ax_ms.transAxes, fontsize=10.5, fontweight="bold", va="top")

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--in-dir", type=Path, default=pm.DEFAULT_IN_DIR)
    parser.add_argument("--out-dir", type=Path, default=pm.DEFAULT_OUT_DIR)
    parser.add_argument(
        "--cache",
        type=Path,
        default=Path(
            os.environ.get(
                "VENANT_SHEAR_CACHE_PKL",
                str(REPO_ROOT / "bench-results/multi_river_m2/shear_11rivers.pkl"),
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
    args = parser.parse_args()

    if not args.miss_json.exists():
        raise FileNotFoundError(
            f"Mississippi SWOT M2 compact JSON not found: {args.miss_json}. "
            "Pass --miss-json or set VENANT_MISSISSIPPI_SWOT_M2_JSON."
        )

    if args.cache.exists():
        rivers = pickle.loads(args.cache.read_bytes())
    else:
        rivers = {}
        for cfg in pm.EVAL_CONFIGS:
            rivers[cfg.slug] = compute_river_shear_curves(cfg, args.in_dir)
        args.cache.parent.mkdir(parents=True, exist_ok=True)
        args.cache.write_bytes(pickle.dumps(rivers))

    rivers["mississippi"] = compute_mississippi_shear_and_profiles(args.miss_json)

    render_shear_figure(
        rivers,
        args.out_dir / "shear_backwater_regimes.png",
        args.out_dir / "shear_backwater_regimes.pdf",
    )
    print(f"Saved shear stress & Rouse synthesis figure to {args.out_dir / 'shear_backwater_regimes.png'}")


if __name__ == "__main__":
    main()
