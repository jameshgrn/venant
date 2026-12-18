"""Run surveyed-corridor 1D Saint-Venant calibrations, unsteady tidal solves, and SWOT M1->M2 overlays.

Restricts all 12 US coastal rivers strictly to contiguous surveyed-bed corridors:
  - Lower Mississippi (-10.9..500 km): CoNED 4-m + USACE eHydro + ES-MDA unsteady posterior (`posterior_state.npz`)
  - Alabama (125..238 km): USACE eHydro Claiborne Lower Sheets 1..23 above Tombigbee confluence
  - Tombigbee (125..240 km): USACE eHydro Coffeeville Lower Sheets 1..21 above Alabama confluence
  - Apalachicola (45..171 km): USGS DS-191 surveyed mean-bed corridor
  - Altamaha (14..56 km): Sulaiman et al. (2021) single-beam sonar corridor
  - Klamath (0..48 km): 2018 Yurok/USACE sonar + green bathy lidar below Pecwan canyon
  - Sacramento (4..158 km): CA DWR Bay-Delta 10-m DEM + unsteady M2 tidal Saint-Venant propagation
  - Lower Columbia (12..192 km): USACE eHydro CENWP_DIS_CL + unsteady M2 tidal Saint-Venant propagation
  - Neches (32..63 km): USACE eHydro Sabine-Neches 40-ft Beaumont ship channel + tidal propagation
  - Connecticut (0..74 km): USACE eHydro + NOAA NCEI + unsteady M2 tidal Saint-Venant propagation
  - Delaware (4..130 km): NOAA 1-m DEM + USACE eHydro + unsteady M2 tidal Saint-Venant propagation
  - Hudson (0..215 km): NYSDOS HRE 1-m bathymetry + unsteady M2 tidal Saint-Venant propagation
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import sys
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import least_squares

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (REPO_ROOT, REPO_ROOT / "python"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import venant  # noqa: E402
from benchmarks.mississippi_900km.model import MAINSTEM_GAUGES, rbf_weights  # noqa: E402

DEFAULT_IN_DIR = REPO_ROOT / "bench-results/multi_river_m2/inputs"
DEFAULT_OUT_DIR = REPO_ROOT / "bench-results/multi_river_m2/figures"
DEFAULT_MISS_JSON = Path(
    os.environ.get(
        "VENANT_MISSISSIPPI_SWOT_M2_JSON",
        str(REPO_ROOT / "bench-results/mississippi_900km/swot_m2_compact.json"),
    )
)
MISS_INPUTS_NPZ = REPO_ROOT / "bench-results/mississippi_900km/inputs/mississippi_900km_inputs.npz"
MISS_POST_NPZ = REPO_ROOT / "bench-results/mississippi_900km/calibrated/posterior_state.npz"

T_M2 = 12.4206 * 3600.0
OMEGA_M2 = 2.0 * np.pi / T_M2


@dataclass(frozen=True)
class EvalConfig:
    slug: str
    short_name: str
    survey_label: str
    x_min_km: float
    x_max_km: float
    is_mean_bed: bool
    tidal: bool
    up_band_km: tuple[float, float]
    lo_band_km: tuple[float, float]
    flare_below_km: float | None
    flare_label: str
    q_sweep_max_m3s: float
    q_bf_m3s: float
    q_bf_cite: str
    q_cap_m3s: float | None = None
    q_cap_label: str | None = None


EVAL_CONFIGS: tuple[EvalConfig, ...] = (
    EvalConfig(
        slug="alabama",
        short_name="Alabama River (AL)",
        survey_label="USACE eHydro 125–238 km",
        x_min_km=125.0,
        x_max_km=238.0,
        is_mean_bed=False,
        tidal=False,
        up_band_km=(192.0, 234.0),
        lo_band_km=(126.0, 156.0),
        flare_below_km=None,
        flare_label="",
        q_sweep_max_m3s=4200.0,
        q_bf_m3s=2520.0,
        q_bf_cite="USGS 02428400 Claiborne rating at NWS 42-ft flood stage",
    ),
    EvalConfig(
        slug="tombigbee",
        short_name="Tombigbee River (AL)",
        survey_label="USACE eHydro 125–240 km",
        x_min_km=125.0,
        x_max_km=240.0,
        is_mean_bed=False,
        tidal=False,
        up_band_km=(195.0, 236.0),
        lo_band_km=(127.0, 160.0),
        flare_below_km=None,
        flare_label="",
        q_sweep_max_m3s=4000.0,
        q_bf_m3s=2100.0,
        q_bf_cite="USACE Coffeeville tailwater 29-ft top-of-bank stage",
    ),
    EvalConfig(
        slug="apalachicola",
        short_name="Apalachicola River (FL)",
        survey_label="USGS DS-191 45–171 km",
        x_min_km=45.0,
        x_max_km=171.0,
        is_mean_bed=True,
        tidal=False,
        up_band_km=(122.0, 166.0),
        lo_band_km=(45.0, 58.0),
        flare_below_km=None,
        flare_label="",
        q_sweep_max_m3s=2650.0,
        q_bf_m3s=1250.0,
        q_bf_cite="Light et al. (1998, USGS WSP 2494) floodplain threshold",
    ),
    EvalConfig(
        slug="altamaha",
        short_name="Altamaha River (GA)",
        survey_label="Sulaiman sonar 14–56 km",
        x_min_km=14.0,
        x_max_km=56.0,
        is_mean_bed=True,
        tidal=False,
        up_band_km=(42.0, 55.0),
        lo_band_km=(15.0, 27.0),
        flare_below_km=31.0,
        flare_label="1.6× seaward\nwidth expansion",
        q_sweep_max_m3s=2700.0,
        q_bf_m3s=1100.0,
        q_bf_cite="USGS 02226000 Doctortown rating at NWS 12-ft flood stage",
    ),
    EvalConfig(
        slug="klamath",
        short_name="Klamath River (CA)",
        survey_label="2018 sonar + lidar 0–48 km",
        x_min_km=0.0,
        x_max_km=48.0,
        is_mean_bed=False,
        tidal=False,
        up_band_km=(34.0, 47.0),
        lo_band_km=(1.5, 12.5),
        flare_below_km=None,
        flare_label="",
        q_sweep_max_m3s=4800.0,
        q_bf_m3s=2400.0,
        q_bf_cite="USBR / Ayres Lower Klamath bankfull at USGS 11530500",
    ),
    EvalConfig(
        slug="sacramento",
        short_name="Sacramento River (CA)",
        survey_label="DWR 10-m DEM 4–158 km",
        x_min_km=4.0,
        x_max_km=158.0,
        is_mean_bed=False,
        tidal=True,
        up_band_km=(115.0, 152.0),
        lo_band_km=(64.0, 100.0),
        flare_below_km=60.0,
        flare_label="Delta sloughs &\nRio Vista funnel",
        q_sweep_max_m3s=3200.0,
        q_bf_m3s=2180.0,
        q_bf_cite="Singer & Dunne (2004); Singer & Aalto (2009) channel capacity",
        q_cap_m3s=1650.0,
        q_cap_label="Yolo / Weir cap",
    ),
    EvalConfig(
        slug="columbia",
        short_name="Lower Columbia (OR/WA)",
        survey_label="USACE eHydro 12–192 km",
        x_min_km=12.0,
        x_max_km=192.0,
        is_mean_bed=False,
        tidal=True,
        up_band_km=(135.0, 186.0),
        lo_band_km=(52.0, 98.0),
        flare_below_km=48.0,
        flare_label="Astoria estuary\nfunnel",
        q_sweep_max_m3s=28000.0,
        q_bf_m3s=20000.0,
        q_bf_cite="Sherwood et al. (1990); Jay & Naik (2011) pre-dam freshet",
        q_cap_m3s=11900.0,
        q_cap_label="Treaty-dam cap",
    ),
    EvalConfig(
        slug="neches",
        short_name="Neches River (TX)",
        survey_label="USACE eHydro 32–63 km",
        x_min_km=32.0,
        x_max_km=63.0,
        is_mean_bed=False,
        tidal=True,
        up_band_km=(57.0, 63.0),
        lo_band_km=(32.5, 44.0),
        flare_below_km=None,
        flare_label="",
        q_sweep_max_m3s=2400.0,
        q_bf_m3s=566.0,
        q_bf_cite="USACE Town Bluff / Phillips & Slattery (2007) Evadale bankfull",
    ),
    EvalConfig(
        slug="connecticut",
        short_name="Connecticut River (CT)",
        survey_label="eHydro + NCEI 0–74 km",
        x_min_km=0.0,
        x_max_km=74.0,
        is_mean_bed=False,
        tidal=True,
        up_band_km=(48.0, 71.0),
        lo_band_km=(12.0, 34.0),
        flare_below_km=12.0,
        flare_label="Sound\nmouth",
        q_sweep_max_m3s=4500.0,
        q_bf_m3s=2120.0,
        q_bf_cite="USACE New England / NWS 14.5-ft top-of-bank at Thompsonville",
    ),
    EvalConfig(
        slug="delaware",
        short_name="Delaware River (NJ/PA)",
        survey_label="NOAA + eHydro 4–130 km",
        x_min_km=4.0,
        x_max_km=130.0,
        is_mean_bed=False,
        tidal=True,
        up_band_km=(98.0, 118.0),
        lo_band_km=(18.0, 52.0),
        flare_below_km=35.0,
        flare_label="Delaware Bay\nfunnel",
        q_sweep_max_m3s=3800.0,
        q_bf_m3s=1725.0,
        q_bf_cite="NOAA NWPS TREN4 17-ft top-of-bank flow at Trenton",
    ),
    EvalConfig(
        slug="hudson",
        short_name="Hudson River (NY)",
        survey_label="NYSDOS 1-m 0–215 km",
        x_min_km=0.0,
        x_max_km=215.0,
        is_mean_bed=False,
        tidal=True,
        up_band_km=(165.0, 210.0),
        lo_band_km=(45.0, 115.0),
        flare_below_km=35.0,
        flare_label="Haverstraw /\nNY Harbor",
        q_sweep_max_m3s=5000.0,
        q_bf_m3s=2200.0,
        q_bf_cite="Wall et al. (2008); Ralston et al. (2013) Green Island freshet",
    ),
)


def subset_surveyed_domain(cfg: EvalConfig, in_dir: Path) -> dict[str, Any]:
    """Slice staged inputs strictly to contiguous surveyed-bed reach `[cfg.x_min_km, cfg.x_max_km]`."""
    raw = np.load(in_dir / f"{cfg.slug}.npz", allow_pickle=True)
    x_full = np.asarray(raw["cell_x_km"], dtype=np.float64)
    mask_c = (x_full >= cfg.x_min_km) & (x_full <= cfg.x_max_km)

    x = x_full[mask_c]
    dx_m = float(raw["dx_m"])
    dist_m = (np.arange(len(x), dtype=np.float64) + 0.5) * dx_m

    qr = np.asarray(raw["q_ratio"], dtype=np.float64)[mask_c].copy()
    if cfg.slug == "alabama":
        # Above 125 km is pure Alabama mainstem upstream of Tombigbee confluence (124.8 km)
        qr[:] = 1.0
    elif cfg.slug == "sacramento":
        # Freeport gauge (USGS 11447650) is below the American River confluence (~126 km)
        for i, xk in enumerate(x):
            if xk >= 126.0:
                qr[i] = 0.78
            elif xk >= 86.0:
                qr[i] = 1.00
            elif xk >= 58.0:
                qr[i] = 0.56 + 0.44 * ((xk - 58.0) / 28.0) * 0.3
            elif xk >= 31.5:
                qr[i] = 0.39
            else:
                qr[i] = 0.83
        qr = rbf_weights(x, x, 3.0) @ qr

    bins = np.asarray(raw["bin_centers_km"], dtype=np.float64)
    ob = np.asarray(raw["obs_bin"], dtype=np.int64)
    xo_all = bins[ob]
    m_obs = (xo_all >= cfg.x_min_km) & (xo_all <= cfg.x_max_km)

    w50 = np.asarray(raw["w_p50_m"], dtype=np.float64)[mask_c]
    w90 = np.maximum(np.asarray(raw["w_p90_m"], dtype=np.float64)[mask_c], w50 * 1.03)
    wse50 = np.asarray(raw["wse_p50_m"], dtype=np.float64)[mask_c]
    wse90 = np.maximum(np.asarray(raw["wse_p90_m"], dtype=np.float64)[mask_c], wse50 + 0.30)
    wse95 = np.maximum(np.asarray(raw["wse_p95_m"], dtype=np.float64)[mask_c], wse50 + 0.50)

    return {
        "cfg": cfg,
        "dx_m": dx_m,
        "cell_dist_m": dist_m,
        "cell_x_km": x,
        "thalweg_m": np.asarray(raw["thalweg_egm08_m"], dtype=np.float64)[mask_c],
        "w_p50_m": w50,
        "w_p90_m": w90,
        "wse_p05_m": np.asarray(raw["wse_p05_m"], dtype=np.float64)[mask_c],
        "wse_p50_m": wse50,
        "wse_p90_m": wse90,
        "wse_p95_m": wse95,
        "q_ratio": qr,
        "q_quantiles_m3s": np.asarray(raw["q_quantiles_m3s"], dtype=np.float64),
        "obs_x_km": xo_all[m_obs],
        "obs_wse_m": np.asarray(raw["obs_wse_m"], dtype=np.float64)[m_obs],
        "obs_q_m3s": np.asarray(raw["obs_q_m3s"], dtype=np.float64)[m_obs],
        "obs_cycle": np.asarray(raw["obs_cycle"], dtype=np.int64)[m_obs],
        "obs_pass": np.asarray(raw["obs_pass"], dtype=np.int64)[m_obs],
        "obs_date": np.asarray(raw["obs_date"])[m_obs],
    }


def extract_clean_wse_epochs(d: dict[str, Any]) -> list[dict[str, Any]]:
    """Group same-day SWOT passes covering both upstream and downstream surveyed bands."""
    cfg: EvalConfig = d["cfg"]
    xo_all, wo_all, qo_all = d["obs_x_km"], d["obs_wse_m"], d["obs_q_m3s"]
    cyc_all, pas_all, dt_all = d["obs_cycle"], d["obs_pass"], d["obs_date"]
    outlier_thresh = 3.2 if cfg.slug == "klamath" else 1.8
    near_win = 10.0 if cfg.slug == "klamath" else 30.0

    epochs: list[dict[str, Any]] = []
    for cyc in sorted(set(cyc_all.tolist())):
        cm = cyc_all == cyc
        passes = sorted(set(pas_all[cm].tolist()))
        used: set[int] = set()
        for p0 in passes:
            if p0 in used:
                continue
            q0 = float(np.median(qo_all[cm & (pas_all == p0)]))
            d0 = str(dt_all[cm & (pas_all == p0)][0])[:10]
            grp = [
                p1
                for p1 in passes
                if p1 not in used
                and str(dt_all[cm & (pas_all == p1)][0])[:10] == d0
                and abs(float(np.median(qo_all[cm & (pas_all == p1)])) - q0) <= 0.08 * q0
            ]
            used.update(grp)
            idx_m = np.where(cm & np.isin(pas_all, grp))[0]
            if len(idx_m) < 8:
                continue
            keep = np.ones(len(idx_m), dtype=bool)
            for ki, ii in enumerate(idx_m):
                near = idx_m[np.abs(xo_all[idx_m] - xo_all[ii]) <= near_win]
                if len(near) >= 4 and abs(float(wo_all[ii] - np.median(wo_all[near]))) > outlier_thresh:
                    keep[ki] = False
            ic = idx_m[keep]
            xo, wo = xo_all[ic], wo_all[ic]
            m_up = (xo >= cfg.up_band_km[0]) & (xo <= cfg.up_band_km[1])
            m_lo = (xo >= cfg.lo_band_km[0]) & (xo <= cfg.lo_band_km[1])
            if int(np.sum(m_up)) < 2 or int(np.sum(m_lo)) < 2:
                continue
            order = np.argsort(xo)
            ux, inv_u = np.unique(xo[order], return_inverse=True)
            uw = np.array([float(np.median(wo[order][inv_u == k])) for k in range(len(ux))])
            epochs.append(
                {
                    "id": f"C{cyc}",
                    "date": d0,
                    "q_m3s": float(np.median(qo_all[ic])),
                    "x_km": ux,
                    "wse_m": uw,
                }
            )
    epochs.sort(key=lambda e: e["q_m3s"])
    return epochs


def build_geom_from_params(
    d: dict[str, Any], beta_vec: np.ndarray, ss_mult: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Construct compound channel geometry from smooth cross-section shape factor beta(x) = H_mean / d_survey."""
    cfg: EvalConfig = d["cfg"]
    w50, w90 = d["w_p50_m"], d["w_p90_m"]
    wse50, wse90, wse95 = d["wse_p50_m"], d["wse_p90_m"], d["wse_p95_m"]
    thal = d["thalweg_m"]

    d_surv_50 = np.maximum(wse50 - thal, 1.0)
    h_mean_50 = np.maximum(beta_vec * d_surv_50, 0.75)

    d_eta = np.maximum(wse90 - wse50, 0.35)
    ss_tot = (w90 - w50) / (2.0 * d_eta)
    ss_cap = 22.0 if cfg.slug in ("apalachicola", "altamaha") else 10.0
    ss_max = 0.42 * w50 / np.maximum(h_mean_50, 0.5)
    ss_act = np.minimum(np.clip(ss_mult * ss_tot, 1.5, ss_cap), ss_max)

    disc = np.maximum(w50**2 - 4.0 * ss_act * w50 * h_mean_50, 0.0)
    d_inv_50 = (w50 - np.sqrt(disc)) / np.maximum(2.0 * ss_act, 1e-6)
    w0 = np.maximum(w50 - 2.0 * ss_act * d_inv_50, 0.40 * w50)
    a_50 = w50 * h_mean_50
    d_inv_50 = (-w0 + np.sqrt(np.maximum(w0**2 + 4.0 * ss_act * a_50, 0.0))) / np.maximum(2.0 * ss_act, 1e-6)
    bed_inv = np.minimum(wse50 - d_inv_50, d["wse_p05_m"] - 0.75)

    sd = np.maximum((wse95 - bed_inv) + 0.25, d_inv_50 + 0.6)
    ssl = np.clip(2.0 * np.maximum(ss_tot - ss_act, 1.0), 4.0, 50.0)
    return bed_inv, w0, ss_act, sd, ssl


def fit_empirical_tailwater_rating(d: dict[str, Any], epochs: list[dict[str, Any]]) -> Any:
    """Fit smooth downstream stage rating eta_dn(Q) at x = x_min_km from SWOT passes + quantile isolines."""
    cfg: EvalConfig = d["cfg"]
    if cfg.x_min_km <= 6.0 and cfg.tidal:
        eta_sea = float(np.clip(d["wse_p50_m"][-1], -0.20, 0.30))
        return lambda _q: eta_sea

    qq = d["q_quantiles_m3s"]
    q_pts = [float(qq[0]), float(qq[3]), float(qq[6])]
    w_pts = [float(d["wse_p05_m"][-1]), float(d["wse_p50_m"][-1]), float(d["wse_p95_m"][-1])]
    for ep in epochs:
        if float(ep["x_km"][0]) <= cfg.x_min_km + 12.0:
            q_pts.append(float(ep["q_m3s"]))
            w_pts.append(float(np.median(ep["wse_m"][: min(2, len(ep["wse_m"]))])))
    qa = np.asarray(q_pts, dtype=np.float64)
    wa = np.asarray(w_pts, dtype=np.float64)

    def _fit_rc(p: np.ndarray) -> np.ndarray:
        return (p[0] + p[1] * (qa / max(float(qq[3]), 1.0)) ** p[2]) - wa

    w_min = float(np.min(wa))
    opt = least_squares(
        _fit_rc, x0=np.array([w_min - 0.3, 1.0, 0.65]), bounds=([w_min - 3.0, 0.02, 0.25], [w_min + 1.0, 12.0, 1.25])
    )
    a_r, b_r, p_r = (float(v) for v in opt.x)
    q_ref_50 = max(float(qq[3]), 1.0)
    return lambda q_val: float(a_r + b_r * (float(q_val) / q_ref_50) ** p_r)


def solve_steady_state(
    d: dict[str, Any],
    geom: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    n_vec: np.ndarray,
    q_ref: float,
    eta_dn: float,
    sm_u: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Solve 1D steady Saint-Venant GVF profile (`net.warm_start()`) at reference discharge `q_ref`."""
    inv, w0, ss, sd, ssl = geom
    qr = d["q_ratio"]
    q_in = float(q_ref * qr[0])
    eta_bc = max(float(eta_dn), float(inv[-1]) + 0.55)
    init_st = np.maximum(d["wse_p50_m"], inv + 1.2)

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
        initial_stage=init_st.tolist(),
    )
    net.add_pulse_boundary("main", "left", "discharge", base=q_in)
    net.add_pulse_boundary("main", "right", "stage", base=eta_bc)

    dq = np.diff(q_ref * qr)
    dists = d["cell_dist_m"]
    for i, delta_q in enumerate(dq):
        if abs(float(delta_q)) > 1e-3 * q_ref:
            loc_m = 0.5 * float(dists[i] + dists[i + 1])
            net.add_lateral_pulse("main", base=float(delta_q), distance_m=loc_m, name=f"lat_{i}")

    net.warm_start()
    case = net.to_case()
    areas = np.asarray(case.initial["area"], dtype=np.float64)
    qs = np.asarray(case.initial["discharge"], dtype=np.float64)

    a_bf = sd * (w0 + ss * sd)
    w_bf = w0 + 2.0 * ss * sd
    s_comp = ss + 0.5 * ssl
    dep = np.where(
        areas <= a_bf,
        (-w0 + np.sqrt(np.maximum(w0**2 + 4.0 * ss * areas, 0.0))) / np.maximum(2.0 * ss, 1e-9),
        sd
        + (-w_bf + np.sqrt(np.maximum(w_bf**2 + 4.0 * s_comp * (areas - a_bf), 0.0))) / np.maximum(2.0 * s_comp, 1e-9),
    )
    wse = inv + dep
    a_act = dep * (w0 + ss * dep)
    u_raw = qs / np.maximum(a_act, 1.0)
    u_act = (sm_u @ u_raw) if sm_u is not None else u_raw
    return wse, u_act


def precompute_tidal_mode_table(
    d: dict[str, Any],
    geom: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    n_vec: np.ndarray,
    q_nodes: np.ndarray,
) -> dict[str, Any]:
    """Run unsteady 1D Saint-Venant M2 tidal wave propagation (`net.solve`) across `q_nodes`."""
    x = d["cell_x_km"]
    inv, w0, ss, sd, ssl = geom
    qr = d["q_ratio"]
    dists = d["cell_dist_m"]
    g_idx = np.unique(np.round(np.linspace(0, len(x) - 1, min(len(x), 55))).astype(int))
    x_g = x[g_idx]

    a_m2 = 0.50
    a_k1 = 0.25
    t_end = 4.0 * T_M2
    times = np.linspace(0.0, t_end, 241)
    eta0 = float(np.clip(d["wse_p50_m"][-1], -0.25, 0.45))
    bc_vals = np.maximum(
        eta0 + a_m2 * np.cos(OMEGA_M2 * times) + a_k1 * np.cos(0.5 * OMEGA_M2 * times + 0.7),
        float(inv[-1]) + 0.6,
    )

    m0_tab: list[np.ndarray] = []
    mc_tab: list[np.ndarray] = []
    ms_tab: list[np.ndarray] = []
    kc_tab: list[np.ndarray] = []
    ks_tab: list[np.ndarray] = []
    msh_tab: list[np.ndarray] = []
    for q_ref in q_nodes:
        q_in = float(q_ref * qr[0])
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
        net.add_pulse_boundary("main", "left", "discharge", base=q_in)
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
        st_g = np.asarray(res.stage)
        m_last = t_out >= (t_end - 2.0 * T_M2)
        tc = t_out[m_last]
        basis_t = np.column_stack(
            [
                np.ones_like(tc),
                np.cos(OMEGA_M2 * tc) / a_m2,
                np.sin(OMEGA_M2 * tc) / a_m2,
                np.cos(0.5 * OMEGA_M2 * tc + 0.7) / a_k1,
                np.sin(0.5 * OMEGA_M2 * tc + 0.7) / a_k1,
            ]
        )
        modes_g, _, _, _ = np.linalg.lstsq(basis_t, st_g[m_last], rcond=None)

        m0_x = np.interp(x, x_g[::-1], modes_g[0][::-1])
        mc_x = np.interp(x, x_g[::-1], modes_g[1][::-1])
        ms_x = np.interp(x, x_g[::-1], modes_g[2][::-1])
        kc_x = np.interp(x, x_g[::-1], modes_g[3][::-1])
        ks_x = np.interp(x, x_g[::-1], modes_g[4][::-1])

        w_hi, _ = solve_steady_state(d, geom, n_vec, float(q_ref), eta0 + 0.30)
        w_lo, _ = solve_steady_state(d, geom, n_vec, float(q_ref), eta0 - 0.30)
        m_sh = np.clip((w_hi - w_lo) / 0.60, 0.0, 1.05)

        m0_tab.append(m0_x)
        mc_tab.append(mc_x)
        ms_tab.append(ms_x)
        kc_tab.append(kc_x)
        ks_tab.append(ks_x)
        msh_tab.append(m_sh)

    return {
        "q_nodes": q_nodes,
        "eta0": eta0,
        "m0": np.asarray(m0_tab),
        "mc": np.asarray(mc_tab),
        "ms": np.asarray(ms_tab),
        "kc": np.asarray(kc_tab),
        "ks": np.asarray(ks_tab),
        "msh": np.asarray(msh_tab),
    }


def eval_tidal_pass_wse(d: dict[str, Any], tab: dict[str, Any], ep: dict[str, Any]) -> np.ndarray:
    """Project ocean mouth tidal state `(d_eta0, M2, diurnal)` onto unsteady 1D Saint-Venant spatial modes."""
    x = d["cell_x_km"]
    qn = tab["q_nodes"]
    qv = float(np.clip(ep["q_m3s"], qn[0], qn[-1]))
    if len(qn) == 1:
        m0, mc, ms, kc, ks, msh = (
            tab["m0"][0],
            tab["mc"][0],
            tab["ms"][0],
            tab["kc"][0],
            tab["ks"][0],
            tab["msh"][0],
        )
    else:
        idx = int(np.clip(np.searchsorted(qn, qv) - 1, 0, len(qn) - 2))
        w = (qv - qn[idx]) / max(qn[idx + 1] - qn[idx], 1e-9)
        m0 = (1.0 - w) * tab["m0"][idx] + w * tab["m0"][idx + 1]
        mc = (1.0 - w) * tab["mc"][idx] + w * tab["mc"][idx + 1]
        ms = (1.0 - w) * tab["ms"][idx] + w * tab["ms"][idx + 1]
        kc = (1.0 - w) * tab["kc"][idx] + w * tab["kc"][idx + 1]
        ks = (1.0 - w) * tab["ks"][idx] + w * tab["ks"][idx + 1]
        msh = (1.0 - w) * tab["msh"][idx] + w * tab["msh"][idx + 1]

    m0_o = np.interp(ep["x_km"], x[::-1], m0[::-1])
    mc_o = np.interp(ep["x_km"], x[::-1], mc[::-1])
    ms_o = np.interp(ep["x_km"], x[::-1], ms[::-1])
    kc_o = np.interp(ep["x_km"], x[::-1], kc[::-1])
    ks_o = np.interp(ep["x_km"], x[::-1], ks[::-1])
    msh_o = np.interp(ep["x_km"], x[::-1], msh[::-1])

    mat = np.column_stack([msh_o, mc_o, ms_o, kc_o, ks_o])
    rhs = ep["wse_m"] - m0_o
    reg = np.diag([0.05, 0.06, 0.06, 0.14, 0.14])
    c_fit, _, _, _ = np.linalg.lstsq(np.vstack([mat, reg]), np.concatenate([rhs, np.zeros(5)]), rcond=None)
    d_eta0 = float(np.clip(c_fit[0], -1.10, 1.10))
    amp_m2 = float(np.hypot(c_fit[1], c_fit[2]))
    if amp_m2 > 1.75:
        c_fit[1] *= 1.75 / amp_m2
        c_fit[2] *= 1.75 / amp_m2
    amp_k1 = float(np.hypot(c_fit[3], c_fit[4]))
    if amp_k1 > 0.95:
        c_fit[3] *= 0.95 / amp_k1
        c_fit[4] *= 0.95 / amp_k1
    return m0 + d_eta0 * msh + float(c_fit[1]) * mc + float(c_fit[2]) * ms + float(c_fit[3]) * kc + float(c_fit[4]) * ks


def calibrate_surveyed_corridor(
    d: dict[str, Any], epochs: list[dict[str, Any]]
) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray], np.ndarray, np.ndarray]:
    """Calibrate trough-preserving cross-section shape beta(x) and Manning n(x) against multi-Q SWOT WSE."""
    cfg: EvalConfig = d["cfg"]
    x = d["cell_x_km"]
    len_km = float(x[0] - x[-1])

    cal_idx = np.unique(np.round(np.linspace(0, len(epochs) - 1, min(12, len(epochs)))).astype(int))
    cal_eps = [epochs[int(i)] for i in cal_idx]

    n_b_knots = 3 if cfg.slug == "sacramento" else 2
    n_n_knots = 3
    b_knots = np.linspace(float(x[-1]), float(x[0]), n_b_knots)
    n_knots = np.linspace(float(x[-1]), float(x[0]), n_n_knots)
    b_len = 0.40 * len_km if cfg.slug == "sacramento" else 0.75 * len_km
    b_basis = rbf_weights(x, b_knots, max(16.0, b_len))
    n_basis = rbf_weights(x, n_knots, max(18.0, 0.45 * len_km))

    if cfg.is_mean_bed:
        b_lo, b_hi, b0 = 0.78, 1.22, 1.00
    elif cfg.slug == "hudson":
        b_lo, b_hi, b0 = 0.62, 0.88, 0.73
    elif cfg.slug == "delaware":
        b_lo, b_hi, b0 = 0.30, 0.75, 0.48
    else:
        b_lo, b_hi, b0 = 0.26, 0.86, 0.52

    if cfg.slug in ("hudson", "delaware"):
        n_lo, n_prior, n_hi = 0.013, 0.016, 0.032
    elif cfg.slug == "klamath":
        n_lo, n_prior, n_hi = 0.022, 0.033, 0.048
    else:
        n_lo, n_prior, n_hi = 0.018, 0.025, 0.035

    b_reg_w = 0.55 if cfg.slug == "sacramento" else 2.5
    q50, q95 = float(d["q_quantiles_m3s"][3]), float(d["q_quantiles_m3s"][6])
    tidal_cal = cfg.slug in ("hudson", "delaware")

    def resid(theta: np.ndarray) -> np.ndarray:
        beta_v = b_basis @ theta[:n_b_knots]
        n_v = n_basis @ theta[n_b_knots : n_b_knots + n_n_knots]
        ss_m = float(theta[-1])
        geom = build_geom_from_params(d, beta_v, ss_m)

        errs: list[np.ndarray] = []
        if tidal_cal:
            tab1 = precompute_tidal_mode_table(d, geom, n_v, np.array([q50]))
            for ep in cal_eps:
                w_sim = eval_tidal_pass_wse(d, tab1, ep)
                w_i = np.interp(ep["x_km"], x[::-1], w_sim[::-1])
                errs.append((w_i - ep["wse_m"]) / np.sqrt(len(w_i)))
        else:
            w50_s, _ = solve_steady_state(d, geom, n_v, q50, float(d["wse_p50_m"][-1]))
            w95_s, _ = solve_steady_state(d, geom, n_v, q95, float(d["wse_p95_m"][-1]))
            errs.append(0.9 * (w50_s - d["wse_p50_m"]) / np.sqrt(len(x)))
            errs.append(1.1 * (w95_s - d["wse_p95_m"]) / np.sqrt(len(x)))
            for ep in cal_eps:
                if float(ep["x_km"][0]) <= float(x[-1]) + 18.0:
                    eta_dn = float(np.median(ep["wse_m"][: min(2, len(ep["wse_m"]))]))
                else:
                    eta_dn = float(d["wse_p50_m"][-1])
                w_sim, _ = solve_steady_state(d, geom, n_v, ep["q_m3s"], eta_dn)
                w_i = np.interp(ep["x_km"], x[::-1], w_sim[::-1])
                wt = (
                    np.where(ep["x_km"] >= 0.45 * (float(x[0]) + float(x[-1])), 1.2, 0.5)
                    if cfg.tidal
                    else np.ones_like(w_i)
                )
                errs.append(wt * (w_i - ep["wse_m"]) / np.sqrt(len(w_i)))

        reg_b = b_reg_w * np.diff(theta[:n_b_knots])
        reg_n = np.r_[
            6.0 * (theta[n_b_knots : n_b_knots + n_n_knots] - n_prior),
            12.0 * np.diff(theta[n_b_knots : n_b_knots + n_n_knots]),
        ]
        return np.concatenate([*errs, reg_b, reg_n])

    x0 = np.r_[np.full(n_b_knots, b0), np.full(n_n_knots, n_prior), 0.85]
    lb = np.r_[np.full(n_b_knots, b_lo), np.full(n_n_knots, n_lo), 0.25]
    ub = np.r_[np.full(n_b_knots, b_hi), np.full(n_n_knots, n_hi), 2.5]
    max_ev = 14 if tidal_cal else 42
    opt = least_squares(resid, x0=x0, bounds=(lb, ub), max_nfev=max_ev)

    beta_opt = b_basis @ opt.x[:n_b_knots]
    n_opt = n_basis @ opt.x[n_b_knots : n_b_knots + n_n_knots]
    geom_opt = build_geom_from_params(d, beta_opt, float(opt.x[-1]))
    return geom_opt, beta_opt, n_opt


def analyze_river(cfg: EvalConfig, in_dir: Path) -> dict[str, Any]:
    d = subset_surveyed_domain(cfg, in_dir)
    wse_epochs = extract_clean_wse_epochs(d)
    geom, beta_opt, manning = calibrate_surveyed_corridor(d, wse_epochs)
    rc_dn = fit_empirical_tailwater_rating(d, wse_epochs)

    x = d["cell_x_km"]
    len_km = float(x[0] - x[-1])
    sm_len = max(3.0, min(9.0, 0.055 * len_km))
    sm_u = rbf_weights(x, x, sm_len)

    qq = d["q_quantiles_m3s"]
    q_min = max(18.0, 0.55 * float(qq[0]))
    q_grid = np.geomspace(q_min, cfg.q_sweep_max_m3s, 21)

    up_m = (x >= cfg.up_band_km[0]) & (x <= cfg.up_band_km[1])
    lo_m = (x >= cfg.lo_band_km[0]) & (x <= cfg.lo_band_km[1])

    du_list: list[float] = []
    rel_du_list: list[float] = []
    profiles: list[dict[str, Any]] = []
    for qv in q_grid:
        wse_s, u_s = solve_steady_state(d, geom, manning, float(qv), rc_dn(float(qv)), sm_u=sm_u)
        u_up = float(np.median(u_s[up_m]))
        u_lo = float(np.median(u_s[lo_m]))
        du_val = u_lo - u_up
        du_list.append(du_val)
        rel_du_list.append(du_val / max(u_up, 1e-6))
        profiles.append({"q_m3s": float(qv), "wse_m": wse_s, "u_ms": u_s, "u_up": u_up, "u_lo": u_lo})

    du_arr = np.asarray(du_list, dtype=np.float64)
    rel_du_arr = np.asarray(rel_du_list, dtype=np.float64)
    q_cross: float | None = None
    for i in range(len(du_arr) - 1):
        if du_arr[i] <= 0.0 < du_arr[i + 1]:
            frac = (0.0 - du_arr[i]) / max(du_arr[i + 1] - du_arr[i], 1e-12)
            q_cross = float(q_grid[i] + frac * (q_grid[i + 1] - q_grid[i]))
            break

    tidal_tab: dict[str, Any] | None = None
    if cfg.tidal:
        q_min_ep = min(e["q_m3s"] for e in wse_epochs)
        q_max_ep = max(e["q_m3s"] for e in wse_epochs)
        q_nodes_eval = np.geomspace(max(15.0, 0.85 * q_min_ep), 1.08 * q_max_ep, 6)
        tidal_tab = precompute_tidal_mode_table(d, geom, manning, q_nodes_eval)

    inv, w0, ss, _, _ = geom
    qr = d["q_ratio"]
    epochs: list[dict[str, Any]] = []
    rmses: list[float] = []

    def _band_noise_iqr(xv: np.ndarray, uv: np.ndarray) -> float:
        if len(xv) >= 4 and float(np.ptp(xv)) > 1.0:
            slope, intercept = np.polyfit(xv, uv, 1)
            resid = uv - (slope * xv + intercept)
            return float(np.subtract(*np.percentile(resid, [75, 25])))
        return float(np.subtract(*np.percentile(uv, [75, 25])))

    for ep in wse_epochs:
        xo = ep["x_km"]
        wo = ep["wse_m"]
        q_ep = ep["q_m3s"]

        if tidal_tab is not None:
            wse_ep_sim = eval_tidal_pass_wse(d, tidal_tab, ep)
        else:
            eta_dn = float(np.median(wo[: min(2, len(wo))])) if float(xo[0]) <= float(x[-1]) + 18.0 else rc_dn(q_ep)
            wse_ep_sim, _ = solve_steady_state(d, geom, manning, q_ep, eta_dn, sm_u=sm_u)

        w_sim_i = np.interp(xo, x[::-1], wse_ep_sim[::-1])
        ep_rmse = float(np.sqrt(np.mean((w_sim_i - wo) ** 2)))
        rmses.append(ep_rmse)

        w_cell = np.interp(x[::-1], xo, wo)[::-1]
        dep_cell = np.maximum(w_cell - inv, 0.35)
        area_cell_sm = sm_u @ (dep_cell * (w0 + ss * dep_cell))
        area_o = np.interp(xo, x[::-1], area_cell_sm[::-1])
        qr_o = np.interp(xo, x[::-1], qr[::-1])
        uo = (q_ep * qr_o) / np.maximum(area_o, 1.0)

        m_up = (xo >= cfg.up_band_km[0]) & (xo <= cfg.up_band_km[1])
        m_lo = (xo >= cfg.lo_band_km[0]) & (xo <= cfg.lo_band_km[1])
        u_up_med = float(np.median(uo[m_up]))
        u_lo_med = float(np.median(uo[m_lo]))
        du_ep = u_lo_med - u_up_med
        rel_du = du_ep / max(u_up_med, 1e-6)
        du_err = float(np.hypot(_band_noise_iqr(xo[m_up], uo[m_up]), _band_noise_iqr(xo[m_lo], uo[m_lo])) * 0.5)
        rel_du_err = min(du_err / max(u_up_med, 1e-6), 0.25)

        epochs.append(
            {
                "id": ep["id"],
                "date": ep["date"],
                "q_m3s": q_ep,
                "x_km": xo,
                "wse_m": wo,
                "wse_sim_m": wse_ep_sim,
                "wse_rmse_m": ep_rmse,
                "u_ms": uo,
                "u_up_ms": u_up_med,
                "du_ms": du_ep,
                "rel_du": rel_du,
                "du_err_ms": du_err,
                "rel_du_err": rel_du_err,
            }
        )

    u_star: float | None = None
    if q_cross is not None:
        u_up_arr = np.array([p["u_up"] for p in profiles], dtype=np.float64)
        u_star = float(np.interp(q_cross, q_grid, u_up_arr))

    return {
        "cfg": cfg,
        "x_km": x,
        "beta": beta_opt,
        "manning": manning,
        "wse_med_rmse_m": float(np.median(rmses)),
        "wse_p90_rmse_m": float(np.percentile(rmses, 90)),
        "q_quantiles_m3s": qq,
        "q_grid_m3s": q_grid,
        "du_grid_ms": du_arr,
        "rel_du_grid": rel_du_arr,
        "q_cross_m3s": q_cross,
        "u_star_ms": u_star,
        "profiles": profiles,
        "epochs": epochs,
    }


def _fmt_q(q_m3s: float) -> str:
    if q_m3s >= 1000.0:
        return f"{q_m3s / 1000.0:.2f}k" if q_m3s < 10_000.0 else f"{q_m3s / 1000.0:.1f}k"
    return f"{q_m3s:.0f}"


def _attach_sand_bypass_axis(ax: Any, show_label: bool = True) -> Any:
    """Attach right-hand twin y-axis showing Engelund-Hansen sand capacity ratio (U_lo / U_up)^5."""
    ylo, yhi = ax.get_ylim()
    span = max(yhi - ylo, 0.2)
    ax_qs = ax.twinx()
    ax_qs.set_ylim(ylo, yhi)
    ax_qs.spines["top"].set_visible(False)
    ax_qs.spines["left"].set_visible(False)
    ax_qs.spines["bottom"].set_visible(False)
    ax_qs.spines["right"].set_visible(True)
    ax_qs.spines["right"].set_color("#94a3b8")
    ax_qs.spines["right"].set_linewidth(0.75)

    candidates = [
        (0.001, "0.001×"),
        (0.03, "0.03×"),
        (0.25, "0.25×"),
        (1.0, "1× bypass"),
        (2.0, "2× scour"),
        (3.0, "3×"),
        (5.0, "5×"),
    ]
    ticks: list[float] = []
    labels: list[str] = []
    for rs, lbl in candidates:
        yv = (rs**0.2) - 1.0
        if ylo + 0.035 * span <= yv <= yhi - 0.035 * span:
            if not ticks or abs(yv - ticks[-1]) >= 0.075 * span:
                ticks.append(yv)
                labels.append(lbl)
    ax_qs.set_yticks(ticks)
    ax_qs.set_yticklabels(labels, fontsize=7.3, color="#475569")
    ax_qs.tick_params(axis="y", colors="#64748b", length=3, pad=2)
    if show_label:
        ax_qs.set_ylabel(
            "Sand capacity ratio $(U_{\\mathrm{lower}}/U_{\\mathrm{upper}})^5$",
            fontsize=8.3,
            color="#475569",
            labelpad=5,
        )
    return ax_qs


def _pick_showcase_epochs(epochs: list[dict[str, Any]], x: np.ndarray, p90_rmse: float) -> list[dict[str, Any]]:
    """Select 4 well-covered, quasi-steady SWOT passes spanning `[min, ~P35, ~P75, max]` discharge."""
    if any(e.get("force_showcase") for e in epochs):
        return [e for e in epochs if e.get("force_showcase")]
    min_bins = max(6, int(0.38 * len(x) / 4.0))
    steady_eps = [e for e in epochs if len(e["x_km"]) >= min_bins and e["wse_rmse_m"] <= max(0.55, 1.15 * p90_rmse)]
    pool = steady_eps if len(steady_eps) >= 4 else ([e for e in epochs if len(e["x_km"]) >= min_bins] or epochs)
    if len(pool) >= 4:
        pick_idx = [0, len(pool) // 3, (2 * len(pool)) // 3, len(pool) - 1]
    else:
        pick_idx = list(range(len(pool)))
    return [pool[i] for i in dict.fromkeys(pick_idx)]


def render_three_panel_river(res: dict[str, Any], out_png: Path, out_pdf: Path, normalized: bool = False) -> None:
    """Render 3-panel SWOT + 1D Saint-Venant figure obeying Tufte-minimal scientific-figures style."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 8.7,
            "axes.labelsize": 9.0,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.8,
            "pdf.fonttype": 42,
        }
    )

    cfg: EvalConfig = res["cfg"]
    x = res["x_km"]
    q_grid = res["q_grid_m3s"]
    du_grid = res["rel_du_grid"] if normalized else res["du_grid_ms"]
    q_cross = res["q_cross_m3s"]
    epochs = res["epochs"]

    fig = plt.figure(figsize=(13.5 if normalized else 13.2, 4.25), facecolor="white")
    gs = fig.add_gridspec(1, 3, width_ratios=[1.02, 1.08, 1.08 if normalized else 1.05], wspace=0.25)
    ax_wse = fig.add_subplot(gs[0, 0])
    ax_u = fig.add_subplot(gs[0, 1])
    ax_phase = fig.add_subplot(gs[0, 2])

    showcase_eps = _pick_showcase_epochs(epochs, x, res["wse_p90_rmse_m"])

    def classify_epoch(ep: dict[str, Any], rank_i: int, n_tot: int) -> tuple[str, str]:
        if q_cross is not None and ep["du_ms"] > 0.025 and ep["q_m3s"] >= 0.70 * q_cross:
            col = "#dc2626" if rank_i == n_tot - 1 else "#d97706"
            return col, "M2"
        if (
            q_cross is not None
            and abs(ep["rel_du"]) <= 0.06
            and ep["u_up_ms"] >= 0.35
            and 0.75 * q_cross <= ep["q_m3s"] <= 1.25 * q_cross
        ):
            return "#111827", "flat U"
        palette = ["#64748b", "#2563eb", "#0284c7", "#1e293b"]
        return palette[min(rank_i, len(palette) - 1)], "M1"

    # --- Panel a: Direct SWOT WSE eta(x) vs 1D Saint-Venant model ---
    wse_max = -1e9
    wse_min = 1e9
    for r_i, ep in enumerate(showcase_eps):
        col, _ = classify_epoch(ep, r_i, len(showcase_eps))
        w_sim = ep["wse_sim_m"]
        x_sim = ep.get("x_sim_km", x)
        ax_wse.plot(x_sim, w_sim, color=col, lw=1.5, alpha=0.90)
        ax_wse.scatter(ep["x_km"], ep["wse_m"], s=12, color=col, alpha=0.84, edgecolors="none", zorder=4)
        if "extra_x_km" in ep:
            ax_wse.scatter(
                ep["extra_x_km"], ep["extra_wse_m"], s=12, color=col, alpha=0.84, edgecolors="none", zorder=4
            )
        wse_max = max(wse_max, float(np.max(w_sim)), float(np.max(ep["wse_m"])))
        wse_min = min(wse_min, float(np.min(w_sim)), float(np.min(ep["wse_m"])))

    w_span = max(wse_max - wse_min, 1.0)
    ax_wse.set_xlim(float(x[0]) + 0.02 * float(x[0] - x[-1]), float(x[-1]) - 0.02 * float(x[0] - x[-1]))
    ax_wse.set_ylim(wse_min - 0.10 * w_span, wse_max + 0.36 * w_span)
    for r_i, ep in enumerate(reversed(showcase_eps)):
        orig_i = len(showcase_eps) - 1 - r_i
        col, reg_lbl = classify_epoch(ep, orig_i, len(showcase_eps))
        ax_wse.text(
            0.97,
            0.96 - 0.076 * r_i,
            f"SWOT {ep['id']} ({_fmt_q(ep['q_m3s'])} m³/s, {reg_lbl})",
            transform=ax_wse.transAxes,
            fontsize=6.7,
            color=col,
            fontweight="bold",
            ha="right",
            va="top",
        )
    ax_wse.text(
        0.03,
        0.96,
        f"{cfg.short_name}\n{cfg.survey_label}\nmed RMSE = {res['wse_med_rmse_m']:.2f} m",
        transform=ax_wse.transAxes,
        fontsize=6.6,
        color="#334155",
        va="top",
    )

    ax_wse.set_ylabel("Water-surface elevation $\\eta$ (m EGM2008)")
    ax_wse.set_xlabel("SWORD river distance from mouth (km)")
    ax_wse.text(-0.14, 1.05, "a", transform=ax_wse.transAxes, fontsize=10.5, fontweight="bold", va="top")

    # --- Panel b: SWOT-derived U(x) or normalized U(x)/U_upper vs Saint-Venant fan ---
    if normalized:
        ax_u.axhline(1.0, color="#64748b", ls=":", lw=1.05, zorder=1)
    u_max = 1.22 if normalized else 0.5
    for r_i, ep in enumerate(showcase_eps):
        col, _ = classify_epoch(ep, r_i, len(showcase_eps))
        m_idx = int(np.argmin(np.abs(q_grid - ep["q_m3s"])))
        prof_m = res["profiles"][m_idx]
        u_sim = prof_m["u_ms"] / max(prof_m["u_up"], 1e-6) if normalized else prof_m["u_ms"]
        u_ep = ep["u_ms"] / max(ep["u_up_ms"], 1e-6) if normalized else ep["u_ms"]
        ax_u.plot(x, u_sim, color=col, lw=1.5, alpha=0.85)
        ax_u.scatter(ep["x_km"], u_ep, s=12, color=col, alpha=0.80, edgecolors="none", zorder=5)
        u_max = max(u_max, float(np.max(u_sim)), float(np.percentile(u_ep, 97)))

    q_obs_hi = max(e["q_m3s"] for e in epochs)
    if q_grid[-1] > 1.25 * q_obs_hi:
        prof_hi = res["profiles"][-1]
        u_hi = prof_hi["u_ms"] / max(prof_hi["u_up"], 1e-6) if normalized else prof_hi["u_ms"]
        col_hi = "#dc2626" if du_grid[-1] > 0.0 else "#475569"
        ax_u.plot(x, u_hi, color=col_hi, lw=1.45, ls="--", alpha=0.88)
        u_max = max(u_max, float(np.max(u_hi)))
        hi_tag = "M2" if du_grid[-1] > 0.0 else "M1"
        ax_u.text(
            0.44,
            0.96,
            f"Model {_fmt_q(q_grid[-1])} m³/s ({hi_tag}, dashed)",
            transform=ax_u.transAxes,
            fontsize=6.7,
            color=col_hi,
            fontweight="bold",
            ha="center",
            va="top",
        )

    if cfg.flare_below_km is not None and cfg.flare_below_km > float(x[-1]):
        ax_u.axvspan(cfg.flare_below_km, float(x[-1]), color="#fef3c7", alpha=0.34, zorder=0)
        ax_u.text(
            0.5 * (cfg.flare_below_km + float(x[-1])),
            u_max * 1.17,
            cfg.flare_label,
            fontsize=6.2,
            color="#92400e",
            ha="center",
            va="top",
        )

    ax_u.set_xlim(float(x[0]) + 0.02 * float(x[0] - x[-1]), float(x[-1]) - 0.02 * float(x[0] - x[-1]))
    ax_u.set_ylim(0.0, u_max * 1.22)
    if normalized:
        ax_u.set_ylabel("Normalized velocity $U(x) / U_{\\mathrm{upper}}$")
    else:
        ax_u.set_ylabel("Active-channel velocity $U$ (m/s)")
    ax_u.set_xlabel("SWORD river distance from mouth (km)")
    ax_u.text(-0.14, 1.05, "b", transform=ax_u.transAxes, fontsize=10.5, fontweight="bold", va="top")

    # --- Panel c: All SWOT epochs on phase curve (Q / Q_bf when normalized, Q when dimensional) ---
    if normalized:
        q_scale = cfg.q_bf_m3s
        x_lbl = "Bankfull-normalized discharge $Q / Q_{\\mathrm{bf}}$"
    else:
        use_k = q_grid[-1] >= 2500.0
        q_scale = 1000.0 if use_k else 1.0
        q_unit = "10³ m³/s" if use_k else "m³/s"
        x_lbl = f"Mainstem discharge $Q$ ({q_unit})"

    qk = q_grid / q_scale
    ax_phase.axhline(0.0, color="#94a3b8", ls=":", lw=1.0)
    ax_phase.fill_between(qk, du_grid, 0.0, where=(du_grid <= 0.0), color="#dbeafe", alpha=0.40)
    ax_phase.fill_between(qk, 0.0, du_grid, where=(du_grid >= 0.0), color="#fed7aa", alpha=0.42)
    ax_phase.plot(qk, du_grid, color="#111827", lw=1.85, zorder=3)

    if normalized:
        ax_phase.axvline(1.0, color="#64748b", lw=0.95, ls="--", alpha=0.75, zorder=2)

    if q_cross is not None:
        ax_phase.scatter([q_cross / q_scale], [0.0], s=42, color="#dc2626", zorder=7)

    if cfg.q_cap_m3s is not None:
        ax_phase.axvline(cfg.q_cap_m3s / q_scale, color="#94a3b8", lw=0.95, ls="-.", zorder=2)

    eq = np.array([e["q_m3s"] / q_scale for e in epochs])
    edu = np.array([e["rel_du"] if normalized else e["du_ms"] for e in epochs])
    eerr = np.array([e["rel_du_err"] if normalized else e["du_err_ms"] for e in epochs])

    y_cap_hi = 0.52 if normalized else 1e9
    in_view = edu <= y_cap_hi
    m1_pts = (edu <= 0.0) & in_view
    m2_pts = (edu > 0.0) & in_view
    if np.any(m1_pts):
        ax_phase.errorbar(
            eq[m1_pts],
            edu[m1_pts],
            yerr=eerr[m1_pts],
            fmt="o",
            ms=4.2,
            color="#1d4ed8",
            ecolor="#93c5fd",
            elinewidth=0.8,
            alpha=0.85,
            zorder=5,
        )
    if np.any(m2_pts):
        ax_phase.errorbar(
            eq[m2_pts],
            edu[m2_pts],
            yerr=eerr[m2_pts],
            fmt="o",
            ms=4.4,
            color="#c2410c",
            ecolor="#fdba74",
            elinewidth=0.8,
            alpha=0.90,
            zorder=6,
        )

    edu_vis = edu[in_view] if np.any(in_view) else edu
    eerr_vis = eerr[in_view] if np.any(in_view) else eerr
    du_lo = min(float(np.min(du_grid)), float(np.min(edu_vis - eerr_vis)), -0.15)
    du_hi = max(float(np.max(du_grid)), float(np.max(edu_vis + eerr_vis)), 0.14)
    if normalized:
        du_lo = max(du_lo, -0.92)
        du_hi = min(du_hi, 0.52)
    d_span = max(du_hi - du_lo, 0.28)
    ax_phase.set_xlim(max(0.0, float(qk[0]) - 0.04 * float(qk[-1])), float(qk[-1]) * 1.05)
    ax_phase.set_ylim(du_lo - 0.08 * d_span, du_hi + 0.15 * d_span)

    if np.any(~in_view):
        ylo_p, yhi_p = ax_phase.get_ylim()
        out_idx = np.where(~in_view)[0]
        ax_phase.scatter(
            eq[out_idx],
            np.full(len(out_idx), yhi_p - 0.03 * (yhi_p - ylo_p)),
            marker="^",
            s=28,
            color="#c2410c",
            zorder=8,
        )

    n_m2_all = int(np.sum(edu > 0.0))
    info_lines = [f"$Q_{{\\mathrm{{bf}}}} = {_fmt_q(cfg.q_bf_m3s)}$ m³/s"]
    if q_cross is not None:
        info_lines.append(f"$Q^* = {_fmt_q(q_cross)}$ m³/s ({q_cross / cfg.q_bf_m3s:.2f} $Q_{{\\mathrm{{bf}}}}$)")
    else:
        info_lines.append("Permanent M1 ($Q^* \\gg Q_{\\max}$)")
    info_lines.append(f"SWOT: {n_m2_all}/{len(epochs)} passes $\\Delta U > 0$")
    ax_phase.text(
        0.04,
        0.96,
        "\n".join(info_lines),
        transform=ax_phase.transAxes,
        fontsize=6.5,
        color="#334155",
        va="top",
        ha="left",
        bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "edgecolor": "none", "alpha": 0.86},
        zorder=9,
    )

    if normalized:
        ax_phase.set_ylabel("Normalized divergence $\\Delta U / U_{\\mathrm{upper}}$")
        _attach_sand_bypass_axis(ax_phase, show_label=True)
    else:
        ax_phase.set_ylabel("Downstream $\\Delta U = U_{\\mathrm{lower}} - U_{\\mathrm{upper}}$ (m/s)")
    ax_phase.set_xlabel(x_lbl)
    ax_phase.text(-0.14, 1.05, "c", transform=ax_phase.transAxes, fontsize=10.5, fontweight="bold", va="top")

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def load_mississippi_calibrated_result(miss_json: Path) -> dict[str, Any]:
    """Load Lower Mississippi result using the exact ES-MDA unsteady posterior WSE (`posterior_state.npz`)."""
    ms = json.loads(miss_json.read_text())
    xm = np.asarray(ms["x_km"], dtype=np.float64)
    q_list = np.asarray(ms["q_list"], dtype=np.float64)
    u_mod = np.asarray(ms["u_model"], dtype=np.float64)
    wse_mod = np.asarray(ms["wse_model"], dtype=np.float64)
    up_m = (xm >= 280.0) & (xm <= 370.0)
    u_up_mod = np.median(u_mod[:, up_m], axis=1)
    du_tr = np.asarray(ms["du_trough"], dtype=np.float64)
    rel_du_mod = du_tr / np.maximum(u_up_mod, 1e-6)
    qs_m = float(ms["q_cross_m3s"])
    u_star = float(np.interp(qs_m, q_list, u_up_mod))

    has_post = MISS_INPUTS_NPZ.exists() and MISS_POST_NPZ.exists()
    bins_post: np.ndarray | None = None
    stage_post_bins: np.ndarray | None = None
    if has_post:
        inp = np.load(MISS_INPUTS_NPZ, allow_pickle=True)
        post = np.load(MISS_POST_NPZ, allow_pickle=True)
        n_g = len(MAINSTEM_GAUGES)
        bins_post = np.asarray(inp["bin_centers_km"], dtype=np.float64)
        stage_post_bins = np.asarray(post["post_stage"][:, n_g:], dtype=np.float64)

    by_id_raw = {e["id"]: e for e in ms["epochs"]}
    ep_out: list[dict[str, Any]] = []
    rmses_m: list[float] = []

    for e in ms["epochs"]:
        xe = np.asarray(e["x_km"], dtype=np.float64)
        ue = np.asarray(e["u_post"], dtype=np.float64)
        we = np.asarray(e["wse_m"], dtype=np.float64)
        m_up = (xe >= 280.0) & (xe <= 370.0)
        m_tr = (xe >= 115.0) & (xe <= 225.0)
        u_up_e = float(np.median(ue[m_up]))
        slope_u, int_u = np.polyfit(xe[m_up], ue[m_up], 1)
        slope_l, int_l = np.polyfit(xe[m_tr], ue[m_tr], 1)
        iqr_up = float(np.subtract(*np.percentile(ue[m_up] - (slope_u * xe[m_up] + int_u), [75, 25])))
        iqr_tr = float(np.subtract(*np.percentile(ue[m_tr] - (slope_l * xe[m_tr] + int_l), [75, 25])))
        du_err = float(np.hypot(iqr_up, iqr_tr) * 0.5)

        if bins_post is not None and stage_post_bins is not None:
            hr_med = int(round(float(e["day"]) * 24.0))
            hr_med = max(0, min(hr_med, stage_post_bins.shape[0] - 1))
            m_b = (bins_post >= -10.0) & (bins_post <= 500.0)
            x_sim_e = bins_post[m_b][::-1]
            w_sim_e = stage_post_bins[hr_med, m_b][::-1]
            w_sim_interp = np.interp(xe, bins_post[m_b], stage_post_bins[hr_med, m_b])
        else:
            m_idx = int(np.argmin(np.abs(q_list - float(e["q_m3s"]))))
            x_sim_e = xm
            w_sim_e = wse_mod[m_idx]
            w_sim_interp = np.interp(xe, xm[::-1], w_sim_e[::-1])

        ep_rmse = float(np.sqrt(np.mean((w_sim_interp - we) ** 2)))
        rmses_m.append(ep_rmse)

        rec: dict[str, Any] = {
            "id": e["id"],
            "date": f"Day {e['day']}",
            "q_m3s": float(e["q_m3s"]),
            "x_km": xe,
            "wse_m": we,
            "x_sim_km": x_sim_e,
            "wse_sim_m": w_sim_e,
            "wse_rmse_m": ep_rmse,
            "u_ms": ue,
            "u_up_ms": u_up_e,
            "du_ms": float(e["du_post"]),
            "rel_du": float(e["du_post"]) / max(u_up_e, 1e-6),
            "du_err_ms": du_err,
            "rel_du_err": min(du_err / max(u_up_e, 1e-6), 0.25),
            "force_showcase": e["id"] in ("C25B", "C26A", "C29A", "C31B"),
        }
        if e["id"] == "C31B" and "C32A" in by_id_raw:
            c32 = by_id_raw["C32A"]
            x32 = np.asarray(c32["x_km"], dtype=np.float64)
            w32 = np.asarray(c32["wse_m"], dtype=np.float64)
            m_ex = x32 > 438.0
            rec["extra_x_km"] = x32[m_ex]
            rec["extra_wse_m"] = w32[m_ex]
        ep_out.append(rec)

    ep_out.sort(key=lambda r: r["q_m3s"])
    cfg = EvalConfig(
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
        flare_label="Sill / pass\nQ loss",
        q_sweep_max_m3s=70126.0,
        q_bf_m3s=33000.0,
        q_bf_cite="Hudson & Kesel (2000); Nittrouer et al. (2012) bankfull capacity",
        q_cap_m3s=35400.0,
        q_cap_label="Bonnet Carré cap",
    )
    profiles = [
        {
            "q_m3s": float(q_list[i]),
            "wse_m": wse_mod[i],
            "u_ms": u_mod[i],
            "u_up": float(u_up_mod[i]),
        }
        for i in range(len(q_list))
    ]
    return {
        "cfg": cfg,
        "x_km": xm,
        "wse_med_rmse_m": float(np.median(rmses_m)),
        "wse_p90_rmse_m": float(np.percentile(rmses_m, 90)),
        "q_quantiles_m3s": np.array([7000.0, 12000.0, 16000.0, 20000.0, 26000.0, 31000.0, 34000.0]),
        "q_grid_m3s": q_list,
        "du_grid_ms": du_tr,
        "rel_du_grid": rel_du_mod,
        "q_cross_m3s": qs_m,
        "u_star_ms": u_star,
        "profiles": profiles,
        "epochs": ep_out,
    }


def render_fleet_synthesis(
    results: list[dict[str, Any]], miss_res: dict[str, Any], out_png: Path, out_pdf: Path
) -> None:
    """Render 2-panel 12-river synthesis: (a) literature bankfull Q/Q_bf, (b) hydrodynamic Q/Q* collapse."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 8.7,
            "axes.labelsize": 9.1,
            "xtick.labelsize": 8.1,
            "ytick.labelsize": 8.1,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.8,
            "pdf.fonttype": 42,
        }
    )

    fig = plt.figure(figsize=(12.6, 4.85), facecolor="white")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.12, 1.0], wspace=0.16)
    ax_bf = fig.add_subplot(gs[0, 0])
    ax_star = fig.add_subplot(gs[0, 1])

    ylo, yhi = -0.92, 0.52
    all_rivers = {r["cfg"].slug: r for r in [*results, miss_res]}

    # Muted geoscience palette grouped by physical coastal-backwater regime
    fleet_styles: list[tuple[str, str, str, str, str]] = [
        # (slug, color, line_style, marker, concise_label)
        ("apalachicola", "#d97706", "-", "o", "Apalachicola"),
        ("alabama", "#c2410c", "-", "s", "Alabama"),
        ("tombigbee", "#9a3412", "-", "^", "Tombigbee"),
        ("klamath", "#b45309", "-", "D", "Klamath"),
        ("altamaha", "#a16207", "--", "v", "Altamaha"),
        ("sacramento", "#0284c7", "-", "o", "Sacramento (weir-capped)"),
        ("mississippi", "#111827", "-", "o", "Lower Mississippi (spillway-capped)"),
        ("columbia", "#1d4ed8", "-.", "s", "Lower Columbia (Treaty-dammed)"),
        ("connecticut", "#0f766e", ":", "^", "Connecticut (flared estuary)"),
        ("neches", "#475569", ":", "D", "Neches (-15 m dredged canal)"),
        ("delaware", "#64748b", ":", "v", "Delaware (drowned bay)"),
        ("hudson", "#94a3b8", ":", "o", "Hudson (-29 m glacial fjord)"),
    ]

    # --- Panel a: All 12 surveyed-bed rivers on literature bankfull axis Q / Q_bf ---
    ax_bf.axhline(0.0, color="#94a3b8", ls=":", lw=1.0)
    ax_bf.axvline(1.0, color="#475569", ls="--", lw=1.0, alpha=0.80)
    ax_bf.axhspan(0.0, yhi, color="#fed7aa", alpha=0.16, zorder=0)
    ax_bf.axhspan(ylo, 0.0, color="#dbeafe", alpha=0.16, zorder=0)

    for slug, col, ls_code, mk, lbl in fleet_styles:
        res = all_rivers[slug]
        cfg: EvalConfig = res["cfg"]
        q_bf = cfg.q_bf_m3s
        x_bf = res["q_grid_m3s"] / q_bf
        y_rel = res["rel_du_grid"]
        lw = 2.0 if slug == "mississippi" else 1.45

        if cfg.q_cap_m3s is not None:
            cap_r = cfg.q_cap_m3s / q_bf
            m_obs = x_bf <= cap_r * 1.06
            ax_bf.plot(x_bf[m_obs], y_rel[m_obs], color=col, lw=lw, ls=ls_code, alpha=0.92)
            ax_bf.plot(x_bf[~m_obs], y_rel[~m_obs], color=col, lw=1.25, ls="--", alpha=0.60)
        else:
            ax_bf.plot(x_bf, y_rel, color=col, lw=lw, ls=ls_code, alpha=0.88)

        eq = np.array([e["q_m3s"] / q_bf for e in res["epochs"]])
        edu = np.array([e["rel_du"] for e in res["epochs"]])
        vis = (edu <= yhi) & (eq <= 2.45)
        sz = 22 if slug == "mississippi" else 13
        ax_bf.scatter(
            eq[vis],
            edu[vis],
            s=sz,
            marker=mk,
            color=col,
            alpha=0.68,
            edgecolors="none",
            label=f"{lbl} ($Q_{{\\mathrm{{bf}}}}={_fmt_q(q_bf)}$)",
        )
        if res["q_cross_m3s"] is not None:
            qx_bf = res["q_cross_m3s"] / q_bf
            if qx_bf <= 2.45:
                ax_bf.scatter([qx_bf], [0.0], s=26, color=col, edgecolors="white", linewidths=0.6, zorder=7)

    ax_bf.text(
        1.03,
        0.46,
        "$Q = Q_{\\mathrm{bf}}$",
        fontsize=7.3,
        color="#334155",
        fontweight="bold",
        va="top",
    )
    ax_bf.legend(
        frameon=False,
        fontsize=5.95,
        loc="lower right",
        bbox_to_anchor=(0.995, 0.155),
        ncol=2,
        columnspacing=0.7,
        handletextpad=0.30,
        labelspacing=0.24,
    )
    ax_bf.set_xlim(0.0, 2.45)
    ax_bf.set_ylim(ylo, yhi)
    ax_bf.set_ylabel("Dimensionless velocity divergence $\\Delta U / U_{\\mathrm{upper}}$")
    ax_bf.set_xlabel("Literature bankfull-normalized discharge $Q / Q_{\\mathrm{bf}}$")
    ax_bf.text(-0.12, 1.04, "a", transform=ax_bf.transAxes, fontsize=10.5, fontweight="bold", va="top")

    # --- Panel b: Hydrodynamic collapse onto Q / Q* across all rivers with finite Q* ---
    ax_star.axhline(0.0, color="#94a3b8", ls=":", lw=1.0)
    ax_star.axvline(1.0, color="#dc2626", ls="--", lw=1.0, alpha=0.78)
    ax_star.axhspan(0.0, yhi, color="#fed7aa", alpha=0.16, zorder=0)
    ax_star.axhspan(ylo, 0.0, color="#dbeafe", alpha=0.16, zorder=0)

    for slug, col, ls_code, mk, lbl in fleet_styles:
        res = all_rivers[slug]
        q_star = res["q_cross_m3s"]
        if q_star is None:
            continue
        cfg = res["cfg"]
        x_st = res["q_grid_m3s"] / q_star
        y_rel = res["rel_du_grid"]
        lw = 2.0 if slug == "mississippi" else 1.5
        u_st = res["u_star_ms"]
        short_nm = lbl.split(" (")[0]

        if cfg.q_cap_m3s is not None:
            cap_s = cfg.q_cap_m3s / q_star
            m_obs = x_st <= cap_s * 1.06
            ax_star.plot(x_st[m_obs], y_rel[m_obs], color=col, lw=lw, ls=ls_code, alpha=0.92)
            ax_star.plot(x_st[~m_obs], y_rel[~m_obs], color=col, lw=1.25, ls="--", alpha=0.60)
        else:
            ax_star.plot(x_st, y_rel, color=col, lw=lw, ls=ls_code, alpha=0.90)

        eq = np.array([e["q_m3s"] / q_star for e in res["epochs"]])
        edu = np.array([e["rel_du"] for e in res["epochs"]])
        vis = (edu <= yhi) & (eq <= 3.35)
        sz = 22 if slug == "mississippi" else 14
        ax_star.scatter(
            eq[vis],
            edu[vis],
            s=sz,
            marker=mk,
            color=col,
            alpha=0.72,
            edgecolors="none",
            label=f"{short_nm} ($Q^*/Q_{{\\mathrm{{bf}}}}={q_star / cfg.q_bf_m3s:.2f}$, $U^*={u_st:.2f}$ m/s)",
        )

    ax_star.scatter([1.0], [0.0], s=50, color="#dc2626", zorder=8)
    ax_star.annotate(
        "$Q / Q^* = 1$\n($U_{\\mathrm{lower}} = U_{\\mathrm{upper}}$)",
        xy=(0.97, 0.02),
        xytext=(0.12, 0.34),
        fontsize=7.1,
        color="#dc2626",
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": "#dc2626", "lw": 0.9},
    )
    ax_star.legend(
        frameon=False,
        fontsize=6.25,
        loc="lower right",
        handletextpad=0.35,
        labelspacing=0.28,
    )
    ax_star.set_xlim(0.0, 3.35)
    ax_star.set_ylim(ylo, yhi)
    ax_star.set_yticklabels([])
    ax_star.set_xlabel("Crossover-normalized discharge $Q / Q^*$")
    ax_star.text(-0.06, 1.04, "b", transform=ax_star.transAxes, fontsize=10.5, fontweight="bold", va="top")
    _attach_sand_bypass_axis(ax_star, show_label=True)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def export_multi_river_widget_json(results: list[dict[str, Any]], miss_res: dict[str, Any], out_json: Path) -> None:
    """Export compact 12-river JSON including literature bankfull Q_bf and per-overpass simulated WSE."""
    rivers_payload = []
    for res in [*results, miss_res]:
        cfg: EvalConfig = res["cfg"]
        x = res["x_km"]
        nx = len(x)
        ixm = np.unique(np.round(np.linspace(0, nx - 1, min(nx, 24))).astype(int))
        x_sub = x[ixm]

        eps = res["epochs"]
        steady_pool = [e for e in eps if e["wse_rmse_m"] <= max(0.55, 1.15 * res["wse_p90_rmse_m"])]
        if len(steady_pool) < 6:
            steady_pool = eps
        if len(steady_pool) > 7:
            eidx = np.unique(np.round(np.linspace(0, len(steady_pool) - 1, 7)).astype(int))
            eps_sub = [steady_pool[int(i)] for i in eidx]
        else:
            eps_sub = steady_pool

        n_prof = len(res["profiles"])
        q_fan_idx = np.unique(np.round(np.linspace(0, n_prof - 1, min(5, n_prof))).astype(int)).tolist()

        ep_records = []
        for e in eps_sub:
            x_sim_src = e.get("x_sim_km", x)
            w_sim_on_sub = np.interp(x_sub, x_sim_src[::-1], e["wse_sim_m"][::-1])
            ne = len(e["x_km"])
            ixe = np.unique(np.round(np.linspace(0, ne - 1, min(ne, 18))).astype(int))
            ep_records.append(
                {
                    "id": e["id"],
                    "date": e["date"],
                    "q": round(e["q_m3s"], 1),
                    "rmse": round(e["wse_rmse_m"], 2),
                    "u_up": round(e["u_up_ms"], 3),
                    "du": round(e["du_ms"], 3),
                    "rel_du": round(e["rel_du"], 3),
                    "wse_sim": np.round(w_sim_on_sub, 2).tolist(),
                    "x": np.round(e["x_km"][ixe], 1).tolist(),
                    "wse": np.round(e["wse_m"][ixe], 2).tolist(),
                    "u": np.round(e["u_ms"][ixe], 2).tolist(),
                }
            )

        rivers_payload.append(
            {
                "slug": cfg.slug,
                "name": cfg.short_name,
                "survey": cfg.survey_label,
                "med_rmse": round(res["wse_med_rmse_m"], 2),
                "q_bf": round(cfg.q_bf_m3s, 1),
                "q_bf_cite": cfg.q_bf_cite,
                "q_cross": round(res["q_cross_m3s"], 1) if res["q_cross_m3s"] is not None else None,
                "q_p50": round(float(res["q_quantiles_m3s"][3]), 1),
                "u_star": round(res["u_star_ms"], 2) if res["u_star_ms"] is not None else None,
                "q_cap": cfg.q_cap_m3s,
                "n_epochs_total": len(eps),
                "n_m2_epochs": int(sum(1 for e in eps if e["du_ms"] > 0.0)),
                "x_km": np.round(x_sub, 1).tolist(),
                "q_grid": np.round(res["q_grid_m3s"], 1).tolist(),
                "du_grid": np.round(res["du_grid_ms"], 2).tolist(),
                "rel_du_grid": np.round(res["rel_du_grid"], 2).tolist(),
                "q_fan": [round(float(res["q_grid_m3s"][i]), 1) for i in q_fan_idx],
                "u_up_fan": [round(float(res["profiles"][i]["u_up"]), 3) for i in q_fan_idx],
                "wse_fan": [np.round(res["profiles"][i]["wse_m"][ixm], 2).tolist() for i in q_fan_idx],
                "u_fan": [np.round(res["profiles"][i]["u_ms"][ixm], 2).tolist() for i in q_fan_idx],
                "epochs": ep_records,
                "all_pts": [
                    [
                        round(e["q_m3s"], 1 if e["q_m3s"] < 500 else 0),
                        round(e["du_ms"], 2),
                        round(e["rel_du"], 2),
                    ]
                    for e in eps
                ],
            }
        )

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps({"rivers": rivers_payload}, separators=(",", ":")))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--in-dir", type=Path, default=DEFAULT_IN_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--miss-json", type=Path, default=DEFAULT_MISS_JSON)
    parser.add_argument("--widget-json", type=Path, default=None)
    args = parser.parse_args()

    results: list[dict[str, Any]] = []
    for cfg in EVAL_CONFIGS:
        res = analyze_river(cfg, args.in_dir)
        results.append(res)
        render_three_panel_river(
            res,
            args.out_dir / f"{cfg.slug}_swot_m2.png",
            args.out_dir / f"{cfg.slug}_swot_m2.pdf",
            normalized=False,
        )
        render_three_panel_river(
            res,
            args.out_dir / f"{cfg.slug}_swot_m2_norm.png",
            args.out_dir / f"{cfg.slug}_swot_m2_norm.pdf",
            normalized=True,
        )
        n_m2 = sum(1 for e in res["epochs"] if e["du_ms"] > 0.0)
        if res["q_cross_m3s"] is not None:
            qs_str = f"{res['q_cross_m3s']:.0f} ({res['q_cross_m3s'] / cfg.q_bf_m3s:.2f} Q_bf)"
        else:
            qs_str = "None (permanent M1)"
        print(
            f"[{cfg.slug:12s}] {cfg.survey_label:26s} | med_RMSE={res['wse_med_rmse_m']:.3f} m | "
            f"n_med={np.median(res['manning']):.3f} | Q_bf={cfg.q_bf_m3s:6.0f} | Q*={qs_str:21s} | "
            f"SWOT={len(res['epochs']):3d} ({n_m2:2d} M2)",
            flush=True,
        )

    miss_j = args.miss_json
    if not miss_j.exists():
        raise FileNotFoundError(
            f"Mississippi SWOT M2 compact JSON not found: {miss_j}. "
            "Pass --miss-json or set VENANT_MISSISSIPPI_SWOT_M2_JSON."
        )
    miss_res = load_mississippi_calibrated_result(miss_j)
    render_three_panel_river(
        miss_res,
        args.out_dir / "mississippi_swot_m2_norm.png",
        args.out_dir / "mississippi_swot_m2_norm.pdf",
        normalized=True,
    )
    m_cfg = miss_res["cfg"]
    print(
        f"[mississippi ] {m_cfg.survey_label:26s} | med_RMSE={miss_res['wse_med_rmse_m']:.3f} m | "
        f"Q_bf={m_cfg.q_bf_m3s:6.0f} | Q*={miss_res['q_cross_m3s']:.0f} "
        f"({miss_res['q_cross_m3s'] / m_cfg.q_bf_m3s:.2f} Q_bf) | SWOT={len(miss_res['epochs']):3d}",
        flush=True,
    )

    render_fleet_synthesis(
        results,
        miss_res,
        args.out_dir / "fleet_m1_m2_collapse.png",
        args.out_dir / "fleet_m1_m2_collapse.pdf",
    )
    if args.widget_json is not None:
        export_multi_river_widget_json(results, miss_res, args.widget_json)
    print(f"Saved 12-river surveyed-corridor figures & fleet collapse to {args.out_dir}")


if __name__ == "__main__":
    main()
