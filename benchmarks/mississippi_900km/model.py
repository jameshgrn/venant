"""Survey-informed 923-km Lower Mississippi network builder and parameterization.

Spans Arkansas City, AR (x_km = +912.14 km) to Southwest Pass / Pilots Station East
(x_km = -10.86 km) at dx = 1,000 m (923 cells) in a unified ITRF2014/EGM2008 vertical datum.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))

import venant  # noqa: E402

HOUR_S = 3_600.0
DAY_S = 86_400.0

X_UP_KM = 912.14
X_DOWN_KM = -10.86
TOTAL_LEN_M = (X_UP_KM - X_DOWN_KM) * 1_000.0
N_CELLS = 923

# Key tributary, diversion, and distributary locations (SWORD x_km)
X_UPPER_GAIN_START_KM = 905.0
X_UPPER_GAIN_END_KM = 740.0
X_YAZOO_KM = 726.00
X_BIG_BLACK_KM = 673.20
X_HOMOCHITTO_KM = 535.00
X_ORCC_KM = 513.40
X_BOHEMIA_KM = 85.00
X_EAST_PASSES_KM = 50.40
X_BAPTISTE_KM = 30.50
X_VENICE_PASSES_KM = 24.00
X_HEAD_PASSES_KM = 11.39

CELERITY_LOWER_KM_PER_DAY = 160.0

# Spatial control knots for smooth C^inf Gaussian RBF adjustments
BED_KNOTS_KM = np.array(
    [912.14, 815.0, 723.4, 630.0, 540.0, 455.0, 381.36, 260.0, 134.03, -10.86],
    dtype=np.float64,
)
# Tighter bounds (+/- 1.8m) where bank-to-bank CoNED/eHydro exists (<= 381 km),
# broader (+/- 4.0m) in crossing-only eHydro reaches (455..912 km)
BED_KNOT_HALF_RANGE_M = np.array(
    [3.8, 4.0, 3.5, 4.0, 3.5, 3.2, 2.0, 1.8, 1.6, 1.8],
    dtype=np.float64,
)

MANNING_KNOTS_KM = np.array(
    [912.14, 805.0, 723.4, 592.6, 495.0, 381.36, 260.0, 134.03, -10.86],
    dtype=np.float64,
)

# 16 mainstem validation/assimilation gauges ordered upstream -> downstream
MAINSTEM_GAUGES: tuple[tuple[str, float], ...] = (
    ("arkansas_city", 912.14),
    ("greenville", 875.30),
    ("lake_providence", 804.90),
    ("vicksburg", 723.40),
    ("natchez", 592.60),
    ("knox_ldg", 512.00),
    ("tarbert_ldg", 500.00),
    ("red_river_ldg", 493.40),
    ("st_francisville", 427.80),
    ("baton_rouge", 381.36),
    ("donaldsonville", 291.50),
    ("reserve", 234.90),
    ("new_orleans", 177.60),
    ("belle_chasse", 134.03),
    ("venice", 28.50),
    ("pilottown_msl", 14.80),
)


@dataclass(frozen=True)
class PriorGeometry:
    """Survey-informed prior cross-section geometry along the 923 1-km cells."""

    dx_m: float
    cell_dist_m: np.ndarray
    cell_x_km: np.ndarray
    bed_invert_m: np.ndarray
    bottom_width_m: np.ndarray
    side_slope: np.ndarray
    manning_rel_factor: np.ndarray
    d_p50_m: np.ndarray
    h_hyd_p50_m: np.ndarray
    z_hyd_bed_m: np.ndarray
    thalweg_m: np.ndarray
    wse_p05_m: np.ndarray
    wse_p50_m: np.ndarray
    wse_p95_m: np.ndarray
    batture_weight: np.ndarray
    bed_basis: np.ndarray
    manning_basis: np.ndarray


def _sigmoid(x: np.ndarray | float) -> np.ndarray:
    return np.asarray(1.0 / (1.0 + np.exp(-np.clip(x, -12.0, 12.0))), dtype=np.float64)


def _logit(p: np.ndarray | float) -> np.ndarray:
    p_c = np.clip(p, 1e-4, 1.0 - 1e-4)
    return np.asarray(np.log(p_c / (1.0 - p_c)), dtype=np.float64)


def rbf_weights(x_eval_km: np.ndarray, knots_km: np.ndarray, length_scale_km: float) -> np.ndarray:
    diff = (x_eval_km[:, None] - knots_km[None, :]) / length_scale_km
    # Shift by row-wise min squared distance so partition-of-unity never underflows far from sparse knots
    half_d2 = 0.5 * diff * diff
    half_d2 = half_d2 - np.min(half_d2, axis=1, keepdims=True)
    raw = np.exp(-np.clip(half_d2, 0.0, 700.0))
    return raw / np.sum(raw, axis=1, keepdims=True)


def build_survey_prior_geometry(inputs_dir: Path) -> PriorGeometry:
    """Fuse CoNED (-10.9..381.4 km), 113 eHydro surveys, USGS ADCP, and SWOT/SWORD isolines."""
    with np.load(inputs_dir / "mississippi_900km_inputs.npz") as z:
        cell_dist_m = z["cell_dist_m"].astype(np.float64)
        cell_x_km = z["cell_x_km"].astype(np.float64)
        wse_p05 = z["wse_p05"].astype(np.float64)
        wse_p50 = z["wse_p50"].astype(np.float64)
        wse_p95 = z["wse_p95"].astype(np.float64)
        cell_w20 = z["cell_w20"].astype(np.float64)
        cell_w50 = z["cell_w50"].astype(np.float64)
        cell_w80 = z["cell_w80"].astype(np.float64)
        coned_x_asc = z["coned_x_asc"].astype(np.float64)
        coned_inv_egm = z["coned_inv_egm"].astype(np.float64)
        coned_w0 = z["coned_w0"].astype(np.float64)
        coned_ss = z["coned_ss"].astype(np.float64)

    eh = pd.read_parquet(inputs_dir / "ehydro_nodes_egm08.parquet").sort_values("x_km")
    adcp = pd.read_csv(inputs_dir / "adcp_benchmarks.csv").sort_values("x_km")

    dx_m = TOTAL_LEN_M / N_CELLS

    # 1. Vetted continuous USACE eHydro thalweg (m EGM2008) smoothed at 5 km scale
    kern_5km = rbf_weights(cell_x_km, cell_x_km, 5.0)
    thal_raw = np.interp(cell_x_km, eh["x_km"].to_numpy(float), eh["thalweg_smooth_egm08_m"].to_numpy(float))
    thalweg_m = kern_5km @ thal_raw
    h_thal_p50 = np.maximum(wse_p50 - thalweg_m, 8.0)

    # 2. Upper-river (> 381 km) prior hydraulic depth H_p50 = A_50 / W_50:
    #    Fuse ADCP shape ratios phi = H_ADCP / H_thal with dense eHydro wet-mean where available
    reliable_adcp = adcp[adcp["n_adcp"] >= 7].copy()
    adcp_x = reliable_adcp["x_km"].to_numpy(float)
    adcp_h50 = reliable_adcp["H_p50_m"].to_numpy(float)
    adcp_hthal = np.interp(adcp_x, cell_x_km[::-1], h_thal_p50[::-1])
    adcp_phi = np.clip(adcp_h50 / np.maximum(adcp_hthal, 6.0), 0.48, 0.76)

    # Smoothly interpolate shape factor phi(x) across 381..1089 km
    phi_upper = np.interp(cell_x_km, adcp_x, adcp_phi)
    phi_upper = rbf_weights(cell_x_km, cell_x_km, 25.0) @ phi_upper
    h_upper_p50 = phi_upper * h_thal_p50

    # Blend with direct eHydro wet-channel mean depth in dense surveyed reaches (e.g. 381..590 km)
    eh_valid = eh[eh["ehydro_wet_mean_egm08_m"].notna() & (eh["ehydro_wet_n"] >= 25)].copy()
    if not eh_valid.empty:
        eh_x = eh_valid["x_km"].to_numpy(float)
        eh_wse50 = np.interp(eh_x, cell_x_km[::-1], wse_p50[::-1])
        eh_h_wet = np.clip(eh_wse50 - eh_valid["ehydro_wet_mean_egm08_m"].to_numpy(float), 7.5, 28.0)
        # Local density weight: high where eHydro nodes are within 4 km, zero in wide survey gaps
        min_dist_km = np.min(np.abs(cell_x_km[:, None] - eh_x[None, :]), axis=1)
        w_eh = 0.45 * np.exp(-0.5 * (min_dist_km / 4.0) ** 2)
        eh_h_interp = rbf_weights(cell_x_km, eh_x, 8.0) @ eh_h_wet
        h_upper_p50 = (1.0 - w_eh) * h_upper_p50 + w_eh * eh_h_interp

    h_upper_p50 = np.clip(h_upper_p50, 8.5, 25.0)

    # Solve upper trapezoid (bed_up, w0_up, ss_up) matching (W_50, H_50) and SWOT dW/dWSE
    dw_deta = (cell_w80 - cell_w20) / np.maximum(wse_p95 - wse_p05, 1.5)
    ss_obs = np.clip(0.5 * dw_deta, 1.5, 11.0)
    ss_up = np.minimum(ss_obs, 0.21 * cell_w50 / h_upper_p50)
    disc_up = np.maximum(cell_w50**2 - 4.0 * ss_up * cell_w50 * h_upper_p50, (0.35 * cell_w50) ** 2)
    d50_up = (cell_w50 - np.sqrt(disc_up)) / (2.0 * ss_up)
    w0_up = np.maximum(cell_w50 - 2.0 * ss_up * d50_up, 120.0)
    bed_up = wse_p50 - d50_up

    checked_csv = REPO_ROOT / "bench-results/lower-mississippi/checked/cells.csv"
    coned_df = pd.read_csv(checked_csv)
    coned_x_raw = coned_df["chainage_m"].to_numpy(float) / 1_000.0 - 17.50
    coned_n_raw = coned_df["n"].to_numpy(float)[np.argsort(coned_x_raw)]
    # Normalize CoNED section conveyance roughness relative to its local baseline trend so
    # cell-level conveyance geometry corrections survive smooth n(x) scaling
    coned_n_smooth = rbf_weights(coned_x_asc, coned_x_asc, 25.0) @ coned_n_raw
    coned_n_rel = np.clip(coned_n_raw / np.maximum(coned_n_smooth, 0.012), 0.75, 1.35)

    # 3. Lower-river (<= 381.36 km) surveyed CoNED + USACE eHydro bank-to-bank sections
    kern_coned = rbf_weights(cell_x_km, coned_x_asc, 3.0)
    bed_lo = kern_coned @ coned_inv_egm
    w0_lo = np.maximum(kern_coned @ coned_w0, 120.0)
    ss_lo = np.clip(kern_coned @ coned_ss, 0.5, 25.0)
    n_rel_lo = kern_coned @ coned_n_rel

    # 4. Smooth 8-km C^inf blend across Baton Rouge (381.36 km)
    alpha_up = _sigmoid((cell_x_km - 381.36) / 4.0)
    bed_invert_m = (1.0 - alpha_up) * bed_lo + alpha_up * bed_up
    bottom_width_m = (1.0 - alpha_up) * w0_lo + alpha_up * w0_up
    side_slope = (1.0 - alpha_up) * ss_lo + alpha_up * ss_up
    manning_rel_factor = (1.0 - alpha_up) * n_rel_lo + alpha_up * 1.0

    # Guarantee strictly wet low-flow margin everywhere prior to calibration
    bed_invert_m = np.minimum(bed_invert_m, wse_p05 - 4.5)

    d_p50_m = np.maximum(wse_p50 - bed_invert_m, 4.0)
    area_p50 = d_p50_m * (bottom_width_m + side_slope * d_p50_m)
    topw_p50 = bottom_width_m + 2.0 * side_slope * d_p50_m
    h_hyd_p50_m = area_p50 / topw_p50
    z_hyd_bed_m = wse_p50 - h_hyd_p50_m

    # Batture storage weight: wide leveed batture floodplain above Baton Rouge (381..912 km),
    # narrow levee-hugged corridor below Baton Rouge (85..381 km), open birdfoot below 85 km
    batture_weight = 0.12 + 0.88 * _sigmoid((cell_x_km - 385.0) / 25.0)

    return PriorGeometry(
        dx_m=dx_m,
        cell_dist_m=cell_dist_m,
        cell_x_km=cell_x_km,
        bed_invert_m=bed_invert_m,
        bottom_width_m=bottom_width_m,
        side_slope=side_slope,
        manning_rel_factor=manning_rel_factor,
        d_p50_m=d_p50_m,
        h_hyd_p50_m=h_hyd_p50_m,
        z_hyd_bed_m=z_hyd_bed_m,
        thalweg_m=thalweg_m,
        wse_p05_m=wse_p05,
        wse_p50_m=wse_p50,
        wse_p95_m=wse_p95,
        batture_weight=batture_weight,
        bed_basis=rbf_weights(cell_x_km, BED_KNOTS_KM, 45.0),
        manning_basis=rbf_weights(cell_x_km, MANNING_KNOTS_KM, 52.0),
    )


def unconstrained_to_physical(u: np.ndarray) -> dict[str, np.ndarray]:
    """Map latent vectors u of shape (26, N_e) or (26,) to bounded physical parameters."""
    u_arr = np.asarray(u, dtype=np.float64)
    is_1d = u_arr.ndim == 1
    if is_1d:
        u_arr = u_arr[:, None]

    # u[0:10]: residual bed elevation adjustments (m) around survey-informed prior
    bed_delta_knots = BED_KNOT_HALF_RANGE_M[:, None] * (2.0 * _sigmoid(u_arr[0:10]) - 1.0)
    # u[10:19]: 9 spatial Manning n knots in [0.015, 0.044] s/m^(1/3)
    n_knots = 0.015 + 0.029 * _sigmoid(u_arr[10:19])
    # u[19]: bankfull batture activation offset above P50 depth in [0.8, 7.5] m
    bankfull_offset_m = 0.8 + 6.7 * _sigmoid(u_arr[19])
    # u[20]: upper-river batture off-channel storage slope in [5.0, 260.0]
    storage_slope_upper = 5.0 + 255.0 * _sigmoid(u_arr[20])
    # u[21]: Arkansas City inflow rating multiplier in [0.95, 1.07]
    ark_inflow_scale = 0.95 + 0.12 * _sigmoid(u_arr[21])
    # u[22]: Upper-corridor ungauged + Yazoo/Big-Black lateral gain multiplier in [0.55, 1.50]
    upper_gain_scale = 0.55 + 0.95 * _sigmoid(u_arr[22])
    # u[23]: ORCC total outflow multiplier in [0.88, 1.18]
    orcc_scale = 0.88 + 0.30 * _sigmoid(u_arr[23])
    # u[24]: Upper birdfoot delta distributary fraction (Neptune/Olga/Baptiste) in [0.18, 0.46]
    f_upper_delta = 0.18 + 0.28 * _sigmoid(u_arr[24])
    # u[25]: Lower birdfoot / Head of Passes distributary fraction in [0.24, 0.52]
    f_lower_raw = 0.24 + 0.28 * _sigmoid(u_arr[25])

    tot_div = f_upper_delta + f_lower_raw
    scale_div = np.minimum(1.0, 0.86 / np.maximum(tot_div, 1e-6))
    f_upper_delta = f_upper_delta * scale_div
    f_lower_delta = f_lower_raw * scale_div

    out = {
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
    if is_1d:
        return {k: v[:, 0] if v.ndim == 2 and v.shape[0] > 1 else v.ravel()[0] for k, v in out.items()}
    return out


def sample_informed_prior(n_ens: int, rng: np.random.Generator) -> np.ndarray:
    """Sample survey-informed prior ensemble u of shape (26, n_ens)."""
    u = np.zeros((26, n_ens), dtype=np.float64)

    # Correlated zero-mean prior on bed adjustments (smooth 95-km correlation length)
    d_bed = (BED_KNOTS_KM[:, None] - BED_KNOTS_KM[None, :]) / 95.0
    cov_bed = (0.55**2) * np.exp(-0.5 * d_bed * d_bed) + (0.12**2) * np.eye(len(BED_KNOTS_KM))
    u[0:10] = np.linalg.cholesky(cov_bed) @ rng.standard_normal((10, n_ens))

    # Prior Manning profile resolving the Belle Chasse (134 km) roughness transition
    n_prior_vals = np.array(
        [0.0330, 0.0320, 0.0295, 0.0275, 0.0275, 0.0285, 0.0285, 0.0215, 0.0185],
        dtype=np.float64,
    )
    n0 = _logit((n_prior_vals - 0.015) / 0.029)
    d_n = (MANNING_KNOTS_KM[:, None] - MANNING_KNOTS_KM[None, :]) / 110.0
    cov_n = (0.55**2) * np.exp(-0.5 * d_n * d_n) + (0.12**2) * np.eye(len(MANNING_KNOTS_KM))
    u[10:19] = n0[:, None] + np.linalg.cholesky(cov_n) @ rng.standard_normal((9, n_ens))

    u[19] = float(_logit((3.2 - 0.8) / 6.7)) + 0.65 * rng.standard_normal(n_ens)
    u[20] = float(_logit((75.0 - 5.0) / 255.0)) + 0.70 * rng.standard_normal(n_ens)
    u[21] = float(_logit((1.01 - 0.95) / 0.12)) + 0.45 * rng.standard_normal(n_ens)
    u[22] = float(_logit((1.00 - 0.55) / 0.95)) + 0.50 * rng.standard_normal(n_ens)
    u[23] = float(_logit((1.02 - 0.88) / 0.30)) + 0.45 * rng.standard_normal(n_ens)
    # Field birdfoot partition: ~32% eastern + ~44% Venice/Head-of-Passes = ~76% total (24% SW Pass)
    u[24] = float(_logit((0.32 - 0.18) / 0.28)) + 0.50 * rng.standard_normal(n_ens)
    u[25] = float(_logit((0.44 - 0.24) / 0.28)) + 0.50 * rng.standard_normal(n_ens)
    return u


def member_channel_arrays(
    geom: PriorGeometry,
    phys_1d: dict[str, Any],
    *,
    bed_override_m: np.ndarray | None = None,
    preserve_bankfull_elevation: bool = True,
) -> dict[str, np.ndarray]:
    """Compute per-cell (bed, width, side_slope, manning, storage_depth, storage_slope, h_hyd_p50)."""
    bed_delta = geom.bed_basis @ np.asarray(phys_1d["bed_delta_knots"], dtype=np.float64)
    bed_cal = np.minimum(geom.bed_invert_m + bed_delta, geom.wse_p05_m - 3.5)

    manning = (geom.manning_basis @ np.asarray(phys_1d["n_knots"], dtype=np.float64)) * geom.manning_rel_factor
    bankfull_off = float(phys_1d["bankfull_offset_m"])
    d_p50_cal = np.maximum(geom.wse_p50_m - bed_cal, 3.5)
    z_bankfull_geod = bed_cal + d_p50_cal + bankfull_off  # = wse_p50_m + bankfull_off

    if bed_override_m is not None:
        bed_final = np.asarray(bed_override_m, dtype=np.float64).copy()
        if bed_final.shape != (N_CELLS,):
            raise ValueError(f"bed_override_m must have shape ({N_CELLS},), got {bed_final.shape}")
        if preserve_bankfull_elevation:
            storage_depth = np.maximum(z_bankfull_geod - bed_final, 2.5)
        else:
            storage_depth = d_p50_cal + bankfull_off
    else:
        bed_final = bed_cal
        storage_depth = d_p50_cal + bankfull_off

    storage_slope = float(phys_1d["storage_slope_upper"]) * geom.batture_weight

    d50 = np.maximum(geom.wse_p50_m - bed_final, 1.0)
    a50 = d50 * (geom.bottom_width_m + geom.side_slope * d50)
    tw50 = geom.bottom_width_m + 2.0 * geom.side_slope * d50
    h_hyd_p50 = a50 / tw50
    z_hyd_bed = geom.wse_p50_m - h_hyd_p50

    return {
        "bed": bed_final,
        "width": geom.bottom_width_m,
        "side_slope": geom.side_slope,
        "manning": manning,
        "storage_depth": storage_depth,
        "storage_slope": storage_slope,
        "h_hyd_p50": h_hyd_p50,
        "z_hyd_bed": z_hyd_bed,
    }


def _fill_hourly_gaps(arr: np.ndarray) -> np.ndarray:
    idx = np.arange(len(arr), dtype=np.float64)
    good = np.isfinite(arr)
    if not np.any(good):
        return np.zeros_like(arr, dtype=np.float64)
    return np.interp(idx, idx[good], arr[good])


def load_forcing_and_observations(inputs_dir: Path) -> dict[str, Any]:
    """Load hourly boundary/lateral forcing, 16 WSE gauges, 7 Q gauges, and SWOT super-obs."""
    with np.load(inputs_dir / "mississippi_900km_inputs.npz") as z:
        data = {k: z[k] for k in z.files}

    grid_times_s = data["grid_times_s"].astype(np.float64)
    q_ark = _fill_hourly_gaps(data["q_arkansas_city"].astype(np.float64))
    q_yazoo = _fill_hourly_gaps(data["q_yazoo"].astype(np.float64))
    q_big_black = _fill_hourly_gaps(data["q_big_black"].astype(np.float64))
    q_homochitto = _fill_hourly_gaps(data["q_homochitto"].astype(np.float64))
    q_orcc = _fill_hourly_gaps(data["q_orcc_outflow"].astype(np.float64))
    wse_pilots = _fill_hourly_gaps(data["wse_pilots_east_msl"].astype(np.float64))

    # Minor ungauged local runoff between 912 km and 723 km (~2.5% of mainstem flow, proportional to Yazoo)
    q_upper_ungauged = 0.65 * q_yazoo

    obs_wse_gauges = {
        name: data[f"wse_{name}"].astype(np.float64) for name, _ in MAINSTEM_GAUGES if f"wse_{name}" in data
    }
    obs_q_gauges = {
        "arkansas_city": data["q_arkansas_city"].astype(np.float64),
        "greenville": data["q_greenville"].astype(np.float64),
        "vicksburg": data["q_vicksburg_usgs"].astype(np.float64),
        "natchez": data["q_natchez"].astype(np.float64),
        "tarbert_ldg": data["q_tarbert_ldg"].astype(np.float64),
        "baton_rouge": data["q_baton_rouge_usgs"].astype(np.float64),
        "belle_chasse": data["q_belle_chasse_usgs"].astype(np.float64),
    }

    return {
        "grid_times_s": grid_times_s,
        "q_arkansas_city": q_ark,
        "q_upper_ungauged": q_upper_ungauged,
        "q_yazoo": q_yazoo,
        "q_big_black": q_big_black,
        "q_homochitto": q_homochitto,
        "q_orcc_outflow": q_orcc,
        "wse_pilots_east_egm08": wse_pilots,
        "obs_wse_gauges": obs_wse_gauges,
        "obs_q_gauges": obs_q_gauges,
        "bin_centers_km": data["bin_centers_km"].astype(np.float64),
        "obs_cycle": data["obs_cycle"].astype(np.int64),
        "obs_pass": data["obs_pass"].astype(np.int64),
        "obs_bin": data["obs_bin"].astype(np.int64),
        "obs_t_sec": data["obs_t_sec"].astype(np.float64),
        "obs_wse": data["obs_wse"].astype(np.float64),
        "obs_mad": data["obs_mad"].astype(np.float64),
        "obs_npts": data["obs_npts"].astype(np.float64),
        "obs_xtrk": data["obs_xtrk"].astype(np.float64),
    }


def build_network(
    geom: PriorGeometry,
    forcing: dict[str, np.ndarray],
    phys_1d: dict[str, Any],
    *,
    bed_override_m: np.ndarray | None = None,
    preserve_bankfull_elevation: bool = True,
    add_swot_bins: bool = True,
    epoch_iso: str = "2024-12-15T00:00:00Z",
) -> venant.Network:
    """Construct and steady-GVF warm-start the 923-km Lower Mississippi Network."""
    ch = member_channel_arrays(
        geom,
        phys_1d,
        bed_override_m=bed_override_m,
        preserve_bankfull_elevation=preserve_bankfull_elevation,
    )
    t_s = forcing["grid_times_s"]
    q_in = float(phys_1d["ark_inflow_scale"]) * forcing["q_arkansas_city"]
    sea_wse = forcing["wse_pilots_east_egm08"]

    gain_scale = float(phys_1d["upper_gain_scale"])
    q_upper_ungauged = gain_scale * forcing["q_upper_ungauged"]
    q_yazoo = gain_scale * forcing["q_yazoo"]
    q_big_black = gain_scale * forcing["q_big_black"]
    q_homochitto = gain_scale * forcing["q_homochitto"]

    q_orcc = -float(phys_1d["orcc_scale"]) * forcing["q_orcc_outflow"]

    # Downstream of ORCC (~500 km), birdfoot distributary sinks scale with post-ORCC mainstem flow
    # routed by flood-wave travel time (~3.0 days from 500 km to the delta)
    days = t_s / DAY_S
    q_post_orcc_est = np.maximum(
        np.interp(days - 1.4, days, q_in + q_upper_ungauged + q_yazoo + q_big_black, left=q_in[0]) + q_orcc,
        2_500.0,
    )
    f_up_d = float(phys_1d["f_upper_delta"])
    f_lo_d = float(phys_1d["f_lower_delta"])

    lag_boh = (500.0 - X_BOHEMIA_KM) / CELERITY_LOWER_KM_PER_DAY
    lag_east = (500.0 - X_EAST_PASSES_KM) / CELERITY_LOWER_KM_PER_DAY
    lag_bap = (500.0 - X_BAPTISTE_KM) / CELERITY_LOWER_KM_PER_DAY
    lag_ven = (500.0 - X_VENICE_PASSES_KM) / CELERITY_LOWER_KM_PER_DAY
    lag_hop = (500.0 - X_HEAD_PASSES_KM) / CELERITY_LOWER_KM_PER_DAY

    q_boh_ref = np.interp(days - lag_boh, days, q_post_orcc_est, left=q_post_orcc_est[0])
    boh_excess = np.clip((q_boh_ref - 20_000.0) / 18_000.0, 0.0, 1.2)
    q_bohemia = -0.06 * boh_excess * q_boh_ref
    rem_frac = np.maximum(1.0 - 0.06 * boh_excess, 0.80)

    q_east = -(0.72 * f_up_d) * rem_frac * np.interp(days - lag_east, days, q_post_orcc_est, left=q_post_orcc_est[0])
    q_bap = -(0.28 * f_up_d) * rem_frac * np.interp(days - lag_bap, days, q_post_orcc_est, left=q_post_orcc_est[0])
    q_ven = -(0.28 * f_lo_d) * rem_frac * np.interp(days - lag_ven, days, q_post_orcc_est, left=q_post_orcc_est[0])
    q_hop = -(0.72 * f_lo_d) * rem_frac * np.interp(days - lag_hop, days, q_post_orcc_est, left=q_post_orcc_est[0])

    init_stage = np.maximum(geom.wse_p50_m, ch["bed"] + 4.5)
    net = venant.Network(epoch=epoch_iso)
    net.add_reach(
        "mississippi",
        dx=geom.dx_m,
        bed=ch["bed"],
        width=ch["width"],
        side_slope=ch["side_slope"],
        manning=ch["manning"],
        storage_depth=ch["storage_depth"],
        storage_slope=ch["storage_slope"],
        initial_stage=init_stage,
        initial_discharge=float(q_in[0]),
    )
    net.add_series_boundary("mississippi", "left", "discharge", times=t_s, values=q_in)
    net.add_series_boundary("mississippi", "right", "stage", times=t_s, values=sea_wse)

    # Distributed upper-delta ungauged tributary inflow (905 -> 740 km)
    net.add_lateral_series(
        "mississippi",
        times=t_s,
        values=q_upper_ungauged,
        start_m=(X_UP_KM - X_UPPER_GAIN_START_KM) * 1_000.0,
        end_m=(X_UP_KM - X_UPPER_GAIN_END_KM) * 1_000.0,
        name="upper_ungauged_inflow",
    )
    # Point tributary inflows: Yazoo (726 km), Big Black (673.2 km), Homochitto (535 km)
    net.add_lateral_series(
        "mississippi",
        times=t_s,
        values=q_yazoo,
        distance_m=(X_UP_KM - X_YAZOO_KM) * 1_000.0,
        name="yazoo_river",
    )
    net.add_lateral_series(
        "mississippi",
        times=t_s,
        values=q_big_black,
        distance_m=(X_UP_KM - X_BIG_BLACK_KM) * 1_000.0,
        name="big_black_river",
    )
    net.add_lateral_series(
        "mississippi",
        times=t_s,
        values=q_homochitto,
        distance_m=(X_UP_KM - X_HOMOCHITTO_KM) * 1_000.0,
        name="homochitto_river",
    )

    # Old River Control Complex (ORCC) diversion into Atchafalaya (513.4 km)
    net.add_lateral_series(
        "mississippi",
        times=t_s,
        values=q_orcc,
        distance_m=(X_UP_KM - X_ORCC_KM) * 1_000.0,
        name="old_river_control",
    )

    # Bohemia spill & Birdfoot Delta distributary losses
    for s_name, s_km, s_q in (
        ("bohemia_spill", X_BOHEMIA_KM, q_bohemia),
        ("east_passes", X_EAST_PASSES_KM, q_east),
        ("baptiste_collette", X_BAPTISTE_KM, q_bap),
        ("venice_passes", X_VENICE_PASSES_KM, q_ven),
        ("head_of_passes", X_HEAD_PASSES_KM, q_hop),
    ):
        net.add_lateral_series(
            "mississippi",
            times=t_s,
            values=s_q,
            distance_m=(X_UP_KM - s_km) * 1_000.0,
            name=s_name,
        )

    # Gauges 0..15: 16 mainstem hydrograph stations (912.1 -> 14.8 km)
    for g_name, g_km in MAINSTEM_GAUGES:
        dist_m = float(np.clip((X_UP_KM - g_km) * 1_000.0, 1.0, TOTAL_LEN_M - 1.0))
        net.add_gauge(g_name, "mississippi", distance_m=dist_m)

    # Gauges 16..199: 184 5-km SWOT super-observation bins (-7.5..+907.5 km)
    if add_swot_bins:
        bin_centers_km = -7.5 + 5.0 * np.arange(184, dtype=np.float64)
        for idx, xk in enumerate(bin_centers_km):
            dist_m = float(np.clip((X_UP_KM - float(xk)) * 1_000.0, 1.0, TOTAL_LEN_M - 1.0))
            net.add_gauge(f"swot_{idx:03d}", "mississippi", distance_m=dist_m)

    net.warm_start(t0=0.0)
    return net
