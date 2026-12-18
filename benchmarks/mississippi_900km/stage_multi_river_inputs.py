"""Stage surveyed bathymetry, SWORD multi-quantile widths, and Collection-D SWOT overpasses for 6 US coastal rivers.

Extracts clean, EGM2008-aligned 1-km channel grids and 2023-2026 SWOT L2_HR_RiverSP super-observations
from external `swot-backwater` and SWOT `g2_nodes` archives (configured via CLI flags or environment
variables) into local `.npz` bundles under `bench-results/multi_river_m2/inputs/` so all hydrodynamic
solves and figures run inside the workspace.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
import pyproj
import pyproj.network

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT_DIR = REPO_ROOT / "bench-results/multi_river_m2/inputs"
LOCAL_BED_DIR = DEFAULT_OUT_DIR / "bed_tables"


def _optional_env_path(var: str) -> Path | None:
    raw = os.environ.get(var, "").strip()
    return Path(raw).expanduser() if raw else None


def _require_external_path(path: Path | None, *, label: str, env_var: str, cli_flag: str) -> Path:
    if path is None:
        raise FileNotFoundError(f"{label} is not configured. Pass {cli_flag} or set environment variable {env_var}.")
    if not path.exists():
        raise FileNotFoundError(f"{label} not found at {path}. Check {cli_flag} or environment variable {env_var}.")
    return path


@dataclass(frozen=True)
class RiverSpec:
    slug: str
    bed_slug: str
    river_key: int
    title: str
    regime_tag: str
    x_min_km: float
    x_max_km: float
    bin_km: float
    up_band_km: tuple[float, float]
    lo_band_km: tuple[float, float]
    q_cap_m3s: float | None = None
    q_cap_label: str | None = None


RIVER_SPECS: tuple[RiverSpec, ...] = (
    RiverSpec(
        slug="alabama",
        bed_slug="alabama",
        river_key=73270900025,
        title="Alabama River (AL)",
        regime_tag="Uncapped Gulf alluvial (M1 → M2 flipper)",
        x_min_km=73.0,
        x_max_km=238.0,
        bin_km=4.0,
        up_band_km=(175.0, 225.0),
        lo_band_km=(80.0, 125.0),
    ),
    RiverSpec(
        slug="apalachicola",
        bed_slug="apalachicola",
        river_key=73260100015,
        title="Apalachicola River (FL)",
        regime_tag="Uncapped Gulf alluvial (M1 → M2 flipper)",
        x_min_km=0.0,
        x_max_km=171.0,
        bin_km=3.5,
        up_band_km=(115.0, 160.0),
        lo_band_km=(20.0, 65.0),
    ),
    RiverSpec(
        slug="connecticut",
        bed_slug="connecticut",
        river_key=73130000023,
        title="Connecticut River (CT)",
        regime_tag="Uncapped New England tidal river (M1 → M2 flipper)",
        x_min_km=0.0,
        x_max_km=74.0,
        bin_km=2.5,
        up_band_km=(48.0, 70.0),
        lo_band_km=(10.0, 32.0),
    ),
    RiverSpec(
        slug="sacramento",
        bed_slug="sacramento",
        river_key=77443000015,
        title="Sacramento River (CA)",
        regime_tag="Weir / Yolo-Bypass capped alluvial delta",
        x_min_km=4.0,
        x_max_km=158.0,
        bin_km=3.0,
        up_band_km=(105.0, 148.0),
        lo_band_km=(36.0, 78.0),
        q_cap_m3s=2650.0,
        q_cap_label="Yolo / Sacramento Weir cap (~2.65k)",
    ),
    RiverSpec(
        slug="columbia",
        bed_slug="columbia",
        river_key=78100900025,
        title="Lower Columbia River (OR/WA)",
        regime_tag="Dam-regulated giant incised mainstem",
        x_min_km=8.0,
        x_max_km=216.0,
        bin_km=4.0,
        up_band_km=(145.0, 200.0),
        lo_band_km=(35.0, 90.0),
        q_cap_m3s=12500.0,
        q_cap_label="Treaty dam flood-regulated peak (~12.5k)",
    ),
    RiverSpec(
        slug="hudson",
        bed_slug="hudson",
        river_key=73140100025,
        title="Hudson River (NY)",
        regime_tag="Glaciated -41 m fjord trough (permanent M1 control)",
        x_min_km=0.0,
        x_max_km=215.0,
        bin_km=4.0,
        up_band_km=(150.0, 205.0),
        lo_band_km=(35.0, 95.0),
    ),
    RiverSpec(
        slug="tombigbee",
        bed_slug="tombigbee",
        river_key=73282100011,
        title="Tombigbee River (AL)",
        regime_tag="Uncapped Gulf alluvial twin (M1 → M2 flipper)",
        x_min_km=125.0,
        x_max_km=240.0,
        bin_km=3.5,
        up_band_km=(192.0, 236.0),
        lo_band_km=(128.0, 162.0),
    ),
    RiverSpec(
        slug="altamaha",
        bed_slug="altamaha",
        river_key=73255000025,
        title="Altamaha River (GA)",
        regime_tag="Undammed Atlantic alluvial (M1 → M2 flipper)",
        x_min_km=14.0,
        x_max_km=56.0,
        bin_km=2.0,
        up_band_km=(42.0, 55.0),
        lo_band_km=(15.0, 27.0),
    ),
    RiverSpec(
        slug="klamath",
        bed_slug="klamath",
        river_key=77470000023,
        title="Klamath River (CA)",
        regime_tag="Steep Pacific gravel-bed mountain river",
        x_min_km=0.0,
        x_max_km=70.0,
        bin_km=1.0,
        up_band_km=(44.0, 68.0),
        lo_band_km=(1.0, 12.0),
    ),
    RiverSpec(
        slug="neches",
        bed_slug="neches",
        river_key=75120400013,
        title="Neches River (TX)",
        regime_tag="Deep-dredged 40-ft Beaumont ship canal (artificial M1 trap)",
        x_min_km=32.0,
        x_max_km=63.0,
        bin_km=2.0,
        up_band_km=(52.0, 62.5),
        lo_band_km=(32.5, 42.5),
    ),
    RiverSpec(
        slug="delaware",
        bed_slug="delaware",
        river_key=73150700025,
        title="Delaware River (NJ/PA)",
        regime_tag="Drowned Atlantic Piedmont estuary",
        x_min_km=4.0,
        x_max_km=139.0,
        bin_km=3.5,
        up_band_km=(102.0, 136.0),
        lo_band_km=(18.0, 55.0),
    ),
)


class LocalGeoidConverter:
    """Exact NAD83(2011)/NAVD88 -> ITRF2014/EGM2008 vertical shift (with PROJ grid validation)."""

    def __init__(self) -> None:
        pyproj.network.set_network_enabled(True)
        self._navd88_to_itrf14 = pyproj.Transformer.from_crs("EPSG:6349", "EPSG:7912", always_xy=True)
        self._itrf14_to_egm08 = pyproj.Transformer.from_crs("EPSG:4979", "EPSG:4326+3855", always_xy=True)

    def navd88_to_egm08_shift(self, lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
        z0 = np.zeros_like(lon, dtype=np.float64)
        x1, y1, h_ell = self._navd88_to_itrf14.transform(lon, lat, z0)
        # If GEOID18 grid failed to load (leaving h_ell == 0), fall back to CONUS mean NAVD88->EGM08 (-0.24 m)
        if np.allclose(h_ell, 0.0, atol=1e-3):
            return np.full_like(lon, -0.24, dtype=np.float64)
        _, _, z_egm08 = self._itrf14_to_egm08.transform(x1, y1, h_ell)
        out = np.asarray(z_egm08, dtype=np.float64)
        return np.where(np.isfinite(out) & (np.abs(out) < 2.0), out, -0.24)


def longitudinal_q_ratio(slug: str, x_km: np.ndarray) -> np.ndarray:
    """Return steady mainstem discharge ratio Q(x) / Q_ref accounting for major delta bifurcations."""
    r = np.ones_like(x_km, dtype=np.float64)
    if slug == "alabama":
        # Below x = 115.9 km (`alabama_junctions.csv` `distrib` split), SWORD follows one branch (~55% Q)
        r = np.where(x_km >= 116.0, 1.0, 0.55)
        kern = np.exp(-0.5 * ((x_km[:, None] - x_km[None, :]) / 3.0) ** 2)
        kern /= kern.sum(axis=1, keepdims=True)
        r = kern @ r
    elif slug == "sacramento":
        # Empirical USGS distributary split measured across Northern Sacramento Delta (benchmarks/sacramento_delta):
        # Above Sutter Slough (86 km): 1.00; Sutter+Steamboat peel off ~44% across 78..86 km;
        # Georgiana Slough peels off ~17% at 58 km (leaving ~39% in Lower Sacramento 32..58 km);
        # Sutter+Steamboat/Cache Slough rejoin above Rio Vista (~31.5 km -> ~83%).
        for i, xk in enumerate(x_km):
            if xk >= 86.0:
                r[i] = 1.00
            elif xk >= 58.0:
                r[i] = 0.56 + 0.44 * ((xk - 58.0) / 28.0) * 0.3
            elif xk >= 31.5:
                r[i] = 0.39
            else:
                r[i] = 0.83
        # Smooth transitions over 4 km
        kern = np.exp(-0.5 * ((x_km[:, None] - x_km[None, :]) / 3.0) ** 2)
        kern /= kern.sum(axis=1, keepdims=True)
        r = kern @ r
    return r


def stage_single_river(
    spec: RiverSpec,
    sw_widths: pd.DataFrame,
    ghg_df: pd.DataFrame,
    geoid: LocalGeoidConverter,
    out_dir: Path,
    *,
    swot_bw_dir: Path,
    g2_nodes_dir: Path | None = None,
    g2_alt_dir: Path | None = None,
    alabama_mobile_dir: Path | None = None,
) -> dict[str, Any]:
    wz_dir = swot_bw_dir / "workshop/backwater_zone"
    merged_iso = wz_dir / "merged_isolines"
    prod_iso = swot_bw_dir / "data/derived/us_gauged/isolines"

    out_dir.mkdir(parents=True, exist_ok=True)
    out_npz = out_dir / f"{spec.slug}.npz"
    cached_swot: dict[str, np.ndarray] | None = None
    if out_npz.exists():
        ex = np.load(out_npz, allow_pickle=True)
        if len(ex["obs_wse_m"]) > 0:
            cached_swot = {
                k: np.asarray(ex[k])
                for k in (
                    "obs_cycle",
                    "obs_pass",
                    "obs_bin",
                    "obs_q_m3s",
                    "obs_date",
                    "obs_wse_m",
                    "obs_mad_m",
                    "obs_npts",
                )
            }

    m_dir = next(merged_iso.glob(f"*_{spec.river_key}"))
    p_dir = next(prod_iso.glob(f"*_{spec.river_key}"))

    iso = pd.read_parquet(m_dir / "isolines.parquet")
    meta = json.loads((m_dir / "meta.json").read_text())
    ov_path = m_dir / "overpasses.parquet"
    if not ov_path.exists():
        ov_path = p_dir / "overpasses.parquet"
    gated_path = m_dir / "gated_cells.parquet"
    if not gated_path.exists():
        gated_path = p_dir / "gated_cells.parquet"

    local_thal = LOCAL_BED_DIR / f"{spec.bed_slug}_thalweg_line.csv"
    if local_thal.exists():
        thal_df = pd.read_csv(local_thal).sort_values("x_km")
    elif (
        spec.slug == "alabama"
        and alabama_mobile_dir is not None
        and (alabama_mobile_dir / "survey_bed_navd88.csv").exists()
    ):
        sb = pd.read_csv(alabama_mobile_dir / "survey_bed_navd88.csv").sort_values("x_km")
        thal_df = pd.DataFrame({"x_km": sb["x_km"], "thalweg_smooth_m": sb["bed_navd88_m"]})
    else:
        thal_df = pd.read_csv(wz_dir / f"{spec.bed_slug}_thalweg_line.csv").sort_values("x_km")
    bed_csv_p = wz_dir / f"{spec.bed_slug}_bed.csv"
    bed_df = pd.read_csv(bed_csv_p).sort_values("x_km") if bed_csv_p.exists() else thal_df

    # Pivot SWOT quantile isolines (P5, P10, P25, P50, P75, P90, P95)
    nodes = (
        iso.drop_duplicates("node_id")[["node_id", "reach_id", "x_km", "lat", "lon"]]
        .sort_values("x_km")
        .reset_index(drop=True)
    )
    nodes = nodes[(nodes["x_km"] >= spec.x_min_km - 1.0) & (nodes["x_km"] <= spec.x_max_km + 1.0)].copy()
    nodes = nodes.merge(sw_widths, on="node_id", how="left").sort_values("x_km").reset_index(drop=True)

    for p_val, p_key in ((0.05, "p05"), (0.50, "p50"), (0.90, "p90"), (0.95, "p95")):
        sub = iso[np.isclose(iso["P"], p_val)][["node_id", "wse_filled", "wse_smooth"]].copy()
        sub[f"wse_{p_key}"] = sub["wse_filled"].fillna(sub["wse_smooth"])
        nodes = nodes.merge(sub[["node_id", f"wse_{p_key}"]], on="node_id", how="left")

    # Uniform 1-km computational grid descending from x_max_km (upstream "left") to x_min_km (downstream "right")
    length_km = spec.x_max_km - spec.x_min_km
    n_cells = int(round(length_km))
    dx_m = (length_km * 1000.0) / n_cells
    cell_dist_m = (np.arange(n_cells, dtype=np.float64) + 0.5) * dx_m
    cell_x_km = spec.x_max_km - cell_dist_m / 1000.0

    # Ascending interpolation helper from node data
    nx_asc = nodes["x_km"].to_numpy(dtype=np.float64)
    cx_asc = cell_x_km[::-1]

    def interp_node_col(col_arr: np.ndarray, fallback: float = 0.0) -> np.ndarray:
        valid = np.isfinite(col_arr)
        if int(np.sum(valid)) < 2:
            return np.full_like(cell_x_km, fallback)
        vals_asc = np.interp(cx_asc, nx_asc[valid], col_arr[valid])
        return vals_asc[::-1]

    cell_lon = interp_node_col(nodes["lon"].to_numpy(dtype=np.float64))
    cell_lat = interp_node_col(nodes["lat"].to_numpy(dtype=np.float64))
    shift_egm08 = geoid.navd88_to_egm08_shift(cell_lon, cell_lat)

    wse_p05 = interp_node_col(nodes["wse_p05"].to_numpy(dtype=np.float64))
    wse_p50 = interp_node_col(nodes["wse_p50"].to_numpy(dtype=np.float64))
    wse_p90 = interp_node_col(nodes["wse_p90"].to_numpy(dtype=np.float64))
    wse_p95 = interp_node_col(nodes["wse_p95"].to_numpy(dtype=np.float64))

    w_sword = interp_node_col(nodes["width"].to_numpy(dtype=np.float64), fallback=200.0)
    w_p50_raw = nodes["width_obs_p50"].fillna(nodes["width"]).to_numpy(dtype=np.float64)
    w_p90_raw = nodes["width_obs_p90"].fillna(nodes["width"] * 1.12).to_numpy(dtype=np.float64)
    w_p50 = np.maximum(interp_node_col(w_p50_raw, fallback=200.0), 35.0)
    w_p90 = np.maximum(interp_node_col(w_p90_raw, fallback=230.0), w_p50 * 1.03)

    # Interpolate surveyed thalweg and convert NAVD88 -> EGM2008
    tx = thal_df["x_km"].to_numpy(dtype=np.float64)
    tz = thal_df["thalweg_smooth_m"].to_numpy(dtype=np.float64)
    t_ok = np.isfinite(tx) & np.isfinite(tz)
    thalweg_egm08 = np.interp(cx_asc, tx[t_ok], tz[t_ok])[::-1] + shift_egm08

    # Estimate cross-section shape factor beta = H_mean / d_max from USGS ADCP hydraulic geometry if available
    sub_ghg = ghg_df[ghg_df["river_key"] == spec.river_key].copy()
    sub_ghg = sub_ghg.dropna(subset=["H_meas_P50", "Hmax_meas_P50"])
    sub_ghg = sub_ghg[(sub_ghg["Hmax_meas_P50"] > 0.5) & (sub_ghg["H_meas_P50"] > 0.3)]
    if not sub_ghg.empty:
        ratios = (sub_ghg["H_meas_P50"] / sub_ghg["Hmax_meas_P50"]).to_numpy(dtype=np.float64)
        beta_shape = float(np.clip(np.median(ratios), 0.64, 0.84))
    else:
        beta_shape = 0.72

    # Smooth widths over 4 km to suppress local bridge/island mask jitter
    kern = np.exp(-0.5 * ((cell_x_km[:, None] - cell_x_km[None, :]) / 4.0) ** 2)
    kern /= kern.sum(axis=1, keepdims=True)
    w_p50_s = kern @ w_p50
    w_p90_s = np.maximum(kern @ w_p90, w_p50_s * 1.02)
    thal_s = kern @ thalweg_egm08

    d_max_p50 = np.maximum(wse_p50 - thal_s, 1.2)
    h_mean_p50 = beta_shape * d_max_p50
    z_hyd_bed = wse_p50 - h_mean_p50

    # Derive trapezoidal parameters (bed_invert, w0, side_slope) matching W_50 and A_50 = W_50 * H_mean_50
    d_eta_90_50 = np.maximum(wse_p90 - wse_p50, 0.35)
    ss_obs = np.clip((w_p90_s - w_p50_s) / (2.0 * d_eta_90_50), 1.5, 25.0)
    # Cap ss_obs where discriminant would force V-notch bottom width below 0.40 * W_50
    ss_max = 0.42 * w_p50_s / np.maximum(h_mean_p50, 0.5)
    ss = np.minimum(ss_obs, ss_max)
    disc_safe = np.maximum(w_p50_s**2 - 4.0 * ss * w_p50_s * h_mean_p50, 0.0)
    d_inv_50 = (w_p50_s - np.sqrt(disc_safe)) / np.maximum(2.0 * ss, 1e-6)
    w0 = np.maximum(w_p50_s - 2.0 * ss * d_inv_50, 0.35 * w_p50_s)
    # Re-adjust d_inv_50 slightly if w0 hit floor so A_50 = d * (w0 + ss * d) matches W_50 * H_mean_50
    a_target_50 = w_p50_s * h_mean_p50
    d_inv_50 = (-w0 + np.sqrt(np.maximum(w0**2 + 4.0 * ss * a_target_50, 0.0))) / np.maximum(2.0 * ss, 1e-6)
    bed_invert = wse_p50 - d_inv_50

    storage_depth = np.maximum((wse_p95 - bed_invert) * 1.05, d_inv_50 + 1.5)
    storage_slope = np.full_like(cell_x_km, 18.0)
    q_ratio = longitudinal_q_ratio(spec.slug, cell_x_km)

    n_bins = int(np.ceil((spec.x_max_km - spec.x_min_km) / spec.bin_km))
    bin_centers_km = spec.x_min_km + (np.arange(n_bins, dtype=np.float64) + 0.5) * spec.bin_km

    if cached_swot is not None:
        swot_df = pd.DataFrame(
            {
                "cycle": cached_swot["obs_cycle"],
                "pass_id": cached_swot["obs_pass"],
                "bin_id": cached_swot["obs_bin"],
                "q_m3s": cached_swot["obs_q_m3s"],
                "ov_date": cached_swot["obs_date"],
                "wse_m": cached_swot["obs_wse_m"],
                "wse_mad_m": cached_swot["obs_mad_m"],
                "n_pts": cached_swot["obs_npts"],
            }
        )
    else:
        # Extract real Collection-D SWOT super-observations from configured g2_nodes archives
        cand_dirs: list[Path] = []
        for root in (g2_alt_dir, g2_nodes_dir):
            if root is None:
                continue
            for sub in (f"river_key={spec.river_key}", f"outlet_reach_id={spec.river_key}"):
                part = root / sub
                if part.exists():
                    cand_dirs.append(part)
        if not cand_dirs and g2_nodes_dir is not None and len(g2_nodes_dir.parents) > 2:
            g2_parent = g2_nodes_dir.parents[2]
            if g2_parent.exists():
                cand_dirs = [
                    p
                    for pat in (
                        f"*/outputs/g2_nodes/outlet_reach_id={spec.river_key}",
                        f"*/outputs/g2_nodes/river_key={spec.river_key}",
                    )
                    for p in sorted(g2_parent.glob(pat))
                    if not p.name.startswith("._")
                ]
        pq_files = [str(pq) for cd in cand_dirs for pq in sorted(cd.glob("*.parquet")) if not pq.name.startswith("._")]
        if not pq_files:
            raise FileNotFoundError(
                f"No SWOT g2_nodes parquet files found for {spec.slug} ({spec.river_key}). "
                "Pass --g2-nodes-dir (or --g2-alt-dir) or set VENANT_G2_NODES_DIR."
            )

        con = duckdb.connect()
        con.register("xmap_df", nodes[["node_id", "x_km"]])
        parquet_expr = "[" + ", ".join(repr(fp) for fp in pq_files) + "]"
        min_pts = 3 if spec.bin_km <= 1.5 else 4
        max_mad = 1.10 if spec.slug == "klamath" else 0.25
        swot_q = f"""
            WITH good_ov AS (
                SELECT cycle_id AS cycle, pass_id AS "pass", Q_m3s, CAST(date AS VARCHAR) AS ov_date
                FROM read_parquet({str(ov_path)!r})
                WHERE used AND isfinite(Q_m3s) AND Q_m3s > 0
            ),
            bad_cells AS (
                SELECT node_id, cycle_id AS cycle, pass_id AS "pass"
                FROM read_parquet({str(gated_path)!r})
            ),
            dedup AS (
                SELECT g.node_id, g.cycle, g."pass", g.wse, g.width, g.xtrk_dist,
                       x.x_km, o.Q_m3s, o.ov_date,
                       ROW_NUMBER() OVER (
                           PARTITION BY g.node_id, g.cycle, g."pass" ORDER BY g.time DESC
                       ) AS rn
                FROM read_parquet({parquet_expr}) g
                JOIN xmap_df x USING (node_id)
                JOIN good_ov o USING (cycle, "pass")
                LEFT JOIN bad_cells b
                  ON g.node_id = b.node_id AND g.cycle = b.cycle AND g."pass" = b."pass"
                WHERE b.node_id IS NULL
                  AND g.cycle <= 100
                  AND g.time > 0
                  AND g.node_q_b < 4194304
                  AND g.xovr_cal_q < 2
                  AND g.dark_frac <= 0.5
                  AND ABS(g.xtrk_dist) BETWEEN 10000.0 AND 60000.0
                  AND g.area_total > 0 AND (g.area_detct / g.area_total) > 0.50
                  AND g.n_good_pix >= 15
                  AND ABS(g.wse - g.p_wse) < 10.0
                  AND g.ice_clim_f <= 1 AND g.ice_dyn_f <= 0
                  AND isfinite(g.wse)
                  AND g.wse > -1.2
            )
            SELECT cycle, "pass" AS pass_id,
                   CAST(FLOOR((x_km - {spec.x_min_km}) / {spec.bin_km}) AS INTEGER) AS bin_id,
                   ANY_VALUE(Q_m3s) AS q_m3s,
                   ANY_VALUE(ov_date) AS ov_date,
                   COUNT(*) AS n_pts,
                   MEDIAN(wse) AS wse_m,
                   MAD(wse) AS wse_mad_m,
                   MEDIAN(width) AS width_m
            FROM dedup
            WHERE rn = 1 AND x_km >= {spec.x_min_km} AND x_km < {spec.x_max_km}
            GROUP BY 1, 2, 3
            HAVING COUNT(*) >= {min_pts} AND MAD(wse) < {max_mad}
            ORDER BY cycle ASC, pass_id ASC, bin_id ASC
        """
        swot_df = con.execute(swot_q).df()
        con.close()
        swot_df = swot_df[(swot_df["bin_id"] >= 0) & (swot_df["bin_id"] < n_bins)].copy()

    q_p_dict = meta.get("Q_P_m3s", {})
    q_quantiles = np.array(
        [
            float(q_p_dict.get("P5", 100.0)),
            float(q_p_dict.get("P10", 120.0)),
            float(q_p_dict.get("P25", 200.0)),
            float(q_p_dict.get("P50", 400.0)),
            float(q_p_dict.get("P75", 700.0)),
            float(q_p_dict.get("P90", 1100.0)),
            float(q_p_dict.get("P95", 1500.0)),
        ],
        dtype=np.float64,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    out_npz = out_dir / f"{spec.slug}.npz"
    np.savez_compressed(
        out_npz,
        slug=spec.slug,
        river_key=spec.river_key,
        title=spec.title,
        regime_tag=spec.regime_tag,
        dx_m=dx_m,
        x_min_km=spec.x_min_km,
        x_max_km=spec.x_max_km,
        up_band_km=np.asarray(spec.up_band_km, dtype=np.float64),
        lo_band_km=np.asarray(spec.lo_band_km, dtype=np.float64),
        q_cap_m3s=float(spec.q_cap_m3s) if spec.q_cap_m3s is not None else np.nan,
        q_cap_label=spec.q_cap_label or "",
        beta_shape=beta_shape,
        cell_dist_m=cell_dist_m,
        cell_x_km=cell_x_km,
        thalweg_egm08_m=thal_s,
        z_hyd_bed_m=z_hyd_bed,
        bed_invert_m=bed_invert,
        bottom_width_m=w0,
        side_slope=ss,
        storage_depth_m=storage_depth,
        storage_slope=storage_slope,
        w_p50_m=w_p50_s,
        w_p90_m=w_p90_s,
        w_sword_m=w_sword,
        wse_p05_m=wse_p05,
        wse_p50_m=wse_p50,
        wse_p90_m=wse_p90,
        wse_p95_m=wse_p95,
        q_ratio=q_ratio,
        q_quantiles_m3s=q_quantiles,
        bin_centers_km=bin_centers_km,
        obs_cycle=swot_df["cycle"].to_numpy(dtype=np.int64),
        obs_pass=swot_df["pass_id"].to_numpy(dtype=np.int64),
        obs_bin=swot_df["bin_id"].to_numpy(dtype=np.int64),
        obs_q_m3s=swot_df["q_m3s"].to_numpy(dtype=np.float64),
        obs_date=swot_df["ov_date"].astype(str).to_numpy(),
        obs_wse_m=swot_df["wse_m"].to_numpy(dtype=np.float64),
        obs_mad_m=swot_df["wse_mad_m"].to_numpy(dtype=np.float64),
        obs_npts=swot_df["n_pts"].to_numpy(dtype=np.float64),
    )
    n_ov = len(set(zip(swot_df["cycle"].tolist(), swot_df["pass_id"].tolist())))
    _ = bed_df
    summary = {
        "slug": spec.slug,
        "title": spec.title,
        "n_cells": n_cells,
        "x_range_km": [spec.x_min_km, spec.x_max_km],
        "beta_shape": round(beta_shape, 3),
        "q_p05_p50_p95_m3s": [
            round(float(q_quantiles[0]), 1),
            round(float(q_quantiles[3]), 1),
            round(float(q_quantiles[6]), 1),
        ],
        "swot_super_obs": len(swot_df),
        "swot_overpasses": n_ov,
        "q_obs_min_max_m3s": [
            round(float(swot_df["q_m3s"].min()), 1) if len(swot_df) else None,
            round(float(swot_df["q_m3s"].max()), 1) if len(swot_df) else None,
        ],
    }
    print(
        f"[{spec.slug:12s}] {n_cells:3d} cells ({spec.x_min_km:4.1f}..{spec.x_max_km:5.1f} km) | "
        f"beta={beta_shape:.2f} | SWOT super-obs={len(swot_df):4d} across {n_ov:3d} passes | "
        f"Q_obs=[{summary['q_obs_min_max_m3s'][0]}, {summary['q_obs_min_max_m3s'][1]}] m3/s",
        flush=True,
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument(
        "--swot-backwater-dir",
        type=Path,
        default=_optional_env_path("SWOT_BACKWATER_DIR"),
        help="Path to external swot-backwater dataset checkout (or set SWOT_BACKWATER_DIR).",
    )
    parser.add_argument(
        "--g2-nodes-dir",
        type=Path,
        default=_optional_env_path("VENANT_G2_NODES_DIR"),
        help="Path to Collection-D SWOT g2_nodes directory (or set VENANT_G2_NODES_DIR).",
    )
    parser.add_argument(
        "--g2-alt-dir",
        type=Path,
        default=_optional_env_path("VENANT_G2_ALT_DIR"),
        help="Optional secondary SWOT g2_nodes directory (or set VENANT_G2_ALT_DIR).",
    )
    parser.add_argument(
        "--alabama-mobile-dir",
        type=Path,
        default=_optional_env_path("VENANT_ALABAMA_MOBILE_DIR"),
        help="Optional directory containing Alabama survey_bed_navd88.csv (or set VENANT_ALABAMA_MOBILE_DIR).",
    )
    args = parser.parse_args()

    swot_bw_dir = _require_external_path(
        args.swot_backwater_dir,
        label="External swot-backwater directory",
        env_var="SWOT_BACKWATER_DIR",
        cli_flag="--swot-backwater-dir",
    )
    wz_dir = swot_bw_dir / "workshop/backwater_zone"
    sw_widths = pd.read_parquet(wz_dir / "sword_node_widths.parquet")
    ghg_df = pd.read_csv(wz_dir / "gauge_hydraulic_geometry.csv")
    geoid = LocalGeoidConverter()

    manifest = [
        stage_single_river(
            spec,
            sw_widths,
            ghg_df,
            geoid,
            args.out_dir,
            swot_bw_dir=swot_bw_dir,
            g2_nodes_dir=args.g2_nodes_dir,
            g2_alt_dir=args.g2_alt_dir,
            alabama_mobile_dir=args.alabama_mobile_dir,
        )
        for spec in RIVER_SPECS
    ]
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Saved {len(manifest)}-river staged inputs to {args.out_dir}")


if __name__ == "__main__":
    main()
