"""Assemble, datum-align (EGM2008), and cross-check all 912-km Lower Mississippi datasets.

Covers the 923 km SWORD v17c mainstem + Southwest Pass corridor from Arkansas City, AR
(x_km = +912.14 km, downstream of the Arkansas & White River confluences at 957.4 km)
to Southwest Pass / Pilots Station East (x_km = -10.86 km) over Dec 15, 2024 – Jun 1, 2025.

Fuses:
  1. 15 continuous 1-hour USACE CWMS, USGS NWIS, and NOAA water-surface elevation gauges,
  2. 7 mainstem discharge records + measured USACE Old River Control Complex (ORCC) structure
     outflows + USGS tributary inflows (Yazoo, Big Black, Homochitto),
  3. Real Collection-D SWOT L2_HR_RiverSP 5-km super-observations (-10..910 km) + 7 SWOT
     quantile isolines (P5..P95) + SWORD v17c multi-quantile widths,
  4. Surveyed CoNED 4m + USACE eHydro bank-to-bank transects (-10.86..381.4 km), 113 exported
     USACE eHydro survey point clouds (-10.86..912.1 km), and USGS ADCP field channel geometry.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import importlib
import json
import os
from pathlib import Path
import time
from typing import Any

import duckdb
import numpy as np
import pandas as pd
import pyproj
import pyproj.network
import requests
from scipy.spatial import KDTree

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT_DIR = REPO_ROOT / "bench-results/mississippi_900km/inputs"


def _optional_env_path(var: str) -> Path | None:
    raw = os.environ.get(var, "").strip()
    return Path(raw).expanduser() if raw else None


def _require_external_path(path: Path | None, *, label: str, env_var: str, cli_flag: str) -> Path:
    if path is None:
        raise FileNotFoundError(f"{label} is not configured. Pass {cli_flag} or set environment variable {env_var}.")
    if not path.exists():
        raise FileNotFoundError(f"{label} not found at {path}. Check {cli_flag} or environment variable {env_var}.")
    return path


FT_TO_M = 0.3048
US_SURVEY_FT_TO_M = 1200.0 / 3937.0
CFS_TO_M3S = FT_TO_M**3
HOUR_S = 3_600.0
DAY_S = 86_400.0

X_UP_KM = 912.14  # Arkansas City, AR (RM 554.2, below Arkansas & White River confluences)
X_DOWN_KM = -10.86  # Southwest Pass / Pilots Station East
TOTAL_LEN_M = (X_UP_KM - X_DOWN_KM) * 1_000.0  # 923,000.0 m
N_CELLS = 923
DX_M = TOTAL_LEN_M / N_CELLS  # 1,000.0 m

T_START_ISO = "2024-12-15T00:00:00Z"
T_END_ISO = "2025-06-01T00:00:00Z"
T0_EPOCH = datetime(2024, 12, 15, 0, 0, tzinfo=timezone.utc).timestamp()
T1_EPOCH = datetime(2025, 6, 1, 0, 0, tzinfo=timezone.utc).timestamp()
N_HOURS = int(round((T1_EPOCH - T0_EPOCH) / HOUR_S)) + 1

CWMS_CDA_BASE = "https://cwms-data.usace.army.mil/cwms-data"

# Verified Belle Chasse 00065 stage -> 63160 NAVD88 offset (-2.097 m = -6.88 ft)
BELLE_CHASSE_00065_TO_NAVD88_M = -2.097


@dataclass(frozen=True)
class CwmsSeriesSpec:
    key: str
    office: str
    ts_name: str
    x_km: float
    lat: float
    lon: float
    kind: str  # "wse" | "flow"
    gauge_zero_ft: float = 0.0
    native_datum: str = "NAVD88"  # "NAVD88" | "NGVD29" | "NONE"
    is_elevation_already: bool = False


CWMS_SPECS: tuple[CwmsSeriesSpec, ...] = (
    # MVK mainstem Elev (values are already NGVD29 elevation in ft) & Flow (cfs)
    CwmsSeriesSpec(
        "arkansas_city_wse",
        "MVK",
        "Arkansas City.Elev.Inst.1Hour.0.DCP-rev",
        912.14,
        33.5517385,
        -91.2381595,
        "wse",
        96.66,
        "NGVD29",
        True,
    ),
    CwmsSeriesSpec(
        "arkansas_city_q",
        "MVK",
        "Arkansas City.Flow.Inst.1Hour.0.DCP-rev",
        912.14,
        33.5517385,
        -91.2381595,
        "flow",
    ),
    CwmsSeriesSpec(
        "greenville_wse",
        "MVK",
        "Greenville.Elev.Inst.1Hour.0.DCP-rev",
        875.30,
        33.289565,
        -91.161030,
        "wse",
        74.92,
        "NGVD29",
        True,
    ),
    CwmsSeriesSpec(
        "greenville_q",
        "MVK",
        "Greenville.Flow.Inst.1Day.0.DCP-rev",
        875.30,
        33.289565,
        -91.161030,
        "flow",
    ),
    CwmsSeriesSpec(
        "lake_providence_wse",
        "MVK",
        "Lake Providence.Elev.Inst.1Hour.0.DCP-rev",
        804.90,
        32.800000,
        -91.153889,
        "wse",
        69.71,
        "NGVD29",
        True,
    ),
    CwmsSeriesSpec(
        "vicksburg_wse",
        "MVK",
        "Vicksburg.Elev.Inst.1Hour.0.DCP-rev",
        723.40,
        32.311832,
        -90.902332,
        "wse",
        46.23,
        "NGVD29",
        True,
    ),
    CwmsSeriesSpec(
        "natchez_wse",
        "MVK",
        "Natchez.Elev.Inst.1Hour.0.DCP-rev",
        592.60,
        31.544017,
        -91.433412,
        "wse",
        17.28,
        "NGVD29",
        True,
    ),
    CwmsSeriesSpec(
        "natchez_q",
        "MVK",
        "Natchez.Flow.Inst.1Hour.0.DCP-rev",
        592.60,
        31.544017,
        -91.433412,
        "flow",
    ),
    # MVN mainstem Stage & Tarbert/Red River Landing Flow + ORCC diversion outflows
    CwmsSeriesSpec(
        "knox_ldg_wse",
        "MVN",
        "Knox_Ldg.Stage.Inst.1Hour.0.rev",
        512.00,
        31.073611,
        -91.581945,
        "wse",
        0.0,
        "NGVD29",
        False,
    ),
    CwmsSeriesSpec(
        "red_river_ldg_wse",
        "MVN",
        "Red_River_Ldg.Stage.Inst.1Hour.0.rev",
        493.40,
        30.960833,
        -91.664444,
        "wse",
        -0.27,
        "NGVD29",
        False,
    ),
    CwmsSeriesSpec(
        "tarbert_ldg_q",
        "MVN",
        "Red_River_Ldg.Flow.Inst.~1Day.0.DailyComputed",
        500.00,
        31.008083,
        -91.623611,
        "flow",
    ),
    CwmsSeriesSpec(
        "orcc_low_sill_q",
        "MVN",
        "ORCC-Low_Sill_Structure.Flow-Total.Inst.~1Day.0.DailyComputed",
        513.40,
        31.075664,
        -91.599667,
        "flow",
    ),
    CwmsSeriesSpec(
        "orcc_aux_q",
        "MVN",
        "ORCC-Auxiliary_Control_Structure.Flow-Total.Inst.~1Day.0.DailyComputed",
        511.60,
        31.065778,
        -91.591644,
        "flow",
    ),
    CwmsSeriesSpec(
        "orcc_hydropower_q",
        "MVN",
        "ORCC-Hydroelectric_Power.Flow-Total.Inst.~1Day.0.DailyComputed",
        515.00,
        31.065133,
        -91.590828,
        "flow",
    ),
    CwmsSeriesSpec(
        "orcc_overbank_q",
        "MVN",
        "ORCC-Overbank.Flow-Total.Inst.~1Day.0.DailyComputed",
        515.70,
        31.085000,
        -91.605000,
        "flow",
    ),
    CwmsSeriesSpec(
        "st_francisville_wse",
        "MVN",
        "St_Francisville.Stage.Inst.1Hour.0.rev",
        427.80,
        30.702864,
        -91.344186,
        "wse",
        0.0,
        "NAVD88",
        False,
    ),
    CwmsSeriesSpec(
        "donaldsonville_wse",
        "MVN",
        "Donaldsonville.Stage.Inst.1Hour.0.rev",
        291.50,
        30.101054,
        -90.959717,
        "wse",
        0.0,
        "NGVD29",
        False,
    ),
    CwmsSeriesSpec(
        "reserve_wse",
        "MVN",
        "Reserve.Stage.Inst.1Hour.0.rev",
        234.90,
        30.054417,
        -90.568725,
        "wse",
        0.0,
        "NGVD29",
        False,
    ),
    CwmsSeriesSpec(
        "new_orleans_wse",
        "MVN",
        "New_Orleans.Stage.Inst.1Hour.0.rev",
        177.60,
        29.934722,
        -90.136111,
        "wse",
        -0.96,
        "NGVD29",
        False,
    ),
    CwmsSeriesSpec(
        "venice_wse",
        "MVN",
        "Venice.Stage.Inst.1Hour.0.rev",
        28.50,
        29.273278,
        -89.352430,
        "wse",
        0.0,
        "NAVD88",
        False,
    ),
)


def rbf_weights(x_eval_km: np.ndarray, knots_km: np.ndarray, length_scale_km: float) -> np.ndarray:
    diff = (x_eval_km[:, None] - knots_km[None, :]) / length_scale_km
    raw = np.exp(-0.5 * diff * diff)
    return raw / np.sum(raw, axis=1, keepdims=True)


class GeoidConverter:
    """Exact NAD83(2011)/NAVD88 & NGVD29 -> ITRF2014/EGM2008 vertical converter."""

    def __init__(self) -> None:
        pyproj.network.set_network_enabled(True)
        self._ngvd29_to_navd88 = pyproj.Transformer.from_crs("EPSG:4267+5702", "EPSG:6349", always_xy=True)
        self._navd88_to_itrf14 = pyproj.Transformer.from_crs("EPSG:6349", "EPSG:7912", always_xy=True)
        self._itrf14_to_egm08 = pyproj.Transformer.from_crs("EPSG:4979", "EPSG:4326+3855", always_xy=True)

    def navd88_to_egm08_shift(self, lon: np.ndarray | float, lat: np.ndarray | float) -> np.ndarray:
        lon_a = np.asarray(lon, dtype=np.float64)
        lat_a = np.asarray(lat, dtype=np.float64)
        zeros = np.zeros_like(lon_a, dtype=np.float64)
        x_i, y_i, h_itrf = self._navd88_to_itrf14.transform(lon_a, lat_a, zeros)
        _, _, h_egm = self._itrf14_to_egm08.transform(x_i, y_i, h_itrf)
        return np.asarray(h_egm, dtype=np.float64)

    def ngvd29_to_navd88_shift(self, lon: np.ndarray | float, lat: np.ndarray | float) -> np.ndarray:
        lon_a = np.asarray(lon, dtype=np.float64)
        lat_a = np.asarray(lat, dtype=np.float64)
        zeros = np.zeros_like(lon_a, dtype=np.float64)
        _, _, h_navd = self._ngvd29_to_navd88.transform(lon_a, lat_a, zeros)
        return np.asarray(h_navd, dtype=np.float64)


def fetch_cwms_series(spec: CwmsSeriesSpec, cache_dir: Path) -> dict[str, Any]:
    """Fetch a single USACE CWMS CDA time series in 60-day chunks and cache JSON."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"{spec.key}.json"
    if cache_file.exists():
        return json.loads(cache_file.read_text())

    # CWMS CDA caps page-size per request; 60-day chunks return full 1-hour resolution
    chunks = [
        ("2024-12-14T00:00:00Z", "2025-02-15T00:00:00Z"),
        ("2025-02-15T00:00:00Z", "2025-04-15T00:00:00Z"),
        ("2025-04-15T00:00:00Z", "2025-06-03T00:00:00Z"),
    ]
    all_vals: list[list[Any]] = []
    units: str | None = None
    vdatum_info: Any = None
    session = requests.Session()
    for b_iso, e_iso in chunks:
        last_err: Exception | None = None
        for attempt in range(4):
            try:
                resp = session.get(
                    f"{CWMS_CDA_BASE}/timeseries",
                    params={
                        "office": spec.office,
                        "name": spec.ts_name,
                        "begin": b_iso,
                        "end": e_iso,
                        "page-size": "5000",
                    },
                    headers={"Accept": "application/json;version=2"},
                    timeout=35,
                )
                resp.raise_for_status()
                payload = resp.json()
                units = payload.get("units") or units
                vdatum_info = payload.get("vertical-datum-info") or vdatum_info
                all_vals.extend(payload.get("values", []))
                last_err = None
                break
            except Exception as err:
                last_err = err
                time.sleep(1.5 * (attempt + 1))
        if last_err is not None:
            raise RuntimeError(f"CWMS fetch failed for {spec.office} {spec.ts_name}: {last_err}")

    dedup: dict[int, float] = {}
    for row in all_vals:
        if len(row) >= 2 and row[1] is not None:
            dedup[int(row[0])] = float(row[1])
    sorted_vals = [[ts_ms, val] for ts_ms, val in sorted(dedup.items())]
    result = {
        "key": spec.key,
        "office": spec.office,
        "ts_name": spec.ts_name,
        "units": units,
        "vertical_datum_info": vdatum_info,
        "values": sorted_vals,
    }
    cache_file.write_text(json.dumps(result))
    return result


def cwms_to_hourly_si(
    payload: dict[str, Any],
    spec: CwmsSeriesSpec,
    grid_times_s: np.ndarray,
    geoid: GeoidConverter,
) -> tuple[np.ndarray, float]:
    """Convert raw CWMS series onto hourly grid (NaN where gaps > 30 h) in SI (m EGM2008 or m³/s)."""
    vals = payload.get("values", [])
    n_h = len(grid_times_s)
    if not vals:
        return np.full(n_h, np.nan, dtype=np.float64), 0.0

    arr = np.asarray(vals, dtype=np.float64)
    t_sec = arr[:, 0] / 1_000.0 - T0_EPOCH
    raw_v = arr[:, 1]
    units = (payload.get("units") or "").lower().strip()

    if spec.kind == "flow":
        if units in ("cfs", "ft3/s"):
            v_si = raw_v * CFS_TO_M3S
        elif units in ("cms", "m3/s"):
            v_si = raw_v.copy()
        else:
            raise ValueError(f"unexpected flow units {units!r} for {spec.key}")
        datum_shift_m = 0.0
    else:
        if units in ("ft", "feet"):
            v_m = raw_v * FT_TO_M
        elif units in ("m", "meters"):
            v_m = raw_v.copy()
        else:
            raise ValueError(f"unexpected stage/elev units {units!r} for {spec.key}")

        # Add gauge zero if series is stage relative to local datum rather than elevation
        if not spec.is_elevation_already and spec.gauge_zero_ft != 0.0:
            v_m = v_m + spec.gauge_zero_ft * FT_TO_M

        # Convert native vertical datum (NGVD29 or NAVD88) -> NAVD88 -> EGM2008 (ITRF2014)
        vinfo = payload.get("vertical_datum_info")
        ngvd_to_navd_m = 0.0
        if spec.native_datum == "NGVD29":
            found_off = False
            if isinstance(vinfo, dict):
                for off in vinfo.get("offsets", []):
                    if off.get("to-datum") == "NAVD-88" and off.get("value") is not None:
                        u_off = (vinfo.get("unit") or "ft").lower()
                        ngvd_to_navd_m = float(off["value"]) * (FT_TO_M if u_off == "ft" else 1.0)
                        found_off = True
                        break
            if not found_off:
                ngvd_to_navd_m = float(geoid.ngvd29_to_navd88_shift(spec.lon, spec.lat))

        navd_to_egm_m = float(geoid.navd88_to_egm08_shift(spec.lon, spec.lat))
        datum_shift_m = ngvd_to_navd_m + navd_to_egm_m
        v_si = v_m + datum_shift_m

    # Interpolate onto hourly grid, masking gaps wider than 30 hours
    order = np.argsort(t_sec)
    t_sec = t_sec[order]
    v_si = v_si[order]
    finite = np.isfinite(t_sec) & np.isfinite(v_si)
    t_sec = t_sec[finite]
    v_si = v_si[finite]
    if len(t_sec) < 2:
        return np.full(n_h, np.nan, dtype=np.float64), datum_shift_m

    interp = np.interp(grid_times_s, t_sec, v_si, left=np.nan, right=np.nan)
    idx = np.searchsorted(t_sec, grid_times_s).clip(1, len(t_sec) - 1)
    gap_s = t_sec[idx] - t_sec[idx - 1]
    in_bounds = (grid_times_s >= t_sec[0] - 0.5 * HOUR_S) & (grid_times_s <= t_sec[-1] + 0.5 * HOUR_S)
    interp[(~in_bounds) | (gap_s > 30.0 * HOUR_S)] = np.nan
    return interp, datum_shift_m


def fetch_usgs_ms_tributaries(grid_times_s: np.ndarray, cache_dir: Path) -> dict[str, np.ndarray]:
    """Fetch and cache daily USGS tributary inflows (Yazoo, Big Black, Homochitto)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / "usgs_ms_tributaries_dv.json"
    if cache_file.exists():
        payload = json.loads(cache_file.read_text())
    else:
        resp = requests.get(
            "https://waterservices.usgs.gov/nwis/dv/",
            params={
                "format": "json",
                "sites": "07288955,07290000,07292500",
                "startDT": "2024-12-12",
                "endDT": "2025-06-04",
                "parameterCd": "00060",
            },
            timeout=30,
        )
        resp.raise_for_status()
        payload = resp.json()
        cache_file.write_text(json.dumps(payload))

    wanted = {
        "07288955": "yazoo_q",
        "07290000": "big_black_q",
        "07292500": "homochitto_q",
    }
    series_by_site: dict[str, list[tuple[float, float]]] = {k: [] for k in wanted}
    for ts_obj in payload.get("value", {}).get("timeSeries", []):
        site = ts_obj.get("sourceInfo", {}).get("siteCode", [{}])[0].get("value", "")
        if site not in series_by_site:
            continue
        for block in ts_obj.get("values", []):
            for rec in block.get("value", []):
                try:
                    v_cfs = float(rec["value"])
                except (KeyError, ValueError):
                    continue
                if v_cfs < 0.0:
                    continue
                dt_str = str(rec["dateTime"])[:10]
                dt_epoch = datetime.fromisoformat(dt_str + "T12:00:00+00:00").timestamp()
                series_by_site[site].append((dt_epoch - T0_EPOCH, v_cfs * CFS_TO_M3S))

    out: dict[str, np.ndarray] = {}
    for site, key in wanted.items():
        pts = sorted(series_by_site[site])
        if len(pts) >= 5:
            ts = np.array([p[0] for p in pts], dtype=np.float64)
            qs = np.array([p[1] for p in pts], dtype=np.float64)
            out[key] = np.interp(grid_times_s, ts, qs)
        else:
            out[key] = np.zeros_like(grid_times_s)
    return out


def compute_ehydro_wet_bed_stats(
    iso_nodes: pd.DataFrame,
    geoid: GeoidConverter,
    swot_backwater_dir: Path,
) -> pd.DataFrame:
    """Compute per-node wet channel mean bed, p25 bed, and thalweg in EGM2008 from 113 eHydro CSVs."""
    ehydro_dir = swot_backwater_dir / "data/sources/bathy/ehydro/mississippi"
    bed_csv = swot_backwater_dir / "workshop/backwater_zone/mississippi_bed.csv"
    thal_csv = swot_backwater_dir / "workshop/backwater_zone/mississippi_thalweg_line.csv"

    df_thal = pd.read_csv(thal_csv)
    df_bed = pd.read_csv(bed_csv)

    # Project SWORD nodes (-12..930 km) to EPSG:5070 (CONUS Albers meters) for 450m KD-tree matching
    sub_nodes = iso_nodes[(iso_nodes["x_km"] >= -12.0) & (iso_nodes["x_km"] <= 930.0)].copy()
    sub_nodes = sub_nodes.sort_values("x_km").reset_index(drop=True)
    proj = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:5070", always_xy=True)
    nx, ny = proj.transform(sub_nodes["lon"].to_numpy(), sub_nodes["lat"].to_numpy())
    tree = KDTree(np.column_stack([nx, ny]))

    # Map datum shift NAVD88 -> EGM2008 at each node
    sub_nodes["navd_to_egm08_m"] = geoid.navd88_to_egm08_shift(sub_nodes["lon"].to_numpy(), sub_nodes["lat"].to_numpy())

    # Use bathy_profile's datum-normalized logic over the 113 exported survey CSVs
    import sys

    bp_dir = str(swot_backwater_dir / "workshop/backwater_zone")
    if bp_dir not in sys.path:
        sys.path.insert(0, bp_dir)
    bathy_profile = importlib.import_module("bathy_profile")

    # Filter strictly to vetted NAVD88/LWRP-resolved surveys present in mississippi_bed.csv
    vetted_surveys = set(df_bed["survey"].dropna().astype(str).unique())
    pts_list: list[pd.DataFrame] = []
    for zf in sorted(ehydro_dir.glob("*.ZIP")):
        d = zf.with_suffix("")
        if d.name not in vetted_surveys:
            continue
        csv_p = zf.with_suffix(".csv")
        if not csv_p.exists() and not d.exists():
            continue
        p = bathy_profile.points(d)
        if p is not None and not p.empty:
            pts_list.append(p[["X", "Y", "z_m"]])

    n_nodes = len(sub_nodes)
    wet_mean_navd = np.full(n_nodes, np.nan, dtype=np.float64)
    wet_p25_navd = np.full(n_nodes, np.nan, dtype=np.float64)
    wet_min_navd = np.full(n_nodes, np.nan, dtype=np.float64)
    wet_counts = np.zeros(n_nodes, dtype=np.int64)

    if pts_list:
        all_pts = pd.concat(pts_list, ignore_index=True)
        px, py = proj.transform(all_pts["X"].to_numpy(float), all_pts["Y"].to_numpy(float))
        pz = all_pts["z_m"].to_numpy(float)
        valid = np.isfinite(px) & np.isfinite(py) & np.isfinite(pz)
        px, py, pz = px[valid], py[valid], pz[valid]
        dist_m, n_idx = tree.query(np.column_stack([px, py]), distance_upper_bound=480.0)
        keep = np.isfinite(dist_m) & (n_idx < n_nodes)
        n_idx = n_idx[keep]
        pz = pz[keep]

        # Match wse_P50 and thalweg onto sub_nodes so we integrate only genuine wet channel points
        wse_p50_node = np.interp(
            sub_nodes["x_km"].to_numpy(), df_thal["x_km"].to_numpy(), df_thal["wse_P50"].to_numpy()
        )
        thal_navd_node = np.interp(
            sub_nodes["x_km"].to_numpy(), df_thal["x_km"].to_numpy(), df_thal["thalweg_smooth_m"].to_numpy()
        )
        wse_p50_navd = wse_p50_node - sub_nodes["navd_to_egm08_m"].to_numpy()
        is_wet = (pz < (wse_p50_navd[n_idx] - 0.5)) & (pz >= (thal_navd_node[n_idx] - 6.0))
        df_matched = pd.DataFrame({"idx": n_idx[is_wet], "z": pz[is_wet]})
        grouped = df_matched.groupby("idx")["z"]
        for idx_val, series in grouped:
            arr_z = series.to_numpy()
            if len(arr_z) >= 8:
                i = int(str(idx_val))
                wet_mean_navd[i] = float(np.mean(arr_z))
                wet_p25_navd[i] = float(np.quantile(arr_z, 0.25))
                wet_min_navd[i] = float(np.min(arr_z))
                wet_counts[i] = len(arr_z)

    shift = sub_nodes["navd_to_egm08_m"].to_numpy()
    sub_nodes["ehydro_wet_mean_egm08_m"] = wet_mean_navd + shift
    sub_nodes["ehydro_wet_p25_egm08_m"] = wet_p25_navd + shift
    sub_nodes["ehydro_wet_min_egm08_m"] = wet_min_navd + shift
    sub_nodes["ehydro_wet_n"] = wet_counts
    sub_nodes["thalweg_smooth_egm08_m"] = (
        np.interp(sub_nodes["x_km"].to_numpy(), df_thal["x_km"].to_numpy(), df_thal["thalweg_smooth_m"].to_numpy())
        + shift
    )
    sub_nodes["surveyed_flag"] = (
        np.interp(
            sub_nodes["x_km"].to_numpy(),
            df_thal["x_km"].to_numpy(),
            df_thal["surveyed"].astype(float).to_numpy(),
        )
        > 0.5
    )
    _ = df_bed
    return sub_nodes


def load_adcp_hydraulic_geometry(master_q_pq: Path, swot_backwater_dir: Path) -> pd.DataFrame:
    """Compute ADCP hydraulic depth H = A/W and width W at Q_P50 and Q_low for all mainstem sites."""
    adcp_dir = swot_backwater_dir / "workshop/depth_inversion/usgs_channel_measurements"
    iso_meta = json.loads(
        (swot_backwater_dir / "data/derived/us_gauged/isolines/mississippi_river_74300100025/meta.json").read_text()
    )
    q_p50_br = float(iso_meta["Q_P_m3s"]["P50"])
    q_p10_br = float(iso_meta["Q_P_m3s"]["P10"])

    master = pd.read_parquet(master_q_pq)
    mq = master.set_index(pd.to_datetime(master["date"]).dt.normalize())["Q"].sort_index()

    sites = [
        ("07374525", "Belle Chasse", 134.03),
        ("07374000", "Baton Rouge", 381.36),
        ("07373420", "St. Francisville", 436.30),
        ("07290880", "Natchez", 592.60),
        ("07289000", "Vicksburg", 723.40),
        ("07265450", "Arkansas City", 912.14),
        ("07047970", "Helena", 1088.60),
    ]
    rows: list[dict[str, Any]] = []
    for code, name, x_km in sites:
        fp = adcp_dir / f"chan_{code}.json"
        if not fp.exists():
            continue
        feats = json.loads(fp.read_text()).get("features", [])
        if not feats:
            continue
        df = pd.DataFrame([f["properties"] for f in feats])
        for c in ("channel_flow", "channel_width", "channel_area"):
            if c not in df.columns:
                df[c] = np.nan
            df[c] = pd.to_numeric(df[c], errors="coerce")
        df = df.dropna(subset=["channel_flow", "channel_width", "channel_area"])
        if "channel_name" in df.columns:
            main_mask = ~df["channel_name"].astype(str).str.lower().str.contains("floodway|overbank|chute")
            if main_mask.any():
                df = df[main_mask].copy()
        df = df[(df["channel_width"] > 800.0) & (df["channel_area"] > 15_000.0)].copy()
        if df.empty:
            continue
        df["date"] = pd.to_datetime(df["time"], utc=True).dt.tz_localize(None).dt.normalize()
        df["Q_br"] = mq.reindex(df["date"]).to_numpy()
        df["Q_local_m3s"] = df["channel_flow"] * CFS_TO_M3S
        df["W_m"] = df["channel_width"] * FT_TO_M
        df["A_m2"] = df["channel_area"] * (FT_TO_M**2)
        df["H_m"] = df["A_m2"] / df["W_m"]

        with_br = df.dropna(subset=["Q_br"])
        q_span = (
            float(with_br["Q_br"].max() / with_br["Q_br"].min())
            if len(with_br) >= 15 and float(with_br["Q_br"].min()) > 0.0
            else 1.0
        )
        if len(with_br) >= 15 and q_span >= 2.0:
            lx = np.log(with_br["Q_br"].to_numpy())
            lh = np.log(with_br["H_m"].to_numpy())
            lw = np.log(with_br["W_m"].to_numpy())
            bh = np.polyfit(lx, lh, 1)
            bw = np.polyfit(lx, lw, 1)
            h_p50 = float(np.exp(np.polyval(bh, np.log(q_p50_br))))
            h_p10 = float(np.exp(np.polyval(bh, np.log(q_p10_br))))
            w_p50 = float(np.exp(np.polyval(bw, np.log(q_p50_br))))
        else:
            h_p50 = float(df["H_m"].median())
            h_p10 = float(df["H_m"].quantile(0.2))
            w_p50 = float(df["W_m"].median())
        rows.append(
            {
                "site_no": code,
                "name": name,
                "x_km": x_km,
                "n_adcp": len(df),
                "H_p10_m": h_p10,
                "H_p50_m": h_p50,
                "W_p50_m": w_p50,
                "H_median_raw_m": float(df["H_m"].median()),
            }
        )
    return pd.DataFrame(rows)


def build_inputs(
    out_dir: Path,
    g2_parquet: Path,
    swot_backwater_dir: Path,
    sword_v17c_db: Path,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    cwms_cache = out_dir / "cwms_cache"
    geoid = GeoidConverter()
    grid_times_s = np.arange(N_HOURS, dtype=np.float64) * HOUR_S

    print("1. Loading SWORD v17c nodes, SWOT quantile isolines, and multi-quantile widths (-11..930 km)...", flush=True)
    iso_pq = swot_backwater_dir / "data/derived/us_gauged/isolines/mississippi_river_74300100025/isolines.parquet"
    ov_pq = swot_backwater_dir / "data/derived/us_gauged/isolines/mississippi_river_74300100025/overpasses.parquet"
    gated_pq = swot_backwater_dir / "data/derived/us_gauged/isolines/mississippi_river_74300100025/gated_cells.parquet"

    con = duckdb.connect()
    iso_df = con.execute(
        f"""
        SELECT node_id, reach_id, x_km, lat, lon, P, Q_P_m3s, wse_smooth
        FROM read_parquet({str(iso_pq)!r})
        WHERE x_km BETWEEN -12.0 AND 935.0
        ORDER BY P, x_km
        """
    ).df()
    iso_nodes = iso_df.drop_duplicates("node_id")[["node_id", "reach_id", "x_km", "lat", "lon"]].sort_values("x_km")

    # Query SWORD v17c widths on local SSD
    con_sw = duckdb.connect(str(sword_v17c_db), read_only=True)
    con_sw.register("want_nodes", iso_nodes[["node_id"]])
    sword_w = con_sw.execute(
        """
        SELECT n.node_id::BIGINT AS node_id,
               n.width AS sword_width_m,
               n.width_obs_p20 AS w_obs_p20_m,
               n.width_obs_p50 AS w_obs_p50_m,
               n.width_obs_p80 AS w_obs_p80_m
        FROM nodes n JOIN want_nodes w ON n.node_id = w.node_id
        """
    ).df()
    con_sw.close()
    iso_nodes = iso_nodes.merge(sword_w, on="node_id", how="left").sort_values("x_km").reset_index(drop=True)

    print("2. Processing 113 USACE eHydro survey point clouds + CoNED transects + USGS ADCP...", flush=True)
    ehydro_nodes = compute_ehydro_wet_bed_stats(iso_nodes, geoid, swot_backwater_dir)
    adcp_df = load_adcp_hydraulic_geometry(
        swot_backwater_dir / "data/derived/gauges/longterm/USGS_07374000_00060.parquet",
        swot_backwater_dir,
    )
    print("   ADCP benchmarks:\n", adcp_df.to_string(index=False), flush=True)

    print("3. Fetching/loading 20 USACE CWMS mainstem & ORCC series (Dec 2024 - Jun 2025)...", flush=True)
    cwms_series: dict[str, np.ndarray] = {}
    cwms_meta: list[dict[str, Any]] = []
    for spec in CWMS_SPECS:
        payload = fetch_cwms_series(spec, cwms_cache)
        arr_si, shift_m = cwms_to_hourly_si(payload, spec, grid_times_s, geoid)
        cwms_series[spec.key] = arr_si
        n_valid = int(np.sum(np.isfinite(arr_si)))
        cwms_meta.append(
            {
                "key": spec.key,
                "office": spec.office,
                "ts_name": spec.ts_name,
                "x_km": spec.x_km,
                "kind": spec.kind,
                "n_hourly_valid": n_valid,
                "geodetic_shift_to_egm08_m": shift_m,
                "min": float(np.nanmin(arr_si)) if n_valid else None,
                "median": float(np.nanmedian(arr_si)) if n_valid else None,
                "max": float(np.nanmax(arr_si)) if n_valid else None,
            }
        )
        print(
            f"   [{spec.office}] {spec.key:22s} (x={spec.x_km:6.1f} km): {n_valid:4d}/{N_HOURS} hrs | "
            f"med={float(np.nanmedian(arr_si)) if n_valid else float('nan'):8.2f} "
            f"max={float(np.nanmax(arr_si)) if n_valid else float('nan'):8.2f}",
            flush=True,
        )

    print(
        "4. Loading local USGS (Vicksburg, Baton Rouge, Belle Chasse, Simmesport), NOAA, & MS tributaries...",
        flush=True,
    )

    def load_usgs_hourly(pq_path: Path, val_col: str) -> np.ndarray:
        rows = con.execute(
            f"""
            SELECT CAST(ROUND((EPOCH(date_trunc('hour', time_utc)) - {T0_EPOCH}) / {HOUR_S}) AS INTEGER) AS h_idx,
                   AVG({val_col}) AS val
            FROM read_parquet({str(pq_path)!r})
            WHERE time_utc >= TIMESTAMPTZ {T_START_ISO!r} AND time_utc <= TIMESTAMPTZ {T_END_ISO!r}
              AND isfinite({val_col})
            GROUP BY 1 ORDER BY 1
            """
        ).fetchnumpy()
        out_arr = np.full(N_HOURS, np.nan, dtype=np.float64)
        idx = np.asarray(rows["h_idx"], dtype=np.int64)
        keep = (idx >= 0) & (idx < N_HOURS)
        out_arr[idx[keep]] = np.asarray(rows["val"], dtype=np.float64)[keep]
        return out_arr

    vicks_q_usgs = load_usgs_hourly(swot_backwater_dir / "data/derived/gauges/iv/USGS_07289000_00060_iv.parquet", "Q")
    br_q_usgs = load_usgs_hourly(swot_backwater_dir / "data/derived/gauges/iv/USGS_07374000_00060_iv.parquet", "Q")
    br_stage_raw = load_usgs_hourly(
        swot_backwater_dir / "data/derived/gauges/iv/USGS_07374000_00065_iv.parquet", "stage_m"
    )
    bc_q_usgs = load_usgs_hourly(swot_backwater_dir / "data/derived/gauges/iv/USGS_07374525_00060_iv.parquet", "Q")
    bc_stage_raw = load_usgs_hourly(
        swot_backwater_dir / "data/derived/gauges/iv/USGS_07374525_00065_iv.parquet", "stage_m"
    )
    simm_q_usgs = load_usgs_hourly(swot_backwater_dir / "data/derived/gauges/iv/USGS_07381490_00060_iv.parquet", "Q")

    br_wse_geod = br_stage_raw + float(geoid.navd88_to_egm08_shift(-91.1915556, 30.4456667))
    bc_wse_geod = (
        bc_stage_raw + BELLE_CHASSE_00065_TO_NAVD88_M + float(geoid.navd88_to_egm08_shift(-89.977847, 29.85715084))
    )

    noaa_pilots = load_usgs_hourly(
        swot_backwater_dir / "data/derived/gauges/noaa/NOAA_8760922_hourly.parquet", "water_level_m"
    )
    noaa_pilottown = load_usgs_hourly(
        swot_backwater_dir / "data/derived/gauges/noaa/NOAA_8760721_hourly.parquet", "water_level_m"
    )
    tribs = fetch_usgs_ms_tributaries(grid_times_s, cwms_cache)
    for tk, tv in tribs.items():
        print(f"   Tributary {tk:16s}: med={float(np.median(tv)):6.1f} max={float(np.max(tv)):6.1f} m³/s", flush=True)

    print("5. Extracting real Collection-D SWOT 5-km super-observations (-10..910 km)...", flush=True)
    # 184 5-km bins centered from -7.5 km up to +907.5 km
    bin_centers_km = -7.5 + 5.0 * np.arange(184, dtype=np.float64)
    swot_rows = con.execute(
        f"""
        WITH xmap AS (
            SELECT DISTINCT node_id, x_km
            FROM read_parquet({str(iso_pq)!r})
            WHERE x_km BETWEEN {X_DOWN_KM} AND {X_UP_KM}
        ),
        good_ov AS (
            SELECT cycle_id AS cycle, pass_id AS "pass"
            FROM read_parquet({str(ov_pq)!r}) WHERE used
        ),
        bad_cells AS (
            SELECT node_id, cycle_id AS cycle, pass_id AS "pass"
            FROM read_parquet({str(gated_pq)!r})
        ),
        dedup AS (
            SELECT g.*, x.x_km,
                   ROW_NUMBER() OVER (
                       PARTITION BY g.node_id, g.cycle, g."pass" ORDER BY g.filename ASC
                   ) AS rn
            FROM read_parquet({str(g2_parquet)!r}) g
            JOIN xmap x USING (node_id)
            JOIN good_ov USING (cycle, "pass")
            LEFT JOIN bad_cells b
              ON g.node_id = b.node_id AND g.cycle = b.cycle AND g."pass" = b."pass"
            WHERE b.node_id IS NULL
              AND g.cycle <= 100
              AND g.time > 0
              AND g.time_str BETWEEN {T_START_ISO!r} AND {T_END_ISO!r}
              AND g.node_q_b < 4194304
              AND g.xovr_cal_q < 2
              AND g.dark_frac <= 0.5
              AND ABS(g.xtrk_dist) BETWEEN 10000.0 AND 60000.0
              AND g.area_total > 0 AND (g.area_detct / g.area_total) > 0.50
              AND g.n_good_pix >= 20
              AND ABS(g.wse - g.p_wse) < 12.0
              AND NOT (g.ice_clim_f > 0) AND NOT (g.ice_dyn_f > 0)
              AND isfinite(g.wse)
              AND g.wse > -0.45
        )
        SELECT cycle, "pass" AS pass_id,
               CAST(FLOOR((x_km + 10.0) / 5.0) AS INTEGER) AS bin_id,
               EPOCH(MEDIAN(try_cast(time_str AS TIMESTAMPTZ))) - {T0_EPOCH} AS t_sec,
               COUNT(*) AS n_pts,
               MEDIAN(wse) AS wse_m,
               MAD(wse) AS wse_mad_m,
               MEDIAN(xtrk_dist) AS xtrk_m,
               MEDIAN(width) AS width_m
        FROM dedup
        WHERE rn = 1 AND x_km >= -10.0 AND x_km < 910.0
        GROUP BY 1, 2, 3
        HAVING COUNT(*) >= 8 AND MAD(wse) < 0.22
        ORDER BY cycle ASC, pass_id ASC, bin_id ASC
        """
    ).fetchnumpy()

    obs_cycle = np.asarray(swot_rows["cycle"], dtype=np.int64)
    obs_pass = np.asarray(swot_rows["pass_id"], dtype=np.int64)
    obs_bin = np.asarray(swot_rows["bin_id"], dtype=np.int64)
    obs_t_sec = np.asarray(swot_rows["t_sec"], dtype=np.float64)
    obs_wse = np.asarray(swot_rows["wse_m"], dtype=np.float64)
    obs_mad = np.asarray(swot_rows["wse_mad_m"], dtype=np.float64)
    obs_npts = np.asarray(swot_rows["n_pts"], dtype=np.float64)
    obs_xtrk = np.asarray(swot_rows["xtrk_m"], dtype=np.float64)
    obs_x_km = bin_centers_km[obs_bin]

    n_passes = len(set(zip(obs_cycle.tolist(), obs_pass.tolist())))
    print(f"   Extracted {len(obs_wse)} SWOT 5-km super-obs across {n_passes} overpasses (-10..910 km).", flush=True)

    print(
        "6. Auditing every mainstem WSE gauge against simultaneous SWOT overpasses (EGM2008 datum tie)...", flush=True
    )
    wse_gauges: list[tuple[str, float, np.ndarray]] = [
        ("arkansas_city", 912.14, cwms_series["arkansas_city_wse"]),
        ("greenville", 875.30, cwms_series["greenville_wse"]),
        ("lake_providence", 804.90, cwms_series["lake_providence_wse"]),
        ("vicksburg", 723.40, cwms_series["vicksburg_wse"]),
        ("natchez", 592.60, cwms_series["natchez_wse"]),
        ("knox_ldg", 512.00, cwms_series["knox_ldg_wse"]),
        ("red_river_ldg", 493.40, cwms_series["red_river_ldg_wse"]),
        ("st_francisville", 427.80, cwms_series["st_francisville_wse"]),
        ("baton_rouge", 381.36, br_wse_geod),
        ("donaldsonville", 291.50, cwms_series["donaldsonville_wse"]),
        ("reserve", 234.90, cwms_series["reserve_wse"]),
        ("new_orleans", 177.60, cwms_series["new_orleans_wse"]),
        ("belle_chasse", 134.03, bc_wse_geod),
        ("venice", 28.50, cwms_series["venice_wse"]),
        ("pilottown_msl", 14.80, noaa_pilottown),
        ("pilots_east_msl", -10.86, noaa_pilots),
    ]

    datum_audit: list[dict[str, Any]] = []
    aligned_wse_gauges: dict[str, np.ndarray] = {}
    for g_name, g_x_km, g_arr in wse_gauges:
        near_swot = np.abs(obs_x_km - g_x_km) <= 7.5
        if np.any(near_swot):
            h_idx = np.clip(np.rint(obs_t_sec[near_swot] / HOUR_S).astype(np.int64), 0, N_HOURS - 1)
            g_at_pass = g_arr[h_idx]
            s_at_pass = obs_wse[near_swot]
            # Average multiple bins per overpass near the gauge
            df_m = pd.DataFrame(
                {
                    "cyc": obs_cycle[near_swot],
                    "pas": obs_pass[near_swot],
                    "swot": s_at_pass,
                    "gauge": g_at_pass,
                }
            ).dropna()
            by_pass = df_m.groupby(["cyc", "pas"], as_index=False).median()
            diffs = (by_pass["swot"] - by_pass["gauge"]).to_numpy()
            n_m = len(diffs)
            med_off = float(np.median(diffs)) if n_m >= 3 else 0.0
            mad_off = float(1.4826 * np.median(np.abs(diffs - med_off))) if n_m >= 3 else float("nan")
        else:
            n_m, med_off, mad_off = 0, 0.0, float("nan")

        # Apply empirical SWOT EGM2008 benchmark-subsidence tie when >= 4 clean overpass matchups exist
        apply_tie = med_off if (n_m >= 4 and np.isfinite(mad_off) and mad_off < 0.35) else 0.0
        aligned_wse_gauges[g_name] = g_arr + apply_tie
        datum_audit.append(
            {
                "gauge": g_name,
                "x_km": g_x_km,
                "n_swot_overpasses": n_m,
                "swot_minus_geodetic_median_m": med_off,
                "anomaly_mad_sd_m": mad_off,
                "applied_tie_m": apply_tie,
            }
        )
        print(
            f"   {g_name:18s} (x={g_x_km:6.1f} km): {n_m:2d} SWOT passes | "
            f"SWOT - gauge_geod = {med_off:+6.3f} m (anomaly σ_MAD = {mad_off:5.3f} m) -> applied {apply_tie:+6.3f} m",
            flush=True,
        )

    # Save assembled arrays & tables
    cell_dist_m = (np.arange(N_CELLS, dtype=np.float64) + 0.5) * DX_M
    cell_x_km = X_UP_KM - cell_dist_m / 1_000.0  # Decreasing from 911.64 to -10.36

    # Build SWOT quantile WSE & width grids on the 923 cells
    x_asc = ehydro_nodes["x_km"].to_numpy()
    cell_lat = np.interp(cell_x_km, x_asc, ehydro_nodes["lat"].to_numpy())
    cell_lon = np.interp(cell_x_km, x_asc, ehydro_nodes["lon"].to_numpy())
    cell_navd_to_egm08 = geoid.navd88_to_egm08_shift(cell_lon, cell_lat)

    iso_piv = iso_df.pivot_table(index="x_km", columns="P", values="wse_smooth", aggfunc="median").sort_index()
    w_kern_10 = rbf_weights(cell_x_km, cell_x_km, 8.0)
    wse_p05 = w_kern_10 @ np.interp(
        cell_x_km, iso_piv.index.to_numpy(), iso_piv[0.05].interpolate().bfill().ffill().to_numpy()
    )
    wse_p50 = w_kern_10 @ np.interp(
        cell_x_km, iso_piv.index.to_numpy(), iso_piv[0.50].interpolate().bfill().ffill().to_numpy()
    )
    wse_p95 = w_kern_10 @ np.interp(
        cell_x_km, iso_piv.index.to_numpy(), iso_piv[0.95].interpolate().bfill().ffill().to_numpy()
    )

    w50_raw = (
        ehydro_nodes["w_obs_p50_m"]
        .where(ehydro_nodes["w_obs_p50_m"] > 80.0, ehydro_nodes["sword_width_m"])
        .ffill()
        .bfill()
        .to_numpy()
    )
    w20_raw = (
        ehydro_nodes["w_obs_p20_m"].where(ehydro_nodes["w_obs_p20_m"] > 80.0, 0.90 * w50_raw).ffill().bfill().to_numpy()
    )
    w80_raw = (
        ehydro_nodes["w_obs_p80_m"].where(ehydro_nodes["w_obs_p80_m"] > 80.0, 1.12 * w50_raw).ffill().bfill().to_numpy()
    )
    # Clamp Cubits Gap / Head of Passes multi-branch polygon merger (< 30 km)
    w50_raw = np.where((x_asc < 30.0) & (w50_raw > 1_150.0), 950.0, np.clip(w50_raw, 420.0, 1_800.0))
    w20_raw = np.clip(np.minimum(w20_raw, w50_raw), 350.0, 1_650.0)
    w80_raw = np.clip(np.maximum(w80_raw, w50_raw), 450.0, 2_400.0)

    cell_w20 = w_kern_10 @ np.interp(cell_x_km, x_asc, w20_raw)
    cell_w50 = w_kern_10 @ np.interp(cell_x_km, x_asc, w50_raw)
    cell_w80 = w_kern_10 @ np.interp(cell_x_km, x_asc, w80_raw)

    # Load CoNED + eHydro surveyed sections (-10.86..381.4 km)
    checked_csv = REPO_ROOT / "bench-results/lower-mississippi/checked/cells.csv"
    coned_df = pd.read_csv(checked_csv)
    coned_x_km = coned_df["chainage_m"].to_numpy(float) / 1_000.0 - 17.50
    coned_order = np.argsort(coned_x_km)
    coned_x_asc = coned_x_km[coned_order]
    coned_shift = np.interp(coned_x_asc, cell_x_km[::-1], cell_navd_to_egm08[::-1])
    coned_inv_egm = coned_df["invert_m"].to_numpy(float)[coned_order] + coned_shift
    coned_w0 = coned_df["width_m"].to_numpy(float)[coned_order]
    coned_ss = coned_df["side_slope"].to_numpy(float)[coned_order]

    ehydro_nodes.to_parquet(out_dir / "ehydro_nodes_egm08.parquet", index=False)
    adcp_df.to_csv(out_dir / "adcp_benchmarks.csv", index=False)

    # Total measured ORCC diversion outflow (positive m³/s leaving Mississippi at ~513.4 km)
    orcc_total_q = (
        np.nan_to_num(cwms_series["orcc_low_sill_q"], nan=0.0)
        + np.nan_to_num(cwms_series["orcc_aux_q"], nan=0.0)
        + np.nan_to_num(cwms_series["orcc_hydropower_q"], nan=0.0)
        + np.nan_to_num(cwms_series["orcc_overbank_q"], nan=0.0)
    )

    npz_dict: dict[str, Any] = {
        "grid_times_s": grid_times_s,
        "cell_dist_m": cell_dist_m,
        "cell_x_km": cell_x_km,
        "cell_lat": cell_lat,
        "cell_lon": cell_lon,
        "cell_navd_to_egm08": cell_navd_to_egm08,
        "wse_p05": wse_p05,
        "wse_p50": wse_p50,
        "wse_p95": wse_p95,
        "cell_w20": cell_w20,
        "cell_w50": cell_w50,
        "cell_w80": cell_w80,
        "coned_x_asc": coned_x_asc,
        "coned_inv_egm": coned_inv_egm,
        "coned_w0": coned_w0,
        "coned_ss": coned_ss,
        "bin_centers_km": bin_centers_km,
        "obs_cycle": obs_cycle,
        "obs_pass": obs_pass,
        "obs_bin": obs_bin,
        "obs_t_sec": obs_t_sec,
        "obs_wse": obs_wse,
        "obs_mad": obs_mad,
        "obs_npts": obs_npts,
        "obs_xtrk": obs_xtrk,
        # Discharges (m³/s)
        "q_arkansas_city": cwms_series["arkansas_city_q"],
        "q_greenville": cwms_series["greenville_q"],
        "q_vicksburg_usgs": vicks_q_usgs,
        "q_natchez": cwms_series["natchez_q"],
        "q_orcc_outflow": orcc_total_q,
        "q_tarbert_ldg": cwms_series["tarbert_ldg_q"],
        "q_baton_rouge_usgs": br_q_usgs,
        "q_belle_chasse_usgs": bc_q_usgs,
        "q_simmesport_usgs": simm_q_usgs,
        "q_yazoo": tribs["yazoo_q"],
        "q_big_black": tribs["big_black_q"],
        "q_homochitto": tribs["homochitto_q"],
    }
    for g_name, g_aligned in aligned_wse_gauges.items():
        npz_dict[f"wse_{g_name}"] = g_aligned

    np.savez_compressed(out_dir / "mississippi_900km_inputs.npz", **npz_dict)
    manifest = {
        "t_start_utc": T_START_ISO,
        "t_end_utc": T_END_ISO,
        "n_hours": N_HOURS,
        "x_up_km": X_UP_KM,
        "x_down_km": X_DOWN_KM,
        "n_cells": N_CELLS,
        "dx_m": DX_M,
        "swot_super_obs": int(len(obs_wse)),
        "swot_overpasses": n_passes,
        "cwms_series": cwms_meta,
        "datum_audit_swot_egm2008": datum_audit,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"\nSaved assembled 923-km dataset to {out_dir / 'mississippi_900km_inputs.npz'}", flush=True)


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
        "--sword-v17c-db",
        type=Path,
        default=_optional_env_path("SWORD_V17C_DB"),
        help="Path to SWORD v17c DuckDB database (or set SWORD_V17C_DB).",
    )
    parser.add_argument(
        "--g2-parquet",
        type=Path,
        default=_optional_env_path("VENANT_G2_PARQUET"),
        help="Path to Collection-D SWOT g2_nodes parquet file (or set VENANT_G2_PARQUET).",
    )
    args = parser.parse_args()
    swot_backwater_dir = _require_external_path(
        args.swot_backwater_dir,
        label="External swot-backwater directory",
        env_var="SWOT_BACKWATER_DIR",
        cli_flag="--swot-backwater-dir",
    )
    sword_v17c_db = _require_external_path(
        args.sword_v17c_db,
        label="SWORD v17c DuckDB database",
        env_var="SWORD_V17C_DB",
        cli_flag="--sword-v17c-db",
    )
    g2_parquet = _require_external_path(
        args.g2_parquet,
        label="SWOT g2_nodes parquet file",
        env_var="VENANT_G2_PARQUET",
        cli_flag="--g2-parquet",
    )
    build_inputs(args.out_dir, g2_parquet, swot_backwater_dir, sword_v17c_db)


if __name__ == "__main__":
    main()
