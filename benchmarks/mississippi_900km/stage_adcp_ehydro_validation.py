"""Stage non-circular field validation datasets: paired USGS boat-ADCP transects & repeat USACE eHydro surveys.

Gathers and stages into `bench-results/multi_river_m2/inputs/adcp_ehydro_validation.json`:
  1. Discrete USGS OGC `channel-measurements` transects (`channel_flow`, `channel_width`,
     `channel_area`, `channel_velocity`, `channel_material`, `channel_measurement_type`) paired with
     daily `00065` gage height at upper-reach (normal-flow) and lower-reach (coastal scour-trough)
     gauges across Lower Mississippi, Apalachicola, Alabama/Tombigbee/Mobile, and Sacramento.
  2. Repeat multi-date USACE eHydro hydrographic surveys (local swot-backwater archive + USACE eHydro
     ArcGIS FeatureServer) spanning low-flow M1 and flood/post-flood M2 epochs on overlapping sheets,
     computing paired point-matched bed elevation differences dz_b = z_high_or_post - z_low.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import io
import json
import os
from pathlib import Path
import time
from typing import Any
import urllib.parse
import urllib.request
import zipfile

import numpy as np
import pandas as pd
from scipy.spatial import KDTree

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_JSON = REPO_ROOT / "bench-results/multi_river_m2/inputs/adcp_ehydro_validation.json"
CACHE_DIR = REPO_ROOT / "bench-results/multi_river_m2/inputs/_field_cache"


def _optional_env_path(var: str) -> Path | None:
    raw = os.environ.get(var, "").strip()
    return Path(raw).expanduser() if raw else None


SWOT_BW: Path | None = _optional_env_path("SWOT_BACKWATER_DIR")

OGC = "https://api.waterdata.usgs.gov/ogcapi/v0/collections"
EHYDRO_QUERY_URL = (
    "https://services7.arcgis.com/n1YM8pTrFmm7L4hs/arcgis/rest/services/eHydro_Survey_Data/FeatureServer/0/query"
)

FT_TO_M = 0.3048
CFS_TO_M3S = FT_TO_M**3

KNOWN_SITES: list[tuple[str, str, str, str, float]] = [
    ("mississippi", "upper", "07289000", "Vicksburg, MS", 723.4),
    ("mississippi", "upper", "07374000", "Baton Rouge, LA", 381.4),
    ("mississippi", "lower", "07374525", "Belle Chasse, LA", 134.0),
    ("apalachicola", "upper", "02358000", "Chattahoochee, FL", 171.0),
    ("apalachicola", "upper", "02358700", "Blountstown, FL", 125.0),
    ("apalachicola", "lower", "02358754", "Wewahitchka, FL", 68.0),
    ("apalachicola", "lower", "02359170", "Sumatra, FL", 33.2),
    ("alabama", "upper", "02428400", "Claiborne L&D, AL", 225.0),
    ("alabama", "upper", "02428401", "Below Claiborne L&D, AL", 224.0),
    ("alabama", "upper", "02429500", "Claiborne, AL", 208.0),
    ("alabama", "lower", "02429540", "Choctaw Bluff, AL", 140.0),
    ("tombigbee", "upper", "02469761", "Coffeeville L&D, AL", 232.0),
    ("tombigbee", "lower", "02470050", "Tombigbee nr Leroy, AL", 142.0),
    ("alabama_mobile", "lower", "02470500", "Mobile R. nr Mt Vernon, AL", 66.0),
    ("alabama_mobile", "lower", "02470629", "Mobile R. at Bucks, AL", 52.0),
    ("sacramento", "upper", "11425500", "Verona, CA", 152.0),
    ("sacramento", "upper", "11447650", "Freeport, CA", 111.0),
    ("sacramento", "lower", "11447890", "Above Delta Cross Channel, CA", 85.0),
    ("sacramento", "lower", "11447905", "Below Georgiana Slough, CA", 79.0),
    ("sacramento", "lower", "11455420", "Rio Vista, CA", 60.0),
]


def fetch_json_safe(url: str, cache_path: Path, retries: int = 3) -> dict[str, Any]:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.exists() and cache_path.stat().st_size > 15:
        return json.loads(cache_path.read_text(encoding="utf-8"))
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "venant-validation/1.0"})
            with urllib.request.urlopen(req, timeout=45) as resp:
                data: dict[str, Any] = json.load(resp)
            cache_path.write_text(json.dumps(data), encoding="utf-8")
            time.sleep(0.15)
            return data
        except Exception as exc:
            if attempt + 1 == retries:
                print(f"   [warn] GET failed after {retries} tries ({url[:95]}...): {exc}")
                return {}
            time.sleep(0.8 * (attempt + 1))
    return {}


def fetch_bytes_safe(url: str, cache_path: Path, retries: int = 2) -> bytes | None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.exists() and cache_path.stat().st_size > 100:
        return cache_path.read_bytes()
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "venant-validation/1.0"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                raw = resp.read()
            cache_path.write_bytes(raw)
            return raw
        except Exception as exc:
            if attempt + 1 == retries:
                print(f"   [warn] Binary GET failed ({url[:95]}...): {exc}")
                return None
            time.sleep(0.8 * (attempt + 1))
    return None


def fetch_ogc_paginated(url: str, prefix: str, max_pages: int = 8) -> list[dict[str, Any]]:
    feats: list[dict[str, Any]] = []
    next_url: str | None = url
    page = 0
    while next_url is not None and page < max_pages:
        data = fetch_json_safe(next_url, CACHE_DIR / f"{prefix}_p{page}.json")
        if not data:
            break
        feats.extend(data.get("features", []))
        next_url = None
        for link in data.get("links", []):
            if link.get("rel") == "next" and link.get("href"):
                next_url = str(link["href"])
                break
        page += 1
    return feats


def discover_ogc_bbox_sites(bbox: tuple[float, float, float, float], tag: str) -> list[tuple[str, str]]:
    """Discover USGS stream monitoring locations inside a lon/lat bounding box via OGC API."""
    b_str = ",".join(f"{v:.4f}" for v in bbox)
    url = f"{OGC}/monitoring-locations/items?f=json&limit=200&bbox={b_str}&site_type_code=ST"
    data = fetch_json_safe(url, CACHE_DIR / f"ogc_sites_{tag}.json")
    found: list[tuple[str, str]] = []
    for f in data.get("features", []):
        p = f.get("properties", {})
        mid = str(p.get("id", ""))
        nm = str(p.get("monitoring_location_name", ""))
        if mid.startswith("USGS-") and any(k in nm.upper() for k in ("ALABAMA", "TOMBIGBEE", "MOBILE", "APALACHICOLA")):
            found.append((mid.replace("USGS-", ""), nm))
    return found


def load_site_channel_measurements(site_no: str, swot_bw: Path | None = None) -> pd.DataFrame:
    """Load channel measurements from local swot-backwater cache if present, else USGS OGC API."""
    bw_dir = swot_bw if swot_bw is not None else SWOT_BW
    local_fp = bw_dir / f"workshop/depth_inversion/usgs_channel_measurements/chan_{site_no}.json" if bw_dir else None
    if local_fp is not None and local_fp.exists() and local_fp.stat().st_size > 50:
        feats = json.loads(local_fp.read_text(encoding="utf-8")).get("features", [])
    else:
        url = (
            f"{OGC}/channel-measurements/items?f=json&limit=1000"
            f"&monitoring_location_id={urllib.parse.quote('USGS-' + site_no)}"
        )
        feats = fetch_ogc_paginated(url, f"ogc_cm_{site_no}", max_pages=6)
    if not feats:
        return pd.DataFrame()

    df = pd.DataFrame([f.get("properties", {}) for f in feats])
    for col in ("channel_flow", "channel_width", "channel_area", "channel_velocity"):
        if col not in df.columns:
            df[col] = np.nan
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["channel_flow", "channel_width", "channel_area"]).copy()
    if df.empty:
        return df

    # Compute velocity from Q/A when channel_velocity is missing or zero on valid area
    vel_raw = df["channel_velocity"].to_numpy(dtype=np.float64)
    vel_qa = df["channel_flow"].to_numpy(dtype=np.float64) / np.maximum(
        df["channel_area"].to_numpy(dtype=np.float64), 1.0
    )
    df["vel_fps"] = np.where(np.isfinite(vel_raw) & (vel_raw > 0.01), vel_raw, vel_qa)

    if "channel_name" in df.columns:
        non_ob = ~df["channel_name"].fillna("").astype(str).str.lower().str.contains(
            "floodway|overbank|spill|bypass|culvert|overflow"
        )
        if non_ob.any():
            df = df[non_ob].copy()

    df = df[(df["channel_width"] > 45.0) & (df["channel_area"] > 120.0) & (df["channel_flow"] > 0.0)].copy()
    if df.empty:
        return df

    # Keep primary mainstem channel per field_visit_id / measurement_number
    dedup_col = "field_visit_id" if "field_visit_id" in df.columns else "measurement_number"
    if dedup_col in df.columns:
        df = df.sort_values("channel_area", ascending=False).drop_duplicates(subset=[dedup_col]).copy()

    ts = pd.to_datetime(df["time"], utc=True, errors="coerce")
    df["dt_utc"] = ts
    df["date"] = ts.dt.strftime("%Y-%m-%d")
    df["year"] = ts.dt.year
    df["q_m3s"] = df["channel_flow"] * CFS_TO_M3S
    df["w_m"] = df["channel_width"] * FT_TO_M
    df["a_m2"] = df["channel_area"] * (FT_TO_M**2)
    df["u_ms"] = df["vel_fps"] * FT_TO_M
    df["h_m"] = df["a_m2"] / np.maximum(df["w_m"], 1.0)
    df["method"] = df.get("channel_measurement_type", pd.Series("", index=df.index)).fillna("").astype(str)
    df["material"] = df.get("channel_material", pd.Series("", index=df.index)).fillna("").astype(str)

    # Reject corrupted sub-channel fragments (< 35% of median mainstem width)
    med_w = float(df["w_m"].median())
    df = df[df["w_m"] >= 0.45 * med_w].copy()
    return df.sort_values("dt_utc").reset_index(drop=True)


def load_daily_stage_m(site_no: str, swot_bw: Path | None = None) -> pd.Series:
    """Load full 2005-2026 daily mean gage height / WSE (m) from USGS OGC daily API (00065 or 63160) + local IV."""
    parts: list[pd.Series] = []
    for pcode in ("00065", "63160"):
        url = (
            f"{OGC}/daily/items?f=json&limit=10000"
            f"&monitoring_location_id={urllib.parse.quote('USGS-' + site_no)}"
            f"&parameter_code={pcode}&statistic_id=00003&time=2005-01-01/2026-12-01"
        )
        feats = fetch_ogc_paginated(url, f"ogc_dv{pcode}_{site_no}", max_pages=4)
        rows: list[tuple[str, float]] = []
        for f in feats:
            p = f.get("properties", {})
            t_s = str(p.get("time", ""))[:10]
            val = p.get("value")
            unit = str(p.get("unit_of_measure", "ft")).lower()
            if t_s and val is not None:
                try:
                    vf = float(val) * (FT_TO_M if "ft" in unit else 1.0)
                    rows.append((t_s, vf))
                except ValueError:
                    continue
        if rows:
            s_ogc = pd.DataFrame(rows, columns=["date", "stage_m"]).drop_duplicates("date").set_index("date")["stage_m"]
            parts.append(s_ogc.astype(float))
            break

    bw_dir = swot_bw if swot_bw is not None else SWOT_BW
    if bw_dir is not None:
        for cand in (
            bw_dir / f"data/derived/gauges/longterm/USGS_{site_no}_00065.parquet",
            bw_dir / f"data/derived/gauges/iv/USGS_{site_no}_00065_iv.parquet",
        ):
            if cand.exists():
                try:
                    pdf = pd.read_parquet(cand)
                    tcol = "date" if "date" in pdf.columns else "time_utc"
                    vcol = "stage_m" if "stage_m" in pdf.columns else [c for c in pdf.columns if c != tcol][0]
                    s_loc = (
                        pdf.groupby(pd.to_datetime(pdf[tcol], utc=True).dt.strftime("%Y-%m-%d"))[vcol]
                        .mean()
                        .astype(float)
                    )
                    parts.append(s_loc)
                except Exception:
                    pass

    if not parts:
        return pd.Series(dtype=float)
    combined = pd.concat(parts)
    return combined[~combined.index.duplicated(keep="first")].sort_index()


def load_daily_q_m3s(site_no: str, swot_bw: Path | None = None) -> pd.Series:
    """Load daily mean mainstem discharge (m3/s) for pairing upper & lower ADCP transects on common Q."""
    bw_dir = swot_bw if swot_bw is not None else SWOT_BW
    if bw_dir is not None:
        cand = bw_dir / f"data/derived/gauges/longterm/USGS_{site_no}_00060.parquet"
        if cand.exists():
            try:
                pdf = pd.read_parquet(cand)
                tcol = "date" if "date" in pdf.columns else "time_utc"
                s = pdf.groupby(pd.to_datetime(pdf[tcol]).dt.strftime("%Y-%m-%d"))["Q"].mean()
                return s.astype(float)
            except Exception:
                pass
    url = (
        f"{OGC}/daily/items?f=json&limit=10000"
        f"&monitoring_location_id={urllib.parse.quote('USGS-' + site_no)}"
        "&parameter_code=00060&statistic_id=00003&time=2000-01-01/2026-12-01"
    )
    feats = fetch_ogc_paginated(url, f"ogc_dv00060_{site_no}", max_pages=4)
    rows: list[tuple[str, float]] = []
    for f in feats:
        p = f.get("properties", {})
        t_s = str(p.get("time", ""))[:10]
        val = p.get("value")
        if t_s and val is not None:
            try:
                rows.append((t_s, float(val) * CFS_TO_M3S))
            except ValueError:
                continue
    if not rows:
        return pd.Series(dtype=float)
    return pd.DataFrame(rows, columns=["date", "q"]).drop_duplicates("date").set_index("date")["q"].astype(float)


def compute_stage_controlled_scour(df: pd.DataFrame, stage_s: pd.Series, q_bf_m3s: float) -> dict[str, Any]:
    """Compute live stage-controlled cross-sectional bed elevation anomaly dz_b(Q) = -(A_ADCP - A_static(eta))/W."""
    if stage_s.empty:
        return {"n_staged": 0}
    sub = df[df["year"] >= 2005].copy()
    sub["stage_m"] = stage_s.reindex(sub["date"]).to_numpy(dtype=np.float64)
    sub = sub.dropna(subset=["stage_m", "a_m2", "w_m", "q_m3s"]).copy()
    if len(sub) < 10:
        return {"n_staged": len(sub)}

    # Reject gross stage-area outliers (> 4 MAD from linear stage-area fit)
    p1 = np.polyfit(sub["stage_m"].to_numpy(), sub["a_m2"].to_numpy(), 1)
    res0 = sub["a_m2"].to_numpy() - np.polyval(p1, sub["stage_m"].to_numpy())
    mad0 = float(np.median(np.abs(res0 - np.median(res0))))
    if mad0 > 0:
        sub = sub[np.abs(res0 - np.median(res0)) <= 4.0 * mad0].copy()
    if len(sub) < 10:
        return {"n_staged": len(sub)}

    order = np.argsort(sub["stage_m"].to_numpy())
    eta_s = sub["stage_m"].to_numpy()[order]
    w_s = sub["w_m"].to_numpy()[order]
    eta_grid = np.linspace(float(eta_s.min()), float(eta_s.max()), 200)
    w_med = pd.Series(w_s).rolling(5, center=True, min_periods=1).median().to_numpy()
    w_grid = np.interp(eta_grid, eta_s, w_med)
    da_grid = np.r_[0.0, np.cumsum(0.5 * (w_grid[:-1] + w_grid[1:]) * np.diff(eta_grid))]

    a_rel = np.interp(sub["stage_m"].to_numpy(), eta_grid, da_grid)
    q_arr = sub["q_m3s"].to_numpy()
    low_m = q_arr <= 0.55 * q_bf_m3s
    if int(np.sum(low_m)) < 4:
        low_m = q_arr <= float(np.median(q_arr))
    a0 = float(np.median(sub["a_m2"].to_numpy()[low_m] - a_rel[low_m]))
    a_static = a0 + a_rel

    da_m2 = sub["a_m2"].to_numpy() - a_static
    dz_bed_m = -da_m2 / np.maximum(sub["w_m"].to_numpy(), 1.0)
    hi_m = q_arr >= 0.85 * q_bf_m3s

    med_low = float(np.median(dz_bed_m[low_m]))
    med_hi = float(np.median(dz_bed_m[hi_m])) if int(np.sum(hi_m)) >= 3 else float("nan")
    corr_q_dz = float(np.corrcoef(q_arr, dz_bed_m)[0, 1]) if len(q_arr) >= 8 else float("nan")

    return {
        "n_staged": len(sub),
        "n_high_flow": int(np.sum(hi_m)),
        "median_dz_low_m": round(med_low, 3),
        "median_dz_high_m": round(med_hi, 3) if np.isfinite(med_hi) else None,
        "scour_shift_high_minus_low_m": round(med_hi - med_low, 3) if np.isfinite(med_hi) else None,
        "corr_q_dz": round(corr_q_dz, 3) if np.isfinite(corr_q_dz) else None,
        "points": [
            {
                "date": str(r["date"]),
                "q_m3s": round(float(r["q_m3s"]), 1),
                "stage_m": round(float(r["stage_m"]), 3),
                "a_m2": round(float(r["a_m2"]), 1),
                "a_static_m2": round(float(ast), 1),
                "w_m": round(float(r["w_m"]), 1),
                "u_ms": round(float(r["u_ms"]), 4),
                "dz_bed_m": round(float(dz), 3),
            }
            for (_, r), ast, dz in zip(sub.iterrows(), a_static, dz_bed_m)
        ],
    }


def analyze_local_repeat_ehydro(q_br_daily: pd.Series, swot_bw: Path | None = None) -> list[dict[str, Any]]:
    """Check local swot-backwater eHydro archives & USACE FeatureServer for multi-date repeat trough surveys."""
    results: list[dict[str, Any]] = []

    # 1. Inspect local swot-backwater/workshop/backwater_zone/*_bed.csv if present (already has per-survey node elevations!)
    bw_dir = swot_bw if swot_bw is not None else SWOT_BW
    wz = bw_dir / "workshop/backwater_zone" if bw_dir is not None else None
    if wz is not None and wz.exists():
        for bed_csv in sorted(wz.glob("*_bed.csv")):
            try:
                bdf = pd.read_csv(bed_csv)
                print(f"   Local bed CSV {bed_csv.name}: {len(bdf)} rows, cols={list(bdf.columns)[:10]}")
            except Exception:
                pass

    # 2. Query USACE eHydro FeatureServer for repeat surveys in Belle Chasse / Carrollton (Lower Miss) & Claiborne Lower (Alabama)
    bboxes = {
        "mississippi_belle_chasse": (-90.06, 29.83, -89.93, 29.95),
        "mississippi_carrollton": (-90.16, 29.91, -90.08, 29.97),
        "alabama_lower_trough": (-87.92, 31.15, -87.74, 31.35),
        "tombigbee_lower_trough": (-88.03, 31.18, -87.89, 31.42),
    }
    for tag, (xmin, ymin, xmax, ymax) in bboxes.items():
        params = {
            "where": "1=1",
            "geometry": f"{xmin},{ymin},{xmax},{ymax}",
            "geometryType": "esriGeometryEnvelope",
            "inSR": "4326",
            "spatialRel": "esriSpatialRelIntersects",
            "outFields": "*",
            "returnGeometry": "false",
            "f": "json",
        }
        url = f"{EHYDRO_QUERY_URL}?{urllib.parse.urlencode(params)}"
        data = fetch_json_safe(url, CACHE_DIR / f"ehydro_all_{tag}.json")
        feats = data.get("features", [])
        if feats and "attributes" in feats[0]:
            sample_keys = list(feats[0]["attributes"].keys())
            if tag == "mississippi_belle_chasse":
                print(f"   eHydro FeatureServer keys: {sample_keys[:14]}")
        by_area: dict[str, list[dict[str, Any]]] = {}
        for f in feats:
            a_raw = f.get("attributes", {})
            a = {str(k).upper(): v for k, v in a_raw.items()}
            ts_ms = a.get("SURVEYDATE") or a.get("SURVEYDATEEND") or a.get("DATE_SURVEY")
            src_url = a.get("SOURCEDATALOCATION") or a.get("SDSURL") or a.get("DOWNLOADURL")
            if ts_ms is None or not src_url:
                continue
            dt_str = datetime.fromtimestamp(float(ts_ms) / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d")
            ca = str(
                a.get("CHANNELAREAIDFK") or a.get("CHANNELAREA") or a.get("REACHNAME") or str(a.get("SURVEYID", ""))[:8]
            )
            q_val = float(q_br_daily.get(dt_str, np.nan)) if "mississippi" in tag else float("nan")
            by_area.setdefault(ca, []).append(
                {
                    "survey_id": str(a.get("SURVEYID") or a.get("SURVEYJOBIDPK") or a.get("OBJECTID") or ""),
                    "date": dt_str,
                    "url": str(src_url),
                    "q_m3s": round(q_val, 1) if np.isfinite(q_val) else None,
                }
            )

        multi = {ca: sorted(lst, key=lambda x: x["date"]) for ca, lst in by_area.items() if len(lst) >= 3}
        print(f"   eHydro [{tag}]: {len(feats)} surveys across {len(multi)} repeat channel areas (>=3 epochs)")
        for ca, lst in list(multi.items())[:2]:
            # For Mississippi, pick a low-flow M1 survey and a high-flow (>28k m3/s) survey on the exact same sheet!
            with_q = [x for x in lst if x["q_m3s"] is not None]
            if len(with_q) >= 2:
                lo_s = min(with_q, key=lambda x: float(x["q_m3s"]))
                hi_s = max(with_q, key=lambda x: float(x["q_m3s"]))
                print(
                    f"      area {ca}: N={len(lst)} | low-Q={lo_s['date']} ({lo_s['q_m3s']} m3/s, {lo_s['survey_id']}) "
                    f"vs high-Q={hi_s['date']} ({hi_s['q_m3s']} m3/s, {hi_s['survey_id']})"
                )
                diff = try_diff_ehydro_zips(lo_s, hi_s, f"{tag}_{ca[:12]}")
                if diff is not None:
                    results.append(diff)
            else:
                # Pick autumn low-flow (Sep-Nov) vs spring flood/post-flood (Mar-May)
                low_cands = [x for x in lst if int(x["date"][5:7]) in (9, 10, 11) and int(x["date"][:4]) >= 2018]
                hi_cands = [x for x in lst if int(x["date"][5:7]) in (3, 4, 5) and int(x["date"][:4]) >= 2018]
                if low_cands and hi_cands:
                    lo_s, hi_s = low_cands[-1], hi_cands[-1]
                    print(f"      area {ca}: N={len(lst)} | autumn={lo_s['date']} vs spring={hi_s['date']}")
                    diff = try_diff_ehydro_zips(lo_s, hi_s, f"{tag}_{ca[:12]}")
                    if diff is not None:
                        results.append(diff)
    return results


def extract_xyz_from_ehydro_zip(raw_bytes: bytes) -> tuple[pd.DataFrame, str]:
    """Parse XYZ/PTS/CSV/GDB text soundings from an eHydro ZIP archive."""
    with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
        names = zf.namelist()
        text_cands = [
            n
            for n in names
            if n.lower().endswith((".xyz", ".pts", ".csv", ".txt"))
            and not any(k in n.lower() for k in ("meta", "readme", "log", "report"))
        ]
        if not text_cands:
            return pd.DataFrame(), f"no_xyz({[Path(n).suffix for n in names[:6]]})"
        best = max(text_cands, key=lambda n: zf.getinfo(n).file_size)
        txt = zf.read(best).decode("utf-8", errors="replace")

    pts: list[tuple[float, float, float]] = []
    for ln in txt.splitlines():
        s = ln.strip()
        if not s or s[0] in ("#", "/", "P", "X", "x", "E", "N"):
            continue
        parts = s.replace(",", " ").split()
        if len(parts) >= 3:
            try:
                vals = [float(p) for p in parts[:5] if p.replace(".", "", 1).replace("-", "", 1).isdigit()]
            except ValueError:
                continue
            if len(vals) >= 3:
                if len(vals) >= 4 and vals[0] == int(vals[0]) and abs(vals[1]) > 1e4 and abs(vals[2]) > 1e4:
                    x, y, z = vals[1], vals[2], vals[3]
                else:
                    x, y, z = vals[0], vals[1], vals[2]
                if abs(x) > 100.0 and abs(y) > 100.0 and abs(z) < 500.0:
                    pts.append((x, y, z))
    if not pts:
        return pd.DataFrame(), f"empty_parse({best})"
    arr = np.asarray(pts, dtype=np.float64)
    return pd.DataFrame({"x": arr[:, 0], "y": arr[:, 1], "z_ft": arr[:, 2]}), best


def try_diff_ehydro_zips(lo_s: dict[str, Any], hi_s: dict[str, Any], tag: str) -> dict[str, Any] | None:
    ba = fetch_bytes_safe(lo_s["url"], CACHE_DIR / f"eh_{tag}_{lo_s['date']}.zip")
    bb = fetch_bytes_safe(hi_s["url"], CACHE_DIR / f"eh_{tag}_{hi_s['date']}.zip")
    if not ba or not bb:
        return None
    dfa, na = extract_xyz_from_ehydro_zip(ba)
    dfb, nb = extract_xyz_from_ehydro_zip(bb)
    if len(dfa) < 80 or len(dfb) < 80:
        print(f"         [skip] {tag}: parsed ({len(dfa)} from {na}, {len(dfb)} from {nb})")
        return None

    tree = KDTree(dfa[["x", "y"]].to_numpy())
    dist, idx = tree.query(dfb[["x", "y"]].to_numpy(), distance_upper_bound=20.0)
    keep = np.isfinite(dist) & (idx < len(dfa))
    n_m = int(np.sum(keep))
    if n_m < 80:
        print(f"         [skip] {tag}: only {n_m} spatial matches within 20 ft")
        return None

    za_ft = dfa["z_ft"].to_numpy()[idx[keep]]
    zb_ft = dfb["z_ft"].to_numpy()[keep]
    # Note USACE eHydro convention: check sign (if positive depths vs negative elevations)
    # Standardize to elevation z_elev_ft (negative below datum/gage zero): if median > +15 ft in deep river, it's sounding depth positive-down
    sign_a = -1.0 if float(np.median(za_ft)) > 15.0 else 1.0
    sign_b = -1.0 if float(np.median(zb_ft)) > 15.0 else 1.0
    ea_m = sign_a * za_ft * FT_TO_M
    eb_m = sign_b * zb_ft * FT_TO_M
    dz_m = eb_m - ea_m  # negative = high-flow bed scoured deeper than low-flow bed!
    # Filter to deep active thalweg/trough core (deeper half of channel points)
    core = ea_m <= float(np.median(ea_m))
    dz_core = dz_m[core] if int(np.sum(core)) >= 40 else dz_m

    res = {
        "tag": tag,
        "low_survey": lo_s,
        "high_survey": hi_s,
        "file_low": na,
        "file_high": nb,
        "n_matched_pts": n_m,
        "elev_low_p50_m": round(float(np.median(ea_m)), 2),
        "elev_high_p50_m": round(float(np.median(eb_m)), 2),
        "dz_all_p50_m": round(float(np.median(dz_m)), 3),
        "dz_core_p50_m": round(float(np.median(dz_core)), 3),
        "dz_core_p25_m": round(float(np.percentile(dz_core, 25)), 3),
        "dz_core_p75_m": round(float(np.percentile(dz_core, 75)), 3),
    }
    print(
        f"         [MATCH] {tag}: {n_m} matched soundings | dz_all={res['dz_all_p50_m']:+.2f} m, "
        f"dz_core={res['dz_core_p50_m']:+.2f} m (IQR {res['dz_core_p25_m']:+.2f}..{res['dz_core_p75_m']:+.2f} m)"
    )
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-json", type=Path, default=OUT_JSON)
    parser.add_argument(
        "--swot-backwater-dir",
        type=Path,
        default=SWOT_BW,
        help="Optional local swot-backwater cache directory (or set SWOT_BACKWATER_DIR).",
    )
    args = parser.parse_args()
    swot_bw: Path | None = args.swot_backwater_dir
    if swot_bw is not None and not swot_bw.exists():
        raise FileNotFoundError(
            f"External swot-backwater directory not found at {swot_bw}. "
            "Check --swot-backwater-dir or environment variable SWOT_BACKWATER_DIR."
        )

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    print("1. Discovering lower Alabama / Tombigbee / Mobile USGS stream gauges via OGC API...", flush=True)
    ogc_extra = discover_ogc_bbox_sites((-88.20, 30.80, -87.50, 31.85), "lower_mobile_basin")
    for sno, nm in ogc_extra[:12]:
        print(f"   OGC site USGS-{sno}: {nm}")

    known_ids = {s[2] for s in KNOWN_SITES}
    all_sites = list(KNOWN_SITES)
    for sno, nm in ogc_extra:
        if sno not in known_ids:
            slug = (
                "alabama"
                if "ALABAMA" in nm.upper()
                else ("tombigbee" if "TOMBIGBEE" in nm.upper() else "alabama_mobile")
            )
            all_sites.append((slug, "discovered", sno, nm, -1.0))

    q_bf_by_river = {
        "mississippi": 33000.0,
        "apalachicola": 1250.0,
        "alabama": 2520.0,
        "tombigbee": 2100.0,
        "alabama_mobile": 4500.0,
        "sacramento": 2180.0,
    }

    # Load daily master discharges for pairing upper & lower gauges on common mainstem Q
    q_br_daily = load_daily_q_m3s("07374000", swot_bw=swot_bw)
    q_ap_daily = load_daily_q_m3s("02358000", swot_bw=swot_bw)
    q_sac_daily = load_daily_q_m3s("11447650", swot_bw=swot_bw)
    q_al_daily = load_daily_q_m3s("02428400", swot_bw=swot_bw)
    q_tb_daily = load_daily_q_m3s("02469761", swot_bw=swot_bw)
    master_q_map = {
        "mississippi": q_br_daily,
        "apalachicola": q_ap_daily,
        "sacramento": q_sac_daily,
        "alabama": q_al_daily,
        "tombigbee": q_tb_daily,
        "alabama_mobile": q_al_daily.add(q_tb_daily, fill_value=np.nan),
    }

    print("\n2. Loading/fetching discrete USGS ADCP channel transects & stage-controlled scour...", flush=True)
    site_payloads: list[dict[str, Any]] = []
    for r_slug, role, sno, label, x_km in all_sites:
        df = load_site_channel_measurements(sno, swot_bw=swot_bw)
        if len(df) < 5:
            continue
        q_bf = q_bf_by_river.get(r_slug, 2000.0)
        mq_s = master_q_map.get(r_slug, pd.Series(dtype=float))
        df["q_ref_m3s"] = mq_s.reindex(df["date"]).to_numpy(dtype=np.float64)
        df["q_plot_m3s"] = np.where(np.isfinite(df["q_ref_m3s"]), df["q_ref_m3s"], df["q_m3s"])

        stage_s = load_daily_stage_m(sno, swot_bw=swot_bw) if role in ("upper", "lower") else pd.Series(dtype=float)
        scour_info = compute_stage_controlled_scour(df, stage_s, q_bf)

        df_mod = df[df["year"] >= 2000].copy()
        if len(df_mod) < 5:
            df_mod = df

        rec_summary = {
            "river": r_slug,
            "role": role,
            "site_no": sno,
            "label": label,
            "x_km": x_km,
            "n_total": len(df),
            "n_modern": len(df_mod),
            "q_min_max_m3s": [round(float(df_mod["q_m3s"].min()), 1), round(float(df_mod["q_m3s"].max()), 1)],
            "u_p10_p50_p90_ms": [
                round(float(df_mod["u_ms"].quantile(0.10)), 3),
                round(float(df_mod["u_ms"].quantile(0.50)), 3),
                round(float(df_mod["u_ms"].quantile(0.90)), 3),
            ],
            "h_p50_m": round(float(df_mod["h_m"].median()), 2),
            "w_p50_m": round(float(df_mod["w_m"].median()), 1),
            "scour": scour_info,
            "visits": [
                {
                    "date": str(r["date"]),
                    "q_local_m3s": round(float(r["q_m3s"]), 1),
                    "q_ref_m3s": round(float(r["q_plot_m3s"]), 1),
                    "u_ms": round(float(r["u_ms"]), 4),
                    "a_m2": round(float(r["a_m2"]), 1),
                    "w_m": round(float(r["w_m"]), 1),
                    "h_m": round(float(r["h_m"]), 2),
                    "method": str(r["method"]),
                    "material": str(r["material"]),
                }
                for _, r in df_mod.iterrows()
            ],
        }
        site_payloads.append(rec_summary)
        print(
            f"   [{r_slug:14s} | {role:10s}] USGS-{sno} ({label:28s}): N={len(df_mod):3d} "
            f"| Q={rec_summary['q_min_max_m3s'][0]:6.0f}..{rec_summary['q_min_max_m3s'][1]:6.0f} m3/s "
            f"| U={rec_summary['u_p10_p50_p90_ms'][0]:.2f}..{rec_summary['u_p10_p50_p90_ms'][2]:.2f} m/s "
            f"| H={rec_summary['h_p50_m']:4.1f}m | dz_shift={scour_info.get('scour_shift_high_minus_low_m')}",
            flush=True,
        )

    print("\n3. Running repeat multi-epoch USACE eHydro survey differencing...", flush=True)
    ehydro_diffs = analyze_local_repeat_ehydro(q_br_daily, swot_bw=swot_bw)

    out_obj = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "sites": site_payloads,
        "ehydro_repeat_diffs": ehydro_diffs,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out_obj, indent=2), encoding="utf-8")
    print(f"\nSaved staged validation payload to {args.out_json}")


if __name__ == "__main__":
    main()
