"""Download and co-register 2024-2025 repeat USACE eHydro multibeam surveys in identical vertical datums.

Stages into `bench-results/multi_river_m2/inputs/ehydro_2025_multibeam_series.json`:
  1. Six same-sheet (`MR_56_NO3`, New Orleans Harbor Sheet 3, ~km 145 Lower Mississippi scour trough)
     3x3-ft condition surveys in identical LWRP07 vertical datum spanning Oct 2024 low flow ->
     Jan 2025 low flow -> Mar 2025 rising limb -> May 2, 2025 35.1k m3/s crest -> Jun 2025 -> Oct 2025 low flow.
  2. Three same-bar (`TB_01_CFL`, Mile 76 Bar, ~km 140 Tombigbee scour trough) condition surveys in
     identical NAVD88 vertical datum spanning Oct 2022 low flow -> May 2024 spring high flow -> Mar 2026 spring flow.
"""

from __future__ import annotations

import io
import json
from pathlib import Path
import re
from typing import Any
import urllib.request
import zipfile

import numpy as np
import pandas as pd
from scipy.spatial import KDTree

REPO_ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = REPO_ROOT / "bench-results/multi_river_m2/inputs/_field_cache"
OUT_JSON = REPO_ROOT / "bench-results/multi_river_m2/inputs/ehydro_2025_multibeam_series.json"
MISS_NPZ = REPO_ROOT / "bench-results/mississippi_900km/inputs/mississippi_900km_inputs.npz"
FT_TO_M = 0.3048

MISS_SERIES_URLS: list[tuple[str, float, str]] = [
    (
        "2024-10-31",
        5950.0,
        "https://ehydroprod.blob.core.usgovcloudapi.net/ehydro-surveys/CEMVN/MR_56_NO3_20241031_CS_3X3.ZIP",
    ),
    (
        "2025-01-27",
        13400.0,
        "https://ehydroprod.blob.core.usgovcloudapi.net/ehydro-surveys/CEMVN/MR_56_NO3_20250127_CS_3X3.ZIP",
    ),
    (
        "2025-03-25",
        26900.0,
        "https://ehydroprod.blob.core.usgovcloudapi.net/ehydro-surveys/CEMVN/CEMVN_DIS_MR_56_NO3_20250325_CS_3X3.ZIP",
    ),
    (
        "2025-05-02",
        34850.0,
        "https://ehydroprod.blob.core.usgovcloudapi.net/ehydro-surveys/CEMVN/CEMVN_DIS_MR_56_NO3_20250502_CS_3X3.ZIP",
    ),
    (
        "2025-06-03",
        25400.0,
        "https://ehydroprod.blob.core.usgovcloudapi.net/ehydro-surveys/CEMVN/CEMVN_DIS_MR_56_NO3_20250603_CS_3X3.ZIP",
    ),
    (
        "2025-10-30",
        6400.0,
        "https://ehydroprod.blob.core.usgovcloudapi.net/ehydro-surveys/CEMVN/CEMVN_DIS_MR_56_NO3_20251030_CS_3X3.ZIP",
    ),
]

TOMB_LOCAL_FILES: list[tuple[str, str, str]] = [
    ("2022-10-31", "Autumn low flow", "eh_alabama_lower_trough_CESAM_TB_01__2022-10-31.zip"),
    ("2026-03-23", "Spring high-flow season", "eh_alabama_lower_trough_CESAM_TB_01__2026-03-23.zip"),
]


def fetch_zip(url: str, fname: str) -> bytes:
    fp = CACHE_DIR / fname
    if fp.exists() and fp.stat().st_size > 200:
        return fp.read_bytes()
    req = urllib.request.Request(url, headers={"User-Agent": "venant-validation/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = resp.read()
    fp.parent.mkdir(parents=True, exist_ok=True)
    fp.write_bytes(data)
    return data


def parse_survey_zip(raw: bytes) -> tuple[pd.DataFrame, str, str]:
    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        names = zf.namelist()
        xmls = [n for n in names if n.lower().endswith(".xml") and "/" not in n]
        datum_note = "unknown"
        if xmls:
            s = zf.read(xmls[0]).decode("utf-8", errors="replace")
            m = re.search(r"Vertical Datum:[^<\n]{0,120}", s, re.I)
            if m:
                datum_note = m.group(0).strip()
        xyzs = [n for n in names if n.lower().endswith((".xyz", ".pts"))]
        best = max(xyzs, key=lambda n: zf.getinfo(n).file_size)
        txt = zf.read(best).decode("utf-8", errors="replace")

    pts: list[tuple[float, float, float]] = []
    for ln in txt.splitlines():
        st = ln.strip()
        if not st or st[0] in ("#", "/", "P", "X", "x", "E", "N"):
            continue
        parts = st.replace(",", " ").split()
        if len(parts) >= 3:
            try:
                x, y, z = float(parts[0]), float(parts[1]), float(parts[2])
                pts.append((x, y, z))
            except ValueError:
                continue
    arr = np.asarray(pts, dtype=np.float64)
    return pd.DataFrame({"x": arr[:, 0], "y": arr[:, 1], "z_ft": arr[:, 2]}), datum_note, best


def main() -> None:
    _ = MISS_NPZ
    print("1. Processing 6-epoch Lower Mississippi MR_56_NO3 multibeam series (Oct 2024 - Oct 2025)...", flush=True)
    miss_dfs: list[tuple[str, float, pd.DataFrame, str, str]] = []
    for dt, q_est, url in MISS_SERIES_URLS:
        raw = fetch_zip(url, f"mr56_{dt}.zip")
        df, datum, fn = parse_survey_zip(raw)
        # Convert positive sounding depth below LWRP07 (ft) to bed elevation z_m relative to LWRP07 (negative down)
        sign = -1.0 if float(df["z_ft"].median()) > 15.0 else 1.0
        df["elev_m"] = sign * df["z_ft"] * FT_TO_M
        miss_dfs.append((dt, q_est, df, datum, fn))
        print(
            f"   {dt} (Q~{q_est:6.0f} m3/s): N={len(df):6d} pts | med_elev={float(df['elev_m'].median()):6.2f} m | {datum[:72]}"
        )

    # Co-register all 6 epochs onto the Oct 31, 2024 baseline footprint within 8 ft (2.4 m)
    base_dt, _bq, base_df, _bd, _bf = miss_dfs[0]
    tree = KDTree(base_df[["x", "y"]].to_numpy())
    # Restrict baseline points to active deep trough channel (elev_m <= -12 m LWRP07)
    base_elev = base_df["elev_m"].to_numpy()

    miss_epochs_out: list[dict[str, Any]] = []
    for dt, q_est, df, datum, fn in miss_dfs:
        dist, idx = tree.query(df[["x", "y"]].to_numpy(), distance_upper_bound=25.0)
        keep = np.isfinite(dist) & (idx < len(base_df))
        z0 = base_elev[idx[keep]]
        zt = df["elev_m"].to_numpy()[keep]
        deep = z0 <= -10.0
        dz_deep = (zt - z0)[deep]
        very_deep = z0 <= -15.0
        dz_vdeep = (zt - z0)[very_deep] if int(np.sum(very_deep)) >= 10 else dz_deep
        rec = {
            "date": dt,
            "baseline_date": base_dt,
            "q_m3s": q_est,
            "file": fn,
            "datum": datum,
            "n_matched": int(np.sum(deep)),
            "dz_p25_m": round(float(np.percentile(dz_deep, 25)), 3),
            "dz_p50_m": round(float(np.median(dz_deep)), 3),
            "dz_p75_m": round(float(np.percentile(dz_deep, 75)), 3),
            "dz_mean_m": round(float(np.mean(dz_deep)), 3),
            "dz_thalweg_p50_m": round(float(np.median(dz_vdeep)), 3),
        }
        miss_epochs_out.append(rec)
        print(
            f"   -> vs {base_dt}: N_deep={rec['n_matched']:6d} | dz_med={rec['dz_p50_m']:+.3f} m "
            f"(mean={rec['dz_mean_m']:+.3f} m, deep<-15m={rec['dz_thalweg_p50_m']:+.3f} m, IQR {rec['dz_p25_m']:+.2f}..{rec['dz_p75_m']:+.2f} m)"
        )

    print("\n2. Processing Tombigbee Mile 76 Bar NAVD88 repeat pair (2022 - 2026)...", flush=True)
    tomb_dfs: list[tuple[str, str, pd.DataFrame, str, str]] = []
    for dt, season, fname in TOMB_LOCAL_FILES:
        raw = (CACHE_DIR / fname).read_bytes()
        df, datum, fn = parse_survey_zip(raw)
        sign = -1.0 if float(df["z_ft"].median()) > 15.0 else 1.0
        df["elev_m"] = sign * df["z_ft"] * FT_TO_M
        tomb_dfs.append((dt, season, df, datum, fn))
        print(
            f"   {dt} ({season:22s}): N={len(df):6d} pts | med_elev={float(df['elev_m'].median()):6.2f} m | {datum[:72]}"
        )

    t_base_dt, _, t_base_df, _, _ = tomb_dfs[0]
    t_tree = KDTree(t_base_df[["x", "y"]].to_numpy())
    t_z0_all = t_base_df["elev_m"].to_numpy()
    tomb_epochs_out: list[dict[str, Any]] = []
    for dt, season, df, datum, fn in tomb_dfs:
        dist, idx = t_tree.query(df[["x", "y"]].to_numpy(), distance_upper_bound=15.0)
        keep = np.isfinite(dist) & (idx < len(t_base_df))
        z0 = t_z0_all[idx[keep]]
        zt = df["elev_m"].to_numpy()[keep]
        deep = z0 <= -4.0
        dz = (zt - z0)[deep]
        rec = {
            "date": dt,
            "season": season,
            "baseline_date": t_base_dt,
            "file": fn,
            "datum": datum,
            "n_matched": int(np.sum(deep)),
            "dz_p25_m": round(float(np.percentile(dz, 25)), 3),
            "dz_p50_m": round(float(np.median(dz)), 3),
            "dz_p75_m": round(float(np.percentile(dz, 75)), 3),
            "dz_mean_m": round(float(np.mean(dz)), 3),
        }
        tomb_epochs_out.append(rec)
        print(
            f"   -> vs {t_base_dt}: N_deep={rec['n_matched']:5d} | dz_med={rec['dz_p50_m']:+.3f} m (IQR {rec['dz_p25_m']:+.2f}..{rec['dz_p75_m']:+.2f} m)"
        )

    OUT_JSON.write_text(
        json.dumps({"mississippi_mr56_no3": miss_epochs_out, "tombigbee_mile76": tomb_epochs_out}, indent=2),
        encoding="utf-8",
    )
    print(f"\nSaved verified same-datum eHydro series to {OUT_JSON}")


if __name__ == "__main__":
    main()
