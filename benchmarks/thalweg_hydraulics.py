"""SWOT-free physical river geometry, geodetic datum, and hydraulic profile tools ported from `thalweg`.

Provides reusable, cache-backed hydrography and hydraulic parameterization primitives for 1D
Saint-Venant floodwave benchmarks without any SWOT/SWORD priors or burned-in `HydroDEM` attributes:
  1. Explicit ban guard against burned-in `NHDPlus` `HydroDEM` attributes (`maxelevsmo`, `minelevsmo`).
  2. Pure-NumPy WGS84 metric projection and 2D `USGS 3DHP` (`MapServer/60`) / `NHDArea` `River`
     polygon orthogonal Jordan-curve ray-casting widths (subtracting mid-channel islands).
  3. Subaerial off-channel `USGS 3DEP` 1-m LiDAR dry-bank/levee rim sampling (`|n| >= 2.2 * B_0`)
     for compound floodplain dead-storage activation depth `H_s` and flaring `m_s`.
  4. Along-river `NOAA VDatum` geopotential datum conversion (`NGVD29 -> NAVD88 -> EGM2008(s)`)
     preserving spatially varying coastal backwater datum tilt.
  5. Convex quadratic programming (`solve_monotone_network_profile_qp`) enforcing downslope
     monotonicity across arbitrary river networks anchored strictly to boundary gauge tie-points.
  6. Wave-celerity travel-time lagging and two-regime convex hinge off-take routing, plus compound
     channel-conveyance / floodplain-storage transect decomposition.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pyproj
import pyproj.network
import requests
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import least_squares, minimize

import venant

WGS84_A_M: float = 6_378_137.0
WGS84_E2: float = 0.0066943799901413165

USGS_3DHP_WATERBODY_URL: str = "https://hydro.nationalmap.gov/arcgis/rest/services/3DHP_all/MapServer/60/query"
USGS_NHDPLUS_HR_AREA_URL: str = "https://hydro.nationalmap.gov/arcgis/rest/services/NHDPlus_HR/MapServer/8/query"
USGS_PYGEOAPI_NHDAREA_URL: str = "https://api.water.usgs.gov/fabric/pygeoapi/collections/nhdarea/items"
USGS_3DEP_EPQS_URL: str = "https://epqs.nationalmap.gov/v1/json"
NOAA_VDATUM_API_URL: str = "https://vdatum.noaa.gov/vdatumweb/api/convert"

HYDRODEM_BANNED_KEYS: frozenset[str] = frozenset({"maxelevsmo", "minelevsmo", "maxelevraw", "minelevraw"})


def strip_banned_hydrodem_fields(props: Mapping[str, Any]) -> dict[str, Any]:
    """Return a copy of flowline attributes with burned-in `HydroDEM` elevation fields stripped."""
    return {k: v for k, v in props.items() if k.lower() not in HYDRODEM_BANNED_KEYS}


def assert_no_hydrodem_priors(records: Iterable[Mapping[str, Any]]) -> None:
    """Fail fast if any sanitized hydrography record retains burned-in `HydroDEM` elevation keys."""
    for idx, rec in enumerate(records):
        leaked = sorted(k for k in rec if k.lower() in HYDRODEM_BANNED_KEYS)
        if leaked:
            raise ValueError(
                f"Burned-in HydroDEM keys {leaked} present in record {idx}; "
                "strip HydroDEM fields and anchor profiles to real water-surface datums instead."
            )


def wgs84_radii_m(lat_deg: float) -> tuple[float, float]:
    """Return `(M_meridional_m_per_rad, N_prime_vertical_m_per_rad)` on WGS84 at `lat_deg`."""
    sin_p = float(np.sin(np.radians(lat_deg)))
    denom = float(np.sqrt(1.0 - WGS84_E2 * sin_p * sin_p))
    m_rad = WGS84_A_M * (1.0 - WGS84_E2) / (denom**3)
    n_rad = WGS84_A_M / denom
    return float(m_rad), float(n_rad)


def latlon_to_local_xy_m(
    lat_deg: np.ndarray,
    lon_deg: np.ndarray,
    lat0_deg: float,
    lon0_deg: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Project WGS84 `(lat_deg, lon_deg)` to local `(x_east_m, y_north_m)` around `(lat0, lon0)`."""
    m_rad, n_rad = wgs84_radii_m(lat0_deg)
    cos_p0 = float(np.cos(np.radians(lat0_deg)))
    x_east = np.radians(np.asarray(lon_deg, dtype=np.float64) - lon0_deg) * n_rad * cos_p0
    y_north = np.radians(np.asarray(lat_deg, dtype=np.float64) - lat0_deg) * m_rad
    return x_east, y_north


def local_xy_m_to_latlon(
    x_east_m: np.ndarray,
    y_north_m: np.ndarray,
    lat0_deg: float,
    lon0_deg: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Invert local `(x_east_m, y_north_m)` back to WGS84 `(lat_deg, lon_deg)`."""
    m_rad, n_rad = wgs84_radii_m(lat0_deg)
    cos_p0 = max(1e-8, float(np.cos(np.radians(lat0_deg))))
    lat = lat0_deg + np.degrees(np.asarray(y_north_m, dtype=np.float64) / m_rad)
    lon = lon0_deg + np.degrees(np.asarray(x_east_m, dtype=np.float64) / (n_rad * cos_p0))
    return lat, lon


def extract_rings_lonlat(geom_obj: Any) -> list[list[tuple[float, float]]]:
    """Extract closed `[(lon, lat), ...]` rings from Esri JSON or GeoJSON `(Multi)Polygon`."""
    if geom_obj is None:
        return []
    if isinstance(geom_obj, str):
        geom_obj = json.loads(geom_obj)
    if isinstance(geom_obj, dict):
        if "rings" in geom_obj:
            return [[(float(pt[0]), float(pt[1])) for pt in ring] for ring in geom_obj["rings"] if len(ring) >= 4]
        gtype = geom_obj.get("type")
        coords = geom_obj.get("coordinates", [])
        if gtype == "Polygon":
            return [[(float(pt[0]), float(pt[1])) for pt in ring] for ring in coords if len(ring) >= 4]
        if gtype == "MultiPolygon":
            return [[(float(pt[0]), float(pt[1])) for pt in ring] for poly in coords for ring in poly if len(ring) >= 4]
    return []


def _fetch_pygeoapi_river_polygons(
    bbox: tuple[float, float, float, float],
    *,
    min_area_sqkm: float = 0.05,
    timeout_s: float = 25.0,
) -> list[dict[str, Any]]:
    west, south, east, north = bbox
    kept: list[dict[str, Any]] = []
    offset = 0
    limit = 200
    while offset < 2_000:
        resp = requests.get(
            USGS_PYGEOAPI_NHDAREA_URL,
            params={
                "bbox": f"{west},{south},{east},{north}",
                "ftype": "StreamRiver",
                "f": "json",
                "limit": str(limit),
                "offset": str(offset),
            },
            timeout=timeout_s,
        )
        resp.raise_for_status()
        payload = resp.json()
        batch = payload.get("features", [])
        for feat in batch:
            props = feat.get("properties") or {}
            area_val = float(props.get("areasqkm") or 0.0)
            if area_val >= float(min_area_sqkm):
                kept.append(feat)
        matched = int(payload.get("numberMatched") or 0)
        offset += len(batch)
        if len(batch) < limit or (matched > 0 and offset >= matched):
            break
    return kept


def fetch_river_channel_polygons(
    bbox: tuple[float, float, float, float],
    *,
    source: Literal["usgs_3dhp", "nhdplus_hr"] = "usgs_3dhp",
    min_area_sqkm: float = 0.05,
    max_allowable_offset_deg: float = 0.00004,
    cache_json_path: Path | None = None,
    timeout_s: float = 25.0,
) -> list[list[tuple[float, float]]]:
    """Fetch 2D bank-to-bank `River` / `StreamRiver` polygon rings from USGS `3DHP` Layer `[60]`
    (`featuretype = 1`) or `NHDPlus HR` Layer `[8] NHDArea` (`ftype = 460`), with failover to
    USGS OGC `pygeoapi` `nhdarea` and local JSON disk caching.
    """
    if cache_json_path is not None and cache_json_path.is_file():
        saved = json.loads(cache_json_path.read_text(encoding="utf-8"))
        raw_features = saved["features"] if isinstance(saved, dict) and "features" in saved else saved
    else:
        west, south, east, north = bbox
        if source == "usgs_3dhp":
            qurl = USGS_3DHP_WATERBODY_URL
            where_sql = f"featuretype = 1 AND areasqkm >= {float(min_area_sqkm)}"
            out_fields = "id3dhp,areasqkm,featuretype"
        else:
            qurl = USGS_NHDPLUS_HR_AREA_URL
            where_sql = f"ftype = 460 AND areasqkm >= {float(min_area_sqkm)}"
            out_fields = "permanent_identifier,areasqkm,ftype"

        raw_features = []
        try:
            offset = 0
            page_size = 500
            while True:
                resp = requests.get(
                    qurl,
                    params={
                        "where": where_sql,
                        "geometry": f"{west},{south},{east},{north}",
                        "geometryType": "esriGeometryEnvelope",
                        "inSR": "4326",
                        "outSR": "4326",
                        "spatialRel": "esriSpatialRelIntersects",
                        "outFields": out_fields,
                        "returnGeometry": "true",
                        "maxAllowableOffset": f"{float(max_allowable_offset_deg):.6f}",
                        "resultOffset": str(offset),
                        "resultRecordCount": str(page_size),
                        "f": "json",
                    },
                    timeout=timeout_s,
                )
                resp.raise_for_status()
                payload = resp.json()
                if "error" in payload:
                    raise RuntimeError(f"USGS 2D river polygon query error: {payload['error']}")
                batch = payload.get("features", [])
                raw_features.extend(batch)
                if not payload.get("exceededTransferLimit") or not batch:
                    break
                offset += len(batch)
            if not raw_features and source == "usgs_3dhp":
                raw_features = _fetch_pygeoapi_river_polygons(bbox, min_area_sqkm=min_area_sqkm, timeout_s=timeout_s)
        except (requests.RequestException, RuntimeError):
            raw_features = _fetch_pygeoapi_river_polygons(bbox, min_area_sqkm=min_area_sqkm, timeout_s=timeout_s)

        if cache_json_path is not None:
            cache_json_path.parent.mkdir(parents=True, exist_ok=True)
            cache_json_path.write_text(json.dumps(raw_features), encoding="utf-8")

    rings: list[list[tuple[float, float]]] = []
    for feat in raw_features:
        rings.extend(extract_rings_lonlat(feat.get("geometry")))
    return rings


def _pack_planar_ring_segments(
    polygon_rings_lonlat: Sequence[Sequence[tuple[float, float]]],
    lat0_deg: float,
    lon0_deg: float,
) -> tuple[np.ndarray, np.ndarray]:
    p0_list: list[np.ndarray] = []
    p1_list: list[np.ndarray] = []
    for ring in polygon_rings_lonlat:
        if len(ring) < 4:
            continue
        rlons = np.array([pt[0] for pt in ring], dtype=np.float64)
        rlats = np.array([pt[1] for pt in ring], dtype=np.float64)
        rx, ry = latlon_to_local_xy_m(rlats, rlons, lat0_deg, lon0_deg)
        if abs(float(rx[0] - rx[-1])) > 1e-3 or abs(float(ry[0] - ry[-1])) > 1e-3:
            rx = np.append(rx, rx[0])
            ry = np.append(ry, ry[0])
        pts = np.column_stack([rx, ry])
        seg_len = np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1]))
        keep = seg_len > 1e-4
        if np.any(keep):
            p0_list.append(pts[:-1][keep])
            p1_list.append(pts[1:][keep])
    if not p0_list:
        return np.empty((0, 2), dtype=np.float64), np.empty((0, 2), dtype=np.float64)
    return np.vstack(p0_list), np.vstack(p1_list)


def raycast_polygon_channel_widths(
    sample_lat_deg: np.ndarray,
    sample_lon_deg: np.ndarray,
    tangent_dx_m: np.ndarray,
    tangent_dy_m: np.ndarray,
    polygon_rings_lonlat: Sequence[Sequence[tuple[float, float]]],
    *,
    max_ray_halfwidth_m: float = 4_000.0,
    max_centerline_offset_m: float = 250.0,
    max_island_gap_m: float = 260.0,
) -> np.ndarray:
    """Measure active bank-to-bank wet channel width [m] at `(sample_lat_deg, sample_lon_deg)` by
    orthogonal Jordan-curve even-odd parity ray-casting against 2D `3DHP` / `NHDArea` polygon rings.

    Interior island hole rings automatically subtract dry island widths while split active threads
    within `max_island_gap_m` are summed and disconnected adjacent bends are rejected.
    """
    lats = np.asarray(sample_lat_deg, dtype=np.float64)
    lons = np.asarray(sample_lon_deg, dtype=np.float64)
    tdx = np.asarray(tangent_dx_m, dtype=np.float64)
    tdy = np.asarray(tangent_dy_m, dtype=np.float64)
    m = lats.size
    widths = np.full(m, np.nan, dtype=np.float64)
    if m == 0 or not polygon_rings_lonlat:
        return widths

    lat0 = float(np.median(lats))
    lon0 = float(np.median(lons))
    sx, sy = latlon_to_local_xy_m(lats, lons, lat0, lon0)
    p0, p1 = _pack_planar_ring_segments(polygon_rings_lonlat, lat0, lon0)
    if p0.shape[0] == 0:
        return widths

    seg_xmin = np.minimum(p0[:, 0], p1[:, 0])
    seg_xmax = np.maximum(p0[:, 0], p1[:, 0])
    seg_ymin = np.minimum(p0[:, 1], p1[:, 1])
    seg_ymax = np.maximum(p0[:, 1], p1[:, 1])
    r_box = float(max_ray_halfwidth_m)

    for k in range(m):
        cx, cy = float(sx[k]), float(sy[k])
        tx, ty = float(tdx[k]), float(tdy[k])
        tnorm = float(np.hypot(tx, ty))
        if tnorm < 1e-8:
            continue
        tx /= tnorm
        ty /= tnorm
        nx_u, ny_u = -ty, tx

        cand = np.flatnonzero(
            (seg_xmax >= cx - r_box) & (seg_xmin <= cx + r_box) & (seg_ymax >= cy - r_box) & (seg_ymin <= cy + r_box)
        )
        if cand.size < 2:
            continue

        dx0 = p0[cand, 0] - cx
        dy0 = p0[cand, 1] - cy
        dx1 = p1[cand, 0] - cx
        dy1 = p1[cand, 1] - cy

        tau0 = dx0 * tx + dy0 * ty
        tau1 = dx1 * tx + dy1 * ty
        cross = ((tau0 <= 0.0) & (tau1 > 0.0)) | ((tau1 <= 0.0) & (tau0 > 0.0))
        if int(np.count_nonzero(cross)) < 2:
            continue

        c_idx = cand[cross]
        t0 = tau0[cross]
        t1 = tau1[cross]
        u0 = (p0[c_idx, 0] - cx) * nx_u + (p0[c_idx, 1] - cy) * ny_u
        u1 = (p1[c_idx, 0] - cx) * nx_u + (p1[c_idx, 1] - cy) * ny_u
        frac = (-t0) / (t1 - t0)
        u_hits = np.sort(u0 + frac * (u1 - u0))

        n_pairs = u_hits.size // 2
        if n_pairs == 0:
            continue
        iv_lo = u_hits[: 2 * n_pairs : 2]
        iv_hi = u_hits[1 : 2 * n_pairs : 2]
        valid_iv = (iv_hi > iv_lo + 2.0) & (iv_lo >= -r_box) & (iv_hi <= r_box)
        iv_lo = iv_lo[valid_iv]
        iv_hi = iv_hi[valid_iv]
        if iv_lo.size == 0:
            continue

        dist_to_zero = np.where((iv_lo <= 0.0) & (iv_hi >= 0.0), 0.0, np.minimum(np.abs(iv_lo), np.abs(iv_hi)))
        best_j = int(np.argmin(dist_to_zero))
        if float(dist_to_zero[best_j]) > float(max_centerline_offset_m):
            continue

        w_sum = float(iv_hi[best_j] - iv_lo[best_j])
        cur_lo = float(iv_lo[best_j])
        for j in range(best_j - 1, -1, -1):
            if cur_lo - float(iv_hi[j]) <= float(max_island_gap_m):
                w_sum += float(iv_hi[j] - iv_lo[j])
                cur_lo = float(iv_lo[j])
            else:
                break
        cur_hi = float(iv_hi[best_j])
        for j in range(best_j + 1, iv_lo.size):
            if float(iv_lo[j]) - cur_hi <= float(max_island_gap_m):
                w_sum += float(iv_hi[j] - iv_lo[j])
                cur_hi = float(iv_hi[j])
            else:
                break
        widths[k] = w_sum

    return widths


def measure_reach_polygon_width(
    coords_lonlat: Sequence[tuple[float, float]],
    polygon_rings_lonlat: Sequence[Sequence[tuple[float, float]]],
    *,
    n_samples: int = 15,
    max_ray_halfwidth_m: float = 2_500.0,
    max_centerline_offset_m: float = 220.0,
    max_island_gap_m: float = 220.0,
) -> float:
    """Measure median bank-to-bank active channel width [m] along a flowline `(lon, lat)` polyline."""
    if len(coords_lonlat) < 2 or not polygon_rings_lonlat:
        return float("nan")
    lons = np.array([pt[0] for pt in coords_lonlat], dtype=np.float64)
    lats = np.array([pt[1] for pt in coords_lonlat], dtype=np.float64)
    lat0, lon0 = float(np.median(lats)), float(np.median(lons))
    xs, ys = latlon_to_local_xy_m(lats, lons, lat0, lon0)
    ds = np.hypot(np.diff(xs), np.diff(ys))
    s_cum = np.r_[0.0, np.cumsum(ds)]
    tot_len = float(s_cum[-1])
    if tot_len < 10.0:
        return float("nan")

    s_q = np.linspace(0.08 * tot_len, 0.92 * tot_len, max(3, int(n_samples)))
    xq = np.interp(s_q, s_cum, xs)
    yq = np.interp(s_q, s_cum, ys)
    xa = np.interp(np.maximum(0.0, s_q - 40.0), s_cum, xs)
    ya = np.interp(np.maximum(0.0, s_q - 40.0), s_cum, ys)
    xb = np.interp(np.minimum(tot_len, s_q + 40.0), s_cum, xs)
    yb = np.interp(np.minimum(tot_len, s_q + 40.0), s_cum, ys)
    q_lat, q_lon = local_xy_m_to_latlon(xq, yq, lat0, lon0)
    ws = raycast_polygon_channel_widths(
        q_lat,
        q_lon,
        xb - xa,
        yb - ya,
        polygon_rings_lonlat,
        max_ray_halfwidth_m=max_ray_halfwidth_m,
        max_centerline_offset_m=max_centerline_offset_m,
        max_island_gap_m=max_island_gap_m,
    )
    valid = ws[np.isfinite(ws) & (ws > 5.0)]
    return float(np.median(valid)) if valid.size > 0 else float("nan")


def points_in_river_polygons(
    lat_deg: np.ndarray,
    lon_deg: np.ndarray,
    polygon_rings_lonlat: Sequence[Sequence[tuple[float, float]]],
) -> np.ndarray:
    """Pure-NumPy half-open Jordan-curve even-odd parity containment (holes subtract automatically)."""
    lats = np.asarray(lat_deg, dtype=np.float64)
    lons = np.asarray(lon_deg, dtype=np.float64)
    inside = np.zeros(lats.shape, dtype=bool)
    if lats.size == 0 or not polygon_rings_lonlat:
        return inside
    flat_lat = lats.ravel()
    flat_lon = lons.ravel()
    flat_in = np.zeros(flat_lat.size, dtype=bool)
    lat_min, lat_max = float(np.min(flat_lat)), float(np.max(flat_lat))
    lon_min = float(np.min(flat_lon))

    for ring in polygon_rings_lonlat:
        if len(ring) < 4:
            continue
        rlon = np.array([pt[0] for pt in ring], dtype=np.float64)
        rlat = np.array([pt[1] for pt in ring], dtype=np.float64)
        if float(np.max(rlat)) < lat_min or float(np.min(rlat)) > lat_max:
            continue
        if float(np.max(rlon)) < lon_min:
            continue
        if abs(float(rlon[0] - rlon[-1])) > 1e-12 or abs(float(rlat[0] - rlat[-1])) > 1e-12:
            rlon = np.append(rlon, rlon[0])
            rlat = np.append(rlat, rlat[0])
        for j in range(rlon.size - 1):
            y0, x0 = float(rlat[j]), float(rlon[j])
            y1, x1 = float(rlat[j + 1]), float(rlon[j + 1])
            if max(y0, y1) < lat_min or min(y0, y1) > lat_max or max(x0, x1) < lon_min:
                continue
            cond = (y0 > flat_lat) != (y1 > flat_lat)
            if np.any(cond):
                x_int = x0 + (flat_lat[cond] - y0) * (x1 - x0) / (y1 - y0)
                flat_in[cond] ^= flat_lon[cond] < x_int
    return flat_in.reshape(lats.shape)


def measure_polygon_open_water_area_m2(
    bbox_lonlat: tuple[float, float, float, float],
    polygon_rings_lonlat: Sequence[Sequence[tuple[float, float]]],
    *,
    grid_spacing_m: float = 50.0,
) -> float:
    """Integrate net open-water 2D polygon area [m^2] inside `bbox_lonlat` via Jordan parity grid."""
    west, south, east, north = bbox_lonlat
    lat0 = 0.5 * (south + north)
    lon0 = 0.5 * (west + east)
    x_corners, y_corners = latlon_to_local_xy_m(
        np.array([south, north], dtype=np.float64),
        np.array([west, east], dtype=np.float64),
        lat0,
        lon0,
    )
    nx = max(4, int(np.ceil((x_corners[1] - x_corners[0]) / grid_spacing_m)))
    ny = max(4, int(np.ceil((y_corners[1] - y_corners[0]) / grid_spacing_m)))
    dx = float(x_corners[1] - x_corners[0]) / nx
    dy = float(y_corners[1] - y_corners[0]) / ny
    xs = x_corners[0] + (np.arange(nx, dtype=np.float64) + 0.5) * dx
    ys = y_corners[0] + (np.arange(ny, dtype=np.float64) + 0.5) * dy
    gx, gy = np.meshgrid(xs, ys)
    glat, glon = local_xy_m_to_latlon(gx, gy, lat0, lon0)
    mask = points_in_river_polygons(glat, glon, polygon_rings_lonlat)
    return float(np.count_nonzero(mask)) * dx * dy


def fetch_3dep_subaerial_bank_rim_navd88(
    sample_lat_deg: np.ndarray,
    sample_lon_deg: np.ndarray,
    tangent_dx_m: np.ndarray,
    tangent_dy_m: np.ndarray,
    width_m: np.ndarray,
    *,
    bank_offset_mult: float = 2.2,
    min_offset_m: float = 140.0,
    cache_json_path: Path | None = None,
    timeout_s: float = 20.0,
) -> np.ndarray:
    """Sample USGS `3DEP` LiDAR strictly OUTSIDE the active channel (`n = ±2.2 * B_0`) to obtain
    subaerial dry-bank/levee rim elevations [m NAVD88] without touching hydro-flattened water pixels.
    """
    lats = np.asarray(sample_lat_deg, dtype=np.float64)
    lons = np.asarray(sample_lon_deg, dtype=np.float64)
    tdx = np.asarray(tangent_dx_m, dtype=np.float64)
    tdy = np.asarray(tangent_dy_m, dtype=np.float64)
    widths = np.asarray(width_m, dtype=np.float64)
    m = lats.size
    if m == 0:
        return np.empty(0, dtype=np.float64)

    if cache_json_path is not None and cache_json_path.is_file():
        cached = json.loads(cache_json_path.read_text(encoding="utf-8"))
        arr = np.asarray(cached["bank_rim_navd88_m"], dtype=np.float64)
        if arr.size == m:
            return arr

    lat0, lon0 = float(np.median(lats)), float(np.median(lons))
    sx, sy = latlon_to_local_xy_m(lats, lons, lat0, lon0)
    norm = np.maximum(np.hypot(tdx, tdy), 1e-8)
    nx = -tdy / norm
    ny = tdx / norm

    query_pts: list[tuple[int, str, float, float]] = []
    for i in range(m):
        off_m = max(float(min_offset_m), float(bank_offset_mult) * float(widths[i]))
        for side, sgn in (("left", 1.0), ("right", -1.0)):
            px = np.array([sx[i] + sgn * off_m * nx[i]], dtype=np.float64)
            py = np.array([sy[i] + sgn * off_m * ny[i]], dtype=np.float64)
            plat, plon = local_xy_m_to_latlon(px, py, lat0, lon0)
            query_pts.append((i, side, float(plat[0]), float(plon[0])))

    def _query_one(item: tuple[int, str, float, float]) -> tuple[int, str, float]:
        idx_i, side_s, la, lo = item
        try:
            r = requests.get(
                USGS_3DEP_EPQS_URL,
                params={"x": f"{lo:.6f}", "y": f"{la:.6f}", "wkid": "4326", "units": "Meters"},
                timeout=timeout_s,
            )
            r.raise_for_status()
            val = float(r.json().get("value", "nan"))
            if not np.isfinite(val) or val < -30.0 or val > 4_000.0:
                return idx_i, side_s, float("nan")
            return idx_i, side_s, val
        except (requests.RequestException, ValueError, TypeError):
            return idx_i, side_s, float("nan")

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(_query_one, query_pts))

    by_idx: dict[int, list[float]] = {}
    for idx_i, _, z_val in results:
        if np.isfinite(z_val):
            by_idx.setdefault(idx_i, []).append(z_val)

    # Use the lower of the two subaerial banks where both are dry land (when floodwaters first spill
    # overbank onto the adjacent terrace/floodplain), falling back to whichever bank returned valid 3DEP.
    rim = np.array(
        [float(np.min(by_idx[i])) if i in by_idx and by_idx[i] else float("nan") for i in range(m)],
        dtype=np.float64,
    )
    if cache_json_path is not None:
        cache_json_path.parent.mkdir(parents=True, exist_ok=True)
        cache_json_path.write_text(
            json.dumps(
                {
                    "lat_deg": lats.tolist(),
                    "lon_deg": lons.tolist(),
                    "bank_rim_navd88_m": [None if not np.isfinite(v) else float(v) for v in rim],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    return rim


def _proj_navd88_to_egm2008_m(lat_deg: float, lon_deg: float) -> float:
    """Exact PROJ `NAD83(2011)/NAVD88 (GEOID18)` -> `ITRF2014/EGM2008` shift [m]."""
    pyproj.network.set_network_enabled(True)
    t_ell = pyproj.Transformer.from_crs("EPSG:6349", "EPSG:7912", always_xy=True)
    t_egm = pyproj.Transformer.from_crs("EPSG:4979", "EPSG:4326+3855", always_xy=True)
    x1, y1, h_ell = t_ell.transform(float(lon_deg), float(lat_deg), 0.0)
    if abs(float(h_ell)) < 1e-3:
        raise RuntimeError("PROJ GEOID18 grid unavailable for NAVD88->EGM2008 fallback")
    _, _, z_egm = t_egm.transform(x1, y1, h_ell)
    return float(z_egm)


def query_noaa_vdatum_shift_m(
    lat_deg: float,
    lon_deg: float,
    *,
    src_datum: Literal["NGVD29", "NAVD88"] = "NAVD88",
    dst_datum: Literal["NAVD88", "EGM2008"] = "EGM2008",
    timeout_s: float = 25.0,
) -> float:
    """Query `NOAA VDatum` (with coastal sub-region + exact PROJ `GEOID18/EGM2008` fallback)
    for `dst_datum - src_datum` [m] at `(lat_deg, lon_deg)`.
    """
    if src_datum == dst_datum:
        return 0.0
    regions = ("contiguous", "cencal", "westcoast", "lagulf", "chesapeak_delaware")
    last_err = ""
    for reg in regions:
        params: dict[str, str] = {
            "region": reg,
            "s_x": f"{float(lon_deg):.6f}",
            "s_y": f"{float(lat_deg):.6f}",
            "s_z": "0.0",
            "s_h_frame": "NAD27" if src_datum == "NGVD29" else "NAD83_2011",
            "s_v_frame": src_datum,
        }
        if src_datum == "NAVD88":
            params["s_v_geoid"] = "geoid18"
        if dst_datum == "EGM2008":
            params["t_h_frame"] = "WGS84_G1674"
            params["t_v_frame"] = "EGM2008"
            params["t_v_geoid"] = "egm2008"
        else:
            params["t_h_frame"] = "NAD83_2011"
            params["t_v_frame"] = "NAVD88"
            params["t_v_geoid"] = "geoid18"
        try:
            resp = requests.get(NOAA_VDATUM_API_URL, params=params, timeout=timeout_s)
            resp.raise_for_status()
            payload = resp.json()
            if not payload.get("errorCode"):
                return float(payload["t_z"])
            last_err = f"NOAA VDatum error {payload.get('errorCode')}: {payload.get('message')}"
        except requests.RequestException as exc:
            last_err = str(exc)

    if src_datum == "NAVD88" and dst_datum == "EGM2008":
        return _proj_navd88_to_egm2008_m(lat_deg, lon_deg)
    raise RuntimeError(last_err)


def build_vdatum_shifts_cached(
    points_lonlat: Mapping[str, tuple[float, float]],
    *,
    src_datum: Literal["NGVD29", "NAVD88"],
    dst_datum: Literal["NAVD88", "EGM2008"],
    cache_json_path: Path,
) -> dict[str, float]:
    """Query and cache `NOAA VDatum` `dst_datum - src_datum` [m] across named `(lon, lat)` points."""
    saved: dict[str, float] = {}
    if cache_json_path.is_file():
        saved = {str(k): float(v) for k, v in json.loads(cache_json_path.read_text(encoding="utf-8")).items()}
    missing = [k for k in points_lonlat if k not in saved]
    if missing:
        for k in missing:
            lon, lat = points_lonlat[k]
            saved[k] = query_noaa_vdatum_shift_m(lat, lon, src_datum=src_datum, dst_datum=dst_datum)
        cache_json_path.parent.mkdir(parents=True, exist_ok=True)
        cache_json_path.write_text(json.dumps(saved, indent=2), encoding="utf-8")
    return {k: saved[k] for k in points_lonlat}


def solve_monotone_network_profile_qp(
    nodes: Sequence[int],
    u_edges: Sequence[int],
    v_edges: Sequence[int],
    length_m: Sequence[float],
    target_slope: Sequence[float],
    min_drop_m: Sequence[float],
    pinned_wse_m: Mapping[int, tuple[float, float]],
    *,
    slope_weight: float = 1.0,
    curvature_weight: float = 4.0,
) -> dict[int, float]:
    """Solve convex monotone hydraulic profile QP across a directed river network (`u_e -> v_e`).

    Minimizes weighted boundary tie-point residuals + edge slope-prior deviations + serial
    second-difference curvature across degree-2 interior nodes, subject to strict downslope
    monotonicity `z[u_e] - z[v_e] >= min_drop_m[e]` on every directed edge `e` (zero `HydroDEM`).
    """
    node_list = list(nodes)
    idx_map = {n: i for i, n in enumerate(node_list)}
    n_v = len(node_list)
    n_e = len(u_edges)
    if n_v == 0:
        return {}

    h_mat = np.eye(n_v, dtype=np.float64) * 1e-7
    f_rhs = np.zeros(n_v, dtype=np.float64)

    for node_id, (wse_val, sigma_m) in pinned_wse_m.items():
        if node_id in idx_map:
            idx = idx_map[node_id]
            w_pin = 1.0 / max(float(sigma_m) ** 2, 1e-6)
            h_mat[idx, idx] += w_pin
            f_rhs[idx] += w_pin * float(wse_val)

    u_idx = np.array([idx_map[int(u)] for u in u_edges], dtype=np.int64)
    v_idx = np.array([idx_map[int(v)] for v in v_edges], dtype=np.int64)
    lens = np.maximum(np.asarray(length_m, dtype=np.float64), 10.0)
    l_med = float(np.median(lens)) if n_e > 0 else 1_000.0
    slopes = np.maximum(np.asarray(target_slope, dtype=np.float64), 0.0)
    delta_min = np.maximum(np.asarray(min_drop_m, dtype=np.float64), 0.0)

    # First-difference slope prior: sum_e w_e * ((z[u] - z[v]) - s_e * L_e)^2
    in_edges: dict[int, list[int]] = {i: [] for i in range(n_v)}
    out_edges: dict[int, list[int]] = {i: [] for i in range(n_v)}
    for e in range(n_e):
        iu, iv = int(u_idx[e]), int(v_idx[e])
        out_edges[iu].append(e)
        in_edges[iv].append(e)
        dz_target = float(slopes[e] * lens[e])
        w_e = float(slope_weight) * (l_med / float(lens[e]))
        h_mat[iu, iu] += w_e
        h_mat[iv, iv] += w_e
        h_mat[iu, iv] -= w_e
        h_mat[iv, iu] -= w_e
        f_rhs[iu] += w_e * dz_target
        f_rhs[iv] -= w_e * dz_target

    # Second-difference curvature smoothness across serial degree-2 nodes (`e_in: u -> m`, `e_out: m -> w`)
    for mid in range(n_v):
        if len(in_edges[mid]) == 1 and len(out_edges[mid]) == 1:
            e_in = in_edges[mid][0]
            e_out = out_edges[mid][0]
            iu = int(u_idx[e_in])
            iw = int(v_idx[e_out])
            if iu == iw:
                continue
            h0 = float(lens[e_in])
            h1 = float(lens[e_out])
            c0 = 2.0 * (l_med**2) / (h0 * (h0 + h1))
            c2 = 2.0 * (l_med**2) / (h1 * (h0 + h1))
            c1 = -(c0 + c2)
            inds = (iu, mid, iw)
            coefs = (c0, c1, c2)
            for a_i, ca in zip(inds, coefs):
                for b_i, cb_v in zip(inds, coefs):
                    h_mat[a_i, b_i] += float(curvature_weight) * ca * cb_v

    c_fac = cho_factor(h_mat, lower=False)
    z_unc = cho_solve(c_fac, f_rhs)
    if n_e == 0 or bool(np.all((z_unc[u_idx] - z_unc[v_idx]) >= delta_min - 1e-9)):
        return {node_list[i]: float(z_unc[i]) for i in range(n_v)}

    def _assemble_rhs(mu: np.ndarray) -> np.ndarray:
        rhs = f_rhs.copy()
        np.add.at(rhs, u_idx, mu)
        np.add.at(rhs, v_idx, -mu)
        return rhs

    def _dual_loss_and_grad(mu: np.ndarray) -> tuple[float, np.ndarray]:
        rhs = _assemble_rhs(mu)
        z = cho_solve(c_fac, rhs)
        val = 0.5 * float(np.dot(rhs, z)) - float(np.dot(delta_min, mu))
        grad = (z[u_idx] - z[v_idx]) - delta_min
        return val, grad

    res = minimize(
        _dual_loss_and_grad,
        np.zeros(n_e, dtype=np.float64),
        jac=True,
        method="L-BFGS-B",
        bounds=[(0.0, None)] * n_e,
        options={"ftol": 1e-14, "gtol": 1e-10, "maxiter": 1500},
    )
    z_opt = cho_solve(c_fac, _assemble_rhs(res.x))
    return {node_list[i]: float(z_opt[i]) for i in range(n_v)}


def lag_routed_offtake_discharge(
    times_s: np.ndarray,
    inflow_times_s: np.ndarray,
    inflow_q_m3_s: np.ndarray,
    *,
    inflow_s_m: float,
    offtake_s_m: float,
    celerity_m_per_s: float,
    base_fraction: float,
    hinge_q_m3_s: float | None = None,
    excess_fraction: float = 0.0,
) -> np.ndarray:
    """Compute wave-celerity-lagged distributary/relief off-take discharge [m^3/s].

    Models parcel arrival lag `(inflow_s_m - offtake_s_m) / celerity_m_per_s` (`thalweg/isolines.py`)
    plus an optional convex hinge relief fraction above natural bank/sill threshold `hinge_q_m3_s`.
    """
    t_eval = np.asarray(times_s, dtype=np.float64)
    t_src = np.asarray(inflow_times_s, dtype=np.float64)
    q_src = np.asarray(inflow_q_m3_s, dtype=np.float64)
    if not (np.isfinite(celerity_m_per_s) and celerity_m_per_s > 0.0):
        raise ValueError(f"celerity_m_per_s must be finite and positive, got {celerity_m_per_s}")
    lag_s = max(0.0, (float(inflow_s_m) - float(offtake_s_m)) / float(celerity_m_per_s))
    q_lag = np.interp(t_eval - lag_s, t_src, q_src)
    out = float(base_fraction) * q_lag
    if hinge_q_m3_s is not None and excess_fraction != 0.0:
        out = out + float(excess_fraction) * np.maximum(0.0, q_lag - float(hinge_q_m3_s))
    return out


@dataclass(frozen=True, slots=True)
class CompoundFittedSection:
    """Compound active-channel trapezoid + overbank dead-storage parameters (`Cell<T>` 32 B layout)."""

    bed_m: float
    width_m: float
    side_slope: float
    manning: float
    storage_depth_m: float
    storage_slope: float
    max_total_area_rel_error: float
    max_conveyance_rel_error: float


def fit_compound_transect(
    stations_m: np.ndarray,
    elevations_m: np.ndarray,
    *,
    stage_range: tuple[float, float],
    roughness: np.ndarray | float,
    levee: tuple[float, float] | None = None,
    overbank_n_ratio_threshold: float = 2.0,
) -> CompoundFittedSection:
    """Decompose a surveyed multi-roughness cross-section into active channel conveyance
    `(bed_m, width_m, side_slope, manning)` plus overbank floodplain dead storage
    `(storage_depth_m, storage_slope)` matching total wetted area and additive conveyance.

    Prevents wide high-roughness (`n >= 2 * n_channel`) wooded floodplains from inflating active
    main-channel momentum conveyance `A_conv` and wave celerity while preserving full valley
    flood-wave storage attenuation `A(H) = A_conv(H) + m_s * max(0, H - H_s)^2`.
    """
    x = np.asarray(stations_m, dtype=np.float64)
    z = np.asarray(elevations_m, dtype=np.float64)
    stages = np.linspace(float(stage_range[0]), float(stage_range[1]), 32, dtype=np.float64)
    area_tot, top_tot, conv_tot = venant.transect_properties(x, z, stages, manning=roughness, levee=levee)

    # Identify active main-channel station bounds `[x_ch_lo, x_ch_hi]` where subsection roughness is low
    raw_r = np.asarray(roughness, dtype=np.float64)
    x_ch_lo, x_ch_hi = float(x[0]), float(x[-1])
    has_overbank = False
    if raw_r.ndim == 2 and raw_r.shape[0] >= 2:
        n_min = float(np.min(raw_r[:, 1]))
        ch_rows = np.flatnonzero(raw_r[:, 1] < float(overbank_n_ratio_threshold) * n_min)
        if 0 < ch_rows.size < raw_r.shape[0]:
            first_ch = int(ch_rows[0])
            last_ch = int(ch_rows[-1])
            x_ch_lo = max(float(x[0]), float(raw_r[first_ch, 0]))
            x_ch_hi = float(raw_r[last_ch + 1, 0]) if last_ch + 1 < raw_r.shape[0] else float(x[-1])
            if levee is not None:
                x_ch_hi = min(x_ch_hi, float(levee[0]))
            has_overbank = (x_ch_hi - x_ch_lo) < 0.85 * (float(x[-1]) - float(x[0]))

    if not has_overbank:
        sec = venant.fit_transect(x, z, stage_range=stage_range, manning=roughness, levee=levee)
        return CompoundFittedSection(
            bed_m=sec.bed_m,
            width_m=sec.width_m,
            side_slope=sec.side_slope,
            manning=sec.manning,
            storage_depth_m=100.0,
            storage_slope=0.0,
            max_total_area_rel_error=sec.max_area_rel_error,
            max_conveyance_rel_error=sec.max_conveyance_rel_error,
        )

    # Extract main-channel core profile `[x_ch_lo, x_ch_hi]` with exact interpolated bank endpoints
    z_lo = float(np.interp(x_ch_lo, x, z))
    z_hi = float(np.interp(x_ch_hi, x, z))
    in_ch = (x > x_ch_lo) & (x < x_ch_hi)
    x_core = np.concatenate(([x_ch_lo], x[in_ch], [x_ch_hi]))
    z_core = np.concatenate(([z_lo], z[in_ch], [z_hi]))
    n_ch_med = float(np.min(raw_r[:, 1]))

    area_core, top_core, _ = venant.transect_properties(x_core, z_core, stages, manning=n_ch_med)
    # Fit active channel geometry `(bed, width, side_slope)` to main-channel core area & top width,
    # and effective `manning` to total section conveyance `conv_tot` so total steady conveyance matches!
    mid = len(stages) // 2
    h_mid = float(area_core[mid] / max(float(top_core[mid]), 1.0))
    bed_upper = float(stages[0]) - 0.05
    bed_guess = float(np.clip(stages[mid] - h_mid, float(np.min(z_core)) - 15.0, bed_upper - 0.05))
    w_guess = float(np.clip(top_core[mid], 5.0, 5_000.0))

    def _core_props(bed_v: float, w_v: float, m_v: float, n_v: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        h_v = np.maximum(stages - bed_v, 1e-4)
        a_v = h_v * (w_v + m_v * h_v)
        t_v = w_v + 2.0 * m_v * h_v
        p_v = w_v + 2.0 * h_v * np.hypot(1.0, m_v)
        k_v = a_v * np.power(a_v / p_v, 2.0 / 3.0) / n_v
        return a_v, t_v, k_v

    def _res_core(p: np.ndarray) -> np.ndarray:
        a_c, t_c, k_c = _core_props(float(p[0]), float(p[1]), float(p[2]), float(np.exp(p[3])))
        return np.concatenate(
            (
                np.log(a_c / area_core),
                0.45 * np.log(t_c / top_core),
                1.10 * np.log(k_c / conv_tot),
            )
        )

    fit_c = least_squares(
        _res_core,
        np.array([bed_guess, w_guess, 1.5, np.log(n_ch_med)], dtype=np.float64),
        bounds=(
            np.array([min(bed_guess - 25.0, float(np.min(z_core)) - 25.0), 2.0, 0.0, np.log(0.005)]),
            np.array([bed_upper, 3.0 * float(np.max(top_core)), 60.0, np.log(0.25)]),
        ),
        x_scale="jac",
        max_nfev=600,
    )
    bed_fit = float(fit_c.x[0])
    w_fit = float(fit_c.x[1])
    m_fit = float(fit_c.x[2])
    n_fit = float(np.exp(fit_c.x[3]))
    a_conv, _, k_conv = _core_props(bed_fit, w_fit, m_fit, n_fit)

    # Fit overbank dead storage `A_ob(H) = m_s * max(0, H - H_s)^2` to `max(0, area_tot - a_conv)`
    depths = np.maximum(stages - bed_fit, 0.0)
    a_ob_obs = np.maximum(0.0, area_tot - a_conv)
    z_bank_phys = min(z_lo, z_hi)
    hs_init = float(np.clip(z_bank_phys - bed_fit, 0.25 * float(depths[0]), 0.95 * float(depths[-1])))

    if float(np.max(a_ob_obs)) <= 0.02 * float(np.max(area_tot)):
        hs_fit, ms_fit = float(depths[-1]) + 10.0, 0.0
    else:

        def _res_ob(q: np.ndarray) -> np.ndarray:
            over = np.maximum(0.0, depths - float(q[0]))
            a_tot_model = a_conv + float(q[1]) * (over**2)
            return np.log(a_tot_model / area_tot)

        hs_lo = max(0.2, 0.20 * float(depths[0]))
        hs_hi = max(hs_lo + 0.2, float(depths[-1]) - 0.05)
        hs_init = float(np.clip(hs_init, hs_lo + 0.02, hs_hi - 0.02))
        over0 = max(float(depths[-1]) - hs_init, 0.5)
        ms_init = float(np.clip(float(a_ob_obs[-1]) / (over0**2), 1.0, 5_000.0))
        fit_ob = least_squares(
            _res_ob,
            np.array([hs_init, ms_init], dtype=np.float64),
            bounds=(np.array([hs_lo, 0.0]), np.array([hs_hi, 25_000.0])),
            x_scale="jac",
            max_nfev=400,
        )
        hs_fit = float(fit_ob.x[0])
        ms_fit = float(fit_ob.x[1])

    a_tot_fit = a_conv + ms_fit * (np.maximum(0.0, depths - hs_fit) ** 2)
    return CompoundFittedSection(
        bed_m=bed_fit,
        width_m=w_fit,
        side_slope=m_fit,
        manning=n_fit,
        storage_depth_m=hs_fit,
        storage_slope=ms_fit,
        max_total_area_rel_error=float(np.max(np.abs(a_tot_fit / area_tot - 1.0))),
        max_conveyance_rel_error=float(np.max(np.abs(k_conv / conv_tot - 1.0))),
    )
