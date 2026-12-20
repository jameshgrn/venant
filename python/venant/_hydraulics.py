"""Surveyed cross-section integration, trapezoid fitting, and steady GVF warm-starting."""

from __future__ import annotations

import ctypes
from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.optimize import brentq, least_squares

from ._core import (
    _ERR_BUF_CAP,
    BOUNDARY_SAMPLE_DTYPE,
    BRIDGE_STRUCTURE,
    CELL_DTYPE,
    CELL_SECTION_DTYPE,
    CULVERT_STRUCTURE,
    DISCHARGE_BOUNDARY,
    DRY_DEPTH,
    GATE_STRUCTURE,
    GRAVITY,
    INVALID_SECTION,
    LEFT_END,
    NORMAL_BOUNDARY,
    PUMP_STRUCTURE,
    RATING_BOUNDARY,
    RIGHT_END,
    SECTION_BIN_DTYPE,
    SECTION_TABLE_DTYPE,
    STAGE_BOUNDARY,
    STRUCTURE_FLAG_CIRCULAR,
    TIDE_GATE_STRUCTURE,
    WALL_BOUNDARY,
    WEIR_STRUCTURE,
    _check_status,
    _data_ptr,
    _get_library,
    depth_from_total_area,
    section_area_from_depth,
    section_depth_from_area,
    section_hydraulics_from_depth,
    section_top_width_from_depth,
    total_area_from_depth,
)
from ._time import coerce_t0_seconds

if TYPE_CHECKING:
    from . import Network

__all__ = [
    "CrossSection",
    "FittedSection",
    "StorageCurve",
    "fit_transect",
    "transect_properties",
    "warm_start_network",
]

_STAGE_FIT_SAMPLES = 32


@dataclass(frozen=True, slots=True)
class StorageCurve:
    """Piecewise-linear hypsometric volume(elevation) curve for a 0D floodplain storage cell."""

    elevations: np.ndarray
    volumes: np.ndarray

    def __post_init__(self) -> None:
        z = np.ascontiguousarray(self.elevations, dtype=np.float64)
        v = np.ascontiguousarray(self.volumes, dtype=np.float64)
        if z.ndim != 1 or v.ndim != 1 or z.shape != v.shape or len(z) < 2:
            raise ValueError("StorageCurve requires 1D elevations and volumes arrays of equal length >= 2")
        if not (np.isfinite(z).all() and np.isfinite(v).all()):
            raise ValueError("StorageCurve elevations and volumes must be finite")
        if not (np.diff(z) > 0.0).all():
            raise ValueError("StorageCurve elevations must be strictly increasing")
        if v[0] != 0.0 or not (np.diff(v) > 0.0).all():
            raise ValueError("StorageCurve volumes must start at 0.0 and be strictly increasing")
        z.setflags(write=False)
        v.setflags(write=False)
        object.__setattr__(self, "elevations", z)
        object.__setattr__(self, "volumes", v)

    @property
    def floor_m(self) -> float:
        return float(self.elevations[0])

    def volume(self, stage: float) -> float:
        """Evaluate storage volume (m^3) at stage (m), clamping at 0 below floor and extrapolating linearly above top."""
        z = float(stage)
        if z <= float(self.elevations[0]):
            return 0.0
        if z >= float(self.elevations[-1]):
            surf = float(self.volumes[-1] - self.volumes[-2]) / float(self.elevations[-1] - self.elevations[-2])
            return float(self.volumes[-1]) + (z - float(self.elevations[-1])) * surf
        return float(np.interp(z, self.elevations, self.volumes))

    def stage(self, volume: float) -> float:
        """Invert storage volume (m^3) to water-surface elevation (m)."""
        v = max(0.0, float(volume))
        if v <= 0.0:
            return float(self.elevations[0])
        if v >= float(self.volumes[-1]):
            surf = float(self.volumes[-1] - self.volumes[-2]) / float(self.elevations[-1] - self.elevations[-2])
            return float(self.elevations[-1]) + (v - float(self.volumes[-1])) / surf
        return float(np.interp(v, self.volumes, self.elevations))

    @classmethod
    def from_dem(
        cls,
        dem_m: Any,
        cell_area_m2: float,
        *,
        bins: int = 32,
        nodata: float | None = None,
    ) -> StorageCurve:
        """Build a hypsometric `StorageCurve` from a 1D/2D DEM elevation array and pixel area (m^2)."""
        area_px = float(cell_area_m2)
        if not (np.isfinite(area_px) and area_px > 0.0):
            raise ValueError(f"cell_area_m2 must be finite and positive, got {area_px}")
        if bins < 1:
            raise ValueError(f"bins must be >= 1, got {bins}")
        raw = np.asarray(dem_m, dtype=np.float64).ravel()
        mask = np.isfinite(raw)
        if nodata is not None:
            mask &= raw != float(nodata)
        z_valid = np.sort(raw[mask])
        if z_valid.size == 0:
            raise ValueError("DEM contains no valid finite pixels")
        z_min = float(z_valid[0])
        z_max = float(z_valid[-1])
        if z_max <= z_min:
            return cls(
                elevations=np.array([z_min, z_min + 1.0], dtype=np.float64),
                volumes=np.array([0.0, float(z_valid.size) * area_px], dtype=np.float64),
            )
        z_knots = np.linspace(z_min, z_max, int(bins) + 1, dtype=np.float64)
        prefix = np.concatenate(([0.0], np.cumsum(z_valid)))
        counts = np.searchsorted(z_valid, z_knots, side="left")
        vols = area_px * (counts * z_knots - prefix[counts])
        vols[0] = 0.0
        keep_z = [float(z_knots[0])]
        keep_v = [0.0]
        for zk, vk in zip(z_knots[1:], vols[1:]):
            if float(vk) > keep_v[-1] and float(zk) > keep_z[-1]:
                keep_z.append(float(zk))
                keep_v.append(float(vk))
        if len(keep_z) < 2:
            keep_z.append(z_max + 1.0)
            keep_v.append(float(z_valid.size) * area_px)
        return cls(elevations=np.asarray(keep_z, dtype=np.float64), volumes=np.asarray(keep_v, dtype=np.float64))


@dataclass(frozen=True, slots=True)
class CrossSection:
    """Uniform-dH pre-tabulated compound cross-section with 3-zone active conveyance."""

    dh: float
    bins: np.ndarray
    n_left: float
    n_main: float
    n_right: float
    bed_m: float = 0.0

    def __post_init__(self) -> None:
        dh = float(self.dh)
        if not (np.isfinite(dh) and dh > 0.0):
            raise ValueError(f"CrossSection dh must be finite and positive, got {dh}")
        bins = np.ascontiguousarray(self.bins, dtype=SECTION_BIN_DTYPE)
        if bins.ndim != 1 or len(bins) < 2:
            raise ValueError("CrossSection requires a 1D bins array with at least 2 knots")
        for attr in ("n_left", "n_main", "n_right"):
            val = float(getattr(self, attr))
            if not (np.isfinite(val) and val >= 0.0):
                raise ValueError(f"CrossSection {attr} must be finite and >= 0, got {val}")
        any_viscous = self.n_left > 0.0 or self.n_main > 0.0 or self.n_right > 0.0
        if any_viscous and not (self.n_left > 0.0 and self.n_main > 0.0 and self.n_right > 0.0):
            raise ValueError("CrossSection requires all zone Manning values > 0 (or all 0 for frictionless)")
        bins.setflags(write=False)
        object.__setattr__(self, "dh", dh)
        object.__setattr__(self, "bins", bins)
        object.__setattr__(self, "n_left", float(self.n_left))
        object.__setattr__(self, "n_main", float(self.n_main))
        object.__setattr__(self, "n_right", float(self.n_right))
        object.__setattr__(self, "bed_m", float(self.bed_m))

    @property
    def max_depth_m(self) -> float:
        return (len(self.bins) - 1) * self.dh

    @property
    def bin_count(self) -> int:
        return len(self.bins)

    def area(self, depth: Any) -> np.ndarray:
        return section_area_from_depth(np.asarray(depth, dtype=np.float64), self.dh, self.bins)

    def top_width(self, depth: Any) -> np.ndarray:
        return section_top_width_from_depth(np.asarray(depth, dtype=np.float64), self.dh, self.bins)

    def depth(self, area: Any) -> np.ndarray:
        return section_depth_from_area(np.asarray(area, dtype=np.float64), self.dh, self.bins)

    def hydraulics(
        self,
        depth: Any,
        *,
        n_left: float | None = None,
        n_main: float | None = None,
        n_right: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        return section_hydraulics_from_depth(
            np.asarray(depth, dtype=np.float64),
            self.dh,
            self.bins,
            self.n_left if n_left is None else float(n_left),
            self.n_main if n_main is None else float(n_main),
            self.n_right if n_right is None else float(n_right),
        )

    def conveyance(
        self,
        depth: Any,
        *,
        n_left: float | None = None,
        n_main: float | None = None,
        n_right: float | None = None,
    ) -> np.ndarray:
        return self.hydraulics(depth, n_left=n_left, n_main=n_main, n_right=n_right)[2]

    def beta(
        self,
        depth: Any,
        *,
        n_left: float | None = None,
        n_main: float | None = None,
        n_right: float | None = None,
    ) -> np.ndarray:
        return self.hydraulics(depth, n_left=n_left, n_main=n_main, n_right=n_right)[3]

    @classmethod
    def from_trapezoid(
        cls,
        width: float,
        side_slope: float = 0.0,
        manning: float = 0.03,
        *,
        bed_m: float = 0.0,
        max_depth: float = 20.0,
        bins: int = 64,
    ) -> CrossSection:
        """Build an exact tabulated `CrossSection` matching a trapezoidal channel."""
        w = float(width)
        m = float(side_slope)
        n = float(manning)
        if not (np.isfinite(w) and w > 0.0 and np.isfinite(m) and m >= 0.0 and np.isfinite(n) and n >= 0.0):
            raise ValueError("from_trapezoid requires width > 0, side_slope >= 0, manning >= 0")
        if bins < 1 or not (np.isfinite(max_depth) and max_depth > 0.0):
            raise ValueError("bins must be >= 1 and max_depth > 0")
        dh = float(max_depth) / int(bins)
        n_knots = int(bins) + 1
        h = np.arange(n_knots, dtype=np.float64) * dh
        top_w = w + 2.0 * m * h
        area = h * (w + m * h)
        i1_g = h * h * (0.5 * w + (m / 3.0) * h)
        perim = w + 2.0 * h * float(np.hypot(1.0, m))
        rad = np.divide(area, perim, out=np.zeros_like(area), where=perim > 0.0)
        k0_main = area * np.power(rad, 2.0 / 3.0)
        arr = np.zeros(n_knots, dtype=SECTION_BIN_DTYPE)
        arr["area"] = area
        arr["top_width"] = top_w
        arr["i1_over_g"] = i1_g
        arr["k0_main"] = k0_main
        return cls(dh=dh, bins=arr, n_left=n, n_main=n, n_right=n, bed_m=float(bed_m))

    @classmethod
    def from_transect(
        cls,
        stations_m: Any,
        elevations_m: Any,
        *,
        manning: Any,
        banks: tuple[float, float] | None = None,
        levee: tuple[float, float] | None = None,
        max_depth: float | None = None,
        bins: int = 64,
    ) -> CrossSection:
        """Tabulate an arbitrary surveyed `(stations_m, elevations_m)` transect into a 3-zone `CrossSection`."""
        x = np.asarray(stations_m, dtype=np.float64)
        z = np.asarray(elevations_m, dtype=np.float64)
        if x.ndim != 1 or z.ndim != 1 or x.shape != z.shape or len(x) < 2:
            raise ValueError("stations_m and elevations_m must be 1D arrays of equal length >= 2")
        if not (np.isfinite(x).all() and np.isfinite(z).all()):
            raise ValueError("stations_m and elevations_m must be finite")
        if (np.diff(x) < 0.0).any() or not x[-1] > x[0]:
            raise ValueError("stations_m must be non-decreasing with positive total span")
        if bins < 1:
            raise ValueError(f"bins must be >= 1, got {bins}")

        bed_m = float(np.min(z))
        span_z = float(np.max(z) - bed_m)
        h_max = max(1.0, span_z) if max_depth is None else float(max_depth)
        if not (np.isfinite(h_max) and h_max > 0.0):
            raise ValueError(f"max_depth must be finite and positive, got {h_max}")

        # Parse roughness specification: scalar, (n_left, n_main, n_right), or (M, 2) subsection table.
        raw_m = np.asarray(manning, dtype=np.float64)
        inviscid = False
        if raw_m.ndim == 0:
            n_scalar = float(raw_m)
            if not (np.isfinite(n_scalar) and n_scalar >= 0.0):
                raise ValueError(f"scalar manning must be finite and >= 0, got {n_scalar}")
            inviscid = n_scalar == 0.0
            n_eff = 1.0 if inviscid else n_scalar
            roughness = np.array([[float(x[0]), n_eff]], dtype=np.float64)
            inferred_banks: tuple[float, float] | None = banks
        elif raw_m.ndim == 1 and raw_m.shape == (3,):
            if banks is None:
                raise ValueError("3-zone manning=(n_left, n_main, n_right) requires banks=(left_bank_m, right_bank_m)")
            nl, nm, nr = float(raw_m[0]), float(raw_m[1]), float(raw_m[2])
            if not (np.isfinite(nl) and np.isfinite(nm) and np.isfinite(nr) and nl >= 0.0 and nm >= 0.0 and nr >= 0.0):
                raise ValueError("3-zone manning values must be finite and >= 0")
            if nl == 0.0 and nm == 0.0 and nr == 0.0:
                inviscid = True
                nl = nm = nr = 1.0
            elif not (nl > 0.0 and nm > 0.0 and nr > 0.0):
                raise ValueError("3-zone manning requires all values > 0 (or all 0 for frictionless)")
            lb, rb = float(banks[0]), float(banks[1])
            if not (np.isfinite(lb) and np.isfinite(rb) and lb < rb):
                raise ValueError(f"banks must satisfy finite left_bank_m < right_bank_m, got {banks!r}")
            subs: list[list[float]] = []
            if lb > float(x[0]):
                subs.append([float(x[0]), nl])
            subs.append([max(lb, float(x[0])), nm])
            if rb < float(x[-1]):
                subs.append([rb, nr])
            roughness = np.asarray(subs, dtype=np.float64)
            inferred_banks = (lb, rb)
        elif raw_m.ndim == 2 and raw_m.shape[0] >= 1 and raw_m.shape[1] == 2:
            if not np.isfinite(raw_m).all() or (raw_m[:, 1] <= 0.0).any():
                raise ValueError("manning subsection table must be finite with positive roughness")
            if (np.diff(raw_m[:, 0]) <= 0.0).any() or raw_m[0, 0] > x[0]:
                raise ValueError("manning subsection stations must strictly increase starting <= stations_m[0]")
            roughness = raw_m
            if banks is not None:
                inferred_banks = (float(banks[0]), float(banks[1]))
            elif len(roughness) == 3:
                inferred_banks = (float(roughness[1, 0]), float(roughness[2, 0]))
            else:
                inferred_banks = None
        else:
            raise ValueError(
                "manning must be a scalar, a (n_left, n_main, n_right) 3-tuple with banks, "
                "or an (M, 2) array of (left_station_m, manning_n)"
            )

        if inferred_banks is not None:
            lb, rb = inferred_banks
            if not (np.isfinite(lb) and np.isfinite(rb) and lb < rb):
                raise ValueError(f"banks must satisfy finite left_bank_m < right_bank_m, got {inferred_banks!r}")
            zone_bounds = ((float(x[0]), lb), (lb, rb), (rb, float(x[-1])))
        else:
            zone_bounds = ((float(x[0]), float(x[0])), (float(x[0]), float(x[-1])), (float(x[-1]), float(x[-1])))

        parsed_levee: tuple[float, float] | None = None
        if levee is not None:
            if len(levee) != 2 or not (np.isfinite(float(levee[0])) and np.isfinite(float(levee[1]))):
                raise ValueError("levee must be a finite (levee_station_m, crest_elevation_m) pair")
            parsed_levee = (float(levee[0]), float(levee[1]))

        dh = h_max / int(bins)
        n_knots = int(bins) + 1
        depths = np.arange(n_knots, dtype=np.float64) * dh
        stages = bed_m + depths
        # Evaluate knot 0 width at a tiny positive epsilon so flat-bottomed sections retain exact bottom width.
        eval_stages = stages.copy()
        eval_stages[0] = bed_m + 1e-9 * dh

        x0, x1 = x[:-1], x[1:]
        z0, z1 = z[:-1], z[1:]
        run = x1 - x0
        rise_per_m = np.divide(z1 - z0, run, out=np.zeros_like(run), where=run > 0.0)

        if parsed_levee is not None:
            levee_station, crest = parsed_levee
            groups: list[tuple[np.ndarray, float]] = [
                (eval_stages < crest, levee_station),
                (eval_stages >= crest, float(x[-1])),
            ]
        else:
            groups = [(np.ones(n_knots, dtype=bool), float(x[-1]))]

        # Determine reference Manning n per zone (left, main, right).
        def _zone_ref_n(z_lo: float, z_hi: float) -> float:
            if raw_m.ndim == 1 and raw_m.shape == (3,):
                if z_lo == float(x[0]) and z_hi == zone_bounds[0][1]:
                    return float(raw_m[0]) if not inviscid else 1.0
                if z_lo == zone_bounds[1][0] and z_hi == zone_bounds[1][1]:
                    return float(raw_m[1]) if not inviscid else 1.0
                return float(raw_m[2]) if not inviscid else 1.0
            mid = 0.5 * (z_lo + z_hi)
            idx = int(np.searchsorted(roughness[:, 0], mid, side="right")) - 1
            return float(roughness[max(0, idx), 1])

        n_refs = [_zone_ref_n(lo, hi) for lo, hi in zone_bounds]

        zone_area = np.zeros((3, n_knots), dtype=np.float64)
        zone_width = np.zeros((3, n_knots), dtype=np.float64)
        zone_k = np.zeros((3, n_knots), dtype=np.float64)

        for active_mask, cutoff in groups:
            if not active_mask.any():
                continue
            levels = eval_stages[active_mask, None]
            for z_idx, (z_lo, z_hi) in enumerate(zone_bounds):
                if z_hi <= z_lo:
                    continue
                for j, (sub_l, n_val) in enumerate(roughness):
                    sub_r = float(roughness[j + 1, 0]) if j + 1 < len(roughness) else float(x[-1])
                    left = max(z_lo, float(sub_l))
                    right = min(z_hi, cutoff, sub_r)
                    if right <= left:
                        continue
                    a = np.maximum(x0, left)
                    b = np.minimum(x1, right)
                    vertical = (run == 0.0) & (x0 >= left) & (x0 < right)
                    segments = (b > a) | vertical
                    if right == float(x[-1]):
                        segments |= (run == 0.0) & (x0 == right)
                    if not segments.any():
                        continue
                    dx_seg = (b - a)[segments]
                    za = (z0 + (a - x0) * rise_per_m)[segments]
                    zb = (z1 + (b - x1) * rise_per_m)[segments]
                    high = levels - np.minimum(za, zb)
                    low = levels - np.maximum(za, zb)
                    frac = np.where(low >= 0.0, 1.0, np.clip(high / np.maximum(high - low, 1e-12), 0.0, 1.0))
                    w_seg = frac * dx_seg
                    a_sub = (0.5 * (np.maximum(high, 0.0) + np.maximum(low, 0.0)) * w_seg).sum(axis=1)
                    p_sub = (frac * np.hypot(dx_seg, zb - za)).sum(axis=1)
                    r_sub = np.divide(a_sub, p_sub, out=np.zeros_like(a_sub), where=p_sub > 0.0)
                    k_sub = a_sub * np.power(r_sub, 2.0 / 3.0) / n_val
                    zone_area[z_idx, active_mask] += a_sub
                    zone_width[z_idx, active_mask] += w_seg.sum(axis=1)
                    zone_k[z_idx, active_mask] += k_sub

        # Integrate C^1 area and C^2 hydrostatic pressure integral directly from piecewise-linear top width
        # so dA/dH == B(H) and dI1/dH == g*A(H) hold to machine precision everywhere.
        top_w = zone_width.sum(axis=0)
        area_int = np.zeros(n_knots, dtype=np.float64)
        i1_g = np.zeros(n_knots, dtype=np.float64)
        for k in range(n_knots - 1):
            b0 = top_w[k]
            b1 = top_w[k + 1]
            area_int[k + 1] = area_int[k] + 0.5 * (b0 + b1) * dh
            i1_g[k + 1] = i1_g[k] + dh * (area_int[k] + 0.5 * b0 * dh + ((b1 - b0) / 6.0) * dh)
        if np.any(np.diff(area_int) <= 0.0) or not (top_w[-1] > 0.0):
            raise ValueError("transect produces non-increasing wetted area or zero top width (check elevations/levee)")

        # Keep zone area fractions consistent with integrated total area (and zero at knot 0).
        exact_tot = zone_area.sum(axis=0)
        scale_a = np.divide(area_int, exact_tot, out=np.zeros_like(area_int), where=exact_tot > 0.0)
        a_left = zone_area[0] * scale_a
        a_right = zone_area[2] * scale_a
        a_left[0] = 0.0
        a_right[0] = 0.0
        # Zero conveyances at knot 0 (H = 0).
        k0_left = zone_k[0] * n_refs[0]
        k0_main = zone_k[1] * n_refs[1]
        k0_right = zone_k[2] * n_refs[2]
        k0_left[0] = 0.0
        k0_main[0] = 0.0
        k0_right[0] = 0.0

        arr = np.zeros(n_knots, dtype=SECTION_BIN_DTYPE)
        arr["area"] = area_int
        arr["top_width"] = top_w
        arr["i1_over_g"] = i1_g
        arr["a_left"] = a_left
        arr["a_right"] = a_right
        arr["k0_left"] = k0_left
        arr["k0_main"] = k0_main
        arr["k0_right"] = k0_right
        return cls(
            dh=dh,
            bins=arr,
            n_left=0.0 if inviscid else n_refs[0],
            n_main=0.0 if inviscid else n_refs[1],
            n_right=0.0 if inviscid else n_refs[2],
            bed_m=bed_m,
        )


@dataclass(frozen=True, slots=True)
class FittedSection:
    """Equivalent trapezoidal channel parameters fitted to a surveyed transect."""

    bed_m: float
    width_m: float
    side_slope: float
    manning: float
    max_area_rel_error: float
    max_conveyance_rel_error: float

    def to_dict(self) -> dict[str, float]:
        """Return a plain dictionary representation of the fitted parameters and errors."""
        return {
            "bed_m": self.bed_m,
            "width_m": self.width_m,
            "side_slope": self.side_slope,
            "manning": self.manning,
            "max_area_rel_error": self.max_area_rel_error,
            "max_conveyance_rel_error": self.max_conveyance_rel_error,
        }


def _parse_transect_inputs(
    stations_m: Any,
    elevations_m: Any,
    stages_m: Any,
    manning: Any,
    levee: tuple[float, float] | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, tuple[float, float] | None]:
    stations = np.asarray(stations_m, dtype=np.float64)
    elevations = np.asarray(elevations_m, dtype=np.float64)
    if stations.ndim != 1 or elevations.ndim != 1 or stations.shape != elevations.shape:
        raise ValueError("stations_m and elevations_m must be 1D arrays of equal length")
    if len(stations) < 2:
        raise ValueError("transect requires at least 2 station/elevation points")
    if not (np.isfinite(stations).all() and np.isfinite(elevations).all()):
        raise ValueError("stations_m and elevations_m must be finite")
    if (np.diff(stations) < 0.0).any():
        raise ValueError("stations_m must be monotonically non-decreasing")
    if not stations[-1] > stations[0]:
        raise ValueError("stations_m must span a strictly positive width")

    raw_stages = np.asarray(stages_m, dtype=np.float64)
    if raw_stages.ndim > 1:
        raise ValueError(f"stages_m must be scalar or 1D, got shape {raw_stages.shape}")
    stages = np.atleast_1d(raw_stages)
    if not np.isfinite(stages).all():
        raise ValueError("stages_m must be finite")

    raw_manning = np.asarray(manning, dtype=np.float64)
    if raw_manning.ndim == 0:
        n_val = float(raw_manning)
        if not (np.isfinite(n_val) and n_val > 0.0):
            raise ValueError(f"scalar manning must be finite and positive, got {n_val}")
        roughness = np.array([[float(stations[0]), n_val]], dtype=np.float64)
    elif raw_manning.ndim == 2 and raw_manning.shape[0] >= 1 and raw_manning.shape[1] == 2:
        roughness = raw_manning
        if not np.isfinite(roughness).all():
            raise ValueError("manning subsection table must be finite")
        if (roughness[:, 1] <= 0.0).any():
            raise ValueError("all manning roughness values must be positive")
        if (np.diff(roughness[:, 0]) <= 0.0).any():
            raise ValueError("manning subsection stations must be strictly increasing")
        if roughness[0, 0] > stations[0]:
            raise ValueError("first manning subsection station must be <= stations_m[0]")
    else:
        raise ValueError("manning must be a positive scalar or a (M, 2) array of (left_station_m, manning_n)")

    parsed_levee: tuple[float, float] | None = None
    if levee is not None:
        if len(levee) != 2:
            raise ValueError("levee must be a (levee_station_m, crest_elevation_m) pair")
        levee_station = float(levee[0])
        levee_crest = float(levee[1])
        if not (np.isfinite(levee_station) and np.isfinite(levee_crest)):
            raise ValueError("levee station and crest elevation must be finite")
        parsed_levee = (levee_station, levee_crest)

    return stations, elevations, stages, roughness, parsed_levee


def transect_properties(
    stations_m: Any,
    elevations_m: Any,
    stages_m: Any,
    *,
    manning: Any,
    levee: tuple[float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Integrate area, top width, and additive Manning conveyance on a surveyed transect."""
    x, bed, stages, roughness, parsed_levee = _parse_transect_inputs(stations_m, elevations_m, stages_m, manning, levee)
    if len(stages) == 0:
        empty = np.empty(0, dtype=np.float64)
        return empty, empty.copy(), empty.copy()

    totals = np.zeros((len(stages), 3), dtype=np.float64)
    x0, x1 = x[:-1], x[1:]
    z0, z1 = bed[:-1], bed[1:]
    run = x1 - x0
    rise_per_m = np.divide(z1 - z0, run, out=np.zeros_like(run), where=run > 0.0)

    if parsed_levee is not None:
        levee_station, crest = parsed_levee
        groups: list[tuple[np.ndarray, float]] = [
            (stages < crest, levee_station),
            (stages >= crest, float(x[-1])),
        ]
    else:
        groups = [(np.ones(len(stages), dtype=bool), float(x[-1]))]

    for active_stages, cutoff in groups:
        if not active_stages.any():
            continue
        levels = stages[active_stages, None]
        for j, (left, n_val) in enumerate(roughness):
            next_station = float(roughness[j + 1, 0]) if j + 1 < len(roughness) else float(x[-1])
            right = min(cutoff, next_station)
            if right <= left:
                continue
            a = np.maximum(x0, left)
            b = np.minimum(x1, right)
            vertical = (run == 0.0) & (x0 >= left) & (x0 < right)
            segments = (b > a) | vertical
            if right == x[-1]:
                segments |= (run == 0.0) & (x0 == right)
            if not segments.any():
                continue

            dx = (b - a)[segments]
            za = (z0 + (a - x0) * rise_per_m)[segments]
            zb = (z1 + (b - x1) * rise_per_m)[segments]
            high = levels - np.minimum(za, zb)
            low = levels - np.maximum(za, zb)
            fraction = np.where(low >= 0.0, 1.0, np.clip(high / np.maximum(high - low, 1e-12), 0.0, 1.0))
            width = fraction * dx
            area = (0.5 * (np.maximum(high, 0.0) + np.maximum(low, 0.0)) * width).sum(axis=1)
            perimeter = (fraction * np.hypot(dx, zb - za)).sum(axis=1)
            radius = np.divide(area, perimeter, out=np.zeros_like(area), where=perimeter > 0.0)
            conveyance = area * np.power(radius, 2.0 / 3.0) / n_val
            totals[active_stages] += np.column_stack((area, width.sum(axis=1), conveyance))

    return totals[:, 0].copy(), totals[:, 1].copy(), totals[:, 2].copy()


def _trapezoid_properties(
    stages: np.ndarray,
    bed: float,
    width: float,
    side_slope: float,
    manning: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    depth = np.maximum(stages - bed, 0.0)
    area = depth * (width + side_slope * depth)
    top_width = width + 2.0 * side_slope * depth
    wetted = width + 2.0 * depth * np.hypot(1.0, side_slope)
    radius = np.divide(area, wetted, out=np.zeros_like(area), where=wetted > 0.0)
    conveyance = area * np.power(radius, 2.0 / 3.0) / manning
    return area, top_width, conveyance


def fit_transect(
    stations_m: Any,
    elevations_m: Any,
    *,
    stage_range: tuple[float, float],
    manning: Any,
    levee: tuple[float, float] | None = None,
) -> FittedSection:
    """Fit an equivalent trapezoidal `FittedSection` over `stage_range`."""
    if len(stage_range) != 2:
        raise ValueError("stage_range must be a (low, high) pair")
    stage_lo = float(stage_range[0])
    stage_hi = float(stage_range[1])
    if not (np.isfinite(stage_lo) and np.isfinite(stage_hi) and stage_hi > stage_lo):
        raise ValueError(f"stage_range must satisfy finite low < high, got {stage_range!r}")

    stages = np.linspace(stage_lo, stage_hi, _STAGE_FIT_SAMPLES, dtype=np.float64)
    area, top_width, conveyance = transect_properties(stations_m, elevations_m, stages, manning=manning, levee=levee)
    if (area <= 0.0).any() or (top_width <= 0.0).any() or (conveyance <= 0.0).any():
        raise ValueError("transect is dry or has zero conveyance within stage_range")

    slope_t = float(np.polyfit(stages, top_width, 1)[0])
    side_guess = max(0.0, 0.5 * slope_t)
    mid = len(stages) // 2
    if side_guess > 1e-6:
        disc = float(top_width[mid] ** 2 - 4.0 * side_guess * area[mid])
        h_mid = (
            float(top_width[mid] - np.sqrt(disc)) / (2.0 * side_guess)
            if disc >= 0.0
            else float(area[mid] / top_width[mid])
        )
    else:
        h_mid = float(area[mid] / top_width[mid])

    bed_upper = stage_lo - 0.02 - 1e-6
    elev_min = float(np.min(np.asarray(elevations_m, dtype=np.float64)))
    bed_guess = float(stages[mid] - h_mid)
    bed_lower = min(bed_guess - 50.0, elev_min - 50.0, bed_upper - 50.0)
    width_lower = 0.5
    width_upper = max(5000.0, 5.0 * float(np.max(top_width)))
    side_lower = 0.0
    side_upper = max(500.0, 5.0 * side_guess + 100.0)
    log_n_lower = float(np.log(1e-5))
    log_n_upper = float(np.log(10.0))

    bed_guess = float(np.clip(bed_guess, bed_lower + 1e-3, bed_upper - 1e-3))
    width_guess = float(
        np.clip(float(top_width[mid]) - 2.0 * side_guess * h_mid, width_lower + 1e-3, width_upper - 1e-3)
    )
    side_guess = float(np.clip(side_guess, side_lower + 1e-6, side_upper - 1e-3))
    _, _, k_unit = _trapezoid_properties(stages, bed_guess, width_guess, side_guess, 1.0)
    log_n_guess = float(np.clip(np.median(np.log(k_unit / conveyance)), log_n_lower + 1e-3, log_n_upper - 1e-3))

    def residual(params: np.ndarray) -> np.ndarray:
        a_fit, t_fit, k_fit = _trapezoid_properties(
            stages, float(params[0]), float(params[1]), float(params[2]), float(np.exp(params[3]))
        )
        return np.concatenate(
            (
                np.log(a_fit / area),
                0.35 * np.log(t_fit / top_width),
                np.log(k_fit / conveyance),
            )
        )

    fit = least_squares(
        residual,
        np.array([bed_guess, width_guess, side_guess, log_n_guess], dtype=np.float64),
        bounds=(
            np.array([bed_lower, width_lower, side_lower, log_n_lower], dtype=np.float64),
            np.array([bed_upper, width_upper, side_upper, log_n_upper], dtype=np.float64),
        ),
        x_scale="jac",
        ftol=1e-12,
        xtol=1e-12,
        gtol=1e-12,
        max_nfev=1000,
    )
    if not fit.success:
        raise ValueError(f"trapezoid fit failed: {fit.message}")

    bed_fit = float(fit.x[0])
    width_fit = float(fit.x[1])
    side_fit = float(fit.x[2])
    manning_fit = float(np.exp(fit.x[3]))
    a_fit, _, k_fit = _trapezoid_properties(stages, bed_fit, width_fit, side_fit, manning_fit)

    return FittedSection(
        bed_m=bed_fit,
        width_m=width_fit,
        side_slope=side_fit,
        manning=manning_fit,
        max_area_rel_error=float(np.max(np.abs(a_fit / area - 1.0))),
        max_conveyance_rel_error=float(np.max(np.abs(k_fit / conveyance - 1.0))),
    )


def _evaluate_forcing_at(
    base: float,
    amplitude: float,
    start: float,
    duration: float,
    first_sample: int,
    sample_count: int,
    samples: np.ndarray,
    t0: float,
) -> float:
    if sample_count != 0:
        series = samples[first_sample : first_sample + sample_count]
        return float(np.interp(t0, series["time"], series["value"]))
    if amplitude == 0.0 or t0 <= start or duration <= 0.0:
        return float(base)
    x = (t0 - start) / duration
    if x >= 1.0:
        return float(base)
    shape = 4.0 * x * (1.0 - x)
    return float(base + amplitude * shape * shape)


def _evaluate_boundary_at(
    boundary: tuple[int, int, float, float, float, float, int, int],
    samples: np.ndarray,
    t0: float,
) -> float:
    _, kind_id, base, amplitude, start, duration, first_sample, sample_count = boundary
    if kind_id in (WALL_BOUNDARY, RATING_BOUNDARY):
        return 0.0
    return _evaluate_forcing_at(base, amplitude, start, duration, first_sample, sample_count, samples, t0)


def _normal_stage_for_discharge(
    cell: np.void,
    slope: float,
    q_out: float,
    section: tuple[float, np.ndarray, float, float, float] | None = None,
) -> float:
    bed = float(cell["bed"])
    if q_out <= 0.0:
        return bed
    if slope <= 0.0:
        raise ValueError("warm_start normal boundary requires positive slope")
    if section is not None:
        dh, bins, nl, nm, nr = section
        if nm <= 0.0:
            raise ValueError("warm_start normal boundary requires positive Manning roughness")
        sqrt_s = float(np.sqrt(slope))

        def q_of_h(h: float) -> float:
            if h <= 0.0:
                return 0.0
            _, _, k_val, _ = section_hydraulics_from_depth(np.array([h]), dh, bins, nl, nm, nr)
            return float(k_val[0]) * sqrt_s
    else:
        manning = float(cell["manning"])
        if manning <= 0.0:
            raise ValueError("warm_start normal boundary requires positive manning and slope")
        width = float(cell["width"])
        side = float(cell["side_slope"])
        dp = 2.0 * float(np.hypot(1.0, side))
        coeff = float(np.sqrt(slope)) / manning

        def q_of_h(h: float) -> float:
            if h <= 0.0:
                return 0.0
            a = h * (width + side * h)
            p = width + dp * h
            r = a / p
            return a * (r ** (2.0 / 3.0)) * coeff

    hi = 1.0
    while q_of_h(hi) < q_out:
        hi *= 2.0
        if hi > 1e6:
            raise ValueError("warm_start normal depth failed to bracket target discharge")
    h_n = float(brentq(lambda h: q_of_h(h) - q_out, 0.0, hi, xtol=1e-13, rtol=1e-13))
    dx_half = 0.5 * float(cell["dx"])
    return bed + h_n - min(slope * dx_half, 0.25 * h_n)


def _rating_stage_for_discharge(stages: np.ndarray, discharges: np.ndarray, q_out: float) -> float:
    if q_out <= float(discharges[0]):
        return float(stages[0])
    if q_out >= float(discharges[-1]):
        dq = float(discharges[-1] - discharges[-2])
        dz = float(stages[-1] - stages[-2])
        if dq > 0.0:
            return float(stages[-1] + (q_out - float(discharges[-1])) * dz / dq)
        return float(stages[-1])
    hi = int(np.searchsorted(discharges, q_out, side="left"))
    lo = max(0, hi - 1)
    dq = float(discharges[hi] - discharges[lo])
    if dq <= 0.0:
        return float(stages[lo])
    frac = (q_out - float(discharges[lo])) / dq
    return float(stages[lo] + frac * (float(stages[hi]) - float(stages[lo])))


def _smoothstep01(x: float) -> float:
    t = min(max(x, 0.0), 1.0)
    return t * t * (3.0 - 2.0 * t)


def _ssqrt_reg(dx: float, eps: float) -> float:
    return dx / float(np.sqrt(np.sqrt(dx * dx + eps * eps)))


def _soft_min_pos(a: float, b: float) -> float:
    eps = 0.02 * max(max(a, b), 1e-4)
    d = a - b
    return max(0.0, 0.5 * (a + b - float(np.sqrt(d * d + eps * eps))))


def _villemonte_weir(h1: float, h2: float, width: float, cd: float) -> float:
    hu = max(h1, h2)
    if hu <= DRY_DEPTH:
        return 0.0
    sqrt2g = float(np.sqrt(2.0 * GRAVITY))
    h1_32 = h1 * float(np.sqrt(h1))
    h2_32 = h2 * float(np.sqrt(h2))
    hu_32 = hu * float(np.sqrt(hu))
    u_s = (h1_32 - h2_32) / hu_32
    r4 = float(np.sqrt(u_s * u_s + 1e-4))
    r8 = float(np.sqrt(r4))
    r16 = float(np.sqrt(r8))
    r32 = float(np.sqrt(r16))
    sub_factor = 1.00003125 * u_s / (r8 * r32)
    return (2.0 / 3.0) * cd * sqrt2g * width * hu_32 * sub_factor


def _circular_barrel_section(diam: float, depth: float) -> tuple[float, float]:
    pi = float(np.pi)
    u = min(max(depth / diam, 0.0), 1.0)
    x = 2.0 * u - 1.0
    ax = abs(x)
    one_m_ax = max(1e-12, 1.0 - ax)
    s_quad = float(np.sqrt(max(1e-12, 1.0 - x * x)))
    as_approx = 1.5707963267948966 - float(np.sqrt(one_m_ax)) * (
        1.5707963267948966 - 0.2121144 * ax + 0.0742610 * ax * ax - 0.0187293 * ax * ax * ax
    )
    sign_x = 1.0 if x >= 0.0 else -1.0
    theta = min(2.0 * pi, max(0.0, pi + 2.0 * sign_x * as_approx))
    a_frac = min(1.0, max(0.0, (theta + 2.0 * x * s_quad) / (2.0 * pi)))
    p_frac = theta / (2.0 * pi)
    return 0.25 * pi * diam * diam * a_frac, pi * diam * p_frac


def _eval_piecewise_clamped(x: float, xs: np.ndarray, ys: np.ndarray) -> float:
    return float(np.interp(x, xs, ys))


@dataclass(frozen=True, slots=True)
class _WarmStructureMember:
    kind: int
    flags: int
    crest: float
    width: float
    cd: float
    control_t0: float
    aux0: float
    aux1: float
    aux2: float
    aux3: float
    aux4: float
    curve_x: np.ndarray | None
    curve_y: np.ndarray | None
    rtc_x: np.ndarray | None
    rtc_y: np.ndarray | None
    sensor_mode: int  # 0 = fixed/remote, 1 = port_a (za), 2 = port_b (zb)


@dataclass(frozen=True, slots=True)
class _WarmStructureGroup:
    name: str
    members: tuple[_WarmStructureMember, ...]


def _structure_member_discharge(m: _WarmStructureMember, za: float, zb: float) -> float:
    if m.rtc_x is not None and m.rtc_y is not None:
        if m.sensor_mode == 1:
            ctrl = _eval_piecewise_clamped(za, m.rtc_x, m.rtc_y)
        elif m.sensor_mode == 2:
            ctrl = _eval_piecewise_clamped(zb, m.rtc_x, m.rtc_y)
        else:
            ctrl = m.control_t0
    else:
        ctrl = m.control_t0

    sqrt2g = float(np.sqrt(2.0 * GRAVITY))
    if m.kind in (WEIR_STRUCTURE, GATE_STRUCTURE, TIDE_GATE_STRUCTURE):
        opening = max(0.0, ctrl)
        h1 = max(0.0, za - m.crest)
        h2 = max(0.0, zb - m.crest)
        hu = max(h1, h2)
        if hu <= DRY_DEPTH:
            return 0.0
        if m.kind == GATE_STRUCTURE and opening <= DRY_DEPTH:
            return 0.0
        if m.kind == TIDE_GATE_STRUCTURE and za <= zb:
            return 0.0
        q_weir = _villemonte_weir(h1, h2, m.width, m.cd)
        use_orifice = m.kind == GATE_STRUCTURE or (m.kind == TIDE_GATE_STRUCTURE and opening > DRY_DEPTH)
        if use_orifice and hu > opening:
            w_orif = _smoothstep01((hu / opening - 1.0) * 4.0)
            dh_signed = (
                (h1 - h2 * _smoothstep01(h2 / opening)) if h1 >= h2 else -(h2 - h1 * _smoothstep01(h1 / opening))
            )
            eps_h = 0.01 * max(hu, 0.05)
            q_orif = m.cd * m.width * opening * sqrt2g * _ssqrt_reg(dh_signed, eps_h)
            return (1.0 - w_orif) * q_weir + w_orif * q_orif
        return q_weir

    if m.kind == CULVERT_STRUCTURE:
        inv_a = m.crest
        inv_b = m.aux4
        span = m.width
        height = max(DRY_DEPTH, ctrl)
        length = m.aux0
        manning = m.aux1
        barrels = m.aux2
        k_loss = m.aux3
        circular = (m.flags & STRUCTURE_FLAG_CIRCULAR) != 0
        z_sill = max(inv_a, inv_b)
        h1 = max(0.0, za - z_sill)
        h2 = max(0.0, zb - z_sill)
        hu = max(h1, h2)
        if hu <= DRY_DEPTH or barrels <= 0.0 or span <= 0.0:
            return 0.0
        pi = float(np.pi)
        a_full = 0.25 * pi * span * span if circular else span * height
        p_full = pi * span if circular else 2.0 * (span + height)
        w_eff = a_full / height
        eps_h = 0.01 * max(hu, 0.05)
        q_weir = _villemonte_weir(h1, h2, w_eff, m.cd)
        q_in = q_weir
        if hu > height:
            w_orif = _smoothstep01((hu / height - 1.0) * 4.0)
            dh_in = (h1 - h2 * _smoothstep01(h2 / height)) if h1 >= h2 else -(h2 - h1 * _smoothstep01(h1 / height))
            q_orif = m.cd * a_full * sqrt2g * _ssqrt_reg(dh_in, eps_h)
            q_in = (1.0 - w_orif) * q_weir + w_orif * q_orif
        hb1 = min(max(0.0, za - inv_a), height)
        hb2 = min(max(0.0, zb - inv_b), height)
        y_avg = max(0.5 * min(hu, height), 0.5 * (hb1 + hb2))
        y_b = min(height, max(1e-3 * height, y_avg))
        if circular:
            ab_raw, pb_raw = _circular_barrel_section(span, y_b)
            a_b = max(1e-6 * a_full, ab_raw)
            p_b = max(1e-4 * p_full, pb_raw)
        else:
            a_b = span * y_b
            w_full = _smoothstep01((hu / height - 0.85) * 6.6666667)
            p_b = (span + 2.0 * y_b) * (1.0 - w_full) + p_full * w_full
        rh = a_b / p_b
        r_loss = k_loss / (2.0 * GRAVITY * a_b * a_b)
        r_fric = (
            (manning * manning * length) / (a_b * a_b * (rh ** (4.0 / 3.0)))
            if (manning > 0.0 and length > 0.0)
            else 0.0
        )
        r_tot = max(1e-12, r_loss + r_fric)
        dz = (za - max(zb, inv_b)) if za >= zb else -(zb - max(za, inv_a))
        q_out = _ssqrt_reg(dz, eps_h) / float(np.sqrt(r_tot))
        q_one = q_out
        if q_in * q_out > 0.0:
            q_one = (1.0 if q_out >= 0.0 else -1.0) * _soft_min_pos(abs(q_in), abs(q_out))
        return barrels * q_one

    if m.kind == BRIDGE_STRUCTURE:
        z_bed = m.crest
        b_open = m.width
        cd_open = m.cd
        z_low = ctrl
        z_deck = m.aux0
        b_deck = m.aux1
        cd_deck = m.aux2
        k_pier = m.aux3
        h_open = z_low - z_bed
        h1 = max(0.0, za - z_bed)
        h2 = max(0.0, zb - z_bed)
        hu = max(h1, h2)
        q_under = 0.0
        if hu > DRY_DEPTH and h_open > DRY_DEPTH:
            eps_h = 0.01 * max(hu, 0.05)
            h_avg = min(0.5 * (h1 + h2), h_open)
            q_free = (cd_open / float(np.sqrt(1.0 + k_pier))) * b_open * h_avg * sqrt2g * _ssqrt_reg(za - zb, eps_h)
            q_under = q_free
            if hu > h_open:
                w_p = _smoothstep01((hu / h_open - 1.0) * 4.0)
                dh_p = (h1 - h2 * _smoothstep01(h2 / h_open)) if h1 >= h2 else -(h2 - h1 * _smoothstep01(h1 / h_open))
                q_press = cd_open * b_open * h_open * sqrt2g * _ssqrt_reg(dh_p, eps_h)
                q_under = (1.0 - w_p) * q_free + w_p * q_press
        q_over = (
            _villemonte_weir(max(0.0, za - z_deck), max(0.0, zb - z_deck), b_deck, cd_deck) if b_deck > 0.0 else 0.0
        )
        return q_under + q_over

    if m.kind == PUMP_STRUCTURE:
        speed = max(0.0, ctrl)
        h_sub = za - m.crest
        if h_sub <= DRY_DEPTH or speed <= 0.0:
            return 0.0
        intake_factor = _smoothstep01(h_sub / max(1e-3, m.aux0))
        lift_head = zb - za
        if m.curve_x is not None and m.curve_y is not None:
            q_curve = max(0.0, _eval_piecewise_clamped(lift_head, m.curve_x, m.curve_y))
        elif m.aux1 > 0.0:
            ramp = max(0.05 * m.aux1, 0.05)
            q_curve = m.width * _smoothstep01((m.aux1 - lift_head) / ramp)
        else:
            q_curve = m.width
        return speed * m.cd * intake_factor * q_curve

    return 0.0


def _structure_group_discharge(grp: _WarmStructureGroup, za: float, zb: float) -> float:
    return sum(_structure_member_discharge(m, za, zb) for m in grp.members)


def _group_sill_floor(grp: _WarmStructureGroup) -> float:
    sills: list[float] = []
    for m in grp.members:
        if m.kind == CULVERT_STRUCTURE:
            sills.append(max(m.crest, m.aux4))
        else:
            sills.append(m.crest)
    return min(sills)


def _invert_structure_head(
    grp: _WarmStructureGroup,
    z_known: float,
    from_end: int,
    q_ab: float,
) -> float:
    sill = _group_sill_floor(grp)
    has_pump = any(m.kind == PUMP_STRUCTURE for m in grp.members)
    if abs(q_ab) <= 1e-12 and not has_pump:
        return z_known

    if from_end == RIGHT_END:
        zb = z_known
        if q_ab >= 0.0:
            lo = sill if has_pump else max(sill, zb)
            if _structure_group_discharge(grp, lo, zb) >= q_ab - 1e-9 * max(1.0, abs(q_ab)):
                if abs(_structure_group_discharge(grp, lo, zb) - q_ab) <= 1e-9 * max(1.0, abs(q_ab)):
                    return lo
                if has_pump:
                    # Drop below sill until intake shuts off.
                    lo_p = min(sill, zb) - 1.0
                    while _structure_group_discharge(grp, lo_p, zb) > q_ab and (sill - lo_p) < 1e4:
                        lo_p -= max(1.0, sill - lo_p)
                    hi = max(sill, zb) + 1.0
                    if _structure_group_discharge(grp, lo_p, zb) <= q_ab <= _structure_group_discharge(grp, hi, zb):
                        return float(
                            brentq(
                                lambda za: _structure_group_discharge(grp, za, zb) - q_ab,
                                lo_p,
                                hi,
                                xtol=1e-12,
                                rtol=1e-12,
                            )
                        )
            hi = max(lo, zb) + 1.0
            while _structure_group_discharge(grp, hi, zb) < q_ab:
                hi += hi - lo
                if hi - lo > 1e6:
                    raise ValueError(f"warm_start failed to bracket headwater at structure {grp.name!r}")
            return float(
                brentq(
                    lambda za: _structure_group_discharge(grp, za, zb) - q_ab,
                    lo,
                    hi,
                    xtol=1e-12,
                    rtol=1e-12,
                )
            )
        q_min = _structure_group_discharge(grp, sill, zb)
        if q_min > q_ab + 1e-9 * abs(q_ab):
            raise ValueError(
                f"warm_start tailwater at structure {grp.name!r} cannot supply reverse flow {q_ab:.3g} m^3/s"
            )
        if abs(q_min - q_ab) <= 1e-9 * abs(q_ab):
            return sill
        return float(
            brentq(
                lambda za: _structure_group_discharge(grp, za, zb) - q_ab,
                sill,
                zb,
                xtol=1e-12,
                rtol=1e-12,
            )
        )

    za = z_known
    if q_ab >= 0.0:
        lo_b = sill
        q_max = _structure_group_discharge(grp, za, lo_b)
        if q_max < q_ab - 1e-9 * max(1.0, abs(q_ab)):
            raise ValueError(f"warm_start headwater at structure {grp.name!r} cannot pass steady flow {q_ab:.3g} m^3/s")
        if abs(q_max - q_ab) <= 1e-9 * max(1.0, abs(q_ab)):
            return lo_b
        hi_b = max(za, lo_b) + (1.0 if has_pump else 0.0)
        while _structure_group_discharge(grp, za, hi_b) > q_ab:
            hi_b += max(1.0, hi_b - lo_b)
            if hi_b - lo_b > 1e6:
                raise ValueError(f"warm_start failed to bracket tailwater at structure {grp.name!r}")
        return float(
            brentq(
                lambda zb: _structure_group_discharge(grp, za, zb) - q_ab,
                lo_b,
                hi_b,
                xtol=1e-12,
                rtol=1e-12,
            )
        )
    lo = max(sill, za)
    hi = lo + 1.0
    while _structure_group_discharge(grp, za, hi) > q_ab:
        hi += hi - lo
        if hi - lo > 1e6:
            raise ValueError(f"warm_start failed to bracket tailwater at structure {grp.name!r}")
    return float(
        brentq(
            lambda zb: _structure_group_discharge(grp, za, zb) - q_ab,
            lo,
            hi,
            xtol=1e-12,
            rtol=1e-12,
        )
    )


def _reach_cell_discharges(q_left: float, r_qlat: np.ndarray) -> np.ndarray:
    cum_before = np.concatenate(([0.0], np.cumsum(r_qlat[:-1])))
    return q_left + cum_before + 0.5 * r_qlat


def _integrate_reach(
    cells: np.ndarray,
    from_end: int,
    z_port: float,
    q_left: float,
    r_qlat: np.ndarray,
    cell_sections: np.ndarray | None = None,
    section_tables: np.ndarray | None = None,
    section_bins: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    cells = np.ascontiguousarray(cells, dtype=CELL_DTYPE)
    if cells.ndim != 1 or r_qlat.shape != cells.shape:
        raise ValueError("one lateral flow is required per cell")
    q = np.ascontiguousarray(_reach_cell_discharges(q_left, r_qlat), dtype=np.float64)
    stages = np.empty(len(cells), dtype=np.float64)
    far = ctypes.c_double()
    err = ctypes.create_string_buffer(_ERR_BUF_CAP)
    if (
        cell_sections is not None
        and len(cell_sections) == len(cells)
        and section_tables is not None
        and len(section_tables) > 0
        and section_bins is not None
        and len(section_bins) > 0
    ):
        cs = np.ascontiguousarray(cell_sections, dtype=CELL_SECTION_DTYPE)
        st = np.ascontiguousarray(section_tables, dtype=SECTION_TABLE_DTYPE)
        sb = np.ascontiguousarray(section_bins, dtype=SECTION_BIN_DTYPE)
        status = _get_library().venant_warm_start_tabulated(
            _data_ptr(cells),
            len(cells),
            _data_ptr(cs),
            len(cs),
            _data_ptr(st),
            len(st),
            _data_ptr(sb),
            len(sb),
            from_end,
            z_port,
            q_left,
            q_left + float(np.sum(r_qlat)),
            _data_ptr(q),
            _data_ptr(stages),
            ctypes.byref(far),
            err,
            len(err),
        )
    else:
        status = _get_library().venant_warm_start(
            _data_ptr(cells),
            len(cells),
            from_end,
            z_port,
            q_left,
            q_left + float(np.sum(r_qlat)),
            _data_ptr(q),
            _data_ptr(stages),
            ctypes.byref(far),
            err,
            len(err),
        )
    _check_status(status, err)
    return stages, far.value


def _build_spanning_plan(
    reach_nodes: list[tuple[int, int]],
    stage_seeds: dict[int, float],
    discharges: np.ndarray,
    reach_qlats: list[np.ndarray],
) -> tuple[list[tuple[int, int, int, int]], list[int]]:
    adjacency: dict[int, list[tuple[int, int, int]]] = {}
    all_nodes: set[int] = set()
    for r_idx, (n_left, n_right) in enumerate(reach_nodes):
        all_nodes.add(n_left)
        all_nodes.add(n_right)
        adjacency.setdefault(n_left, []).append((r_idx, LEFT_END, n_right))
        adjacency.setdefault(n_right, []).append((r_idx, RIGHT_END, n_left))

    visited_nodes: set[int] = set(stage_seeds)
    tree_reaches: set[int] = set()
    tree_steps: list[tuple[int, int, int, int]] = []
    frontier: deque[tuple[int, int, int, int]] = deque()

    def push_incident(node: int) -> None:
        incident = adjacency.get(node, ())
        up_steps: list[tuple[int, int, int, int]] = []
        dn_steps: list[tuple[int, int, int, int]] = []
        for r_idx, from_end, other_node in incident:
            if r_idx in tree_reaches or other_node in visited_nodes:
                continue
            q_mid = float(discharges[r_idx]) + 0.5 * float(np.sum(reach_qlats[r_idx]))
            going_up = (from_end == RIGHT_END and q_mid >= 0.0) or (from_end == LEFT_END and q_mid < 0.0)
            step_item = (r_idx, from_end, node, other_node)
            if going_up:
                up_steps.append(step_item)
            else:
                dn_steps.append(step_item)
        for step_item in reversed(up_steps):
            frontier.appendleft(step_item)
        for step_item in dn_steps:
            frontier.append(step_item)

    for seed_node in sorted(stage_seeds):
        push_incident(seed_node)

    while frontier:
        r_idx, from_end, u_node, v_node = frontier.popleft()
        if r_idx in tree_reaches or v_node in visited_nodes:
            continue
        visited_nodes.add(v_node)
        tree_reaches.add(r_idx)
        tree_steps.append((r_idx, from_end, u_node, v_node))
        push_incident(v_node)

    if visited_nodes != all_nodes:
        raise ValueError("warm_start could not reach every reach from stage boundaries")

    chords = [r_idx for r_idx in range(len(reach_nodes)) if r_idx not in tree_reaches]
    return tree_steps, chords


def _evaluate_spanning_plan(
    tree_steps: list[tuple[int, int, int, int]],
    chords: list[int],
    reach_cells: list[np.ndarray],
    edge_nodes: list[tuple[int, int]],
    stage_seeds: dict[int, float],
    discharges: np.ndarray,
    edge_qlats: list[np.ndarray],
    open_structures: list[_WarmStructureGroup] | tuple[()] = (),
    reach_sections: list[np.ndarray | None] | None = None,
    section_tables: np.ndarray | None = None,
    section_bins: np.ndarray | None = None,
) -> tuple[list[np.ndarray], np.ndarray]:
    n_reaches = len(reach_cells)
    node_stage: dict[int, float] = dict(stage_seeds)
    reach_stages: list[np.ndarray | None] = [None] * n_reaches

    for e_idx, from_end, u_node, v_node in tree_steps:
        if e_idx < n_reaches:
            r_sec = reach_sections[e_idx] if reach_sections is not None else None
            stages, z_v = _integrate_reach(
                reach_cells[e_idx],
                from_end,
                node_stage[u_node],
                float(discharges[e_idx]),
                edge_qlats[e_idx],
                r_sec,
                section_tables,
                section_bins,
            )
            reach_stages[e_idx] = stages
            node_stage[v_node] = z_v
        else:
            grp = open_structures[e_idx - n_reaches]
            node_stage[v_node] = _invert_structure_head(grp, node_stage[u_node], from_end, float(discharges[e_idx]))

    residuals = np.empty(len(chords), dtype=np.float64)
    for m, e_idx in enumerate(chords):
        n_left, n_right = edge_nodes[e_idx]
        q_left = float(discharges[e_idx])
        if e_idx < n_reaches:
            r_sec = reach_sections[e_idx] if reach_sections is not None else None
            q_mid = q_left + 0.5 * float(np.sum(edge_qlats[e_idx]))
            if q_mid >= 0.0:
                stages, z_left_pred = _integrate_reach(
                    reach_cells[e_idx],
                    RIGHT_END,
                    node_stage[n_right],
                    q_left,
                    edge_qlats[e_idx],
                    r_sec,
                    section_tables,
                    section_bins,
                )
                residuals[m] = z_left_pred - node_stage[n_left]
            else:
                stages, z_right_pred = _integrate_reach(
                    reach_cells[e_idx],
                    LEFT_END,
                    node_stage[n_left],
                    q_left,
                    edge_qlats[e_idx],
                    r_sec,
                    section_tables,
                    section_bins,
                )
                residuals[m] = node_stage[n_right] - z_right_pred
            reach_stages[e_idx] = stages
        else:
            grp = open_structures[e_idx - n_reaches]
            z_left_pred = _invert_structure_head(grp, node_stage[n_right], RIGHT_END, q_left)
            residuals[m] = z_left_pred - node_stage[n_left]

    return [s for s in reach_stages if s is not None], residuals


def _tree_discharges(
    reach_nodes: list[tuple[int, int]],
    steps: list[tuple[int, int, int, int]],
    prescribed: dict[int, float],
    lateral: np.ndarray,
) -> np.ndarray:
    """Eliminate flows from leaves to the stage root by signed continuity."""
    balance = dict(prescribed)
    q = np.empty(len(reach_nodes), dtype=np.float64)
    for r, end, parent, child in reversed(steps):
        # Balance stores net supply into the network. The parent receives
        # that supply plus the distributed input, in either orientation.
        supply = balance.get(child, 0.0)
        total = supply + lateral[r]
        q[r] = supply if end == RIGHT_END else -total
        balance[parent] = balance.get(parent, 0.0) + total
    return q


def _solve_discharge_and_stages(
    reach_cells: list[np.ndarray],
    edge_nodes: list[tuple[int, int]],
    stage_root_nodes: dict[int, float],
    resolve_stage_seeds: Any,
    a_eq: np.ndarray,
    b_eq: np.ndarray,
    edge_qlats: list[np.ndarray],
    open_structures: list[_WarmStructureGroup],
    reach_sections: list[np.ndarray | None] | None = None,
    section_tables: np.ndarray | None = None,
    section_bins: np.ndarray | None = None,
) -> tuple[np.ndarray, list[np.ndarray]]:
    n_edges = len(edge_nodes)
    if len(a_eq) == 0:
        rank = 0
        q_part = np.zeros(n_edges, dtype=np.float64)
        vt = np.eye(n_edges, dtype=np.float64)
    else:
        _, singular, vt = np.linalg.svd(a_eq, full_matrices=True)
        tol = max(a_eq.shape) * np.finfo(np.float64).eps * (float(singular[0]) if singular[0] > 0.0 else 1.0)
        rank = int(np.sum(singular > tol))
        q_part, _, _, _ = np.linalg.lstsq(a_eq, b_eq, rcond=None)
        res = float(np.max(np.abs(a_eq @ q_part - b_eq)))
        scale = max(1.0, float(np.max(np.abs(q_part))), float(np.max(np.abs(b_eq))))
        if res > 1e-6 * scale:
            raise ValueError(f"inconsistent steady discharge boundaries (residual {res:.3e})")

    tree_steps, chords = _build_spanning_plan(edge_nodes, stage_root_nodes, q_part, edge_qlats)
    nullity = n_edges - rank
    if nullity == 0:
        stages, _ = _evaluate_spanning_plan(
            tree_steps,
            chords,
            reach_cells,
            edge_nodes,
            resolve_stage_seeds(q_part),
            q_part,
            edge_qlats,
            open_structures,
            reach_sections,
            section_tables,
            section_bins,
        )
        return q_part, stages

    null_basis = vt[rank:]
    if len(chords) != nullity:
        raise ValueError(f"steady stage closure count ({len(chords)}) does not match discharge nullity ({nullity})")

    def solve_with_plan(
        plan_tree: list[tuple[int, int, int, int]],
        plan_chords: list[int],
        alpha_init: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        def residual_vec(alpha: np.ndarray) -> np.ndarray:
            q_trial = q_part + null_basis.T @ alpha
            _, mismatch = _evaluate_spanning_plan(
                plan_tree,
                plan_chords,
                reach_cells,
                edge_nodes,
                resolve_stage_seeds(q_trial),
                q_trial,
                edge_qlats,
                open_structures,
                reach_sections,
                section_tables,
                section_bins,
            )
            return mismatch

        r0 = residual_vec(alpha_init)
        if float(np.max(np.abs(r0))) <= 1e-10:
            return alpha_init, r0

        fit = least_squares(
            residual_vec,
            alpha_init,
            method="trf",
            x_scale="jac",
            ftol=1e-11,
            xtol=1e-11,
            gtol=1e-11,
            max_nfev=250 * (nullity + 1),
        )
        alpha_best = np.asarray(fit.x, dtype=np.float64)
        r_best = np.asarray(fit.fun, dtype=np.float64)

        if nullity == 1 and float(np.max(np.abs(r_best))) > 1e-8:
            q_scale = max(1.0, float(np.max(np.abs(q_part))), float(np.max(np.abs(b_eq))) if len(b_eq) else 1.0)
            null_vec = null_basis[0]
            candidates = [0.0, float(alpha_best[0])]
            for e_idx in range(n_edges):
                if abs(float(null_vec[e_idx])) > 1e-12:
                    candidates.append(float(-q_part[e_idx] / null_vec[e_idx]))
            step = 0.05 * q_scale
            for _ in range(14):
                candidates.extend((-step, step))
                step *= 2.0
            evaluated = sorted({c: float(residual_vec(np.array([c]))[0]) for c in candidates}.items())
            for (a0, v0), (a1, v1) in zip(evaluated[:-1], evaluated[1:]):
                if v0 * v1 <= 0.0:
                    root = float(
                        brentq(lambda c: float(residual_vec(np.array([c]))[0]), a0, a1, xtol=1e-10, rtol=1e-12)
                    )
                    alpha_best = np.array([root], dtype=np.float64)
                    r_best = residual_vec(alpha_best)
                    break

        return alpha_best, r_best

    alpha_opt, res_opt = solve_with_plan(tree_steps, chords, np.zeros(nullity, dtype=np.float64))
    q_opt = q_part + null_basis.T @ alpha_opt
    refined_tree, refined_chords = _build_spanning_plan(edge_nodes, stage_root_nodes, q_opt, edge_qlats)
    if refined_tree != tree_steps:
        alpha_opt, res_opt = solve_with_plan(refined_tree, refined_chords, alpha_opt)
        q_opt = q_part + null_basis.T @ alpha_opt
        tree_steps, chords = refined_tree, refined_chords

    max_res = float(np.max(np.abs(res_opt)))
    if max_res > 1e-3:
        raise ValueError(f"steady network stage closure failed to converge (max residual {max_res:.3e} m)")

    stages, _ = _evaluate_spanning_plan(
        tree_steps,
        chords,
        reach_cells,
        edge_nodes,
        resolve_stage_seeds(q_opt),
        q_opt,
        edge_qlats,
        open_structures,
        reach_sections,
        section_tables,
        section_bins,
    )
    return q_opt, stages


def warm_start_network(network: Network, *, t0: Any = None) -> None:
    """Compute steady GVF stage and discharge for the forcing at `t0` and update `network` initial states in place.

    `t0` defaults to the network's `start_time`, so the steady state belongs to the time the next solve begins at.
    """
    t0_val = network.start_time if t0 is None else coerce_t0_seconds(t0, getattr(network, "epoch", None))
    if not np.isfinite(t0_val):
        raise ValueError(f"t0 must be finite, got {t0}")

    network._validate_ports_assigned()

    all_samples = (
        np.concatenate(network._boundary_samples)
        if network._boundary_samples
        else np.empty(0, dtype=BOUNDARY_SAMPLE_DTYPE)
    )

    total_cells = sum(info.count for info in network._reaches.values())
    cell_q_lat = np.zeros(total_cells, dtype=np.float64)
    for spec in getattr(network, "_lateral_sources", ()):
        raw_val = _evaluate_forcing_at(
            spec.base,
            spec.amplitude,
            spec.start,
            spec.duration,
            spec.first_sample,
            spec.sample_count,
            all_samples,
            t0_val,
        )
        for cell_idx, scale in zip(spec.cells, spec.scales):
            cell_q_lat[cell_idx] += scale * raw_val

    reach_qlats: list[np.ndarray] = []
    q_lat_total = np.empty(len(network._reaches), dtype=np.float64)
    for r_idx, info in enumerate(network._reaches.values()):
        r_qlat = cell_q_lat[info.first : info.first + info.count]
        reach_qlats.append(r_qlat)
        q_lat_total[r_idx] = float(np.sum(r_qlat))

    port_to_reach: dict[int, tuple[int, int]] = {}
    for r_idx, info in enumerate(network._reaches.values()):
        port_to_reach[info.left_port] = (r_idx, LEFT_END)
        port_to_reach[info.right_port] = (r_idx, RIGHT_END)

    port_to_node: dict[int, int] = {}
    next_node = 0
    for p1, p2, p3 in network._junctions:
        port_to_node[p1] = next_node
        port_to_node[p2] = next_node
        port_to_node[p3] = next_node
        next_node += 1
    for up_name, dn_name in getattr(network, "_serial_links", ()):
        port_to_node[network._reaches[up_name].right_port] = next_node
        port_to_node[network._reaches[dn_name].left_port] = next_node
        next_node += 1

    fixed_stage_seeds: dict[int, float] = {}
    dynamic_stage_roots: list[tuple[int, int, int, int, Any]] = []
    rows: list[np.ndarray] = []
    rhs: list[float] = []
    n_reaches = len(network._reaches)
    prescribed: dict[int, float] = {}

    open_structures: list[_WarmStructureGroup] = []
    structure_edges: list[tuple[int, int]] = []
    structure_port_links: list[tuple[int, int, int]] = []
    all_cells = np.concatenate(network._cells) if network._cells else np.empty(0, dtype=CELL_DTYPE)
    all_init = np.concatenate(network._initial) if network._initial else np.empty(0)
    raw_structs = list(getattr(network, "_structures", ()))
    st_idx = 0
    while st_idx < len(raw_structs):
        st0 = raw_structs[st_idx]
        st_end = st_idx + 1
        while (
            st_end < len(raw_structs)
            and raw_structs[st_end].port_a == st0.port_a
            and raw_structs[st_end].port_b == st0.port_b
        ):
            st_end += 1
        cell_a = network._ports[st0.port_a][0]
        cell_b = network._ports[st0.port_b][0]
        members: list[_WarmStructureMember] = []
        any_open = False
        for st in raw_structs[st_idx:st_end]:
            curve_x: np.ndarray | None = None
            curve_y: np.ndarray | None = None
            rtc_x: np.ndarray | None = None
            rtc_y: np.ndarray | None = None
            sensor_mode = 0
            if st.kind == PUMP_STRUCTURE and st.sample_count >= 2:
                span = all_samples[st.first_sample : st.first_sample + st.sample_count]
                curve_x = span["time"]
                curve_y = span["value"]
            if st.sensor_cell != INVALID_SECTION and st.rtc_sample_count >= 2:
                rspan = all_samples[st.rtc_first_sample : st.rtc_first_sample + st.rtc_sample_count]
                rtc_x = rspan["time"]
                rtc_y = rspan["value"]
                if st.sensor_cell == cell_a:
                    sensor_mode = 1
                elif st.sensor_cell == cell_b:
                    sensor_mode = 2
                sc = st.sensor_cell
                c_sc = all_cells[sc]
                h_sc = float(
                    depth_from_total_area(
                        float(all_init[sc]["area"]),
                        float(c_sc["width"]),
                        float(c_sc["side_slope"]),
                        float(c_sc["storage_depth"]),
                        float(c_sc["storage_slope"]),
                    )
                )
                z_sc = float(c_sc["bed"]) + h_sc
                ctrl_t0 = _eval_piecewise_clamped(z_sc, rtc_x, rtc_y)
            elif st.kind == WEIR_STRUCTURE:
                ctrl_t0 = 0.0
            elif st.kind in (CULVERT_STRUCTURE, BRIDGE_STRUCTURE):
                ctrl_t0 = float(st.base)
            elif st.kind == PUMP_STRUCTURE:
                ctrl_t0 = max(
                    0.0,
                    _evaluate_forcing_at(st.base, st.amplitude, st.start, st.duration, 0, 0, all_samples, t0_val),
                )
            else:
                ctrl_t0 = max(
                    0.0,
                    _evaluate_forcing_at(
                        st.base,
                        st.amplitude,
                        st.start,
                        st.duration,
                        st.first_sample,
                        st.sample_count,
                        all_samples,
                        t0_val,
                    ),
                )
            is_closed = (st.kind == GATE_STRUCTURE and ctrl_t0 <= DRY_DEPTH and sensor_mode == 0) or (
                st.kind == PUMP_STRUCTURE and ctrl_t0 <= 0.0 and sensor_mode == 0
            )
            if not is_closed:
                any_open = True
            members.append(
                _WarmStructureMember(
                    kind=st.kind,
                    flags=st.flags,
                    crest=st.crest,
                    width=st.width,
                    cd=st.discharge_coeff,
                    control_t0=ctrl_t0,
                    aux0=st.aux0,
                    aux1=st.aux1,
                    aux2=st.aux2,
                    aux3=st.aux3,
                    aux4=st.aux4,
                    curve_x=curve_x,
                    curve_y=curve_y,
                    rtc_x=rtc_x,
                    rtc_y=rtc_y,
                    sensor_mode=sensor_mode,
                )
            )
        node_a = next_node
        next_node += 1
        node_b = next_node
        next_node += 1
        port_to_node[st0.port_a] = node_a
        port_to_node[st0.port_b] = node_b
        if not any_open:
            prescribed[node_a] = 0.0
            prescribed[node_b] = 0.0
        else:
            e_idx = n_reaches + len(open_structures)
            grp_name = "+".join(st.name for st in raw_structs[st_idx:st_end])
            open_structures.append(_WarmStructureGroup(name=grp_name, members=tuple(members)))
            structure_edges.append((node_a, node_b))
            structure_port_links.append((st0.port_a, st0.port_b, e_idx))
        st_idx = st_end

    for boundary in network._boundaries:
        port, kind_id = boundary[0], boundary[1]
        r_idx, end_id = port_to_reach[port]
        val = _evaluate_boundary_at(boundary, all_samples, t0_val)
        node_id = next_node
        next_node += 1
        port_to_node[port] = node_id
        if kind_id == STAGE_BOUNDARY:
            fixed_stage_seeds[node_id] = val
        elif kind_id == NORMAL_BOUNDARY:
            dynamic_stage_roots.append((node_id, kind_id, r_idx, end_id, val))
        elif kind_id == RATING_BOUNDARY:
            first_s, count_s = boundary[6], boundary[7]
            span = all_samples[first_s : first_s + count_s]
            dynamic_stage_roots.append((node_id, kind_id, r_idx, end_id, (span["time"], span["value"])))
        elif kind_id in (DISCHARGE_BOUNDARY, WALL_BOUNDARY):
            prescribed[node_id] = val if end_id == LEFT_END else -val
        else:
            raise ValueError(f"unsupported boundary kind id {kind_id}")

    stage_root_nodes: dict[int, float] = dict(fixed_stage_seeds)
    for node_id, _, _, _, _ in dynamic_stage_roots:
        stage_root_nodes[node_id] = 0.0

    if not stage_root_nodes:
        raise ValueError("warm_start requires at least one stage boundary (or normal/rating boundary)")

    reach_sections_list: list[np.ndarray | None] | None = None
    section_tables_arr: np.ndarray | None = None
    section_bins_arr: np.ndarray | None = None
    if getattr(network, "_section_tables", None):
        section_tables_arr, section_bins_arr = network._pack_section_tables()
        reach_sections_list = list(network._cell_sections)

    def resolve_stage_seeds(discharges_vec: np.ndarray) -> dict[int, float]:
        seeds = dict(fixed_stage_seeds)
        for node_id, kind_id, r_idx, end_id, payload in dynamic_stage_roots:
            q_out = (
                float(discharges_vec[r_idx]) + float(q_lat_total[r_idx])
                if end_id == RIGHT_END
                else -float(discharges_vec[r_idx])
            )
            if kind_id == NORMAL_BOUNDARY:
                local_idx = -1 if end_id == RIGHT_END else 0
                cell = network._cells[r_idx][local_idx]
                sec_tuple = None
                if reach_sections_list is not None and section_tables_arr is not None and section_bins_arr is not None:
                    r_cs = reach_sections_list[r_idx]
                    if r_cs is not None:
                        cs_row = r_cs[local_idx]
                        tid = int(cs_row["table_id"])
                        if tid != INVALID_SECTION:
                            hdr = section_tables_arr[tid]
                            b_slice = section_bins_arr[
                                int(hdr["bin_offset"]) : int(hdr["bin_offset"]) + int(hdr["bin_count"])
                            ]
                            sec_tuple = (
                                float(hdr["dh"]),
                                b_slice,
                                float(cs_row["n_left"]),
                                float(cs_row["n_main"]),
                                float(cs_row["n_right"]),
                            )
                seeds[node_id] = _normal_stage_for_discharge(cell, float(payload), q_out, section=sec_tuple)
            else:
                z_tbl, q_tbl = payload
                seeds[node_id] = _rating_stage_for_discharge(z_tbl, q_tbl, q_out)
        return seeds

    reach_nodes = [(port_to_node[info.left_port], port_to_node[info.right_port]) for info in network._reaches.values()]
    edge_nodes = reach_nodes + structure_edges
    edge_qlats = reach_qlats + [np.zeros(1, dtype=np.float64) for _ in structure_edges]
    edge_lat_total = np.concatenate((q_lat_total, np.zeros(len(structure_edges), dtype=np.float64)))
    n_edges = len(edge_nodes)

    # A forest with exactly one stage/normal/rating root per component has one
    # non-root node for every edge. Other cases still need the rank check.
    if next_node - len(stage_root_nodes) == n_edges:
        steps, chords = _build_spanning_plan(edge_nodes, stage_root_nodes, np.zeros(n_edges), edge_qlats)
        discharges = _tree_discharges(edge_nodes, steps, prescribed, edge_lat_total)
        reach_stages, _ = _evaluate_spanning_plan(
            steps,
            chords,
            network._cells,
            edge_nodes,
            resolve_stage_seeds(discharges),
            discharges,
            edge_qlats,
            open_structures,
            reach_sections_list,
            section_tables_arr,
            section_bins_arr,
        )
    else:
        # Multiple stage roots and loops require a null-space solve.
        for r_idx, (left, right) in enumerate(reach_nodes):
            for node in (left, right):
                if node in prescribed:
                    row = np.zeros(n_edges, dtype=np.float64)
                    row[r_idx] = 1.0
                    rows.append(row)
                    rhs.append(prescribed[node] if node == left else -prescribed[node] - float(q_lat_total[r_idx]))

        for p1, p2, p3 in network._junctions:
            row = np.zeros(n_edges, dtype=np.float64)
            j_rhs = 0.0
            for port in (p1, p2, p3):
                r_idx, end_id = port_to_reach[port]
                if end_id == RIGHT_END:
                    row[r_idx] += 1.0
                    j_rhs -= float(q_lat_total[r_idx])
                else:
                    row[r_idx] -= 1.0
            rows.append(row)
            rhs.append(j_rhs)

        for up_name, dn_name in getattr(network, "_serial_links", ()):
            up_idx, _ = port_to_reach[network._reaches[up_name].right_port]
            dn_idx, _ = port_to_reach[network._reaches[dn_name].left_port]
            row = np.zeros(n_edges, dtype=np.float64)
            row[up_idx] += 1.0
            row[dn_idx] -= 1.0
            rows.append(row)
            rhs.append(-float(q_lat_total[up_idx]))

        for port_a, port_b, e_idx in structure_port_links:
            for port, s_sign in ((port_a, -1.0), (port_b, 1.0)):
                r_idx, end_id = port_to_reach[port]
                row = np.zeros(n_edges, dtype=np.float64)
                s_rhs = 0.0
                if end_id == RIGHT_END:
                    row[r_idx] += 1.0
                    s_rhs -= float(q_lat_total[r_idx])
                else:
                    row[r_idx] -= 1.0
                row[e_idx] += s_sign
                rows.append(row)
                rhs.append(s_rhs)

        a_eq = np.vstack(rows) if rows else np.empty((0, n_edges), dtype=np.float64)
        b_eq = np.asarray(rhs, dtype=np.float64)
        discharges, reach_stages = _solve_discharge_and_stages(
            network._cells,
            edge_nodes,
            stage_root_nodes,
            resolve_stage_seeds,
            a_eq,
            b_eq,
            edge_qlats,
            open_structures,
            reach_sections_list,
            section_tables_arr,
            section_bins_arr,
        )

    for r_idx, (cells, stages, r_qlat) in enumerate(zip(network._cells, reach_stages, reach_qlats)):
        depth = np.maximum(0.0, stages - cells["bed"])
        areas = total_area_from_depth(
            depth,
            cells["width"],
            cells["side_slope"],
            cells["storage_depth"],
            cells["storage_slope"],
        )
        if reach_sections_list is not None and section_tables_arr is not None and section_bins_arr is not None:
            r_cs = reach_sections_list[r_idx]
            if r_cs is not None:
                for ci in range(len(cells)):
                    tid = int(r_cs["table_id"][ci])
                    if tid != INVALID_SECTION:
                        hdr = section_tables_arr[tid]
                        b_slice = section_bins_arr[
                            int(hdr["bin_offset"]) : int(hdr["bin_offset"]) + int(hdr["bin_count"])
                        ]
                        areas[ci] = float(section_area_from_depth(np.array([depth[ci]]), float(hdr["dh"]), b_slice)[0])
        network._initial[r_idx]["area"] = areas
        network._initial[r_idx]["discharge"] = _reach_cell_discharges(float(discharges[r_idx]), r_qlat)
