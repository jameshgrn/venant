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
    CELL_DTYPE,
    DISCHARGE_BOUNDARY,
    DRY_DEPTH,
    GATE_STRUCTURE,
    GRAVITY,
    LEFT_END,
    NORMAL_BOUNDARY,
    RATING_BOUNDARY,
    RIGHT_END,
    STAGE_BOUNDARY,
    TIDE_GATE_STRUCTURE,
    WALL_BOUNDARY,
    _check_status,
    _data_ptr,
    _get_library,
    total_area_from_depth,
)
from ._time import coerce_t0_seconds

if TYPE_CHECKING:
    from . import Network

__all__ = [
    "FittedSection",
    "fit_transect",
    "transect_properties",
    "warm_start_network",
]

_STAGE_FIT_SAMPLES = 32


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


def _normal_stage_for_discharge(cell: np.void, slope: float, q_out: float) -> float:
    bed = float(cell["bed"])
    if q_out <= 0.0:
        return bed
    manning = float(cell["manning"])
    if manning <= 0.0 or slope <= 0.0:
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


def _structure_discharge(
    kind: int,
    crest: float,
    width: float,
    cd: float,
    opening: float,
    za: float,
    zb: float,
) -> float:
    h1 = max(0.0, za - crest)
    h2 = max(0.0, zb - crest)
    hu = max(h1, h2)
    if hu <= DRY_DEPTH:
        return 0.0
    if kind == GATE_STRUCTURE and opening <= DRY_DEPTH:
        return 0.0
    if kind == TIDE_GATE_STRUCTURE and za <= zb:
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
    q_weir = (2.0 / 3.0) * cd * sqrt2g * width * hu_32 * sub_factor
    use_orifice = kind == GATE_STRUCTURE or (kind == TIDE_GATE_STRUCTURE and opening > DRY_DEPTH)
    if use_orifice and hu > opening:
        w_orif = _smoothstep01((hu / opening - 1.0) * 4.0)
        dh_signed = (h1 - h2 * _smoothstep01(h2 / opening)) if h1 >= h2 else -(h2 - h1 * _smoothstep01(h1 / opening))
        eps_h = 0.01 * max(hu, 0.05)
        dh_reg = dh_signed / float(np.sqrt(np.sqrt(dh_signed * dh_signed + eps_h * eps_h)))
        q_orif = cd * width * opening * sqrt2g * dh_reg
        return (1.0 - w_orif) * q_weir + w_orif * q_orif
    return q_weir


def _invert_structure_head(
    kind: int,
    name: str,
    crest: float,
    width: float,
    cd: float,
    opening: float,
    z_known: float,
    from_end: int,
    q_ab: float,
) -> float:
    if abs(q_ab) <= 1e-12:
        return z_known
    if kind == TIDE_GATE_STRUCTURE and q_ab < -1e-12:
        raise ValueError(f"warm_start tide gate {name!r} blocks reverse steady flow ({q_ab:.3g} m^3/s)")
    if kind == GATE_STRUCTURE and opening <= DRY_DEPTH:
        raise ValueError(f"warm_start closed gate {name!r} cannot convey steady flow ({q_ab:.3g} m^3/s)")

    if from_end == RIGHT_END:
        zb = z_known
        if q_ab > 0.0:
            lo = max(crest, zb)
            hi = lo + 1.0
            while _structure_discharge(kind, crest, width, cd, opening, hi, zb) < q_ab:
                hi += hi - lo
                if hi - lo > 1e6:
                    raise ValueError(f"warm_start failed to bracket headwater at structure {name!r}")
            return float(
                brentq(
                    lambda za: _structure_discharge(kind, crest, width, cd, opening, za, zb) - q_ab,
                    lo,
                    hi,
                    xtol=1e-12,
                    rtol=1e-12,
                )
            )
        q_min = _structure_discharge(kind, crest, width, cd, opening, crest, zb)
        if q_min > q_ab + 1e-9 * abs(q_ab):
            raise ValueError(f"warm_start tailwater at structure {name!r} cannot supply reverse flow {q_ab:.3g} m^3/s")
        if abs(q_min - q_ab) <= 1e-9 * abs(q_ab):
            return crest
        return float(
            brentq(
                lambda za: _structure_discharge(kind, crest, width, cd, opening, za, zb) - q_ab,
                crest,
                zb,
                xtol=1e-12,
                rtol=1e-12,
            )
        )

    za = z_known
    if q_ab > 0.0:
        q_max = _structure_discharge(kind, crest, width, cd, opening, za, crest)
        if q_max < q_ab - 1e-9 * abs(q_ab):
            raise ValueError(f"warm_start headwater at structure {name!r} cannot pass steady flow {q_ab:.3g} m^3/s")
        if abs(q_max - q_ab) <= 1e-9 * abs(q_ab):
            return crest
        return float(
            brentq(
                lambda zb: _structure_discharge(kind, crest, width, cd, opening, za, zb) - q_ab,
                crest,
                za,
                xtol=1e-12,
                rtol=1e-12,
            )
        )
    lo = max(crest, za)
    hi = lo + 1.0
    while _structure_discharge(kind, crest, width, cd, opening, za, hi) > q_ab:
        hi += hi - lo
        if hi - lo > 1e6:
            raise ValueError(f"warm_start failed to bracket tailwater at structure {name!r}")
    return float(
        brentq(
            lambda zb: _structure_discharge(kind, crest, width, cd, opening, za, zb) - q_ab,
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
) -> tuple[np.ndarray, float]:
    cells = np.ascontiguousarray(cells, dtype=CELL_DTYPE)
    if cells.ndim != 1 or r_qlat.shape != cells.shape:
        raise ValueError("one lateral flow is required per cell")
    q = np.ascontiguousarray(_reach_cell_discharges(q_left, r_qlat), dtype=np.float64)
    stages = np.empty(len(cells), dtype=np.float64)
    far = ctypes.c_double()
    err = ctypes.create_string_buffer(_ERR_BUF_CAP)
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
    open_structures: list[tuple[int, str, float, float, float, float]] | tuple[()] = (),
) -> tuple[list[np.ndarray], np.ndarray]:
    n_reaches = len(reach_cells)
    node_stage: dict[int, float] = dict(stage_seeds)
    reach_stages: list[np.ndarray | None] = [None] * n_reaches

    for e_idx, from_end, u_node, v_node in tree_steps:
        if e_idx < n_reaches:
            stages, z_v = _integrate_reach(
                reach_cells[e_idx], from_end, node_stage[u_node], float(discharges[e_idx]), edge_qlats[e_idx]
            )
            reach_stages[e_idx] = stages
            node_stage[v_node] = z_v
        else:
            kind, name, crest, width, cd, opening = open_structures[e_idx - n_reaches]
            node_stage[v_node] = _invert_structure_head(
                kind, name, crest, width, cd, opening, node_stage[u_node], from_end, float(discharges[e_idx])
            )

    residuals = np.empty(len(chords), dtype=np.float64)
    for m, e_idx in enumerate(chords):
        n_left, n_right = edge_nodes[e_idx]
        q_left = float(discharges[e_idx])
        if e_idx < n_reaches:
            q_mid = q_left + 0.5 * float(np.sum(edge_qlats[e_idx]))
            if q_mid >= 0.0:
                stages, z_left_pred = _integrate_reach(
                    reach_cells[e_idx], RIGHT_END, node_stage[n_right], q_left, edge_qlats[e_idx]
                )
                residuals[m] = z_left_pred - node_stage[n_left]
            else:
                stages, z_right_pred = _integrate_reach(
                    reach_cells[e_idx], LEFT_END, node_stage[n_left], q_left, edge_qlats[e_idx]
                )
                residuals[m] = node_stage[n_right] - z_right_pred
            reach_stages[e_idx] = stages
        else:
            kind, name, crest, width, cd, opening = open_structures[e_idx - n_reaches]
            z_left_pred = _invert_structure_head(
                kind, name, crest, width, cd, opening, node_stage[n_right], RIGHT_END, q_left
            )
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
    open_structures: list[tuple[int, str, float, float, float, float]],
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
    )
    return q_opt, stages


def warm_start_network(network: Network, *, t0: Any = 0.0) -> None:
    """Compute steady GVF stage and discharge and update `network` initial states in place."""
    t0_val = coerce_t0_seconds(t0, getattr(network, "epoch", None))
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

    open_structures: list[tuple[int, str, float, float, float, float]] = []
    structure_edges: list[tuple[int, int]] = []
    structure_port_links: list[tuple[int, int, int]] = []
    for st in getattr(network, "_structures", ()):
        opening_t0 = (
            0.0
            if st.kind == 0
            else max(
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
        )
        node_a = next_node
        next_node += 1
        node_b = next_node
        next_node += 1
        port_to_node[st.port_a] = node_a
        port_to_node[st.port_b] = node_b
        if st.kind == GATE_STRUCTURE and opening_t0 <= DRY_DEPTH:
            prescribed[node_a] = 0.0
            prescribed[node_b] = 0.0
        else:
            e_idx = n_reaches + len(open_structures)
            open_structures.append((st.kind, st.name, st.crest, st.width, st.discharge_coeff, opening_t0))
            structure_edges.append((node_a, node_b))
            structure_port_links.append((st.port_a, st.port_b, e_idx))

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

    def resolve_stage_seeds(discharges_vec: np.ndarray) -> dict[int, float]:
        seeds = dict(fixed_stage_seeds)
        for node_id, kind_id, r_idx, end_id, payload in dynamic_stage_roots:
            q_out = (
                float(discharges_vec[r_idx]) + float(q_lat_total[r_idx])
                if end_id == RIGHT_END
                else -float(discharges_vec[r_idx])
            )
            if kind_id == NORMAL_BOUNDARY:
                cell = network._cells[r_idx][-1 if end_id == RIGHT_END else 0]
                seeds[node_id] = _normal_stage_for_discharge(cell, float(payload), q_out)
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
        )

    for r_idx, (cells, stages, r_qlat) in enumerate(zip(network._cells, reach_stages, reach_qlats)):
        depth = np.maximum(0.0, stages - cells["bed"])
        network._initial[r_idx]["area"] = total_area_from_depth(
            depth,
            cells["width"],
            cells["side_slope"],
            cells["storage_depth"],
            cells["storage_slope"],
        )
        network._initial[r_idx]["discharge"] = _reach_cell_discharges(float(discharges[r_idx]), r_qlat)
