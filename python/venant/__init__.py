"""Pythonic NumPy/ctypes interface to the 1D Saint-Venant hydrodynamic solver."""

from __future__ import annotations

from dataclasses import dataclass, replace
from importlib.metadata import PackageNotFoundError, version as _package_version
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from ._adjoint import VJPResult, case_value_and_grad, case_vjp, ensemble_vjp, network_vjp, value_and_grad
from ._bundle import load_network, save_network, schema_spec
from ._core import (
    AUTO_GPU_MIN_CELLS,
    BOUNDARY_DTYPE,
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
    JUNCTION_DTYPE,
    LATERAL_SOURCE_DTYPE,
    LEFT_END,
    LINKS_DTYPE,
    NORMAL_BOUNDARY,
    PORT_BIT,
    PORT_DTYPE,
    PUMP_STRUCTURE,
    RATING_BOUNDARY,
    RIGHT_END,
    SAMPLE_DTYPE,
    SECTION_BIN_DTYPE,
    SECTION_GRAD_DTYPE,
    SECTION_TABLE_DTYPE,
    STAGE_BOUNDARY,
    STATE_DTYPE,
    STORAGE_CELL_DTYPE,
    STORAGE_LAW_BREACH,
    STORAGE_LAW_CULVERT,
    STORAGE_LAW_ORIFICE,
    STORAGE_LAW_WEIR,
    STORAGE_LINK_BASIN,
    STORAGE_LINK_DTYPE,
    STORAGE_LINK_GRAD_DTYPE,
    STORAGE_LINK_RIVER,
    STORAGE_SAMPLE_DTYPE,
    STRUCTURE_DTYPE,
    STRUCTURE_FLAG_CIRCULAR,
    STRUCTURE_GRAD_DTYPE,
    TIDE_GATE_STRUCTURE,
    WALL_BOUNDARY,
    WEIR_STRUCTURE,
    Backend,
    Case,
    GaugeLocation,
    GaugeStation,
    Profile,
    Result,
    Scheme,
    backends,
    doctor,
    resolve_backend,
    sample_times,
    solve,
    total_area_from_depth,
)
from ._diagnostics import Diagnostic, inspect_network
from ._ensemble import EnsembleResult, solve_ensemble, sweep_ensemble
from ._hydraulics import (
    CrossSection,
    FittedSection,
    StorageCurve,
    fit_transect,
    transect_properties,
    warm_start_network,
)
from ._hydrography import decompose_macro_edges
from ._time import coerce_duration_seconds, coerce_series_times, coerce_t0_seconds, parse_epoch

if TYPE_CHECKING:
    import pyarrow as pa

try:
    __version__ = _package_version("venant")
except PackageNotFoundError:
    __version__ = "0+unknown"

__all__ = [
    "__version__",
    "Backend",
    "Scheme",
    "VJPResult",
    "case_value_and_grad",
    "case_vjp",
    "ensemble_vjp",
    "value_and_grad",
    "AUTO_GPU_MIN_CELLS",
    "BOUNDARY_DTYPE",
    "BOUNDARY_SAMPLE_DTYPE",
    "BRIDGE_STRUCTURE",
    "CELL_DTYPE",
    "CELL_SECTION_DTYPE",
    "CULVERT_STRUCTURE",
    "CrossSection",
    "DISCHARGE_BOUNDARY",
    "DRY_DEPTH",
    "GATE_STRUCTURE",
    "GRAVITY",
    "INVALID_SECTION",
    "JUNCTION_DTYPE",
    "LATERAL_SOURCE_DTYPE",
    "LEFT_END",
    "LINKS_DTYPE",
    "NORMAL_BOUNDARY",
    "PORT_BIT",
    "PORT_DTYPE",
    "PUMP_STRUCTURE",
    "RATING_BOUNDARY",
    "RIGHT_END",
    "SAMPLE_DTYPE",
    "SECTION_BIN_DTYPE",
    "SECTION_GRAD_DTYPE",
    "SECTION_TABLE_DTYPE",
    "STAGE_BOUNDARY",
    "STATE_DTYPE",
    "STORAGE_CELL_DTYPE",
    "STORAGE_LAW_BREACH",
    "STORAGE_LAW_CULVERT",
    "STORAGE_LAW_ORIFICE",
    "STORAGE_LAW_WEIR",
    "STORAGE_LINK_BASIN",
    "STORAGE_LINK_DTYPE",
    "STORAGE_LINK_GRAD_DTYPE",
    "STORAGE_LINK_RIVER",
    "STORAGE_SAMPLE_DTYPE",
    "STRUCTURE_DTYPE",
    "STRUCTURE_FLAG_CIRCULAR",
    "STRUCTURE_GRAD_DTYPE",
    "StorageCurve",
    "TIDE_GATE_STRUCTURE",
    "WALL_BOUNDARY",
    "WEIR_STRUCTURE",
    "Case",
    "Diagnostic",
    "EnsembleResult",
    "FittedSection",
    "GaugeLocation",
    "GaugeStation",
    "Network",
    "Profile",
    "Result",
    "backends",
    "decompose_macro_edges",
    "doctor",
    "fit_transect",
    "inspect_network",
    "load_network",
    "resolve_backend",
    "sample_times",
    "save_network",
    "schema_spec",
    "solve",
    "solve_ensemble",
    "sweep_ensemble",
    "total_area_from_depth",
    "transect_properties",
    "warm_start_network",
]

ReachEnd = Literal["left", "right"]
BoundaryKind = Literal["stage", "discharge"]


@dataclass(frozen=True, slots=True)
class _ReachInfo:
    first: int
    count: int
    left_port: int
    right_port: int
    length: float
    centers: np.ndarray


@dataclass(frozen=True, slots=True)
class _GaugeSpec:
    """A gauge at a distance along a reach, read from the one or two cells whose centres bracket it.

    Stage is linear between the bracketing cell centres (`weight` toward `right_cell`). Discharge is
    the face mass flux linear between the faces of the bracketing cell that contains the gauge
    (`right_cell` when `in_right`). Each raw gauge carries the gauge's position in its own cell, at the
    nearer face when the gauge lies outside that cell.
    """

    name: str
    reach: str
    distance_m: float
    left_cell: int
    right_cell: int | None
    weight: float
    left_position: float
    right_position: float
    in_right: bool


@dataclass(frozen=True, slots=True)
class _LateralSpec:
    name: str
    reach: str
    start_m: float
    end_m: float
    is_point: bool
    per_meter: bool
    base: float
    amplitude: float
    start: float
    duration: float
    first_sample: int
    sample_count: int
    cells: tuple[int, ...]
    scales: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class _StructureSpec:
    name: str
    port_a: int
    port_b: int
    kind: int
    crest: float
    width: float
    discharge_coeff: float
    base: float
    amplitude: float
    start: float
    duration: float
    first_sample: int
    sample_count: int
    sensor_cell: int = INVALID_SECTION
    sensor_reach: str | None = None
    sensor_distance_m: float | None = None
    rtc_first_sample: int = 0
    rtc_sample_count: int = 0
    flags: int = 0
    aux0: float = 0.0
    aux1: float = 0.0
    aux2: float = 0.0
    aux3: float = 0.0
    aux4: float = 0.0


@dataclass(frozen=True, slots=True)
class _StorageCellSpec:
    name: str
    first_sample: int
    sample_count: int
    initial_volume: float
    rainfall: float


@dataclass(frozen=True, slots=True)
class _StorageLinkSpec:
    name: str
    mode: int
    law: int
    source_idx: int
    target_idx: int
    reach_name: str | None
    distance_m: float | None
    start_m: float | None
    end_m: float | None
    source_storage_name: str | None
    target_storage_name: str
    crest: float
    width: float
    discharge_coeff: float
    aux0: float
    aux1: float
    aux2: float
    aux3: float
    cells: tuple[int, ...] = ()
    widths: tuple[float, ...] = ()


def _lerp_scalar(left_val: float, right_val: float, weight: float) -> float:
    return right_val if weight == 1.0 else left_val + weight * (right_val - left_val)


def _epochs_match(first: np.datetime64 | None, second: np.datetime64 | None) -> bool:
    if first is None or second is None:
        return first is None and second is None
    return bool(first == second)


def _shift_time_origin(
    boundaries: np.ndarray,
    boundary_samples: np.ndarray,
    sources: np.ndarray,
    structures: np.ndarray,
    storage_links: np.ndarray,
    origin: float,
) -> None:
    """Rewrite every time coordinate of freshly assembled case tables relative to `origin`, in place.

    Pulse starts, series sample times, and breach start times move; sample values and their order do not, so
    gradients with respect to series values keep their indexing. Rating, pump head, sensor control, and storage
    curves share the sample table but hold no times and stay as they are.
    """
    boundaries["start"] -= origin
    sources["start"] -= origin
    structures["start"] -= origin
    storage_links["aux2"][storage_links["law"] == STORAGE_LAW_BREACH] -= origin

    boundary_series = (boundaries["sample_count"] > 0) & (boundaries["kind"] != RATING_BOUNDARY)
    source_series = sources["sample_count"] > 0
    opening_series = (structures["sample_count"] > 0) & (structures["kind"] != PUMP_STRUCTURE)
    # A lateral source spread over several cells has one row per cell, all pointing at one span.
    series_spans: set[tuple[int, int]] = set()
    for rows, is_series in ((boundaries, boundary_series), (sources, source_series), (structures, opening_series)):
        series_spans.update(zip(rows["first_sample"][is_series].tolist(), rows["sample_count"][is_series].tolist()))
    for first, count in series_spans:
        boundary_samples["time"][first : first + count] -= origin


def _cell_position(info: _ReachInfo, dx: np.ndarray, j: int, distance: float) -> float:
    """Where a gauge at `distance` sits in local cell `j`: 0.5 at its centre, the nearer face outside it."""
    if distance >= info.length:
        return 1.0
    return float(min(1.0, max(0.0, 0.5 + (distance - info.centers[j]) / dx[j])))


def _lerp_gauge_series(
    values: np.ndarray,
    left_idx: np.ndarray,
    right_idx: np.ndarray,
    weights: np.ndarray,
) -> np.ndarray:
    a = values[:, left_idx]
    b = values[:, right_idx]
    return np.where(weights == 1.0, b, a + weights * (b - a))


def _build_gauge_stations(
    gauges: list[_GaugeSpec],
    cells: np.ndarray,
    cell_sections: np.ndarray | None = None,
    section_tables: np.ndarray | None = None,
    section_bins: np.ndarray | None = None,
) -> tuple[GaugeStation, ...]:
    has_sec = (
        cell_sections is not None
        and len(cell_sections) == len(cells)
        and section_tables is not None
        and len(section_tables) > 0
        and section_bins is not None
        and len(section_bins) > 0
    )

    def _station(g: _GaugeSpec) -> GaugeStation:
        sec_dh = 0.0
        sec_b = None
        nl = nm = nr = 0.0
        if has_sec and cell_sections is not None and section_tables is not None and section_bins is not None:
            ref_idx = g.left_cell if (g.right_cell is None or g.weight < 0.5) else g.right_cell
            tid = int(cell_sections["table_id"][ref_idx])
            if tid != INVALID_SECTION and tid < len(section_tables):
                hdr = section_tables[tid]
                sec_dh = float(hdr["dh"])
                sec_b = section_bins[int(hdr["bin_offset"]) : int(hdr["bin_offset"]) + int(hdr["bin_count"])].copy()
                if g.right_cell is not None and int(cell_sections["table_id"][g.right_cell]) == int(
                    cell_sections["table_id"][g.left_cell]
                ):
                    nl = _lerp_scalar(
                        float(cell_sections["n_left"][g.left_cell]),
                        float(cell_sections["n_left"][g.right_cell]),
                        g.weight,
                    )
                    nm = _lerp_scalar(
                        float(cell_sections["n_main"][g.left_cell]),
                        float(cell_sections["n_main"][g.right_cell]),
                        g.weight,
                    )
                    nr = _lerp_scalar(
                        float(cell_sections["n_right"][g.left_cell]),
                        float(cell_sections["n_right"][g.right_cell]),
                        g.weight,
                    )
                else:
                    nl = float(cell_sections["n_left"][ref_idx])
                    nm = float(cell_sections["n_main"][ref_idx])
                    nr = float(cell_sections["n_right"][ref_idx])
        return GaugeStation(
            name=g.name,
            bed_m=(
                float(cells["bed"][g.left_cell])
                if g.right_cell is None
                else _lerp_scalar(float(cells["bed"][g.left_cell]), float(cells["bed"][g.right_cell]), g.weight)
            ),
            width_m=(
                float(cells["width"][g.left_cell])
                if g.right_cell is None
                else _lerp_scalar(float(cells["width"][g.left_cell]), float(cells["width"][g.right_cell]), g.weight)
            ),
            side_slope=(
                float(cells["side_slope"][g.left_cell])
                if g.right_cell is None
                else _lerp_scalar(
                    float(cells["side_slope"][g.left_cell]), float(cells["side_slope"][g.right_cell]), g.weight
                )
            ),
            location=GaugeLocation(reach=g.reach, distance_m=g.distance_m),
            storage_depth_m=(
                float(cells["storage_depth"][g.left_cell])
                if g.right_cell is None
                else _lerp_scalar(
                    float(cells["storage_depth"][g.left_cell]), float(cells["storage_depth"][g.right_cell]), g.weight
                )
            ),
            storage_slope=(
                float(cells["storage_slope"][g.left_cell])
                if g.right_cell is None
                else _lerp_scalar(
                    float(cells["storage_slope"][g.left_cell]), float(cells["storage_slope"][g.right_cell]), g.weight
                )
            ),
            section_dh=sec_dh,
            section_bins=sec_b,
            n_left=nl,
            n_main=nm,
            n_right=nr,
        )

    return tuple(_station(g) for g in gauges)


def _interpolate_gauge_outputs(
    gauges: list[_GaugeSpec],
    raw_stage: np.ndarray,
    raw_discharge: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Stage linear between each gauge's bracketing cell centres, discharge from the cell that holds the gauge."""
    stage = np.ascontiguousarray(raw_stage, dtype=np.float64)
    discharge = np.ascontiguousarray(raw_discharge, dtype=np.float64)
    if not gauges or not any(g.right_cell is not None for g in gauges):
        return stage, discharge
    left_idx = np.empty(len(gauges), dtype=np.intp)
    right_idx = np.empty(len(gauges), dtype=np.intp)
    weights = np.empty(len(gauges), dtype=np.float64)
    cursor = 0
    for i, g in enumerate(gauges):
        left_idx[i] = cursor
        if g.right_cell is None:
            right_idx[i] = cursor
            weights[i] = 0.0
            cursor += 1
        else:
            right_idx[i] = cursor + 1
            weights[i] = g.weight
            cursor += 2
    flow_idx = np.where([g.in_right for g in gauges], right_idx, left_idx)
    return _lerp_gauge_series(stage, left_idx, right_idx, weights), np.ascontiguousarray(discharge[:, flow_idx])


class Network:
    """Builder for multi-reach river networks with junctions, boundaries, and gauges."""

    def __init__(self, *, epoch: Any = None) -> None:
        self.epoch: np.datetime64 | None = parse_epoch(epoch) if epoch is not None else None
        self._reaches: dict[str, _ReachInfo] = {}
        self._reach_indices: dict[str, int] = {}
        self._cells: list[np.ndarray] = []
        self._initial: list[np.ndarray] = []
        self._links: list[np.ndarray] = []
        self._ports: list[tuple[int, int]] = []
        self._serial_links: list[tuple[str, str]] = []
        self._junctions: list[tuple[int, int, int]] = []
        self._boundaries: list[tuple[int, int, float, float, float, float, int, int]] = []
        self._boundary_samples: list[np.ndarray] = []
        self._boundary_sample_count = 0
        self._assigned_ports: set[int] = set()
        self._gauges: list[_GaugeSpec] = []
        self._gauge_names: set[str] = set()
        self._lateral_sources: list[_LateralSpec] = []
        self._lateral_names: set[str] = set()
        self._structures: list[_StructureSpec] = []
        self._structure_names: set[str] = set()
        self._structure_pairs: set[tuple[int, int]] = set()
        self._section_tables: list[CrossSection] = []
        self._section_id_map: dict[int, int] = {}
        self._cell_sections: list[np.ndarray | None] = []
        self._storage_cells: list[_StorageCellSpec] = []
        self._storage_cell_map: dict[str, int] = {}
        self._storage_links: list[_StorageLinkSpec] = []
        self._storage_link_names: set[str] = set()
        self._cell_count = 0
        self._start_time = 0.0

    @property
    def start_time(self) -> float:
        """Model time in seconds at which the initial state applies and the next solve begins.

        It is 0 for a newly built network. Only `set_state_from_result` moves it.
        """
        return self._start_time

    def _register_section(self, sec: CrossSection) -> int:
        key = id(sec)
        existing = self._section_id_map.get(key)
        if existing is not None:
            return existing
        tid = len(self._section_tables)
        self._section_tables.append(sec)
        self._section_id_map[key] = tid
        return tid

    def _pack_section_tables(self) -> tuple[np.ndarray, np.ndarray]:
        if not self._section_tables:
            return np.empty(0, dtype=SECTION_TABLE_DTYPE), np.empty(0, dtype=SECTION_BIN_DTYPE)
        headers = np.empty(len(self._section_tables), dtype=SECTION_TABLE_DTYPE)
        bin_chunks: list[np.ndarray] = []
        offset = 0
        for i, sec in enumerate(self._section_tables):
            n_bins = len(sec.bins)
            headers[i] = (offset, n_bins, sec.dh, 1.0 / sec.dh)
            bin_chunks.append(sec.bins)
            offset += n_bins
        return headers, np.concatenate(bin_chunks)

    def add_reach(
        self,
        name: str,
        *,
        dx,
        bed,
        width=None,
        side_slope=0.0,
        manning=None,
        storage_depth=0.0,
        storage_slope=0.0,
        section: Any = None,
        n_left=None,
        n_main=None,
        n_right=None,
        initial_stage=None,
        initial_area=None,
        initial_discharge=0.0,
        cells: int | None = None,
    ) -> None:
        """Append a reach with scalar or per-cell 1D hydraulic geometry and initial state."""
        if not name or name in self._reaches:
            raise ValueError(f"invalid or duplicate reach name {name!r}")
        if (initial_stage is None) == (initial_area is None):
            raise ValueError("specify exactly one of initial_stage or initial_area")
        if section is None and width is None:
            raise ValueError(f"reach {name!r} requires either width=... or section=...")

        sec_list: list[CrossSection] | None = None
        sec_single: CrossSection | None = None
        if section is not None:
            if isinstance(section, CrossSection):
                sec_single = section
            elif (
                isinstance(section, (list, tuple))
                and len(section) > 0
                and all(isinstance(s, CrossSection) for s in section)
            ):
                sec_list = list(section)
            else:
                raise ValueError(f"section in reach {name!r} must be a CrossSection or non-empty sequence of them")
        else:
            if n_left is not None or n_main is not None or n_right is not None:
                raise ValueError(f"n_left/n_main/n_right in reach {name!r} require section=...")

        raw_inputs: dict[str, Any] = {
            "dx": dx,
            "bed": bed,
            "side_slope": side_slope,
            "storage_depth": storage_depth,
            "storage_slope": storage_slope,
            "initial_discharge": initial_discharge,
            "initial_stage" if initial_stage is not None else "initial_area": (
                initial_stage if initial_stage is not None else initial_area
            ),
        }
        if width is not None:
            raw_inputs["width"] = width
        if manning is not None:
            raw_inputs["manning"] = manning
        if n_left is not None:
            raw_inputs["n_left"] = n_left
        if n_main is not None:
            raw_inputs["n_main"] = n_main
        if n_right is not None:
            raw_inputs["n_right"] = n_right

        arrays: dict[str, np.ndarray] = {}
        lengths: set[int] = set()
        if sec_list is not None:
            lengths.add(len(sec_list))
        for key, value in raw_inputs.items():
            arr = np.asarray(value, dtype=np.float64)
            if arr.ndim > 1:
                raise ValueError(f"{key} in reach {name!r} must be scalar or 1D, got shape {arr.shape}")
            if arr.ndim == 1:
                lengths.add(arr.shape[0])
            arrays[key] = arr

        if len(lengths) > 1:
            raise ValueError(f"inconsistent 1D array lengths in reach {name!r}: {sorted(lengths)}")
        if lengths:
            count = next(iter(lengths))
            if cells is not None and cells != count:
                raise ValueError(f"cells={cells} does not match 1D array length {count} in reach {name!r}")
        else:
            if cells is None:
                raise ValueError(
                    f"cannot infer cell count in reach {name!r}; pass cells=... when all inputs are scalar"
                )
            count = int(cells)
        if count < 1:
            raise ValueError(f"reach {name!r} needs at least 1 cell, got {count}")

        bc = {key: np.broadcast_to(arr, (count,)) for key, arr in arrays.items()}
        for key, arr in bc.items():
            if not np.isfinite(arr).all():
                raise ValueError(f"{key} in reach {name!r} must be finite")

        dx_arr = bc["dx"]
        bed_arr = bc["bed"]
        side_arr = bc["side_slope"]
        s_depth_arr = bc["storage_depth"]
        s_slope_arr = bc["storage_slope"]
        q_arr = bc["initial_discharge"]

        cs_rec: np.ndarray | None = None
        if section is not None:
            per_cell_secs = [sec_single] * count if sec_single is not None else sec_list
            assert per_cell_secs is not None
            cs_rec = np.empty(count, dtype=CELL_SECTION_DTYPE)
            default_w = np.empty(count, dtype=np.float64)
            default_nl = np.empty(count, dtype=np.float64)
            default_nm = np.empty(count, dtype=np.float64)
            default_nr = np.empty(count, dtype=np.float64)
            for idx_c, sec_c in enumerate(per_cell_secs):
                tid = self._register_section(sec_c)
                cs_rec["table_id"][idx_c] = tid
                cs_rec["reserved"][idx_c] = 0
                default_w[idx_c] = max(1e-3, float(sec_c.top_width(0.5 * sec_c.max_depth_m)))
                default_nl[idx_c] = sec_c.n_left
                default_nm[idx_c] = sec_c.n_main
                default_nr[idx_c] = sec_c.n_right
            nl_arr = bc["n_left"] if "n_left" in bc else default_nl
            nm_arr = bc["n_main"] if "n_main" in bc else (bc["manning"] if "manning" in bc else default_nm)
            nr_arr = bc["n_right"] if "n_right" in bc else default_nr
            if (nl_arr < 0.0).any() or (nm_arr < 0.0).any() or (nr_arr < 0.0).any():
                raise ValueError(f"zone Manning values in reach {name!r} must be non-negative")
            any_visc = (nl_arr > 0.0) | (nm_arr > 0.0) | (nr_arr > 0.0)
            if (any_visc & ~((nl_arr > 0.0) & (nm_arr > 0.0) & (nr_arr > 0.0))).any():
                raise ValueError(f"reach {name!r} requires all zone Manning values > 0 (or all 0 for frictionless)")
            cs_rec["n_left"] = nl_arr
            cs_rec["n_main"] = nm_arr
            cs_rec["n_right"] = nr_arr
            width_arr = bc["width"] if "width" in bc else default_w
            manning_arr = bc["manning"] if "manning" in bc else nm_arr
        else:
            width_arr = bc["width"]
            manning_arr = bc["manning"] if "manning" in bc else np.zeros(count, dtype=np.float64)

        if (dx_arr <= 0.0).any():
            raise ValueError(f"dx in reach {name!r} must be positive")
        if (width_arr <= 0.0).any():
            raise ValueError(f"width in reach {name!r} must be positive")
        if (side_arr < 0.0).any():
            raise ValueError(f"side_slope in reach {name!r} must be non-negative")
        if (manning_arr < 0.0).any():
            raise ValueError(f"manning in reach {name!r} must be non-negative")
        if (s_depth_arr < 0.0).any():
            raise ValueError(f"storage_depth in reach {name!r} must be non-negative")
        if (s_slope_arr < 0.0).any():
            raise ValueError(f"storage_slope in reach {name!r} must be non-negative")

        if initial_stage is not None:
            stage_arr = bc["initial_stage"]
            if (stage_arr < bed_arr).any():
                raise ValueError(f"initial_stage in reach {name!r} must be >= bed")
            depth = stage_arr - bed_arr
            if section is not None:
                if sec_single is not None:
                    area_arr = sec_single.area(depth)
                else:
                    assert sec_list is not None
                    area_arr = np.array([float(s.area(d)) for s, d in zip(sec_list, depth)], dtype=np.float64)
            else:
                area_arr = total_area_from_depth(depth, width_arr, side_arr, s_depth_arr, s_slope_arr)
        else:
            area_arr = bc["initial_area"]
            if (area_arr < 0.0).any():
                raise ValueError(f"initial_area in reach {name!r} must be non-negative")

        if ((area_arr == 0.0) & (q_arr != 0.0)).any():
            raise ValueError(f"dry cells in reach {name!r} must have zero initial_discharge")

        first = self._cell_count
        left_port = len(self._ports)
        right_port = left_port + 1
        self._ports.append((first, LEFT_END))
        self._ports.append((first + count - 1, RIGHT_END))

        cells_rec = np.empty(count, dtype=CELL_DTYPE)
        cells_rec["bed"] = bed_arr
        cells_rec["width"] = width_arr
        cells_rec["side_slope"] = side_arr
        cells_rec["dx"] = dx_arr
        cells_rec["manning"] = manning_arr
        cells_rec["cfl_dx"] = dx_arr
        cells_rec["storage_depth"] = s_depth_arr
        cells_rec["storage_slope"] = s_slope_arr

        state_rec = np.empty(count, dtype=STATE_DTYPE)
        state_rec["area"] = area_arr
        state_rec["discharge"] = q_arr

        idx = np.arange(first, first + count, dtype=np.uint32)
        links_rec = np.empty(count, dtype=LINKS_DTYPE)
        links_rec["left"] = idx - 1
        links_rec["right"] = idx + 1
        links_rec["left"][0] = PORT_BIT | left_port
        links_rec["right"][-1] = PORT_BIT | right_port

        edges = np.concatenate(([0.0], np.cumsum(dx_arr)))
        centers = edges[:-1] + 0.5 * dx_arr

        self._reach_indices[name] = len(self._cells)
        self._reaches[name] = _ReachInfo(
            first=first,
            count=count,
            left_port=left_port,
            right_port=right_port,
            length=float(edges[-1]),
            centers=centers,
        )
        self._cells.append(cells_rec)
        self._initial.append(state_rec)
        self._links.append(links_rec)
        self._cell_sections.append(cs_rec)
        self._cell_count += count

    def _resolve_port(self, reach: str, end: ReachEnd) -> int:
        if reach not in self._reaches:
            raise ValueError(f"unknown reach {reach!r}")
        info = self._reaches[reach]
        if end == "left":
            return info.left_port
        if end == "right":
            return info.right_port
        raise ValueError(f"reach end must be 'left' or 'right', got {end!r}")

    def _claim_port(self, reach: str, end: ReachEnd) -> int:
        port = self._resolve_port(reach, end)
        if port in self._assigned_ports:
            raise ValueError(f"endpoint ({reach!r}, {end!r}) is already assigned")
        self._assigned_ports.add(port)
        return port

    def add_link(self, upstream: str, downstream: str) -> None:
        """Connect `(upstream, 'right')` directly to `(downstream, 'left')` as a serial reach link."""
        if upstream not in self._reaches:
            raise ValueError(f"unknown reach {upstream!r}")
        if downstream not in self._reaches:
            raise ValueError(f"unknown reach {downstream!r}")
        if upstream == downstream:
            raise ValueError(f"reach {upstream!r} cannot be serially linked to itself")
        up_port = self._reaches[upstream].right_port
        dn_port = self._reaches[downstream].left_port
        if up_port in self._assigned_ports:
            raise ValueError(f"endpoint ({upstream!r}, 'right') is already assigned")
        if dn_port in self._assigned_ports:
            raise ValueError(f"endpoint ({downstream!r}, 'left') is already assigned")
        self._assigned_ports.add(up_port)
        self._assigned_ports.add(dn_port)
        self._serial_links.append((upstream, downstream))

    def add_junction(
        self,
        reach1: str,
        end1: ReachEnd,
        reach2: str,
        end2: ReachEnd,
        reach3: str,
        end3: ReachEnd,
    ) -> None:
        """Connect three reach endpoints in a three-way junction."""
        endpoints = ((reach1, end1), (reach2, end2), (reach3, end3))
        ports = [self._resolve_port(r, e) for r, e in endpoints]
        if len(set(ports)) != 3:
            raise ValueError("junction endpoints must be distinct")
        for (r, e), p in zip(endpoints, ports):
            if p in self._assigned_ports:
                raise ValueError(f"endpoint ({r!r}, {e!r}) is already assigned")
        right_count = sum(1 for _, e in endpoints if e == "right")
        if right_count == 0 or right_count == 3:
            raise ValueError("a three-way junction needs both left and right reach ends")
        self._assigned_ports.update(ports)
        self._junctions.append((ports[0], ports[1], ports[2]))

    def add_wall(self, reach: str, end: ReachEnd) -> None:
        """Attach a reflecting zero-flux wall boundary at a reach endpoint."""
        port = self._claim_port(reach, end)
        self._boundaries.append((port, WALL_BOUNDARY, 0.0, 0.0, 0.0, 0.0, 0, 0))

    @staticmethod
    def _boundary_kind_id(kind: BoundaryKind) -> int:
        if kind == "discharge":
            return DISCHARGE_BOUNDARY
        if kind == "stage":
            return STAGE_BOUNDARY
        raise ValueError(f"boundary kind must be 'stage' or 'discharge', got {kind!r}")

    def add_pulse_boundary(
        self,
        reach: str,
        end: ReachEnd,
        kind: BoundaryKind,
        *,
        base: float,
        amplitude: float = 0.0,
        start: float = 0.0,
        duration: float = 0.0,
    ) -> None:
        """Attach an analytical cosine-pulse boundary condition at a reach endpoint."""
        kind_id = self._boundary_kind_id(kind)
        values = (float(base), float(amplitude), float(start), float(duration))
        if not all(np.isfinite(values)):
            raise ValueError("boundary pulse parameters must be finite")
        if values[3] < 0.0 or (values[1] != 0.0 and values[3] == 0.0):
            raise ValueError("boundary pulse duration must be >= 0 (and > 0 when amplitude != 0)")
        port = self._claim_port(reach, end)
        self._boundaries.append((port, kind_id, *values, 0, 0))

    def add_series_boundary(
        self,
        reach: str,
        end: ReachEnd,
        kind: BoundaryKind,
        *,
        times,
        values,
    ) -> None:
        """Attach a piecewise-linear time-series boundary condition at a reach endpoint."""
        kind_id = self._boundary_kind_id(kind)
        t_arr = coerce_series_times(times, self.epoch, label="boundary times")
        v_arr = np.asarray(values, dtype=np.float64)
        if t_arr.ndim != 1 or v_arr.ndim != 1 or t_arr.shape != v_arr.shape:
            raise ValueError("boundary times and values must be 1D arrays of equal length")
        if len(t_arr) < 2:
            raise ValueError("boundary series requires at least 2 samples")
        if not (np.isfinite(t_arr).all() and np.isfinite(v_arr).all()):
            raise ValueError("boundary series times and values must be finite")
        if not (np.diff(t_arr) > 0.0).all():
            raise ValueError("boundary series times must be strictly increasing")

        port = self._claim_port(reach, end)
        first_sample = self._boundary_sample_count
        samples = np.empty(len(t_arr), dtype=BOUNDARY_SAMPLE_DTYPE)
        samples["time"] = t_arr
        samples["value"] = v_arr
        self._boundary_samples.append(samples)
        self._boundary_sample_count += len(t_arr)
        self._boundaries.append((port, kind_id, 0.0, 0.0, 0.0, 0.0, first_sample, len(t_arr)))

    def add_normal_boundary(
        self,
        reach: str,
        end: ReachEnd,
        slope: float,
        *,
        amplitude: float = 0.0,
        start: float = 0.0,
        duration: float = 0.0,
    ) -> None:
        """Attach a Manning normal-depth (friction-slope) boundary condition at a reach endpoint."""
        values = (float(slope), float(amplitude), float(start), float(duration))
        if not all(np.isfinite(values)):
            raise ValueError("normal boundary parameters must be finite")
        if values[0] <= 0.0 or (values[1] < 0.0 and values[0] + values[1] <= 0.0):
            raise ValueError("normal boundary slope must be positive")
        if values[3] < 0.0 or (values[1] != 0.0 and values[3] == 0.0):
            raise ValueError("normal boundary pulse duration must be >= 0 (and > 0 when amplitude != 0)")
        port = self._claim_port(reach, end)
        self._boundaries.append((port, NORMAL_BOUNDARY, *values, 0, 0))

    def add_rating_boundary(
        self,
        reach: str,
        end: ReachEnd,
        stages: Any,
        discharges: Any,
    ) -> None:
        """Attach a piecewise-linear stage-discharge rating curve at a reach endpoint."""
        z_arr = np.asarray(stages, dtype=np.float64)
        q_arr = np.asarray(discharges, dtype=np.float64)
        if z_arr.ndim != 1 or q_arr.ndim != 1 or z_arr.shape != q_arr.shape:
            raise ValueError("rating curve stages and discharges must be 1D arrays of equal length")
        if len(z_arr) < 2:
            raise ValueError("rating curve requires at least 2 (stage, discharge) points")
        if not (np.isfinite(z_arr).all() and np.isfinite(q_arr).all()):
            raise ValueError("rating curve stages and discharges must be finite")
        if not (np.diff(z_arr) > 0.0).all():
            raise ValueError("rating curve stages must be strictly increasing")
        if (q_arr < 0.0).any() or (np.diff(q_arr) < 0.0).any():
            raise ValueError("rating curve outward discharges must be non-negative and non-decreasing")

        port = self._claim_port(reach, end)
        first_sample = self._boundary_sample_count
        samples = np.empty(len(z_arr), dtype=BOUNDARY_SAMPLE_DTYPE)
        samples["time"] = z_arr
        samples["value"] = q_arr
        self._boundary_samples.append(samples)
        self._boundary_sample_count += len(z_arr)
        self._boundaries.append((port, RATING_BOUNDARY, 0.0, 0.0, 0.0, 0.0, first_sample, len(z_arr)))

    def _resolve_structure_name(self, name: str | None, prefix: str) -> str:
        if name is None:
            k = len(self._structures)
            resolved = f"{prefix}_{k}"
            while resolved in self._structure_names:
                k += 1
                resolved = f"{prefix}_{k}"
            return resolved
        if not isinstance(name, str) or not name or name in self._structure_names:
            raise ValueError(f"invalid or duplicate structure name {name!r}")
        return name

    def _resolve_sensor_cell(self, sensor: tuple[str, float]) -> tuple[int, str, float]:
        if not isinstance(sensor, tuple) or len(sensor) != 2:
            raise ValueError("sensor must be a (reach_name, distance_m) tuple")
        reach, distance_m = sensor
        if reach not in self._reaches:
            raise ValueError(f"unknown sensor reach {reach!r}")
        info = self._reaches[reach]
        dist = float(distance_m)
        if not np.isfinite(dist) or dist < 0.0 or dist > info.length + 1e-9:
            raise ValueError(f"sensor distance_m={dist} out of reach {reach!r} range [0, {info.length}]")
        reach_dx = self._cells[self._reach_indices[reach]]["dx"]
        edges = np.concatenate(([0.0], np.cumsum(reach_dx)))
        local_idx = int(np.searchsorted(edges, min(dist, info.length), side="right") - 1)
        local_idx = min(max(local_idx, 0), info.count - 1)
        return info.first + local_idx, reach, dist

    def _add_structure(
        self,
        upstream_reach: str,
        downstream_reach: str,
        *,
        upstream_end: ReachEnd,
        downstream_end: ReachEnd,
        kind: int,
        prefix: str,
        crest: float,
        width: float,
        discharge_coeff: float,
        base: float,
        amplitude: float,
        start: float,
        duration: float,
        times: Any = None,
        openings: Any = None,
        curve_x: Any = None,
        curve_y: Any = None,
        sensor: tuple[str, float] | None = None,
        control_stages: Any = None,
        control_values: Any = None,
        flags: int = 0,
        aux0: float = 0.0,
        aux1: float = 0.0,
        aux2: float = 0.0,
        aux3: float = 0.0,
        aux4: float = 0.0,
        name: str | None = None,
    ) -> str:
        port_a = self._resolve_port(upstream_reach, upstream_end)
        port_b = self._resolve_port(downstream_reach, downstream_end)
        if port_a == port_b:
            raise ValueError("structure endpoints must be distinct")
        is_parallel = (port_a, port_b) in self._structure_pairs
        if not is_parallel:
            if port_a in self._assigned_ports:
                raise ValueError(
                    f"endpoint ({upstream_reach!r}, {upstream_end!r}) is already assigned; "
                    "parallel structures must share the same (upstream, downstream) port orientation"
                )
            if port_b in self._assigned_ports:
                raise ValueError(
                    f"endpoint ({downstream_reach!r}, {downstream_end!r}) is already assigned; "
                    "parallel structures must share the same (upstream, downstream) port orientation"
                )

        crest_f = float(crest)
        width_f = float(width)
        cd_f = float(discharge_coeff)
        aux_vals = (float(aux0), float(aux1), float(aux2), float(aux3), float(aux4))
        if not (np.isfinite(crest_f) and np.isfinite(width_f) and np.isfinite(cd_f) and all(np.isfinite(aux_vals))):
            raise ValueError("structure numeric parameters must be finite")
        if width_f <= 0.0:
            raise ValueError(f"structure width must be positive, got {width_f}")
        if cd_f <= 0.0:
            raise ValueError(f"structure discharge_coeff must be positive, got {cd_f}")

        resolved_name = self._resolve_structure_name(name, prefix)

        first_sample = 0
        sample_count = 0
        samples: np.ndarray | None = None
        if times is not None or openings is not None:
            if times is None or openings is None:
                raise ValueError("gate opening series requires both times and openings")
            if amplitude != 0.0 or start != 0.0 or duration != 0.0:
                raise ValueError("cannot combine gate opening series with pulse amplitude/start/duration")
            t_arr = coerce_series_times(times, self.epoch, label="gate opening times")
            o_arr = np.asarray(openings, dtype=np.float64)
            if t_arr.ndim != 1 or o_arr.ndim != 1 or t_arr.shape != o_arr.shape:
                raise ValueError("gate opening times and openings must be 1D arrays of equal length")
            if len(t_arr) < 2:
                raise ValueError("gate opening series requires at least 2 samples")
            if not (np.isfinite(t_arr).all() and np.isfinite(o_arr).all()):
                raise ValueError("gate opening times and openings must be finite")
            if not (np.diff(t_arr) > 0.0).all():
                raise ValueError("gate opening times must be strictly increasing")
            if (o_arr < 0.0).any():
                raise ValueError("gate openings must be non-negative")
            sample_count = len(t_arr)
            samples = np.empty(sample_count, dtype=BOUNDARY_SAMPLE_DTYPE)
            samples["time"] = t_arr
            samples["value"] = o_arr
            base_f = amp_f = start_f = dur_f = 0.0
        else:
            if curve_x is not None or curve_y is not None:
                if curve_x is None or curve_y is None:
                    raise ValueError("pump head-discharge curve requires both heads and discharges")
                x_arr = np.asarray(curve_x, dtype=np.float64)
                y_arr = np.asarray(curve_y, dtype=np.float64)
                if x_arr.ndim != 1 or y_arr.ndim != 1 or x_arr.shape != y_arr.shape or len(x_arr) < 2:
                    raise ValueError("pump head-discharge curve requires 1D arrays of equal length >= 2")
                if not (np.isfinite(x_arr).all() and np.isfinite(y_arr).all()):
                    raise ValueError("pump head-discharge curve values must be finite")
                if not (np.diff(x_arr) > 0.0).all():
                    raise ValueError("pump curve heads must be strictly increasing")
                if (y_arr < 0.0).any():
                    raise ValueError("pump curve discharges must be non-negative")
                sample_count = len(x_arr)
                samples = np.empty(sample_count, dtype=BOUNDARY_SAMPLE_DTYPE)
                samples["time"] = x_arr
                samples["value"] = y_arr
            base_f = float(base)
            amp_f = float(amplitude)
            start_f = float(start)
            dur_f = float(duration)
            if not all(np.isfinite((base_f, amp_f, start_f, dur_f))):
                raise ValueError("structure base/pulse parameters must be finite")
            if kind != BRIDGE_STRUCTURE and (base_f < 0.0 or (amp_f < 0.0 and base_f + amp_f < 0.0)):
                raise ValueError("structure opening/speed must be non-negative")
            if dur_f < 0.0 or (amp_f != 0.0 and dur_f == 0.0):
                raise ValueError("structure pulse duration must be >= 0 (and > 0 when amplitude != 0)")

        sensor_cell = INVALID_SECTION
        sensor_reach: str | None = None
        sensor_dist: float | None = None
        rtc_first_sample = 0
        rtc_sample_count = 0
        rtc_samples: np.ndarray | None = None
        if sensor is not None or control_stages is not None or control_values is not None:
            if sensor is None or control_stages is None or control_values is None:
                raise ValueError("sensor RTC requires sensor=(reach, distance_m), control_stages, and control_values")
            if kind not in (GATE_STRUCTURE, TIDE_GATE_STRUCTURE, PUMP_STRUCTURE):
                raise ValueError("sensor RTC is only supported for gate, tide_gate, and pump structures")
            if amp_f != 0.0 or start_f != 0.0 or dur_f != 0.0:
                raise ValueError("cannot combine sensor RTC with pulse amplitude/start/duration")
            sensor_cell, sensor_reach, sensor_dist = self._resolve_sensor_cell(sensor)
            z_arr = np.asarray(control_stages, dtype=np.float64)
            v_arr = np.asarray(control_values, dtype=np.float64)
            if z_arr.ndim != 1 or v_arr.ndim != 1 or z_arr.shape != v_arr.shape or len(z_arr) < 2:
                raise ValueError("control_stages and control_values must be 1D arrays of equal length >= 2")
            if not (np.isfinite(z_arr).all() and np.isfinite(v_arr).all()):
                raise ValueError("control_stages and control_values must be finite")
            if not (np.diff(z_arr) > 0.0).all():
                raise ValueError("control_stages must be strictly increasing")
            if (v_arr < 0.0).any():
                raise ValueError("control_values must be non-negative")
            rtc_sample_count = len(z_arr)
            rtc_samples = np.empty(rtc_sample_count, dtype=BOUNDARY_SAMPLE_DTYPE)
            rtc_samples["time"] = z_arr
            rtc_samples["value"] = v_arr

        self._assigned_ports.add(port_a)
        self._assigned_ports.add(port_b)
        self._structure_pairs.add((port_a, port_b))
        self._structure_names.add(resolved_name)
        if samples is not None:
            first_sample = self._boundary_sample_count
            self._boundary_samples.append(samples)
            self._boundary_sample_count += sample_count
        if rtc_samples is not None:
            rtc_first_sample = self._boundary_sample_count
            self._boundary_samples.append(rtc_samples)
            self._boundary_sample_count += rtc_sample_count

        spec = _StructureSpec(
            name=resolved_name,
            port_a=port_a,
            port_b=port_b,
            kind=kind,
            crest=crest_f,
            width=width_f,
            discharge_coeff=cd_f,
            base=base_f,
            amplitude=amp_f,
            start=start_f,
            duration=dur_f,
            first_sample=first_sample,
            sample_count=sample_count,
            sensor_cell=sensor_cell,
            sensor_reach=sensor_reach,
            sensor_distance_m=sensor_dist,
            rtc_first_sample=rtc_first_sample,
            rtc_sample_count=rtc_sample_count,
            flags=int(flags),
            aux0=aux_vals[0],
            aux1=aux_vals[1],
            aux2=aux_vals[2],
            aux3=aux_vals[3],
            aux4=aux_vals[4],
        )
        if is_parallel:
            # Keep parallel structures sharing (port_a, port_b) contiguous.
            insert_at = len(self._structures)
            for idx in range(len(self._structures) - 1, -1, -1):
                cur = self._structures[idx]
                if cur.port_a == port_a and cur.port_b == port_b:
                    insert_at = idx + 1
                    break
            self._structures.insert(insert_at, spec)
        else:
            self._structures.append(spec)
        return resolved_name

    def add_weir(
        self,
        upstream_reach: str,
        downstream_reach: str,
        *,
        crest: float,
        width: float,
        discharge_coeff: float = 0.58,
        upstream_end: ReachEnd = "right",
        downstream_end: ReachEnd = "left",
        name: str | None = None,
    ) -> str:
        """Connect two reaches across a bidirectional broad-/sharp-crested inline weir."""
        return self._add_structure(
            upstream_reach,
            downstream_reach,
            upstream_end=upstream_end,
            downstream_end=downstream_end,
            kind=WEIR_STRUCTURE,
            prefix="weir",
            crest=crest,
            width=width,
            discharge_coeff=discharge_coeff,
            base=0.0,
            amplitude=0.0,
            start=0.0,
            duration=0.0,
            name=name,
        )

    def add_gate(
        self,
        upstream_reach: str,
        downstream_reach: str,
        *,
        crest: float,
        width: float,
        opening: float | None = None,
        discharge_coeff: float = 0.61,
        amplitude: float = 0.0,
        start: float = 0.0,
        duration: float = 0.0,
        times: Any = None,
        openings: Any = None,
        sensor: tuple[str, float] | None = None,
        control_stages: Any = None,
        control_values: Any = None,
        upstream_end: ReachEnd = "right",
        downstream_end: ReachEnd = "left",
        name: str | None = None,
    ) -> str:
        """Connect two reaches across an inline sluice or radial gate with fixed, scheduled, or sensor-RTC opening."""
        has_series = times is not None or openings is not None
        has_rtc = sensor is not None or control_stages is not None or control_values is not None
        modes = int(opening is not None) + int(has_series) + int(has_rtc)
        if modes != 1:
            raise ValueError(
                "add_gate requires exactly one of scalar opening, (times, openings) series, "
                "or (sensor, control_stages, control_values) RTC"
            )
        return self._add_structure(
            upstream_reach,
            downstream_reach,
            upstream_end=upstream_end,
            downstream_end=downstream_end,
            kind=GATE_STRUCTURE,
            prefix="gate",
            crest=crest,
            width=width,
            discharge_coeff=discharge_coeff,
            base=0.0 if opening is None else float(opening),
            amplitude=amplitude,
            start=start,
            duration=duration,
            times=times,
            openings=openings,
            sensor=sensor,
            control_stages=control_stages,
            control_values=control_values,
            name=name,
        )

    def add_tide_gate(
        self,
        upstream_reach: str,
        downstream_reach: str,
        *,
        crest: float,
        width: float,
        opening: float = 0.0,
        discharge_coeff: float = 0.60,
        sensor: tuple[str, float] | None = None,
        control_stages: Any = None,
        control_values: Any = None,
        upstream_end: ReachEnd = "right",
        downstream_end: ReachEnd = "left",
        name: str | None = None,
    ) -> str:
        """Connect two reaches across a one-way tide flap gate blocking flow from downstream to upstream."""
        has_rtc = sensor is not None or control_stages is not None or control_values is not None
        if has_rtc and opening != 0.0:
            raise ValueError("add_tide_gate cannot combine non-zero scalar opening with sensor RTC")
        return self._add_structure(
            upstream_reach,
            downstream_reach,
            upstream_end=upstream_end,
            downstream_end=downstream_end,
            kind=TIDE_GATE_STRUCTURE,
            prefix="tide_gate",
            crest=crest,
            width=width,
            discharge_coeff=discharge_coeff,
            base=0.0 if has_rtc else opening,
            amplitude=0.0,
            start=0.0,
            duration=0.0,
            sensor=sensor,
            control_stages=control_stages,
            control_values=control_values,
            name=name,
        )

    def add_culvert(
        self,
        upstream_reach: str,
        downstream_reach: str,
        *,
        invert_up: float,
        invert_dn: float | None = None,
        span: float | None = None,
        height: float | None = None,
        diameter: float | None = None,
        length: float = 20.0,
        manning: float = 0.013,
        barrels: int = 1,
        entrance_loss: float = 0.5,
        exit_loss: float = 1.0,
        discharge_coeff: float = 0.60,
        upstream_end: ReachEnd = "right",
        downstream_end: ReachEnd = "left",
        name: str | None = None,
    ) -> str:
        """Connect two reaches across a multi-barrel box or circular culvert (inlet + outlet control)."""
        has_circ = diameter is not None
        has_box = span is not None or height is not None
        if has_circ == has_box:
            raise ValueError("add_culvert requires either diameter (circular) or (span, height) (box), not both")
        if has_circ:
            assert diameter is not None
            width_f = height_f = float(diameter)
            flags = STRUCTURE_FLAG_CIRCULAR
        else:
            if span is None or height is None:
                raise ValueError("box culvert requires both span and height")
            width_f = float(span)
            height_f = float(height)
            flags = 0
        if height_f <= 0.0:
            raise ValueError(f"culvert height/diameter must be positive, got {height_f}")
        length_f = float(length)
        manning_f = float(manning)
        barrels_f = float(barrels)
        k_loss = float(entrance_loss) + float(exit_loss)
        inv_up_f = float(invert_up)
        inv_dn_f = inv_up_f if invert_dn is None else float(invert_dn)
        if length_f < 0.0 or manning_f < 0.0 or barrels_f <= 0.0 or k_loss < 0.0:
            raise ValueError("culvert requires length >= 0, manning >= 0, barrels > 0, and loss >= 0")
        return self._add_structure(
            upstream_reach,
            downstream_reach,
            upstream_end=upstream_end,
            downstream_end=downstream_end,
            kind=CULVERT_STRUCTURE,
            prefix="culvert",
            crest=inv_up_f,
            width=width_f,
            discharge_coeff=discharge_coeff,
            base=height_f,
            amplitude=0.0,
            start=0.0,
            duration=0.0,
            flags=flags,
            aux0=length_f,
            aux1=manning_f,
            aux2=barrels_f,
            aux3=k_loss,
            aux4=inv_dn_f,
            name=name,
        )

    def add_bridge(
        self,
        upstream_reach: str,
        downstream_reach: str,
        *,
        bed_elevation: float,
        width: float,
        low_chord: float,
        deck_crest: float | None = None,
        deck_width: float = 0.0,
        discharge_coeff: float = 0.80,
        deck_discharge_coeff: float = 0.58,
        pier_loss: float = 0.0,
        upstream_end: ReachEnd = "right",
        downstream_end: ReachEnd = "left",
        name: str | None = None,
    ) -> str:
        """Connect two reaches across a bridge opening with pier loss, pressure flow, and optional deck overtopping."""
        bed_f = float(bed_elevation)
        low_f = float(low_chord)
        if not (low_f > bed_f):
            raise ValueError(f"bridge low_chord ({low_f}) must exceed bed_elevation ({bed_f})")
        deck_crest_f = low_f if deck_crest is None else float(deck_crest)
        deck_w_f = float(deck_width)
        deck_cd_f = float(deck_discharge_coeff)
        pier_k_f = float(pier_loss)
        if deck_w_f < 0.0 or (deck_w_f > 0.0 and deck_cd_f <= 0.0) or pier_k_f < 0.0:
            raise ValueError(
                "bridge requires deck_width >= 0, positive deck_discharge_coeff when active, pier_loss >= 0"
            )
        return self._add_structure(
            upstream_reach,
            downstream_reach,
            upstream_end=upstream_end,
            downstream_end=downstream_end,
            kind=BRIDGE_STRUCTURE,
            prefix="bridge",
            crest=bed_f,
            width=width,
            discharge_coeff=discharge_coeff,
            base=low_f,
            amplitude=0.0,
            start=0.0,
            duration=0.0,
            aux0=deck_crest_f,
            aux1=deck_w_f,
            aux2=deck_cd_f,
            aux3=pier_k_f,
            aux4=0.0,
            name=name,
        )

    def add_pump(
        self,
        upstream_reach: str,
        downstream_reach: str,
        *,
        intake_elevation: float,
        capacity: float | None = None,
        heads: Any = None,
        discharges: Any = None,
        speed: float = 1.0,
        amplitude: float = 0.0,
        start: float = 0.0,
        duration: float = 0.0,
        sensor: tuple[str, float] | None = None,
        control_stages: Any = None,
        control_values: Any = None,
        efficiency: float = 1.0,
        shutoff_depth: float = 0.2,
        max_head: float = 0.0,
        upstream_end: ReachEnd = "right",
        downstream_end: ReachEnd = "left",
        name: str | None = None,
    ) -> str:
        """Connect two reaches across a directed pump with rated capacity or Q(dH) curve and optional sensor-RTC."""
        has_curve = heads is not None or discharges is not None
        if (capacity is not None) == has_curve:
            raise ValueError("add_pump requires either scalar capacity or (heads, discharges) curve, not both")
        if has_curve:
            q_arr = np.asarray(discharges, dtype=np.float64)
            width_f = max(float(np.max(q_arr)), 1e-6) if q_arr.size else 1.0
        else:
            assert capacity is not None
            width_f = float(capacity)
            if width_f <= 0.0:
                raise ValueError(f"pump capacity must be positive, got {width_f}")
        shutoff_f = float(shutoff_depth)
        max_h_f = float(max_head)
        if shutoff_f <= 0.0 or max_h_f < 0.0:
            raise ValueError("pump requires shutoff_depth > 0 and max_head >= 0")
        has_rtc = sensor is not None or control_stages is not None or control_values is not None
        return self._add_structure(
            upstream_reach,
            downstream_reach,
            upstream_end=upstream_end,
            downstream_end=downstream_end,
            kind=PUMP_STRUCTURE,
            prefix="pump",
            crest=intake_elevation,
            width=width_f,
            discharge_coeff=efficiency,
            base=0.0 if has_rtc else speed,
            amplitude=amplitude,
            start=start,
            duration=duration,
            curve_x=heads,
            curve_y=discharges,
            sensor=sensor,
            control_stages=control_stages,
            control_values=control_values,
            aux0=shutoff_f,
            aux1=max_h_f,
            name=name,
        )

    def add_storage_cell(
        self,
        name: str,
        *,
        elevations: Any = None,
        volumes: Any = None,
        curve: StorageCurve | None = None,
        initial_stage: float | None = None,
        initial_volume: float | None = None,
        rainfall: float = 0.0,
    ) -> str:
        """Add a 0D hypsometric floodplain storage cell (CASIER basin)."""
        if not isinstance(name, str) or not name or name in self._storage_cell_map:
            raise ValueError(f"invalid or duplicate storage cell name {name!r}")
        if curve is not None:
            if elevations is not None or volumes is not None:
                raise ValueError("add_storage_cell accepts either curve or (elevations, volumes), not both")
            sc = curve
        else:
            if elevations is None or volumes is None:
                raise ValueError("add_storage_cell requires curve or both elevations and volumes")
            sc = StorageCurve(elevations=elevations, volumes=volumes)
        if initial_stage is not None and initial_volume is not None:
            raise ValueError("specify at most one of initial_stage or initial_volume")
        if initial_stage is not None:
            init_vol = sc.volume(float(initial_stage))
        elif initial_volume is not None:
            init_vol = float(initial_volume)
            if not (np.isfinite(init_vol) and init_vol >= 0.0):
                raise ValueError(f"initial_volume must be finite and >= 0, got {init_vol}")
        else:
            init_vol = 0.0
        rain_f = float(rainfall)
        if not np.isfinite(rain_f):
            raise ValueError(f"rainfall must be finite, got {rain_f}")
        first_sample = self._boundary_sample_count
        sample_count = len(sc.elevations)
        samples = np.empty(sample_count, dtype=BOUNDARY_SAMPLE_DTYPE)
        samples["time"] = sc.elevations
        samples["value"] = sc.volumes
        self._boundary_samples.append(samples)
        self._boundary_sample_count += sample_count
        self._storage_cell_map[name] = len(self._storage_cells)
        self._storage_cells.append(
            _StorageCellSpec(
                name=name,
                first_sample=first_sample,
                sample_count=sample_count,
                initial_volume=init_vol,
                rainfall=rain_f,
            )
        )
        return name

    def _resolve_storage_link_name(self, name: str | None, prefix: str) -> str:
        if name is None:
            k = len(self._storage_links)
            resolved = f"{prefix}_{k}"
            while resolved in self._storage_link_names:
                k += 1
                resolved = f"{prefix}_{k}"
            return resolved
        if not isinstance(name, str) or not name or name in self._storage_link_names:
            raise ValueError(f"invalid or duplicate storage link name {name!r}")
        return name

    @staticmethod
    def _parse_storage_law(
        kind: str,
        *,
        crest: float,
        width: float,
        discharge_coeff: float,
        opening: float | None,
        final_crest: float | None,
        final_width: float | None,
        breach_start: float,
        breach_duration: float,
        culvert_length: float,
        manning: float,
        loss_coeff: float,
    ) -> tuple[int, float, float, float, float, float, float, float]:
        crest_f = float(crest)
        width_f = float(width)
        cd_f = float(discharge_coeff)
        if not (np.isfinite(crest_f) and np.isfinite(width_f) and np.isfinite(cd_f) and cd_f > 0.0):
            raise ValueError("storage link crest, width, and discharge_coeff (> 0) must be finite")
        if kind == "weir":
            if width_f <= 0.0:
                raise ValueError(f"weir storage link width/length must be positive, got {width_f}")
            return STORAGE_LAW_WEIR, crest_f, width_f, cd_f, 0.0, 0.0, 0.0, 0.0
        if kind == "orifice":
            if width_f <= 0.0 or opening is None or not (np.isfinite(float(opening)) and float(opening) > 0.0):
                raise ValueError("orifice storage link requires positive width and positive opening height")
            return STORAGE_LAW_ORIFICE, crest_f, width_f, cd_f, float(opening), 0.0, 0.0, 0.0
        if kind == "breach":
            fc = crest_f if final_crest is None else float(final_crest)
            fw = width_f if final_width is None else float(final_width)
            bs = float(breach_start)
            bd = float(breach_duration)
            if not all(np.isfinite((fc, fw, bs, bd))) or width_f < 0.0 or fw < 0.0 or (width_f + fw) <= 0.0 or bd < 0.0:
                raise ValueError(
                    "breach storage link requires finite final_crest/final_width, non-negative widths with sum > 0, and breach_duration >= 0"
                )
            return STORAGE_LAW_BREACH, crest_f, width_f, cd_f, fc, fw, bs, bd
        if kind == "culvert":
            if width_f <= 0.0 or opening is None or not (np.isfinite(float(opening)) and float(opening) > 0.0):
                raise ValueError("culvert storage link requires positive width (span) and positive opening (height)")
            cl = float(culvert_length)
            mn = float(manning)
            kl = float(loss_coeff)
            if not all(np.isfinite((cl, mn, kl))) or cl < 0.0 or mn < 0.0 or kl < 0.0:
                raise ValueError("culvert storage link requires non-negative culvert_length, manning, and loss_coeff")
            return STORAGE_LAW_CULVERT, crest_f, width_f, cd_f, float(opening), cl, mn, kl
        raise ValueError(f"storage link kind must be 'weir', 'orifice', 'breach', or 'culvert', got {kind!r}")

    def add_levee_link(
        self,
        reach: str,
        storage_cell: str,
        *,
        crest: float,
        length: float | None = None,
        width: float | None = None,
        distance_m: float | None = None,
        start_m: float | None = None,
        end_m: float | None = None,
        discharge_coeff: float = 0.58,
        kind: str = "weir",
        opening: float | None = None,
        final_crest: float | None = None,
        final_width: float | None = None,
        breach_start: float = 0.0,
        breach_duration: float = 0.0,
        culvert_length: float = 20.0,
        manning: float = 0.013,
        loss_coeff: float = 1.5,
        name: str | None = None,
    ) -> str:
        """Connect 1D reach cell(s) laterally to a 0D floodplain storage cell across a levee, breach, or orifice."""
        if reach not in self._reaches:
            raise ValueError(f"unknown reach {reach!r}")
        if storage_cell not in self._storage_cell_map:
            raise ValueError(f"unknown storage cell {storage_cell!r}")
        if length is not None and width is not None:
            raise ValueError("specify length or width for add_levee_link, not both")
        if length is None and width is None:
            if kind == "breach":
                total_w = 0.0
            else:
                raise ValueError("add_levee_link requires length (or width)")
        else:
            raw_w = length if length is not None else width
            assert raw_w is not None
            total_w = float(raw_w)

        law, crest_f, width_f, cd_f, a0, a1, a2, a3 = self._parse_storage_law(
            kind,
            crest=crest,
            width=total_w,
            discharge_coeff=discharge_coeff,
            opening=opening,
            final_crest=final_crest,
            final_width=final_width,
            breach_start=breach_start,
            breach_duration=breach_duration,
            culvert_length=culvert_length,
            manning=manning,
            loss_coeff=loss_coeff,
        )
        info = self._reaches[reach]
        reach_dx = self._cells[self._reach_indices[reach]]["dx"]
        edges = np.concatenate(([0.0], np.cumsum(reach_dx)))
        if distance_m is not None:
            if start_m is not None or end_m is not None:
                raise ValueError("specify either distance_m or (start_m, end_m), not both")
            dist = float(distance_m)
            if not np.isfinite(dist) or dist < 0.0 or dist > info.length + 1e-9:
                raise ValueError(f"levee distance_m={dist} out of reach {reach!r} range [0, {info.length}]")
            local_idx = min(
                max(int(np.searchsorted(edges, min(dist, info.length), side="right") - 1), 0), info.count - 1
            )
            cell_ids = (info.first + local_idx,)
            cell_widths = (width_f,)
            rec_dist: float | None = dist
            rec_start: float | None = None
            rec_end: float | None = None
        else:
            s_m = 0.0 if start_m is None else float(start_m)
            e_m = info.length if end_m is None else float(end_m)
            if not (np.isfinite(s_m) and np.isfinite(e_m) and 0.0 <= s_m < e_m <= info.length + 1e-9):
                raise ValueError(f"levee interval [{s_m}, {e_m}] out of reach {reach!r} range [0, {info.length}]")
            overlaps = np.maximum(0.0, np.minimum(edges[1:], e_m) - np.maximum(edges[:-1], s_m))
            total_ov = float(np.sum(overlaps))
            idx_hits = np.nonzero(overlaps > 0.0)[0]
            if len(idx_hits) == 0 or total_ov <= 0.0:
                raise ValueError(f"levee interval [{s_m}, {e_m}] does not overlap any cell in reach {reach!r}")
            cell_ids = tuple(int(info.first + k) for k in idx_hits)
            fracs = overlaps[idx_hits] / total_ov
            cell_widths = tuple(float(width_f * fr) for fr in fracs)
            if kind == "breach" and len(cell_ids) > 1:
                raise ValueError("breach levee link must target a single cell (pass distance_m)")
            rec_dist = None
            rec_start = s_m
            rec_end = e_m

        resolved = self._resolve_storage_link_name(name, "levee")
        self._storage_link_names.add(resolved)
        self._storage_links.append(
            _StorageLinkSpec(
                name=resolved,
                mode=STORAGE_LINK_RIVER,
                law=law,
                source_idx=cell_ids[0],
                target_idx=self._storage_cell_map[storage_cell],
                reach_name=reach,
                distance_m=rec_dist,
                start_m=rec_start,
                end_m=rec_end,
                source_storage_name=None,
                target_storage_name=storage_cell,
                crest=crest_f,
                width=width_f,
                discharge_coeff=cd_f,
                aux0=a0,
                aux1=a1,
                aux2=a2,
                aux3=a3,
                cells=cell_ids,
                widths=cell_widths,
            )
        )
        return resolved

    def add_storage_link(
        self,
        cell_a: str,
        cell_b: str,
        *,
        crest: float,
        width: float,
        discharge_coeff: float = 0.58,
        kind: str = "weir",
        opening: float | None = None,
        final_crest: float | None = None,
        final_width: float | None = None,
        breach_start: float = 0.0,
        breach_duration: float = 0.0,
        culvert_length: float = 20.0,
        manning: float = 0.013,
        loss_coeff: float = 1.5,
        name: str | None = None,
    ) -> str:
        """Connect two 0D floodplain storage cells across a weir, orifice, breach, or culvert."""
        if cell_a not in self._storage_cell_map:
            raise ValueError(f"unknown storage cell {cell_a!r}")
        if cell_b not in self._storage_cell_map:
            raise ValueError(f"unknown storage cell {cell_b!r}")
        if cell_a == cell_b:
            raise ValueError("storage link endpoints must be distinct storage cells")
        law, crest_f, width_f, cd_f, a0, a1, a2, a3 = self._parse_storage_law(
            kind,
            crest=crest,
            width=width,
            discharge_coeff=discharge_coeff,
            opening=opening,
            final_crest=final_crest,
            final_width=final_width,
            breach_start=breach_start,
            breach_duration=breach_duration,
            culvert_length=culvert_length,
            manning=manning,
            loss_coeff=loss_coeff,
        )
        resolved = self._resolve_storage_link_name(name, "storage_link")
        self._storage_link_names.add(resolved)
        self._storage_links.append(
            _StorageLinkSpec(
                name=resolved,
                mode=STORAGE_LINK_BASIN,
                law=law,
                source_idx=self._storage_cell_map[cell_a],
                target_idx=self._storage_cell_map[cell_b],
                reach_name=None,
                distance_m=None,
                start_m=None,
                end_m=None,
                source_storage_name=cell_a,
                target_storage_name=cell_b,
                crest=crest_f,
                width=width_f,
                discharge_coeff=cd_f,
                aux0=a0,
                aux1=a1,
                aux2=a2,
                aux3=a3,
            )
        )
        return resolved

    def _resolve_lateral_target(
        self,
        reach: str,
        *,
        distance_m: float | None,
        start_m: float | None,
        end_m: float | None,
        per_meter: bool,
        name: str | None,
    ) -> tuple[str, float, float, bool, bool, tuple[int, ...], tuple[float, ...]]:
        if reach not in self._reaches:
            raise ValueError(f"unknown reach {reach!r}")
        info = self._reaches[reach]
        reach_dx = self._cells[self._reach_indices[reach]]["dx"]

        if name is None:
            k = len(self._lateral_sources)
            resolved_name = f"lateral_{k}"
            while resolved_name in self._lateral_names:
                k += 1
                resolved_name = f"lateral_{k}"
        else:
            if not isinstance(name, str) or not name or name in self._lateral_names:
                raise ValueError(f"invalid or duplicate lateral source name {name!r}")
            resolved_name = name

        if distance_m is not None:
            if start_m is not None or end_m is not None:
                raise ValueError("cannot combine distance_m with start_m/end_m")
            if per_meter:
                raise ValueError("per_meter=True requires an interval [start_m, end_m], not a point distance_m")
            d = float(distance_m)
            if not np.isfinite(d) or d < 0.0 or d > info.length:
                raise ValueError(f"lateral source {resolved_name!r} distance_m {d} must be within [0, {info.length}]")
            edges = np.concatenate(([0.0], np.cumsum(reach_dx)))
            if d >= info.length:
                local_idx = info.count - 1
            else:
                local_idx = int(np.searchsorted(edges[1:], d, side="right"))
                local_idx = max(0, min(local_idx, info.count - 1))
            self._lateral_names.add(resolved_name)
            return (resolved_name, d, d, True, False, (info.first + local_idx,), (1.0,))

        s_m = 0.0 if start_m is None else float(start_m)
        e_m = float(info.length) if end_m is None else float(end_m)
        if not (np.isfinite(s_m) and np.isfinite(e_m)):
            raise ValueError(f"lateral source {resolved_name!r} start_m and end_m must be finite")
        if s_m < 0.0:
            raise ValueError(f"lateral source {resolved_name!r} start_m ({s_m}) must be >= 0")
        if e_m > info.length + 1e-9:
            raise ValueError(
                f"lateral source {resolved_name!r} end_m ({e_m}) exceeds reach {reach!r} length ({info.length})"
            )
        e_m = min(e_m, float(info.length))
        if not (s_m < e_m):
            raise ValueError(f"lateral source {resolved_name!r} interval [{s_m}, {e_m}] must have start_m < end_m")

        edges = np.concatenate(([0.0], np.cumsum(reach_dx)))
        edges[-1] = float(info.length)
        overlaps = np.maximum(0.0, np.minimum(edges[1:], e_m) - np.maximum(edges[:-1], s_m))
        active = np.flatnonzero(overlaps > 1e-12)
        if len(active) == 0:
            raise ValueError(f"lateral source {resolved_name!r} interval [{s_m}, {e_m}] has no cell overlap")
        span = e_m - s_m
        scales = tuple(float(overlaps[i] if per_meter else overlaps[i] / span) for i in active)
        cells = tuple(int(info.first + int(i)) for i in active)
        self._lateral_names.add(resolved_name)
        return (resolved_name, s_m, e_m, False, bool(per_meter), cells, scales)

    def add_lateral_pulse(
        self,
        reach: str,
        *,
        base: float,
        amplitude: float = 0.0,
        start: float = 0.0,
        duration: float = 0.0,
        distance_m: float | None = None,
        start_m: float | None = None,
        end_m: float | None = None,
        per_meter: bool = False,
        name: str | None = None,
    ) -> str:
        """Attach an analytical cosine-pulse lateral inflow or loss along `reach`."""
        values = (float(base), float(amplitude), float(start), float(duration))
        if not all(np.isfinite(values)):
            raise ValueError("lateral pulse parameters must be finite")
        if values[3] < 0.0 or (values[1] != 0.0 and values[3] == 0.0):
            raise ValueError("lateral pulse duration must be >= 0 (and > 0 when amplitude != 0)")

        resolved_name, s_m, e_m, is_point, is_per_meter, cells, scales = self._resolve_lateral_target(
            reach,
            distance_m=distance_m,
            start_m=start_m,
            end_m=end_m,
            per_meter=per_meter,
            name=name,
        )
        self._lateral_sources.append(
            _LateralSpec(
                name=resolved_name,
                reach=reach,
                start_m=s_m,
                end_m=e_m,
                is_point=is_point,
                per_meter=is_per_meter,
                base=values[0],
                amplitude=values[1],
                start=values[2],
                duration=values[3],
                first_sample=0,
                sample_count=0,
                cells=cells,
                scales=scales,
            )
        )
        return resolved_name

    def add_lateral_series(
        self,
        reach: str,
        *,
        times: Any,
        values: Any,
        distance_m: float | None = None,
        start_m: float | None = None,
        end_m: float | None = None,
        per_meter: bool = False,
        name: str | None = None,
    ) -> str:
        """Attach a piecewise-linear time-series lateral inflow or loss along `reach`."""
        t_arr = coerce_series_times(times, self.epoch, label="lateral series times")
        v_arr = np.asarray(values, dtype=np.float64)
        if t_arr.ndim != 1 or v_arr.ndim != 1 or t_arr.shape != v_arr.shape:
            raise ValueError("lateral series times and values must be 1D arrays of equal length")
        if len(t_arr) < 2:
            raise ValueError("lateral series requires at least 2 samples")
        if not (np.isfinite(t_arr).all() and np.isfinite(v_arr).all()):
            raise ValueError("lateral series times and values must be finite")
        if not (np.diff(t_arr) > 0.0).all():
            raise ValueError("lateral series times must be strictly increasing")

        resolved_name, s_m, e_m, is_point, is_per_meter, cells, scales = self._resolve_lateral_target(
            reach,
            distance_m=distance_m,
            start_m=start_m,
            end_m=end_m,
            per_meter=per_meter,
            name=name,
        )

        first_sample = self._boundary_sample_count
        samples = np.empty(len(t_arr), dtype=BOUNDARY_SAMPLE_DTYPE)
        samples["time"] = t_arr
        samples["value"] = v_arr
        self._boundary_samples.append(samples)
        self._boundary_sample_count += len(t_arr)

        self._lateral_sources.append(
            _LateralSpec(
                name=resolved_name,
                reach=reach,
                start_m=s_m,
                end_m=e_m,
                is_point=is_point,
                per_meter=is_per_meter,
                base=0.0,
                amplitude=0.0,
                start=0.0,
                duration=0.0,
                first_sample=first_sample,
                sample_count=len(t_arr),
                cells=cells,
                scales=scales,
            )
        )
        return resolved_name

    def add_gauge(self, name: str, reach: str, distance_m: float) -> None:
        """Record a gauge at `distance_m` from the left end of `reach`."""
        if not name or name in self._gauge_names:
            raise ValueError(f"invalid or duplicate gauge name {name!r}")
        if reach not in self._reaches:
            raise ValueError(f"unknown reach {reach!r}")
        info = self._reaches[reach]
        dist = float(distance_m)
        if not np.isfinite(dist) or dist < 0.0 or dist > info.length:
            raise ValueError(f"gauge {name!r} distance {dist} must be within [0, {info.length}]")

        centers = info.centers
        pos = int(np.searchsorted(centers, dist, side="left"))
        right = min(pos, len(centers) - 1)
        if centers[right] == dist:
            left = right
        else:
            left = right - 1 if (right > 0 and dist < centers[-1]) else right
        dx = self._cells[self._reach_indices[reach]]["dx"]
        left_position = _cell_position(info, dx, left, dist)
        if left == right:
            self._gauges.append(
                _GaugeSpec(
                    name=name,
                    reach=reach,
                    distance_m=dist,
                    left_cell=info.first + left,
                    right_cell=None,
                    weight=0.0,
                    left_position=left_position,
                    right_position=left_position,
                    in_right=False,
                )
            )
        else:
            weight = float((dist - centers[left]) / (centers[right] - centers[left]))
            right_position = _cell_position(info, dx, right, dist)
            self._gauges.append(
                _GaugeSpec(
                    name=name,
                    reach=reach,
                    distance_m=dist,
                    left_cell=info.first + left,
                    right_cell=info.first + right,
                    weight=weight,
                    left_position=left_position,
                    right_position=right_position,
                    in_right=right_position > 0.0,
                )
            )
        self._gauge_names.add(name)

    def add_reach_gauges(
        self,
        reach: str,
        distances_m=None,
        prefix: str | None = None,
    ) -> None:
        """Record gauges across `reach` (all cell centers directly if `distances_m` is None)."""
        if reach not in self._reaches:
            raise ValueError(f"unknown reach {reach!r}")
        info = self._reaches[reach]
        name_prefix = f"{reach}_" if prefix is None else prefix
        if distances_m is None:
            for j in range(info.count):
                name = f"{name_prefix}{j}"
                if name in self._gauge_names:
                    raise ValueError(f"duplicate gauge name {name!r}")
                self._gauges.append(
                    _GaugeSpec(
                        name=name,
                        reach=reach,
                        distance_m=float(info.centers[j]),
                        left_cell=info.first + j,
                        right_cell=None,
                        weight=0.0,
                        left_position=0.5,
                        right_position=0.5,
                        in_right=False,
                    )
                )
                self._gauge_names.add(name)
            return
        for i, dist in enumerate(distances_m):
            self.add_gauge(f"{name_prefix}{i}", reach, float(dist))

    def _validate_ports_assigned(self) -> None:
        if not self._reaches:
            raise ValueError("network has no reaches")
        if len(self._assigned_ports) != len(self._ports):
            unassigned: list[tuple[str, ReachEnd]] = []
            for name, info in self._reaches.items():
                if info.left_port not in self._assigned_ports:
                    unassigned.append((name, "left"))
                if info.right_port not in self._assigned_ports:
                    unassigned.append((name, "right"))
            raise ValueError(f"unassigned reach endpoints: {unassigned}")

    @classmethod
    def from_tables(
        cls,
        cells: Any,
        *,
        reaches: Any = None,
        junctions: Any = None,
        links: Any = None,
        boundaries: Any = None,
        boundary_series: Any = None,
        gauges: Any = None,
        sources: Any = None,
        source_series: Any = None,
        structures: Any = None,
        structure_series: Any = None,
        sections: Any = None,
        section_bins: Any = None,
        storage_cells: Any = None,
        storage_curves: Any = None,
        storage_links: Any = None,
        epoch: Any = None,
    ) -> Network:
        """Build a `Network` from dicts, DataFrames, GeoDataFrames, Arrow tables, or DuckDB relations."""
        from ._tabular import network_from_tables

        return network_from_tables(
            cls,
            cells,
            reaches=reaches,
            junctions=junctions,
            links=links,
            boundaries=boundaries,
            boundary_series=boundary_series,
            gauges=gauges,
            sources=sources,
            source_series=source_series,
            structures=structures,
            structure_series=structure_series,
            sections=sections,
            section_bins=section_bins,
            storage_cells=storage_cells,
            storage_curves=storage_curves,
            storage_links=storage_links,
            epoch=epoch,
        )

    @classmethod
    def from_hydrography(
        cls,
        reaches: Any,
        *,
        max_dx: float = 500.0,
        min_reach_length_m: float = 0.0,
        outlet_bed: float = 0.0,
        default_manning: float = 0.03,
        default_initial_depth: float = 1.0,
        boundaries: Any = None,
        boundary_series: Any = None,
        gauges: Any = None,
        sources: Any = None,
        source_series: Any = None,
        max_snap_distance_m: float | None = None,
        epoch: Any = None,
    ) -> Network:
        """Discretize a 1-row-per-reach hydrography table or GeoDataFrame into a finite-volume `Network`."""
        from ._hydrography import network_from_hydrography

        return network_from_hydrography(
            cls,
            reaches,
            max_dx=max_dx,
            min_reach_length_m=min_reach_length_m,
            outlet_bed=outlet_bed,
            default_manning=default_manning,
            default_initial_depth=default_initial_depth,
            boundaries=boundaries,
            boundary_series=boundary_series,
            gauges=gauges,
            sources=sources,
            source_series=source_series,
            max_snap_distance_m=max_snap_distance_m,
            epoch=epoch,
        )

    def to_tables(self) -> dict[str, pa.Table]:
        """Export this `Network` as PyArrow tables compatible with `Network.from_tables(**tables)`."""
        from ._tabular import network_to_tables

        return network_to_tables(self)

    def inspect(self, *, duration: Any = None) -> tuple[Diagnostic, ...]:
        """Run pre-flight hydraulic and topology checks on this `Network`."""
        return inspect_network(self, duration=duration)

    def warm_start(self, *, t0: Any = None) -> None:
        """Compute steady 1D gradually varied flow initial conditions in place.

        Forcing is evaluated at `t0`, in seconds or as a timestamp when the network has an epoch. It defaults to
        `start_time`, the time at which the next solve begins. The clock itself does not move.
        """
        warm_start_network(self, t0=t0)

    def set_state_from_result(self, result: Result, *, start_time: Any = None) -> None:
        """Take the initial state from a prior `Result` and continue the clock where that run stopped.

        Reach areas and discharges and storage volumes become the result's final state, and `start_time` becomes
        the result's last sample time. Every later `solve`, `vjp`, ensemble, or sweep of this network then
        evaluates its time-dependent inputs from that time on and reports `times` from it.

        Pass `start_time` (seconds on this network's time axis, or a timestamp when the network has an epoch)
        to place the state at another time. `start_time=0.0` restarts the clock, so the forcing replays from
        its beginning. A result whose epoch differs from the network's needs an explicit `start_time`.

        A run split this way matches the continuous run to the backend's roundoff when the hand-over time is one
        of the continuous run's sample times. Otherwise the continuous run steps across that time and the two
        differ by truncation error.
        """
        area = np.asarray(result.final_area, dtype=np.float64)
        discharge = np.asarray(result.final_discharge, dtype=np.float64)
        if area.ndim != 1 or discharge.ndim != 1 or len(area) != self._cell_count or len(discharge) != self._cell_count:
            raise ValueError(
                f"Result final state lengths ({len(area)}, {len(discharge)}) do not match "
                f"network cell count ({self._cell_count})"
            )
        if not np.isfinite(area).all() or not np.isfinite(discharge).all():
            raise ValueError("Result final_area and final_discharge must contain finite values")
        if np.any(area < 0.0):
            raise ValueError(f"Result final_area contains negative values (min={float(np.min(area)):.3e})")
        resolved_start = self._hot_start_time(result, start_time)

        n_storage = len(self._storage_cells)
        if n_storage > 0:
            s_vol = np.asarray(result.storage_final_volume, dtype=np.float64)
            if s_vol.ndim != 1 or len(s_vol) != n_storage:
                raise ValueError(
                    f"Result storage_final_volume length ({len(s_vol)}) does not match "
                    f"network storage cell count ({n_storage})"
                )
            expected_names = tuple(sc.name for sc in self._storage_cells)
            if result.storage_names and result.storage_names != expected_names:
                raise ValueError(
                    f"Result storage_names {result.storage_names!r} do not match network storage cells {expected_names!r}"
                )
            if not np.isfinite(s_vol).all() or np.any(s_vol < 0.0):
                raise ValueError("Result storage_final_volume must contain finite non-negative values")
            for idx, v in enumerate(s_vol):
                self._storage_cells[idx] = replace(self._storage_cells[idx], initial_volume=float(v))

        for r_idx, info in enumerate(self._reaches.values()):
            sl = slice(info.first, info.first + info.count)
            a_r = area[sl]
            q_r = np.where(a_r > 0.0, discharge[sl], 0.0)
            self._initial[r_idx]["area"] = a_r
            self._initial[r_idx]["discharge"] = q_r
        self._start_time = resolved_start

    def _hot_start_time(self, result: Result, start_time: Any) -> float:
        if start_time is not None:
            resolved = coerce_t0_seconds(start_time, self.epoch, name="start_time")
            if not np.isfinite(resolved):
                raise ValueError(f"start_time must be finite, got {start_time!r}")
            return resolved
        if not _epochs_match(result.epoch, self.epoch):
            raise ValueError(
                f"Result epoch ({result.epoch!s}) differs from network epoch ({self.epoch!s}), so the result's end "
                "time cannot be placed on this network's time axis; pass start_time=... as seconds on this "
                "network's axis or as a timestamp"
            )
        times = np.asarray(result.times, dtype=np.float64)
        if times.ndim != 1 or len(times) == 0 or not np.isfinite(times[-1]):
            raise ValueError("Result times must end in a finite sample time; pass start_time=... to set the clock")
        return float(times[-1])

    def summary(self) -> dict[str, Any]:
        """Return structured network size, discretization, and component counts."""
        total_length = float(sum(info.length for info in self._reaches.values()))
        if self._cells:
            min_dx = float(min(float(np.min(c["dx"])) for c in self._cells))
            max_dx = float(max(float(np.max(c["dx"])) for c in self._cells))
        else:
            min_dx = 0.0
            max_dx = 0.0
        return {
            "reaches": len(self._reaches),
            "cells": self._cell_count,
            "total_length_m": total_length,
            "min_dx_m": min_dx,
            "max_dx_m": max_dx,
            "junctions": len(self._junctions),
            "serial_links": len(self._serial_links),
            "boundaries": len(self._boundaries),
            "gauges": len(self._gauges),
            "lateral_sources": len(self._lateral_sources),
            "structures": len(self._structures),
            "storage_cells": len(self._storage_cells),
            "storage_links": len(self._storage_links),
            "epoch": str(self.epoch) if self.epoch is not None else None,
        }

    def __repr__(self) -> str:
        s = self.summary()
        dx_str = f"{s['min_dx_m']:g} m" if s["min_dx_m"] == s["max_dx_m"] else f"{s['min_dx_m']:g}..{s['max_dx_m']:g} m"
        extras: list[str] = []
        if s["junctions"]:
            extras.append(f"junctions={s['junctions']}")
        if s["structures"]:
            extras.append(f"structures={s['structures']}")
        if s["storage_cells"]:
            extras.append(f"storage={s['storage_cells']}")
        extras.append(f"gauges={s['gauges']}")
        extra_str = ", ".join(extras)
        return (
            f"Network(reaches={s['reaches']}, cells={s['cells']}, "
            f"length={s['total_length_m'] / 1e3:.2f} km, dx={dx_str}, {extra_str})"
        )

    def save(self, directory: str | Path) -> Path:
        """Save this `Network` as a self-contained Parquet + JSON bundle directory."""
        return save_network(self, directory)

    @classmethod
    def load(cls, directory: str | Path) -> Network:
        """Load a `Network` from a saved Parquet + JSON bundle directory."""
        return load_network(directory)

    def to_case(self) -> Case:
        """Assemble contiguous structured array tables and compute CFL neighbor lengths.

        A `Case` clock starts at zero, so every time coordinate is written relative to `start_time`.
        """
        self._validate_ports_assigned()

        cells = np.concatenate(self._cells)
        initial = np.concatenate(self._initial)
        links = np.concatenate([arr.copy() for arr in self._links])

        linked_ports: set[int] = set()
        for up_name, dn_name in self._serial_links:
            up_info = self._reaches[up_name]
            dn_info = self._reaches[dn_name]
            linked_ports.add(up_info.right_port)
            linked_ports.add(dn_info.left_port)
            up_last = up_info.first + up_info.count - 1
            dn_first = dn_info.first
            links[up_last]["right"] = np.uint32(dn_first)
            links[dn_first]["left"] = np.uint32(up_last)

        port_map: dict[int, int] = {}
        active_ports: list[tuple[int, int]] = []
        for old_port, port_entry in enumerate(self._ports):
            if old_port in linked_ports:
                continue
            new_port = len(active_ports)
            port_map[old_port] = new_port
            active_ports.append(port_entry)
            cell_idx, end_id = port_entry
            end_col = "left" if end_id == LEFT_END else "right"
            links[cell_idx][end_col] = np.uint32(PORT_BIT | new_port)

        ports = np.array(active_ports, dtype=PORT_DTYPE) if active_ports else np.empty(0, dtype=PORT_DTYPE)
        if self._junctions:
            junctions = np.empty(len(self._junctions), dtype=JUNCTION_DTYPE)
            junctions["ports"] = np.asarray(
                [(port_map[p1], port_map[p2], port_map[p3]) for p1, p2, p3 in self._junctions],
                dtype=np.uint32,
            )
        else:
            junctions = np.empty(0, dtype=JUNCTION_DTYPE)
        remapped_boundaries = [
            (port_map[p], kind_id, base, amp, start, dur, first_s, s_cnt)
            for p, kind_id, base, amp, start, dur, first_s, s_cnt in self._boundaries
        ]
        boundaries = (
            np.array(remapped_boundaries, dtype=BOUNDARY_DTYPE)
            if remapped_boundaries
            else np.empty(0, dtype=BOUNDARY_DTYPE)
        )
        boundary_samples = (
            np.concatenate(self._boundary_samples)
            if self._boundary_samples
            else np.empty(0, dtype=BOUNDARY_SAMPLE_DTYPE)
        )

        raw_gauges: list[int] = []
        raw_positions: list[float] = []
        for g in self._gauges:
            raw_gauges.append(g.left_cell)
            raw_positions.append(g.left_position)
            if g.right_cell is not None:
                raw_gauges.append(g.right_cell)
                raw_positions.append(g.right_position)
        gauges = np.asarray(raw_gauges, dtype=np.uint32)
        gauge_positions = np.asarray(raw_positions, dtype=np.float64)

        source_rows = [
            (cell, 0, spec.base, spec.amplitude, spec.start, spec.duration, scale, spec.first_sample, spec.sample_count)
            for spec in self._lateral_sources
            for cell, scale in zip(spec.cells, spec.scales)
        ]
        sources = (
            np.array(source_rows, dtype=LATERAL_SOURCE_DTYPE)
            if source_rows
            else np.empty(0, dtype=LATERAL_SOURCE_DTYPE)
        )

        if self._structures:
            structures = np.empty(len(self._structures), dtype=STRUCTURE_DTYPE)
            n_st = len(self._structures)
            idx = 0
            while idx < n_st:
                s0 = self._structures[idx]
                end = idx + 1
                while (
                    end < n_st
                    and self._structures[end].port_a == s0.port_a
                    and self._structures[end].port_b == s0.port_b
                ):
                    end += 1
                gcount = end - idx
                for j in range(idx, end):
                    s = self._structures[j]
                    structures[j] = (
                        (port_map[s.port_a], port_map[s.port_b]),
                        s.kind,
                        s.first_sample,
                        s.sample_count,
                        s.sensor_cell,
                        s.rtc_first_sample,
                        s.rtc_sample_count,
                        s.flags,
                        gcount if j == idx else 0,
                        s.crest,
                        s.width,
                        s.discharge_coeff,
                        s.base,
                        s.amplitude,
                        s.start,
                        s.duration,
                        s.aux0,
                        s.aux1,
                        s.aux2,
                        s.aux3,
                        s.aux4,
                    )
                idx = end
        else:
            structures = np.empty(0, dtype=STRUCTURE_DTYPE)

        if self._section_tables:
            section_tables, section_bins = self._pack_section_tables()
            sec_parts: list[np.ndarray] = []
            for r_cells, r_cs in zip(self._cells, self._cell_sections):
                if r_cs is not None:
                    sec_parts.append(r_cs)
                else:
                    empty_cs = np.zeros(len(r_cells), dtype=CELL_SECTION_DTYPE)
                    empty_cs["table_id"] = INVALID_SECTION
                    sec_parts.append(empty_cs)
            cell_sections = np.concatenate(sec_parts)
        else:
            cell_sections = np.empty(0, dtype=CELL_SECTION_DTYPE)
            section_tables = np.empty(0, dtype=SECTION_TABLE_DTYPE)
            section_bins = np.empty(0, dtype=SECTION_BIN_DTYPE)

        if self._storage_cells:
            storage_cells = np.array(
                [(sc.first_sample, sc.sample_count, sc.initial_volume, sc.rainfall) for sc in self._storage_cells],
                dtype=STORAGE_CELL_DTYPE,
            )
        else:
            storage_cells = np.empty(0, dtype=STORAGE_CELL_DTYPE)

        raw_slinks: list[tuple[int, int, int, int, float, float, float, float, float, float, float]] = []
        for sl in self._storage_links:
            if sl.mode == STORAGE_LINK_RIVER:
                for cid, cw in zip(sl.cells, sl.widths):
                    raw_slinks.append(
                        (
                            STORAGE_LINK_RIVER,
                            sl.law,
                            cid,
                            sl.target_idx,
                            sl.crest,
                            cw,
                            sl.discharge_coeff,
                            sl.aux0,
                            sl.aux1,
                            sl.aux2,
                            sl.aux3,
                        )
                    )
            else:
                raw_slinks.append(
                    (
                        STORAGE_LINK_BASIN,
                        sl.law,
                        sl.source_idx,
                        sl.target_idx,
                        sl.crest,
                        sl.width,
                        sl.discharge_coeff,
                        sl.aux0,
                        sl.aux1,
                        sl.aux2,
                        sl.aux3,
                    )
                )
        if raw_slinks:
            river_deg: dict[int, int] = {}
            basin_deg: dict[int, int] = {}
            for mode, _, src, tgt, *_ in raw_slinks:
                if mode == STORAGE_LINK_RIVER:
                    river_deg[src] = river_deg.get(src, 0) + 1
                else:
                    basin_deg[src] = basin_deg.get(src, 0) + 1
                basin_deg[tgt] = basin_deg.get(tgt, 0) + 1
            storage_links = np.array(
                [
                    (
                        mode,
                        law,
                        src,
                        tgt,
                        river_deg[src] if mode == STORAGE_LINK_RIVER else basin_deg[src],
                        basin_deg[tgt],
                        crest,
                        w,
                        cd,
                        a0,
                        a1,
                        a2,
                        a3,
                    )
                    for mode, law, src, tgt, crest, w, cd, a0, a1, a2, a3 in raw_slinks
                ],
                dtype=STORAGE_LINK_DTYPE,
            )
        else:
            storage_links = np.empty(0, dtype=STORAGE_LINK_DTYPE)

        if self._start_time != 0.0:
            _shift_time_origin(boundaries, boundary_samples, sources, structures, storage_links, self._start_time)

        case = Case(
            cells=cells,
            initial=initial,
            links=links,
            ports=ports,
            junctions=junctions,
            boundaries=boundaries,
            gauges=gauges,
            gauge_positions=gauge_positions,
            boundary_samples=boundary_samples,
            sources=sources,
            structures=structures,
            cell_sections=cell_sections,
            section_tables=section_tables,
            section_bins=section_bins,
            storage_cells=storage_cells,
            storage_links=storage_links,
        )
        case.compute_cfl_lengths()
        return case

    def solve(
        self,
        *,
        duration: Any,
        sample_interval: Any,
        max_step: float = 180.0,
        cfl: float = 0.45,
        backend: Backend = "auto",
        scheme: Scheme = "second",
        cpu_threads: int = 0,
        batch_steps: int = 0,
        metallib: str | Path | None = None,
    ) -> Result:
        """Assemble the case, run the C solver in memory, and interpolate spatial gauges."""
        case = self.to_case()
        dur_s = coerce_duration_seconds(duration, name="duration")
        interval_s = coerce_duration_seconds(sample_interval, name="sample_interval")
        raw = solve(
            case,
            duration=dur_s,
            sample_interval=interval_s,
            max_step=max_step,
            cfl=cfl,
            backend=backend,
            scheme=scheme,
            cpu_threads=cpu_threads,
            batch_steps=batch_steps,
            metallib=metallib,
        )
        return self._interpolate_result(case, raw)

    def vjp(self, **options: Any) -> VJPResult:
        """Pull gauge and final-state cotangents back to the assembled case."""
        return network_vjp(self, **options)

    def _interpolate_result(self, case: Case, raw: Result) -> Result:
        stations = _build_gauge_stations(
            self._gauges,
            case.cells,
            case.cell_sections,
            case.section_tables,
            case.section_bins,
        )
        stage, discharge = _interpolate_gauge_outputs(self._gauges, raw.stage, raw.discharge)
        return replace(
            raw,
            times=raw.times + self._start_time,
            stage=stage,
            discharge=discharge,
            stations=stations,
            epoch=self.epoch,
            storage_names=tuple(sc.name for sc in self._storage_cells),
        )
