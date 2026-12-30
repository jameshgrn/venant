"""Low-level ctypes bindings and NumPy structured arrays for libvenant_c."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass, field, replace
from functools import lru_cache
import importlib.util
import os
from pathlib import Path
import platform
import sys
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

if TYPE_CHECKING:
    import pandas as pd
    import polars as pl
    import pyarrow as pa
    import xarray as xr

    from . import Network

GRAVITY = 9.80665
DRY_DEPTH = 1e-5

PORT_BIT = 0x80000000
LEFT_END = 0
RIGHT_END = 1

DISCHARGE_BOUNDARY = 0
STAGE_BOUNDARY = 1
WALL_BOUNDARY = 2
NORMAL_BOUNDARY = 3
RATING_BOUNDARY = 4

WEIR_STRUCTURE = 0
GATE_STRUCTURE = 1
TIDE_GATE_STRUCTURE = 2
CULVERT_STRUCTURE = 3
BRIDGE_STRUCTURE = 4
PUMP_STRUCTURE = 5
STRUCTURE_FLAG_CIRCULAR = 1
STORAGE_LINK_RIVER = 0
STORAGE_LINK_BASIN = 1
STORAGE_LAW_WEIR = 0
STORAGE_LAW_ORIFICE = 1
STORAGE_LAW_BREACH = 2
STORAGE_LAW_CULVERT = 3
INVALID_SECTION = 0xFFFFFFFF

BACKENDS: dict[str, int] = {
    "metal": 0,
    "cpu": 1,
    "cpu-fp32": 2,
    "cuda": 3,
    "cuda-fp64": 4,
}
VALID_BACKENDS: tuple[str, ...] = ("auto", "metal", "cuda", "cuda-fp64", "cpu", "cpu-fp32")
AUTO_GPU_MIN_CELLS: dict[str, int] = {
    "first": 1024,
    "second": 640,
}
SCHEMES: dict[str, int] = {
    "first": 0,
    "second": 1,
}

Backend = Literal["auto", "metal", "cuda", "cuda-fp64", "cpu", "cpu-fp32"]
ConcreteBackend = Literal["metal", "cuda", "cuda-fp64", "cpu", "cpu-fp32"]
Scheme = Literal["first", "second"]

_METAL_DEVICE_AVAILABLE: bool | None = None
_CUDA_DEVICE_AVAILABLE: bool | None = None

CELL_DTYPE = np.dtype(
    [
        ("bed", np.float64),
        ("width", np.float64),
        ("side_slope", np.float64),
        ("dx", np.float64),
        ("manning", np.float64),
        ("cfl_dx", np.float64),
        ("storage_depth", np.float64),
        ("storage_slope", np.float64),
    ],
    align=True,
)
STATE_DTYPE = np.dtype(
    [
        ("area", np.float64),
        ("discharge", np.float64),
    ],
    align=True,
)
LINKS_DTYPE = np.dtype(
    [
        ("left", np.uint32),
        ("right", np.uint32),
    ],
    align=True,
)
PORT_DTYPE = np.dtype(
    [
        ("cell", np.uint32),
        ("end", np.uint32),
    ],
    align=True,
)
JUNCTION_DTYPE = np.dtype(
    [
        ("ports", np.uint32, (3,)),
    ],
    align=True,
)
BOUNDARY_DTYPE = np.dtype(
    [
        ("port", np.uint32),
        ("kind", np.uint32),
        ("base", np.float64),
        ("amplitude", np.float64),
        ("start", np.float64),
        ("duration", np.float64),
        ("first_sample", np.uint32),
        ("sample_count", np.uint32),
    ],
    align=True,
)
BOUNDARY_SAMPLE_DTYPE = np.dtype(
    [
        ("time", np.float64),
        ("value", np.float64),
    ],
    align=True,
)
SAMPLE_DTYPE = np.dtype(
    [
        ("stage", np.float64),
        ("discharge", np.float64),
    ],
    align=True,
)
LATERAL_SOURCE_DTYPE = np.dtype(
    [
        ("cell", np.uint32),
        ("reserved", np.uint32),
        ("base", np.float64),
        ("amplitude", np.float64),
        ("start", np.float64),
        ("duration", np.float64),
        ("scale", np.float64),
        ("first_sample", np.uint32),
        ("sample_count", np.uint32),
    ],
    align=True,
)
STRUCTURE_DTYPE = np.dtype(
    [
        ("ports", np.uint32, (2,)),
        ("kind", np.uint32),
        ("first_sample", np.uint32),
        ("sample_count", np.uint32),
        ("sensor_cell", np.uint32),
        ("rtc_first_sample", np.uint32),
        ("rtc_sample_count", np.uint32),
        ("flags", np.uint32),
        ("group_count", np.uint32),
        ("crest", np.float64),
        ("width", np.float64),
        ("discharge_coeff", np.float64),
        ("base", np.float64),
        ("amplitude", np.float64),
        ("start", np.float64),
        ("duration", np.float64),
        ("aux0", np.float64),
        ("aux1", np.float64),
        ("aux2", np.float64),
        ("aux3", np.float64),
        ("aux4", np.float64),
    ],
    align=True,
)
STRUCTURE_GRAD_DTYPE = np.dtype(
    [
        ("crest", np.float64),
        ("width", np.float64),
        ("discharge_coeff", np.float64),
        ("base", np.float64),
    ],
    align=True,
)
CELL_SECTION_DTYPE = np.dtype(
    [
        ("table_id", np.uint32),
        ("reserved", np.uint32),
        ("n_left", np.float64),
        ("n_main", np.float64),
        ("n_right", np.float64),
    ],
    align=True,
)
SECTION_TABLE_DTYPE = np.dtype(
    [
        ("bin_offset", np.uint32),
        ("bin_count", np.uint32),
        ("dh", np.float64),
        ("inv_dh", np.float64),
    ],
    align=True,
)
SECTION_BIN_DTYPE = np.dtype(
    [
        ("area", np.float64),
        ("top_width", np.float64),
        ("i1_over_g", np.float64),
        ("a_left", np.float64),
        ("a_right", np.float64),
        ("k0_left", np.float64),
        ("k0_main", np.float64),
        ("k0_right", np.float64),
    ],
    align=True,
)
SECTION_GRAD_DTYPE = np.dtype(
    [
        ("n_left", np.float64),
        ("n_main", np.float64),
        ("n_right", np.float64),
    ],
    align=True,
)
STORAGE_CELL_DTYPE = np.dtype(
    [
        ("first_sample", np.uint32),
        ("sample_count", np.uint32),
        ("initial_volume", np.float64),
        ("rainfall", np.float64),
    ],
    align=True,
)
STORAGE_LINK_DTYPE = np.dtype(
    [
        ("mode", np.uint32),
        ("law", np.uint32),
        ("source_idx", np.uint32),
        ("target_idx", np.uint32),
        ("src_deg", np.uint32),
        ("tgt_deg", np.uint32),
        ("crest", np.float64),
        ("width", np.float64),
        ("discharge_coeff", np.float64),
        ("aux0", np.float64),
        ("aux1", np.float64),
        ("aux2", np.float64),
        ("aux3", np.float64),
    ],
    align=True,
)
STORAGE_SAMPLE_DTYPE = np.dtype(
    [
        ("stage", np.float64),
        ("volume", np.float64),
    ],
    align=True,
)
STORAGE_LINK_GRAD_DTYPE = np.dtype(
    [
        ("crest", np.float64),
        ("width", np.float64),
        ("discharge_coeff", np.float64),
    ],
    align=True,
)

_EXPECTED_ITEMSIZES = (64, 16, 8, 8, 12, 48, 16, 16, 56, 136, 32, 32, 24, 64, 24, 24, 80, 16, 24)
_ACTUAL_ITEMSIZES = tuple(
    dt.itemsize
    for dt in (
        CELL_DTYPE,
        STATE_DTYPE,
        LINKS_DTYPE,
        PORT_DTYPE,
        JUNCTION_DTYPE,
        BOUNDARY_DTYPE,
        BOUNDARY_SAMPLE_DTYPE,
        SAMPLE_DTYPE,
        LATERAL_SOURCE_DTYPE,
        STRUCTURE_DTYPE,
        STRUCTURE_GRAD_DTYPE,
        CELL_SECTION_DTYPE,
        SECTION_TABLE_DTYPE,
        SECTION_BIN_DTYPE,
        SECTION_GRAD_DTYPE,
        STORAGE_CELL_DTYPE,
        STORAGE_LINK_DTYPE,
        STORAGE_SAMPLE_DTYPE,
        STORAGE_LINK_GRAD_DTYPE,
    )
)
assert _ACTUAL_ITEMSIZES == _EXPECTED_ITEMSIZES, (
    f"ABI struct size mismatch: {_ACTUAL_ITEMSIZES} != {_EXPECTED_ITEMSIZES}"
)

_PKG_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _PKG_DIR.parents[1]
_ERR_BUF_CAP = 1024


def _native_search_dirs() -> list[Path]:
    dirs: list[Path] = [_PKG_DIR]
    pkg = sys.modules.get(__package__ or "venant")
    if pkg is not None:
        for entry in getattr(pkg, "__path__", ()):
            p = Path(entry).resolve()
            if p not in dirs:
                dirs.append(p)
    build_dir = _REPO_ROOT / "build"
    if build_dir not in dirs:
        dirs.append(build_dir)
    return dirs


class _VenantCaseView(ctypes.Structure):
    _fields_ = [
        ("cells", ctypes.c_void_p),
        ("cell_count", ctypes.c_size_t),
        ("initial", ctypes.c_void_p),
        ("initial_count", ctypes.c_size_t),
        ("links", ctypes.c_void_p),
        ("link_count", ctypes.c_size_t),
        ("ports", ctypes.c_void_p),
        ("port_count", ctypes.c_size_t),
        ("junctions", ctypes.c_void_p),
        ("junction_count", ctypes.c_size_t),
        ("boundaries", ctypes.c_void_p),
        ("boundary_count", ctypes.c_size_t),
        ("gauges", ctypes.c_void_p),
        ("gauge_count", ctypes.c_size_t),
        ("gauge_positions", ctypes.c_void_p),
        ("gauge_position_count", ctypes.c_size_t),
        ("boundary_samples", ctypes.c_void_p),
        ("boundary_sample_count", ctypes.c_size_t),
        ("sources", ctypes.c_void_p),
        ("source_count", ctypes.c_size_t),
        ("structures", ctypes.c_void_p),
        ("structure_count", ctypes.c_size_t),
        ("cell_sections", ctypes.c_void_p),
        ("cell_section_count", ctypes.c_size_t),
        ("section_tables", ctypes.c_void_p),
        ("section_table_count", ctypes.c_size_t),
        ("section_bins", ctypes.c_void_p),
        ("section_bin_count", ctypes.c_size_t),
        ("storage_cells", ctypes.c_void_p),
        ("storage_cell_count", ctypes.c_size_t),
        ("storage_links", ctypes.c_void_p),
        ("storage_link_count", ctypes.c_size_t),
    ]


class _VenantSolveOptions(ctypes.Structure):
    _fields_ = [
        ("duration", ctypes.c_double),
        ("sample_interval", ctypes.c_double),
        ("max_step", ctypes.c_double),
        ("cfl", ctypes.c_double),
        ("cpu_threads", ctypes.c_uint32),
        ("batch_steps", ctypes.c_uint32),
        ("backend", ctypes.c_int32),
        ("scheme", ctypes.c_int32),
        ("metallib_path", ctypes.c_char_p),
    ]


class _VenantStats(ctypes.Structure):
    _fields_ = [
        ("steps", ctypes.c_uint64),
        ("gpu_seconds", ctypes.c_double),
        ("boundary_volume", ctypes.c_double),
        ("gross_boundary_volume", ctypes.c_double),
        ("device", ctypes.c_char * 128),
    ]


def _resolve_library_path() -> Path:
    env_lib = os.environ.get("VENANT_LIB")
    if env_lib:
        path = Path(env_lib)
        if not path.is_file():
            raise FileNotFoundError(
                f"C solver shared library not found at {path}. Build it with `cmake --build build` or set VENANT_LIB."
            )
        return path
    if sys.platform == "darwin":
        candidates = ("libvenant_c.dylib", "libvenant_c.so")
    elif sys.platform == "win32":
        candidates = ("venant_c.dll", "libvenant_c.dll")
    else:
        candidates = ("libvenant_c.so", "libvenant_c.dylib")
    search_dirs = _native_search_dirs()
    for directory in search_dirs:
        for name in candidates:
            candidate = directory / name
            if candidate.is_file():
                return candidate
    searched = ", ".join(str(d / candidates[0]) for d in search_dirs)
    raise FileNotFoundError(
        f"C solver shared library not found (searched: {searched}). "
        "Install with `pip install .`, build with `cmake --build build`, or set VENANT_LIB."
    )


def _resolve_metallib_path(metallib: str | Path | None) -> bytes | None:
    if metallib is not None:
        raw = os.fspath(metallib)
        return raw.encode("utf-8") if raw else None
    env_metallib = os.environ.get("VENANT_METALLIB")
    if env_metallib:
        return env_metallib.encode("utf-8")
    for directory in _native_search_dirs():
        candidate = directory / "venant.metallib"
        if candidate.is_file():
            return os.fspath(candidate).encode("utf-8")
    return None


@lru_cache(maxsize=4)
def _load_library_from_path(path_str: str) -> ctypes.CDLL:
    lib = ctypes.CDLL(path_str)
    lib.venant_backend_available.argtypes = [ctypes.c_int32]
    lib.venant_backend_available.restype = ctypes.c_int

    lib.venant_sample_times.argtypes = [
        ctypes.c_double,
        ctypes.c_double,
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.venant_sample_times.restype = ctypes.c_int

    lib.venant_compute_cfl_lengths.argtypes = [
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.venant_compute_cfl_lengths.restype = ctypes.c_int

    lib.venant_warm_start.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.venant_warm_start.restype = ctypes.c_int

    lib.venant_warm_start_tabulated.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.venant_warm_start_tabulated.restype = ctypes.c_int

    lib.venant_solve.argtypes = [
        ctypes.POINTER(_VenantCaseView),
        ctypes.POINTER(_VenantSolveOptions),
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(_VenantStats),
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.venant_solve.restype = ctypes.c_int
    lib.venant_sweep_ensemble.argtypes = [ctypes.c_size_t, *lib.venant_solve.argtypes]
    lib.venant_sweep_ensemble.restype = ctypes.c_int
    lib.venant_cuda_device_count.argtypes = []
    lib.venant_cuda_device_count.restype = ctypes.c_int
    lib.venant_select_cuda_device.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_size_t]
    lib.venant_select_cuda_device.restype = ctypes.c_int
    lib.venant_partition_trace.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.venant_partition_trace.restype = ctypes.c_int
    lib.venant_record.argtypes = [ctypes.POINTER(ctypes.c_void_p), *lib.venant_solve.argtypes]
    lib.venant_record.restype = ctypes.c_int
    lib.venant_pullback.argtypes = [ctypes.c_void_p] * 18 + [ctypes.c_char_p, ctypes.c_size_t]
    lib.venant_pullback.restype = ctypes.c_int
    lib.venant_release_trajectory.argtypes = [ctypes.c_void_p]
    lib.venant_release_trajectory.restype = None
    return lib


def _get_library() -> ctypes.CDLL:
    return _load_library_from_path(os.fspath(_resolve_library_path()))


def _check_status(status: int, err_buf: ctypes.Array[ctypes.c_char]) -> None:
    if status == 0:
        return
    message = err_buf.value.decode("utf-8", errors="replace").strip()
    if status == 1:
        raise ValueError(message or "invalid argument in libvenant_c")
    if status == 2:
        raise RuntimeError(message or "runtime error in libvenant_c")
    raise RuntimeError(message or f"libvenant_c failed with status {status}")


def _contiguous_1d(arr: np.ndarray, dtype: np.dtype, name: str) -> np.ndarray:
    out = np.ascontiguousarray(arr, dtype=dtype)
    if out.ndim != 1:
        raise ValueError(f"{name} must be a 1D array, got shape {out.shape}")
    return out


def _data_ptr(arr: np.ndarray) -> ctypes.c_void_p:
    return ctypes.c_void_p(arr.ctypes.data if len(arr) else 0)


def sample_times(duration: float, sample_interval: float) -> np.ndarray:
    """Compute output sample timestamps matching the C++ solver."""
    lib = _get_library()
    err_buf = ctypes.create_string_buffer(_ERR_BUF_CAP)
    count = ctypes.c_size_t(0)
    status = lib.venant_sample_times(
        float(duration),
        float(sample_interval),
        ctypes.byref(count),
        None,
        err_buf,
        _ERR_BUF_CAP,
    )
    _check_status(status, err_buf)
    times = np.empty(count.value, dtype=np.float64)
    status = lib.venant_sample_times(
        float(duration),
        float(sample_interval),
        ctypes.byref(count),
        _data_ptr(times),
        err_buf,
        _ERR_BUF_CAP,
    )
    _check_status(status, err_buf)
    return times


@dataclass(slots=True)
class Case:
    """Zero-copy C-ABI-aligned structured array tables defining a solver case.

    `gauges` lists the cell each raw gauge samples and `gauge_positions` where in that cell it sits,
    from 0 at the cell's left face to 1 at its right face (0.5 is the cell centre). A gauge reports
    its cell's stage and the face mass flux linear between the cell's two faces.
    """

    cells: np.ndarray
    initial: np.ndarray
    links: np.ndarray
    ports: np.ndarray
    junctions: np.ndarray
    boundaries: np.ndarray
    gauges: np.ndarray
    gauge_positions: np.ndarray
    boundary_samples: np.ndarray
    sources: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=LATERAL_SOURCE_DTYPE))
    structures: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=STRUCTURE_DTYPE))
    cell_sections: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=CELL_SECTION_DTYPE))
    section_tables: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=SECTION_TABLE_DTYPE))
    section_bins: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=SECTION_BIN_DTYPE))
    storage_cells: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=STORAGE_CELL_DTYPE))
    storage_links: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=STORAGE_LINK_DTYPE))

    def __post_init__(self) -> None:
        self.cells = _contiguous_1d(self.cells, CELL_DTYPE, "cells")
        self.initial = _contiguous_1d(self.initial, STATE_DTYPE, "initial")
        self.links = _contiguous_1d(self.links, LINKS_DTYPE, "links")
        self.ports = _contiguous_1d(self.ports, PORT_DTYPE, "ports")
        self.junctions = _contiguous_1d(self.junctions, JUNCTION_DTYPE, "junctions")
        self.boundaries = _contiguous_1d(self.boundaries, BOUNDARY_DTYPE, "boundaries")
        self.gauges = _contiguous_1d(self.gauges, np.dtype(np.uint32), "gauges")
        self.gauge_positions = _contiguous_1d(self.gauge_positions, np.dtype(np.float64), "gauge_positions")
        self.boundary_samples = _contiguous_1d(self.boundary_samples, BOUNDARY_SAMPLE_DTYPE, "boundary_samples")
        self.sources = _contiguous_1d(self.sources, LATERAL_SOURCE_DTYPE, "sources")
        self.structures = _contiguous_1d(self.structures, STRUCTURE_DTYPE, "structures")
        self.cell_sections = _contiguous_1d(self.cell_sections, CELL_SECTION_DTYPE, "cell_sections")
        self.section_tables = _contiguous_1d(self.section_tables, SECTION_TABLE_DTYPE, "section_tables")
        self.section_bins = _contiguous_1d(self.section_bins, SECTION_BIN_DTYPE, "section_bins")
        self.storage_cells = _contiguous_1d(self.storage_cells, STORAGE_CELL_DTYPE, "storage_cells")
        self.storage_links = _contiguous_1d(self.storage_links, STORAGE_LINK_DTYPE, "storage_links")

    def compute_cfl_lengths(self) -> None:
        """Populate `cells['cfl_dx']` from link, junction, and structure adjacency."""
        if not self.cells.flags.writeable:
            self.cells = self.cells.copy()
        lib = _get_library()
        err_buf = ctypes.create_string_buffer(_ERR_BUF_CAP)
        status = lib.venant_compute_cfl_lengths(
            len(self.cells),
            _data_ptr(self.cells),
            len(self.links),
            _data_ptr(self.links),
            len(self.ports),
            _data_ptr(self.ports),
            len(self.junctions),
            _data_ptr(self.junctions),
            len(self.structures),
            _data_ptr(self.structures),
            err_buf,
            _ERR_BUF_CAP,
        )
        _check_status(status, err_buf)

    def _to_c_view(self) -> _VenantCaseView:
        return _VenantCaseView(
            cells=_data_ptr(self.cells),
            cell_count=len(self.cells),
            initial=_data_ptr(self.initial),
            initial_count=len(self.initial),
            links=_data_ptr(self.links),
            link_count=len(self.links),
            ports=_data_ptr(self.ports),
            port_count=len(self.ports),
            junctions=_data_ptr(self.junctions),
            junction_count=len(self.junctions),
            boundaries=_data_ptr(self.boundaries),
            boundary_count=len(self.boundaries),
            gauges=_data_ptr(self.gauges),
            gauge_count=len(self.gauges),
            gauge_positions=_data_ptr(self.gauge_positions),
            gauge_position_count=len(self.gauge_positions),
            boundary_samples=_data_ptr(self.boundary_samples),
            boundary_sample_count=len(self.boundary_samples),
            sources=_data_ptr(self.sources),
            source_count=len(self.sources),
            structures=_data_ptr(self.structures),
            structure_count=len(self.structures),
            cell_sections=_data_ptr(self.cell_sections),
            cell_section_count=len(self.cell_sections),
            section_tables=_data_ptr(self.section_tables),
            section_table_count=len(self.section_tables),
            section_bins=_data_ptr(self.section_bins),
            section_bin_count=len(self.section_bins),
            storage_cells=_data_ptr(self.storage_cells),
            storage_cell_count=len(self.storage_cells),
            storage_links=_data_ptr(self.storage_links),
            storage_link_count=len(self.storage_links),
        )


def conveyance_area_from_depth(
    depth: np.ndarray,
    width: np.ndarray,
    side_slope: np.ndarray,
) -> np.ndarray:
    """Compute active conveyance area `h * (width + side_slope * h)`."""
    return depth * (width + side_slope * depth)


def total_area_from_depth(
    depth: np.ndarray,
    width: np.ndarray,
    side_slope: np.ndarray,
    storage_depth: np.ndarray,
    storage_slope: np.ndarray,
) -> np.ndarray:
    """Compute total cross-sectional area including off-channel dead storage above `storage_depth`."""
    over = np.maximum(0.0, depth - storage_depth)
    return depth * (width + side_slope * depth) + storage_slope * over * over


def depth_from_total_area(
    area: np.ndarray,
    width: np.ndarray,
    side_slope: np.ndarray,
    storage_depth: np.ndarray,
    storage_slope: np.ndarray,
) -> np.ndarray:
    """Invert piecewise quadratic `total_area_from_depth` to water depth `h >= 0`."""
    h_base = 2.0 * area / (width + np.sqrt(width * width + 4.0 * side_slope * area))
    a_thresh = storage_depth * (width + side_slope * storage_depth)
    active = (storage_slope > 0.0) & (area > a_thresh)
    if not np.any(active):
        return h_base
    da = np.maximum(0.0, area - a_thresh)
    b_thresh = width + 2.0 * side_slope * storage_depth
    z_tot = side_slope + storage_slope
    dh = 2.0 * da / (b_thresh + np.sqrt(b_thresh * b_thresh + 4.0 * z_tot * da))
    return np.where(active, storage_depth + dh, h_base)


def section_area_from_depth(depth: np.ndarray, dh: float, bins: np.ndarray) -> np.ndarray:
    """Evaluate exact piecewise-quadratic table area `A(h)` matching `section_table.hpp`."""
    h = np.asarray(depth, dtype=np.float64)
    out = np.zeros_like(h, dtype=np.float64)
    pos = h > 0.0
    if not np.any(pos):
        return out
    last = len(bins) - 1
    h_max = last * dh
    inv_dh = 1.0 / dh
    hp = h[pos]
    above = hp >= h_max
    res = np.empty_like(hp)
    if np.any(above):
        s = hp[above] - h_max
        res[above] = bins["area"][last] + bins["top_width"][last] * s
    if np.any(~above):
        hb = hp[~above]
        k = np.minimum(np.floor(hb * inv_dh).astype(np.intp), last - 1)
        s = hb - k * dh
        b0 = bins["top_width"][k]
        b1 = bins["top_width"][k + 1]
        m = (b1 - b0) * inv_dh
        res[~above] = bins["area"][k] + s * (b0 + 0.5 * m * s)
    out[pos] = res
    return out


def section_top_width_from_depth(depth: np.ndarray, dh: float, bins: np.ndarray) -> np.ndarray:
    """Evaluate piecewise-linear table top width `B(h)` matching `section_table.hpp`."""
    h = np.asarray(depth, dtype=np.float64)
    out = np.full_like(h, float(bins["top_width"][0]), dtype=np.float64)
    pos = h > 0.0
    if not np.any(pos):
        return out
    last = len(bins) - 1
    h_max = last * dh
    inv_dh = 1.0 / dh
    hp = h[pos]
    above = hp >= h_max
    res = np.empty_like(hp)
    if np.any(above):
        res[above] = float(bins["top_width"][last])
    if np.any(~above):
        hb = hp[~above]
        k = np.minimum(np.floor(hb * inv_dh).astype(np.intp), last - 1)
        s = hb - k * dh
        b0 = bins["top_width"][k]
        b1 = bins["top_width"][k + 1]
        res[~above] = b0 + (b1 - b0) * inv_dh * s
    out[pos] = res
    return out


def section_depth_from_area(area: np.ndarray, dh: float, bins: np.ndarray) -> np.ndarray:
    """Invert piecewise-quadratic table area `A(h)` to depth `h >= 0`."""
    a = np.asarray(area, dtype=np.float64)
    out = np.zeros_like(a, dtype=np.float64)
    pos = a > 0.0
    if not np.any(pos):
        return out
    last = len(bins) - 1
    h_max = last * dh
    inv_dh = 1.0 / dh
    areas = bins["area"]
    a_max = float(areas[last])
    ap = a[pos]
    above = ap >= a_max
    res = np.empty_like(ap)
    if np.any(above):
        b_max = float(bins["top_width"][last])
        res[above] = h_max + (ap[above] - a_max) / b_max
    if np.any(~above):
        ab = ap[~above]
        k = np.clip(np.searchsorted(areas, ab, side="right") - 1, 0, last - 1)
        da = np.maximum(0.0, ab - areas[k])
        b0 = bins["top_width"][k]
        b1 = bins["top_width"][k + 1]
        m = (b1 - b0) * inv_dh
        disc = np.maximum(0.0, b0 * b0 + 2.0 * m * da)
        denom = b0 + np.sqrt(disc)
        s = np.divide(2.0 * da, denom, out=np.zeros_like(da), where=denom > 0.0)
        res[~above] = k * dh + s
    out[pos] = res
    return out


def section_hydraulics_from_depth(
    depth: np.ndarray,
    dh: float,
    bins: np.ndarray,
    n_left: float,
    n_main: float,
    n_right: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return `(area, top_width, conveyance, beta)` matching `table_hydraulics`."""
    h = np.asarray(depth, dtype=np.float64)
    a_tot = section_area_from_depth(h, dh, bins)
    b_tot = section_top_width_from_depth(h, dh, bins)
    k_tot = np.zeros_like(h, dtype=np.float64)
    beta = np.ones_like(h, dtype=np.float64)
    pos = h > 0.0
    if not np.any(pos):
        return a_tot, b_tot, k_tot, beta
    last = len(bins) - 1
    h_max = last * dh
    inv_dh = 1.0 / dh
    hp = h[pos]
    ap = a_tot[pos]
    above = hp >= h_max
    a_l = np.empty_like(hp)
    a_r = np.empty_like(hp)
    k0_l = np.empty_like(hp)
    k0_m = np.empty_like(hp)
    k0_r = np.empty_like(hp)
    if np.any(above):
        a_max = float(bins["area"][last])
        scale = ap[above] / a_max if a_max > 0.0 else np.ones(int(np.sum(above)), dtype=np.float64)
        k_scale = scale * np.cbrt(scale * scale)
        a_l[above] = float(bins["a_left"][last]) * scale
        a_r[above] = float(bins["a_right"][last]) * scale
        k0_l[above] = float(bins["k0_left"][last]) * k_scale
        k0_m[above] = float(bins["k0_main"][last]) * k_scale
        k0_r[above] = float(bins["k0_right"][last]) * k_scale
    if np.any(~above):
        hb = hp[~above]
        k = np.minimum(np.floor(hb * inv_dh).astype(np.intp), last - 1)
        t = (hb - k * dh) * inv_dh
        omt = 1.0 - t
        a_l[~above] = omt * bins["a_left"][k] + t * bins["a_left"][k + 1]
        a_r[~above] = omt * bins["a_right"][k] + t * bins["a_right"][k + 1]
        k0_l[~above] = omt * bins["k0_left"][k] + t * bins["k0_left"][k + 1]
        k0_m[~above] = omt * bins["k0_main"][k] + t * bins["k0_main"][k + 1]
        k0_r[~above] = omt * bins["k0_right"][k] + t * bins["k0_right"][k + 1]
    a_m = np.maximum(0.0, ap - a_l - a_r)
    inviscid = not (n_main > 0.0 or n_left > 0.0 or n_right > 0.0)
    nl = 1.0 if inviscid else (n_left if n_left > 0.0 else n_main)
    nm = 1.0 if inviscid else n_main
    nr = 1.0 if inviscid else (n_right if n_right > 0.0 else n_main)
    kl = np.where((k0_l > 0.0) & (nl > 0.0), k0_l / nl, 0.0)
    km = np.where((k0_m > 0.0) & (nm > 0.0), k0_m / nm, 0.0)
    kr = np.where((k0_r > 0.0) & (nr > 0.0), k0_r / nr, 0.0)
    kp = kl + km + kr
    sum_k2_a = np.zeros_like(hp)
    for az, kz in ((a_l, kl), (a_m, km), (a_r, kr)):
        mask = (az > 1e-12) & (kz > 0.0)
        sum_k2_a[mask] += (kz[mask] * kz[mask]) / az[mask]
    valid = (kp > 0.0) & (ap > 1e-12)
    bp = np.ones_like(hp)
    bp[valid] = np.maximum(1.0, (ap[valid] / (kp[valid] * kp[valid])) * sum_k2_a[valid])
    k_tot[pos] = 0.0 if inviscid else kp
    beta[pos] = bp
    return a_tot, b_tot, k_tot, beta


@dataclass(frozen=True, slots=True)
class GaugeLocation:
    """Spatial position of a gauge along a named reach."""

    reach: str
    distance_m: float


@dataclass(frozen=True, slots=True)
class GaugeStation:
    """Hydraulic cross-section metadata for a sampled gauge station."""

    name: str
    bed_m: float
    width_m: float
    side_slope: float
    location: GaugeLocation | None = None
    storage_depth_m: float = 0.0
    storage_slope: float = 0.0
    section_dh: float = 0.0
    section_bins: np.ndarray | None = None
    n_left: float = 0.0
    n_main: float = 0.0
    n_right: float = 0.0

    @property
    def is_tabulated(self) -> bool:
        return self.section_bins is not None and self.section_dh > 0.0


@dataclass(frozen=True, slots=True)
class Profile:
    """Whole-network cell-center longitudinal profile extracted from a `Result`."""

    time_s: float
    reach: np.ndarray
    cell_index: np.ndarray
    distance_m: np.ndarray
    dx_m: np.ndarray
    bed_m: np.ndarray
    stage_m: np.ndarray
    depth_m: np.ndarray
    area_m2: np.ndarray
    conveyance_area_m2: np.ndarray
    top_width_m: np.ndarray
    discharge_m3s: np.ndarray
    velocity_ms: np.ndarray
    froude: np.ndarray

    def __len__(self) -> int:
        return int(len(self.cell_index))

    def __repr__(self) -> str:
        n_cells = len(self.cell_index)
        n_reaches = len(dict.fromkeys(self.reach.tolist())) if n_cells else 0
        max_stage = float(np.max(self.stage_m)) if n_cells else 0.0
        max_fr = float(np.max(self.froude)) if n_cells else 0.0
        return (
            f"Profile(reaches={n_reaches}, cells={n_cells}, time_s={self.time_s:g}, "
            f"max_stage={max_stage:.3f} m, max_froude={max_fr:.3f})"
        )

    def to_dict(self) -> dict[str, np.ndarray]:
        """Return 1D NumPy columns for all cells in network order."""
        return {
            "reach": self.reach,
            "cell_index": self.cell_index,
            "distance_m": self.distance_m,
            "dx_m": self.dx_m,
            "bed_m": self.bed_m,
            "stage_m": self.stage_m,
            "depth_m": self.depth_m,
            "area_m2": self.area_m2,
            "conveyance_area_m2": self.conveyance_area_m2,
            "top_width_m": self.top_width_m,
            "discharge_m3s": self.discharge_m3s,
            "velocity_ms": self.velocity_ms,
            "froude": self.froude,
        }

    def to_arrow(self) -> pa.Table:
        """Return a typed PyArrow table of the cell-center longitudinal profile."""
        import pyarrow as pa

        schema = pa.schema(
            [
                pa.field("reach", pa.string(), nullable=False),
                pa.field("cell_index", pa.int64(), nullable=False),
                pa.field("distance_m", pa.float64(), nullable=False),
                pa.field("dx_m", pa.float64(), nullable=False),
                pa.field("bed_m", pa.float64(), nullable=False),
                pa.field("stage_m", pa.float64(), nullable=False),
                pa.field("depth_m", pa.float64(), nullable=False),
                pa.field("area_m2", pa.float64(), nullable=False),
                pa.field("conveyance_area_m2", pa.float64(), nullable=False),
                pa.field("top_width_m", pa.float64(), nullable=False),
                pa.field("discharge_m3s", pa.float64(), nullable=False),
                pa.field("velocity_ms", pa.float64(), nullable=False),
                pa.field("froude", pa.float64(), nullable=False),
            ],
            metadata={"time_s": repr(self.time_s)},
        )
        arrays = [
            pa.array(self.reach.tolist(), type=pa.string()),
            pa.array(self.cell_index, type=pa.int64()),
            pa.array(self.distance_m, type=pa.float64()),
            pa.array(self.dx_m, type=pa.float64()),
            pa.array(self.bed_m, type=pa.float64()),
            pa.array(self.stage_m, type=pa.float64()),
            pa.array(self.depth_m, type=pa.float64()),
            pa.array(self.area_m2, type=pa.float64()),
            pa.array(self.conveyance_area_m2, type=pa.float64()),
            pa.array(self.top_width_m, type=pa.float64()),
            pa.array(self.discharge_m3s, type=pa.float64()),
            pa.array(self.velocity_ms, type=pa.float64()),
            pa.array(self.froude, type=pa.float64()),
        ]
        return pa.Table.from_arrays(arrays, schema=schema)

    def __arrow_c_stream__(self, requested_schema: Any = None) -> Any:
        return self.to_arrow().__arrow_c_stream__(requested_schema=requested_schema)

    def to_dataframe(self) -> pd.DataFrame:
        """Return a tidy Pandas DataFrame of the cell-center longitudinal profile."""
        import pandas as pd

        return pd.DataFrame(self.to_dict())

    def to_polars(self) -> pl.DataFrame:
        """Return a tidy Polars DataFrame of the cell-center longitudinal profile."""
        import polars as pl

        out = pl.from_arrow(self.to_arrow())
        if not isinstance(out, pl.DataFrame):
            raise TypeError(f"expected Polars DataFrame from Arrow table, got {type(out).__name__}")
        return out


@dataclass(frozen=True, slots=True)
class Result:
    """Simulation output, timing, and mass-conservation summary."""

    device: str
    steps: int
    gpu_seconds: float
    boundary_volume: float
    gross_boundary_volume: float
    volume_residual: float
    times: np.ndarray
    stage: np.ndarray
    discharge: np.ndarray
    final_area: np.ndarray
    final_discharge: np.ndarray
    final_flux: np.ndarray
    stations: tuple[GaugeStation, ...]
    epoch: np.datetime64 | None = None
    storage_names: tuple[str, ...] = ()
    storage_stage: np.ndarray = field(default_factory=lambda: np.empty((0, 0), dtype=np.float64))
    storage_volume: np.ndarray = field(default_factory=lambda: np.empty((0, 0), dtype=np.float64))
    storage_final_volume: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))

    @property
    def timestamps(self) -> np.ndarray | None:
        if self.epoch is None:
            return None
        offsets_ns = np.rint(self.times * 1e9).astype(np.int64).astype("timedelta64[ns]")
        return self.epoch.astype("datetime64[ns]") + offsets_ns

    @property
    def gauge_names(self) -> tuple[str, ...]:
        return tuple(s.name for s in self.stations)

    @property
    def depth(self) -> np.ndarray:
        bed_row = np.array([s.bed_m for s in self.stations], dtype=np.float64)
        return np.maximum(0.0, self.stage - bed_row)

    @property
    def conveyance_area(self) -> np.ndarray:
        h = self.depth
        width_row = np.array([s.width_m for s in self.stations], dtype=np.float64)
        side_row = np.array([s.side_slope for s in self.stations], dtype=np.float64)
        out = conveyance_area_from_depth(h, width_row, side_row)
        for j, s in enumerate(self.stations):
            if s.is_tabulated and s.section_bins is not None:
                out[:, j] = section_area_from_depth(h[:, j], s.section_dh, s.section_bins)
        return out

    @property
    def area(self) -> np.ndarray:
        h = self.depth
        width_row = np.array([s.width_m for s in self.stations], dtype=np.float64)
        side_row = np.array([s.side_slope for s in self.stations], dtype=np.float64)
        s_depth_row = np.array([s.storage_depth_m for s in self.stations], dtype=np.float64)
        s_slope_row = np.array([s.storage_slope for s in self.stations], dtype=np.float64)
        out = total_area_from_depth(h, width_row, side_row, s_depth_row, s_slope_row)
        for j, s in enumerate(self.stations):
            if s.is_tabulated and s.section_bins is not None:
                out[:, j] = section_area_from_depth(h[:, j], s.section_dh, s.section_bins)
        return out

    @property
    def top_width(self) -> np.ndarray:
        h = self.depth
        width_row = np.array([s.width_m for s in self.stations], dtype=np.float64)
        side_row = np.array([s.side_slope for s in self.stations], dtype=np.float64)
        s_depth_row = np.array([s.storage_depth_m for s in self.stations], dtype=np.float64)
        s_slope_row = np.array([s.storage_slope for s in self.stations], dtype=np.float64)
        out = width_row + 2.0 * side_row * h + 2.0 * s_slope_row * np.maximum(0.0, h - s_depth_row)
        for j, s in enumerate(self.stations):
            if s.is_tabulated and s.section_bins is not None:
                out[:, j] = section_top_width_from_depth(h[:, j], s.section_dh, s.section_bins)
        return out

    @property
    def velocity(self) -> np.ndarray:
        h = self.depth
        a_conv = self.conveyance_area
        u = np.divide(self.discharge, a_conv, out=np.zeros_like(self.discharge), where=a_conv > 0.0)
        return np.where(h > DRY_DEPTH, u, 0.0)

    @property
    def froude(self) -> np.ndarray:
        """Active-channel Froude number `sqrt(beta) * |u| / sqrt(g * A_conv / B_conv)`."""
        h = self.depth
        a_conv = self.conveyance_area
        width_row = np.array([s.width_m for s in self.stations], dtype=np.float64)
        side_row = np.array([s.side_slope for s in self.stations], dtype=np.float64)
        b_conv = width_row + 2.0 * side_row * h
        beta = np.ones_like(h, dtype=np.float64)
        for j, s in enumerate(self.stations):
            if s.is_tabulated and s.section_bins is not None:
                _, b_tab, _, beta_tab = section_hydraulics_from_depth(
                    h[:, j], s.section_dh, s.section_bins, s.n_left, s.n_main, s.n_right
                )
                b_conv[:, j] = b_tab
                beta[:, j] = beta_tab
        u = self.velocity
        c = np.sqrt(GRAVITY * np.divide(a_conv, b_conv, out=np.zeros_like(a_conv), where=b_conv > 0.0))
        return np.divide(np.sqrt(beta) * np.abs(u), c, out=np.zeros_like(u), where=(h > DRY_DEPTH) & (c > 0.0))

    def to_dict(self) -> dict[str, np.ndarray]:
        """Return time-major 1D NumPy columns for all sampled gauge observations."""
        from ._tabular import result_to_dict

        return result_to_dict(self)

    def to_arrow(self) -> pa.Table:
        """Return a typed PyArrow table with solver run metadata."""
        from ._tabular import result_to_arrow

        return result_to_arrow(self)

    def __arrow_c_stream__(self, requested_schema: Any = None) -> Any:
        return self.to_arrow().__arrow_c_stream__(requested_schema=requested_schema)

    def to_dataframe(self) -> pd.DataFrame:
        """Return a tidy Pandas DataFrame of sampled gauge observations."""
        from ._tabular import result_to_dataframe

        return result_to_dataframe(self)

    def to_polars(self) -> pl.DataFrame:
        """Return a tidy Polars DataFrame of sampled gauge observations."""
        from ._tabular import result_to_polars

        return result_to_polars(self)

    def to_xarray(self) -> xr.Dataset:
        """Return an xarray Dataset indexed by `(time, gauge)` (and `storage` when present)."""
        from ._tabular import result_to_xarray

        return result_to_xarray(self)

    def storage_to_dict(self) -> dict[str, np.ndarray]:
        """Return time-major 1D NumPy columns for all sampled storage-cell hydrographs."""
        from ._tabular import result_storage_to_dict

        return result_storage_to_dict(self)

    def storage_to_arrow(self) -> pa.Table:
        """Return a typed PyArrow table of sampled storage-cell hydrographs for DuckDB/Parquet workflows."""
        from ._tabular import result_storage_to_arrow

        return result_storage_to_arrow(self)

    def storage_to_dataframe(self) -> pd.DataFrame:
        """Return a tidy Pandas DataFrame of sampled storage-cell hydrographs."""
        from ._tabular import result_storage_to_dataframe

        return result_storage_to_dataframe(self)

    def storage_to_polars(self) -> pl.DataFrame:
        """Return a tidy Polars DataFrame of sampled storage-cell hydrographs."""
        from ._tabular import result_storage_to_polars

        return result_storage_to_polars(self)

    def __repr__(self) -> str:
        gpu_part = f", gpu_ms={self.gpu_seconds * 1e3:.2f}" if self.gpu_seconds > 0.0 else ""
        storage_part = f", storage={len(self.storage_names)}" if self.storage_names else ""
        return (
            f"Result(device={self.device!r}, steps={self.steps}{gpu_part}, "
            f"samples={len(self.times)}, gauges={len(self.stations)}{storage_part}, "
            f"cells={len(self.final_area)}, vol_residual={self.volume_residual:.2e} m^3)"
        )

    def final_profile(self, network: Network) -> Profile:
        """Build a whole-network cell-center longitudinal profile of the final state.

        Discharge is `final_flux`, the mass flux a gauge at the cell centre reports, and velocity and
        Froude number divide it by the final area. `final_discharge` is the stored momentum variable a
        hot start resumes from, not the flux through the cell.
        """
        n_cells = network._cell_count
        if len(self.final_area) != n_cells or len(self.final_flux) != n_cells:
            raise ValueError(
                f"Result cell count ({len(self.final_area)}, {len(self.final_flux)}) "
                f"does not match network cell count ({n_cells})"
            )
        area = np.ascontiguousarray(self.final_area, dtype=np.float64)
        q = np.ascontiguousarray(self.final_flux, dtype=np.float64)
        reach_col = np.empty(n_cells, dtype=object)
        cell_index = np.empty(n_cells, dtype=np.int64)
        distance_m = np.empty(n_cells, dtype=np.float64)
        dx_m = np.empty(n_cells, dtype=np.float64)
        bed_m = np.empty(n_cells, dtype=np.float64)
        width = np.empty(n_cells, dtype=np.float64)
        side_slope = np.empty(n_cells, dtype=np.float64)
        s_depth = np.empty(n_cells, dtype=np.float64)
        s_slope = np.empty(n_cells, dtype=np.float64)

        for r_idx, (r_name, info) in enumerate(network._reaches.items()):
            sl = slice(info.first, info.first + info.count)
            cells_r = network._cells[r_idx]
            reach_col[sl] = r_name
            cell_index[sl] = np.arange(info.count, dtype=np.int64)
            distance_m[sl] = info.centers
            dx_m[sl] = cells_r["dx"]
            bed_m[sl] = cells_r["bed"]
            width[sl] = cells_r["width"]
            side_slope[sl] = cells_r["side_slope"]
            s_depth[sl] = cells_r["storage_depth"]
            s_slope[sl] = cells_r["storage_slope"]

        depth = depth_from_total_area(area, width, side_slope, s_depth, s_slope)
        a_conv = conveyance_area_from_depth(depth, width, side_slope)
        b_conv = width + 2.0 * side_slope * depth
        top_w = b_conv + 2.0 * s_slope * np.maximum(0.0, depth - s_depth)
        beta = np.ones(n_cells, dtype=np.float64)

        if network._section_tables:
            for r_idx, info in enumerate(network._reaches.values()):
                csec = network._cell_sections[r_idx]
                if csec is None:
                    continue
                for local_i in range(info.count):
                    tid = int(csec["table_id"][local_i])
                    if tid == INVALID_SECTION or tid >= len(network._section_tables):
                        continue
                    g_i = info.first + local_i
                    sec = network._section_tables[tid]
                    h_i = float(section_depth_from_area(np.array([area[g_i]]), sec.dh, sec.bins)[0])
                    depth[g_i] = h_i
                    a_tab, b_tab, _, beta_tab = section_hydraulics_from_depth(
                        np.array([h_i]),
                        sec.dh,
                        sec.bins,
                        float(csec["n_left"][local_i]),
                        float(csec["n_main"][local_i]),
                        float(csec["n_right"][local_i]),
                    )
                    a_conv[g_i] = float(a_tab[0])
                    b_conv[g_i] = float(b_tab[0])
                    top_w[g_i] = float(b_tab[0])
                    beta[g_i] = float(beta_tab[0])

        stage = bed_m + depth
        u = np.divide(q, a_conv, out=np.zeros_like(q), where=a_conv > 0.0)
        u = np.where(depth > DRY_DEPTH, u, 0.0)
        c = np.sqrt(GRAVITY * np.divide(a_conv, b_conv, out=np.zeros_like(a_conv), where=b_conv > 0.0))
        fr = np.divide(np.sqrt(beta) * np.abs(u), c, out=np.zeros_like(u), where=(depth > DRY_DEPTH) & (c > 0.0))
        return Profile(
            time_s=float(self.times[-1]) if len(self.times) else 0.0,
            reach=reach_col,
            cell_index=cell_index,
            distance_m=distance_m,
            dx_m=dx_m,
            bed_m=bed_m,
            stage_m=stage,
            depth_m=depth,
            area_m2=area,
            conveyance_area_m2=a_conv,
            top_width_m=top_w,
            discharge_m3s=q,
            velocity_ms=u,
            froude=fr,
        )


def _metal_available() -> bool:
    global _METAL_DEVICE_AVAILABLE
    if _METAL_DEVICE_AVAILABLE is not None:
        return _METAL_DEVICE_AVAILABLE
    try:
        lib = _get_library()
        _METAL_DEVICE_AVAILABLE = bool(lib.venant_backend_available(BACKENDS["metal"]))
    except OSError:
        return False
    return _METAL_DEVICE_AVAILABLE


def _cuda_available() -> bool:
    global _CUDA_DEVICE_AVAILABLE
    if _CUDA_DEVICE_AVAILABLE is not None:
        return _CUDA_DEVICE_AVAILABLE
    try:
        lib = _get_library()
        _CUDA_DEVICE_AVAILABLE = bool(lib.venant_backend_available(BACKENDS["cuda"]))
    except OSError:
        return False
    return _CUDA_DEVICE_AVAILABLE


def backends(*, metallib: str | Path | None = None) -> tuple[ConcreteBackend, ...]:
    """Return concrete execution backends available on this host."""
    try:
        lib = _get_library()
    except OSError:
        return ()
    order: tuple[ConcreteBackend, ...] = ("cpu", "cpu-fp32", "metal", "cuda", "cuda-fp64")
    available: list[ConcreteBackend] = []
    for name in order:
        if not bool(lib.venant_backend_available(BACKENDS[name])):
            continue
        if name == "metal":
            resolved = _resolve_metallib_path(metallib)
            if resolved is None or not Path(resolved.decode("utf-8")).is_file():
                continue
        available.append(name)
    return tuple(available)


def doctor(*, metallib: str | Path | None = None) -> dict[str, Any]:
    """Inspect native library, GPU backend availability, and optional Python integrations."""
    from . import __version__

    lib_path: str | None = None
    lib_error: str | None = None
    lib: ctypes.CDLL | None = None
    try:
        resolved_lib = _resolve_library_path()
        lib_path = str(resolved_lib)
        lib = _load_library_from_path(os.fspath(resolved_lib))
    except OSError as exc:
        lib_error = str(exc)

    metallib_bytes = _resolve_metallib_path(metallib)
    metallib_path = metallib_bytes.decode("utf-8") if metallib_bytes is not None else None
    metallib_exists = metallib_path is not None and Path(metallib_path).is_file()

    order: tuple[ConcreteBackend, ...] = ("cpu", "cpu-fp32", "metal", "cuda", "cuda-fp64")
    backend_map: dict[str, bool] = {}
    for name in order:
        ok = lib is not None and bool(lib.venant_backend_available(BACKENDS[name]))
        if name == "metal":
            ok = ok and metallib_exists
        backend_map[name] = ok

    cuda_count = int(lib.venant_cuda_device_count()) if lib is not None else 0
    avail = [name for name in order if backend_map[name]]
    default_gpu: str | None = "cuda" if backend_map["cuda"] else ("metal" if backend_map["metal"] else None)

    optional_names = ("pyarrow", "duckdb", "pandas", "polars", "xarray", "geopandas", "torch", "jax")
    optional_packages = {pkg: importlib.util.find_spec(pkg) is not None for pkg in optional_names}

    return {
        "ok": lib is not None and backend_map["cpu"],
        "version": __version__,
        "platform": sys.platform,
        "machine": platform.machine(),
        "python": platform.python_version(),
        "library_path": lib_path,
        "library_error": lib_error,
        "metallib_path": metallib_path,
        "metallib_exists": metallib_exists,
        "backends": backend_map,
        "available_backends": avail,
        "cuda_device_count": cuda_count,
        "default_gpu_backend": default_gpu,
        "optional_packages": optional_packages,
    }


def resolve_backend(
    backend: Backend,
    *,
    cell_count: int,
    scheme: Scheme = "second",
    metallib: str | Path | None = None,
) -> ConcreteBackend:
    """Resolve `'auto'` to `'cpu'` below the scheme cell-count crossover and `'cuda'` or `'metal'` at or above it."""
    if backend not in VALID_BACKENDS:
        raise ValueError(f"unknown backend {backend!r}; expected one of {VALID_BACKENDS}")
    if scheme not in SCHEMES:
        raise ValueError(f"unknown scheme {scheme!r}; expected one of {tuple(SCHEMES)}")
    if cell_count < 0:
        raise ValueError(f"cell_count must be non-negative, got {cell_count}")
    if backend == "metal":
        return "metal"
    if backend == "cuda":
        return "cuda"
    if backend == "cuda-fp64":
        return "cuda-fp64"
    if backend == "cpu":
        return "cpu"
    if backend == "cpu-fp32":
        return "cpu-fp32"
    if cell_count < AUTO_GPU_MIN_CELLS[scheme]:
        return "cpu"
    if _cuda_available():
        return "cuda"
    if not _metal_available():
        return "cpu"
    resolved_metallib = _resolve_metallib_path(metallib)
    if resolved_metallib is None or not Path(resolved_metallib.decode("utf-8")).is_file():
        return "cpu"
    return "metal"


def solve(
    case: Case,
    *,
    duration: float,
    sample_interval: float,
    max_step: float = 180.0,
    cfl: float = 0.45,
    backend: Backend = "auto",
    scheme: Scheme = "first",
    cpu_threads: int = 0,
    batch_steps: int = 0,
    metallib: str | Path | None = None,
    _members: int = 0,
    _trajectory: ctypes.c_void_p | None = None,
) -> Result:
    """Solve a prepared `Case` in memory via `libvenant_c`."""
    # Project small signed perturbations about an exactly dry state before
    # validation and volume accounting. Never modify the caller's case.
    if len(case.initial) == len(case.cells) and np.any(case.initial["area"] < 0):
        c = case.cells
        dry = total_area_from_depth(
            np.full(len(c), DRY_DEPTH), c["width"], c["side_slope"], c["storage_depth"], c["storage_slope"]
        )
        if len(case.cell_sections) == len(c) and len(case.section_tables) > 0:
            for idx in range(len(c)):
                tid = int(case.cell_sections["table_id"][idx])
                if tid != INVALID_SECTION and tid < len(case.section_tables):
                    hdr = case.section_tables[tid]
                    b_slice = case.section_bins[int(hdr["bin_offset"]) : int(hdr["bin_offset"]) + int(hdr["bin_count"])]
                    dry[idx] = float(section_area_from_depth(np.array([DRY_DEPTH]), float(hdr["dh"]), b_slice)[0])
        initial = case.initial.copy()
        mask = (initial["area"] < 0) & (initial["area"] >= -dry) & (initial["discharge"] == 0)
        initial["area"][mask] = 0.0
        case = replace(case, initial=initial)
    cell_count = len(case.cells)
    effective_backend = resolve_backend(
        backend,
        cell_count=cell_count,
        scheme=scheme,
        metallib=metallib,
    )
    if cpu_threads < 0:
        raise ValueError(f"cpu_threads must be non-negative, got {cpu_threads}")
    if batch_steps < 0:
        raise ValueError(f"batch_steps must be non-negative, got {batch_steps}")

    lib = _get_library()
    times = sample_times(duration, sample_interval)
    time_count = len(times)
    gauge_count = len(case.gauges)

    sample_cap = time_count * gauge_count
    samples_buf = np.empty(sample_cap, dtype=SAMPLE_DTYPE)
    final_buf = np.empty(cell_count, dtype=STATE_DTYPE)
    final_flux = np.empty(cell_count, dtype=np.float64)
    storage_count = len(case.storage_cells)
    storage_sample_cap = time_count * storage_count
    storage_samples_buf = np.empty(storage_sample_cap, dtype=STORAGE_SAMPLE_DTYPE)
    storage_final_buf = np.empty(storage_count, dtype=np.float64)

    case_view = case._to_c_view()
    options = _VenantSolveOptions(
        duration=float(duration),
        sample_interval=float(sample_interval),
        max_step=float(max_step),
        cfl=float(cfl),
        cpu_threads=int(cpu_threads),
        batch_steps=int(batch_steps),
        backend=BACKENDS[effective_backend],
        scheme=SCHEMES[scheme],
        metallib_path=_resolve_metallib_path(metallib),
    )
    stats = _VenantStats()
    err_buf = ctypes.create_string_buffer(_ERR_BUF_CAP)

    dispatch = lib.venant_sweep_ensemble if _members else lib.venant_solve
    extra: list[Any] = [_members] if _members else []
    if _trajectory is not None:
        dispatch = lib.venant_record
        extra = [ctypes.byref(_trajectory)]
    status = dispatch(
        *extra,
        ctypes.byref(case_view),
        ctypes.byref(options),
        _data_ptr(samples_buf),
        sample_cap,
        _data_ptr(final_buf),
        cell_count,
        _data_ptr(final_flux),
        cell_count,
        _data_ptr(storage_samples_buf),
        storage_sample_cap,
        _data_ptr(storage_final_buf),
        storage_count,
        ctypes.byref(stats),
        err_buf,
        _ERR_BUF_CAP,
    )
    _check_status(status, err_buf)

    samples_2d = samples_buf.reshape((time_count, gauge_count))
    stage = np.ascontiguousarray(samples_2d["stage"], dtype=np.float64)
    discharge = np.ascontiguousarray(samples_2d["discharge"], dtype=np.float64)
    final_area = np.ascontiguousarray(final_buf["area"], dtype=np.float64)
    final_discharge = np.ascontiguousarray(final_buf["discharge"], dtype=np.float64)
    storage_2d = storage_samples_buf.reshape((time_count, storage_count))
    storage_stage = np.ascontiguousarray(storage_2d["stage"], dtype=np.float64)
    storage_volume = np.ascontiguousarray(storage_2d["volume"], dtype=np.float64)
    storage_final_volume = np.ascontiguousarray(storage_final_buf, dtype=np.float64)

    dx = case.cells["dx"]
    initial_volume = float(np.sum(case.initial["area"] * dx, dtype=np.float64))
    delta_volume = float(np.sum((final_area - case.initial["area"]) * dx, dtype=np.float64))
    if storage_count > 0:
        s_init = case.storage_cells["initial_volume"]
        initial_volume += float(np.sum(s_init, dtype=np.float64))
        delta_volume += float(np.sum(storage_final_volume - s_init, dtype=np.float64))
    denom = max(initial_volume, float(stats.gross_boundary_volume), 1.0)
    volume_residual = abs(delta_volume - float(stats.boundary_volume)) / denom

    device = stats.device.decode("utf-8", errors="replace").rstrip("\x00")

    def _station_for_cell(cell_idx: int) -> GaugeStation:
        sec_dh = 0.0
        sec_bins = None
        nl = nm = nr = 0.0
        if len(case.cell_sections) == len(case.cells) and len(case.section_tables) > 0:
            tid = int(case.cell_sections["table_id"][cell_idx])
            if tid != INVALID_SECTION and tid < len(case.section_tables):
                hdr = case.section_tables[tid]
                sec_dh = float(hdr["dh"])
                sec_bins = case.section_bins[
                    int(hdr["bin_offset"]) : int(hdr["bin_offset"]) + int(hdr["bin_count"])
                ].copy()
                nl = float(case.cell_sections["n_left"][cell_idx])
                nm = float(case.cell_sections["n_main"][cell_idx])
                nr = float(case.cell_sections["n_right"][cell_idx])
        return GaugeStation(
            name=f"cell_{int(cell_idx)}",
            bed_m=float(case.cells["bed"][cell_idx]),
            width_m=float(case.cells["width"][cell_idx]),
            side_slope=float(case.cells["side_slope"][cell_idx]),
            location=None,
            storage_depth_m=float(case.cells["storage_depth"][cell_idx]),
            storage_slope=float(case.cells["storage_slope"][cell_idx]),
            section_dh=sec_dh,
            section_bins=sec_bins,
            n_left=nl,
            n_main=nm,
            n_right=nr,
        )

    stations = tuple(_station_for_cell(int(cell_idx)) for cell_idx in (() if _members else case.gauges))

    return Result(
        device=device,
        steps=int(stats.steps),
        gpu_seconds=float(stats.gpu_seconds),
        boundary_volume=float(stats.boundary_volume),
        gross_boundary_volume=float(stats.gross_boundary_volume),
        volume_residual=volume_residual,
        times=times,
        stage=stage,
        discharge=discharge,
        final_area=final_area,
        final_discharge=final_discharge,
        final_flux=final_flux,
        stations=stations,
        storage_names=tuple(f"storage_{s}" for s in range(storage_count)),
        storage_stage=storage_stage,
        storage_volume=storage_volume,
        storage_final_volume=storage_final_volume,
    )
