"""Batched single-dispatch ensemble runner and table-driven parameter sweeps."""

from __future__ import annotations

from collections.abc import Sequence
import copy
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from ._core import (
    BOUNDARY_DTYPE,
    BOUNDARY_SAMPLE_DTYPE,
    CELL_DTYPE,
    CELL_SECTION_DTYPE,
    DISCHARGE_BOUNDARY,
    INVALID_SECTION,
    JUNCTION_DTYPE,
    LATERAL_SOURCE_DTYPE,
    LINKS_DTYPE,
    PORT_BIT,
    PORT_DTYPE,
    SECTION_BIN_DTYPE,
    SECTION_TABLE_DTYPE,
    STATE_DTYPE,
    STORAGE_CELL_DTYPE,
    STORAGE_LINK_DTYPE,
    STORAGE_LINK_RIVER,
    STRUCTURE_DTYPE,
    WALL_BOUNDARY,
    Backend,
    Case,
    Result,
    Scheme,
    depth_from_total_area,
    solve,
)
from ._hydraulics import warm_start_network
from ._tabular import _as_float64_array, _as_str_list, _extract_columns, _row_count
from ._time import coerce_duration_seconds, format_epoch_iso

if TYPE_CHECKING:
    import pandas as pd
    import polars as pl
    import pyarrow as pa
    import xarray as xr

    from . import Network

__all__ = [
    "EnsembleResult",
    "solve_ensemble",
    "sweep_ensemble",
]

_CELL_INDEX_MASK = np.uint32(0x7FFFFFFF)
_PORT_BIT_U32 = np.uint32(PORT_BIT)

# Column validation bounds: (lower_bound, strict_inequality)
_COL_BOUNDS: dict[str, tuple[float | None, bool]] = {
    "manning_scale": (0.0, True),
    "manning": (0.0, False),
    "n_left_scale": (0.0, True),
    "n_main_scale": (0.0, True),
    "n_right_scale": (0.0, True),
    "n_left": (0.0, False),
    "n_main": (0.0, False),
    "n_right": (0.0, False),
    "bed_offset": (None, False),
    "width_scale": (0.0, True),
    "inflow_scale": (0.0, False),
    "boundary_scale": (0.0, False),
    "lateral_scale": (0.0, False),
    "source_scale": (0.0, False),
}


@dataclass(frozen=True, slots=True)
class EnsembleResult:
    """Combined output of a batched multi-network or parameter-sweep simulation.

    Each member `Result` in `results` carries its own interpolated gauge hydrographs
    and final cell states, while `steps`, `gpu_seconds`, `boundary_volume`,
    `gross_boundary_volume`, and `volume_residual` reflect the packed executing shard.
    """

    run_ids: tuple[str, ...]
    results: tuple[Result, ...]
    device: str
    steps: int
    gpu_seconds: float
    total_volume_residual: float

    def __repr__(self) -> str:
        gpu_part = f", gpu_ms={self.gpu_seconds * 1e3:.2f}" if self.gpu_seconds > 0.0 else ""
        return (
            f"EnsembleResult(members={len(self.results)}, device={self.device!r}, "
            f"steps={self.steps}{gpu_part}, total_vol_residual={self.total_volume_residual:.2e} m^3)"
        )

    def _stack_3d(self, attr: str) -> np.ndarray:
        if not self.results:
            raise ValueError("ensemble has no results")
        gauge_counts = {r.stage.shape[1] for r in self.results}
        if len(gauge_counts) > 1:
            raise ValueError(
                "3D array view requires uniform gauge count across ensemble members; "
                "use to_arrow() / to_dataframe() or results[i]"
            )
        time_counts = {r.stage.shape[0] for r in self.results}
        if len(time_counts) > 1:
            raise ValueError(
                "3D array view requires uniform time count across ensemble members; "
                "use to_arrow() / to_dataframe() or results[i]"
            )
        stacked = np.stack([getattr(r, attr) for r in self.results], axis=0)
        return np.ascontiguousarray(stacked, dtype=np.float64)

    @property
    def epoch(self) -> np.datetime64 | None:
        return self.results[0].epoch if self.results else None

    @property
    def timestamps(self) -> np.ndarray | None:
        ep = self.epoch
        if ep is None:
            return None
        offsets_ns = np.rint(self.times * 1e9).astype(np.int64).astype("timedelta64[ns]")
        return ep.astype("datetime64[ns]") + offsets_ns

    @property
    def times(self) -> np.ndarray:
        if not self.results:
            raise ValueError("ensemble has no results")
        time_counts = {len(r.times) for r in self.results}
        if len(time_counts) > 1:
            raise ValueError("times requires uniform time count across ensemble members")
        return np.asarray(self.results[0].times, dtype=np.float64)

    @property
    def stage(self) -> np.ndarray:
        return self._stack_3d("stage")

    @property
    def depth(self) -> np.ndarray:
        return self._stack_3d("depth")

    @property
    def discharge(self) -> np.ndarray:
        return self._stack_3d("discharge")

    @property
    def velocity(self) -> np.ndarray:
        return self._stack_3d("velocity")

    @property
    def froude(self) -> np.ndarray:
        return self._stack_3d("froude")

    def to_arrow(self) -> pa.Table:
        """Return a typed PyArrow table concatenating all ensemble member hydrographs."""
        import pyarrow as pa

        from ._tabular import result_to_arrow

        ep = self.epoch
        fields = [pa.field("run_id", pa.string(), nullable=False)]
        if ep is not None:
            fields.append(pa.field("timestamp", pa.timestamp("ns", tz="UTC"), nullable=False))
        fields.extend(
            [
                pa.field("time_s", pa.float64(), nullable=False),
                pa.field("gauge", pa.string(), nullable=False),
                pa.field("reach", pa.string(), nullable=True),
                pa.field("distance_m", pa.float64(), nullable=True),
                pa.field("bed_m", pa.float64(), nullable=False),
                pa.field("stage_m", pa.float64(), nullable=False),
                pa.field("depth_m", pa.float64(), nullable=False),
                pa.field("discharge_m3_s", pa.float64(), nullable=False),
                pa.field("velocity_m_s", pa.float64(), nullable=False),
                pa.field("froude", pa.float64(), nullable=False),
            ]
        )
        metadata = {
            "device": self.device,
            "steps": str(self.steps),
            "gpu_seconds": repr(self.gpu_seconds),
            "total_volume_residual": repr(self.total_volume_residual),
        }
        if ep is not None:
            metadata["epoch"] = format_epoch_iso(ep)
        schema = pa.schema(fields, metadata=metadata)
        if not self.results:
            return schema.empty_table()

        tables: list[pa.Table] = []
        for run_id, res in zip(self.run_ids, self.results):
            tbl = result_to_arrow(res)
            run_col = pa.array([run_id] * tbl.num_rows, type=pa.string())
            tables.append(pa.Table.from_arrays([run_col, *tbl.columns], schema=schema))
        return pa.concat_tables(tables)

    def __arrow_c_stream__(self, requested_schema: Any = None) -> Any:
        return self.to_arrow().__arrow_c_stream__(requested_schema=requested_schema)

    def to_dataframe(self) -> pd.DataFrame:
        """Return a tidy Pandas DataFrame concatenating all ensemble member hydrographs."""
        import pandas as pd

        from ._tabular import result_to_dict

        if not self.results:
            return pd.DataFrame(
                columns=pd.Index(
                    [
                        "run_id",
                        "time_s",
                        "gauge",
                        "reach",
                        "distance_m",
                        "bed_m",
                        "stage_m",
                        "depth_m",
                        "discharge_m3_s",
                        "velocity_m_s",
                        "froude",
                    ]
                )
            )
        frames: list[pd.DataFrame] = []
        for run_id, res in zip(self.run_ids, self.results):
            cols = result_to_dict(res)
            n_rows = len(cols["time_s"])
            frame_cols: dict[str, Any] = {"run_id": np.full(n_rows, run_id, dtype=object)}
            frame_cols.update(cols)
            frames.append(pd.DataFrame(frame_cols))
        return pd.concat(frames, ignore_index=True)

    def to_polars(self) -> pl.DataFrame:
        """Return a tidy Polars DataFrame via Arrow."""
        import polars as pl

        df = pl.from_arrow(self.to_arrow())
        if not isinstance(df, pl.DataFrame):
            raise TypeError(f"expected Polars DataFrame from Arrow table, got {type(df).__name__}")
        return df

    def storage_to_arrow(self) -> pa.Table:
        """Return a typed PyArrow table concatenating all ensemble member storage-cell hydrographs."""
        import pyarrow as pa

        from ._tabular import result_storage_to_arrow

        ep = self.epoch
        fields = [pa.field("run_id", pa.string(), nullable=False)]
        if ep is not None:
            fields.append(pa.field("timestamp", pa.timestamp("ns", tz="UTC"), nullable=False))
        fields.extend(
            [
                pa.field("time_s", pa.float64(), nullable=False),
                pa.field("storage", pa.string(), nullable=False),
                pa.field("stage_m", pa.float64(), nullable=False),
                pa.field("volume_m3", pa.float64(), nullable=False),
            ]
        )
        metadata = {
            "device": self.device,
            "steps": str(self.steps),
            "gpu_seconds": repr(self.gpu_seconds),
            "total_volume_residual": repr(self.total_volume_residual),
        }
        if ep is not None:
            metadata["epoch"] = format_epoch_iso(ep)
        schema = pa.schema(fields, metadata=metadata)
        if not self.results:
            return schema.empty_table()

        tables: list[pa.Table] = []
        for run_id, res in zip(self.run_ids, self.results):
            tbl = result_storage_to_arrow(res)
            run_col = pa.array([run_id] * tbl.num_rows, type=pa.string())
            tables.append(pa.Table.from_arrays([run_col, *tbl.columns], schema=schema))
        return pa.concat_tables(tables)

    def storage_to_dataframe(self) -> pd.DataFrame:
        """Return a tidy Pandas DataFrame concatenating all ensemble member storage-cell hydrographs."""
        import pandas as pd

        from ._tabular import result_storage_to_dict

        if not self.results:
            return pd.DataFrame(columns=pd.Index(["run_id", "time_s", "storage", "stage_m", "volume_m3"]))
        frames: list[pd.DataFrame] = []
        for run_id, res in zip(self.run_ids, self.results):
            cols = result_storage_to_dict(res)
            n_rows = len(cols["time_s"])
            frame_cols: dict[str, Any] = {"run_id": np.full(n_rows, run_id, dtype=object)}
            frame_cols.update(cols)
            frames.append(pd.DataFrame(frame_cols))
        return pd.concat(frames, ignore_index=True)

    def storage_to_polars(self) -> pl.DataFrame:
        """Return a tidy Polars DataFrame of ensemble storage-cell hydrographs via Arrow."""
        import polars as pl

        df = pl.from_arrow(self.storage_to_arrow())
        if not isinstance(df, pl.DataFrame):
            raise TypeError(f"expected Polars DataFrame from Arrow table, got {type(df).__name__}")
        return df

    def to_xarray(self) -> xr.Dataset:
        """Return a 3D xarray Dataset indexed by `(run, time, gauge)`."""
        import xarray as xr

        stage = self.stage
        ref = self.results[0]
        ref_names = ref.gauge_names
        for res in self.results[1:]:
            if res.gauge_names != ref_names:
                raise ValueError(
                    "to_xarray() requires uniform gauge names across ensemble members; "
                    "use to_arrow() or to_dataframe() for heterogeneous gauges"
                )

        coords: dict[str, Any] = {
            "run": ("run", list(self.run_ids)),
            "time": ("time", self.times, {"units": "s"}),
            "gauge": ("gauge", list(ref_names)),
        }
        ts = self.timestamps
        if ts is not None:
            coords["timestamp"] = ("time", ts)
        beds = np.array([[s.bed_m for s in res.stations] for res in self.results], dtype=np.float64)
        widths = np.array([[s.width_m for s in res.stations] for res in self.results], dtype=np.float64)
        slopes = np.array([[s.side_slope for s in res.stations] for res in self.results], dtype=np.float64)
        storage_depths = np.array([[s.storage_depth_m for s in res.stations] for res in self.results], dtype=np.float64)
        storage_slopes = np.array([[s.storage_slope for s in res.stations] for res in self.results], dtype=np.float64)

        coords["bed_m"] = (
            ("gauge", beds[0], {"units": "m"}) if np.all(beds == beds[0]) else (("run", "gauge"), beds, {"units": "m"})
        )
        coords["width_m"] = (
            ("gauge", widths[0], {"units": "m"})
            if np.all(widths == widths[0])
            else (("run", "gauge"), widths, {"units": "m"})
        )
        coords["side_slope"] = ("gauge", slopes[0]) if np.all(slopes == slopes[0]) else (("run", "gauge"), slopes)
        coords["storage_depth_m"] = (
            ("gauge", storage_depths[0], {"units": "m"})
            if np.all(storage_depths == storage_depths[0])
            else (("run", "gauge"), storage_depths, {"units": "m"})
        )
        coords["storage_slope"] = (
            ("gauge", storage_slopes[0])
            if np.all(storage_slopes == storage_slopes[0])
            else (("run", "gauge"), storage_slopes)
        )

        if any(s.location is not None for s in ref.stations):
            ref_locs = tuple(s.location for s in ref.stations)
            if all(tuple(s.location for s in res.stations) == ref_locs for res in self.results[1:]):
                coords["reach"] = (
                    "gauge",
                    np.array(
                        [s.location.reach if s.location is not None else None for s in ref.stations], dtype=object
                    ),
                )
                coords["distance_m"] = (
                    "gauge",
                    np.array(
                        [s.location.distance_m if s.location is not None else np.nan for s in ref.stations],
                        dtype=np.float64,
                    ),
                    {"units": "m"},
                )

        attrs: dict[str, Any] = {
            "device": self.device,
            "steps": self.steps,
            "gpu_seconds": self.gpu_seconds,
            "total_volume_residual": self.total_volume_residual,
        }
        if self.epoch is not None:
            attrs["epoch"] = format_epoch_iso(self.epoch)
        data_vars: dict[str, Any] = {
            "stage": (("run", "time", "gauge"), stage, {"units": "m"}),
            "depth": (("run", "time", "gauge"), self.depth, {"units": "m"}),
            "discharge": (("run", "time", "gauge"), self.discharge, {"units": "m3 s-1"}),
            "velocity": (("run", "time", "gauge"), self.velocity, {"units": "m s-1"}),
            "froude": (("run", "time", "gauge"), self.froude, {"units": "1"}),
        }
        if any(res.storage_names for res in self.results):
            ref_storage = ref.storage_names
            for res in self.results[1:]:
                if res.storage_names != ref_storage:
                    raise ValueError(
                        "to_xarray() requires uniform storage names across ensemble members; "
                        "use storage_to_arrow() or storage_to_dataframe() for heterogeneous storage cells"
                    )
            coords["storage"] = ("storage", list(ref_storage))
            data_vars["storage_stage"] = (
                ("run", "time", "storage"),
                np.stack([res.storage_stage for res in self.results], axis=0),
                {"units": "m"},
            )
            data_vars["storage_volume"] = (
                ("run", "time", "storage"),
                np.stack([res.storage_volume for res in self.results], axis=0),
                {"units": "m3"},
            )
        return xr.Dataset(
            data_vars=data_vars,
            coords=coords,
            attrs=attrs,
        )


def _validate_run_ids(run_ids: Sequence[str] | None, count: int) -> tuple[str, ...]:
    if run_ids is None:
        return tuple(f"run_{i}" for i in range(count))
    resolved = tuple(run_ids)
    if len(resolved) != count:
        raise ValueError(f"run_ids length ({len(resolved)}) must match networks length ({count})")
    for i, rid in enumerate(resolved):
        if not isinstance(rid, str) or not rid:
            raise ValueError(f"run_ids[{i}] must be a non-empty str, got {rid!r}")
    if len(set(resolved)) != len(resolved):
        raise ValueError("run_ids must be unique")
    return resolved


def _pack_cases(cases: Sequence[Case]) -> tuple[Case, list[int], list[int]]:
    """Pack independent validated cases into a single contiguous Case with offset indices."""
    c_off = [0]
    p_off = [0]
    s_off = [0]
    g_off = [0]
    sc_off = [0]
    for case in cases:
        c_off.append(c_off[-1] + len(case.cells))
        p_off.append(p_off[-1] + len(case.ports))
        s_off.append(s_off[-1] + len(case.boundary_samples))
        g_off.append(g_off[-1] + len(case.gauges))
        sc_off.append(sc_off[-1] + len(case.storage_cells))
    if max(c_off[-1], p_off[-1], sc_off[-1]) >= PORT_BIT or s_off[-1] >= 2**32:
        raise ValueError("packed ensemble indices overflow")

    cells = np.concatenate([c.cells for c in cases]) if cases else np.empty(0, dtype=CELL_DTYPE)
    initial = np.concatenate([c.initial for c in cases]) if cases else np.empty(0, dtype=STATE_DTYPE)

    links_parts: list[np.ndarray] = []
    ports_parts: list[np.ndarray] = []
    junc_parts: list[np.ndarray] = []
    bound_parts: list[np.ndarray] = []
    source_parts: list[np.ndarray] = []
    struct_parts: list[np.ndarray] = []
    sample_parts: list[np.ndarray] = []
    gauge_parts: list[np.ndarray] = []
    position_parts: list[np.ndarray] = []
    scell_parts: list[np.ndarray] = []
    slink_parts: list[np.ndarray] = []
    any_sections = any(len(c.cell_sections) > 0 for c in cases)
    cell_sec_parts: list[np.ndarray] = []
    sec_tbl_parts: list[np.ndarray] = []
    sec_bin_parts: list[np.ndarray] = []
    tbl_offset = 0
    bin_offset = 0

    for k, case in enumerate(cases):
        co = np.uint32(c_off[k])
        po = np.uint32(p_off[k])
        so = np.uint32(s_off[k])
        sco = np.uint32(sc_off[k])

        links_k = case.links.copy()
        for col in ("left", "right"):
            vals = links_k[col]
            is_port = (vals & _PORT_BIT_U32) != 0
            links_k[col] = np.where(is_port, _PORT_BIT_U32 | ((vals & _CELL_INDEX_MASK) + po), vals + co)
        links_parts.append(links_k)

        ports_k = case.ports.copy()
        ports_k["cell"] += co
        ports_parts.append(ports_k)

        if len(case.junctions):
            junc_k = case.junctions.copy()
            junc_k["ports"] += po
            junc_parts.append(junc_k)

        if len(case.boundaries):
            b_k = case.boundaries.copy()
            b_k["port"] += po
            has_series = b_k["sample_count"] > 0
            b_k["first_sample"] = np.where(has_series, b_k["first_sample"] + so, b_k["first_sample"])
            bound_parts.append(b_k)

        if len(case.sources):
            src_k = case.sources.copy()
            src_k["cell"] += co
            has_series = src_k["sample_count"] > 0
            src_k["first_sample"] = np.where(has_series, src_k["first_sample"] + so, src_k["first_sample"])
            source_parts.append(src_k)

        if len(case.structures):
            st_k = case.structures.copy()
            st_k["ports"] += po
            has_series = st_k["sample_count"] > 0
            st_k["first_sample"] = np.where(has_series, st_k["first_sample"] + so, st_k["first_sample"])
            has_sensor = st_k["sensor_cell"] != np.uint32(INVALID_SECTION)
            st_k["sensor_cell"] = np.where(has_sensor, st_k["sensor_cell"] + co, st_k["sensor_cell"])
            has_rtc = st_k["rtc_sample_count"] > 0
            st_k["rtc_first_sample"] = np.where(has_rtc, st_k["rtc_first_sample"] + so, st_k["rtc_first_sample"])
            struct_parts.append(st_k)

        if len(case.boundary_samples):
            sample_parts.append(case.boundary_samples)

        if len(case.gauges):
            gauge_parts.append(case.gauges + co)
            position_parts.append(case.gauge_positions)

        if len(case.storage_cells):
            sc_k = case.storage_cells.copy()
            sc_k["first_sample"] += so
            scell_parts.append(sc_k)

        if len(case.storage_links):
            sl_k = case.storage_links.copy()
            is_river = sl_k["mode"] == np.uint32(STORAGE_LINK_RIVER)
            sl_k["source_idx"] = np.where(is_river, sl_k["source_idx"] + co, sl_k["source_idx"] + sco)
            sl_k["target_idx"] += sco
            slink_parts.append(sl_k)

        if any_sections:
            if len(case.cell_sections):
                cs_k = case.cell_sections.copy()
                valid_tid = cs_k["table_id"] != np.uint32(INVALID_SECTION)
                cs_k["table_id"] = np.where(valid_tid, cs_k["table_id"] + np.uint32(tbl_offset), cs_k["table_id"])
                cell_sec_parts.append(cs_k)
                if len(case.section_tables):
                    st_k = case.section_tables.copy()
                    st_k["bin_offset"] += np.uint32(bin_offset)
                    sec_tbl_parts.append(st_k)
                    tbl_offset += len(st_k)
                if len(case.section_bins):
                    sec_bin_parts.append(case.section_bins)
                    bin_offset += len(case.section_bins)
            else:
                cs_empty = np.zeros(len(case.cells), dtype=CELL_SECTION_DTYPE)
                cs_empty["table_id"] = np.uint32(INVALID_SECTION)
                cell_sec_parts.append(cs_empty)

    packed = Case(
        cells=cells,
        initial=initial,
        links=np.concatenate(links_parts) if links_parts else np.empty(0, dtype=LINKS_DTYPE),
        ports=np.concatenate(ports_parts) if ports_parts else np.empty(0, dtype=PORT_DTYPE),
        junctions=np.concatenate(junc_parts) if junc_parts else np.empty(0, dtype=JUNCTION_DTYPE),
        boundaries=np.concatenate(bound_parts) if bound_parts else np.empty(0, dtype=BOUNDARY_DTYPE),
        gauges=np.concatenate(gauge_parts) if gauge_parts else np.empty(0, dtype=np.uint32),
        gauge_positions=np.concatenate(position_parts) if position_parts else np.empty(0, dtype=np.float64),
        boundary_samples=np.concatenate(sample_parts) if sample_parts else np.empty(0, dtype=BOUNDARY_SAMPLE_DTYPE),
        sources=np.concatenate(source_parts) if source_parts else np.empty(0, dtype=LATERAL_SOURCE_DTYPE),
        structures=np.concatenate(struct_parts) if struct_parts else np.empty(0, dtype=STRUCTURE_DTYPE),
        cell_sections=np.concatenate(cell_sec_parts) if cell_sec_parts else np.empty(0, dtype=CELL_SECTION_DTYPE),
        section_tables=np.concatenate(sec_tbl_parts) if sec_tbl_parts else np.empty(0, dtype=SECTION_TABLE_DTYPE),
        section_bins=np.concatenate(sec_bin_parts) if sec_bin_parts else np.empty(0, dtype=SECTION_BIN_DTYPE),
        storage_cells=np.concatenate(scell_parts) if scell_parts else np.empty(0, dtype=STORAGE_CELL_DTYPE),
        storage_links=np.concatenate(slink_parts) if slink_parts else np.empty(0, dtype=STORAGE_LINK_DTYPE),
    )
    return packed, c_off, g_off


def _unpack_member_result(
    net: Network,
    cells: np.ndarray,
    raw: Result,
    raw_stage: np.ndarray,
    raw_discharge: np.ndarray,
    final_area: np.ndarray,
    final_discharge: np.ndarray,
    final_flux: np.ndarray,
    cell_sections: np.ndarray | None = None,
    section_tables: np.ndarray | None = None,
    section_bins: np.ndarray | None = None,
    storage_stage: np.ndarray | None = None,
    storage_volume: np.ndarray | None = None,
    storage_final_volume: np.ndarray | None = None,
) -> Result:
    from . import _build_gauge_stations, _interpolate_gauge_outputs

    stations = _build_gauge_stations(net._gauges, cells, cell_sections, section_tables, section_bins)
    stage, discharge = _interpolate_gauge_outputs(net._gauges, raw_stage, raw_discharge)
    s_names = tuple(sc.name for sc in net._storage_cells)
    t_count = raw.stage.shape[0]
    s_stage = (
        np.ascontiguousarray(storage_stage, dtype=np.float64)
        if storage_stage is not None
        else np.empty((t_count, 0), dtype=np.float64)
    )
    s_vol = (
        np.ascontiguousarray(storage_volume, dtype=np.float64)
        if storage_volume is not None
        else np.empty((t_count, 0), dtype=np.float64)
    )
    s_final = (
        np.ascontiguousarray(storage_final_volume, dtype=np.float64)
        if storage_final_volume is not None
        else np.empty(0, dtype=np.float64)
    )
    return replace(
        raw,
        times=raw.times + net.start_time,
        stage=stage,
        discharge=discharge,
        final_area=np.ascontiguousarray(final_area, dtype=np.float64),
        final_discharge=np.ascontiguousarray(final_discharge, dtype=np.float64),
        final_flux=np.ascontiguousarray(final_flux, dtype=np.float64),
        stations=stations,
        epoch=net.epoch,
        storage_names=s_names,
        storage_stage=s_stage,
        storage_volume=s_vol,
        storage_final_volume=s_final,
    )


def solve_ensemble(
    networks: Sequence[Network],
    *,
    run_ids: Sequence[str] | None = None,
    duration: Any,
    sample_interval: Any,
    max_step: float = 180.0,
    cfl: float = 0.45,
    backend: Backend = "auto",
    scheme: Scheme = "second",
    cpu_threads: int = 0,
    batch_steps: int = 0,
    metallib: str | Path | None = None,
) -> EnsembleResult:
    """Pack independent `Network` realizations into one `Case` and solve in a single dispatch."""
    networks_list = list(networks)
    if not networks_list:
        raise ValueError("networks must not be empty")

    first_epoch = networks_list[0].epoch
    first_start = networks_list[0].start_time
    for idx, net_item in enumerate(networks_list[1:], start=1):
        if net_item.epoch != first_epoch:
            raise ValueError(
                f"all networks in solve_ensemble must share the same epoch; "
                f"networks[0].epoch={first_epoch!r} != networks[{idx}].epoch={net_item.epoch!r}"
            )
        if net_item.start_time != first_start:
            raise ValueError(
                f"all networks in solve_ensemble must share the same start_time; "
                f"networks[0].start_time={first_start!r} != networks[{idx}].start_time={net_item.start_time!r}"
            )

    dur_s = coerce_duration_seconds(duration, name="duration")
    interval_s = coerce_duration_seconds(sample_interval, name="sample_interval")
    resolved_run_ids = _validate_run_ids(run_ids, len(networks_list))
    cases = [net.to_case() for net in networks_list]
    packed_case, c_off, g_off = _pack_cases(cases)

    sizes = {
        (
            len(c.cells),
            len(c.ports),
            len(c.junctions),
            len(c.boundaries),
            len(c.gauges),
            len(c.boundary_samples),
            len(c.sources),
            len(c.structures),
            len(c.storage_cells),
            len(c.storage_links),
        )
        for c in cases
    }
    raw = solve(
        packed_case,
        _members=len(cases) if len(sizes) == 1 else 1,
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

    sc_off = [0]
    for case in cases:
        sc_off.append(sc_off[-1] + len(case.storage_cells))
    member_results = tuple(
        _unpack_member_result(
            net=net,
            cells=case.cells,
            raw=raw,
            raw_stage=raw.stage[:, g_off[k] : g_off[k + 1]],
            raw_discharge=raw.discharge[:, g_off[k] : g_off[k + 1]],
            final_area=raw.final_area[c_off[k] : c_off[k + 1]],
            final_discharge=raw.final_discharge[c_off[k] : c_off[k + 1]],
            final_flux=raw.final_flux[c_off[k] : c_off[k + 1]],
            storage_stage=raw.storage_stage[:, sc_off[k] : sc_off[k + 1]] if len(case.storage_cells) else None,
            storage_volume=raw.storage_volume[:, sc_off[k] : sc_off[k + 1]] if len(case.storage_cells) else None,
            storage_final_volume=raw.storage_final_volume[sc_off[k] : sc_off[k + 1]]
            if len(case.storage_cells)
            else None,
        )
        for k, (net, case) in enumerate(zip(networks_list, cases))
    )

    return EnsembleResult(
        run_ids=resolved_run_ids,
        results=member_results,
        device=raw.device,
        steps=raw.steps,
        gpu_seconds=raw.gpu_seconds,
        total_volume_residual=raw.volume_residual,
    )


def _validated_param_array(arr: np.ndarray, col: str, kind: str) -> np.ndarray:
    vals = _as_float64_array(arr, col, "parameters")
    lower, strict = _COL_BOUNDS[kind]
    if lower is not None:
        if strict and (vals <= lower).any():
            raise ValueError(f"parameters column {col!r} must be > {lower}")
        if not strict and (vals < lower).any():
            raise ValueError(f"parameters column {col!r} must be >= {lower}")
    return vals


def _member_steady_state(
    base_network: Network,
    run_id: str,
    cells: np.ndarray,
    initial: np.ndarray,
    cell_sections: np.ndarray | None,
    boundaries: np.ndarray,
    boundary_samples: np.ndarray,
    sources: np.ndarray,
) -> np.ndarray:
    """Return one sweep member's steady reach state, solved from the case rows that member runs with.

    The member's parameters are already applied to its rows: `cells`, the zone roughness in `cell_sections`, the
    boundary `base` and `amplitude`, the series values in `boundary_samples`, and the lateral `scale` of `sources`.
    A shallow copy of the base network takes them over, so the steady solver sees what the unsteady solver runs.
    Ports, times and everything a sweep cannot change come from the base network, whose clock the copy shares, so
    the forcing is evaluated at its `start_time`.
    """
    reaches = list(base_network._reaches.values())
    member = copy.copy(base_network)
    member._cells = [cells[r.first : r.first + r.count] for r in reaches]
    member._initial = [initial[r.first : r.first + r.count].copy() for r in reaches]
    if cell_sections is not None:
        member._cell_sections = [
            None if own is None else cell_sections[r.first : r.first + r.count]
            for r, own in zip(reaches, base_network._cell_sections)
        ]
    member._boundaries = [
        (port, kind, float(row["base"]), float(row["amplitude"]), start, duration, first, count)
        for (port, kind, _, _, start, duration, first, count), row in zip(base_network._boundaries, boundaries)
    ]
    if base_network._boundary_samples:
        # Case sample times start at the network's start_time; the network keeps its own clock.
        samples = np.concatenate(base_network._boundary_samples)
        samples["value"] = boundary_samples["value"]
        member._boundary_samples = [samples]
    bounds = np.cumsum([0, *(len(spec.cells) for spec in base_network._lateral_sources)])
    member._lateral_sources = [
        replace(spec, scales=tuple(sources["scale"][lo:hi].tolist()))
        for spec, lo, hi in zip(base_network._lateral_sources, bounds[:-1], bounds[1:])
    ]
    try:
        warm_start_network(member)
    except ValueError as exc:
        raise ValueError(f"warm start of sweep member {run_id!r} failed: {exc}") from exc
    except RuntimeError as exc:
        raise RuntimeError(f"warm start of sweep member {run_id!r} failed: {exc}") from exc
    return np.concatenate(member._initial)


def sweep_ensemble(
    base_network: Network,
    parameters: Any,
    *,
    duration: Any,
    sample_interval: Any,
    warm_start: bool = False,
    max_step: float = 180.0,
    cfl: float = 0.45,
    backend: Backend = "auto",
    scheme: Scheme = "second",
    cpu_threads: int = 0,
    batch_steps: int = 0,
    metallib: str | Path | None = None,
) -> EnsembleResult:
    """Run a table-driven parameter sweep over `base_network` in a single solver dispatch.

    Each row of `parameters` is one member: the base network with that row's columns applied. Members keep the base
    network's epoch and `start_time`.

    By default every member starts from the base network's initial state, with `bed_offset` and `width_scale`
    holding each cell's depth. That is the right start when the base state is a hot start or an observed state the
    members share. It is not a steady state for a member whose parameters change the steady flow: after
    `base_network.warm_start()`, a member with doubled roughness begins well below its own steady stage, and the
    early ensemble spread is spin-up.

    With `warm_start=True`, each member's reach state is instead its own steady gradually varied flow, solved after
    its parameters are applied, with the forcing evaluated at `start_time`, as `Network.warm_start()` computes it.
    That replaces the depth-holding start of `bed_offset` and `width_scale` and any hot-started reach state; storage
    cells keep the base volumes. The sweep then equals `solve_ensemble` over the networks its rows describe, each
    warm-started. The cost is one steady solve per member, run one after another in Python before the dispatch:
    about 0.1 ms for a single 125-cell reach and 4 to 12 ms for the 11- to 143-reach networks timed, looped
    networks being the slowest. A member whose steady state cannot be solved raises with its `run_id`.
    """
    base_network._validate_ports_assigned()
    cols = _extract_columns(parameters, "parameters")
    n_runs = _row_count(cols)
    if n_runs == 0:
        raise ValueError("parameters table must not be empty")

    port_to_endpoint: dict[int, tuple[str, str]] = {}
    for reach_name, info in base_network._reaches.items():
        port_to_endpoint[info.left_port] = (reach_name, "left")
        port_to_endpoint[info.right_port] = (reach_name, "right")

    boundary_index = {
        port_to_endpoint[entry[0]]: (b_idx, entry[1]) for b_idx, entry in enumerate(base_network._boundaries)
    }

    run_ids: list[str] | None = None
    global_cols: dict[str, np.ndarray] = {}
    reach_cols: dict[tuple[str, str], np.ndarray] = {}
    endpoint_scales: dict[tuple[str, str], np.ndarray] = {}
    source_scales: dict[str, np.ndarray] = {}
    lateral_names = getattr(base_network, "_lateral_names", ())

    for col, raw_arr in cols.items():
        if col == "run_id":
            run_ids = _as_str_list(raw_arr, "run_id", "parameters")
            continue
        if col in _COL_BOUNDS and col not in ("boundary_scale", "source_scale"):
            global_cols[col] = _validated_param_array(raw_arr, col, col)
            continue
        if ":" in col:
            prefix, rest = col.split(":", 1)
            if prefix in ("manning", "bed_offset", "width_scale", "n_left", "n_main", "n_right"):
                if rest not in base_network._reaches:
                    raise ValueError(f"unknown reach {rest!r} in parameters column {col!r}")
                reach_cols[(prefix, rest)] = _validated_param_array(raw_arr, col, prefix)
                continue
            if prefix == "boundary_scale":
                reach, sep, end = rest.rpartition(":")
                if not sep or end not in ("left", "right"):
                    raise ValueError(
                        f"invalid boundary_scale column {col!r}; expected 'boundary_scale:<reach>:<left|right>'"
                    )
                if reach not in base_network._reaches:
                    raise ValueError(f"unknown reach {reach!r} in parameters column {col!r}")
                if (reach, end) not in boundary_index:
                    raise ValueError(f"endpoint ({reach!r}, {end!r}) in column {col!r} is not a boundary")
                if boundary_index[(reach, end)][1] == WALL_BOUNDARY:
                    raise ValueError(f"cannot scale wall boundary ({reach!r}, {end!r}) in column {col!r}")
                endpoint_scales[(reach, end)] = _validated_param_array(raw_arr, col, "boundary_scale")
                continue
            if prefix == "source_scale":
                if rest not in lateral_names:
                    raise ValueError(f"unknown lateral source {rest!r} in {col!r}")
                source_scales[rest] = _validated_param_array(raw_arr, col, "source_scale")
                continue

        raise ValueError(
            f"unsupported parameter column {col!r}; expected 'run_id', 'manning_scale', "
            "'manning[:<reach>]', 'bed_offset[:<reach>]', 'width_scale[:<reach>]', "
            "'inflow_scale', 'boundary_scale:<reach>:<end>', 'lateral_scale', or 'source_scale:<name>'"
        )

    ids = _validate_run_ids(run_ids, n_runs)
    base = base_network.to_case()
    n = len(base.cells)
    g = len(base.gauges)
    if n_runs * max(n, len(base.ports)) >= PORT_BIT or n_runs * len(base.boundary_samples) >= 2**32:
        raise ValueError("packed ensemble indices overflow")

    # Broadcast each parameter across the relevant reach. Case tables stay
    # member-major, so the solver and its results need no permutation.
    def repeat(table: np.ndarray) -> np.ndarray:
        return np.tile(table, (n_runs, 1))

    cells, initial = repeat(base.cells), repeat(base.initial)
    links, ports = repeat(base.links), repeat(base.ports)
    boundaries, junctions = repeat(base.boundaries), repeat(base.junctions)
    sources, samples = repeat(base.sources), repeat(base.boundary_samples)
    structures = repeat(base.structures)
    storage_cells = repeat(base.storage_cells)
    storage_links = repeat(base.storage_links)
    n_sc = len(base.storage_cells)
    has_sections = len(base.cell_sections) == n and len(base.section_tables) > 0
    cell_sections = repeat(base.cell_sections) if has_sections else np.empty((n_runs, 0), dtype=CELL_SECTION_DTYPE)
    runs = np.arange(n_runs, dtype=np.uint32)[:, None]
    co = runs * n
    po = runs * len(base.ports)
    sco = runs * n_sc
    for col in ("left", "right"):
        links[col] += np.where((base.links[col] & _PORT_BIT_U32) != 0, po, co)
    ports["cell"] += co
    junctions["ports"] += po[:, :, None]
    structures["ports"] += po[:, :, None]
    has_sensor = structures["sensor_cell"] != np.uint32(INVALID_SECTION)
    structures["sensor_cell"] = np.where(has_sensor, structures["sensor_cell"] + co, structures["sensor_cell"])
    boundaries["port"] += po
    sources["cell"] += co
    for rows in (boundaries, sources, structures):
        rows["first_sample"] += (rows["sample_count"] > 0) * (runs * len(base.boundary_samples))
    structures["rtc_first_sample"] += (structures["rtc_sample_count"] > 0) * (runs * len(base.boundary_samples))
    if n_sc > 0:
        storage_cells["first_sample"] += runs * len(base.boundary_samples)
    if len(base.storage_links) > 0:
        is_river = storage_links["mode"] == np.uint32(STORAGE_LINK_RIVER)
        storage_links["source_idx"] = np.where(
            is_river, storage_links["source_idx"] + co, storage_links["source_idx"] + sco
        )
        storage_links["target_idx"] += sco

    for name, info in base_network._reaches.items():
        sl = slice(info.first, info.first + info.count)
        reach_is_tab = has_sections and bool(np.any(base.cell_sections["table_id"][sl] != np.uint32(INVALID_SECTION)))
        for key in ("manning", "bed_offset", "width_scale", "n_left", "n_main", "n_right"):
            values = reach_cols.get((key, name), global_cols.get(key))
            if values is None:
                continue
            if key == "manning":
                cells["manning"][:, sl] = values[:, None]
                if reach_is_tab:
                    tab_mask = base.cell_sections["table_id"][sl] != np.uint32(INVALID_SECTION)
                    for zcol in ("n_left", "n_main", "n_right"):
                        cell_sections[zcol][:, sl] = np.where(tab_mask, values[:, None], cell_sections[zcol][:, sl])
            elif key in ("n_left", "n_main", "n_right"):
                if not reach_is_tab:
                    if (key, name) in reach_cols:
                        raise ValueError(f"{key}:{name} requires a tabulated CrossSection reach")
                    continue
                tab_mask = base.cell_sections["table_id"][sl] != np.uint32(INVALID_SECTION)
                cell_sections[key][:, sl] = np.where(tab_mask, values[:, None], cell_sections[key][:, sl])
                if key == "n_main":
                    cells["manning"][:, sl] = np.where(tab_mask, values[:, None], cells["manning"][:, sl])
            elif key == "bed_offset":
                cells["bed"][:, sl] += values[:, None]
            else:
                if reach_is_tab:
                    raise ValueError(f"width_scale is not supported on tabulated CrossSection reach {name!r}")
                c = base.cells[sl]
                h = depth_from_total_area(
                    base.initial["area"][sl], c["width"], c["side_slope"], c["storage_depth"], c["storage_slope"]
                )
                cells["width"][:, sl] *= values[:, None]
                initial["area"][:, sl] += (cells["width"][:, sl] - c["width"]) * h
    if "manning_scale" in global_cols:
        ms = global_cols["manning_scale"][:, None]
        cells["manning"] *= ms
        if has_sections:
            for zcol in ("n_left", "n_main", "n_right"):
                cell_sections[zcol] *= ms
    for zcol in ("n_left", "n_main", "n_right"):
        skey = f"{zcol}_scale"
        if skey in global_cols:
            if not has_sections:
                raise ValueError(f"{skey} requires at least one tabulated CrossSection reach")
            cell_sections[zcol] *= global_cols[skey][:, None]
            if zcol == "n_main":
                tab_mask = base.cell_sections["table_id"] != np.uint32(INVALID_SECTION)
                cells["manning"] = np.where(tab_mask, cell_sections["n_main"], cells["manning"])
    for endpoint, (idx, kind) in boundary_index.items():
        fallback = global_cols.get("inflow_scale") if kind == DISCHARGE_BOUNDARY else None
        scale = endpoint_scales.get(endpoint, fallback)
        if scale is not None:
            b = base.boundaries[idx]
            if b["sample_count"]:
                first = int(b["first_sample"])
                samples["value"][:, first : first + int(b["sample_count"])] *= scale[:, None]
            else:
                boundaries["base"][:, idx] *= scale
                boundaries["amplitude"][:, idx] *= scale
    if "lateral_scale" in global_cols:
        sources["scale"] *= global_cols["lateral_scale"][:, None]
    cursor = 0
    for spec in base_network._lateral_sources:
        end = cursor + len(spec.cells)
        if spec.name in source_scales:
            sources["scale"][:, cursor:end] *= source_scales[spec.name][:, None]
        cursor = end
    if warm_start:
        for k, run_id in enumerate(ids):
            initial[k] = _member_steady_state(
                base_network,
                run_id,
                cells[k],
                initial[k],
                cell_sections[k] if has_sections else None,
                boundaries[k],
                samples[k],
                sources[k],
            )

    packed = Case(
        cells=cells.ravel(),
        initial=initial.ravel(),
        links=links.ravel(),
        ports=ports.ravel(),
        junctions=junctions.ravel(),
        boundaries=boundaries.ravel(),
        gauges=(base.gauges + co).ravel(),
        gauge_positions=np.tile(base.gauge_positions, n_runs),
        boundary_samples=samples.ravel(),
        sources=sources.ravel(),
        structures=structures.ravel(),
        cell_sections=cell_sections.ravel() if has_sections else np.empty(0, dtype=CELL_SECTION_DTYPE),
        section_tables=base.section_tables,
        section_bins=base.section_bins,
        storage_cells=storage_cells.ravel(),
        storage_links=storage_links.ravel(),
    )
    raw = solve(
        packed,
        _members=n_runs,
        duration=coerce_duration_seconds(duration, name="duration"),
        sample_interval=coerce_duration_seconds(sample_interval, name="sample_interval"),
        max_step=max_step,
        cfl=cfl,
        backend=backend,
        scheme=scheme,
        cpu_threads=cpu_threads,
        batch_steps=batch_steps,
        metallib=metallib,
    )
    results = tuple(
        _unpack_member_result(
            base_network,
            cells[k],
            raw,
            raw.stage[:, k * g : (k + 1) * g],
            raw.discharge[:, k * g : (k + 1) * g],
            raw.final_area[k * n : (k + 1) * n],
            raw.final_discharge[k * n : (k + 1) * n],
            raw.final_flux[k * n : (k + 1) * n],
            cell_sections[k] if has_sections else None,
            base.section_tables if has_sections else None,
            base.section_bins if has_sections else None,
            raw.storage_stage[:, k * n_sc : (k + 1) * n_sc] if n_sc > 0 else None,
            raw.storage_volume[:, k * n_sc : (k + 1) * n_sc] if n_sc > 0 else None,
            raw.storage_final_volume[k * n_sc : (k + 1) * n_sc] if n_sc > 0 else None,
        )
        for k in range(n_runs)
    )
    return EnsembleResult(
        run_ids=ids,
        results=results,
        device=raw.device,
        steps=raw.steps,
        gpu_seconds=raw.gpu_seconds,
        total_volume_residual=raw.volume_residual,
    )
