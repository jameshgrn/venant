"""Parquet/JSON case bundle serialization and self-describing schema helpers."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ._core import DRY_DEPTH, GRAVITY
from ._time import format_epoch_iso

if TYPE_CHECKING:
    from . import Network

BUNDLE_FORMAT = "venant_network"
BUNDLE_VERSION = 1
BUNDLE_TABLES: tuple[str, ...] = (
    "cells",
    "junctions",
    "boundaries",
    "boundary_series",
    "gauges",
)


def save_network(network: Network, directory: str | Path) -> Path:
    """Validate `network` and write a Parquet + manifest.json case bundle to `directory`."""
    import pyarrow.parquet as pq

    network._validate_ports_assigned()
    bundle_dir = Path(directory)
    bundle_dir.mkdir(parents=True, exist_ok=True)

    tables = network.to_tables()
    row_counts: dict[str, int] = {}
    for name in BUNDLE_TABLES:
        tbl = tables[name]
        pq.write_table(tbl, bundle_dir / f"{name}.parquet")
        row_counts[name] = int(tbl.num_rows)

    for name in (
        "links",
        "sources",
        "source_series",
        "structures",
        "structure_series",
        "sections",
        "section_bins",
        "storage_cells",
        "storage_curves",
        "storage_links",
    ):
        parquet_path = bundle_dir / f"{name}.parquet"
        if name in tables:
            tbl = tables[name]
            pq.write_table(tbl, parquet_path)
            row_counts[name] = int(tbl.num_rows)
        elif parquet_path.exists():
            parquet_path.unlink()

    manifest: dict[str, Any] = {
        "format": BUNDLE_FORMAT,
        "version": BUNDLE_VERSION,
        "reaches": list(network._reaches.keys()),
        "row_counts": row_counts,
    }
    if network.epoch is not None:
        manifest["epoch"] = format_epoch_iso(network.epoch)
    if network.start_time != 0.0:
        manifest["start_time_s"] = network.start_time
    (bundle_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return bundle_dir.resolve()


def load_network(directory: str | Path) -> Network:
    """Load a `Network` from a Parquet + manifest.json case bundle directory."""
    import pyarrow.parquet as pq

    from . import Network

    bundle_dir = Path(directory)
    if not bundle_dir.is_dir():
        raise FileNotFoundError(f"bundle directory does not exist: {bundle_dir}")

    manifest_path = bundle_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"bundle manifest not found: {manifest_path}")

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON in bundle manifest {manifest_path}: {exc}") from exc

    if not isinstance(manifest, dict):
        raise ValueError(f"bundle manifest {manifest_path} must be a JSON object")
    if manifest.get("format") != BUNDLE_FORMAT:
        raise ValueError(
            f"unsupported bundle format {manifest.get('format')!r} in {manifest_path}; expected {BUNDLE_FORMAT!r}"
        )
    if manifest.get("version") != BUNDLE_VERSION:
        raise ValueError(
            f"unsupported bundle version {manifest.get('version')!r} in {manifest_path}; expected {BUNDLE_VERSION}"
        )

    tables: dict[str, Any] = {}
    for name in BUNDLE_TABLES:
        parquet_path = bundle_dir / f"{name}.parquet"
        if not parquet_path.is_file():
            raise FileNotFoundError(f"missing bundle table {parquet_path}")
        tables[name] = pq.read_table(parquet_path)

    links_path = bundle_dir / "links.parquet"
    sources_path = bundle_dir / "sources.parquet"
    source_series_path = bundle_dir / "source_series.parquet"
    structures_path = bundle_dir / "structures.parquet"
    structure_series_path = bundle_dir / "structure_series.parquet"
    sections_path = bundle_dir / "sections.parquet"
    section_bins_path = bundle_dir / "section_bins.parquet"
    storage_cells_path = bundle_dir / "storage_cells.parquet"
    storage_curves_path = bundle_dir / "storage_curves.parquet"
    storage_links_path = bundle_dir / "storage_links.parquet"
    net = Network.from_tables(
        tables["cells"],
        junctions=tables["junctions"],
        links=pq.read_table(links_path) if links_path.is_file() else None,
        boundaries=tables["boundaries"],
        boundary_series=tables["boundary_series"],
        gauges=tables["gauges"],
        sources=pq.read_table(sources_path) if sources_path.is_file() else None,
        source_series=pq.read_table(source_series_path) if source_series_path.is_file() else None,
        structures=pq.read_table(structures_path) if structures_path.is_file() else None,
        structure_series=pq.read_table(structure_series_path) if structure_series_path.is_file() else None,
        sections=pq.read_table(sections_path) if sections_path.is_file() else None,
        section_bins=pq.read_table(section_bins_path) if section_bins_path.is_file() else None,
        storage_cells=pq.read_table(storage_cells_path) if storage_cells_path.is_file() else None,
        storage_curves=pq.read_table(storage_curves_path) if storage_curves_path.is_file() else None,
        storage_links=pq.read_table(storage_links_path) if storage_links_path.is_file() else None,
        epoch=manifest.get("epoch"),
    )
    if "start_time_s" in manifest:
        start_time = manifest["start_time_s"]
        if isinstance(start_time, bool) or not isinstance(start_time, (int, float)) or not math.isfinite(start_time):
            raise ValueError(
                f"'start_time_s' in bundle manifest {manifest_path} must be a finite number of seconds, "
                f"got {start_time!r}"
            )
        net._start_time = float(start_time)
    return net


def schema_spec() -> dict[str, Any]:
    """Return a self-describing schema and physics contract for `venant` networks and outputs."""
    return {
        "format": BUNDLE_FORMAT,
        "version": BUNDLE_VERSION,
        "constants": {
            "gravity_m_s2": GRAVITY,
            "dry_depth_m": DRY_DEPTH,
        },
        "units": {
            "length": "m",
            "area": "m2",
            "volume": "m3",
            "discharge": "m3/s",
            "velocity": "m/s",
            "time": "s",
            "manning": "s/m^(1/3)",
            "side_slope": "dimensionless (horizontal:vertical)",
            "froude": "dimensionless",
        },
        "conventions": {
            "reach_orientation": "Cells are ordered from 'left' (x = 0) to 'right' (x = sum(dx)).",
            "discharge_sign": "Positive discharge flows from 'left' toward 'right'.",
            "cross_section": (
                "Active trapezoidal conveyance with bottom width b, side slope z, active area h*(b + z*h), "
                "plus optional off-channel dead storage z_s * max(0, h - h_s)^2 above storage_depth h_s."
            ),
            "open_port_rules": {
                "wet_depth_min_m": DRY_DEPTH,
                "froude_limit": 1.0,
                "rule": (
                    f"Wet, subcritical ports (depth > {DRY_DEPTH} m and Fr < 1) use outgoing characteristics "
                    "when admissible. Supercritical outflow uses the interior state. Dry and transcritical "
                    "ports use bounded inflow or a Riemann flux. Inspection flags dry and supercritical "
                    "initial states as warnings."
                ),
            },
            "topology": (
                "Every reach 'left' and 'right' endpoint must be assigned to a boundary, "
                "a serial reach link, a three-way junction, or an inline hydraulic structure."
            ),
            "time_axis": (
                "Series times, pulse and breach start times, and output 'time_s' are seconds on one network time "
                "axis, measured from 'epoch' when the network has one. The initial state applies at the network "
                "start time, and a solve covers [start, start + duration]. The start time is 0 unless "
                "Network.set_state_from_result moved it. manifest.json stores a non-zero start time as "
                "'start_time_s' (float64, s); a manifest without that key starts at 0."
            ),
        },
        "input_tables": {
            "cells": {
                "description": "Per-cell geometry and initial hydraulic state ordered along each reach.",
                "columns": {
                    "reach": {"type": "string", "required": True, "constraints": "non-empty reach identifier"},
                    "cell_index": {
                        "type": "int64",
                        "required": False,
                        "constraints": "0..N-1 per reach; required if reach rows are not contiguous",
                    },
                    "dx": {"type": "float64", "required": True, "unit": "m", "constraints": "> 0"},
                    "bed": {"type": "float64", "required": True, "unit": "m"},
                    "width": {"type": "float64", "required": True, "unit": "m", "constraints": "> 0"},
                    "side_slope": {"type": "float64", "required": False, "default": 0.0, "constraints": ">= 0"},
                    "manning": {
                        "type": "float64",
                        "required": False,
                        "unit": "s/m^(1/3)",
                        "default": 0.0,
                        "constraints": ">= 0",
                    },
                    "storage_depth": {
                        "type": "float64",
                        "required": False,
                        "unit": "m",
                        "default": 0.0,
                        "constraints": ">= 0",
                    },
                    "storage_slope": {
                        "type": "float64",
                        "required": False,
                        "default": 0.0,
                        "constraints": ">= 0",
                    },
                    "initial_stage": {
                        "type": "float64",
                        "required": "exactly one of initial_stage or initial_area",
                        "unit": "m",
                        "constraints": ">= bed",
                    },
                    "initial_area": {
                        "type": "float64",
                        "required": "exactly one of initial_stage or initial_area",
                        "unit": "m2",
                        "constraints": ">= 0",
                    },
                    "initial_discharge": {
                        "type": "float64",
                        "required": False,
                        "unit": "m3/s",
                        "default": 0.0,
                        "constraints": "must be 0 when dry",
                    },
                    "section_id": {
                        "type": "int64",
                        "required": False,
                        "default": -1,
                        "constraints": "-1 for trapezoidal; >= 0 references sections.table_id",
                    },
                    "n_left": {
                        "type": "float64",
                        "required": False,
                        "unit": "s/m^(1/3)",
                        "constraints": ">= 0; tabulated left overbank Manning n",
                    },
                    "n_main": {
                        "type": "float64",
                        "required": False,
                        "unit": "s/m^(1/3)",
                        "constraints": ">= 0; tabulated main-channel Manning n",
                    },
                    "n_right": {
                        "type": "float64",
                        "required": False,
                        "unit": "s/m^(1/3)",
                        "constraints": ">= 0; tabulated right overbank Manning n",
                    },
                },
            },
            "reaches": {
                "description": (
                    "Optional graph-topology table via shared nodes ('from_node', 'to_node') or "
                    "directed downstream pointers ('to_reach'); mutually exclusive with junctions/links."
                ),
                "columns": {
                    "reach": {"type": "string", "required": True},
                    "from_node": {
                        "type": "string|int64",
                        "required": "required in node mode",
                        "constraints": "assigned to reach 'left'",
                    },
                    "to_node": {
                        "type": "string|int64",
                        "required": "required in node mode",
                        "constraints": "assigned to reach 'right'",
                    },
                    "to_reach": {
                        "type": "string|list<string>|null",
                        "required": "required in pointer mode",
                        "constraints": "downstream reach(es) connected to reach 'right'; null/empty for outlets",
                    },
                },
                "constraints": (
                    "Degree-1 nodes remain open for boundaries; consistent degree-2 nodes wire cell-to-cell "
                    "serial links; degree-3 nodes wire 3-way junctions; degree-4+ nodes split automatically "
                    "into cascaded 3-way junctions."
                ),
            },
            "links": {
                "description": "Optional explicit serial reach links connecting upstream 'right' to downstream 'left'.",
                "columns": {
                    "upstream_reach": {"type": "string", "required": True},
                    "downstream_reach": {"type": "string", "required": True},
                },
            },
            "junctions": {
                "description": "Explicit three-way junctions connecting three distinct reach endpoints.",
                "columns": {
                    "reach_1": {"type": "string", "required": True},
                    "end_1": {"type": "string", "required": True, "enum": ["left", "right"]},
                    "reach_2": {"type": "string", "required": True},
                    "end_2": {"type": "string", "required": True, "enum": ["left", "right"]},
                    "reach_3": {"type": "string", "required": True},
                    "end_3": {"type": "string", "required": True, "enum": ["left", "right"]},
                },
                "constraints": "Must include both 'left' and 'right' reach ends.",
            },
            "boundaries": {
                "description": "Wall, normal-depth, and analytical cosine-pulse boundary conditions at open reach endpoints.",
                "columns": {
                    "reach": {"type": "string", "required": True},
                    "end": {"type": "string", "required": True, "enum": ["left", "right"]},
                    "kind": {
                        "type": "string",
                        "required": True,
                        "enum": ["wall", "stage", "discharge", "normal", "rating"],
                    },
                    "base": {
                        "type": "float64",
                        "required": "required for stage/discharge/normal pulse",
                        "unit": "m, m3/s, or m/m",
                    },
                    "amplitude": {"type": "float64", "required": False, "default": 0.0, "unit": "m, m3/s, or m/m"},
                    "start": {"type": "float64", "required": False, "default": 0.0, "unit": "s"},
                    "duration": {"type": "float64", "required": False, "default": 0.0, "unit": "s"},
                },
            },
            "boundary_series": {
                "description": (
                    "Piecewise-linear time-series (stage/discharge) or stage-discharge rating-curve "
                    "boundary conditions at open reach endpoints."
                ),
                "columns": {
                    "reach": {"type": "string", "required": True},
                    "end": {"type": "string", "required": True, "enum": ["left", "right"]},
                    "kind": {
                        "type": "string",
                        "required": "required unless provided in boundaries",
                        "enum": ["stage", "discharge", "rating"],
                    },
                    "time_s": {
                        "type": "float64|timestamp",
                        "required": "exactly one of time_s or timestamp",
                        "unit": "s (or stage m for kind='rating')",
                        "constraints": "strictly increasing, >= 2 rows per endpoint",
                    },
                    "timestamp": {
                        "type": "timestamp[ns, tz=UTC]|string",
                        "required": "exactly one of time_s or timestamp",
                        "constraints": "strictly increasing UTC/ISO-8601 timestamps",
                    },
                    "value": {"type": "float64", "required": True, "unit": "m or m3/s"},
                },
            },
            "structures": {
                "description": (
                    "Optional inline hydraulic structures connecting two reach endpoints. "
                    "Multiple rows sharing the same (upstream_reach, upstream_end, downstream_reach, downstream_end) "
                    "execute as a parallel compound structure."
                ),
                "columns": {
                    "name": {"type": "string", "required": False, "constraints": "unique when provided"},
                    "kind": {
                        "type": "string",
                        "required": True,
                        "enum": ["weir", "gate", "tide_gate", "culvert", "bridge", "pump"],
                    },
                    "upstream_reach": {"type": "string", "required": True},
                    "upstream_end": {
                        "type": "string",
                        "required": False,
                        "default": "right",
                        "enum": ["left", "right"],
                    },
                    "downstream_reach": {"type": "string", "required": True},
                    "downstream_end": {
                        "type": "string",
                        "required": False,
                        "default": "left",
                        "enum": ["left", "right"],
                    },
                    "crest": {"type": "float64", "required": True, "unit": "m"},
                    "width": {"type": "float64", "required": True, "unit": "m or m3/s", "constraints": "> 0"},
                    "discharge_coeff": {"type": "float64", "required": False, "constraints": "> 0"},
                    "opening": {"type": "float64", "required": False, "unit": "m or dimensionless"},
                    "amplitude": {"type": "float64", "required": False, "default": 0.0},
                    "start": {"type": "float64", "required": False, "default": 0.0, "unit": "s"},
                    "duration": {"type": "float64", "required": False, "default": 0.0, "unit": "s"},
                    "flags": {"type": "uint32", "required": False, "default": 0},
                    "aux0": {"type": "float64", "required": False, "default": 0.0},
                    "aux1": {"type": "float64", "required": False, "default": 0.0},
                    "aux2": {"type": "float64", "required": False, "default": 0.0},
                    "aux3": {"type": "float64", "required": False, "default": 0.0},
                    "aux4": {"type": "float64", "required": False, "default": 0.0},
                    "sensor_reach": {"type": "string", "required": False},
                    "sensor_distance_m": {"type": "float64", "required": False, "unit": "m"},
                },
            },
            "structure_series": {
                "description": (
                    "Optional piecewise-linear gate opening schedules, pump head-discharge curves, "
                    "or sensor-RTC control curves indexed by structure name."
                ),
                "columns": {
                    "name": {"type": "string", "required": True},
                    "series_kind": {
                        "type": "string",
                        "required": False,
                        "default": "opening",
                        "enum": ["opening", "pump_curve", "rtc"],
                    },
                    "time_s": {
                        "type": "float64|timestamp",
                        "required": "exactly one of time_s or timestamp",
                        "unit": "s or m",
                        "constraints": "strictly increasing, >= 2 rows per (name, series_kind)",
                    },
                    "timestamp": {
                        "type": "timestamp[ns, tz=UTC]|string",
                        "required": "exactly one of time_s or timestamp",
                        "constraints": "strictly increasing UTC/ISO-8601 timestamps (opening series only)",
                    },
                    "opening": {"type": "float64", "required": True, "unit": "m, m3/s, or dimensionless"},
                },
            },
            "gauges": {
                "description": "Optional spatial observation stations interpolated along reaches.",
                "columns": {
                    "name": {"type": "string", "required": "exactly one of name or gauge", "constraints": "unique"},
                    "gauge": {"type": "string", "required": "exactly one of name or gauge", "constraints": "unique"},
                    "reach": {"type": "string", "required": True},
                    "distance_m": {
                        "type": "float64",
                        "required": True,
                        "unit": "m",
                        "constraints": "[0, reach_length]",
                    },
                },
            },
            "sources": {
                "description": "Optional point or reach-distributed pulse/constant lateral inflows or losses.",
                "columns": {
                    "name": {"type": "string", "required": False, "constraints": "unique when provided"},
                    "reach": {"type": "string", "required": True},
                    "distance_m": {
                        "type": "float64",
                        "required": False,
                        "unit": "m",
                        "constraints": "[0, reach_length] for point sources; cannot combine with start_m/end_m",
                    },
                    "start_m": {
                        "type": "float64",
                        "required": False,
                        "unit": "m",
                        "default": 0.0,
                        "constraints": "interval start in [0, end_m)",
                    },
                    "end_m": {
                        "type": "float64",
                        "required": False,
                        "unit": "m",
                        "default": "reach_length",
                        "constraints": "interval end in (start_m, reach_length]",
                    },
                    "per_meter": {
                        "type": "bool",
                        "required": False,
                        "default": False,
                        "constraints": "false for total m3/s, true for m2/s per meter along interval",
                    },
                    "base": {"type": "float64", "required": True, "unit": "m3/s or m2/s"},
                    "amplitude": {"type": "float64", "required": False, "default": 0.0, "unit": "m3/s or m2/s"},
                    "start": {"type": "float64", "required": False, "default": 0.0, "unit": "s"},
                    "duration": {"type": "float64", "required": False, "default": 0.0, "unit": "s"},
                },
            },
            "source_series": {
                "description": "Optional piecewise-linear time-series lateral inflows or losses.",
                "columns": {
                    "name": {"type": "string", "required": False, "constraints": "unique per series when provided"},
                    "reach": {"type": "string", "required": True},
                    "distance_m": {
                        "type": "float64",
                        "required": False,
                        "unit": "m",
                        "constraints": "[0, reach_length] for point sources; cannot combine with start_m/end_m",
                    },
                    "start_m": {
                        "type": "float64",
                        "required": False,
                        "unit": "m",
                        "default": 0.0,
                        "constraints": "interval start in [0, end_m)",
                    },
                    "end_m": {
                        "type": "float64",
                        "required": False,
                        "unit": "m",
                        "default": "reach_length",
                        "constraints": "interval end in (start_m, reach_length]",
                    },
                    "per_meter": {
                        "type": "bool",
                        "required": False,
                        "default": False,
                        "constraints": "false for total m3/s, true for m2/s per meter along interval",
                    },
                    "time_s": {
                        "type": "float64|timestamp",
                        "required": "exactly one of time_s or timestamp",
                        "unit": "s",
                        "constraints": "strictly increasing, >= 2 rows per source",
                    },
                    "timestamp": {
                        "type": "timestamp[ns, tz=UTC]|string",
                        "required": "exactly one of time_s or timestamp",
                        "constraints": "strictly increasing UTC/ISO-8601 timestamps",
                    },
                    "value": {"type": "float64", "required": True, "unit": "m3/s or m2/s"},
                },
            },
            "sections": {
                "description": (
                    "Optional tabulated 3-zone compound cross-section headers referenced by cells.section_id; "
                    "must be provided together with section_bins."
                ),
                "columns": {
                    "table_id": {"type": "int64", "required": True, "constraints": "unique >= 0"},
                    "dh": {"type": "float64", "required": True, "unit": "m", "constraints": "> 0"},
                    "n_left": {"type": "float64", "required": True, "unit": "s/m^(1/3)", "constraints": ">= 0"},
                    "n_main": {"type": "float64", "required": True, "unit": "s/m^(1/3)", "constraints": ">= 0"},
                    "n_right": {"type": "float64", "required": True, "unit": "s/m^(1/3)", "constraints": ">= 0"},
                    "bed_m": {"type": "float64", "required": False, "default": 0.0, "unit": "m"},
                },
            },
            "section_bins": {
                "description": (
                    "Uniform depth-bin hydraulic lookup rows for tabulated sections; "
                    "must be provided together with sections."
                ),
                "columns": {
                    "table_id": {"type": "int64", "required": True, "constraints": "references sections.table_id"},
                    "bin_index": {
                        "type": "int64",
                        "required": True,
                        "constraints": "0..K-1 per table_id, >= 2 rows per table",
                    },
                    "area": {"type": "float64", "required": True, "unit": "m2"},
                    "top_width": {"type": "float64", "required": True, "unit": "m"},
                    "i1_over_g": {"type": "float64", "required": True, "unit": "m3"},
                    "a_left": {"type": "float64", "required": True, "unit": "m2"},
                    "a_right": {"type": "float64", "required": True, "unit": "m2"},
                    "k0_left": {"type": "float64", "required": True, "unit": "m^(8/3)"},
                    "k0_main": {"type": "float64", "required": True, "unit": "m^(8/3)"},
                    "k0_right": {"type": "float64", "required": True, "unit": "m^(8/3)"},
                },
            },
            "storage_cells": {
                "description": (
                    "Optional quasi-2D 0D floodplain storage basins; must be provided together with storage_curves."
                ),
                "columns": {
                    "name": {"type": "string", "required": True, "constraints": "unique non-empty storage identifier"},
                    "initial_volume_m3": {
                        "type": "float64",
                        "required": False,
                        "unit": "m3",
                        "default": 0.0,
                        "constraints": ">= 0; takes precedence over initial_stage_m when non-null",
                    },
                    "initial_stage_m": {
                        "type": "float64",
                        "required": False,
                        "unit": "m",
                        "constraints": "inverted via storage_curves when initial_volume_m3 is omitted/null",
                    },
                    "rainfall_m3_s": {
                        "type": "float64",
                        "required": False,
                        "unit": "m3/s",
                        "default": 0.0,
                    },
                },
            },
            "storage_curves": {
                "description": (
                    "Piecewise-linear elevation-volume hypsometric curves for storage_cells; "
                    "must be provided together with storage_cells."
                ),
                "columns": {
                    "name": {"type": "string", "required": True, "constraints": "references storage_cells.name"},
                    "elevation_m": {
                        "type": "float64",
                        "required": True,
                        "unit": "m",
                        "constraints": "strictly increasing, >= 2 rows per storage cell",
                    },
                    "volume_m3": {
                        "type": "float64",
                        "required": True,
                        "unit": "m3",
                        "constraints": "strictly increasing, starting at 0.0",
                    },
                },
            },
            "storage_links": {
                "description": (
                    "Optional river-to-basin levee/breach links (mode='river') and inter-basin links (mode='basin')."
                ),
                "columns": {
                    "name": {"type": "string", "required": False, "constraints": "unique when provided"},
                    "mode": {"type": "string", "required": True, "enum": ["river", "basin"]},
                    "kind": {
                        "type": "string",
                        "required": True,
                        "enum": ["weir", "orifice", "breach", "culvert"],
                    },
                    "reach": {"type": "string", "required": "required when mode='river'"},
                    "distance_m": {
                        "type": "float64",
                        "required": False,
                        "unit": "m",
                        "constraints": "point river link location; cannot combine with start_m/end_m",
                    },
                    "start_m": {
                        "type": "float64",
                        "required": False,
                        "unit": "m",
                        "constraints": "distributed river link interval start",
                    },
                    "end_m": {
                        "type": "float64",
                        "required": False,
                        "unit": "m",
                        "constraints": "distributed river link interval end",
                    },
                    "source_storage": {
                        "type": "string",
                        "required": "required when mode='basin'",
                        "constraints": "references storage_cells.name",
                    },
                    "target_storage": {
                        "type": "string",
                        "required": True,
                        "constraints": "references storage_cells.name",
                    },
                    "crest": {"type": "float64", "required": True, "unit": "m"},
                    "width": {
                        "type": "float64",
                        "required": True,
                        "unit": "m",
                        "constraints": ">= 0 (> 0 except initial breach width)",
                    },
                    "discharge_coeff": {
                        "type": "float64",
                        "required": False,
                        "default": 0.58,
                        "constraints": "> 0",
                    },
                    "aux0": {
                        "type": "float64",
                        "required": False,
                        "default": 0.0,
                        "constraints": "opening (m) for orifice/culvert; final_crest (m) for breach",
                    },
                    "aux1": {
                        "type": "float64",
                        "required": False,
                        "default": 0.0,
                        "constraints": "final_width (m) for breach; culvert_length (m) for culvert",
                    },
                    "aux2": {
                        "type": "float64",
                        "required": False,
                        "default": 0.0,
                        "constraints": "breach_start (s) for breach; manning for culvert",
                    },
                    "aux3": {
                        "type": "float64",
                        "required": False,
                        "default": 0.0,
                        "constraints": "breach_duration (s) for breach; loss_coeff for culvert",
                    },
                },
            },
        },
        "output_hydrograph": {
            "description": "Long-format Arrow/Parquet/DuckDB table returned by `Result.to_arrow()`.",
            "columns": {
                "timestamp": {
                    "type": "timestamp[ns, tz=UTC]",
                    "nullable": False,
                    "present": "included when Network/Result has a non-null epoch",
                },
                "time_s": {"type": "float64", "nullable": False, "unit": "s"},
                "gauge": {"type": "string", "nullable": False},
                "reach": {"type": "string", "nullable": True},
                "distance_m": {"type": "float64", "nullable": True, "unit": "m"},
                "bed_m": {"type": "float64", "nullable": False, "unit": "m"},
                "stage_m": {"type": "float64", "nullable": False, "unit": "m"},
                "depth_m": {"type": "float64", "nullable": False, "unit": "m"},
                "discharge_m3_s": {"type": "float64", "nullable": False, "unit": "m3/s"},
                "velocity_m_s": {"type": "float64", "nullable": False, "unit": "m/s"},
                "froude": {"type": "float64", "nullable": False, "unit": "1"},
            },
        },
        "output_storage": {
            "description": "Long-format Arrow/Parquet/DuckDB table returned by `Result.storage_to_arrow()`.",
            "columns": {
                "timestamp": {
                    "type": "timestamp[ns, tz=UTC]",
                    "nullable": False,
                    "present": "included when Network/Result has a non-null epoch",
                },
                "time_s": {"type": "float64", "nullable": False, "unit": "s"},
                "storage": {"type": "string", "nullable": False},
                "stage_m": {"type": "float64", "nullable": False, "unit": "m"},
                "volume_m3": {"type": "float64", "nullable": False, "unit": "m3"},
            },
        },
    }
