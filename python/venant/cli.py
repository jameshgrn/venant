"""JSON-first CLI for inspecting, warm-starting, and solving `venant` network bundles."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import csv
from datetime import date, datetime
from decimal import Decimal
import json
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any, NoReturn, cast

from ._bundle import load_network, save_network, schema_spec
from ._core import VALID_BACKENDS, doctor

if TYPE_CHECKING:
    from . import Network
    from ._core import Backend, Result, Scheme
    from ._ensemble import EnsembleResult


class _JsonArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        raise ValueError(message)


def _json_safe(value: Any) -> Any:
    """Convert NumPy/Arrow/DuckDB scalar values into strict JSON-serializable Python values."""
    if value is None or isinstance(value, (bool, str, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Decimal):
        val = float(value)
        return val if math.isfinite(val) else None
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if hasattr(value, "item") and callable(value.item):
        return _json_safe(value.item())
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


def _query_result_sql(result: Result, sql: str) -> list[dict[str, Any]]:
    """Run a DuckDB SQL query over `res` and `storage` Arrow tables and return JSON-safe row dicts."""
    import duckdb

    con = duckdb.connect()
    try:
        con.register("res", result.to_arrow())
        con.register("storage", result.storage_to_arrow())
        rel = con.sql(sql)
        if rel is None:
            return []
        columns = list(rel.columns)
        rows = rel.fetchall()
        return [{col: _json_safe(val) for col, val in zip(columns, row)} for row in rows]
    finally:
        con.close()


def _solve_payload(
    network: Network,
    *,
    duration: float,
    sample_interval: float,
    backend: Backend = "auto",
    scheme: Scheme = "second",
    max_step: float = 180.0,
    cfl: float = 0.45,
    output: str | Path | None = None,
    sql: str | None = None,
) -> dict[str, Any]:
    """Run `network.solve(...)`, optionally write Parquet output or run SQL, and return JSON payload."""
    res = network.solve(
        duration=duration,
        sample_interval=sample_interval,
        max_step=max_step,
        cfl=cfl,
        backend=backend,
        scheme=scheme,
    )
    payload: dict[str, Any] = {
        "ok": True,
        "device": res.device,
        "steps": int(res.steps),
        "gpu_seconds": _json_safe(res.gpu_seconds),
        "boundary_volume": _json_safe(res.boundary_volume),
        "gross_boundary_volume": _json_safe(res.gross_boundary_volume),
        "volume_residual": _json_safe(res.volume_residual),
        "gauges": list(res.gauge_names),
        "sample_count": len(res.times),
    }
    if res.storage_names:
        payload["storage_cells"] = list(res.storage_names)
    if output is not None:
        import pyarrow.parquet as pq

        out_path = Path(output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(res.to_arrow(), out_path)
        payload["output"] = str(out_path.resolve())
    if sql is not None:
        payload["query_rows"] = _query_result_sql(res, sql)
    return payload


def _inspect_payload(network: Network, *, duration: float | None = None) -> tuple[dict[str, Any], int]:
    from ._diagnostics import inspect_network

    diags = inspect_network(network, duration=duration)
    error_count = sum(1 for d in diags if d.severity == "error")
    warning_count = sum(1 for d in diags if d.severity == "warning")
    payload = {
        "ok": error_count == 0,
        "error_count": error_count,
        "warning_count": warning_count,
        "diagnostics": [_json_safe(d.to_dict()) for d in diags],
    }
    return payload, (0 if error_count == 0 else 1)


def _query_ensemble_sql(ensemble: EnsembleResult, sql: str) -> list[dict[str, Any]]:
    """Run a DuckDB SQL query over `ens` (and `storage` when present) and return JSON-safe row dicts."""
    import duckdb

    con = duckdb.connect()
    try:
        con.register("ens", ensemble.to_arrow())
        if any(r.storage_names for r in ensemble.results):
            con.register("storage", ensemble.storage_to_arrow())
        rel = con.sql(sql)
        if rel is None:
            return []
        columns = list(rel.columns)
        rows = rel.fetchall()
        return [{col: _json_safe(val) for col, val in zip(columns, row)} for row in rows]
    finally:
        con.close()


def _load_params_table(params_path: str | Path) -> Any:
    """Load an ensemble parameter table from `.csv`, `.parquet`, or `.json`."""
    path = Path(params_path)
    if not path.is_file():
        raise FileNotFoundError(f"parameter table not found: {path}")
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        import pyarrow.parquet as pq

        return pq.read_table(path)
    if suffix == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            return payload
        if isinstance(payload, list):
            if not payload or not all(isinstance(row, dict) for row in payload):
                raise ValueError(f"JSON parameter table {path} must be a non-empty list of objects or column dict")
            keys = list(payload[0].keys())
            return {k: [row[k] for row in payload] for k in keys}
        raise ValueError(f"unsupported JSON root type {type(payload).__name__} in {path}")
    if suffix == ".csv":
        with path.open(encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            if reader.fieldnames is None:
                raise ValueError(f"CSV parameter table {path} has no header row")
            rows = list(reader)
        if not rows:
            raise ValueError(f"CSV parameter table {path} has 0 rows")
        cols: dict[str, list[Any]] = {}
        for col in reader.fieldnames:
            raw_vals = [row[col] for row in rows]
            if col == "run_id":
                cols[col] = raw_vals
            else:
                try:
                    cols[col] = [float(v) for v in raw_vals]
                except ValueError as exc:
                    raise ValueError(f"CSV parameter column {col!r} in {path} contains non-numeric value") from exc
        return cols
    raise ValueError(f"unsupported parameter file extension {suffix!r} for {path}; expected .csv, .parquet, or .json")


def _sweep_payload(
    network: Network,
    params_path: str | Path,
    *,
    duration: float,
    sample_interval: float,
    backend: Backend = "auto",
    scheme: Scheme = "second",
    max_step: float = 180.0,
    cfl: float = 0.45,
    cpu_threads: int = 0,
    warm_start: bool = False,
    output: str | Path | None = None,
    sql: str | None = None,
) -> dict[str, Any]:
    """Run `sweep_ensemble(...)` from a parameter file, optionally writing Parquet or querying SQL."""
    from ._ensemble import sweep_ensemble

    params = _load_params_table(params_path)
    ens = sweep_ensemble(
        network,
        params,
        duration=duration,
        sample_interval=sample_interval,
        warm_start=warm_start,
        max_step=max_step,
        cfl=cfl,
        backend=backend,
        scheme=scheme,
        cpu_threads=cpu_threads,
    )
    payload: dict[str, Any] = {
        "ok": True,
        "members": len(ens.results),
        "run_ids": list(ens.run_ids),
        "device": ens.device,
        "steps": int(ens.steps),
        "gpu_seconds": _json_safe(ens.gpu_seconds),
        "total_volume_residual": _json_safe(ens.total_volume_residual),
        "gauges": list(ens.results[0].gauge_names) if ens.results else [],
        "sample_count": len(ens.results[0].times) if ens.results else 0,
    }
    if output is not None:
        import pyarrow.parquet as pq

        out_path = Path(output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(ens.to_arrow(), out_path)
        payload["output"] = str(out_path.resolve())
    if sql is not None:
        payload["query_rows"] = _query_ensemble_sql(ens, sql)
    return payload


def _warm_start_payload(
    bundle_dir: str | Path,
    *,
    out_dir: str | Path | None = None,
    t0: float | None = None,
) -> dict[str, Any]:
    from ._hydraulics import warm_start_network

    net = load_network(bundle_dir)
    warm_start_network(net, t0=t0)
    target = out_dir if out_dir is not None else bundle_dir
    out_path = save_network(net, target)
    return {
        "ok": True,
        "bundle": str(out_path),
        "reaches": list(net._reaches.keys()),
    }


def _build_parser() -> _JsonArgumentParser:
    parser = _JsonArgumentParser(prog="venant", description="1D Saint-Venant river network solver CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("schema", help="Print the self-describing network and output schema as JSON.")
    subparsers.add_parser("doctor", help="Inspect native library, GPU backends, and optional packages as JSON.")

    inspect_p = subparsers.add_parser("inspect", help="Inspect a Parquet/JSON bundle for hydraulic/topology issues.")
    inspect_p.add_argument("bundle_dir", help="Path to the venant network bundle directory.")
    inspect_p.add_argument("--duration", type=float, default=None, help="Optional simulation duration in seconds.")

    warm_p = subparsers.add_parser("warm-start", help="Compute steady initial conditions for a network bundle.")
    warm_p.add_argument("bundle_dir", help="Path to the venant network bundle directory.")
    warm_p.add_argument("--out", dest="out_dir", default=None, help="Optional output bundle directory.")
    warm_p.add_argument(
        "--t0",
        type=float,
        default=None,
        help="Reference time in seconds for boundary evaluation (default: the bundle's start time).",
    )

    solve_p = subparsers.add_parser("solve", help="Solve a network bundle and return structured JSON summary.")
    solve_p.add_argument("bundle_dir", help="Path to the venant network bundle directory.")
    solve_p.add_argument("--duration", type=float, required=True, help="Simulation duration in seconds.")
    solve_p.add_argument("--sample-interval", type=float, required=True, help="Output sampling interval in seconds.")
    solve_p.add_argument(
        "--backend",
        choices=VALID_BACKENDS,
        default="auto",
        help="Execution backend (default: auto).",
    )
    solve_p.add_argument(
        "--scheme",
        choices=("first", "second"),
        default="second",
        help="Numerical flux reconstruction scheme (default: second).",
    )
    solve_p.add_argument("--max-step", type=float, default=180.0, help="Maximum time step in seconds.")
    solve_p.add_argument("--cfl", type=float, default=0.45, help="CFL safety number.")
    solve_p.add_argument("--output", default=None, help="Optional Parquet output path for sampled hydrographs.")
    solve_p.add_argument("--sql", default=None, help="Optional DuckDB SQL query over tables `res` and `storage`.")

    sweep_p = subparsers.add_parser("sweep", help="Run a parameter-sweep ensemble on a network bundle.")
    sweep_p.add_argument("bundle_dir", help="Path to the venant network bundle directory.")
    sweep_p.add_argument("params_path", help="Path to parameter table (.csv, .parquet, or .json).")
    sweep_p.add_argument("--duration", type=float, required=True, help="Simulation duration in seconds.")
    sweep_p.add_argument("--sample-interval", type=float, required=True, help="Output sampling interval in seconds.")
    sweep_p.add_argument(
        "--backend",
        choices=VALID_BACKENDS,
        default="auto",
        help="Execution backend (default: auto).",
    )
    sweep_p.add_argument(
        "--scheme",
        choices=("first", "second"),
        default="second",
        help="Numerical flux reconstruction scheme (default: second).",
    )
    sweep_p.add_argument("--max-step", type=float, default=180.0, help="Maximum time step in seconds.")
    sweep_p.add_argument("--cfl", type=float, default=0.45, help="CFL safety number.")
    sweep_p.add_argument("--cpu-threads", type=int, default=0, help="CPU worker threads (0 = auto).")
    sweep_p.add_argument(
        "--warm-start",
        action="store_true",
        help="Start each member from its own steady state, solved after its parameters are applied, "
        "instead of the bundle's initial state.",
    )
    sweep_p.add_argument("--output", default=None, help="Optional Parquet output path for ensemble hydrographs.")
    sweep_p.add_argument("--sql", default=None, help="Optional DuckDB SQL query over tables `ens` and `storage`.")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Execute the `venant` CLI and emit structured JSON to stdout."""
    parser = _build_parser()
    try:
        args = parser.parse_args(list(argv) if argv is not None else None)
        if args.command == "schema":
            print(json.dumps(_json_safe(schema_spec()), indent=2, allow_nan=False))
            return 0
        if args.command == "doctor":
            info = _json_safe(doctor())
            print(json.dumps(info, indent=2, allow_nan=False))
            return 0 if info.get("ok") else 1
        if args.command == "inspect":
            net = load_network(args.bundle_dir)
            payload, code = _inspect_payload(net, duration=args.duration)
            print(json.dumps(payload, indent=2, allow_nan=False))
            return code
        if args.command == "warm-start":
            payload = _warm_start_payload(args.bundle_dir, out_dir=args.out_dir, t0=args.t0)
            print(json.dumps(payload, indent=2, allow_nan=False))
            return 0
        if args.command == "solve":
            net = load_network(args.bundle_dir)
            payload = _solve_payload(
                net,
                duration=args.duration,
                sample_interval=args.sample_interval,
                backend=cast("Backend", args.backend),
                scheme=cast("Scheme", args.scheme),
                max_step=args.max_step,
                cfl=args.cfl,
                output=args.output,
                sql=args.sql,
            )
            print(json.dumps(payload, indent=2, allow_nan=False))
            return 0
        if args.command == "sweep":
            net = load_network(args.bundle_dir)
            payload = _sweep_payload(
                net,
                args.params_path,
                duration=args.duration,
                sample_interval=args.sample_interval,
                backend=cast("Backend", args.backend),
                scheme=cast("Scheme", args.scheme),
                max_step=args.max_step,
                cfl=args.cfl,
                cpu_threads=args.cpu_threads,
                warm_start=args.warm_start,
                output=args.output,
                sql=args.sql,
            )
            print(json.dumps(payload, indent=2, allow_nan=False))
            return 0
        raise ValueError(f"unknown command {args.command!r}")
    except SystemExit as exc:
        if exc.code == 0 or exc.code is None:
            return 0
        err_payload = {
            "ok": False,
            "error_type": "SystemExit",
            "message": f"CLI exited with code {exc.code}",
        }
        print(json.dumps(err_payload, indent=2, allow_nan=False))
        return 1
    except Exception as exc:
        err_payload = {
            "ok": False,
            "error_type": type(exc).__name__,
            "message": str(exc),
        }
        print(json.dumps(err_payload, indent=2, allow_nan=False))
        return 1 if isinstance(exc, (ValueError, FileNotFoundError, TypeError)) else 2
