"""Multi-axis performance, roofline, ensemble, ablation, precision, and competitor benchmark suite."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
import platform
import re
import statistics
import subprocess
import sys
import time
from typing import Any

import numpy as np

import venant
from venant._core import (
    BOUNDARY_DTYPE,
    BOUNDARY_SAMPLE_DTYPE,
    CELL_DTYPE,
    DISCHARGE_BOUNDARY,
    JUNCTION_DTYPE,
    LATERAL_SOURCE_DTYPE,
    LEFT_END,
    LINKS_DTYPE,
    PORT_BIT,
    PORT_DTYPE,
    RIGHT_END,
    STAGE_BOUNDARY,
    STATE_DTYPE,
    Backend,
    Case,
    Scheme,
    solve,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
GRAVITY = 9.80665

# Algorithmic minimum global-memory bytes transferred per cell-step:
# 1st order FP32+Kahan: read Cell(32)+Links(8)+State(8)+Err(4) + write State(8)+Err(4) = 64 B
# 1st order FP32 no-Kahan: 56 B
# 1st order FP64: read Cell(64)+Links(8)+State(16) + write State(16) = 104 B
# 2nd order FP32+Kahan (2 RK stages):
#   Stage 1: read Cell(32)+Links(8)+State(8)+Err(4) + write Stage(8)+Carry(12) = 72 B
#   Stage 2: read Cell(32)+Links(8)+State0(8)+Stage(8)+Err(4)+Carry(12) + write Out(8)+Err(4) = 84 B -> 156 B
# 2nd order FP64 (2 RK stages):
#   Stage 1: read Cell(64)+Links(8)+State(16) + write Stage(16)+Carry(24) = 128 B
#   Stage 2: read Cell(64)+Links(8)+State0(16)+Stage(16)+Carry(24) + write Out(16) = 144 B -> 272 B
BYTES_PER_CELL_STEP: dict[tuple[str, str], int] = {
    ("first", "metal"): 64,
    ("first", "cuda"): 64,
    ("first", "cpu-fp32"): 56,
    ("first", "cpu"): 104,
    ("first", "cpu_1t"): 104,
    ("first", "cuda-fp64"): 104,
    ("second", "metal"): 156,
    ("second", "cuda"): 156,
    ("second", "cpu-fp32"): 144,
    ("second", "cpu"): 272,
    ("second", "cpu_1t"): 272,
    ("second", "cuda-fp64"): 272,
}


def _allocated_cpus() -> int:
    for var in ("VENANT_CPU_THREADS", "SLURM_CPUS_PER_TASK"):
        raw = os.environ.get(var, "").strip()
        if raw.isdigit() and int(raw) > 0:
            return int(raw)
    if hasattr(os, "sched_getaffinity"):
        try:
            aff = len(os.sched_getaffinity(0))  # type: ignore[attr-defined]
            if aff > 0:
                return aff
        except OSError:
            pass
    return os.cpu_count() or 1


def _host_metadata() -> dict[str, Any]:
    cpu_brand = platform.processor() or platform.machine()
    if sys.platform == "darwin":
        try:
            out = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                text=True,
                timeout=5,
            ).strip()
            if out:
                cpu_brand = out
        except Exception:
            pass
    elif Path("/proc/cpuinfo").is_file():
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace").splitlines():
            if line.lower().startswith("model name"):
                cpu_brand = line.split(":", 1)[1].strip()
                break
    return {
        "platform": sys.platform,
        "system": platform.system(),
        "machine": platform.machine(),
        "cpu_brand": cpu_brand,
        "logical_cpus": os.cpu_count() or 1,
        "allocated_cpus": _allocated_cpus(),
        "python_version": platform.python_version(),
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def _detect_gpu_backends(metallib: Path | None) -> list[Backend]:
    tiny = venant.Network()
    tiny.add_reach("r", dx=50.0, bed=0.0, width=10.0, manning=0.03, initial_stage=2.0, cells=16)
    tiny.add_pulse_boundary("r", "left", "discharge", base=10.0)
    tiny.add_pulse_boundary("r", "right", "stage", base=2.0)
    tiny.add_gauge("g", "r", 250.0)

    candidates: tuple[Backend, ...] = ("cuda", "cuda-fp64", "metal")
    found: list[Backend] = []
    for candidate in candidates:
        try:
            tiny.solve(
                duration=10.0,
                sample_interval=10.0,
                backend=candidate,
                metallib=metallib,
            )
            found.append(candidate)
        except Exception:
            continue
    return found


def build_dendritic_case(cell_count: int, duration: float, seed: int = 1) -> Case:
    """Build a balanced binary dendritic river tree matching `venant::make_network`."""
    rng = np.random.default_rng(seed)
    leaf_count = max(1, cell_count // 160)
    first_leaf = leaf_count - 1
    reach_count = 2 * leaf_count - 1

    reach_q = np.zeros(reach_count, dtype=np.float64)
    reach_leaves = np.ones(reach_count, dtype=np.int32)
    for r in range(reach_count - 1, -1, -1):
        if r >= first_leaf:
            reach_q[r] = 3.0 + 3.0 * float(rng.random())
        else:
            c1 = 2 * r + 1
            c2 = 2 * r + 2
            reach_q[r] = reach_q[c1] + reach_q[c2]
            reach_leaves[r] = reach_leaves[c1] + reach_leaves[c2]

    cells = np.zeros(cell_count, dtype=CELL_DTYPE)
    initial = np.zeros(cell_count, dtype=STATE_DTYPE)
    links = np.zeros(cell_count, dtype=LINKS_DTYPE)
    ports = np.zeros(2 * reach_count, dtype=PORT_DTYPE)

    inlet_stages = np.zeros(reach_count, dtype=np.float64)
    outlet_stage = 10.0
    outlet_depth = 2.2
    cursor = 0
    base_per_reach = cell_count // reach_count
    rem = cell_count % reach_count

    for r in range(reach_count):
        cnt = base_per_reach + (1 if r < rem else 0)
        first = cursor
        last = cursor + cnt - 1
        cursor += cnt

        inlet_port = 2 * r
        outlet_port = 2 * r + 1
        ports[inlet_port] = (first, LEFT_END)
        ports[outlet_port] = (last, RIGHT_END)

        h = 2.2 + 0.48 * math.log2(float(reach_leaves[r]))
        v = 0.58 + 0.16 * float(rng.random())
        side = 0.35 + 0.35 * float(rng.random())
        q_r = float(reach_q[r])
        width = max(1.5, q_r / (v * h) - side * h)
        mean_n = 0.026 + 0.009 * float(rng.random())
        phase = 2.0 * float(rng.random())
        if r == 0:
            outlet_depth = h

        dx_arr = 500.0 + 300.0 * rng.random(cnt)
        frac = np.arange(cnt, dtype=np.float64) / max(1, cnt)
        b_arr = width * (1.0 + 0.07 * np.sin(7.0 * frac + phase))
        n_arr = mean_n * (0.97 + 0.06 * rng.random(cnt))
        a_arr = h * (b_arr + side * h)
        perim = b_arr + 2.0 * h * math.hypot(1.0, side)
        m_slope = n_arr * q_r / (a_arr * np.power(a_arr / perim, 2.0 / 3.0))
        drops = m_slope * m_slope * dx_arr

        dn_stage = outlet_stage if r == 0 else float(inlet_stages[(r - 1) // 2])
        rev_cum = np.cumsum(drops[::-1])[::-1]
        # face_stage at downstream face of cell j is dn_stage + (rev_cum[j] - drops[j])
        face_dn = dn_stage + rev_cum - drops
        beds = face_dn + 0.5 * drops - h
        inlet_stages[r] = dn_stage + float(rev_cum[0])

        sl = slice(first, last + 1)
        cells["bed"][sl] = beds
        cells["width"][sl] = b_arr
        cells["side_slope"][sl] = side
        cells["dx"][sl] = dx_arr
        cells["manning"][sl] = n_arr
        cells["cfl_dx"][sl] = dx_arr
        initial["area"][sl] = a_arr
        initial["discharge"][sl] = q_r

        idx = np.arange(first, last + 1, dtype=np.uint32)
        links["left"][sl] = idx - 1
        links["right"][sl] = idx + 1
        links["left"][first] = int(PORT_BIT | inlet_port)
        links["right"][last] = int(PORT_BIT | outlet_port)

    junctions = np.zeros(first_leaf, dtype=JUNCTION_DTYPE)
    for r in range(first_leaf):
        c1_out = 2 * (2 * r + 1) + 1
        c2_out = 2 * (2 * r + 2) + 1
        p_in = 2 * r
        junctions["ports"][r] = (c1_out, c2_out, p_in)

    boundaries = np.zeros(leaf_count + 1, dtype=BOUNDARY_DTYPE)
    for idx_leaf, r in enumerate(range(first_leaf, reach_count)):
        q_r = float(reach_q[r])
        boundaries[idx_leaf] = (
            2 * r,
            DISCHARGE_BOUNDARY,
            q_r,
            q_r * (0.60 + 0.65 * float(rng.random())),
            duration * (0.32 + 0.20 * float(rng.random())),
            duration * (0.28 + 0.12 * float(rng.random())),
            0,
            0,
        )
    rise = min(6.0, max(2.4, 0.8 + 0.56 * outlet_depth))
    boundaries[leaf_count] = (
        1,
        STAGE_BOUNDARY,
        outlet_stage,
        rise,
        0.05 * duration,
        0.30 * duration,
        0,
        0,
    )

    gauges = np.unique(
        np.array(
            [0, cell_count // 4, cell_count // 2, (3 * cell_count) // 4, max(0, cell_count - 1)],
            dtype=np.uint32,
        )
    )
    case = Case(
        cells=cells,
        initial=initial,
        links=links,
        ports=ports,
        junctions=junctions,
        boundaries=boundaries,
        gauges=gauges,
        gauge_positions=np.full(len(gauges), 0.5),
        boundary_samples=np.empty(0, dtype=BOUNDARY_SAMPLE_DTYPE),
        sources=np.empty(0, dtype=LATERAL_SOURCE_DTYPE),
    )
    case.compute_cfl_lengths()
    return case


def run_stream_probe(build_dir: Path) -> dict[str, Any]:
    probe = build_dir / ("venant_stream_probe.exe" if sys.platform == "win32" else "venant_stream_probe")
    if not probe.is_file():
        return {"error": f"stream probe not found at {probe}"}
    out = subprocess.check_output([os.fspath(probe)], text=True, timeout=60).strip()
    data = json.loads(out)
    print(f"[Axis 1: STREAM Triad] {data}", flush=True)
    return data


def run_mesh_scaling(
    gpu_backends: list[Backend],
    stream_info: dict[str, Any],
    metallib: Path | None,
    quick: bool = False,
) -> list[dict[str, Any]]:
    sizes = (
        [256, 1024, 4096, 16384, 65536, 262144, 1048576]
        if quick
        else [256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576, 2097152, 4194304]
    )
    cpu_mt_triad = float(stream_info.get("cpu_mt_gbps") or 0.0)
    cpu_1t_triad = float(stream_info.get("cpu_1t_gbps") or 0.0)
    gpu_triad = float(stream_info.get("gpu_gbps") or 0.0)

    rows: list[dict[str, Any]] = []
    for scheme in ("first", "second"):
        scheme_t: Scheme = "second" if scheme == "second" else "first"
        for n in sizes:
            if n <= 16384:
                duration, repeats = 14400.0, (3 if quick else 5)
            elif n <= 131072:
                duration, repeats = 5400.0, 3
            elif n <= 1048576:
                duration, repeats = 1800.0, 3
            else:
                duration, repeats = 900.0, 3

            case = build_dendritic_case(n, duration=duration, seed=1)
            backends: list[tuple[str, Backend, int]] = []
            if n <= 65536:
                backends.append(("cpu_1t", "cpu", 1))
            if n <= 2097152:
                backends.append(("cpu", "cpu", 0))
                backends.append(("cpu-fp32", "cpu-fp32", 0))
            for gb in gpu_backends:
                backends.append((gb, gb, 0))

            ref_stage: np.ndarray | None = None
            for label, b_arg, threads in backends:
                # Warmup
                res_warm = solve(
                    case,
                    duration=duration,
                    sample_interval=duration,
                    backend=b_arg,
                    scheme=scheme_t,
                    cpu_threads=threads,
                    metallib=metallib,
                )
                if label in ("cpu", "cpu_1t") and ref_stage is None:
                    ref_stage = res_warm.stage

                wall_samples: list[float] = []
                gpu_samples: list[float] = []
                last_res = res_warm
                for _ in range(repeats):
                    t0 = time.perf_counter()
                    last_res = solve(
                        case,
                        duration=duration,
                        sample_interval=duration,
                        backend=b_arg,
                        scheme=scheme_t,
                        cpu_threads=threads,
                        metallib=metallib,
                    )
                    wall_samples.append(time.perf_counter() - t0)
                    if last_res.gpu_seconds > 0.0:
                        gpu_samples.append(last_res.gpu_seconds)

                if last_res.volume_residual > 1e-3:
                    raise RuntimeError(
                        f"Mass balance residual {last_res.volume_residual} > 1e-3 on {label} N={n} {scheme}"
                    )

                med_wall = statistics.median(wall_samples)
                med_gpu = statistics.median(gpu_samples) if gpu_samples else 0.0
                steps = int(last_res.steps)
                wall_gcups = (1e-9 * n * steps) / med_wall if med_wall > 0 else 0.0
                kernel_gcups = (1e-9 * n * steps) / med_gpu if med_gpu > 0 else wall_gcups
                bytes_cell = BYTES_PER_CELL_STEP[(scheme, label)]
                eff_time = med_gpu if med_gpu > 0.0 else med_wall
                achieved_gbps = (1e-9 * n * steps * bytes_cell) / eff_time if eff_time > 0 else 0.0

                ref_triad = (
                    cpu_1t_triad if label == "cpu_1t" else (cpu_mt_triad if label.startswith("cpu") else gpu_triad)
                )
                pct_triad = (100.0 * achieved_gbps / ref_triad) if ref_triad > 0 else 0.0
                max_stage_diff = float(np.max(np.abs(last_res.stage - ref_stage))) if ref_stage is not None else 0.0

                row = {
                    "scheme": scheme,
                    "cells": n,
                    "backend": label,
                    "device": last_res.device,
                    "steps": steps,
                    "repeats": repeats,
                    "wall_s": med_wall,
                    "gpu_s": med_gpu,
                    "wall_gcups": wall_gcups,
                    "kernel_gcups": kernel_gcups,
                    "bytes_per_cell_step": bytes_cell,
                    "achieved_gbps": achieved_gbps,
                    "pct_stream_triad": pct_triad,
                    "volume_residual": float(last_res.volume_residual),
                    "max_stage_diff_vs_fp64_m": max_stage_diff,
                }
                rows.append(row)
                print(
                    f"[Axis 2: Mesh] {scheme:6s} N={n:7d} {label:10s} | "
                    f"wall={med_wall:.4f}s ({wall_gcups:.3f} GCUPS) | "
                    f"BW={achieved_gbps:.1f} GB/s ({pct_triad:.1f}% triad)",
                    flush=True,
                )
    return rows


def _trim_network_gauges(net: venant.Network, max_gauges: int = 12) -> venant.Network:
    if len(net._gauges) <= max_gauges:
        return net
    tables = net.to_tables()
    gauges_tbl = tables["gauges"]
    n_rows = gauges_tbl.num_rows
    keep_idx = np.linspace(0, n_rows - 1, max_gauges, dtype=int)
    tables["gauges"] = gauges_tbl.take(keep_idx.tolist())
    return venant.Network.from_tables(
        tables["cells"],
        junctions=tables.get("junctions"),
        links=tables.get("links"),
        boundaries=tables.get("boundaries"),
        boundary_series=tables.get("boundary_series"),
        gauges=tables["gauges"],
        sources=tables.get("sources"),
        source_series=tables.get("source_series"),
        epoch=net.epoch,
    )


def run_ensemble_scaling(
    bundle_map: dict[str, tuple[Path, float]],
    gpu_backends: list[Backend],
    metallib: Path | None,
    quick: bool = False,
) -> list[dict[str, Any]]:
    primary_gpu: Backend | None = "cuda" if "cuda" in gpu_backends else ("metal" if "metal" in gpu_backends else None)
    has_cuda_fp64 = "cuda-fp64" in gpu_backends
    batch_sizes = [1, 4, 16, 64, 256] if quick else [1, 2, 4, 8, 16, 32, 64, 128, 256]
    repeats = 2 if quick else 3

    rows: list[dict[str, Any]] = []
    for case_name, (bundle_dir, duration_s) in bundle_map.items():
        if not bundle_dir.is_dir():
            print(f"[Axis 3: Ensemble] Skipping missing bundle {bundle_dir}", flush=True)
            continue
        net = _trim_network_gauges(venant.Network.load(bundle_dir), max_gauges=12)
        base_cells = len(net.to_case().cells)
        sample_interval = 3600.0

        for m in batch_sizes:
            scales = np.linspace(0.88, 1.12, m)
            params = {
                "run_id": [f"m_{i:03d}" for i in range(m)],
                "manning_scale": scales.tolist(),
            }

            modes: list[str] = ["cpu_mt_packed"]
            if m <= 16:
                modes.append("cpu_1t_seq")
            if primary_gpu is not None:
                modes.append("gpu_packed_ensemble")
                if m <= 16:
                    modes.append("gpu_unbatched_loop")
            if has_cuda_fp64:
                modes.append("cuda_fp64_packed_ensemble")

            for mode in modes:
                wall_times: list[float] = []
                gpu_times: list[float] = []
                steps = 0
                device_str = ""

                n_iters = 1 if (mode in ("cpu_1t_seq", "gpu_unbatched_loop") and m >= 16) else repeats
                # Warmup on m == 1 or packed modes
                if mode.endswith("packed") or mode.endswith("ensemble"):
                    b_use: Backend = (
                        "cpu"
                        if mode == "cpu_mt_packed"
                        else ("cuda-fp64" if mode == "cuda_fp64_packed_ensemble" else (primary_gpu or "cpu"))
                    )
                    venant.sweep_ensemble(
                        net,
                        params,
                        duration=duration_s,
                        sample_interval=sample_interval,
                        backend=b_use,
                        scheme="second",
                        metallib=metallib,
                    )

                for _ in range(n_iters):
                    t0 = time.perf_counter()
                    if mode == "cpu_1t_seq":
                        tot_steps = 0
                        for sc in scales:
                            res_i = venant.sweep_ensemble(
                                net,
                                {"manning_scale": [float(sc)]},
                                duration=duration_s,
                                sample_interval=sample_interval,
                                backend="cpu",
                                scheme="second",
                                cpu_threads=1,
                            )
                            tot_steps += int(res_i.steps)
                            device_str = res_i.device
                        steps = tot_steps // m
                    elif mode == "gpu_unbatched_loop":
                        assert primary_gpu is not None
                        tot_steps = 0
                        tot_gpu = 0.0
                        for sc in scales:
                            res_i = venant.sweep_ensemble(
                                net,
                                {"manning_scale": [float(sc)]},
                                duration=duration_s,
                                sample_interval=sample_interval,
                                backend=primary_gpu,
                                scheme="second",
                                metallib=metallib,
                            )
                            tot_steps += int(res_i.steps)
                            tot_gpu += float(res_i.gpu_seconds)
                            device_str = res_i.device
                        steps = tot_steps // m
                        gpu_times.append(tot_gpu)
                    else:
                        b_use2: Backend = (
                            "cpu"
                            if mode == "cpu_mt_packed"
                            else ("cuda-fp64" if mode == "cuda_fp64_packed_ensemble" else (primary_gpu or "cpu"))
                        )
                        ens = venant.sweep_ensemble(
                            net,
                            params,
                            duration=duration_s,
                            sample_interval=sample_interval,
                            backend=b_use2,
                            scheme="second",
                            metallib=metallib,
                        )
                        steps = int(ens.steps)
                        device_str = ens.device
                        if ens.gpu_seconds > 0.0:
                            gpu_times.append(float(ens.gpu_seconds))
                    wall_times.append(time.perf_counter() - t0)

                med_wall = statistics.median(wall_times)
                med_gpu = statistics.median(gpu_times) if gpu_times else 0.0
                row = {
                    "case": case_name,
                    "base_cells": base_cells,
                    "members": m,
                    "total_cells": base_cells * m,
                    "duration_s": duration_s,
                    "mode": mode,
                    "device": device_str,
                    "steps": steps,
                    "wall_s": med_wall,
                    "gpu_s": med_gpu,
                    "ms_per_member": (1e3 * med_wall) / m,
                    "members_per_sec": m / med_wall if med_wall > 0 else 0.0,
                }
                rows.append(row)
                print(
                    f"[Axis 3: Ensemble] {case_name:16s} M={m:3d} ({base_cells * m:6d} cells) "
                    f"{mode:25s} | wall={med_wall:.4f}s ({1e3 * med_wall / m:.2f} ms/member)",
                    flush=True,
                )
    return rows


def _cuda_subprocess_ablation_point(
    case_spec: str,
    backend: str,
    batch_steps: int,
    no_graph: bool,
    no_shuffle: bool,
    no_kahan: bool,
    sac_bundle: Path,
) -> dict[str, Any]:
    env = dict(os.environ)
    env["VENANT_CUDA_NO_GRAPH"] = "1" if no_graph else "0"
    env["VENANT_CUDA_NO_SHUFFLE"] = "1" if no_shuffle else "0"
    env["VENANT_CUDA_NO_KAHAN"] = "1" if no_kahan else "0"
    code = (
        "import json, statistics, sys, time, numpy as np, venant\n"
        "from pathlib import Path\n"
        "from benchmarks.scaling.run_suite import build_dendritic_case, _trim_network_gauges\n"
        "from venant._core import solve\n"
        f"spec = {case_spec!r}\n"
        f"backend = {backend!r}\n"
        f"batch_steps = {batch_steps}\n"
        f"sac_path = Path({os.fspath(sac_bundle)!r})\n"
        "if spec == 'sac_1x':\n"
        "    net = _trim_network_gauges(venant.Network.load(sac_path), 6)\n"
        "    net.solve(duration=7200.0, sample_interval=1800.0, backend=backend, scheme='second', batch_steps=batch_steps)\n"
        "    walls, gpus = [], []\n"
        "    for _ in range(3):\n"
        "        t0 = time.perf_counter()\n"
        "        r = net.solve(duration=7200.0, sample_interval=1800.0, backend=backend, scheme='second', batch_steps=batch_steps)\n"
        "        walls.append(time.perf_counter() - t0); gpus.append(r.gpu_seconds)\n"
        "    cells = 520\n"
        "elif spec == 'sac_32x':\n"
        "    net = _trim_network_gauges(venant.Network.load(sac_path), 6)\n"
        "    p = {'manning_scale': np.linspace(0.9, 1.1, 32).tolist()}\n"
        "    venant.sweep_ensemble(net, p, duration=7200.0, sample_interval=1800.0, backend=backend, scheme='second', batch_steps=batch_steps)\n"
        "    walls, gpus = [], []\n"
        "    for _ in range(3):\n"
        "        t0 = time.perf_counter()\n"
        "        r = venant.sweep_ensemble(net, p, duration=7200.0, sample_interval=1800.0, backend=backend, scheme='second', batch_steps=batch_steps)\n"
        "        walls.append(time.perf_counter() - t0); gpus.append(r.gpu_seconds)\n"
        "    cells = 520 * 32\n"
        "else:\n"
        "    cells = 524288\n"
        "    c = build_dendritic_case(cells, duration=1800.0, seed=1)\n"
        "    solve(c, duration=1800.0, sample_interval=1800.0, backend=backend, scheme='second', batch_steps=batch_steps)\n"
        "    walls, gpus = [], []\n"
        "    for _ in range(4):\n"
        "        t0 = time.perf_counter()\n"
        "        r = solve(c, duration=1800.0, sample_interval=1800.0, backend=backend, scheme='second', batch_steps=batch_steps)\n"
        "        walls.append(time.perf_counter() - t0); gpus.append(r.gpu_seconds)\n"
        "w = statistics.median(walls); g = statistics.median(gpus)\n"
        "print(json.dumps({'cells': cells, 'steps': int(r.steps), 'wall_s': w, 'gpu_s': g, "
        "'wall_gcups': 1e-9 * cells * int(r.steps) / w, 'kernel_gcups': 1e-9 * cells * int(r.steps) / max(g, 1e-9), "
        "'volume_residual': float(getattr(r, 'volume_residual', 0.0)), 'device': r.device}))\n"
    )
    out = subprocess.check_output(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        env=env,
        text=True,
        timeout=180,
    ).strip()
    return json.loads(out.splitlines()[-1])


def run_ablation_and_batch(
    sac_bundle: Path,
    gpu_backends: list[Backend],
    metallib: Path | None,
) -> dict[str, Any]:
    result: dict[str, Any] = {"batch_sweep": [], "cuda_ablation_ladder": []}
    primary_gpu = "cuda" if "cuda" in gpu_backends else ("metal" if "metal" in gpu_backends else None)
    if primary_gpu is None or not sac_bundle.is_dir():
        return result

    net = _trim_network_gauges(venant.Network.load(sac_bundle), max_gauges=6)
    batch_values = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]

    if primary_gpu == "metal":
        for bs in batch_values:
            net.solve(
                duration=7200.0,
                sample_interval=1800.0,
                backend="metal",
                scheme="second",
                batch_steps=bs,
                metallib=metallib,
            )
            walls: list[float] = []
            gpus: list[float] = []
            steps = 0
            for _ in range(3):
                t0 = time.perf_counter()
                r = net.solve(
                    duration=7200.0,
                    sample_interval=1800.0,
                    backend="metal",
                    scheme="second",
                    batch_steps=bs,
                    metallib=metallib,
                )
                walls.append(time.perf_counter() - t0)
                gpus.append(r.gpu_seconds)
                steps = int(r.steps)
            row = {
                "mode": "metal_cmdbuf",
                "cells": 520,
                "batch_steps": bs,
                "steps": steps,
                "wall_s": statistics.median(walls),
                "gpu_s": statistics.median(gpus),
            }
            result["batch_sweep"].append(row)
            print(f"[Axis 4: Batch] Metal cmdbuf batch={bs:3d} | wall={row['wall_s']:.4f}s", flush=True)
    elif primary_gpu == "cuda":
        for no_graph, mode_label in ((True, "cuda_raw_stream"), (False, "cuda_graph")):
            for bs in batch_values:
                pt = _cuda_subprocess_ablation_point(
                    "sac_1x",
                    "cuda",
                    bs,
                    no_graph=no_graph,
                    no_shuffle=False,
                    no_kahan=False,
                    sac_bundle=sac_bundle,
                )
                row = {"mode": mode_label, "batch_steps": bs, **pt}
                result["batch_sweep"].append(row)
                print(
                    f"[Axis 4: Batch] {mode_label:16s} batch={bs:3d} | wall={row['wall_s']:.4f}s",
                    flush=True,
                )

        rungs = [
            ("1_sync_per_step_noshuf", "cuda", 1, True, True, False),
            ("2_async_batch64_noshuf", "cuda", 64, True, True, False),
            ("3_async_batch64_warpshuf", "cuda", 64, True, False, False),
            ("4_cudagraph_warpshuf_fp32_nokahan", "cuda", 64, False, False, True),
            ("5_cudagraph_warpshuf_fp32_kahan", "cuda", 64, False, False, False),
            ("6_cudagraph_warpshuf_fp64", "cuda-fp64", 64, False, False, False),
        ]
        for case_spec in ("sac_1x", "sac_32x", "tree_524k"):
            for rung_name, b_name, bs, ng, ns, nk in rungs:
                if b_name == "cuda-fp64" and "cuda-fp64" not in gpu_backends:
                    continue
                pt = _cuda_subprocess_ablation_point(
                    case_spec,
                    b_name,
                    bs,
                    no_graph=ng,
                    no_shuffle=ns,
                    no_kahan=nk,
                    sac_bundle=sac_bundle,
                )
                row = {"case_spec": case_spec, "rung": rung_name, **pt}
                result["cuda_ablation_ladder"].append(row)
                print(
                    f"[Axis 4: CUDA Ablation] {case_spec:9s} {rung_name:35s} | "
                    f"wall={row['wall_s']:.4f}s ({row['wall_gcups']:.3f} GCUPS)",
                    flush=True,
                )
    return result


def run_precision_drift(
    gpu_backends: list[Backend],
    metallib: Path | None,
    quick: bool = False,
) -> list[dict[str, Any]]:
    """Measure mass-conservation and stage drift across 250 to 200,000 time steps."""
    n = 256
    dx = 25.0
    x = np.arange(n, dtype=np.float64) * dx
    bed = 0.4 * np.sin(2.0 * np.pi * x / (n * dx)) + 0.15 * np.cos(6.0 * np.pi * x / (n * dx))
    width = 40.0 + 8.0 * np.sin(4.0 * np.pi * x / (n * dx))
    # Gentle initial standing slosh around stage 4.5 m
    init_stage = 4.5 + 0.35 * np.cos(np.pi * x / (n * dx))

    net = venant.Network()
    net.add_reach(
        "slosh",
        dx=dx,
        bed=bed,
        width=width,
        side_slope=1.0,
        manning=0.022,
        storage_depth=3.6,
        storage_slope=12.0,
        initial_stage=init_stage,
    )
    net.add_wall("slosh", "left")
    net.add_wall("slosh", "right")
    net.add_gauge("left_qtr", "slosh", 0.25 * n * dx)
    net.add_gauge("mid", "slosh", 0.50 * n * dx)
    net.add_gauge("right_qtr", "slosh", 0.75 * n * dx)

    durations = [125.0, 500.0, 2000.0, 8000.0, 32000.0] if quick else [125.0, 500.0, 2000.0, 8000.0, 32000.0, 100000.0]
    rows: list[dict[str, Any]] = []

    backends: list[Backend] = ["cpu", "cpu-fp32"] + [b for b in gpu_backends if b in ("metal", "cuda", "cuda-fp64")]
    for dur in durations:
        sample_dt = max(25.0, dur / 20.0)
        ref = net.solve(
            duration=dur,
            sample_interval=sample_dt,
            max_step=0.5,
            backend="cpu",
            scheme="second",
        )
        for b in backends:
            res = (
                ref
                if b == "cpu"
                else net.solve(
                    duration=dur,
                    sample_interval=sample_dt,
                    max_step=0.5,
                    backend=b,
                    scheme="second",
                    metallib=metallib,
                )
            )
            stage_diff = float(np.max(np.abs(res.stage - ref.stage)))
            row = {
                "duration_s": dur,
                "steps": int(res.steps),
                "backend": b,
                "precision_class": (
                    "FP64"
                    if b in ("cpu", "cuda-fp64")
                    else ("FP32+Kahan" if b in ("metal", "cuda") else "FP32 (uncompensated)")
                ),
                "volume_residual": max(float(res.volume_residual), 1e-17),
                "max_stage_diff_vs_fp64_m": stage_diff,
            }
            rows.append(row)
            print(
                f"[Axis 5: Precision] steps={res.steps:6d} {b:10s} | "
                f"vol_err={res.volume_residual:.3e} | d_stage={stage_diff:.3e} m",
                flush=True,
            )
    return rows


def _analytic_ritter_check(h: list[float], q: list[float], nx: int, dx: float, terminal: float) -> dict[str, float]:
    c = math.sqrt(GRAVITY)
    depth_l1 = 0.0
    q_l1 = 0.0
    depth_sq = 0.0
    for i, (hi, qi) in enumerate(zip(h, q)):
        s = ((i + 0.5) * dx - nx * dx / 2.0) / terminal
        if s <= -c:
            hr, qr = 1.0, 0.0
        elif s < 2.0 * c:
            hr = ((2.0 * c - s) / 3.0) ** 2 / GRAVITY
            qr = hr * (2.0 / 3.0) * (c + s)
        else:
            hr, qr = 0.0, 0.0
        depth_l1 += abs(hi - hr)
        q_l1 += abs(qi - qr)
        depth_sq += (hi - hr) ** 2
    depth_l1 *= dx / (3.0 * c * terminal)
    q_l1 *= dx / (3.0 * c * terminal * c)
    mass_err = abs(sum(h) - nx / 2.0) / (nx / 2.0)
    if not (depth_l1 < 0.035 and q_l1 < 0.04 and mass_err < 2e-4):
        raise RuntimeError(
            f"Ritter analytical gate failed (nx={nx}): depth_l1={depth_l1}, q_l1={q_l1}, mass={mass_err}"
        )
    return {
        "depth_l1_scaled": depth_l1,
        "discharge_l1_scaled": q_l1,
        "depth_rmse_m": math.sqrt(depth_sq / nx),
        "relative_volume_residual": mass_err,
    }


def _read_lisflood_center_row(path: Path, nx: int, ny: int) -> list[float]:
    with path.open("r", encoding="utf-8") as f:
        for _ in range(6):
            f.readline()
        rows = [line.split() for line in f if line.strip()]
    if len(rows) != ny or len(rows[ny // 2]) != nx:
        raise RuntimeError(f"Unexpected LISFLOOD raster dimensions in {path}")
    return [float(v) for v in rows[ny // 2]]


def run_lisflood_comparison(
    lisflood_bin: Path | None,
    build_dir: Path,
    gpu_backends: list[Backend],
    metallib: Path | None,
    scratch_dir: Path,
    quick: bool = False,
) -> list[dict[str, Any]]:
    if lisflood_bin is None or not lisflood_bin.is_file():
        print("[Axis 6a: LISFLOOD-FP] No LISFLOOD binary supplied; skipping.", flush=True)
        return []

    venant_ritter = build_dir / "venant_ritter"
    if not venant_ritter.is_file():
        print(f"[Axis 6a: LISFLOOD-FP] Missing {venant_ritter}; skipping.", flush=True)
        return []

    primary_gpu = "cuda" if "cuda" in gpu_backends else ("metal" if "metal" in gpu_backends else None)
    nx_list = [800, 3200, 12800] if quick else [800, 3200, 12800, 51200]
    ny = 4
    dx = 0.625
    sim_time = 15.0
    dt = 1.0 / 32.0
    repeats = 3
    hw_threads = _allocated_cpus()

    rows: list[dict[str, Any]] = []
    for nx in nx_list:
        fix_dir = scratch_dir / f"ritter_nx{nx}"
        fix_dir.mkdir(parents=True, exist_ok=True)
        header = f"ncols {nx}\nnrows {ny}\nxllcorner 0\nyllcorner 0\ncellsize {dx}\nNODATA_value -9999\n"
        (fix_dir / "bed.asc").write_text(header + ("0 " * nx + "\n") * ny, encoding="utf-8")
        (fix_dir / "start.asc").write_text(
            header + ("1 " * (nx // 2) + "0 " * (nx // 2) + "\n") * ny,
            encoding="utf-8",
        )
        for solver_tag in ("fv1", "fv2"):
            (fix_dir / f"ritter_{solver_tag}.par").write_text(
                f"resroot r\nDEMfile bed.asc\nstartfile start.asc\n{solver_tag}\n"
                f"fpfric 0.0\nsim_time {sim_time}\ninitial_tstep {dt}\nadaptoff\n"
                f"massint {sim_time}\nsaveint {sim_time}\nqoutput\noutput_precision 9\n",
                encoding="utf-8",
            )

        # 1. LISFLOOD-FP 8.3 GPU FV1 (and FV2 on CUDA)
        if primary_gpu is not None:
            gpu_flag = "-cuda" if primary_gpu == "cuda" else "-metal"
            lf_solvers = ["fv1", "fv2"] if primary_gpu == "cuda" else ["fv1"]
            for lf_s in lf_solvers:
                walls: list[float] = []
                steps = 0
                err_metrics: dict[str, float] = {}
                env_gpu = {**os.environ, "OMP_NUM_THREADS": "1"}
                for rep in range(repeats):
                    out_d = fix_dir / f"lf_gpu_{lf_s}_{rep}"
                    out_d.mkdir(parents=True, exist_ok=True)
                    cmd = [os.fspath(lisflood_bin), gpu_flag, "-v", "-dirroot", os.fspath(out_d), f"ritter_{lf_s}.par"]
                    t0 = time.perf_counter()
                    proc = subprocess.run(
                        cmd,
                        cwd=fix_dir,
                        env=env_gpu,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        text=True,
                        check=False,
                    )
                    w = time.perf_counter() - t0
                    if proc.returncode != 0 or "Finished." not in proc.stdout:
                        print(f"[Axis 6a] LISFLOOD GPU {lf_s} failed: {proc.stdout[-300:]}", flush=True)
                        walls.clear()
                        break
                    walls.append(w)
                    if rep == 0:
                        mass_parts = (out_d / "r.mass").read_text(encoding="utf-8").splitlines()[-1].split()
                        steps = int(mass_parts[3])
                        wd_files = sorted(out_d.glob("r-*.wd"))
                        qx_files = sorted(out_d.glob("r-*.Qx"))
                        if wd_files and qx_files:
                            h_row = _read_lisflood_center_row(wd_files[-1], nx, ny)
                            q_row = _read_lisflood_center_row(qx_files[-1], nx, ny)
                            err_metrics = _analytic_ritter_check(h_row, q_row, nx, dx, sim_time)
                if walls:
                    med_w = statistics.median(walls)
                    rows.append(
                        {
                            "nx": nx,
                            "ny_lisflood": ny,
                            "sim_time_s": sim_time,
                            "solver": f"lisflood_8.3_{primary_gpu}_{lf_s}",
                            "steps": steps,
                            "wall_s": med_w,
                            "solver_s": med_w,
                            "gpu_s": 0.0,
                            **err_metrics,
                        }
                    )
                    print(f"[Axis 6a: LISFLOOD] NX={nx:5d} lisflood_{primary_gpu}_{lf_s} wall={med_w:.4f}s", flush=True)

        # 2. LISFLOOD-FP 8.3 OpenMP CPU FV1
        if nx <= 12800:
            walls_omp: list[float] = []
            steps_omp = 0
            err_omp: dict[str, float] = {}
            omp_threads = min(hw_threads, max(1, nx // 400))
            env_omp = {**os.environ, "OMP_NUM_THREADS": str(omp_threads)}
            for rep in range(repeats):
                out_d = fix_dir / f"lf_omp_{rep}"
                out_d.mkdir(parents=True, exist_ok=True)
                cmd = [os.fspath(lisflood_bin), "-v", "-dirroot", os.fspath(out_d), "ritter_fv1.par"]
                t0 = time.perf_counter()
                proc = subprocess.run(
                    cmd,
                    cwd=fix_dir,
                    env=env_omp,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    check=True,
                )
                walls_omp.append(time.perf_counter() - t0)
                if rep == 0 and "Finished." in proc.stdout:
                    mass_parts = (out_d / "r.mass").read_text(encoding="utf-8").splitlines()[-1].split()
                    steps_omp = int(mass_parts[3])
                    h_row = _read_lisflood_center_row(sorted(out_d.glob("r-*.wd"))[-1], nx, ny)
                    q_row = _read_lisflood_center_row(sorted(out_d.glob("r-*.Qx"))[-1], nx, ny)
                    err_omp = _analytic_ritter_check(h_row, q_row, nx, dx, sim_time)
            med_omp = statistics.median(walls_omp)
            rows.append(
                {
                    "nx": nx,
                    "ny_lisflood": ny,
                    "sim_time_s": sim_time,
                    "solver": "lisflood_8.3_openmp_fv1",
                    "steps": steps_omp,
                    "wall_s": med_omp,
                    "solver_s": med_omp,
                    "gpu_s": 0.0,
                    **err_omp,
                }
            )
            print(f"[Axis 6a: LISFLOOD] NX={nx:5d} lisflood_openmp_fv1 wall={med_omp:.4f}s", flush=True)

        # 3. venant 1D (GPU 1st & 2nd order + CPU 1st order)
        hydro_configs: list[tuple[str, str, str]] = [("hydro_cpu_first", "cpu", "first")]
        if primary_gpu is not None:
            hydro_configs.append((f"hydro_{primary_gpu}_first", primary_gpu, "first"))
            hydro_configs.append((f"hydro_{primary_gpu}_second", primary_gpu, "second"))

        for h_tag, h_backend, h_scheme in hydro_configs:
            walls_h: list[float] = []
            solvers_h: list[float] = []
            gpus_h: list[float] = []
            steps_h = 0
            err_h: dict[str, float] = {}
            for rep in range(repeats):
                prof = fix_dir / f"{h_tag}_{rep}.csv"
                cmd = [
                    os.fspath(venant_ritter),
                    "--output",
                    os.fspath(prof),
                    "--nx",
                    str(nx),
                    "--dx",
                    str(dx),
                    "--sim-time",
                    str(sim_time),
                    "--dt",
                    str(dt),
                    "--backend",
                    h_backend,
                    "--scheme",
                    h_scheme,
                ]
                if metallib is not None:
                    cmd.extend(["--metallib", os.fspath(metallib)])
                if h_scheme == "second":
                    # 2nd-order uses CFL <= 0.40, so enable adaptive stepping to sim_time
                    cmd.append("--adaptive")
                t0 = time.perf_counter()
                proc = subprocess.run(
                    cmd,
                    cwd=fix_dir,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    check=True,
                )
                walls_h.append(time.perf_counter() - t0)
                m_re = re.search(r"solver_seconds=(\S+)\s+gpu_seconds=(\S+)\s+steps=(\d+)", proc.stdout)
                if m_re is None:
                    raise RuntimeError(f"Could not parse venant_ritter output: {proc.stdout}")
                solvers_h.append(float(m_re.group(1)))
                gpus_h.append(float(m_re.group(2)))
                steps_h = int(m_re.group(3))
                if rep == 0:
                    with prof.open("r", encoding="utf-8") as f:
                        reader = list(csv.DictReader(f))
                    h_row = [float(r["depth_m"]) for r in reader]
                    q_row = [float(r["unit_discharge_m2_s"]) for r in reader]
                    err_h = _analytic_ritter_check(h_row, q_row, nx, dx, sim_time)
            med_wh = statistics.median(walls_h)
            med_sh = statistics.median(solvers_h)
            med_gh = statistics.median(gpus_h)
            rows.append(
                {
                    "nx": nx,
                    "ny_lisflood": 1,
                    "sim_time_s": sim_time,
                    "solver": h_tag,
                    "steps": steps_h,
                    "wall_s": med_wh,
                    "solver_s": med_sh,
                    "gpu_s": med_gh,
                    **err_h,
                }
            )
            print(
                f"[Axis 6a: venant]    NX={nx:5d} {h_tag:20s} proc_wall={med_wh:.4f}s solver={med_sh:.5f}s",
                flush=True,
            )
    return rows


def _build_sprnt_matched_network(refinement_factor: int) -> venant.Network:
    """Build the exact 3-reach Y-junction confluence case matching `bench-results/external/sprnt/fv_case.cpp`."""
    length = 2000.0
    initial_depth = 2.0
    tail_stage = 10.0
    manning = 0.03
    velocity = 0.3
    dx = 50.0 / refinement_factor
    cells_per_reach = round(length / dx)

    def _slope(b: float, m: float) -> float:
        a = initial_depth * (b + m * initial_depth)
        rad = a / (b + 2.0 * initial_depth * math.hypot(1.0, m))
        return (manning * velocity / (rad ** (2.0 / 3.0))) ** 2

    outlet_bed = tail_stage - initial_depth
    junc_bed = outlet_bed + length * _slope(50.0, 1.0)
    net = venant.Network()
    inlet_q = 0.0
    names = ("trib_1", "trib_2", "main")
    for r_idx, r_name in enumerate(names):
        scale = 1.0 if r_idx < 2 else 2.0
        width = scale * 25.0
        side = scale * 0.5
        end_bed = junc_bed if r_idx < 2 else outlet_bed
        s = _slope(width, side)
        x = (np.arange(cells_per_reach, dtype=np.float64) + 0.5) * dx
        beds = end_bed + s * (length - x)
        a0 = initial_depth * (width + side * initial_depth)
        q0 = a0 * velocity
        if r_idx == 0:
            inlet_q = q0
        net.add_reach(
            r_name,
            dx=dx,
            bed=beds,
            width=width,
            side_slope=side,
            manning=manning,
            initial_stage=beds + initial_depth,
            initial_discharge=q0,
        )
    net.add_junction("trib_1", "right", "trib_2", "right", "main", "left")
    net.add_pulse_boundary(
        "trib_1", "left", "discharge", base=inlet_q, amplitude=0.5 * inlet_q, start=1600.0, duration=1600.0
    )
    net.add_pulse_boundary(
        "trib_2", "left", "discharge", base=inlet_q, amplitude=0.2 * inlet_q, start=1750.0, duration=1550.0
    )
    net.add_pulse_boundary("main", "right", "stage", base=tail_stage, amplitude=0.7, start=300.0, duration=1400.0)
    net.add_gauge("g_t1", "trib_1", 975.0)
    net.add_gauge("g_t2", "trib_2", 975.0)
    net.add_gauge("g_main_mid", "main", 975.0)
    net.add_gauge("g_main_out", "main", 1975.0)
    return net


def run_sprnt_comparison(
    gpu_backends: list[Backend],
    metallib: Path | None,
) -> list[dict[str, Any]]:
    primary_gpu: Backend | None = "cuda" if "cuda" in gpu_backends else ("metal" if "metal" in gpu_backends else None)
    # Verified SPRNT 1.3.7 internal unsteady solve timings from bench-results/external/sprnt/evidence/sprnt_*x.log
    sprnt_verified_m3max = {1: 0.055, 3: 0.389, 9: 2.861}
    rows: list[dict[str, Any]] = []

    for factor in (1, 3, 9, 27):
        net = _build_sprnt_matched_network(factor)
        cells = 120 * factor
        # 1. Single run
        single_targets: list[tuple[str, Backend, int]] = [
            ("hydro_cpu_1t", "cpu", 1),
            ("hydro_cpu_mt", "cpu", 0),
        ]
        if primary_gpu is not None:
            single_targets.append((f"hydro_{primary_gpu}", primary_gpu, 0))
        for b_label, b_arg, threads in single_targets:
            net.solve(
                duration=3600.0,
                sample_interval=60.0,
                backend=b_arg,
                scheme="second",
                cpu_threads=threads,
                metallib=metallib,
            )
            walls = []
            steps = 0
            for _ in range(5):
                t0 = time.perf_counter()
                r = net.solve(
                    duration=3600.0,
                    sample_interval=60.0,
                    backend=b_arg,
                    scheme="second",
                    cpu_threads=threads,
                    metallib=metallib,
                )
                walls.append(time.perf_counter() - t0)
                steps = int(r.steps)
            rows.append(
                {
                    "refinement": factor,
                    "cells": cells,
                    "members": 1,
                    "solver": b_label,
                    "steps": steps,
                    "wall_s": statistics.median(walls),
                }
            )

        # 2. 64-member parameter ensemble
        params64 = {"manning_scale": np.linspace(0.85, 1.15, 64).tolist()}
        ens_targets: list[tuple[str, Backend]] = [("hydro_cpu_mt_ens64", "cpu")]
        if primary_gpu is not None:
            ens_targets.append((f"hydro_{primary_gpu}_ens64", primary_gpu))
        for e_label, b_arg in ens_targets:
            venant.sweep_ensemble(
                net,
                params64,
                duration=3600.0,
                sample_interval=60.0,
                backend=b_arg,
                scheme="second",
                metallib=metallib,
            )
            walls = []
            steps = 0
            for _ in range(3):
                t0 = time.perf_counter()
                e = venant.sweep_ensemble(
                    net,
                    params64,
                    duration=3600.0,
                    sample_interval=60.0,
                    backend=b_arg,
                    scheme="second",
                    metallib=metallib,
                )
                walls.append(time.perf_counter() - t0)
                steps = int(e.steps)
            rows.append(
                {
                    "refinement": factor,
                    "cells": cells,
                    "members": 64,
                    "solver": e_label,
                    "steps": steps,
                    "wall_s": statistics.median(walls),
                }
            )

        if factor in sprnt_verified_m3max:
            t_sprnt = sprnt_verified_m3max[factor]
            rows.append(
                {
                    "refinement": factor,
                    "cells": cells,
                    "members": 1,
                    "solver": "sprnt_1.3.7_umfpack_1t",
                    "steps": 300 * factor,
                    "wall_s": t_sprnt,
                }
            )
            rows.append(
                {
                    "refinement": factor,
                    "cells": cells,
                    "members": 64,
                    "solver": "sprnt_1.3.7_umfpack_seq64",
                    "steps": 300 * factor,
                    "wall_s": 64.0 * t_sprnt,
                }
            )
        print(f"[Axis 6b: SPRNT-matched] factor={factor:2d}x (N={cells:4d}) done", flush=True)

    return rows


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    fieldnames = list(dict.fromkeys(k for r in rows for k in r.keys()))
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run multi-axis venant benchmark suite.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for JSON/CSV receipts.")
    parser.add_argument("--build-dir", type=Path, default=REPO_ROOT / "build", help="CMake build directory.")
    parser.add_argument("--metallib", type=Path, default=None, help="Optional explicit venant.metallib path.")
    parser.add_argument(
        "--sacramento-bundle",
        type=Path,
        default=REPO_ROOT / "bench-results" / "sacramento_delta" / "bundle",
    )
    parser.add_argument(
        "--mississippi-bundle",
        type=Path,
        default=REPO_ROOT / "bench-results" / "mississippi_900km" / "calibrated" / "baseline_bundle",
    )
    parser.add_argument("--lisflood", type=Path, default=None, help="Optional LISFLOOD-FP 8.3 binary.")
    parser.add_argument("--tag", type=str, default="", help="Platform tag (e.g. m3_max, river_l40s).")
    parser.add_argument("--quick", action="store_true", help="Run reduced grid subset for smoke testing.")
    args = parser.parse_args()

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    build_dir = args.build_dir.resolve()

    lib_candidates = ("libvenant_c.dylib", "libvenant_c.so", "venant_c.dll")
    for cand in lib_candidates:
        if (build_dir / cand).is_file():
            os.environ["VENANT_LIB"] = os.fspath(build_dir / cand)
            break

    metallib = args.metallib.resolve() if args.metallib else (build_dir / "venant.metallib")
    if not metallib.is_file():
        metallib = None

    meta = _host_metadata()
    meta["tag"] = args.tag or f"{meta['system'].lower()}_{meta['machine'].lower()}"
    gpu_backends = _detect_gpu_backends(metallib)
    meta["gpu_backends"] = gpu_backends
    print(f"=== venant multi-axis benchmark suite ({meta['tag']}) ===", flush=True)
    print(f"CPU: {meta['cpu_brand']} ({meta['logical_cpus']} logical CPUs) | GPUs: {gpu_backends}", flush=True)

    t_suite0 = time.perf_counter()
    stream_info = run_stream_probe(build_dir)
    mesh_rows = run_mesh_scaling(gpu_backends, stream_info, metallib, quick=args.quick)
    ensemble_rows = run_ensemble_scaling(
        {
            "sacramento_520": (args.sacramento_bundle.resolve(), 21600.0),
            "mississippi_923": (args.mississippi_bundle.resolve(), 86400.0),
        },
        gpu_backends,
        metallib,
        quick=args.quick,
    )
    ablation_info = run_ablation_and_batch(args.sacramento_bundle.resolve(), gpu_backends, metallib)
    precision_rows = run_precision_drift(gpu_backends, metallib, quick=args.quick)
    lisflood_rows = run_lisflood_comparison(
        args.lisflood.resolve() if args.lisflood else None,
        build_dir,
        gpu_backends,
        metallib,
        out_dir / "_scratch_lisflood",
        quick=args.quick,
    )
    sprnt_rows = run_sprnt_comparison(gpu_backends, metallib)
    meta["suite_wall_seconds"] = time.perf_counter() - t_suite0

    payload = {
        "metadata": meta,
        "stream_triad": stream_info,
        "mesh_scaling": mesh_rows,
        "ensemble_scaling": ensemble_rows,
        "ablation_and_batch": ablation_info,
        "precision_drift": precision_rows,
        "lisflood_comparison": lisflood_rows,
        "sprnt_comparison": sprnt_rows,
    }
    (out_dir / "suite_results.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    _write_csv(out_dir / "mesh_scaling.csv", mesh_rows)
    _write_csv(out_dir / "ensemble_scaling.csv", ensemble_rows)
    _write_csv(out_dir / "batch_sweep.csv", ablation_info.get("batch_sweep", []))
    _write_csv(out_dir / "cuda_ablation_ladder.csv", ablation_info.get("cuda_ablation_ladder", []))
    _write_csv(out_dir / "precision_drift.csv", precision_rows)
    _write_csv(out_dir / "lisflood_comparison.csv", lisflood_rows)
    _write_csv(out_dir / "sprnt_comparison.csv", sprnt_rows)

    # Clean up temporary LISFLOOD ASCII rasters so output bundle stays compact
    scratch_lf = out_dir / "_scratch_lisflood"
    if scratch_lf.is_dir():
        import shutil

        shutil.rmtree(scratch_lf, ignore_errors=True)

    print(
        f"=== Suite completed in {meta['suite_wall_seconds']:.1f} s -> {out_dir / 'suite_results.json'} ===",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
