"""Comprehensive River L40S + 32-core EPYC benchmark suite addressing adversarial review critiques.

Measures (with multi-repeat medians & interquartile ranges, ZERO extrapolations):
  1. Extended dendritic scaling up to N = 8,388,608 cells (537 MB > 96 MB L2) across cuda (FP32+Kahan),
     cuda-fp64, cpu (32T FP64), and cpu-fp32 (32T FP32) with pure per-batch GPU kernel event timers.
  2. Real-river ensemble scaling (M = 1..256) on Sacramento (520 cells) and 923-km Lower Miss (923 cells),
     recording hardware GPU kernel effective bandwidth (GB/s) at every M plus an independent-dt 32-process
     embarrassingly parallel CPU ensemble baseline.
  3. Native SPRNT 1.3.7 on 32-thread EPYC: single-run scaling (N = 120..3240), measured 32-process parallel
     and sequential 64-member ensembles, and an implicit-dt (1.33..60 s) accuracy-vs-runtime Pareto sweep
     against an 81x (9,720-cell) FP64 reference hydrograph.
  4. Native LISFLOOD-FP 8.3 CUDA FV1 (-cuda) and 32T OpenMP FV1 on L40S vs venant CUDA/CPU (both full CLI
     wall time and internal solver loop time).
  5. Real-river 16-day field precision & runtime on L40S: cuda (FP32+Kahan) vs cuda-fp64 on the 64-reach
     tidal Sacramento Delta and 154-reach Willamette Basin flood.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import gzip
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import tempfile
import time
from typing import Any

import numpy as np

import venant
from venant._core import Backend, solve

from benchmarks.scaling.run_suite import (
    BYTES_PER_CELL_STEP,
    _allocated_cpus,
    _analytic_ritter_check,
    _build_sprnt_matched_network,
    _read_lisflood_center_row,
    build_dendritic_case,
)


def _med_iqr(vals: list[float]) -> tuple[float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    q75, q25 = np.percentile(arr, [75, 25])
    return float(np.median(arr)), float(q75 - q25)


def run_extended_scaling(cpu_threads: int) -> list[dict[str, Any]]:
    sizes = [
        256,
        512,
        1024,
        2048,
        4096,
        8192,
        16384,
        32768,
        65536,
        131072,
        262144,
        524288,
        1048576,
        2097152,
        4194304,
        8388608,
    ]
    rows: list[dict[str, Any]] = []
    for scheme in ("first", "second"):
        scheme_arg: venant._core.Scheme = "first" if scheme == "first" else "second"
        for target_n in sizes:
            # Ensure >= 200 adaptive steps across all mesh sizes up to 8.39M cells
            if target_n <= 16384:
                duration = 14400.0
            elif target_n <= 131072:
                duration = 5400.0
            else:
                duration = 3600.0
            case = build_dendritic_case(target_n, duration=duration, seed=1)
            actual_n = len(case.cells)
            sample_dt = duration

            backends: list[tuple[str, Backend, int]] = [("cuda", "cuda", 0), ("cuda-fp64", "cuda-fp64", 0)]
            if actual_n <= 65536:
                backends.append(("cpu_1t", "cpu", 1))
            if actual_n <= 2_100_000:
                backends.extend([("cpu", "cpu", cpu_threads), ("cpu-fp32", "cpu-fp32", cpu_threads)])

            for b_label, b_arg, n_thr in backends:
                repeats = 7 if actual_n <= 1_100_000 else 5
                # Warmup
                solve(
                    case,
                    duration=duration,
                    sample_interval=sample_dt,
                    backend=b_arg,
                    scheme=scheme_arg,
                    cpu_threads=n_thr,
                )
                walls: list[float] = []
                gpus: list[float] = []
                steps = 0
                for _ in range(repeats):
                    t0 = time.perf_counter()
                    res = solve(
                        case,
                        duration=duration,
                        sample_interval=sample_dt,
                        backend=b_arg,
                        scheme=scheme_arg,
                        cpu_threads=n_thr,
                    )
                    walls.append(time.perf_counter() - t0)
                    gpus.append(float(res.gpu_seconds) if res.gpu_seconds > 0.0 else walls[-1])
                    steps = int(res.steps)

                med_w, iqr_w = _med_iqr(walls)
                med_g, iqr_g = _med_iqr(gpus)
                b_step = BYTES_PER_CELL_STEP[(scheme, b_label)]
                updates = float(actual_n) * float(steps)
                bw_samples = [(updates * b_step / max(g, 1e-9)) / 1e9 for g in gpus]
                med_bw, iqr_bw = _med_iqr(bw_samples)
                rows.append(
                    {
                        "scheme": scheme,
                        "cells": actual_n,
                        "backend": b_label,
                        "repeats": repeats,
                        "steps": steps,
                        "wall_median_s": med_w,
                        "wall_iqr_s": iqr_w,
                        "gpu_kernel_median_s": med_g,
                        "gpu_kernel_iqr_s": iqr_g,
                        "gcups_wall_median": (updates / med_w) / 1e9,
                        "gcups_kernel_median": (updates / med_g) / 1e9,
                        "eff_bw_gb_s_median": med_bw,
                        "eff_bw_gb_s_iqr": iqr_bw,
                    }
                )
                print(
                    f"[Scaling] {scheme:6s} N={actual_n:7d} {b_label:9s} steps={steps:4d} "
                    f"wall={med_w:.4f}s (IQR {iqr_w:.4f}) kern_bw={med_bw:.1f} GB/s",
                    flush=True,
                )
    return rows


def _indep_cpu_worker(args: tuple[str, float, float, float]) -> int:
    bundle_str, n_scale, duration_s, sample_dt = args
    net = venant.Network.load(Path(bundle_str))
    ens = venant.sweep_ensemble(
        net,
        {"manning_scale": [n_scale]},
        duration=duration_s,
        sample_interval=sample_dt,
        backend="cpu",
        scheme="second",
        cpu_threads=1,
    )
    return int(ens.steps)


def run_ensemble_bandwidth_and_indep_cpu(
    sac_bundle: Path,
    miss_bundle: Path,
    cpu_threads: int,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    cases = [
        ("sacramento_520", sac_bundle, 21600.0, 900.0),
        ("mississippi_923km", miss_bundle, 86400.0, 3600.0),
    ]
    for tag, b_path, dur_s, samp_s in cases:
        net = venant.Network.load(b_path)
        c_cells = len(net.to_case().cells)
        for m in (1, 4, 16, 64, 128, 256):
            scales = np.linspace(0.85, 1.15, m).tolist()
            params = {"manning_scale": scales}
            for b_label, b_arg in (("cuda", "cuda"), ("cuda-fp64", "cuda-fp64"), ("cpu_packed", "cpu")):
                b_cast: Backend = "cuda" if b_arg == "cuda" else ("cuda-fp64" if b_arg == "cuda-fp64" else "cpu")
                venant.sweep_ensemble(
                    net,
                    params,
                    duration=dur_s,
                    sample_interval=samp_s,
                    backend=b_cast,
                    scheme="second",
                    cpu_threads=cpu_threads if b_cast == "cpu" else 0,
                )
                repeats = 5 if m <= 128 else 4
                walls: list[float] = []
                gpus: list[float] = []
                steps = 0
                for _ in range(repeats):
                    t0 = time.perf_counter()
                    ens = venant.sweep_ensemble(
                        net,
                        params,
                        duration=dur_s,
                        sample_interval=samp_s,
                        backend=b_cast,
                        scheme="second",
                        cpu_threads=cpu_threads if b_cast == "cpu" else 0,
                    )
                    walls.append(time.perf_counter() - t0)
                    gpus.append(float(ens.gpu_seconds) if ens.gpu_seconds > 0.0 else walls[-1])
                    steps = int(ens.steps)
                med_w, iqr_w = _med_iqr(walls)
                med_g, iqr_g = _med_iqr(gpus)
                b_key = "cpu" if b_label == "cpu_packed" else b_label
                b_step = BYTES_PER_CELL_STEP[("second", b_key)]
                updates = float(m * c_cells) * float(steps)
                bw_samples = [(updates * b_step / max(g, 1e-9)) / 1e9 for g in gpus]
                med_bw, iqr_bw = _med_iqr(bw_samples)
                rows.append(
                    {
                        "case": tag,
                        "cells_per_member": c_cells,
                        "members": m,
                        "total_cells": m * c_cells,
                        "mode": b_label,
                        "steps": steps,
                        "wall_median_s": med_w,
                        "wall_iqr_s": iqr_w,
                        "ms_per_member_median": 1000.0 * med_w / m,
                        "runs_per_s_median": m / med_w,
                        "gpu_kernel_median_s": med_g,
                        "gpu_kernel_iqr_s": iqr_g,
                        "gcups_kernel_median": (updates / med_g) / 1e9,
                        "eff_bw_gb_s_median": med_bw,
                        "eff_bw_gb_s_iqr": iqr_bw,
                    }
                )

            # Independent-dt multi-process CPU pool across allocated EPYC cores (C6 / S7)
            tasks = [(str(b_path), float(sc), dur_s, samp_s) for sc in scales]
            p_walls: list[float] = []
            med_indiv_steps = 0
            with ProcessPoolExecutor(max_workers=min(cpu_threads, m)) as pool:
                list(pool.map(_indep_cpu_worker, tasks[: min(4, m)]))  # warmup workers
                for _ in range(3):
                    t0 = time.perf_counter()
                    step_list = list(pool.map(_indep_cpu_worker, tasks))
                    p_walls.append(time.perf_counter() - t0)
                    med_indiv_steps = int(statistics.median(step_list))
            med_pw, iqr_pw = _med_iqr(p_walls)
            rows.append(
                {
                    "case": tag,
                    "cells_per_member": c_cells,
                    "members": m,
                    "total_cells": m * c_cells,
                    "mode": f"cpu_indep_{cpu_threads}p",
                    "steps": med_indiv_steps,
                    "wall_median_s": med_pw,
                    "wall_iqr_s": iqr_pw,
                    "ms_per_member_median": 1000.0 * med_pw / m,
                    "runs_per_s_median": m / med_pw,
                    "gpu_kernel_median_s": med_pw,
                    "gpu_kernel_iqr_s": iqr_pw,
                    "gcups_kernel_median": (float(m * c_cells * med_indiv_steps) / med_pw) / 1e9,
                    "eff_bw_gb_s_median": 0.0,
                    "eff_bw_gb_s_iqr": 0.0,
                }
            )
            print(
                f"[Ensemble] {tag:17s} M={m:3d} cuda={rows[-4]['wall_median_s']:.4f}s "
                f"({rows[-4]['eff_bw_gb_s_median']:.1f} GB/s) indep_cpu={med_pw:.4f}s",
                flush=True,
            )
    return rows


def _write_sprnt_spt(path: Path, dx: float, dt_s: float, roughness: float = 0.03) -> None:
    length = 2000.0
    depth = 2.0
    stage = 10.0
    duration = 3600.0
    base_v = 0.3

    def _shape(x: float) -> float:
        return (4.0 * x * (1.0 - x)) ** 2 if 0.0 < x < 1.0 else 0.0

    def _geom(scale: float, n_ref: float = 0.03) -> tuple[float, float, float, float]:
        w, side = 25.0 * scale, 0.5 * scale
        area = depth * (w + side * depth)
        rad = area / (w + 2.0 * depth * math.hypot(1.0, side))
        # Keep bed geometry fixed at baseline n_ref=0.03 so Manning sweeps perturb n cleanly!
        slope = (n_ref * base_v / (rad ** (2.0 / 3.0))) ** 2
        return w, side, slope, area * base_v

    lines: list[str] = [
        f"def options metric=1 stoptime=3600 stoptimeunit=second timestep={dt_s:.15g} timestepunit=second end",
        "def options prtinterval=1 prtintervalunit=minute prtq=1 prtsurfelev=1 prtfr=1 end",
    ]
    main_g = _geom(2.0)
    junc_bed = stage - depth + length * main_g[2]
    center_count = round(length / dx)
    positions = [0.0] + [(i + 0.5) * dx for i in range(center_count)] + [length]
    for reach, scale in enumerate((1.0, 1.0, 2.0)):
        w, side, slope, _ = _geom(scale)
        end_bed = junc_bed if scale == 1.0 else stage - depth
        for i, x in enumerate(positions):
            bed = end_bed + slope * (length - x)
            lines.append(f"def node id=r{reach}n{i} sR={slope:.15g} n={roughness:.15g} zR={bed:.15g} hR=0")
            lines.append(f" def trapezoidal bottomwidth={w:.15g} slope={side:.15g} end\nend")
            if i > 0:
                lines.append(
                    f"def segment up=r{reach}n{i - 1} down=r{reach}n{i} length={x - positions[i - 1]:.15g} end"
                )
    last = len(positions) - 1
    lines.append(f"def junction up1=r0n{last} up2=r1n{last} down=r2n0 coeff1=0.5 coeff2=0.5 end")

    def _add_series(kind: str, node: str, base: float, amp: float, start: float, dur: float) -> None:
        suf = " type=depth" if kind == "boundarycondition" else ""
        lines.append(f"def {kind} location={node}{suf}")
        lines.append(" def timeseries timeunit=second")
        times = sorted({0.0, duration} | {start + i * dur / 128.0 for i in range(129)})
        for tv in times:
            lines.append(f"  t={tv:.10g} v={base + amp * _shape((tv - start) / dur):.15g}")
        lines.append(" end\nend")

    up_q = _geom(1.0)[3]
    _add_series("qsource", "r0n0", up_q, 0.5 * up_q, 1600.0, 1600.0)
    _add_series("qsource", "r1n0", up_q, 0.2 * up_q, 1750.0, 1550.0)
    _add_series("boundarycondition", f"r2n{last}", depth, 0.7, 300.0, 1400.0)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _run_one_sprnt_job(args: tuple[str, str, str, float, float, float, bool]) -> dict[str, Any]:
    sprnt_bin, lib_dir, work_dir_str, dx, dt_s, roughness, write_output = args
    wdir = Path(work_dir_str)
    wdir.mkdir(parents=True, exist_ok=True)
    spt_path = wdir / "case.spt"
    _write_sprnt_spt(spt_path, dx, dt_s, roughness)
    if not write_output:
        # Replace prtinterval=1 with prtinterval=60 to minimize gzip output I/O in pure timing runs
        txt = spt_path.read_text(encoding="utf-8").replace("prtinterval=1 ", "prtinterval=60 ")
        spt_path.write_text(txt, encoding="utf-8")
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"{lib_dir}:{env.get('LD_LIBRARY_PATH', '')}"
    env["OMP_NUM_THREADS"] = "1"
    t0 = time.perf_counter()
    proc = subprocess.run(
        [sprnt_bin, str(spt_path)],
        cwd=wdir,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    wall_s = time.perf_counter() - t0
    m_sim = re.search(r"Simulation.*?took\s+([0-9.eE+-]+)\s*seconds", proc.stdout)
    sim_s = float(m_sim.group(1)) if m_sim else wall_s
    m_newt = re.search(r"Total Newton iterations\s*[:=]?\s*(\d+)", proc.stdout, flags=re.IGNORECASE)
    if not m_newt:
        m_newt = re.search(r"(\d+)\s+Newton\s+iterations", proc.stdout, flags=re.IGNORECASE)
    newton_iters = int(m_newt.group(1)) if m_newt else -1
    return {
        "wall_s": wall_s,
        "internal_sim_s": sim_s,
        "newton_iters": newton_iters,
        "output_gz": str(wdir / "case.spt.output.dat.gz"),
        "output_dat": str(wdir / "case.spt.output.dat"),
    }


def _indep_hydro_y_worker(args: tuple[int, float]) -> float:
    factor, n_scale = args
    net = _build_sprnt_matched_network(factor)
    t0 = time.perf_counter()
    venant.sweep_ensemble(
        net,
        {"manning_scale": [n_scale]},
        duration=3600.0,
        sample_interval=60.0,
        backend="cpu",
        scheme="second",
        cpu_threads=1,
    )
    return time.perf_counter() - t0


def run_sprnt_native_and_pareto(
    sprnt_bin: Path,
    sprnt_lib_dir: Path,
    cpu_threads: int,
) -> dict[str, Any]:
    # 1. Fine-grid 81x (N = 9,720 cells) FP64 reference hydrograph at the 4 fixed gauges every minute
    ref_net = _build_sprnt_matched_network(81)
    ref_res = ref_net.solve(
        duration=3600.0, sample_interval=60.0, backend="cpu", scheme="second", cpu_threads=cpu_threads
    )
    ref_df = ref_res.to_dataframe()
    gauge_order = ("g_t1", "g_t2", "g_main_mid", "g_main_out")
    ref_stage = {
        g: ref_df[ref_df["gauge"] == g].sort_values("time_s")["stage_m"].to_numpy(dtype=np.float64) for g in gauge_order
    }
    ref_q = {
        g: ref_df[ref_df["gauge"] == g].sort_values("time_s")["discharge_m3_s"].to_numpy(dtype=np.float64)
        for g in gauge_order
    }

    scaling_rows: list[dict[str, Any]] = []
    pareto_rows: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="sprnt_bench_") as tmp_root:
        tmp_p = Path(tmp_root)

        # Single-run and 64-member ensemble scaling across N = 120, 360, 1080, 3240 (1x, 3x, 9x, 27x)
        for factor in (1, 3, 9, 27):
            dx = 50.0 / factor
            cells = 120 * factor
            dt_courant = 0.24 * dx  # baseline Courant-matched dt
            net = _build_sprnt_matched_network(factor)

            # venant single-run & 64-ens (cuda, cpu_packed, cpu_indep_32p)
            for b_label, b_arg, thr in (
                ("hydro_cuda", "cuda", 0),
                ("hydro_cpu_32t", "cpu", cpu_threads),
                ("hydro_cpu_1t", "cpu", 1),
            ):
                b_cast: Backend = "cuda" if b_arg == "cuda" else "cpu"
                net.solve(duration=3600.0, sample_interval=60.0, backend=b_cast, scheme="second", cpu_threads=thr)
                ws: list[float] = []
                steps = 0
                r_last = None
                for _ in range(5):
                    t0 = time.perf_counter()
                    r_last = net.solve(
                        duration=3600.0, sample_interval=60.0, backend=b_cast, scheme="second", cpu_threads=thr
                    )
                    ws.append(time.perf_counter() - t0)
                    steps = int(r_last.steps)
                med_w, iqr_w = _med_iqr(ws)
                assert r_last is not None
                df_h = r_last.to_dataframe()
                st_errs = []
                q_errs = []
                for g in gauge_order:
                    sub = df_h[df_h["gauge"] == g].sort_values("time_s")
                    st_errs.append(sub["stage_m"].to_numpy() - ref_stage[g])
                    q_errs.append(sub["discharge_m3_s"].to_numpy() - ref_q[g])
                st_rmse_mm = float(np.sqrt(np.mean(np.concatenate(st_errs) ** 2)) * 1000.0)
                q_rmse = float(np.sqrt(np.mean(np.concatenate(q_errs) ** 2)))
                scaling_rows.append(
                    {
                        "factor": factor,
                        "cells": cells,
                        "members": 1,
                        "solver": b_label,
                        "dt_s": 3600.0 / max(steps, 1),
                        "steps": steps,
                        "wall_median_s": med_w,
                        "wall_iqr_s": iqr_w,
                        "internal_sim_median_s": float(r_last.gpu_seconds) if r_last.gpu_seconds > 0 else med_w,
                        "stage_rmse_vs_81x_mm": st_rmse_mm,
                        "q_rmse_vs_81x_m3_s": q_rmse,
                    }
                )

            # venant 64-member ensemble
            scales64 = np.linspace(0.85, 1.15, 64).tolist()
            for e_label, b_arg in (("hydro_cuda_ens64", "cuda"), ("hydro_cpu_32t_packed_ens64", "cpu")):
                b_cast = "cuda" if b_arg == "cuda" else "cpu"
                venant.sweep_ensemble(
                    net,
                    {"manning_scale": scales64},
                    duration=3600.0,
                    sample_interval=60.0,
                    backend=b_cast,
                    scheme="second",
                )
                ws = []
                steps = 0
                for _ in range(5):
                    t0 = time.perf_counter()
                    e_res = venant.sweep_ensemble(
                        net,
                        {"manning_scale": scales64},
                        duration=3600.0,
                        sample_interval=60.0,
                        backend=b_cast,
                        scheme="second",
                    )
                    ws.append(time.perf_counter() - t0)
                    steps = int(e_res.steps)
                med_w, iqr_w = _med_iqr(ws)
                scaling_rows.append(
                    {
                        "factor": factor,
                        "cells": cells,
                        "members": 64,
                        "solver": e_label,
                        "dt_s": 3600.0 / max(steps, 1),
                        "steps": steps,
                        "wall_median_s": med_w,
                        "wall_iqr_s": iqr_w,
                        "internal_sim_median_s": med_w,
                        "stage_rmse_vs_81x_mm": None,
                        "q_rmse_vs_81x_m3_s": None,
                    }
                )

            # venant 64-member independent 32-process CPU pool
            with ProcessPoolExecutor(max_workers=cpu_threads) as pool:
                list(pool.map(_indep_hydro_y_worker, [(factor, 1.0)] * min(4, cpu_threads)))
                p_ws = []
                for _ in range(3):
                    t0 = time.perf_counter()
                    list(pool.map(_indep_hydro_y_worker, [(factor, float(s)) for s in scales64]))
                    p_ws.append(time.perf_counter() - t0)
            med_pw, iqr_pw = _med_iqr(p_ws)
            scaling_rows.append(
                {
                    "factor": factor,
                    "cells": cells,
                    "members": 64,
                    "solver": f"hydro_cpu_{cpu_threads}p_indep_ens64",
                    "dt_s": 0.0,
                    "steps": 0,
                    "wall_median_s": med_pw,
                    "wall_iqr_s": iqr_pw,
                    "internal_sim_median_s": med_pw,
                    "stage_rmse_vs_81x_mm": None,
                    "q_rmse_vs_81x_m3_s": None,
                }
            )

            # Native SPRNT 1.3.7 single-run & measured 32-process parallel 64-run at both Courant dt and implicit dt=30 s!
            for dt_tag, dt_val in (("courant_dt", dt_courant), ("implicit_dt30s", 30.0)):
                s_walls: list[float] = []
                s_sims: list[float] = []
                for rep in range(5 if factor <= 9 else 3):
                    out = _run_one_sprnt_job(
                        (
                            str(sprnt_bin),
                            str(sprnt_lib_dir),
                            str(tmp_p / f"s1_f{factor}_{dt_tag}_r{rep}"),
                            dx,
                            dt_val,
                            0.03,
                            False,
                        )
                    )
                    s_walls.append(out["wall_s"])
                    s_sims.append(out["internal_sim_s"])
                med_sw, iqr_sw = _med_iqr(s_walls)
                med_ss, _ = _med_iqr(s_sims)
                scaling_rows.append(
                    {
                        "factor": factor,
                        "cells": cells,
                        "members": 1,
                        "solver": f"sprnt_1.3.7_1t_{dt_tag}",
                        "dt_s": dt_val,
                        "steps": int(round(3600.0 / dt_val)),
                        "wall_median_s": med_sw,
                        "wall_iqr_s": iqr_sw,
                        "internal_sim_median_s": med_ss,
                        "stage_rmse_vs_81x_mm": None,
                        "q_rmse_vs_81x_m3_s": None,
                    }
                )

                # Measured 32-process parallel 64-member SPRNT ensemble!
                sprnt_tasks = [
                    (
                        str(sprnt_bin),
                        str(sprnt_lib_dir),
                        str(tmp_p / f"ens64_f{factor}_{dt_tag}_m{mi}"),
                        dx,
                        dt_val,
                        0.03 * float(sc),
                        False,
                    )
                    for mi, sc in enumerate(scales64)
                ]
                par_walls: list[float] = []
                with ProcessPoolExecutor(max_workers=cpu_threads) as pool:
                    for _ in range(3 if factor <= 9 else 2):
                        t0 = time.perf_counter()
                        list(pool.map(_run_one_sprnt_job, sprnt_tasks))
                        par_walls.append(time.perf_counter() - t0)
                med_par, iqr_par = _med_iqr(par_walls)
                scaling_rows.append(
                    {
                        "factor": factor,
                        "cells": cells,
                        "members": 64,
                        "solver": f"sprnt_1.3.7_{cpu_threads}p_par64_{dt_tag}",
                        "dt_s": dt_val,
                        "steps": int(round(3600.0 / dt_val)),
                        "wall_median_s": med_par,
                        "wall_iqr_s": iqr_par,
                        "internal_sim_median_s": med_par,
                        "stage_rmse_vs_81x_mm": None,
                        "q_rmse_vs_81x_m3_s": None,
                    }
                )

                # Also measure actual sequential 64-member loop for factor <= 9 so zero numbers are extrapolated!
                if factor <= 9 and dt_tag == "courant_dt":
                    t0 = time.perf_counter()
                    for tsk in sprnt_tasks:
                        _run_one_sprnt_job(tsk)
                    seq_wall = time.perf_counter() - t0
                    scaling_rows.append(
                        {
                            "factor": factor,
                            "cells": cells,
                            "members": 64,
                            "solver": "sprnt_1.3.7_1t_seq64_measured",
                            "dt_s": dt_val,
                            "steps": int(round(3600.0 / dt_val)),
                            "wall_median_s": seq_wall,
                            "wall_iqr_s": 0.0,
                            "internal_sim_median_s": seq_wall,
                            "stage_rmse_vs_81x_mm": None,
                            "q_rmse_vs_81x_m3_s": None,
                        }
                    )
            print(f"[SPRNT Scaling] factor={factor:2d}x (N={cells:4d}) complete", flush=True)

        # 2. Implicit-dt Accuracy-vs-Wall-Time Pareto Sweep at N = 360 (3x) and N = 1080 (9x)
        gauges_coarse = ((0, 20, "g_t1"), (1, 20, "g_t2"), (2, 20, "g_main_mid"), (2, 40, "g_main_out"))
        scales64 = np.linspace(0.85, 1.15, 64).tolist()
        for factor in (3, 9):
            dx = 50.0 / factor
            cells = 120 * factor
            dt_list = [50.0 / (factor * 4.166666666666667), 4.0, 10.0, 15.0, 30.0, 60.0]
            # Exact divisors of 60 s: 60/45=1.3333333333333333 (for 9x) or 4.0 (for 3x)
            if factor == 9:
                dt_list = [60.0 / 45.0, 4.0, 10.0, 15.0, 30.0, 60.0]
            else:
                dt_list = [4.0, 10.0, 15.0, 30.0, 60.0]

            for dt_val in dt_list:
                acc_out = _run_one_sprnt_job(
                    (
                        str(sprnt_bin),
                        str(sprnt_lib_dir),
                        str(tmp_p / f"pareto_f{factor}_dt{dt_val:.2f}"),
                        dx,
                        dt_val,
                        0.03,
                        True,
                    )
                )
                sprnt_samples: dict[tuple[str, float], tuple[float, float]] = {}
                gz_p = Path(acc_out["output_gz"])
                dat_p = Path(acc_out["output_dat"])
                if gz_p.is_file():
                    with gzip.open(gz_p, "rt", encoding="utf-8") as gz:
                        for ln in gz:
                            if ln.startswith("r"):
                                nd, t_min, q_str, st_str, _ = ln.split()
                                sprnt_samples[nd, float(t_min)] = (float(q_str), float(st_str))
                elif dat_p.is_file():
                    with dat_p.open("r", encoding="utf-8") as dfp:
                        for ln in dfp:
                            if ln.startswith("r"):
                                nd, t_min, q_str, st_str, _ = ln.split()
                                sprnt_samples[nd, float(t_min)] = (float(q_str), float(st_str))
                else:
                    raise FileNotFoundError(f"SPRNT output missing in {gz_p.parent}")

                st_errs = []
                q_errs = []
                for r_idx, c_node, g_name in gauges_coarse:
                    nd_id = f"r{r_idx}n{factor * c_node - (factor - 1) // 2}"
                    s_q = np.array([sprnt_samples[nd_id, float(tm)][0] for tm in range(61)], dtype=np.float64)
                    s_h = np.array([sprnt_samples[nd_id, float(tm)][1] for tm in range(61)], dtype=np.float64)
                    st_errs.append(s_h - ref_stage[g_name])
                    q_errs.append(s_q - ref_q[g_name])

                st_rmse_mm = float(np.sqrt(np.mean(np.concatenate(st_errs) ** 2)) * 1000.0)
                q_rmse = float(np.sqrt(np.mean(np.concatenate(q_errs) ** 2)))

                # Time single-run (no 1-min gzip bloat) & 32-process parallel 64-run
                t_1_list = [
                    _run_one_sprnt_job(
                        (
                            str(sprnt_bin),
                            str(sprnt_lib_dir),
                            str(tmp_p / f"pt1_f{factor}_dt{dt_val:.2f}_r{r}"),
                            dx,
                            dt_val,
                            0.03,
                            False,
                        )
                    )
                    for r in range(3)
                ]
                med_1w, _ = _med_iqr([x["wall_s"] for x in t_1_list])
                med_1sim, _ = _med_iqr([x["internal_sim_s"] for x in t_1_list])

                p_tasks = [
                    (
                        str(sprnt_bin),
                        str(sprnt_lib_dir),
                        str(tmp_p / f"pt64_f{factor}_dt{dt_val:.2f}_m{mi}"),
                        dx,
                        dt_val,
                        0.03 * float(sc),
                        False,
                    )
                    for mi, sc in enumerate(scales64)
                ]
                with ProcessPoolExecutor(max_workers=cpu_threads) as pool:
                    t0 = time.perf_counter()
                    list(pool.map(_run_one_sprnt_job, p_tasks))
                    par64_w = time.perf_counter() - t0

                pareto_rows.append(
                    {
                        "factor": factor,
                        "cells": cells,
                        "solver": "sprnt_1.3.7",
                        "dt_s": dt_val,
                        "steps": int(round(3600.0 / dt_val)),
                        "newton_iters": acc_out["newton_iters"],
                        "single_wall_s": med_1w,
                        "single_internal_sim_s": med_1sim,
                        f"par64_{cpu_threads}p_wall_s": par64_w,
                        "stage_rmse_vs_81x_mm": st_rmse_mm,
                        "q_rmse_vs_81x_m3_s": q_rmse,
                    }
                )
                print(
                    f"[SPRNT Pareto] N={cells:4d} dt={dt_val:5.2f}s RMSE={st_rmse_mm:6.2f}mm "
                    f"1-run={med_1w:.3f}s par64={par64_w:.3f}s",
                    flush=True,
                )

    return {"scaling": scaling_rows, "pareto": pareto_rows}


def run_lisflood_l40s(
    lisflood_bin: Path,
    venant_ritter_bin: Path,
    cpu_threads: int,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    ny = 4
    dx = 0.625
    sim_time = 15.0
    dt = 1.0 / 32.0
    with tempfile.TemporaryDirectory(prefix="lf_l40s_") as tmp_root:
        tmp_p = Path(tmp_root)
        for nx in (800, 3200, 12800, 51200):
            fix_dir = tmp_p / f"ritter_nx{nx}"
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

            lf_modes: list[tuple[str, list[str], str]] = [
                ("lisflood_8.3_cuda_fv1", ["-cuda"], "fv1"),
                ("lisflood_8.3_cuda_fv2", ["-cuda"], "fv2"),
                ("lisflood_8.3_omp32_fv1", [], "fv1"),
            ]
            for mode_tag, extra_flags, lf_s in lf_modes:
                if mode_tag == "lisflood_8.3_omp32_fv1" and nx > 12800:
                    continue
                walls: list[float] = []
                loops: list[float] = []
                steps_lf = 0
                err_metrics: dict[str, float] = {}
                omp_thr = min(cpu_threads, max(1, nx // 400)) if not extra_flags else 1
                env = {**os.environ, "OMP_NUM_THREADS": str(omp_thr)}
                for rep in range(5):
                    out_d = fix_dir / f"{mode_tag}_{rep}"
                    out_d.mkdir(parents=True, exist_ok=True)
                    cmd = [str(lisflood_bin), *extra_flags, "-v", "-dirroot", str(out_d), f"ritter_{lf_s}.par"]
                    t0 = time.perf_counter()
                    proc = subprocess.run(
                        cmd,
                        cwd=fix_dir,
                        env=env,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        text=True,
                        check=False,
                    )
                    w = time.perf_counter() - t0
                    if proc.returncode != 0 or "Finished." not in proc.stdout:
                        print(f"[LISFLOOD L40S] {mode_tag} NX={nx} failed: {proc.stdout[-300:]}", flush=True)
                        walls.clear()
                        break
                    walls.append(w)
                    m_lp = re.search(
                        r"(?:loop|calculation|total computation)\s+time\s*[:=]?\s*([0-9.eE+-]+)",
                        proc.stdout,
                        flags=re.IGNORECASE,
                    )
                    loops.append(float(m_lp.group(1)) if m_lp else w)
                    if rep == 0:
                        mass_parts = (out_d / "r.mass").read_text(encoding="utf-8").splitlines()[-1].split()
                        steps_lf = int(mass_parts[3])
                        wd_files = sorted(out_d.glob("r-*.wd"))
                        qx_files = sorted(out_d.glob("r-*.Qx"))
                        if wd_files and qx_files:
                            h_row = _read_lisflood_center_row(wd_files[-1], nx, ny)
                            q_row = _read_lisflood_center_row(qx_files[-1], nx, ny)
                            err_metrics = _analytic_ritter_check(h_row, q_row, nx, dx, sim_time)
                if not walls:
                    continue
                med_w, iqr_w = _med_iqr(walls)
                med_l, iqr_l = _med_iqr(loops)
                rows.append(
                    {
                        "nx": nx,
                        "ny_lisflood": ny,
                        "solver": mode_tag,
                        "steps": steps_lf,
                        "wall_median_s": med_w,
                        "wall_iqr_s": iqr_w,
                        "solver_loop_median_s": med_l,
                        "solver_loop_iqr_s": iqr_l,
                        **err_metrics,
                    }
                )
                print(f"[LISFLOOD L40S] NX={nx:5d} {mode_tag:24s} wall={med_w:.4f}s loop={med_l:.5f}s", flush=True)

            # venant_ritter on L40S CUDA (1st & 2nd order) and 32T CPU (1st order)
            for h_tag, h_backend, h_scheme in (
                ("hydro_cuda_first", "cuda", "first"),
                ("hydro_cuda_second", "cuda", "second"),
                ("hydro_cpu_first", "cpu", "first"),
            ):
                walls_h: list[float] = []
                solvers_h: list[float] = []
                gpus_h: list[float] = []
                steps_h = 0
                err_h: dict[str, float] = {}
                for rep in range(5):
                    out_csv = fix_dir / f"{h_tag}_{rep}.csv"
                    cmd = [
                        str(venant_ritter_bin),
                        "--output",
                        str(out_csv),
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
                    if h_scheme == "second":
                        cmd.append("--adaptive")
                    t0 = time.perf_counter()
                    proc_h = subprocess.run(
                        cmd, cwd=fix_dir, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=True
                    )
                    walls_h.append(time.perf_counter() - t0)
                    m_re = re.search(r"solver_seconds=(\S+)\s+gpu_seconds=(\S+)\s+steps=(\d+)", proc_h.stdout)
                    if m_re is None:
                        raise RuntimeError(f"Could not parse venant_ritter output: {proc_h.stdout}")
                    solvers_h.append(float(m_re.group(1)))
                    gpus_h.append(float(m_re.group(2)))
                    steps_h = int(m_re.group(3))
                    if rep == 0:
                        with out_csv.open("r", encoding="utf-8") as f:
                            reader = list(csv.DictReader(f))
                        h_row = [float(r["depth_m"]) for r in reader]
                        q_row = [float(r["unit_discharge_m2_s"]) for r in reader]
                        err_h = _analytic_ritter_check(h_row, q_row, nx, dx, sim_time)
                med_wh, iqr_wh = _med_iqr(walls_h)
                med_sh, iqr_sh = _med_iqr(solvers_h)
                med_gh, _ = _med_iqr(gpus_h)
                rows.append(
                    {
                        "nx": nx,
                        "ny_lisflood": 1,
                        "solver": h_tag,
                        "steps": steps_h,
                        "wall_median_s": med_wh,
                        "wall_iqr_s": iqr_wh,
                        "solver_loop_median_s": med_sh,
                        "solver_loop_iqr_s": iqr_sh,
                        "gpu_kernel_median_s": med_gh,
                        **err_h,
                    }
                )
                print(f"[venant L40S]    NX={nx:5d} {h_tag:24s} wall={med_wh:.4f}s solver={med_sh:.5f}s", flush=True)
    return rows


def run_cuda_field_precision(sac_bundle: Path, will_bundle: Path) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, b_path, dur_s in (
        ("sacramento_nhd_16d", sac_bundle, 16 * 86400.0),
        ("willamette_16d", will_bundle, 16 * 86400.0),
    ):
        net = venant.Network.load(b_path)
        t0 = time.perf_counter()
        r32 = net.solve(duration=dur_s, sample_interval=900.0, backend="cuda", scheme="second")
        w32 = time.perf_counter() - t0

        t1 = time.perf_counter()
        r64 = net.solve(duration=dur_s, sample_interval=900.0, backend="cuda-fp64", scheme="second")
        w64 = time.perf_counter() - t1

        t2 = time.perf_counter()
        ens4 = venant.sweep_ensemble(
            net,
            {"manning_scale": [0.8, 1.0, 1.2, 1.4]},
            duration=dur_s,
            sample_interval=900.0,
            backend="cuda",
            scheme="second",
        )
        w_ens4 = time.perf_counter() - t2

        df32 = r32.to_dataframe().sort_values(["gauge", "time_s"]).reset_index(drop=True)
        df64 = r64.to_dataframe().sort_values(["gauge", "time_s"]).reset_index(drop=True)
        dh = np.abs(df32["stage_m"].to_numpy() - df64["stage_m"].to_numpy())
        dq = np.abs(df32["discharge_m3_s"].to_numpy() - df64["discharge_m3_s"].to_numpy())
        out[name] = {
            "cuda_fp32_kahan_wall_s": w32,
            "cuda_fp64_wall_s": w64,
            "cuda_4ens_wall_s": w_ens4,
            "cuda_4ens_steps": int(ens4.steps),
            "cuda_steps": int(r32.steps),
            "cuda_fp64_steps": int(r64.steps),
            "cuda_rel_vol_residual": abs(float(r32.volume_residual)) / max(float(r32.gross_boundary_volume), 1.0),
            "cuda_fp64_rel_vol_residual": abs(float(r64.volume_residual)) / max(float(r64.gross_boundary_volume), 1.0),
            "max_stage_diff_vs_fp64_mm": float(np.max(dh) * 1000.0),
            "rmse_stage_diff_vs_fp64_mm": float(np.sqrt(np.mean(dh**2)) * 1000.0),
            "max_q_diff_vs_fp64_m3_s": float(np.max(dq)),
            "rmse_q_diff_vs_fp64_m3_s": float(np.sqrt(np.mean(dq**2))),
        }
        print(
            f"[CUDA Field] {name:20s} fp32={w32:.2f}s fp64={w64:.2f}s 4-ens={w_ens4:.2f}s "
            f"max_dh={out[name]['max_stage_diff_vs_fp64_mm']:.4f}mm",
            flush=True,
        )
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--build-dir", type=Path, required=True)
    parser.add_argument("--sacramento-bundle", type=Path, required=True)
    parser.add_argument("--willamette-bundle", type=Path, required=True)
    parser.add_argument("--mississippi-bundle", type=Path, required=True)
    parser.add_argument("--sprnt-bin", type=Path)
    parser.add_argument("--sprnt-lib-dir", type=Path)
    parser.add_argument("--lisflood-bin", type=Path)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cpu_threads = _allocated_cpus()
    results: dict[str, Any] = {"allocated_cpu_threads": cpu_threads}

    results["extended_scaling_iqr"] = run_extended_scaling(cpu_threads)
    results["ensemble_bandwidth_and_indep_cpu"] = run_ensemble_bandwidth_and_indep_cpu(
        args.sacramento_bundle, args.mississippi_bundle, cpu_threads
    )
    if args.sprnt_bin and args.sprnt_bin.is_file() and args.sprnt_lib_dir:
        results["sprnt_native"] = run_sprnt_native_and_pareto(args.sprnt_bin, args.sprnt_lib_dir, cpu_threads)
    if args.lisflood_bin and args.lisflood_bin.is_file():
        results["lisflood_l40s"] = run_lisflood_l40s(args.lisflood_bin, args.build_dir / "venant_ritter", cpu_threads)
    results["cuda_field_precision"] = run_cuda_field_precision(args.sacramento_bundle, args.willamette_bundle)

    out_json = args.out_dir / "river_review_results.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Wrote {out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
