"""Apple M3 Max companion review benchmark suite (8.39M scaling + IQRs, ensemble GB/s + 16p CPU, LISFLOOD pure loop)."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import csv
import json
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
from venant._core import Backend, Scheme, solve

from benchmarks.scaling.run_suite import (
    BYTES_PER_CELL_STEP,
    _analytic_ritter_check,
    _read_lisflood_center_row,
    build_dendritic_case,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _med_iqr(vals: list[float]) -> tuple[float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    q75, q25 = np.percentile(arr, [75, 25])
    return float(np.median(arr)), float(q75 - q25)


def run_m3_extended_scaling(cpu_threads: int) -> list[dict[str, Any]]:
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
        scheme_arg: Scheme = "first" if scheme == "first" else "second"
        for target_n in sizes:
            if target_n <= 16384:
                duration = 14400.0
            elif target_n <= 131072:
                duration = 5400.0
            else:
                duration = 3600.0
            case = build_dendritic_case(target_n, duration=duration, seed=1)
            actual_n = len(case.cells)

            backends: list[tuple[str, Backend, int]] = [("metal", "metal", 0)]
            if actual_n <= 65536:
                backends.append(("cpu_1t", "cpu", 1))
            if actual_n <= 2_100_000:
                backends.extend([("cpu", "cpu", cpu_threads), ("cpu-fp32", "cpu-fp32", cpu_threads)])

            for b_label, b_arg, n_thr in backends:
                repeats = 7 if actual_n <= 1_100_000 else 5
                solve(
                    case,
                    duration=duration,
                    sample_interval=duration,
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
                        sample_interval=duration,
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
                    f"[M3 Scaling] {scheme:6s} N={actual_n:7d} {b_label:8s} steps={steps:4d} "
                    f"wall={med_w:.4f}s (IQR {iqr_w:.4f}) bw={med_bw:.1f} GB/s",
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


def run_m3_ensemble_bandwidth(sac_bundle: Path, miss_bundle: Path, cpu_threads: int) -> list[dict[str, Any]]:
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
            for b_label, b_arg in (("metal", "metal"), ("cpu_packed", "cpu")):
                b_cast: Backend = "metal" if b_arg == "metal" else "cpu"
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
                b_key = "cpu" if b_label == "cpu_packed" else "metal"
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

            tasks = [(str(b_path), float(sc), dur_s, samp_s) for sc in scales]
            p_walls: list[float] = []
            med_indiv_steps = 0
            with ProcessPoolExecutor(max_workers=min(cpu_threads, m)) as pool:
                list(pool.map(_indep_cpu_worker, tasks[: min(4, m)]))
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
                f"[M3 Ensemble] {tag:17s} M={m:3d} metal={rows[-3]['wall_median_s']:.4f}s "
                f"({rows[-3]['eff_bw_gb_s_median']:.1f} GB/s) indep_cpu={med_pw:.4f}s",
                flush=True,
            )
    return rows


def run_m3_lisflood_differential_loop(
    lisflood_bin: Path, venant_ritter_bin: Path, cpu_threads: int
) -> list[dict[str, Any]]:
    """Measure both full CLI wall time and pure 480-step solver loop time (wall_480 - wall_1) for LISFLOOD-FP 8.3 Metal FV1."""
    rows: list[dict[str, Any]] = []
    ny = 4
    dx = 0.625
    sim_time = 15.0
    dt = 1.0 / 32.0
    with tempfile.TemporaryDirectory(prefix="lf_m3_") as tmp_root:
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
            (fix_dir / "ritter_480.par").write_text(
                f"resroot r\nDEMfile bed.asc\nstartfile start.asc\nfv1\n"
                f"fpfric 0.0\nsim_time {sim_time}\ninitial_tstep {dt}\nadaptoff\n"
                f"massint {sim_time}\nsaveint {sim_time}\nqoutput\noutput_precision 9\n",
                encoding="utf-8",
            )
            (fix_dir / "ritter_1.par").write_text(
                f"resroot r\nDEMfile bed.asc\nstartfile start.asc\nfv1\n"
                f"fpfric 0.0\nsim_time {dt}\ninitial_tstep {dt}\nadaptoff\n"
                f"massint {dt}\nsaveint {dt}\nqoutput\noutput_precision 9\n",
                encoding="utf-8",
            )

            for mode_tag, extra_flags in (("lisflood_8.3_metal_fv1", ["-metal"]), ("lisflood_8.3_openmp_fv1", [])):
                if mode_tag == "lisflood_8.3_openmp_fv1" and nx > 12800:
                    continue
                omp_thr = min(cpu_threads, max(1, nx // 400)) if not extra_flags else 1
                env = {**os.environ, "OMP_NUM_THREADS": str(omp_thr)}
                walls_480: list[float] = []
                walls_1: list[float] = []
                err_metrics: dict[str, float] = {}
                for rep in range(5):
                    out_480 = fix_dir / f"{mode_tag}_480_{rep}"
                    out_1 = fix_dir / f"{mode_tag}_1_{rep}"
                    out_480.mkdir(parents=True, exist_ok=True)
                    out_1.mkdir(parents=True, exist_ok=True)
                    t0 = time.perf_counter()
                    subprocess.run(
                        [str(lisflood_bin), *extra_flags, "-dirroot", str(out_480), "ritter_480.par"],
                        cwd=fix_dir,
                        env=env,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        check=True,
                    )
                    walls_480.append(time.perf_counter() - t0)

                    t1 = time.perf_counter()
                    subprocess.run(
                        [str(lisflood_bin), *extra_flags, "-dirroot", str(out_1), "ritter_1.par"],
                        cwd=fix_dir,
                        env=env,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        check=True,
                    )
                    walls_1.append(time.perf_counter() - t1)

                    if rep == 0:
                        wd_files = sorted(out_480.glob("r-*.wd"))
                        qx_files = sorted(out_480.glob("r-*.Qx"))
                        if wd_files and qx_files:
                            h_row = _read_lisflood_center_row(wd_files[-1], nx, ny)
                            q_row = _read_lisflood_center_row(qx_files[-1], nx, ny)
                            err_metrics = _analytic_ritter_check(h_row, q_row, nx, dx, sim_time)

                med_480, iqr_480 = _med_iqr(walls_480)
                med_1, _ = _med_iqr(walls_1)
                # Pure 480-step internal loop time excluding identical startup, Metal init, and ASCII DEM/output I/O
                pure_loop_s = max(1e-4, (med_480 - med_1) * (480.0 / 479.0))
                rows.append(
                    {
                        "nx": nx,
                        "ny_lisflood": ny,
                        "solver": mode_tag,
                        "steps": 480,
                        "cli_wall_median_s": med_480,
                        "cli_wall_iqr_s": iqr_480,
                        "startup_io_1step_median_s": med_1,
                        "pure_480step_loop_s": pure_loop_s,
                        **err_metrics,
                    }
                )
                print(
                    f"[M3 LISFLOOD] NX={nx:5d} {mode_tag:24s} cli={med_480:.4f}s 1step_io={med_1:.4f}s pure_loop={pure_loop_s:.4f}s",
                    flush=True,
                )

            for h_tag, h_backend, h_scheme in (
                ("hydro_metal_first", "metal", "first"),
                ("hydro_metal_second", "metal", "second"),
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
                    assert m_re is not None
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
                        "cli_wall_median_s": med_wh,
                        "cli_wall_iqr_s": iqr_wh,
                        "pure_480step_loop_s": med_sh,
                        "solver_loop_iqr_s": iqr_sh,
                        "gpu_kernel_median_s": med_gh,
                        **err_h,
                    }
                )
                print(
                    f"[M3 venant]    NX={nx:5d} {h_tag:24s} cli={med_wh:.4f}s solver={med_sh:.5f}s gpu={med_gh:.5f}s",
                    flush=True,
                )
    return rows


def main() -> None:
    out_dir = REPO_ROOT / "bench-results/multi_platform/m3_max_review"
    out_dir.mkdir(parents=True, exist_ok=True)
    cpu_threads = os.cpu_count() or 16
    results: dict[str, Any] = {"allocated_cpu_threads": cpu_threads}

    results["extended_scaling_iqr"] = run_m3_extended_scaling(cpu_threads)
    results["ensemble_bandwidth_and_indep_cpu"] = run_m3_ensemble_bandwidth(
        REPO_ROOT / "bench-results/review_experiments/sacramento_nhd_bundle",
        REPO_ROOT / "bench-results/multi_platform/_river_runs/river-l40s-bench-04/inputs/mississippi_bundle",
        cpu_threads,
    )
    lf_bin = REPO_ROOT / "bench-results/external/LISFLOOD-FP-8.3/build/lisflood"
    if lf_bin.is_file():
        results["lisflood_m3_differential"] = run_m3_lisflood_differential_loop(
            lf_bin,
            REPO_ROOT / "build/venant_ritter",
            cpu_threads,
        )

    out_path = out_dir / "m3max_review_results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
