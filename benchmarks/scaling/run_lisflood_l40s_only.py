"""Measure LISFLOOD-FP 8.3 CUDA FV1/FV2 & OpenMP 32T vs venant CUDA/CPU on L40S (CLI wall and paired incremental 480-step wall)."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time
from typing import Any

import numpy as np

GRAVITY = 9.80665


def _med_iqr(vals: list[float]) -> tuple[float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    q75, q25 = np.percentile(arr, [75, 25])
    return float(np.median(arr)), float(q75 - q25)


def _read_lisflood_center_row(path: Path, nx: int, ny: int) -> list[float]:
    with path.open("r", encoding="utf-8") as f:
        for _ in range(6):
            f.readline()
        rows = [line.split() for line in f if line.strip()]
    if len(rows) != ny or len(rows[ny // 2]) != nx:
        raise RuntimeError(f"Unexpected LISFLOOD raster dimensions in {path}")
    return [float(v) for v in rows[ny // 2]]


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


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lisflood-bin", type=Path, required=True)
    parser.add_argument("--venant-ritter-bin", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args()

    cpu_threads = int(os.environ.get("SLURM_CPUS_PER_TASK") or os.cpu_count() or 32)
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
            for s_tag in ("fv1", "fv2"):
                (fix_dir / f"ritter_{s_tag}_480.par").write_text(
                    f"resroot r\nDEMfile bed.asc\nstartfile start.asc\n{s_tag}\n"
                    f"fpfric 0.0\nsim_time {sim_time}\ninitial_tstep {dt}\nadaptoff\n"
                    f"massint {sim_time}\nsaveint {sim_time}\nqoutput\noutput_precision 9\n",
                    encoding="utf-8",
                )
                (fix_dir / f"ritter_{s_tag}_1.par").write_text(
                    f"resroot r\nDEMfile bed.asc\nstartfile start.asc\n{s_tag}\n"
                    f"fpfric 0.0\nsim_time {dt}\ninitial_tstep {dt}\nadaptoff\n"
                    f"massint {dt}\nsaveint {dt}\nqoutput\noutput_precision 9\n",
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
                omp_thr = min(cpu_threads, max(1, nx // 400)) if not extra_flags else 1
                env = {**os.environ, "OMP_NUM_THREADS": str(omp_thr)}
                walls_480: list[float] = []
                walls_1: list[float] = []
                paired_loops: list[float] = []
                err_metrics: dict[str, float] = {}
                for rep in range(5):
                    out_480 = fix_dir / f"{mode_tag}_480_{rep}"
                    out_1 = fix_dir / f"{mode_tag}_1_{rep}"
                    out_480.mkdir(parents=True, exist_ok=True)
                    out_1.mkdir(parents=True, exist_ok=True)
                    t0 = time.perf_counter()
                    proc = subprocess.run(
                        [str(args.lisflood_bin), *extra_flags, "-dirroot", str(out_480), f"ritter_{lf_s}_480.par"],
                        cwd=fix_dir,
                        env=env,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        text=True,
                        check=False,
                    )
                    w480 = time.perf_counter() - t0
                    if proc.returncode != 0:
                        print(f"[LISFLOOD L40S] {mode_tag} NX={nx} failed:\n{proc.stdout[-400:]}", flush=True)
                        walls_480.clear()
                        break
                    walls_480.append(w480)

                    t1 = time.perf_counter()
                    subprocess.run(
                        [str(args.lisflood_bin), *extra_flags, "-dirroot", str(out_1), f"ritter_{lf_s}_1.par"],
                        cwd=fix_dir,
                        env=env,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        check=True,
                    )
                    w1 = time.perf_counter() - t1
                    walls_1.append(w1)
                    paired_loops.append(max(1e-4, (w480 - w1) * (480.0 / 479.0)))

                    if rep == 0:
                        wd_files = sorted(out_480.glob("r-*.wd"))
                        qx_files = sorted(out_480.glob("r-*.Qx"))
                        if wd_files and qx_files:
                            h_row = _read_lisflood_center_row(wd_files[-1], nx, ny)
                            q_row = _read_lisflood_center_row(qx_files[-1], nx, ny)
                            err_metrics = _analytic_ritter_check(h_row, q_row, nx, dx, sim_time)

                if not walls_480:
                    continue
                med_480, iqr_480 = _med_iqr(walls_480)
                med_1, iqr_1 = _med_iqr(walls_1)
                pure_loop, iqr_loop = _med_iqr(paired_loops)
                rows.append(
                    {
                        "nx": nx,
                        "ny_lisflood": ny,
                        "solver": mode_tag,
                        "steps": 480,
                        "wall_median_s": med_480,
                        "wall_iqr_s": iqr_480,
                        "startup_io_1step_median_s": med_1,
                        "startup_io_1step_iqr_s": iqr_1,
                        "pure_480step_loop_s": pure_loop,
                        "pure_480step_loop_iqr_s": iqr_loop,
                        **err_metrics,
                    }
                )
                print(
                    f"[LISFLOOD L40S] NX={nx:5d} {mode_tag:24s} cli={med_480:.4f}s 1step={med_1:.4f}s "
                    f"dwall={pure_loop:.5f}s (iqr={iqr_loop:.5f}s)",
                    flush=True,
                )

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
                        str(args.venant_ritter_bin),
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
                med_gh, iqr_gh = _med_iqr(gpus_h)
                rows.append(
                    {
                        "nx": nx,
                        "ny_lisflood": 1,
                        "solver": h_tag,
                        "steps": steps_h,
                        "wall_median_s": med_wh,
                        "wall_iqr_s": iqr_wh,
                        "pure_480step_loop_s": med_sh,
                        "solver_loop_iqr_s": iqr_sh,
                        "gpu_kernel_median_s": med_gh,
                        "gpu_kernel_iqr_s": iqr_gh,
                        **err_h,
                    }
                )
                print(
                    f"[venant L40S]    NX={nx:5d} {h_tag:24s} cli={med_wh:.4f}s solver={med_sh:.5f}s "
                    f"gpu={med_gh:.5f}s (iqr={iqr_gh:.5f}s)",
                    flush=True,
                )

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps({"lisflood_l40s": rows}, indent=2), encoding="utf-8")
    print(f"Wrote {args.out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
