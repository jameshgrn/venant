"""Round-3 River L40S + 32-core EPYC hardware counter, nsys, NUMA, and upgraded-bundle suite.

Addresses Round-3 Codex (gpt-6.1-terra) & Claude Opus (claude-opus-5-5) hardware & solver critiques:
  1. NUMA / CPU affinity (`Cpus_allowed_list`, `Mems_allowed_list`, `numactl`), AVX-512/FMA
     disassembly verification on `libvenant_c.so`, and 768 MB STREAM Triad under default SLURM
     affinity vs `numactl --interleave=all` (`Opus B6`).
  2. 32-thread EPYC `cpu` (FP64) and `cpu-fp32` (FP32) scaling out to N = 8,388,608 cells with
     exact q25/median/q75 quartiles so Table 2 and Figure 1a/b/c have complete CPU data to 8.39M (`Opus B5, B6, F2, F3`).
  3. Nsight Compute (`ncu`) off-chip GDDR6 hardware counter check (`dram__bytes_read.sum`,
     `dram__bytes_write.sum`, `dram__bytes.sum`) at N = 2.10M and 8.39M cells (`Opus B7`, `Codex #5`),
     capturing exact bytes/cell-step if PMU counters are open or exact driver permission output if restricted.
  4. Unprivileged Nsight Systems (`nsys --trace=cuda --stats=true`) pure GPU kernel time (`cuda_gpu_kern_sum`)
     for LISFLOOD-FP 8.3 CUDA FV1 & FV2 vs `venant_ritter` across N_x = 800..51,200 (`Opus B9`, `Codex #5`),
     plus `nsys` kernel/API breakdown of M=1 vs M=4 Sacramento (`Opus B13`).
  5. Upgraded 808-cell Willamette & 520-cell Sacramento 16-day L40S `cuda` (M=1, M=4) vs `cuda-fp64`
     precision/timing, packed-vs-solo member stage RMSE, and bathymetry-perturbed 16-member dt-drag (`Opus B13, B14`).
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Literal

import numpy as np

import venant
from benchmarks.scaling.run_suite import _allocated_cpus, build_dendritic_case
from venant._core import solve


def _quartiles(vals: list[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    q25, med, q75 = np.percentile(arr, [25, 50, 75])
    return {"median": float(med), "q25": float(q25), "q75": float(q75), "iqr": float(q75 - q25)}


def _run_cmd_capture(
    cmd: list[str], cwd: Path | None = None, env: dict[str, str] | None = None, timeout: int = 300
) -> dict[str, Any]:
    try:
        p = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, timeout=timeout, check=False)
        return {"returncode": p.returncode, "stdout": p.stdout, "stderr": p.stderr}
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"returncode": -1, "stdout": "", "stderr": str(exc)}


def collect_numa_vectorization_and_triad(venant_lib: Path, stream_probe_bin: Path) -> dict[str, Any]:
    status_fields: dict[str, str] = {}
    status_p = Path("/proc/self/status")
    if status_p.is_file():
        for ln in status_p.read_text(encoding="utf-8", errors="replace").splitlines():
            if any(ln.startswith(k) for k in ("Cpus_allowed", "Mems_allowed")):
                parts = ln.split(":", 1)
                if len(parts) == 2:
                    status_fields[parts[0].strip()] = parts[1].strip()

    numactl_bin = shutil.which("numactl")
    numactl_show = (
        _run_cmd_capture([numactl_bin, "--show"])
        if numactl_bin
        else {"returncode": -1, "stdout": "numactl not installed"}
    )
    numactl_hw = (
        _run_cmd_capture([numactl_bin, "--hardware"])
        if numactl_bin
        else {"returncode": -1, "stdout": "numactl not installed"}
    )

    # Check SIMD / FMA / vector instructions compiled into libvenant_c.so CPU solver
    vec_info: dict[str, Any] = {}
    objdump_bin = shutil.which("objdump")
    if objdump_bin and venant_lib.is_file():
        dis = _run_cmd_capture([objdump_bin, "-d", str(venant_lib)], timeout=60)
        if dis["returncode"] == 0:
            txt = dis["stdout"]
            vec_info["zmm_avx512_count"] = len(re.findall(r"%zmm\d+", txt))
            vec_info["ymm_avx2_count"] = len(re.findall(r"%ymm\d+", txt))
            vec_info["xmm_simd_count"] = len(re.findall(r"%xmm\d+", txt))
            vec_info["fma_packed_count"] = len(re.findall(r"\bvfmadd\d+p[sd]\b", txt))
            vec_info["packed_math_count"] = len(re.findall(r"\bv(?:add|sub|mul|div|sqrt|max|min)p[sd]\b", txt))

    triad_default = {}
    triad_interleave = {}
    if stream_probe_bin.is_file():
        r_def = _run_cmd_capture([str(stream_probe_bin)])
        if r_def["returncode"] == 0 and r_def["stdout"].strip():
            triad_default = json.loads(r_def["stdout"].strip().splitlines()[-1])
        if numactl_bin:
            r_int = _run_cmd_capture([numactl_bin, "--interleave=all", str(stream_probe_bin)])
            if r_int["returncode"] == 0 and r_int["stdout"].strip():
                triad_interleave = json.loads(r_int["stdout"].strip().splitlines()[-1])

    print(f"[NUMA/Triad] status={status_fields} vec={vec_info}", flush=True)
    print(f"[NUMA/Triad] default={triad_default} interleave={triad_interleave}", flush=True)
    return {
        "proc_self_status": status_fields,
        "numactl_show": numactl_show["stdout"].strip(),
        "numactl_hardware": numactl_hw["stdout"].strip(),
        "cpu_binary_simd_counts": vec_info,
        "stream_triad_default": triad_default,
        "stream_triad_interleave_all": triad_interleave,
    }


def run_epyc_extended_cpu_scaling(cpu_threads: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    # Bytes/cell-step in modeled minimum traffic
    traffic_bytes = {
        ("first", "cpu"): 104,
        ("first", "cpu-fp32"): 56,
        ("second", "cpu"): 272,
        ("second", "cpu-fp32"): 148,
    }
    specs: list[tuple[Literal["first", "second"], int, int]] = [
        ("second", 262_144, 5),
        ("second", 1_048_576, 5),
        ("second", 2_097_152, 5),
        ("second", 4_194_304, 3),
        ("second", 8_388_608, 3),
        ("first", 2_097_152, 3),
        ("first", 8_388_608, 3),
    ]
    for scheme, n_cells, reps in specs:
        case = build_dendritic_case(n_cells, duration=20.0, seed=1)
        for backend in ("cpu", "cpu-fp32"):
            # Warmup 1 run
            solve(case, duration=20.0, sample_interval=20.0, backend=backend, scheme=scheme, cpu_threads=cpu_threads)
            walls: list[float] = []
            steps_val = 0
            for _ in range(reps):
                t0 = time.perf_counter()
                raw = solve(
                    case, duration=20.0, sample_interval=20.0, backend=backend, scheme=scheme, cpu_threads=cpu_threads
                )
                walls.append(time.perf_counter() - t0)
                steps_val = int(raw.steps)
            q = _quartiles(walls)
            gcups = (n_cells * steps_val) / (q["median"] * 1e9)
            b_step = traffic_bytes[scheme, backend]
            bw_med = gcups * b_step
            bw_q25 = ((n_cells * steps_val) / (q["q75"] * 1e9)) * b_step
            bw_q75 = ((n_cells * steps_val) / (q["q25"] * 1e9)) * b_step
            row = {
                "scheme": scheme,
                "backend": backend,
                "cells": n_cells,
                "steps": steps_val,
                "repeats": reps,
                "wall_s": q,
                "wall_gcups_median": gcups,
                "bytes_per_cell_step": b_step,
                "modeled_bw_gb_s": {"median": bw_med, "q25": bw_q25, "q75": bw_q75, "iqr": bw_q75 - bw_q25},
            }
            rows.append(row)
            print(
                f"[EPYC CPU] {scheme:6s} {backend:8s} N={n_cells:7d} steps={steps_val:3d} "
                f"wall={q['median']:.4f}s (iqr={q['iqr']:.4f}s) gcups={gcups:.4f} bw={bw_med:.2f} GB/s",
                flush=True,
            )
    return rows


def run_ncu_dram_counter_probe() -> dict[str, Any]:
    ncu_bin = shutil.which("ncu") or ("/usr/local/cuda/bin/ncu" if Path("/usr/local/cuda/bin/ncu").is_file() else None)
    if not ncu_bin:
        return {"available": False, "reason": "ncu binary not found"}

    helper_code = (
        "import sys\n"
        "from benchmarks.scaling.run_suite import build_dendritic_case\n"
        "from venant._core import solve\n"
        "n = int(sys.argv[1])\n"
        "scheme = sys.argv[2]\n"
        "case = build_dendritic_case(n, duration=5.0, seed=1)\n"
        "solve(case, duration=5.0, sample_interval=5.0, backend='cuda', scheme=scheme, batch_steps=32)\n"
    )

    results: dict[str, Any] = {"available": True, "ncu_bin": ncu_bin, "cases": {}}
    with tempfile.TemporaryDirectory(prefix="ncu_hydro_") as tmp_d:
        helper_p = Path(tmp_d) / "ncu_target.py"
        helper_p.write_text(helper_code, encoding="utf-8")
        env = {**os.environ, "VENANT_CUDA_NO_GRAPH": "1"}

        for n_cells in (2_097_152, 8_388_608):
            for scheme, k_regex in (
                ("first", "regex:update_cells_kernel"),
                ("second", "regex:rk_predict_kernel|rk_finish_kernel"),
            ):
                key = f"{scheme}_N{n_cells}"
                cmd = [
                    ncu_bin,
                    "--csv",
                    "--target-processes",
                    "all",
                    "--kernel-name",
                    k_regex,
                    "--launch-skip",
                    "4",
                    "--launch-count",
                    "8",
                    "--metrics",
                    "dram__bytes_read.sum,dram__bytes_write.sum,dram__bytes.sum",
                    sys.executable,
                    str(helper_p),
                    str(n_cells),
                    scheme,
                ]
                out = _run_cmd_capture(cmd, env=env, timeout=240)
                combined = (out["stdout"] or "") + "\n" + (out["stderr"] or "")
                if "ERR_NVGPUCTRPERM" in combined or out["returncode"] != 0:
                    results["permitted"] = False
                    results["error_snippet"] = combined[-1500:]
                    print(f"[NCU] Counter permission restricted or failed on {key}: {combined[-400:]}", flush=True)
                    return results

                # Parse CSV rows from ncu stdout
                results["permitted"] = True
                csv_lines = [ln for ln in out["stdout"].splitlines() if ln.startswith('"') or ln.startswith("ID,")]
                by_k_metric: dict[tuple[str, str], list[float]] = {}
                for row in csv.DictReader(io.StringIO("\n".join(csv_lines))):
                    kname = row.get("Kernel Name", "")
                    mname = row.get("Metric Name", "")
                    munit = row.get("Metric Unit", "")
                    raw_v = (row.get("Metric Value") or "").replace(",", "")
                    if not kname or not mname or not raw_v:
                        continue
                    try:
                        val = float(raw_v)
                    except ValueError:
                        continue
                    scale = {
                        "byte": 1.0,
                        "Kbyte": 1e3,
                        "Mbyte": 1e6,
                        "Gbyte": 1e9,
                        "KiB": 1024.0,
                        "MiB": 1048576.0,
                        "GiB": 1073741824.0,
                    }.get(munit, 1.0)
                    short_k = (
                        "rk_predict"
                        if "rk_predict" in kname
                        else ("rk_finish" if "rk_finish" in kname else "update_cells")
                    )
                    by_k_metric.setdefault((short_k, mname), []).append(val * scale)

                summary_k: dict[str, float] = {}
                for (sk, mn), vals in by_k_metric.items():
                    summary_k[f"{sk}:{mn}_bytes_per_cell"] = float(np.median(vals)) / float(n_cells)
                if scheme == "first":
                    tot_b = summary_k.get("update_cells:dram__bytes.sum_bytes_per_cell", 0.0)
                else:
                    tot_b = summary_k.get("rk_predict:dram__bytes.sum_bytes_per_cell", 0.0) + summary_k.get(
                        "rk_finish:dram__bytes.sum_bytes_per_cell", 0.0
                    )
                summary_k["total_dram_bytes_per_cell_step"] = tot_b
                results["cases"][key] = summary_k
                print(f"[NCU] {key}: {summary_k}", flush=True)
    return results


def _parse_nsys_kernel_total_s(stdout_txt: str) -> tuple[float, list[dict[str, Any]]]:
    """Parse `cuda_gpu_kern_sum` table from `nsys profile --stats=true` stdout."""
    lines = stdout_txt.splitlines()
    in_kern = False
    kernels: list[dict[str, Any]] = []
    total_ns = 0.0
    for ln in lines:
        if "cuda_gpu_kern_sum" in ln or "CUDA GPU Kernel Summary" in ln:
            in_kern = True
            continue
        if in_kern:
            if ln.strip().startswith("Time (%)") or ln.strip().startswith("--------") or not ln.strip():
                if kernels and not ln.strip():
                    break
                continue
            m = re.match(
                r"^\s*([0-9.]+)\s+([0-9,]+)\s+([0-9,]+)\s+([0-9.,]+)\s+([0-9.,]+)\s+([0-9.,]+)\s+([0-9.,]+)\s+([0-9.,]+)\s+(.+)$",
                ln,
            )
            if m:
                t_ns = float(m.group(2).replace(",", ""))
                inst = int(m.group(3).replace(",", ""))
                k_name = m.group(9).strip()
                total_ns += t_ns
                kernels.append({"kernel": k_name, "total_ns": t_ns, "instances": inst, "total_ms": t_ns / 1e6})
    return total_ns / 1e9, kernels


def run_nsys_lisflood_and_m1_m4_profiles(
    lisflood_bin: Path,
    venant_ritter_bin: Path,
    sac_bundle: Path,
) -> dict[str, Any]:
    nsys_bin = shutil.which("nsys") or (
        "/usr/local/cuda/bin/nsys" if Path("/usr/local/cuda/bin/nsys").is_file() else None
    )
    if not nsys_bin:
        return {"available": False, "reason": "nsys binary not found"}

    out: dict[str, Any] = {
        "available": True,
        "nsys_bin": nsys_bin,
        "lisflood_vs_hydro_nsys_kernel": [],
        "sacramento_m1_vs_m4_nsys": {},
    }
    with tempfile.TemporaryDirectory(prefix="nsys_r3_") as tmp_d:
        tmp_p = Path(tmp_d)
        if lisflood_bin.is_file() and venant_ritter_bin.is_file():
            ny = 4
            dx = 0.625
            sim_time = 15.0
            dt = 1.0 / 32.0
            for nx in (800, 3200, 12800, 51200):
                fix_dir = tmp_p / f"lf_nx{nx}"
                fix_dir.mkdir(parents=True, exist_ok=True)
                header = f"ncols {nx}\nnrows {ny}\nxllcorner 0\nyllcorner 0\ncellsize {dx}\nNODATA_value -9999\n"
                (fix_dir / "bed.asc").write_text(header + ("0 " * nx + "\n") * ny, encoding="utf-8")
                (fix_dir / "start.asc").write_text(
                    header + ("1 " * (nx // 2) + "0 " * (nx // 2) + "\n") * ny, encoding="utf-8"
                )
                row_nx: dict[str, Any] = {"nx": nx}
                for solver_tag, solver_flag in (("fv1", "fv1"), ("fv2", "fv2")):
                    par_p = fix_dir / f"r_{solver_tag}.par"
                    odir = fix_dir / f"out_{solver_tag}"
                    odir.mkdir(exist_ok=True)
                    par_p.write_text(
                        f"resroot r\nDEMfile bed.asc\nstartfile start.asc\n{solver_flag}\nfpfric 0.0\nsim_time {sim_time}\n"
                        f"initial_tstep {dt}\nadaptoff\nmassint {sim_time}\nsaveint {sim_time}\nqoutput\noutput_precision 9\n",
                        encoding="utf-8",
                    )
                    rep_base = str(fix_dir / f"nsys_{solver_tag}")
                    r_ns = _run_cmd_capture(
                        [
                            nsys_bin,
                            "profile",
                            "--trace=cuda",
                            "--stats=true",
                            "--force-overwrite=true",
                            "-o",
                            rep_base,
                            str(lisflood_bin),
                            "-cuda",
                            "-dirroot",
                            str(odir),
                            str(par_p.name),
                        ],
                        cwd=fix_dir,
                        timeout=180,
                    )
                    kern_s, k_list = _parse_nsys_kernel_total_s(r_ns["stdout"] + "\n" + r_ns["stderr"])
                    row_nx[f"lisflood_{solver_tag}_nsys_kernel_s"] = kern_s
                    row_nx[f"lisflood_{solver_tag}_top_kernels"] = k_list[:4]
                    if nx == 51200:
                        row_nx[f"lisflood_{solver_tag}_raw_tail"] = (
                            r_ns["stdout"] + "\n" + r_ns["stderr"]
                        ).splitlines()[-35:]

                for h_sch in ("first", "second"):
                    rep_h = str(fix_dir / f"nsys_hydro_{h_sch}")
                    out_csv = str(fix_dir / f"hydro_{h_sch}.csv")
                    r_h = _run_cmd_capture(
                        [
                            nsys_bin,
                            "profile",
                            "--trace=cuda",
                            "--stats=true",
                            "--force-overwrite=true",
                            "-o",
                            rep_h,
                            str(venant_ritter_bin),
                            "--output",
                            out_csv,
                            "--backend",
                            "cuda",
                            "--scheme",
                            h_sch,
                            "--nx",
                            str(nx),
                            "--sim-time",
                            str(sim_time),
                            "--dt",
                            str(dt),
                        ],
                        cwd=fix_dir,
                        timeout=180,
                    )
                    hk_s, hk_list = _parse_nsys_kernel_total_s(r_h["stdout"] + "\n" + r_h["stderr"])
                    row_nx[f"hydro_{h_sch}_nsys_kernel_s"] = hk_s
                    row_nx[f"hydro_{h_sch}_top_kernels"] = hk_list[:4]
                    if nx == 51200:
                        row_nx[f"hydro_{h_sch}_raw_tail"] = (r_h["stdout"] + "\n" + r_h["stderr"]).splitlines()[-35:]

                print(
                    f"[NSYS Ritter] NX={nx:5d} LF_FV1_kern={row_nx.get('lisflood_fv1_nsys_kernel_s', 0) * 1e3:.3f}ms "
                    f"LF_FV2_kern={row_nx.get('lisflood_fv2_nsys_kernel_s', 0) * 1e3:.3f}ms "
                    f"hydro_1st_kern={row_nx.get('hydro_first_nsys_kernel_s', 0) * 1e3:.3f}ms "
                    f"hydro_2nd_kern={row_nx.get('hydro_second_nsys_kernel_s', 0) * 1e3:.3f}ms",
                    flush=True,
                )
                out["lisflood_vs_hydro_nsys_kernel"].append(row_nx)

        # Profile M=1 vs M=4 6-h Sacramento under nsys to explain M=4 < M=1 wall time (`Opus B13`)
        m_helper = tmp_p / "sac_m_target.py"
        m_helper.write_text(
            "import sys, venant\n"
            "from benchmarks.scaling.run_suite import build_dendritic_case\n"
            "from venant._core import solve\n"
            "b_path, m = sys.argv[1], int(sys.argv[2])\n"
            "warm = build_dendritic_case(524288, duration=5.0, seed=1)\n"
            "for _ in range(2): solve(warm, duration=5.0, sample_interval=5.0, backend='cuda', scheme='second')\n"
            "net = venant.Network.load(b_path)\n"
            "if m == 1:\n"
            "    net.solve(duration=21600.0, sample_interval=900.0, backend='cuda', scheme='second')\n"
            "else:\n"
            "    venant.sweep_ensemble(net, {'manning_scale': [0.8, 1.0, 1.2, 1.4]}, duration=21600.0, sample_interval=900.0, backend='cuda', scheme='second')\n",
            encoding="utf-8",
        )
        for m_val in (1, 4):
            rep_m = str(tmp_p / f"nsys_sac_m{m_val}")
            r_m = _run_cmd_capture(
                [
                    nsys_bin,
                    "profile",
                    "--trace=cuda",
                    "--stats=true",
                    "--force-overwrite=true",
                    "-o",
                    rep_m,
                    sys.executable,
                    str(m_helper),
                    str(sac_bundle),
                    str(m_val),
                ],
                timeout=180,
            )
            mk_s, mk_list = _parse_nsys_kernel_total_s(r_m["stdout"] + "\n" + r_m["stderr"])
            out["sacramento_m1_vs_m4_nsys"][f"M_{m_val}"] = {
                "total_nsys_kernel_s": mk_s,
                "kernels": mk_list[:8],
                "raw_tail": (r_m["stdout"] + "\n" + r_m["stderr"]).splitlines()[-45:],
            }
            print(f"[NSYS Sac M={m_val}] total_kern={mk_s * 1e3:.3f}ms kernels={mk_list[:4]}", flush=True)
    return out


def run_upgraded_field_l40s_and_packing_checks(sac_bundle: Path, will_bundle: Path) -> dict[str, Any]:
    warm_case = build_dendritic_case(524288, duration=5.0, seed=1)
    for _ in range(3):
        solve(warm_case, duration=5.0, sample_interval=5.0, backend="cuda", scheme="second")

    out: dict[str, Any] = {}
    for tag, b_path in (("sacramento_520_upgraded", sac_bundle), ("willamette_808_upgraded", will_bundle)):
        net = venant.Network.load(b_path)
        for _ in range(2):
            solve(warm_case, duration=5.0, sample_interval=5.0, backend="cuda", scheme="second")

        t1 = time.perf_counter()
        r_f32 = net.solve(duration=16 * 86400.0, sample_interval=900.0, backend="cuda", scheme="second")
        w_f32 = time.perf_counter() - t1

        t64 = time.perf_counter()
        r_f64 = net.solve(duration=16 * 86400.0, sample_interval=900.0, backend="cuda-fp64", scheme="second")
        w_f64 = time.perf_counter() - t64

        for _ in range(2):
            solve(warm_case, duration=5.0, sample_interval=5.0, backend="cuda", scheme="second")
        t4 = time.perf_counter()
        ens4 = venant.sweep_ensemble(
            net,
            {"run_id": ["m08", "m10", "m12", "m14"], "manning_scale": [0.8, 1.0, 1.2, 1.4]},
            duration=16 * 86400.0,
            sample_interval=900.0,
            backend="cuda",
            scheme="second",
        )
        w_ens4 = time.perf_counter() - t4

        df32 = r_f32.to_dataframe().sort_values(["gauge", "time_s"])
        df64 = r_f64.to_dataframe().sort_values(["gauge", "time_s"])
        dh_64 = (df32["stage_m"].to_numpy() - df64["stage_m"].to_numpy()) * 1000.0
        dq_64 = df32["discharge_m3_s"].to_numpy() - df64["discharge_m3_s"].to_numpy()

        # Packed (member m10 inside M=4) vs Solo (M=1) difference (`Opus B14`)
        df_ens = ens4.to_dataframe()
        df_m10 = df_ens[df_ens["run_id"] == "m10"].sort_values(["gauge", "time_s"])
        dh_pack = (df_m10["stage_m"].to_numpy() - df32["stage_m"].to_numpy()) * 1000.0
        dq_pack = df_m10["discharge_m3_s"].to_numpy() - df32["discharge_m3_s"].to_numpy()

        out[tag] = {
            "cells": int(len(net.to_case().cells)),
            "batch_steps_m1": int(np.clip(2_000_000 // max(1, len(net.to_case().cells)), 64, 512)),
            "batch_steps_m4": int(np.clip(2_000_000 // max(1, 4 * len(net.to_case().cells)), 64, 512)),
            "m1_cuda_wall_s": w_f32,
            "m1_cuda_gpu_batch_s": float(r_f32.gpu_seconds),
            "m1_cuda_steps": int(r_f32.steps),
            "m1_cuda_vol_residual": abs(float(r_f32.volume_residual)),
            "m1_fp64_wall_s": w_f64,
            "m1_fp64_gpu_batch_s": float(r_f64.gpu_seconds),
            "m1_fp64_steps": int(r_f64.steps),
            "m1_fp64_vol_residual": abs(float(r_f64.volume_residual)),
            "fp32_vs_fp64_stage_rmse_mm": float(np.sqrt(np.mean(dh_64**2))),
            "fp32_vs_fp64_stage_max_mm": float(np.max(np.abs(dh_64))),
            "fp32_vs_fp64_q_rmse_m3_s": float(np.sqrt(np.mean(dq_64**2))),
            "m4_cuda_wall_s": w_ens4,
            "m4_cuda_gpu_batch_s": float(ens4.gpu_seconds),
            "m4_cuda_steps": int(ens4.steps),
            "m4_cuda_max_vol_residual": float(max(abs(r.volume_residual) for r in ens4.results)),
            "packed_m4_vs_solo_m1_stage_rmse_mm": float(np.sqrt(np.mean(dh_pack**2))),
            "packed_m4_vs_solo_m1_stage_max_mm": float(np.max(np.abs(dh_pack))),
            "packed_m4_vs_solo_m1_q_rmse_m3_s": float(np.sqrt(np.mean(dq_pack**2))),
        }
        print(f"[Upgraded L40S] {tag}:", json.dumps(out[tag]), flush=True)

    # Bathymetry + width + Manning perturbed 16-member heterogeneous dt-drag check (`Opus B14`)
    sac_net = venant.Network.load(sac_bundle)
    rng = np.random.default_rng(42)
    n_sc = rng.uniform(0.7, 1.5, 16).tolist()
    w_sc = rng.uniform(0.75, 1.35, 16).tolist()
    b_off = rng.uniform(-0.75, 0.75, 16).tolist()
    ens16 = venant.sweep_ensemble(
        sac_net,
        {"manning_scale": n_sc, "width_scale": w_sc, "bed_offset": b_off},
        duration=6 * 3600.0,
        sample_interval=900.0,
        backend="cuda",
        scheme="second",
    )
    indiv_steps: list[int] = []
    for i in range(16):
        ri = venant.sweep_ensemble(
            sac_net,
            {"manning_scale": [n_sc[i]], "width_scale": [w_sc[i]], "bed_offset": [b_off[i]]},
            duration=6 * 3600.0,
            sample_interval=900.0,
            backend="cuda",
            scheme="second",
        )
        indiv_steps.append(int(ri.steps))
    med_ind = float(np.median(indiv_steps))
    out["bathymetry_perturbed_16ens_dt_drag"] = {
        "members": 16,
        "bed_offset_range_m": [-0.75, 0.75],
        "width_scale_range": [0.75, 1.35],
        "manning_scale_range": [0.7, 1.5],
        "shared_steps": int(ens16.steps),
        "median_individual_steps": med_ind,
        "min_individual_steps": int(min(indiv_steps)),
        "max_individual_steps": int(max(indiv_steps)),
        "step_overhead_pct": float((ens16.steps - med_ind) / med_ind * 100.0),
    }
    print("[Bathy 16-ens dt-drag]:", json.dumps(out["bathymetry_perturbed_16ens_dt_drag"]), flush=True)
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--venant-lib", type=Path, required=True)
    parser.add_argument("--stream-probe-bin", type=Path, required=True)
    parser.add_argument("--lisflood-bin", type=Path, required=True)
    parser.add_argument("--venant-ritter-bin", type=Path, required=True)
    parser.add_argument("--sacramento-bundle", type=Path, required=True)
    parser.add_argument("--willamette-bundle", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args()

    cpu_threads = _allocated_cpus()
    res: dict[str, Any] = {"allocated_cpu_threads": cpu_threads}
    res["numa_vectorization_and_triad"] = collect_numa_vectorization_and_triad(args.venant_lib, args.stream_probe_bin)
    res["ncu_dram_counters"] = run_ncu_dram_counter_probe()
    res["nsys_profiles"] = run_nsys_lisflood_and_m1_m4_profiles(
        args.lisflood_bin, args.venant_ritter_bin, args.sacramento_bundle
    )
    res["upgraded_field_and_packing_l40s"] = run_upgraded_field_l40s_and_packing_checks(
        args.sacramento_bundle, args.willamette_bundle
    )
    res["epyc_extended_cpu_scaling"] = run_epyc_extended_cpu_scaling(cpu_threads)

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Wrote {args.out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
