#!/usr/bin/env python3
"""Tamper-proof Round-2 (`hillclimb-v1`) multi-platform evaluation harness for `venant`.

Supports both:
  - `--platform metal` (Apple Silicon M3 Max Metal GPU + ARM multicore CPU)
  - `--platform cuda`  (UNC River Dual NVIDIA L40S GPUs + Dual-Socket AVX-512 EPYC CPU via SLURM)

DO NOT MODIFY THIS FILE DURING HILLCLIMBING.
`baseline_v1.json` and `baseline_river_2xl40s_v1.json` store the SHA-256 digest of this evaluator.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys
import time
from typing import Any, Literal

import numpy as np
from scipy.optimize import brentq, minimize

import venant

REPO_ROOT = Path(__file__).resolve().parents[2]
EVALUATOR_PATH = Path(__file__).resolve()
GRAVITY = 9.80665
BASELINE_BRANCH = "feat/venant-baseline"
LOCK_TAG = "hillclimb-v1"
PlatformName = Literal["metal", "cuda"]


def _detect_platform(requested: str) -> PlatformName:
    if requested == "metal":
        return "metal"
    if requested == "cuda":
        return "cuda"
    return "metal" if sys.platform == "darwin" else "cuda"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _run_cmd(args: list[str], *, timeout: float = 240.0, cwd: Path | None = None) -> tuple[bool, str, float]:
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            args,
            cwd=cwd or REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        dt = time.perf_counter() - t0
        out = (proc.stdout + "\n" + proc.stderr).strip()
        return proc.returncode == 0, out[-2500:], dt
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, f"Command failed/timed out ({exc}): {' '.join(args)}", time.perf_counter() - t0


def _python_runner_prefix() -> list[str]:
    if os.environ.get("VENANT_DIRECT_PYTHON") == "1":
        return [sys.executable]
    return ["uv", "run", "--no-sync", "python"]


# ---------------------------------------------------------------------------
# Reusable Network Builders
# ---------------------------------------------------------------------------


def _build_corridor_network(n_cells: int, *, dx: float = 25.0) -> venant.Network:
    idx = np.arange(n_cells, dtype=np.float64)
    x = (idx + 0.5) * dx
    slope = 1.2e-4
    bed = slope * (n_cells * dx - x) + 0.25 * np.sin(2.0 * np.pi * x / 5000.0)
    width = 140.0 + 25.0 * np.sin(2.0 * np.pi * x / 8000.0)
    side_slope = 1.5 + 0.4 * np.cos(2.0 * np.pi * x / 6500.0)
    storage_depth = np.full(n_cells, 5.5, dtype=np.float64)
    storage_slope = np.full(n_cells, 6.0, dtype=np.float64)
    depth0 = 4.8 + 0.2 * np.cos(2.0 * np.pi * x / 9000.0)
    net = venant.Network()
    net.add_reach(
        "corridor",
        dx=dx,
        bed=bed,
        width=width,
        side_slope=side_slope,
        manning=0.028,
        storage_depth=storage_depth,
        storage_slope=storage_slope,
        initial_stage=bed + depth0,
        initial_discharge=950.0,
    )
    net.add_pulse_boundary(
        "corridor",
        "left",
        "discharge",
        base=950.0,
        amplitude=450.0,
        start=60.0,
        duration=1200.0,
    )
    net.add_pulse_boundary(
        "corridor",
        "right",
        "stage",
        base=float(bed[-1] + 4.8),
        amplitude=0.35,
        start=120.0,
        duration=1200.0,
    )
    for frac in (0.1, 0.3, 0.5, 0.7, 0.9):
        net.add_gauge(f"g_{int(frac * 100)}", "corridor", frac * n_cells * dx)
    return net


def _build_binary_tree_network(levels: int, cells_per_reach: int, *, dx: float = 40.0) -> venant.Network:
    """Build a balanced binary tributary tree of `(2**levels - 1)` reaches converging to `r_1`."""
    net = venant.Network()
    n_reaches = (1 << levels) - 1
    reach_len = cells_per_reach * dx
    slope = 2.0e-4

    dn_elev: dict[int, float] = {1: 0.0}
    for k in range(1, n_reaches + 1):
        depth_level = int(math.floor(math.log2(k)))
        up_elev = dn_elev[k] + slope * reach_len
        left_child = 2 * k
        right_child = 2 * k + 1
        if left_child <= n_reaches:
            dn_elev[left_child] = up_elev
            dn_elev[right_child] = up_elev

        scale = 0.72**depth_level
        w0 = max(14.0, 120.0 * scale)
        idx = np.arange(cells_per_reach, dtype=np.float64)
        s = (idx + 0.5) * dx
        bed = up_elev - slope * s + 0.06 * np.sin(2.0 * np.pi * s / max(reach_len, 200.0))
        width = w0 * (1.0 + 0.08 * np.cos(2.0 * np.pi * s / max(reach_len, 200.0)))
        h0 = max(1.8, 4.2 * (0.85**depth_level))
        leaf_q = 28.0
        n_leaves_sub = 1 << (levels - 1 - depth_level)
        q0 = leaf_q * n_leaves_sub
        net.add_reach(
            f"r_{k}",
            dx=dx,
            bed=bed,
            width=width,
            side_slope=1.2,
            manning=0.030,
            storage_depth=h0 + 0.8,
            storage_slope=4.0,
            initial_stage=bed + h0,
            initial_discharge=q0,
        )

    for k in range(1, (1 << (levels - 1))):
        net.add_junction(f"r_{2 * k}", "right", f"r_{2 * k + 1}", "right", f"r_{k}", "left")

    for k in range(1 << (levels - 1), n_reaches + 1):
        phase = float(k - (1 << (levels - 1))) * 90.0
        net.add_pulse_boundary(
            f"r_{k}",
            "left",
            "discharge",
            base=28.0,
            amplitude=22.0,
            start=60.0 + (phase % 900.0),
            duration=1800.0,
        )

    outlet_bed = float(dn_elev[1])
    net.add_pulse_boundary(
        "r_1",
        "right",
        "stage",
        base=outlet_bed + 4.3,
        amplitude=0.75,
        start=0.0,
        duration=2400.0,
    )
    for k in (1, 2, 3, min(4, n_reaches), n_reaches):
        net.add_gauge(f"g_{k}", f"r_{k}", 0.5 * reach_len)
    return net


def _build_looped_delta_network(cells_per_reach: int = 64, *, dx: float = 60.0) -> venant.Network:
    """11-reach looped tidal delta network with split/rejoin islands and lateral inflow."""
    L = cells_per_reach * dx
    s = (np.arange(cells_per_reach, dtype=np.float64) + 0.5) * dx
    slope = 8.0e-5

    node_z = {
        "n_out": -4.0,
        "n_j6": -4.0 + slope * L,
        "n_j5": -4.0 + 2.0 * slope * L,
        "n_j4": -4.0 + 3.0 * slope * L,
        "n_j3": -4.0 + 3.15 * slope * L,
        "n_j2": -4.0 + 4.15 * slope * L,
        "n_j1": -4.0 + 5.15 * slope * L,
        "n_in1": -4.0 + 6.15 * slope * L,
        "n_in2": -4.0 + 6.15 * slope * L,
        "n_t3": -4.0 + 2.0 * slope * L,
    }
    specs = [
        ("in1", "n_in1", "n_j1", 75.0, 260.0),
        ("in2", "n_in2", "n_j1", 55.0, 140.0),
        ("mid1", "n_j1", "n_j2", 120.0, 400.0),
        ("loopA", "n_j2", "n_j3", 70.0, 220.0),
        ("loopB", "n_j2", "n_j4", 65.0, 180.0),
        ("subA1", "n_j3", "n_j5", 55.0, 150.0),
        ("cross", "n_j3", "n_j4", 35.0, 70.0),
        ("subB1", "n_j4", "n_j5", 85.0, 250.0),
        ("out1", "n_j5", "n_j6", 135.0, 400.0),
        ("trib3", "n_t3", "n_j6", 40.0, 60.0),
        ("out2", "n_j6", "n_out", 160.0, 460.0),
    ]
    net = venant.Network()
    eta0 = 1.25
    for name, up_n, dn_n, w, q0 in specs:
        z_up = node_z[up_n]
        z_dn = node_z[dn_n]
        bed = z_up + (z_dn - z_up) * (s / L)
        net.add_reach(
            name,
            dx=dx,
            bed=bed,
            width=w * (1.0 + 0.06 * np.sin(2.0 * np.pi * s / L)),
            side_slope=1.5,
            manning=0.026,
            storage_depth=4.8,
            storage_slope=5.0,
            initial_stage=np.maximum(eta0, bed + 2.2),
            initial_discharge=q0,
        )

    net.add_junction("in1", "right", "in2", "right", "mid1", "left")
    net.add_junction("mid1", "right", "loopA", "left", "loopB", "left")
    net.add_junction("loopA", "right", "subA1", "left", "cross", "left")
    net.add_junction("loopB", "right", "cross", "right", "subB1", "left")
    net.add_junction("subA1", "right", "subB1", "right", "out1", "left")
    net.add_junction("out1", "right", "trib3", "right", "out2", "left")

    net.add_pulse_boundary("in1", "left", "discharge", base=260.0, amplitude=180.0, start=120.0, duration=2400.0)
    net.add_pulse_boundary("in2", "left", "discharge", base=140.0, amplitude=90.0, start=300.0, duration=2200.0)
    net.add_pulse_boundary("trib3", "left", "discharge", base=60.0, amplitude=50.0, start=200.0, duration=1800.0)
    t_tide = np.linspace(0.0, 3600.0, 37, dtype=np.float64)
    eta_tide = 1.25 + 0.85 * np.sin(2.0 * np.pi * t_tide / 2400.0)
    net.add_series_boundary("out2", "right", "stage", times=t_tide, values=eta_tide)
    net.add_lateral_pulse("mid1", base=15.0, amplitude=20.0, start=300.0, duration=1800.0, name="runoff")

    for rname in ("mid1", "loopA", "cross", "subB1", "out2"):
        net.add_gauge(f"g_{rname}", rname, 0.5 * L)
    return net


# ---------------------------------------------------------------------------
# 1. Hard Invariant Gates
# ---------------------------------------------------------------------------


def run_hard_gates(
    platform: PlatformName,
    build_dir: Path,
    baseline: dict[str, Any] | None,
    *,
    quick: bool = False,
) -> dict[str, Any]:
    gates: dict[str, Any] = {}
    has_git = (REPO_ROOT / ".git").exists()

    # Gate 1: Immutable Paper-1 sources & baseline receipts untouched
    ok_paper = True
    out_paper = ""
    ok_lock = True
    paper_sources = [
        "paper/arxiv/venant_arxiv.tex",
        "paper/arxiv/references.bib",
        "paper/arxiv/venant_arxiv.bbl",
        "paper/arxiv/fig_ensemble_ablation.pdf",
        "paper/arxiv/fig_external_competitors.pdf",
        "paper/arxiv/fig_observed_rivers.pdf",
        "paper/arxiv/fig_scaling_roofline.pdf",
        "paper/joss/paper.md",
        "paper/joss/paper.bib",
    ]
    if has_git:
        ok_paper, out_paper, _ = _run_cmd(["git", "diff", "--quiet", BASELINE_BRANCH, "--", *paper_sources])
        has_tag, _, _ = _run_cmd(["git", "rev-parse", "--verify", "--quiet", LOCK_TAG])
        if has_tag:
            ok_lock, _, _ = _run_cmd(
                [
                    "git",
                    "diff",
                    "--quiet",
                    LOCK_TAG,
                    "--",
                    *paper_sources,
                    "benchmarks/hillclimb/baseline_v1.json",
                    "benchmarks/hillclimb/baseline_river_2xl40s_v1.json",
                    "benchmarks/hillclimb/run_river_2xl40s.sh",
                ]
            )
    eval_sha = _sha256_file(EVALUATOR_PATH)
    eval_sha_matches = (
        True if (baseline is None or "evaluator_sha256" not in baseline) else (eval_sha == baseline["evaluator_sha256"])
    )
    ok_eval = ok_lock and eval_sha_matches
    gates["readonly_zones"] = {
        "pass": bool(ok_paper and ok_eval),
        "paper_untouched": ok_paper,
        "evaluator_untouched": ok_eval,
        "evaluator_sha_matches": eval_sha_matches,
        "detail": (
            ""
            if (ok_paper and ok_eval)
            else f"paper_ok={ok_paper}, lock_ok={ok_lock}, sha_ok={eval_sha_matches} ({out_paper})"
        ),
    }

    # Gate 2: Cell<T> 32B GPU / 64B host ABI budget
    cell_64 = venant.CELL_DTYPE.itemsize == 64
    state_16 = venant.STATE_DTYPE.itemsize == 16
    metal_mm_p = REPO_ROOT / "src" / "metal.mm"
    cuda_cu_p = REPO_ROOT / "src" / "cuda.cu"
    metal_txt = metal_mm_p.read_text(encoding="utf-8") if metal_mm_p.exists() else ""
    cuda_txt = cuda_cu_p.read_text(encoding="utf-8") if cuda_cu_p.exists() else ""
    static_32 = ("sizeof(Cell<float>) == 32" in metal_txt) or ("sizeof(Cell<float>) == 32" in cuda_txt)
    gates["cell_32b_budget"] = {
        "pass": bool(cell_64 and state_16 and static_32),
        "cell_fp64_bytes": int(venant.CELL_DTYPE.itemsize),
        "static_assert_32b": static_32,
    }

    # Gate 3: Build + CTest (CPU & Metal/CUDA) + targeted Pytest (including adjoint/autodiff) + Ruff & Ty
    gpu_label = "metal" if platform == "metal" else "cuda"
    bdir_str = str(build_dir)
    ok_build, out_build, dt_build = _run_cmd(["cmake", "--build", bdir_str, "--parallel"], timeout=240.0)
    ok_cpu, out_cpu, dt_cpu = (
        _run_cmd(["ctest", "--test-dir", bdir_str, "-L", "cpu", "--output-on-failure"], timeout=120.0)
        if ok_build
        else (False, "build failed", 0.0)
    )
    ok_gpu_ctest, out_gpu_ctest, dt_gpu_ctest = (
        _run_cmd(["ctest", "--test-dir", bdir_str, "-L", gpu_label, "--output-on-failure"], timeout=120.0)
        if ok_build
        else (False, "build failed", 0.0)
    )
    py_prefix = _python_runner_prefix()
    pytest_filter = "not cuda" if platform == "metal" else "not metal"
    pytest_files = [
        "tests/test_python_api.py",
        "tests/test_compound_storage.py",
        "tests/test_lateral.py",
        "tests/test_ensemble.py",
        "tests/test_hydrography_and_warm_start.py",
        "tests/test_adjoint.py",
        "tests/test_autodiff.py",
    ]
    existing_pytest_files = [f for f in pytest_files if (REPO_ROOT / f).exists()]
    pytest_cmd = [*py_prefix, "-m", "pytest", "-q", "-k", pytest_filter, *existing_pytest_files]
    ok_py, out_py, dt_py = _run_cmd(pytest_cmd, timeout=150.0) if not quick else (True, "skipped in quick mode", 0.0)

    if has_git and os.environ.get("VENANT_SKIP_LINT") != "1":
        ok_ruff, out_ruff, _ = _run_cmd(
            ["uv", "run", "--no-sync", "ruff", "check", "python", "tests", "benchmarks/hillclimb"], timeout=60.0
        )
        ok_ty, out_ty, _ = _run_cmd(["uv", "run", "--no-sync", "ty", "check", "python", "tests"], timeout=60.0)
    else:
        ok_ruff, out_ruff = True, "skipped on remote batch node"
        ok_ty, out_ty = True, "skipped on remote batch node"

    gates["build_test_lint"] = {
        "pass": bool(ok_build and ok_cpu and ok_gpu_ctest and ok_py and ok_ruff and ok_ty),
        "cmake_build": ok_build,
        "ctest_cpu": ok_cpu,
        f"ctest_{gpu_label}": ok_gpu_ctest,
        "pytest_core": ok_py,
        "ruff": ok_ruff,
        "ty": ok_ty,
        "seconds": round(dt_build + dt_cpu + dt_gpu_ctest + dt_py, 3),
        "failure_tail": ""
        if (ok_build and ok_cpu and ok_gpu_ctest and ok_py and ok_ruff and ok_ty)
        else "\n".join(
            s
            for ok, s in (
                (ok_build, out_build),
                (ok_cpu, out_cpu),
                (ok_gpu_ctest, out_gpu_ctest),
                (ok_py, out_py),
                (ok_ruff, out_ruff),
                (ok_ty, out_ty),
            )
            if not ok
        )[-1800:],
    }

    # Gate 4: C-property lake-at-rest & mass conservation on branched compound bathymetry (CPU + GPU)
    gpu_backend: venant.Backend = "metal" if platform == "metal" else "cuda"
    try:
        net = venant.Network()
        for r_idx, name in enumerate(("b1", "b2", "b3")):
            i = np.arange(96, dtype=np.float64)
            bed = 0.4 + 1.1 * np.exp(-(((i - 48.0) / 16.0) ** 2)) + 0.15 * np.cos(0.63 * i + r_idx)
            w = 12.0 + 3.0 * np.sin(0.19 * i + r_idx)
            z_side = 0.8 + 0.25 * np.cos(0.17 * i)
            eta_rest = 2.15
            stg = np.maximum(eta_rest, bed)
            net.add_reach(
                name,
                dx=25.0,
                bed=bed,
                width=w,
                side_slope=z_side,
                manning=0.032,
                storage_depth=1.1,
                storage_slope=4.5,
                initial_stage=stg,
                initial_discharge=0.0,
            )
            net.add_reach_gauges(name)
        net.add_junction("b1", "right", "b2", "right", "b3", "left")
        net.add_wall("b1", "left")
        net.add_wall("b2", "left")
        net.add_wall("b3", "right")

        res_cpu = net.solve(duration=900.0, sample_interval=300.0, backend="cpu", scheme="second")
        res_gpu = net.solve(duration=900.0, sample_interval=300.0, backend=gpu_backend, scheme="second")

        wet_mask = res_cpu.depth[0] > 1e-4
        cpu_drift = float(np.max(np.abs(res_cpu.stage[-1, wet_mask] - 2.15)))
        gpu_drift = float(np.max(np.abs(res_gpu.stage[-1, wet_mask] - 2.15)))
        cpu_q = float(np.max(np.abs(res_cpu.final_discharge)))
        gpu_q = float(np.max(np.abs(res_gpu.final_discharge)))
        ok_lake = (
            cpu_drift < 1e-11
            and cpu_q < 1e-9
            and res_cpu.volume_residual < 1e-11
            and gpu_drift < 5e-5
            and gpu_q < 5e-3
            and res_gpu.volume_residual < 1e-5
        )
        if platform == "cuda":
            res_fp64 = net.solve(duration=900.0, sample_interval=300.0, backend="cuda-fp64", scheme="second")
            fp64_drift = float(np.max(np.abs(res_fp64.stage[-1, wet_mask] - 2.15)))
            ok_lake = ok_lake and (fp64_drift < 1e-11) and (res_fp64.volume_residual < 1e-11)
        gates["c_property_and_mass"] = {
            "pass": bool(ok_lake),
            "cpu_stage_drift_m": cpu_drift,
            "gpu_stage_drift_m": gpu_drift,
            "cpu_vol_residual": float(res_cpu.volume_residual),
            "gpu_vol_residual": float(res_gpu.volume_residual),
        }
    except Exception as exc:
        gates["c_property_and_mass"] = {"pass": False, "error": repr(exc)}

    # Gate 5: CUDA source sync & hardware inventory
    ok_cuda_src = cuda_cu_p.exists() and ("namespace venant" in cuda_txt) and ("hydro::" not in cuda_txt)
    hw_meta: dict[str, Any] = {"pass": bool(ok_cuda_src)}
    if platform == "cuda":
        ok_smi, smi_out, _ = _run_cmd(["nvidia-smi", "--query-gpu=index,name,memory.total", "--format=csv,noheader"])
        gpu_lines = [ln.strip() for ln in smi_out.splitlines() if ln.strip()] if ok_smi else []
        hw_meta["visible_gpu_count"] = len(gpu_lines)
        hw_meta["gpus"] = gpu_lines
        so_path = build_dir / "libvenant_c.so"
        objdump_bin = shutil.which("objdump")
        if objdump_bin and so_path.exists():
            proc_od = subprocess.run([objdump_bin, "-d", str(so_path)], capture_output=True, text=True, check=False)
            if proc_od.returncode == 0:
                hw_meta["zmm_avx512_insns"] = len(re.findall(r"%zmm\d+", proc_od.stdout))
                hw_meta["ymm_avx2_insns"] = len(re.findall(r"%ymm\d+", proc_od.stdout))
                hw_meta["fma_packed_insns"] = len(re.findall(r"\bvfmadd\d+p[sd]\b", proc_od.stdout))
    gates["cuda_and_hardware"] = hw_meta

    gates["all_passed"] = all(v["pass"] for v in gates.values() if isinstance(v, dict) and "pass" in v)
    return gates


# ---------------------------------------------------------------------------
# 2. Axis 1 — Speed Benchmarks (Wall Time for Fixed Physical Work)
# ---------------------------------------------------------------------------


def _median_wall(fn, *, warmups: int = 1, repeats: int = 3) -> tuple[float, Any]:
    last = None
    for _ in range(warmups):
        last = fn()
    times: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        last = fn()
        times.append(time.perf_counter() - t0)
    return float(statistics.median(times)), last


def run_speed_benchmarks(platform: PlatformName, *, quick: bool = False) -> dict[str, Any]:
    rep_fast = 2 if quick else 5
    rep_std = 1 if quick else 3
    gpu_backend: venant.Backend = "metal" if platform == "metal" else "cuda"

    # W1: 262,144-cell GPU 2nd-order corridor
    net_262k = _build_corridor_network(262_144, dx=25.0)
    case_262k = net_262k.to_case()
    t_w1, res_w1 = _median_wall(
        lambda: venant.solve(
            case_262k, duration=900.0, sample_interval=450.0, max_step=60.0, backend=gpu_backend, scheme="second"
        ),
        warmups=1,
        repeats=rep_std,
    )

    # W2: 4,032-cell (63-reach) GPU 2nd-order branched tree (small/medium kernel launch latency)
    net_4k = _build_binary_tree_network(levels=6, cells_per_reach=64, dx=35.0)
    case_4k = net_4k.to_case()
    t_w2, res_w2 = _median_wall(
        lambda: venant.solve(
            case_4k, duration=3600.0, sample_interval=600.0, max_step=60.0, backend=gpu_backend, scheme="second"
        ),
        warmups=1,
        repeats=rep_fast,
    )

    # W3: 32,256-cell (63-reach x 512 cells) Multicore CPU FP64 2nd-order network
    net_32k = _build_binary_tree_network(levels=6, cells_per_reach=512, dx=25.0)
    case_32k = net_32k.to_case()
    t_w3, res_w3 = _median_wall(
        lambda: venant.solve(
            case_32k,
            duration=600.0,
            sample_interval=300.0,
            max_step=60.0,
            backend="cpu",
            scheme="second",
            cpu_threads=0,
        ),
        warmups=1,
        repeats=rep_std,
    )

    # W4: 256-member heterogeneous looped-delta ensemble (outliers spread across both halves to test per-member clocks!)
    net_delta = _build_looped_delta_network(cells_per_reach=48, dx=65.0)
    m_count = 256
    rng = np.random.default_rng(20261215)
    manning_scales = rng.uniform(0.75, 1.35, size=m_count)
    inflow_scales = rng.uniform(0.70, 1.55, size=m_count)
    for idx_out in (0, 1, 128, 129):
        inflow_scales[idx_out] = 2.60
        manning_scales[idx_out] = 0.58
    params_256 = {
        "run_id": [f"m_{i:03d}" for i in range(m_count)],
        "manning_scale": manning_scales.tolist(),
        "inflow_scale": inflow_scales.tolist(),
    }
    t_w4, res_w4 = _median_wall(
        lambda: venant.sweep_ensemble(
            net_delta,
            params_256,
            duration=2400.0,
            sample_interval=600.0,
            max_step=60.0,
            backend=gpu_backend,
            scheme="second",
        ),
        warmups=1,
        repeats=rep_std,
    )

    # W5: Steady GVF warm_start on 63-reach 4,032-cell branched network
    def _run_warm_start() -> venant.Network:
        n_ws = _build_binary_tree_network(levels=6, cells_per_reach=64, dx=35.0)
        n_ws.warm_start()
        return n_ws

    t_w5, _ = _median_wall(_run_warm_start, warmups=1, repeats=rep_std)

    # W8: GPU 4,032-cell 2nd-order VJP wall time (directly rewards device-resident checkpoints & 1-thread/cell pullback)
    vjp_fn = getattr(venant, "case_vjp", None)
    if vjp_fn is not None:
        cot_w8 = np.ones((4, len(case_4k.gauges)), dtype=np.float64)
        t_w8, _ = _median_wall(
            lambda: vjp_fn(
                case_4k,
                duration=900.0,
                sample_interval=300.0,
                cotangent_stage=cot_w8,
                backend=gpu_backend,
                scheme="second",
            ),
            warmups=1,
            repeats=rep_std,
        )
    else:
        t_w8 = 10.0

    out: dict[str, Any] = {
        "w1_gpu_2nd_262k_s": round(t_w1, 6),
        "w1_steps": int(res_w1.steps),
        "w2_gpu_2nd_branched_4k_s": round(t_w2, 6),
        "w2_steps": int(res_w2.steps),
        "w3_cpu_2nd_branched_32k_s": round(t_w3, 6),
        "w3_steps": int(res_w3.steps),
        "w4_ensemble_256_delta_wall_s": round(t_w4, 6),
        "w4_gpu_s": round(float(res_w4.gpu_seconds), 6),
        "w5_warm_start_4k_s": round(t_w5, 6),
        "w8_gpu_vjp_4k_s": round(t_w8, 6),
    }

    if platform == "cuda":
        # W6: 2,097,152-cell 2nd-order corridor on L40S (96 MB L2 + GDDR6 Triad regime)
        net_2m = _build_corridor_network(2_097_152, dx=25.0)
        case_2m = net_2m.to_case()
        t_w6, res_w6 = _median_wall(
            lambda: venant.solve(
                case_2m, duration=300.0, sample_interval=300.0, max_step=60.0, backend="cuda", scheme="second"
            ),
            warmups=1,
            repeats=rep_std,
        )
        # W7: 512-member heterogeneous looped-delta ensemble (outliers spread across BOTH shards 0..255 and 256..511!)
        m512 = 512
        rng2 = np.random.default_rng(20261216)
        ms512 = rng2.uniform(0.75, 1.35, size=m512)
        is512 = rng2.uniform(0.70, 1.55, size=m512)
        for idx_out in (0, 1, 2, 3, 256, 257, 258, 259):
            is512[idx_out] = 2.60
            ms512[idx_out] = 0.58
        params_512 = {
            "run_id": [f"m_{i:03d}" for i in range(m512)],
            "manning_scale": ms512.tolist(),
            "inflow_scale": is512.tolist(),
        }
        t_w7, res_w7 = _median_wall(
            lambda: venant.sweep_ensemble(
                net_delta,
                params_512,
                duration=2400.0,
                sample_interval=600.0,
                max_step=60.0,
                backend="cuda",
                scheme="second",
            ),
            warmups=1,
            repeats=rep_std,
        )
        out["w6_cuda_2nd_2m_s"] = round(t_w6, 6)
        out["w6_steps"] = int(res_w6.steps)
        out["w7_dual_l40s_ensemble_512_wall_s"] = round(t_w7, 6)
        out["w7_gpu_s"] = round(float(res_w7.gpu_seconds), 6)

    return out


# ---------------------------------------------------------------------------
# 3. Axis 2 — Accuracy Benchmarks (Exact Analytical & High-Res Reference)
# ---------------------------------------------------------------------------


def _exact_bernoulli_nonprismatic_error(scheme: venant.Scheme, backend: venant.Backend) -> tuple[float, float]:
    length = 1000.0
    n_cells = 80
    dx = length / n_cells
    x = (np.arange(n_cells, dtype=np.float64) + 0.5) * dx
    q0 = 36.0
    h_out = 2.60

    bed = 0.28 * np.exp(-(((x - 260.0) / 55.0) ** 2))
    bridge_gate = 0.5 * (np.tanh((x - 660.0) / 18.0) - np.tanh((x - 780.0) / 18.0))
    width = 10.0 - 2.4 * np.exp(-(((x - 260.0) / 60.0) ** 2)) - 3.8 * bridge_gate
    b_out = float(width[-1])
    z_out = float(bed[-1])
    e0 = z_out + h_out + (q0 * q0) / (2.0 * GRAVITY * (b_out * h_out) ** 2)

    h_exact = np.empty(n_cells, dtype=np.float64)
    for i in range(n_cells):
        bi = float(width[i])
        zi = float(bed[i])
        hc = (q0 * q0 / (GRAVITY * bi * bi)) ** (1.0 / 3.0)
        h_exact[i] = brentq(
            lambda h: zi + h + (q0 * q0) / (2.0 * GRAVITY * (bi * h) ** 2) - e0,
            hc * 1.0001,
            (e0 - zi) * 1.05,
            xtol=1e-14,
        )

    net = venant.Network()
    net.add_reach(
        "venturi",
        dx=dx,
        bed=bed,
        width=width,
        side_slope=0.0,
        manning=0.0,
        initial_stage=z_out + h_out,
        initial_discharge=q0,
    )
    net.add_pulse_boundary("venturi", "left", "discharge", base=q0)
    net.add_pulse_boundary("venturi", "right", "stage", base=z_out + h_out)
    net.add_reach_gauges("venturi")

    res = net.solve(duration=1800.0, sample_interval=900.0, backend=backend, scheme=scheme)
    sl = slice(2, n_cells - 2)
    stage_exact = bed[sl] + h_exact[sl]
    stage_rmse = float(np.sqrt(np.mean((res.stage[-1, sl] - stage_exact) ** 2)))
    q_rel_rmse = float(np.sqrt(np.mean((res.discharge[-1, sl] - q0) ** 2)) / q0)
    return stage_rmse, q_rel_rmse


def _exact_simple_wave_error(backend: venant.Backend) -> float:
    length = 2000.0
    n_cells = 128
    dx = length / n_cells
    x = (np.arange(n_cells, dtype=np.float64) + 0.5) * dx
    width = 10.0
    h0 = 2.0
    amp = 0.35
    x0 = 650.0
    sigma = 140.0
    t_eval = 110.0

    def h_init(xi: np.ndarray | float) -> np.ndarray | float:
        return h0 + amp * np.exp(-(((xi - x0) / sigma) ** 2))

    c0 = math.sqrt(GRAVITY * h0)
    h_ic = np.asarray(h_init(x), dtype=np.float64)
    u_ic = 2.0 * (np.sqrt(GRAVITY * h_ic) - c0)
    q_ic = width * h_ic * u_ic

    net = venant.Network()
    net.add_reach(
        "wave",
        dx=dx,
        bed=0.0,
        width=width,
        side_slope=0.0,
        manning=0.0,
        initial_stage=h_ic,
        initial_discharge=q_ic,
    )
    net.add_pulse_boundary("wave", "left", "discharge", base=0.0)
    net.add_pulse_boundary("wave", "right", "stage", base=h0)
    net.add_reach_gauges("wave")

    res = net.solve(duration=t_eval, sample_interval=t_eval, max_step=5.0, backend=backend, scheme="second")

    h_true = np.empty(n_cells, dtype=np.float64)
    for i, xi_target in enumerate(x):
        root_xi = brentq(
            lambda xi: xi + (3.0 * math.sqrt(GRAVITY * float(h_init(xi))) - 2.0 * c0) * t_eval - float(xi_target),
            -500.0,
            length + 500.0,
            xtol=1e-14,
        )
        h_true[i] = float(h_init(root_xi))

    sl = slice(8, n_cells - 8)
    return float(np.sqrt(np.mean((res.stage[-1, sl] - h_true[sl]) ** 2)))


def _exact_ritter_error(backend: venant.Backend) -> float:
    length = 1000.0
    n_cells = 128
    dx = length / n_cells
    x = (np.arange(n_cells, dtype=np.float64) + 0.5) * dx
    x_dam = 450.0
    hl = 3.5
    t_eval = 32.0

    h_ic = np.where(x < x_dam, hl, 0.0)
    net = venant.Network()
    net.add_reach(
        "ritter",
        dx=dx,
        bed=0.0,
        width=10.0,
        side_slope=0.0,
        manning=0.0,
        initial_stage=h_ic,
        initial_discharge=0.0,
    )
    net.add_wall("ritter", "left")
    net.add_wall("ritter", "right")
    net.add_reach_gauges("ritter")

    res = net.solve(duration=t_eval, sample_interval=t_eval, max_step=2.0, backend=backend, scheme="second")
    c0 = math.sqrt(GRAVITY * hl)
    xi = (x - x_dam) / t_eval
    h_exact = np.where(
        xi <= -c0,
        hl,
        np.where(xi < 2.0 * c0, ((2.0 * c0 - xi) ** 2) / (9.0 * GRAVITY), 0.0),
    )
    return float(np.sqrt(np.mean((res.stage[-1] - h_exact) ** 2)))


def _junction_loop_coarse_vs_fine_error(gpu_backend: venant.Backend) -> float:
    def build_island(n_per_reach: int) -> venant.Network:
        L = 2400.0
        dx = L / n_per_reach
        s = (np.arange(n_per_reach, dtype=np.float64) + 0.5) * dx
        slope = 1.5e-4
        net = venant.Network()
        specs = [
            ("up", 3.0 * slope * L, 2.0 * slope * L, 70.0, 0.028, 0.0),
            ("north", 2.0 * slope * L, 1.0 * slope * L, 28.0, 0.024, 0.0),
            ("south", 2.0 * slope * L, 1.0 * slope * L, 52.0, 0.032, 6.0),
            ("dn", 1.0 * slope * L, 0.0, 80.0, 0.028, 0.0),
        ]
        for rname, z_u, z_d, w, mn, st_s in specs:
            bed = z_u + (z_d - z_u) * (s / L)
            net.add_reach(
                rname,
                dx=dx,
                bed=bed,
                width=w * (1.0 + 0.1 * np.sin(2.0 * np.pi * s / L)),
                side_slope=1.2,
                manning=mn,
                storage_depth=2.4,
                storage_slope=st_s,
                initial_stage=3.2,
                initial_discharge=0.0,
            )
            net.add_gauge(f"g_{rname}", rname, 0.5 * L)
        net.add_junction("up", "right", "north", "left", "south", "left")
        net.add_junction("north", "right", "south", "right", "dn", "left")
        net.add_pulse_boundary("up", "left", "discharge", base=40.0, amplitude=220.0, start=180.0, duration=1800.0)
        net.add_pulse_boundary("dn", "right", "stage", base=3.2, amplitude=0.95, start=0.0, duration=1500.0)
        return net

    ref = build_island(192).solve(duration=2700.0, sample_interval=150.0, backend="cpu", scheme="second")
    coarse = build_island(12).solve(duration=2700.0, sample_interval=150.0, backend=gpu_backend, scheme="second")
    stage_rmse = float(np.sqrt(np.mean((coarse.stage - ref.stage) ** 2)))
    q_norm_rmse = float(np.sqrt(np.mean((coarse.discharge - ref.discharge) ** 2)) / np.max(np.abs(ref.discharge)))
    return stage_rmse + 0.5 * q_norm_rmse


def run_accuracy_benchmarks(platform: PlatformName) -> dict[str, Any]:
    gpu_backend: venant.Backend = "metal" if platform == "metal" else "cuda"
    bern_stage_cpu, bern_q_cpu = _exact_bernoulli_nonprismatic_error("second", "cpu")
    bern_stage_gpu, bern_q_gpu = _exact_bernoulli_nonprismatic_error("second", gpu_backend)
    bern_1st_cpu, _ = _exact_bernoulli_nonprismatic_error("first", "cpu")
    wave_gpu = _exact_simple_wave_error(gpu_backend)
    ritter_gpu = _exact_ritter_error(gpu_backend)
    junc_err = _junction_loop_coarse_vs_fine_error(gpu_backend)
    return {
        "a1_bernoulli_2nd_stage_err_m": round(0.5 * (bern_stage_cpu + bern_stage_gpu) + 0.2 * bern_1st_cpu, 8),
        "a1_bernoulli_2nd_q_rel_err": round(0.5 * (bern_q_cpu + bern_q_gpu), 8),
        "a1_detail_cpu_2nd_m": round(bern_stage_cpu, 8),
        "a1_detail_cpu_1st_m": round(bern_1st_cpu, 8),
        "a2_simple_wave_stage_rmse_m": round(wave_gpu, 8),
        "a3_ritter_stage_rmse_m": round(ritter_gpu, 8),
        "a4_junction_coarse_err": round(junc_err, 8),
    }


# ---------------------------------------------------------------------------
# 4. Axis 3 — X = All-Regime Non-Crashing Physics + Exact Fast GPU/CPU Adjoint
# ---------------------------------------------------------------------------


def _run_all_regime_suite(platform: PlatformName) -> dict[str, Any]:
    gpu_backend: venant.Backend = "metal" if platform == "metal" else "cuda"
    cases: dict[str, dict[str, Any]] = {}
    pts = 0.0

    # R1: Perched dry tributary connected to wet flowing mainstem 3-way confluence (1800s relaxation)
    try:
        net = venant.Network()
        net.add_reach(
            "main_up", cells=24, dx=40.0, bed=1.0, width=30.0, manning=0.028, initial_stage=4.0, initial_discharge=150.0
        )
        net.add_reach(
            "main_dn", cells=24, dx=40.0, bed=0.8, width=30.0, manning=0.028, initial_stage=4.0, initial_discharge=150.0
        )
        net.add_reach(
            "dry_trib", cells=16, dx=40.0, bed=5.2, width=12.0, manning=0.032, initial_stage=5.2, initial_discharge=0.0
        )
        net.add_junction("main_up", "right", "dry_trib", "right", "main_dn", "left")
        net.add_pulse_boundary("main_up", "left", "discharge", base=150.0)
        net.add_wall("dry_trib", "left")
        net.add_pulse_boundary("main_dn", "right", "stage", base=4.0)
        net.add_gauge("g_dn", "main_dn", 480.0)
        net.add_gauge("g_trib", "dry_trib", 320.0)
        rc = net.solve(duration=1800.0, sample_interval=600.0, backend="cpu", scheme="second")
        rg = net.solve(duration=1800.0, sample_interval=600.0, backend=gpu_backend, scheme="second")
        ok = (
            np.isfinite(rc.stage).all()
            and np.isfinite(rg.stage).all()
            and rc.volume_residual < 1e-8
            and rg.volume_residual < 1e-4
            and abs(float(rc.discharge[-1, 0]) - 150.0) < 1.0
            and abs(float(rc.discharge[-1, 1])) < 1e-4
        )
        cases["r1_dry_tributary_steady"] = {"pass": bool(ok)}
        if ok:
            pts += 5.0
    except Exception as exc:
        cases["r1_dry_tributary_steady"] = {"pass": False, "error": str(exc)[:240]}

    # R2: Flash-flood inflow down an initially dry tributary into a wet 3-way confluence
    try:
        net = venant.Network()
        net.add_reach(
            "m_up", cells=20, dx=40.0, bed=1.0, width=30.0, manning=0.028, initial_stage=3.8, initial_discharge=100.0
        )
        net.add_reach(
            "m_dn", cells=20, dx=40.0, bed=0.8, width=32.0, manning=0.028, initial_stage=3.8, initial_discharge=100.0
        )
        s_t = np.linspace(4.4, 3.9, 16)
        net.add_reach("trib", dx=35.0, bed=s_t, width=14.0, manning=0.030, initial_stage=s_t, initial_discharge=0.0)
        net.add_junction("m_up", "right", "trib", "right", "m_dn", "left")
        net.add_pulse_boundary("m_up", "left", "discharge", base=100.0)
        net.add_series_boundary("trib", "left", "discharge", times=[0.0, 90.0, 900.0], values=[0.0, 45.0, 45.0])
        net.add_pulse_boundary("m_dn", "right", "stage", base=3.8)
        net.add_gauge("g_dn", "m_dn", 400.0)
        rc = net.solve(duration=900.0, sample_interval=150.0, backend="cpu", scheme="second")
        rg = net.solve(duration=900.0, sample_interval=150.0, backend=gpu_backend, scheme="second")
        ok = (
            np.isfinite(rc.stage).all()
            and np.isfinite(rg.stage).all()
            and float(np.max(rc.discharge[:, 0])) > 130.0
            and rc.volume_residual < 1e-6
            and rg.volume_residual < 5e-4
        )
        cases["r2_dry_tributary_flash_inflow"] = {"pass": bool(ok)}
        if ok:
            pts += 5.0
    except Exception as exc:
        cases["r2_dry_tributary_flash_inflow"] = {"pass": False, "error": str(exc)[:240]}

    # R3: Perched wet tributary draining dry into mainstem recession (physical 2400s Manning drainage)
    try:
        net = venant.Network()
        net.add_reach(
            "m_up", cells=20, dx=40.0, bed=0.5, width=30.0, manning=0.028, initial_stage=4.4, initial_discharge=140.0
        )
        net.add_reach(
            "m_dn", cells=20, dx=40.0, bed=0.3, width=32.0, manning=0.028, initial_stage=4.4, initial_discharge=165.0
        )
        bed_t = np.linspace(4.3, 3.3, 16)
        net.add_reach(
            "trib",
            dx=35.0,
            bed=bed_t,
            width=12.0,
            manning=0.025,
            initial_stage=np.maximum(4.4, bed_t + 0.35),
            initial_discharge=25.0,
        )
        net.add_junction("m_up", "right", "trib", "right", "m_dn", "left")
        net.add_series_boundary("m_up", "left", "discharge", times=[0.0, 400.0, 2400.0], values=[140.0, 70.0, 70.0])
        net.add_series_boundary("trib", "left", "discharge", times=[0.0, 200.0, 2400.0], values=[25.0, 0.0, 0.0])
        net.add_series_boundary("m_dn", "right", "stage", times=[0.0, 400.0, 2400.0], values=[4.4, 2.7, 2.7])
        net.add_gauge("g_t", "trib", 450.0)
        rc = net.solve(duration=2400.0, sample_interval=400.0, backend="cpu", scheme="second")
        rg = net.solve(duration=2400.0, sample_interval=400.0, backend=gpu_backend, scheme="second")
        ok = (
            np.isfinite(rc.stage).all()
            and np.isfinite(rg.stage).all()
            and float(rc.depth[-1, 0]) < 0.03
            and rc.volume_residual < 1e-6
        )
        cases["r3_tributary_draining_dry"] = {"pass": bool(ok)}
        if ok:
            pts += 5.0
    except Exception as exc:
        cases["r3_tributary_draining_dry"] = {"pass": False, "error": str(exc)[:240]}

    # R4: Supercritical steep tributary (Fr ~ 1.6) joining subcritical mainstem confluence
    try:
        net = venant.Network()
        net.add_reach(
            "m_up",
            cells=24,
            dx=30.0,
            bed=np.linspace(1.2, 1.0, 24),
            width=35.0,
            manning=0.028,
            initial_stage=4.2,
            initial_discharge=140.0,
        )
        net.add_reach(
            "m_dn",
            cells=24,
            dx=30.0,
            bed=np.linspace(1.0, 0.8, 24),
            width=38.0,
            manning=0.028,
            initial_stage=4.2,
            initial_discharge=200.0,
        )
        bed_st = np.linspace(11.0, 3.8, 24)
        net.add_reach(
            "steep_trib",
            dx=30.0,
            bed=bed_st,
            width=10.0,
            manning=0.014,
            initial_stage=bed_st + 1.05,
            initial_discharge=60.0,
        )
        net.add_junction("m_up", "right", "steep_trib", "right", "m_dn", "left")
        net.add_pulse_boundary("m_up", "left", "discharge", base=140.0)
        net.add_pulse_boundary("steep_trib", "left", "discharge", base=60.0)
        net.add_pulse_boundary("m_dn", "right", "stage", base=4.2)
        net.add_gauge("g_steep", "steep_trib", 300.0)
        net.add_gauge("g_dn", "m_dn", 360.0)
        rc = net.solve(duration=900.0, sample_interval=300.0, backend="cpu", scheme="second")
        rg = net.solve(duration=900.0, sample_interval=300.0, backend=gpu_backend, scheme="second")
        ok = (
            np.isfinite(rc.stage).all()
            and np.isfinite(rg.stage).all()
            and float(rc.froude[-1, 0]) > 1.15
            and abs(float(rc.discharge[-1, 1]) - 200.0) < 5.0
            and rc.volume_residual < 1e-6
        )
        cases["r4_supercritical_tributary_junction"] = {"pass": bool(ok)}
        if ok:
            pts += 5.0
    except Exception as exc:
        cases["r4_supercritical_tributary_junction"] = {"pass": False, "error": str(exc)[:240]}

    # R5: Supercritical single-reach open inflow + free/low-stage supercritical outflow
    try:
        net = venant.Network()
        bed_sc = np.linspace(12.0, 0.0, 40)
        net.add_reach(
            "chute", dx=20.0, bed=bed_sc, width=8.0, manning=0.014, initial_stage=bed_sc + 0.9, initial_discharge=45.0
        )
        net.add_pulse_boundary("chute", "left", "discharge", base=45.0)
        net.add_pulse_boundary("chute", "right", "stage", base=0.55)
        net.add_gauge("mid", "chute", 400.0)
        rc = net.solve(duration=600.0, sample_interval=200.0, backend="cpu", scheme="second")
        rg = net.solve(duration=600.0, sample_interval=200.0, backend=gpu_backend, scheme="second")
        ok = (
            np.isfinite(rc.stage).all()
            and np.isfinite(rg.stage).all()
            and float(rc.froude[-1, 0]) > 1.2
            and abs(float(rc.discharge[-1, 0]) - 45.0) < 1.0
        )
        cases["r5_supercritical_open_ports"] = {"pass": bool(ok)}
        if ok:
            pts += 5.0
    except Exception as exc:
        cases["r5_supercritical_open_ports"] = {"pass": False, "error": str(exc)[:240]}

    # R6: Tidal mudflat open stage port dropping below port bed elevation and re-wetting
    try:
        net = venant.Network()
        bed_tf = np.linspace(1.5, 0.5, 32)
        net.add_reach(
            "flat",
            dx=25.0,
            bed=bed_tf,
            width=25.0,
            manning=0.025,
            initial_stage=np.full(32, 2.0),
            initial_discharge=0.0,
        )
        net.add_wall("flat", "left")
        t_s = [0.0, 600.0, 1200.0, 1800.0]
        eta_s = [2.0, 0.10, 0.10, 2.1]
        net.add_series_boundary("flat", "right", "stage", times=t_s, values=eta_s)
        net.add_gauge("port_g", "flat", 775.0)
        rc = net.solve(duration=1800.0, sample_interval=300.0, backend="cpu", scheme="second")
        rg = net.solve(duration=1800.0, sample_interval=300.0, backend=gpu_backend, scheme="second")
        ok = (
            np.isfinite(rc.stage).all()
            and np.isfinite(rg.stage).all()
            and float(np.min(rc.depth[:, 0])) < 0.35
            and float(rc.stage[-1, 0]) > 1.8
            and rc.volume_residual < 1e-6
        )
        cases["r6_tidal_mudflat_port_drying"] = {"pass": bool(ok)}
        if ok:
            pts += 5.0
    except Exception as exc:
        cases["r6_tidal_mudflat_port_drying"] = {"pass": False, "error": str(exc)[:240]}

    # R7: Ensemble fault & CFL isolation (15 healthy runs + 1 extreme dry/transcritical member)
    try:
        nets: list[venant.Network] = []
        for idx in range(16):
            n_i = venant.Network()
            b_i = np.linspace(2.0, 0.0, 24)
            if idx == 7:
                n_i.add_reach(
                    "r", dx=40.0, bed=b_i, width=20.0, manning=0.015, initial_stage=b_i + 0.3, initial_discharge=120.0
                )
                n_i.add_pulse_boundary("r", "left", "discharge", base=5.0)
                n_i.add_pulse_boundary("r", "right", "stage", base=-1.5)
            else:
                q_base = 50.0 + 3.0 * idx
                n_i.add_reach(
                    "r", dx=40.0, bed=b_i, width=20.0, manning=0.028, initial_stage=b_i + 2.5, initial_discharge=q_base
                )
                n_i.add_pulse_boundary("r", "left", "discharge", base=q_base)
                n_i.add_pulse_boundary("r", "right", "stage", base=2.5)
            n_i.add_gauge("mid", "r", 480.0)
            nets.append(n_i)
        ens = venant.solve_ensemble(nets, duration=600.0, sample_interval=200.0, backend=gpu_backend, scheme="second")
        solo_0 = nets[0].solve(duration=600.0, sample_interval=200.0, backend=gpu_backend, scheme="second")
        diff_0 = float(np.max(np.abs(ens.results[0].stage - solo_0.stage)))
        ok = np.isfinite(ens.results[0].stage).all() and np.isfinite(ens.results[15].stage).all() and diff_0 < 1e-4
        cases["r7_ensemble_fault_isolation"] = {"pass": bool(ok), "healthy_parity_diff_m": diff_0}
        if ok:
            pts += 5.0
    except Exception as exc:
        cases["r7_ensemble_fault_isolation"] = {"pass": False, "error": str(exc)[:240]}

    # R8: Smoothness of scalar loss across wet -> transcritical -> dry tributary bed scan
    try:
        losses: list[float] = []
        z_offsets = np.linspace(0.0, 3.6, 15)
        for dz in z_offsets:
            net = venant.Network()
            net.add_reach(
                "m_up",
                cells=16,
                dx=40.0,
                bed=1.0,
                width=28.0,
                manning=0.028,
                initial_stage=3.8,
                initial_discharge=110.0,
            )
            net.add_reach(
                "m_dn",
                cells=16,
                dx=40.0,
                bed=0.8,
                width=30.0,
                manning=0.028,
                initial_stage=3.8,
                initial_discharge=125.0,
            )
            b_t = np.linspace(1.6 + dz, 1.0 + dz, 12)
            stg_t = np.maximum(3.8, b_t)
            q_t = 15.0 if dz < 2.2 else 0.0
            net.add_reach(
                "trib", dx=40.0, bed=b_t, width=12.0, manning=0.022, initial_stage=stg_t, initial_discharge=q_t
            )
            net.add_junction("m_up", "right", "trib", "right", "m_dn", "left")
            net.add_pulse_boundary("m_up", "left", "discharge", base=110.0)
            net.add_pulse_boundary("trib", "left", "discharge", base=q_t)
            net.add_pulse_boundary("m_dn", "right", "stage", base=3.8)
            net.add_gauge("g_dn", "m_dn", 320.0)
            res = net.solve(duration=600.0, sample_interval=200.0, backend="cpu", scheme="second")
            losses.append(float(np.mean((res.stage - 3.85) ** 2)))
        arr = np.asarray(losses, dtype=np.float64)
        ok = len(arr) == 15 and bool(np.isfinite(arr).all()) and float(np.max(np.abs(np.diff(arr)))) < 0.25
        cases["r8_regime_transition_continuity"] = {"pass": bool(ok)}
        if ok:
            pts += 5.0
    except Exception as exc:
        cases["r8_regime_transition_continuity"] = {"pass": False, "error": str(exc)[:240]}

    return {"score": round(pts, 3), "max_score": 40.0, "cases": cases}


def _grad_accuracy_points(rel_err: float, *, full_tol: float, zero_tol: float, max_pts: float) -> float:
    if not math.isfinite(rel_err) or rel_err >= zero_tol:
        return 0.0
    if rel_err <= full_tol:
        return max_pts
    frac = (math.log10(zero_tol) - math.log10(rel_err)) / (math.log10(zero_tol) - math.log10(full_tol))
    return float(max_pts * min(1.0, max(0.0, frac)))


def _clone_case(case: venant.Case) -> venant.Case:
    return venant.Case(
        cells=case.cells.copy(),
        initial=case.initial.copy(),
        links=case.links.copy(),
        ports=case.ports.copy(),
        junctions=case.junctions.copy(),
        boundaries=case.boundaries.copy(),
        gauges=case.gauges.copy(),
        gauge_positions=case.gauge_positions.copy(),
        boundary_samples=case.boundary_samples.copy(),
        sources=case.sources.copy(),
    )


def _check_directional_case_vjp(
    case: venant.Case,
    *,
    duration: float,
    sample_interval: float,
    scheme: venant.Scheme,
    backend: venant.Backend,
    eps: float = 1e-6,
    seed: int = 42,
) -> tuple[float, dict[str, float]]:
    case_vjp_fn = getattr(venant, "case_vjp", None)
    if case_vjp_fn is None:
        return math.inf, {}

    rng = np.random.default_rng(seed)
    fwd0 = venant.solve(case, duration=duration, sample_interval=sample_interval, backend=backend, scheme=scheme)
    w_stg = rng.standard_normal(fwd0.stage.shape)
    w_q = 0.02 * rng.standard_normal(fwd0.discharge.shape)
    w_fa = 0.05 * rng.standard_normal(fwd0.final_area.shape)
    w_fq = 0.01 * rng.standard_normal(fwd0.final_discharge.shape)

    def scalar_loss(c_in: venant.Case) -> float:
        r = venant.solve(c_in, duration=duration, sample_interval=sample_interval, backend=backend, scheme=scheme)
        return float(
            np.sum(w_stg * r.stage)
            + np.sum(w_q * r.discharge)
            + np.sum(w_fa * r.final_area)
            + np.sum(w_fq * r.final_discharge)
        )

    vjp = case_vjp_fn(
        case,
        duration=duration,
        sample_interval=sample_interval,
        cotangent_stage=w_stg,
        cotangent_discharge=w_q,
        cotangent_final_area=w_fa,
        cotangent_final_discharge=w_fq,
        backend=backend,
        scheme=scheme,
    )

    checks: list[tuple[str, str, str, np.ndarray, float]] = [
        ("bed", "cells", "bed", np.asarray(vjp.d_bed, dtype=np.float64), 0.15),
        ("manning", "cells", "manning", np.asarray(vjp.d_manning, dtype=np.float64), 0.003),
        ("width", "cells", "width", np.asarray(vjp.d_width, dtype=np.float64), 1.0),
        ("initial_area", "initial", "area", np.asarray(vjp.d_initial_area, dtype=np.float64), 1.0),
    ]
    if len(case.boundary_samples) > 0:
        checks.append(
            (
                "boundary_samples",
                "boundary_samples",
                "value",
                np.asarray(vjp.d_boundary_samples, dtype=np.float64),
                1.0,
            )
        )
    if len(case.sources) > 0:
        checks.append(("source_base", "sources", "base", np.asarray(vjp.d_source_base, dtype=np.float64), 0.5))

    field_errs: dict[str, float] = {}
    for label, arr_attr, col, grad_vec, scale in checks:
        direction = rng.standard_normal(len(grad_vec)) * scale
        c_plus = _clone_case(case)
        c_minus = _clone_case(case)
        getattr(c_plus, arr_attr)[col] += eps * direction
        getattr(c_minus, arr_attr)[col] -= eps * direction
        fd_dir = (scalar_loss(c_plus) - scalar_loss(c_minus)) / (2.0 * eps)
        ad_dir = float(np.dot(grad_vec, direction))
        denom = max(abs(fd_dir), abs(ad_dir), 1e-10)
        field_errs[label] = abs(ad_dir - fd_dir) / denom

    worst = max(field_errs.values()) if field_errs else math.inf
    return worst, field_errs


def _run_differentiable_suite(platform: PlatformName) -> dict[str, Any]:
    gpu_backend: venant.Backend = "metal" if platform == "metal" else "cuda"
    details: dict[str, Any] = {}
    if not hasattr(venant, "case_vjp") or not hasattr(venant.Network, "vjp"):
        return {
            "implemented": False,
            "score": 0.0,
            "max_score": 85.0,
            "detail": "venant.case_vjp / Network.vjp not yet implemented",
        }

    pts = 0.0

    # D1: 1st-order non-prismatic compound + lateral + series channel directional Taylor check (10 pts)
    try:
        net1 = venant.Network()
        idx = np.arange(32, dtype=np.float64)
        bed1 = 1.6 - 0.03 * idx + 0.08 * np.sin(0.4 * idx)
        w1 = 22.0 + 3.0 * np.cos(0.3 * idx)
        net1.add_reach(
            "ch",
            dx=30.0,
            bed=bed1,
            width=w1,
            side_slope=1.1,
            manning=0.029,
            storage_depth=1.8,
            storage_slope=3.5,
            initial_stage=bed1 + 2.4,
            initial_discharge=65.0,
        )
        net1.add_series_boundary("ch", "left", "discharge", times=[0.0, 150.0, 360.0], values=[65.0, 95.0, 75.0])
        net1.add_series_boundary(
            "ch",
            "right",
            "stage",
            times=[0.0, 180.0, 360.0],
            values=[float(bed1[-1] + 2.4), float(bed1[-1] + 2.65), float(bed1[-1] + 2.5)],
        )
        net1.add_lateral_pulse("ch", base=6.0, amplitude=4.0, start=30.0, duration=240.0, name="lat")
        net1.add_gauge("g1", "ch", 240.0)
        net1.add_gauge("g2", "ch", 720.0)
        err1, fields1 = _check_directional_case_vjp(
            net1.to_case(), duration=360.0, sample_interval=90.0, scheme="first", backend="cpu", eps=1e-6, seed=11
        )
        p1 = _grad_accuracy_points(err1, full_tol=1e-6, zero_tol=2e-2, max_pts=10.0)
        pts += p1
        details["d1_first_order_fd"] = {"worst_rel_err": err1, "fields": fields1, "points": round(p1, 3)}
    except Exception as exc:
        details["d1_first_order_fd"] = {"error": str(exc)[:300], "points": 0.0}

    # D2: 2nd-order 3-way junction reversing network directional Taylor check (15 pts; rewards smooth C1 limiters!)
    try:
        net2 = _build_binary_tree_network(levels=3, cells_per_reach=16, dx=35.0)
        err2, fields2 = _check_directional_case_vjp(
            net2.to_case(), duration=450.0, sample_interval=150.0, scheme="second", backend="cpu", eps=1e-6, seed=23
        )
        p2 = _grad_accuracy_points(err2, full_tol=5e-6, zero_tol=2e-2, max_pts=15.0)
        pts += p2
        details["d2_second_order_junction_fd"] = {"worst_rel_err": err2, "fields": fields2, "points": round(p2, 3)}
    except Exception as exc:
        details["d2_second_order_junction_fd"] = {"error": str(exc)[:300], "points": 0.0}

    # D3: Wetting/drying front + stiff thin-film Manning friction gradient stability (10 pts; tighter full_tol=1e-4)
    try:
        net3 = venant.Network()
        x3 = np.arange(40, dtype=np.float64) * 20.0
        bed3 = 0.0025 * x3
        stg3 = np.maximum(1.15, bed3)
        net3.add_reach(
            "wd",
            dx=20.0,
            bed=bed3,
            width=12.0,
            side_slope=0.8,
            manning=0.032,
            initial_stage=stg3,
            initial_discharge=0.0,
        )
        net3.add_wall("wd", "left")
        net3.add_wall("wd", "right")
        net3.add_lateral_pulse("wd", base=18.0, start_m=0.0, end_m=120.0, name="in")
        net3.add_gauge("g_wet", "wd", 200.0)
        net3.add_gauge("g_front", "wd", 500.0)
        err3, fields3 = _check_directional_case_vjp(
            net3.to_case(), duration=180.0, sample_interval=60.0, scheme="first", backend="cpu", eps=1e-5, seed=37
        )
        p3 = _grad_accuracy_points(err3, full_tol=1e-4, zero_tol=5e-2, max_pts=10.0)
        pts += p3
        details["d3_wet_dry_thin_film_fd"] = {"worst_rel_err": err3, "fields": fields3, "points": round(p3, 3)}
    except Exception as exc:
        details["d3_wet_dry_thin_film_fd"] = {"error": str(exc)[:300], "points": 0.0}

    # D4: GPU 4,032-cell 2nd-order VJP parity & tight adjoint/forward speed ratio (20 pts; full speed pts at <=1.85x)
    try:
        net4 = _build_binary_tree_network(levels=6, cells_per_reach=64, dx=35.0)
        case4 = net4.to_case()
        t_fwd, fwd4 = _median_wall(
            lambda: venant.solve(case4, duration=900.0, sample_interval=300.0, backend=gpu_backend, scheme="second"),
            warmups=1,
            repeats=3,
        )
        cot_s = np.ones_like(fwd4.stage, dtype=np.float64)
        vjp_fn = getattr(venant, "case_vjp")

        def run_gpu_vjp():
            return vjp_fn(
                case4,
                duration=900.0,
                sample_interval=300.0,
                cotangent_stage=cot_s,
                backend=gpu_backend,
                scheme="second",
            )

        t0 = time.perf_counter()
        vjp_gpu_warm = run_gpu_vjp()
        first_call_s = time.perf_counter() - t0
        if first_call_s > 6.0:
            raise TimeoutError(f"4032-cell VJP took {first_call_s:.2f}s (>6s limit; finite differences forbidden)")
        t_vjp, vjp_gpu = _median_wall(run_gpu_vjp, warmups=0, repeats=3)
        vjp_cpu = vjp_fn(
            case4,
            duration=900.0,
            sample_interval=300.0,
            cotangent_stage=cot_s,
            backend="cpu",
            scheme="second",
        )
        g_m = np.concatenate([np.asarray(vjp_gpu.d_bed), 100.0 * np.asarray(vjp_gpu.d_manning)])
        g_c = np.concatenate([np.asarray(vjp_cpu.d_bed), 100.0 * np.asarray(vjp_cpu.d_manning)])
        rel_diff = float(np.linalg.norm(g_m - g_c) / max(float(np.linalg.norm(g_c)), 1e-12))
        ratio = t_vjp / max(t_fwd, 1e-6)
        _ = vjp_gpu_warm

        parity_pts = _grad_accuracy_points(rel_diff, full_tol=1e-3, zero_tol=5e-2, max_pts=8.0)
        if ratio >= 8.0 or not math.isfinite(ratio):
            speed_pts = 0.0
        elif ratio <= 1.85:
            speed_pts = 12.0
        else:
            speed_pts = 12.0 * (math.log(8.0) - math.log(ratio)) / (math.log(8.0) - math.log(1.85))
        p4 = parity_pts + speed_pts
        pts += p4
        details["d4_gpu_4k_vjp_parity_and_speed"] = {
            "backend": gpu_backend,
            "gpu_vs_cpu_rel_l2": rel_diff,
            "forward_s": round(t_fwd, 5),
            "vjp_s": round(t_vjp, 5),
            "vjp_over_forward_ratio": round(ratio, 3),
            "points": round(p4, 3),
        }
    except Exception as exc:
        details["d4_gpu_4k_vjp_parity_and_speed"] = {"error": str(exc)[:300], "points": 0.0}

    # D5: Nondimensional 2nd-order GPU joint (bed + log_manning) variational L-BFGS-B inversion (15 pts)
    try:
        n_inv = 128
        dx_inv = 50.0
        x_inv = (np.arange(n_inv, dtype=np.float64) + 0.5) * dx_inv
        bed_true = (
            4.0
            - 5.5e-4 * x_inv
            + 0.45 * np.sin(2.0 * np.pi * x_inv / 2200.0)
            - 0.35 * np.exp(-(((x_inv - 3500.0) / 450.0) ** 2))
        )
        n_true = 0.028 + 0.005 * np.cos(2.0 * np.pi * x_inv / 3100.0)
        bed_prior = 4.0 - 5.5e-4 * x_inv
        n_prior = np.full(n_inv, 0.028, dtype=np.float64)

        def make_inv_net(b_arr: np.ndarray, mn_arr: np.ndarray) -> venant.Network:
            net_i = venant.Network()
            net_i.add_reach(
                "r",
                dx=dx_inv,
                bed=b_arr,
                width=45.0,
                side_slope=0.5,
                manning=mn_arr,
                initial_stage=b_arr + 1.8,
                initial_discharge=140.0,
            )
            net_i.add_series_boundary(
                "r", "left", "discharge", times=[0.0, 300.0, 750.0, 1200.0], values=[140.0, 520.0, 520.0, 200.0]
            )
            net_i.add_series_boundary(
                "r",
                "right",
                "stage",
                times=[0.0, 300.0, 750.0, 1200.0],
                values=[
                    float(bed_prior[-1] + 1.8),
                    float(bed_prior[-1] + 3.1),
                    float(bed_prior[-1] + 3.1),
                    float(bed_prior[-1] + 2.0),
                ],
            )
            net_i.add_reach_gauges("r")
            return net_i

        case_true = make_inv_net(bed_true, n_true).to_case()
        obs = venant.solve(case_true, duration=1200.0, sample_interval=150.0, backend="cpu", scheme="second")
        y_stage = obs.stage[1:]
        y_q = obs.discharge[1:]

        base_case = make_inv_net(bed_prior, n_prior).to_case()
        b_scale = 0.40
        n_scale = 0.18
        reg_b = 0.02
        reg_n = 0.08
        val_grad_fn = getattr(venant, "case_value_and_grad")

        def obj_and_grad(u: np.ndarray) -> tuple[float, np.ndarray]:
            b_cur = bed_prior + b_scale * u[:n_inv]
            n_cur = n_prior * np.exp(n_scale * u[n_inv:])
            c_cur = _clone_case(base_case)
            c_cur.cells["bed"] = b_cur
            c_cur.cells["manning"] = n_cur

            def loss_cb(res: venant.Result):
                rs = res.stage[1:] - y_stage
                rq = (res.discharge[1:, ::16] - y_q[:, ::16]) * 0.01
                cs = np.zeros_like(res.stage)
                cq = np.zeros_like(res.discharge)
                cs[1:] = rs
                cq[1:, ::16] = 0.01 * rq
                return 0.5 * float(np.sum(rs * rs) + np.sum(rq * rq)), cs, cq, None, None

            data_loss, vjp_r = val_grad_fn(
                c_cur, loss_cb, duration=1200.0, sample_interval=150.0, backend=gpu_backend, scheme="second"
            )
            gb_u = b_scale * np.asarray(vjp_r.d_bed, dtype=np.float64)
            gn_u = n_scale * n_cur * np.asarray(vjp_r.d_manning, dtype=np.float64)
            du_b = np.diff(u[:n_inv])
            du_n = np.diff(u[n_inv:])
            gb_u[:-1] -= reg_b * du_b
            gb_u[1:] += reg_b * du_b
            gn_u[:-1] -= reg_n * du_n
            gn_u[1:] += reg_n * du_n
            reg_loss = (
                0.5 * reg_b * float(np.sum(du_b * du_b))
                + 0.5 * reg_n * float(np.sum(du_n * du_n))
                + 1e-3 * float(np.sum(u * u))
            )
            return data_loss + reg_loss, np.concatenate([gb_u, gn_u]) + 2e-3 * u

        t_inv0 = time.perf_counter()
        opt = minimize(
            obj_and_grad,
            np.zeros(2 * n_inv, dtype=np.float64),
            method="L-BFGS-B",
            jac=True,
            bounds=[(-4.0, 4.0)] * (2 * n_inv),
            options={"maxiter": 20},
        )
        dt_inv = time.perf_counter() - t_inv0
        bed_est = bed_prior + b_scale * opt.x[:n_inv]
        n_est = n_prior * np.exp(n_scale * opt.x[n_inv:])
        rmse_b0 = float(np.sqrt(np.mean((bed_prior - bed_true) ** 2)))
        rmse_b1 = float(np.sqrt(np.mean((bed_est - bed_true) ** 2)))
        rmse_n0 = float(np.sqrt(np.mean((n_prior - n_true) ** 2)))
        rmse_n1 = float(np.sqrt(np.mean((n_est - n_true) ** 2)))
        red_b = 1.0 - rmse_b1 / rmse_b0
        red_n = 1.0 - rmse_n1 / rmse_n0
        acc_p = 10.0 * min(1.0, max(0.0, (red_b - 0.30) / 0.55)) + 3.0 * min(1.0, max(0.0, (red_n - 0.20) / 0.45))
        spd_p = 2.0 if dt_inv <= 1.2 else (2.0 * max(0.0, (4.0 - dt_inv) / 2.8))
        p5 = float(acc_p + spd_p) if dt_inv < 8.0 else 0.0
        pts += p5
        details["d5_variational_bathymetry_inversion"] = {
            "prior_bed_rmse_m": round(rmse_b0, 4),
            "posterior_bed_rmse_m": round(rmse_b1, 4),
            "bed_rmse_reduction_frac": round(red_b, 4),
            "manning_rmse_reduction_frac": round(red_n, 4),
            "seconds": round(dt_inv, 3),
            "points": round(p5, 3),
        }
    except Exception as exc:
        details["d5_variational_bathymetry_inversion"] = {"error": str(exc)[:300], "points": 0.0}

    # D6: High-level `venant.value_and_grad` + `Network.vjp` API surface (5 pts)
    try:
        has_vg = callable(getattr(venant, "value_and_grad", None))
        net_b = venant.Network()
        net_b.add_reach(
            "r", cells=8, dx=50.0, bed=0.0, width=20.0, manning=0.03, initial_stage=2.5, initial_discharge=30.0
        )
        net_b.add_pulse_boundary("r", "left", "discharge", base=30.0)
        net_b.add_pulse_boundary("r", "right", "stage", base=2.5)
        net_b.add_gauge("g", "r", 200.0)
        vjp_net = net_b.vjp(
            duration=200.0,
            sample_interval=100.0,
            cotangent_stage=np.ones((3, 1), dtype=np.float64),
            backend="cpu",
            scheme="second",
        )
        ok_vg = has_vg and hasattr(vjp_net, "d_bed") and len(vjp_net.d_bed) == 8
        p6 = 5.0 if ok_vg else 0.0
        pts += p6
        details["d6_api_and_bridge"] = {"pass": bool(ok_vg), "points": p6}
    except Exception as exc:
        details["d6_api_and_bridge"] = {"error": str(exc)[:240], "points": 0.0}

    # D7: Batched Multi-Event / Multi-Pass GPU `venant.ensemble_vjp` (10 pts; unlocks 16-event SWOT assimilation in 1 batch!)
    ens_vjp_fn = getattr(venant, "ensemble_vjp", None)
    if callable(ens_vjp_fn):
        try:
            m_ev = 16
            nets_ev: list[venant.Network] = []
            cots_ev: list[np.ndarray] = []
            rng_ev = np.random.default_rng(77)
            for k in range(m_ev):
                nk = _build_binary_tree_network(levels=4, cells_per_reach=16, dx=40.0)
                nets_ev.append(nk)
                cots_ev.append(rng_ev.standard_normal((4, 5)))

            t_seq0 = time.perf_counter()
            solo_vjps = [
                nk.vjp(
                    duration=600.0,
                    sample_interval=200.0,
                    cotangent_stage=ck,
                    backend=gpu_backend,
                    scheme="second",
                )
                for nk, ck in zip(nets_ev, cots_ev)
            ]
            dt_seq = time.perf_counter() - t_seq0

            # Warmup + timed batched GPU ensemble_vjp
            _ = ens_vjp_fn(
                nets_ev,
                duration=600.0,
                sample_interval=200.0,
                cotangent_stage=cots_ev,
                backend=gpu_backend,
                scheme="second",
            )
            t_bat, batch_vjps = _median_wall(
                lambda: ens_vjp_fn(
                    nets_ev,
                    duration=600.0,
                    sample_interval=200.0,
                    cotangent_stage=cots_ev,
                    backend=gpu_backend,
                    scheme="second",
                ),
                warmups=0,
                repeats=3,
            )
            errs_ev = [
                float(
                    np.linalg.norm(np.asarray(bv.d_bed) - np.asarray(sv.d_bed))
                    / max(float(np.linalg.norm(sv.d_bed)), 1e-12)
                )
                for bv, sv in zip(batch_vjps, solo_vjps)
            ]
            max_ev_err = max(errs_ev)
            speedup_ev = dt_seq / max(t_bat, 1e-6)
            p_acc_ev = _grad_accuracy_points(max_ev_err, full_tol=5e-3, zero_tol=1e-1, max_pts=5.0)
            p_spd_ev = 5.0 * min(1.0, max(0.0, (speedup_ev - 1.2) / 2.8))
            p7 = p_acc_ev + p_spd_ev
            pts += p7
            details["d7_batched_ensemble_vjp"] = {
                "max_member_rel_err": max_ev_err,
                "sequential_16_s": round(dt_seq, 4),
                "batched_16_s": round(t_bat, 4),
                "batch_speedup_x": round(speedup_ev, 3),
                "points": round(p7, 3),
            }
        except Exception as exc:
            details["d7_batched_ensemble_vjp"] = {"error": str(exc)[:300], "points": 0.0}
    else:
        details["d7_batched_ensemble_vjp"] = {"implemented": False, "points": 0.0}

    return {"implemented": True, "score": round(pts, 3), "max_score": 85.0, "details": details}


# ---------------------------------------------------------------------------
# 5. Composite Score & Comparison Against Baseline
# ---------------------------------------------------------------------------


def compute_comparison(report: dict[str, Any], baseline: dict[str, Any]) -> dict[str, Any]:
    speed_cur = report["speed"]
    speed_base = baseline["speed"]
    acc_cur = report["accuracy"]
    acc_base = baseline["accuracy"]

    is_cuda = "w7_dual_l40s_ensemble_512_wall_s" in speed_cur and "w7_dual_l40s_ensemble_512_wall_s" in speed_base
    if is_cuda:
        speed_weights = {
            "w1_gpu_2nd_262k_s": 0.16,
            "w2_gpu_2nd_branched_4k_s": 0.14,
            "w3_cpu_2nd_branched_32k_s": 0.16,
            "w4_ensemble_256_delta_wall_s": 0.10,
            "w5_warm_start_4k_s": 0.04,
            "w6_cuda_2nd_2m_s": 0.12,
            "w7_dual_l40s_ensemble_512_wall_s": 0.12,
            "w8_gpu_vjp_4k_s": 0.16,
        }
        single_gpu_keys = ("w1_gpu_2nd_262k_s", "w2_gpu_2nd_branched_4k_s", "w6_cuda_2nd_2m_s")
    else:
        speed_weights = {
            "w1_gpu_2nd_262k_s": 0.24,
            "w2_gpu_2nd_branched_4k_s": 0.20,
            "w3_cpu_2nd_branched_32k_s": 0.20,
            "w4_ensemble_256_delta_wall_s": 0.14,
            "w5_warm_start_4k_s": 0.04,
            "w8_gpu_vjp_4k_s": 0.18,
        }
        single_gpu_keys = ("w1_gpu_2nd_262k_s", "w2_gpu_2nd_branched_4k_s")

    speed_ratios: dict[str, float] = {}
    log_speed = 0.0
    for k, w in speed_weights.items():
        ratio = min(25.0, max(1e-3, float(speed_base[k]) / max(float(speed_cur[k]), 1e-9)))
        speed_ratios[k] = round(ratio, 4)
        log_speed += w * math.log(ratio)
    s_speed = math.exp(log_speed)

    single_gpu_geomean = math.exp(sum(math.log(speed_ratios[k]) for k in single_gpu_keys) / len(single_gpu_keys))
    cpu_speed_x = speed_ratios["w3_cpu_2nd_branched_32k_s"]

    acc_weights = {
        "a1_bernoulli_2nd_stage_err_m": 0.30,
        "a1_bernoulli_2nd_q_rel_err": 0.15,
        "a2_simple_wave_stage_rmse_m": 0.25,
        "a3_ritter_stage_rmse_m": 0.10,
        "a4_junction_coarse_err": 0.20,
    }
    acc_ratios: dict[str, float] = {}
    log_acc = 0.0
    for k, w in acc_weights.items():
        ratio = min(25.0, max(1e-3, float(acc_base[k]) / max(float(acc_cur[k]), 1e-12)))
        acc_ratios[k] = round(ratio, 4)
        log_acc += w * math.log(ratio)
    s_accuracy = math.exp(log_acc)

    s_x_cur = float(report["x_regime"]["score"]) + float(report["x_differentiable"]["score"])
    s_x_base = float(baseline["x_regime"]["score"]) + float(baseline["x_differentiable"]["score"])

    gates_ok = bool(report["hard_gates"]["all_passed"])
    no_speed_regression = (s_speed >= 0.93) and (single_gpu_geomean >= 0.94) and (cpu_speed_x >= 0.80)
    no_acc_regression = s_accuracy >= 0.98
    no_regime_regression = float(report["x_regime"]["score"]) >= float(baseline["x_regime"]["score"])
    eligible = gates_ok and no_speed_regression and no_acc_regression and no_regime_regression

    speed_pts = 100.0 * math.log(s_speed)
    acc_pts = 100.0 * math.log(s_accuracy)
    x_pts = s_x_cur - s_x_base
    total_score = (speed_pts + acc_pts + x_pts) if eligible else -1.0

    return {
        "eligible_to_keep": eligible,
        "hard_gates_passed": gates_ok,
        "no_speed_regression": no_speed_regression,
        "no_accuracy_regression": no_acc_regression,
        "no_regime_regression": no_regime_regression,
        "single_gpu_geomean_x": round(single_gpu_geomean, 4),
        "cpu_speed_x": round(cpu_speed_x, 4),
        "speed_geomean_x": round(s_speed, 4),
        "accuracy_geomean_x": round(s_accuracy, 4),
        "speed_points": round(speed_pts, 3),
        "accuracy_points": round(acc_pts, 3),
        "x_points_delta": round(x_pts, 3),
        "x_raw_score": round(s_x_cur, 3),
        "total_hillclimb_score": round(total_score, 3),
        "speed_ratios": speed_ratios,
        "accuracy_ratios": acc_ratios,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run the venant Round-2 (`hillclimb-v1`) multi-platform evaluation suite."
    )
    parser.add_argument("--platform", choices=("auto", "metal", "cuda"), default="auto")
    parser.add_argument("--build-dir", type=Path, default=Path("build"))
    parser.add_argument("--save-baseline", type=Path, default=None, help="Write baseline JSON receipt to this path.")
    parser.add_argument("--compare", type=Path, default=None, help="Compare against a frozen baseline JSON receipt.")
    parser.add_argument("--output", type=Path, default=None, help="Write full evaluation JSON report to this path.")
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Fewer timing repeats for rapid smoke check (do not use for final commit decisions).",
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    platform = _detect_platform(args.platform)
    build_dir = args.build_dir if args.build_dir.is_absolute() else (REPO_ROOT / args.build_dir)

    baseline_data: dict[str, Any] | None = None
    if args.compare is not None:
        baseline_data = json.loads(args.compare.read_text(encoding="utf-8"))

    gates = run_hard_gates(platform, build_dir, baseline_data, quick=args.quick)
    speed = run_speed_benchmarks(platform, quick=args.quick) if gates["build_test_lint"]["pass"] else {}
    accuracy = run_accuracy_benchmarks(platform) if gates["build_test_lint"]["pass"] else {}
    x_regime = (
        _run_all_regime_suite(platform) if gates["build_test_lint"]["pass"] else {"score": 0.0, "max_score": 40.0}
    )
    x_diff = (
        _run_differentiable_suite(platform) if gates["build_test_lint"]["pass"] else {"score": 0.0, "max_score": 85.0}
    )

    report: dict[str, Any] = {
        "round": "v1",
        "platform": platform,
        "evaluator_sha256": _sha256_file(EVALUATOR_PATH),
        "timestamp_unix": round(time.time(), 3),
        "eval_wall_s": round(time.perf_counter() - t0, 3),
        "quick_mode": bool(args.quick),
        "hard_gates": gates,
        "speed": speed,
        "accuracy": accuracy,
        "x_regime": x_regime,
        "x_differentiable": x_diff,
    }

    if baseline_data is not None and gates["build_test_lint"]["pass"]:
        report["comparison"] = compute_comparison(report, baseline_data)

    if args.save_baseline is not None:
        args.save_baseline.parent.mkdir(parents=True, exist_ok=True)
        args.save_baseline.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(report, indent=2))
    if not gates["all_passed"]:
        return 2
    if "comparison" in report and not report["comparison"]["eligible_to_keep"]:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
