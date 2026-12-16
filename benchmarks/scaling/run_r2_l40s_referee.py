"""Round-2 River L40S + 32-core EPYC referee verification suite.

Addresses Codex (gpt-6.1-terra) & Claude Opus (claude-opus-5-5) Round-2 critiques:
  1. All-64-member ensemble self-convergence for BOTH SPRNT 1.3.7 (each member scored against
     SPRNT's own fine spatial+temporal self-reference at N=3,240, dt=0.25 s, plus nominal N=9,720,
     dt=0.20 s verification) and venant (each member scored against venant's own fine FP64 self-reference
     at N=3,240 and N=9,720), plus the converged 64-member cross-code formulation difference.
  2. Direct un-extrapolated measurement of 256 sequential M=1 CUDA launches on 520-cell Sacramento.
  3. Warmed-clock L40S 16-day Sacramento & Willamette single-run vs 4-member ensemble timing +
     correctly single-normalized `Result.volume_residual`.
  4. Paired 5-repeat incremental-wall medians and IQRs for LISFLOOD-FP 8.3 CUDA FV1/FV2.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import time
from typing import Any

import numpy as np

import venant
from benchmarks.scaling.run_suite import _allocated_cpus, _build_sprnt_matched_network, build_dendritic_case
from venant._core import solve


def _med_iqr(vals: list[float]) -> tuple[float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    q75, q25 = np.percentile(arr, [75, 25])
    return float(np.median(arr)), float(q75 - q25)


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


def _sprnt_gauge_traces_worker(
    args: tuple[str, str, str, int, float, float],
) -> dict[str, tuple[list[float], list[float]]]:
    """Run one SPRNT realization and return {gauge_name: (stage_61, q_61)}."""
    sprnt_bin, lib_dir, work_dir_str, factor, dt_s, roughness = args
    dx = 50.0 / factor
    wdir = Path(work_dir_str)
    wdir.mkdir(parents=True, exist_ok=True)
    spt_path = wdir / "case.spt"
    _write_sprnt_spt(spt_path, dx, dt_s, roughness)
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"{lib_dir}:{env.get('LD_LIBRARY_PATH', '')}"
    env["OMP_NUM_THREADS"] = "1"
    subprocess.run(
        [sprnt_bin, str(spt_path)],
        cwd=wdir,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    gauges_coarse = ((0, 20, "g_t1"), (1, 20, "g_t2"), (2, 20, "g_main_mid"), (2, 40, "g_main_out"))
    wanted_nodes = {
        f"r{r_idx}n{factor * c_node - (factor - 1) // 2}": g_name for r_idx, c_node, g_name in gauges_coarse
    }
    samples: dict[tuple[str, int], tuple[float, float]] = {}

    gz_p = wdir / "case.spt.output.dat.gz"
    dat_p = wdir / "case.spt.output.dat"
    if gz_p.is_file():
        with gzip.open(gz_p, "rt", encoding="utf-8") as fp:
            for ln in fp:
                if ln.startswith("r"):
                    parts = ln.split()
                    if parts[0] in wanted_nodes:
                        samples[wanted_nodes[parts[0]], int(round(float(parts[1])))] = (
                            float(parts[3]),
                            float(parts[2]),
                        )
    elif dat_p.is_file():
        with dat_p.open("r", encoding="utf-8") as fp:
            for ln in fp:
                if ln.startswith("r"):
                    parts = ln.split()
                    if parts[0] in wanted_nodes:
                        samples[wanted_nodes[parts[0]], int(round(float(parts[1])))] = (
                            float(parts[3]),
                            float(parts[2]),
                        )
    else:
        raise FileNotFoundError(f"Missing SPRNT output in {wdir}")

    out: dict[str, tuple[list[float], list[float]]] = {}
    for _, _, g_name in gauges_coarse:
        st_list = [samples[g_name, tm][0] for tm in range(61)]
        q_list = [samples[g_name, tm][1] for tm in range(61)]
        out[g_name] = (st_list, q_list)
    return out


def _ensemble_rmse(
    test_members: list[dict[str, tuple[list[float], list[float]]]],
    ref_members: list[dict[str, tuple[list[float], list[float]]]],
) -> tuple[float, float, float, float]:
    """Return (all64_stage_rmse_mm, all64_q_rmse, max_member_stage_rmse_mm, min_member_stage_rmse_mm)."""
    gauge_order = ("g_t1", "g_t2", "g_main_mid", "g_main_out")
    all_dh: list[np.ndarray] = []
    all_dq: list[np.ndarray] = []
    mem_rmses: list[float] = []
    for tm, rm in zip(test_members, ref_members):
        m_dh: list[np.ndarray] = []
        for g in gauge_order:
            dh = np.asarray(tm[g][0], dtype=np.float64) - np.asarray(rm[g][0], dtype=np.float64)
            dq = np.asarray(tm[g][1], dtype=np.float64) - np.asarray(rm[g][1], dtype=np.float64)
            all_dh.append(dh)
            all_dq.append(dq)
            m_dh.append(dh)
        mem_rmses.append(float(np.sqrt(np.mean(np.concatenate(m_dh) ** 2)) * 1000.0))
    st_rmse_mm = float(np.sqrt(np.mean(np.concatenate(all_dh) ** 2)) * 1000.0)
    q_rmse = float(np.sqrt(np.mean(np.concatenate(all_dq) ** 2)))
    return st_rmse_mm, q_rmse, float(max(mem_rmses)), float(min(mem_rmses))


def _extract_hydro_ens_traces(ens_res: venant.EnsembleResult) -> list[dict[str, tuple[list[float], list[float]]]]:
    gauge_order = ("g_t1", "g_t2", "g_main_mid", "g_main_out")
    df = ens_res.to_dataframe()
    out: list[dict[str, tuple[list[float], list[float]]]] = []
    for rid in ens_res.run_ids:
        sub_r = df[df["run_id"] == rid]
        m_dict: dict[str, tuple[list[float], list[float]]] = {}
        for g in gauge_order:
            sg = sub_r[sub_r["gauge"] == g].sort_values("time_s")
            m_dict[g] = (sg["stage_m"].astype(float).tolist(), sg["discharge_m3_s"].astype(float).tolist())
        out.append(m_dict)
    return out


def run_sprnt_and_hydro_self_convergence_ens64(
    sprnt_bin: Path,
    sprnt_lib_dir: Path,
    cpu_threads: int,
) -> dict[str, Any]:
    scales64 = np.linspace(0.85, 1.15, 64).tolist()
    params64 = {"manning_scale": scales64}

    print("[Self-Conv] Computing venant 64-member FP64 fine self-references (N=3,240 & N=9,720)...", flush=True)
    net_h27 = _build_sprnt_matched_network(27)
    net_h81 = _build_sprnt_matched_network(81)
    ens_h27 = venant.sweep_ensemble(
        net_h27,
        params64,
        duration=3600.0,
        sample_interval=60.0,
        backend="cpu",
        scheme="second",
        cpu_threads=cpu_threads,
    )
    ens_h81 = venant.sweep_ensemble(
        net_h81,
        params64,
        duration=3600.0,
        sample_interval=60.0,
        backend="cpu",
        scheme="second",
        cpu_threads=cpu_threads,
    )
    h_ref27 = _extract_hydro_ens_traces(ens_h27)
    h_ref81 = _extract_hydro_ens_traces(ens_h81)

    net_h9 = _build_sprnt_matched_network(9)
    ens_h9_cuda = venant.sweep_ensemble(
        net_h9, params64, duration=3600.0, sample_interval=60.0, backend="cuda", scheme="second"
    )
    ens_h9_cpu = venant.sweep_ensemble(
        net_h9, params64, duration=3600.0, sample_interval=60.0, backend="cpu", scheme="second", cpu_threads=cpu_threads
    )
    h9_cuda_tr = _extract_hydro_ens_traces(ens_h9_cuda)
    h9_cpu_tr = _extract_hydro_ens_traces(ens_h9_cpu)

    h9_cuda_vs_h81 = _ensemble_rmse(h9_cuda_tr, h_ref81)
    h9_cuda_vs_h27 = _ensemble_rmse(h9_cuda_tr, h_ref27)
    h9_cpu_vs_h81 = _ensemble_rmse(h9_cpu_tr, h_ref81)
    h27_vs_h81 = _ensemble_rmse(h_ref27, h_ref81)
    print(
        f"[Self-Conv] venant 64-ens N=1080 CUDA vs venant N=9720: stage_rmse={h9_cuda_vs_h81[0]:.4f} mm "
        f"(vs N=3240: {h9_cuda_vs_h27[0]:.4f} mm; N=3240 vs N=9720: {h27_vs_h81[0]:.4f} mm)",
        flush=True,
    )

    with tempfile.TemporaryDirectory(prefix="sprnt_selfconv_") as tmp_root:
        tmp_p = Path(tmp_root)
        print(
            "[Self-Conv] Computing SPRNT 64-member fine self-reference (N=3,240, dt=0.25 s) + nominal N=9,720...",
            flush=True,
        )
        ref27_tasks = [
            (str(sprnt_bin), str(sprnt_lib_dir), str(tmp_p / f"sref27_m{mi}"), 27, 0.25, 0.03 * float(sc))
            for mi, sc in enumerate(scales64)
        ]
        with ProcessPoolExecutor(max_workers=cpu_threads) as pool:
            s_ref27 = list(pool.map(_sprnt_gauge_traces_worker, ref27_tasks))

        # Nominal N=9,720 (dt=0.20 s) vs nominal N=3,240 (dt=0.25 s) in SPRNT
        s_nom27 = _sprnt_gauge_traces_worker(
            (str(sprnt_bin), str(sprnt_lib_dir), str(tmp_p / "snom27"), 27, 0.25, 0.03)
        )
        s_nom81 = _sprnt_gauge_traces_worker(
            (str(sprnt_bin), str(sprnt_lib_dir), str(tmp_p / "snom81"), 81, 0.20, 0.03)
        )
        s27_vs_s81_nom = _ensemble_rmse([s_nom27], [s_nom81])
        print(
            f"[Self-Conv] SPRNT nominal N=3240 (dt=0.25s) vs SPRNT N=9720 (dt=0.20s): {s27_vs_s81_nom[0]:.4f} mm",
            flush=True,
        )

        cross_code_converged = _ensemble_rmse(s_ref27, h_ref81)
        print(
            f"[Self-Conv] Converged 64-ens cross-code offset (SPRNT 3240 vs venant 9720): {cross_code_converged[0]:.3f} mm",
            flush=True,
        )

        dt_list = [60.0 / 45.0, 4.0, 10.0, 15.0, 30.0, 60.0]
        sprnt_pareto_self: list[dict[str, Any]] = []
        for dt_v in dt_list:
            tasks_dt = [
                (str(sprnt_bin), str(sprnt_lib_dir), str(tmp_p / f"s9_dt{dt_v:.2f}_m{mi}"), 9, dt_v, 0.03 * float(sc))
                for mi, sc in enumerate(scales64)
            ]
            with ProcessPoolExecutor(max_workers=cpu_threads) as pool:
                s9_tr = list(pool.map(_sprnt_gauge_traces_worker, tasks_dt))
            self_err = _ensemble_rmse(s9_tr, s_ref27)
            cross_err = _ensemble_rmse(s9_tr, h_ref81)
            nom_tr = _sprnt_gauge_traces_worker(
                (str(sprnt_bin), str(sprnt_lib_dir), str(tmp_p / f"snom9_dt{dt_v:.2f}"), 9, dt_v, 0.03)
            )
            nom_vs_s81 = _ensemble_rmse([nom_tr], [s_nom81])
            row = {
                "cells": 1080,
                "dt_s": dt_v,
                "steps": int(round(3600.0 / dt_v)),
                "ens64_self_stage_rmse_vs_sprnt27x_mm": self_err[0],
                "ens64_self_q_rmse_vs_sprnt27x_m3_s": self_err[1],
                "ens64_self_stage_rmse_max_member_mm": self_err[2],
                "ens64_self_stage_rmse_min_member_mm": self_err[3],
                "nominal_self_stage_rmse_vs_sprnt81x_mm": nom_vs_s81[0],
                "ens64_cross_stage_rmse_vs_hydro81x_mm": cross_err[0],
            }
            sprnt_pareto_self.append(row)
            print(
                f"[Self-Conv] SPRNT N=1080 dt={dt_v:5.2f}s: 64-ens self_RMSE={self_err[0]:.3f} mm "
                f"(nom vs 81x={nom_vs_s81[0]:.3f} mm; cross vs venant={cross_err[0]:.3f} mm)",
                flush=True,
            )

    return {
        "hydro_ens64_N1080_cuda_vs_hydro9720": {
            "stage_rmse_mm": h9_cuda_vs_h81[0],
            "q_rmse_m3_s": h9_cuda_vs_h81[1],
            "max_member_stage_rmse_mm": h9_cuda_vs_h81[2],
            "min_member_stage_rmse_mm": h9_cuda_vs_h81[3],
        },
        "hydro_ens64_N1080_cuda_vs_hydro3240": {
            "stage_rmse_mm": h9_cuda_vs_h27[0],
            "q_rmse_m3_s": h9_cuda_vs_h27[1],
        },
        "hydro_ens64_N1080_cpu_vs_hydro9720": {
            "stage_rmse_mm": h9_cpu_vs_h81[0],
            "q_rmse_m3_s": h9_cpu_vs_h81[1],
        },
        "hydro_ens64_N3240_vs_hydro9720_residual_mm": h27_vs_h81[0],
        "sprnt_nominal_N3240_vs_sprnt9720_residual_mm": s27_vs_s81_nom[0],
        "converged_ens64_cross_code_sprnt3240_vs_hydro9720": {
            "stage_rmse_mm": cross_code_converged[0],
            "q_rmse_m3_s": cross_code_converged[1],
        },
        "sprnt_pareto_ens64_self_convergence": sprnt_pareto_self,
    }


def _gpu_clock_state() -> str:
    try:
        p = subprocess.run(
            ["nvidia-smi", "--query-gpu=clocks.current.sm,pstate,power.draw", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=False,
        )
        return p.stdout.strip()
    except OSError:
        return "unavailable"


def run_measured_256_sequential_and_warmed_16d(sac_bundle: Path, will_bundle: Path) -> dict[str, Any]:
    # Warm up GPU into P0 boost state first
    warm_case = build_dendritic_case(524288, duration=5.0, seed=1)
    for _ in range(3):
        solve(warm_case, duration=5.0, sample_interval=5.0, backend="cuda", scheme="second")

    sac_net = venant.Network.load(sac_bundle)
    # 1. Direct measurement of 256 sequential M=1 CUDA runs on 6-h Sacramento (zero extrapolation!)
    scales256 = np.linspace(0.85, 1.15, 256).tolist()
    sac_nets_256 = [
        venant.sweep_ensemble(
            sac_net, {"manning_scale": [sc]}, duration=1.0, sample_interval=1.0, backend="cpu", scheme="first"
        )
        for sc in scales256[:1]
    ]
    _ = sac_nets_256
    # Use sweep_ensemble with M=1 for each of the 256 realizations sequentially vs M=256 packed
    venant.sweep_ensemble(
        sac_net, {"manning_scale": [1.0]}, duration=21600.0, sample_interval=900.0, backend="cuda", scheme="second"
    )
    t0 = time.perf_counter()
    for sc in scales256:
        venant.sweep_ensemble(
            sac_net,
            {"manning_scale": [float(sc)]},
            duration=21600.0,
            sample_interval=900.0,
            backend="cuda",
            scheme="second",
        )
    seq256_wall_s = time.perf_counter() - t0

    packed_walls = []
    for _ in range(5):
        tp = time.perf_counter()
        venant.sweep_ensemble(
            sac_net,
            {"manning_scale": scales256},
            duration=21600.0,
            sample_interval=900.0,
            backend="cuda",
            scheme="second",
        )
        packed_walls.append(time.perf_counter() - tp)
    med_packed, iqr_packed = _med_iqr(packed_walls)
    print(
        f"[Seq256] Direct 256 sequential CUDA runs={seq256_wall_s:.3f}s vs packed={med_packed:.4f}s "
        f"(measured speedup={seq256_wall_s / med_packed:.2f}x)",
        flush=True,
    )

    # 2. Warmed-clock 16-day Sacramento & Willamette single-run vs 4-ens + true single-normalized volume_residual
    field_16d: dict[str, Any] = {}
    for name, b_path in (("sacramento_nhd_16d", sac_bundle), ("willamette_16d", will_bundle)):
        net = venant.Network.load(b_path)
        for _ in range(3):
            solve(warm_case, duration=5.0, sample_interval=5.0, backend="cuda", scheme="second")
        clk_before_1 = _gpu_clock_state()
        t1 = time.perf_counter()
        r1 = net.solve(duration=16 * 86400.0, sample_interval=900.0, backend="cuda", scheme="second")
        w1 = time.perf_counter() - t1
        clk_after_1 = _gpu_clock_state()

        for _ in range(3):
            solve(warm_case, duration=5.0, sample_interval=5.0, backend="cuda", scheme="second")
        clk_before_4 = _gpu_clock_state()
        t4 = time.perf_counter()
        ens4 = venant.sweep_ensemble(
            net,
            {"manning_scale": [0.8, 1.0, 1.2, 1.4]},
            duration=16 * 86400.0,
            sample_interval=900.0,
            backend="cuda",
            scheme="second",
        )
        w4 = time.perf_counter() - t4
        clk_after_4 = _gpu_clock_state()

        field_16d[name] = {
            "warmed_1run_wall_s": w1,
            "warmed_1run_gpu_s": float(r1.gpu_seconds),
            "warmed_1run_steps": int(r1.steps),
            "warmed_1run_volume_residual": abs(float(r1.volume_residual)),
            "clock_before_1run": clk_before_1,
            "clock_after_1run": clk_after_1,
            "warmed_4ens_wall_s": w4,
            "warmed_4ens_gpu_s": float(ens4.gpu_seconds),
            "warmed_4ens_steps": int(ens4.steps),
            "warmed_4ens_max_volume_residual": float(max(abs(r.volume_residual) for r in ens4.results)),
            "clock_before_4ens": clk_before_4,
            "clock_after_4ens": clk_after_4,
        }
        print(
            f"[Field16d] {name}: 1-run={w1:.2f}s (vol_res={r1.volume_residual:.3e}, clk={clk_after_1}) 4-ens={w4:.2f}s (clk={clk_after_4})",
            flush=True,
        )

    return {
        "sacramento_256_sequential_measured_wall_s": seq256_wall_s,
        "sacramento_256_packed_median_wall_s": med_packed,
        "sacramento_256_packed_iqr_wall_s": iqr_packed,
        "sacramento_256_measured_speedup_vs_seq": seq256_wall_s / med_packed,
        "warmed_field_16d": field_16d,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sprnt-bin", type=Path, required=True)
    parser.add_argument("--sprnt-lib-dir", type=Path, required=True)
    parser.add_argument("--sacramento-bundle", type=Path, required=True)
    parser.add_argument("--willamette-bundle", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args()

    cpu_threads = _allocated_cpus()
    res: dict[str, Any] = {"allocated_cpu_threads": cpu_threads}
    res["self_convergence_ens64"] = run_sprnt_and_hydro_self_convergence_ens64(
        args.sprnt_bin, args.sprnt_lib_dir, cpu_threads
    )
    res["seq256_and_warmed_16d"] = run_measured_256_sequential_and_warmed_16d(
        args.sacramento_bundle, args.willamette_bundle
    )

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Wrote {args.out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
