# `venant` Round-2 (`hillclimb-v1`) Multi-Platform Hillclimb Harness (`M3 Max Metal` + `2x River NVIDIA L40S`)

Tamper-proof evaluation harness for Round-2 autonomous optimization across **Single-Grid & Ensemble Speed**, **Fast GPU Adjoints**, **Non-Prismatic & Junction Accuracy**, and **All-Regime Physics** on both:
- **Local Apple Silicon (`--platform metal`)**: M3 Max Metal GPU + ARM multicore CPU (`baseline_v1.json`)
- **Remote UNC River SLURM (`--platform cuda`)**: Dual NVIDIA L40S GPUs (`2 x 46 GB`, `sm_89`, `--gres=gpu:l40s:2`) + Dual-Socket AVX-512 AMD EPYC 9275F (`baseline_river_2xl40s_v1.json`)

*(Round-1 receipts, summary, and 20-experiment ledger are archived in `SUMMARY_round1.md`, `round1_receipt_metal.json`, `round1_receipt_river_2xl40s.json`, and `ledger_round1.jsonl`.)*

## Quick Commands

```sh
# 1. Local M3 Max Metal + ARM CPU (~25 s full / ~14 s --quick):
uv run --no-sync python benchmarks/hillclimb/evaluate.py \
  --platform metal \
  --compare benchmarks/hillclimb/baseline_v1.json \
  --output bench-results/hillclimb_latest.json

# 2. Remote UNC River 2x L40S + 32T EPYC 9275F via fail-closed SLURM (~55 s):
./benchmarks/hillclimb/run_river_2xl40s.sh \
  --compare benchmarks/hillclimb/baseline_river_2xl40s_v1.json \
  --output bench-results/hillclimb_river_latest.json
```

## Round-2 Scoreboard Architecture

1. **Hard Invariant Gates (`hard_gates.all_passed` + Per-Category Speed/Regime Floors)**:
   - `readonly_zones`: Verifies `paper/` matches `feat/venant-baseline` and `evaluate.py`, `run_river_2xl40s.sh`, `baseline_v1.json`, and `baseline_river_2xl40s_v1.json` match `hillclimb-v1` and `evaluator_sha256`.
   - `cell_32b_budget`: Verifies `sizeof(Cell<float>) == 32` (`CELL_DTYPE.itemsize == 64`).
   - `build_test_lint`: Builds CMake Release targets, passes `ctest -L cpu`, `ctest -L metal` / `ctest -L cuda` (`5/5`), targeted Python core + adjoint + autodiff tests, and local `ruff check` + `ty check`.
   - `c_property_and_mass`: Verifies machine/Kahan lake-at-rest and volume conservation across branched compound wet/dry Y-junctions on CPU FP64, Metal/CUDA FP32+Kahan, and `cuda-fp64`.
   - **No-regression floors**: `speed_geomean_x >= 0.97`, `single_gpu_geomean_x >= 0.97` (prevents slowing down `w1`/`w2`/`w6` single-grid GPU runs), `cpu_speed_x >= 0.96`, `accuracy_geomean_x >= 0.98`, and `x_regime.score >= baseline` (`40/40`).
2. **Axis 1 — Speed (`speed_points = 100 * ln(S_speed)`)**:
   - Local M3 Max (`6` workloads): `w1_gpu_2nd_262k_s` (`24%`), `w2_gpu_2nd_branched_4k_s` (`20%`), `w3_cpu_2nd_branched_32k_s` (`20%`), `w8_gpu_vjp_4k_s` (`18%`), `w4_ensemble_256_delta_wall_s` (`14%`, high-CFL outliers in both halves), `w5_warm_start_4k_s` (`4%`).
   - River Dual-L40S (`8` workloads): `w1_gpu_2nd_262k_s` (`16%`), `w3_cpu_2nd_branched_32k_s` (`16%`), `w8_gpu_vjp_4k_s` (`16%`), `w2_gpu_2nd_branched_4k_s` (`14%`), `w6_cuda_2nd_2m_s` (`12%`), `w7_dual_l40s_ensemble_512_wall_s` (`12%`, outliers in both GPU shards), `w4_ensemble_256_delta_wall_s` (`10%`), `w5_warm_start_4k_s` (`4%`).
3. **Axis 2 — Accuracy (`accuracy_points = 100 * ln(S_accuracy)`)**:
   - Non-prismatic Bernoulli Venturi + bridge constriction (`45%`), nonlinear simple wave (`25%`), Ritter dry-bed dam break (`10%`), and asymmetric compound split-rejoin reversal convergence (`20%`).
4. **Axis 3 — `X` = All-Regime (`40` pts) + Differentiable (`85` pts)**:
   - Includes tight `d2` (`5e-6` full tol for smooth $C^1$ limiters), `d3` (`1e-4` full tol for wet/dry thin-film friction), `d4` (`<= 1.85x` GPU `vjp / forward` ratio), `d5` (nondimensional 2nd-order GPU joint `bed + log_manning` L-BFGS-B inversion), and **`d7_batched_ensemble_vjp`** (`10` pts for batched multi-event `venant.ensemble_vjp` on Metal & Dual-L40S).
