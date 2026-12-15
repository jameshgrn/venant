# `venant` Multi-Platform Hillclimb Harness (`M3 Max Metal` + `2x River NVIDIA L40S`)

Tamper-proof evaluation harness for autonomous optimization across **Speed**, **Accuracy**, and **Differentiability + All-Regime Physics** on both:
- **Local Apple Silicon (`--platform metal`)**: M3 Max Metal GPU + ARM multicore CPU (`baseline_v0.json`)
- **Remote UNC River SLURM (`--platform cuda`)**: Dual NVIDIA L40S GPUs (`2 x 46 GB`, `sm_89`, `--gres=gpu:l40s:2`) + Dual-Socket AVX-512 AMD EPYC 9275F (`baseline_river_2xl40s_v0.json`)

## Quick Commands

```sh
# 1. Local M3 Max Metal + ARM CPU (~19 s full / ~13 s --quick):
uv run --no-sync python benchmarks/hillclimb/evaluate.py \
  --platform metal \
  --compare benchmarks/hillclimb/baseline_v0.json \
  --output bench-results/hillclimb_latest.json

# 2. Remote UNC River 2x L40S + 32T EPYC 9275F via fail-closed SLURM (~60 s):
./benchmarks/hillclimb/run_river_2xl40s.sh \
  --compare benchmarks/hillclimb/baseline_river_2xl40s_v0.json \
  --output bench-results/hillclimb_river_latest.json
```

## Scoreboard Architecture

1. **Hard Invariant Gates (`hard_gates.all_passed` must be `true`)**:
   - `readonly_zones`: Verifies `paper/` matches `feat/venant-baseline` and `evaluate.py` + frozen baseline receipts match `hillclimb-v0` and `evaluator_sha256`.
   - `cell_32b_budget`: Verifies `sizeof(Cell<float>) == 32` (`CELL_DTYPE.itemsize == 64` in FP64 host ABI).
   - `build_test_lint`: Builds CMake Release targets, passes `ctest -L cpu`, `ctest -L metal` (macOS) or `ctest -L cuda` (Linux `cuda` + `cuda-fp64` 5/5), targeted Python core tests, and local `ruff check` + `ty check`.
   - `c_property_and_mass`: Verifies machine/Kahan lake-at-rest and volume conservation across a branched compound-storage wet/dry Y-junction on CPU FP64, Metal/CUDA FP32+Kahan, and `cuda-fp64`.
   - `cuda_and_hardware`: Tracks `src/cuda.cu` namespace sync, visible GPU inventory (`2 x NVIDIA L40S`), and x86 `%zmm` AVX-512 / FMA disassembly instruction counts on `libvenant_c.so`.
2. **Axis 1 — Speed (`speed_points = 100 * ln(S_speed)`)**:
   - Local M3 Max (`5` workloads): `w1_gpu_2nd_262k_s` (28%), `w2_gpu_2nd_branched_4k_s` (20%), `w3_cpu_2nd_branched_32k_s` (20%), `w4_ensemble_256_delta_wall_s` (20%), `w5_warm_start_4k_s` (12%).
   - River Dual-L40S (`7` workloads): adds `w6_cuda_2nd_2m_s` (2.10M-cell 2nd-order L40S corridor, 14%) and `w7_dual_l40s_ensemble_512_wall_s` (512-member heterogeneous looped-delta ensemble rewarding **2-GPU Dual-L40S sharding**, 18%) alongside 32-thread EPYC AVX-512 CPU (18%).
3. **Axis 2 — Accuracy (`accuracy_points = 100 * ln(S_accuracy)`)**:
   - Exact non-prismatic Bernoulli Venturi + bridge constriction (`45%`), exact pre-shock nonlinear simple wave (`25%`), exact Ritter dry-bed dam break (`10%`), and asymmetric compound split-rejoin reversal convergence (`20%`).
4. **Axis 3 — `X` = All-Regime + Differentiable (`x_points_delta`, up to `+115` pts)**:
   - `x_regime` (`40` pts): 8 dry-tributary, supercritical-junction, mudflat-port-drying, ensemble-fault-isolation, and regime-transition-continuity cases on CPU + GPU.
   - `x_differentiable` (`75` pts): Directional finite-difference checks on 1st-order compound+lateral, 2nd-order 3-way junction, and wet/dry thin-film friction; GPU `4,032`-cell VJP parity and `vjp/forward` runtime ratio; `512`-parameter (`256 bed + 256 manning`) L-BFGS-B bathymetry+roughness inversion; and `Network.vjp` / `venant.value_and_grad` API surface.
