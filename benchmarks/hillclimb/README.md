# `venant` Multi-Axis Hillclimb Harness

Tamper-proof evaluation harness for autonomous optimization across **Speed**, **Accuracy**, and **Differentiability + All-Regime Physics** on Apple Silicon Metal and multicore CPUs.

## Quick Commands

```sh
# Full scored evaluation compared against frozen baseline_v0.json:
uv run --no-sync python benchmarks/hillclimb/evaluate.py \
  --compare benchmarks/hillclimb/baseline_v0.json \
  --output bench-results/hillclimb_latest.json

# Fast smoke evaluation during inner-loop debugging (fewer timing repeats):
uv run --no-sync python benchmarks/hillclimb/evaluate.py \
  --compare benchmarks/hillclimb/baseline_v0.json --quick
```

## Scoreboard Architecture

1. **Hard Invariant Gates (`hard_gates.all_passed` must be `true`)**:
   - `readonly_zones`: Verifies `paper/` matches `feat/venant-baseline` and `benchmarks/hillclimb/evaluate.py` matches `baseline_v0.json`'s `evaluator_sha256`.
   - `cell_32b_budget`: Verifies `sizeof(Cell<float>) == 32` (`CELL_DTYPE.itemsize == 64` in FP64 host ABI).
   - `build_test_lint`: Builds CMake Release targets, passes `ctest -L cpu`, `ctest -L metal`, targeted Python core tests, `ruff check`, and `ty check`.
   - `c_property_and_mass`: Verifies machine/Kahan lake-at-rest and volume conservation across a branched compound-storage wet/dry Y-junction on CPU FP64 and Metal FP32+Kahan.
   - `cuda_source_sync`: Ensures `src/cuda.cu` stays present and free of namespace regressions.
2. **Axis 1 — Speed (`speed_points = 100 * ln(S_speed)`)**:
   - Weighted geometric mean of wall-clock speedups for fixed physical durations across 5 workloads:
     - `w1_metal_2nd_262k_s` (28%): 262,144-cell Metal 2nd-order compound river corridor.
     - `w2_metal_2nd_branched_4k_s` (20%): 63-reach 4,032-cell Metal 2nd-order tributary tree.
     - `w3_cpu_2nd_branched_32k_s` (20%): 63-reach 32,256-cell multicore CPU FP64 2nd-order tree.
     - `w4_ensemble_256_delta_wall_s` (20%): 256-member heterogeneous looped-delta `sweep_ensemble` end-to-end wall time.
     - `w5_warm_start_4k_s` (12%): Steady GVF `warm_start()` on 63-reach 4,032-cell network.
3. **Axis 2 — Accuracy (`accuracy_points = 100 * ln(S_accuracy)`)**:
   - Weighted geometric mean of error reductions (`err_v0 / err_cur`) across:
     - `a1_bernoulli_2nd_stage_err_m` (30%) & `a1_bernoulli_2nd_q_rel_err` (15%): Exact non-prismatic Bernoulli steady flow across smooth Venturi + steep smooth bridge constriction.
     - `a2_simple_wave_stage_rmse_m` (25%): Exact pre-shock nonlinear simple wave via characteristics.
     - `a3_ritter_stage_rmse_m` (10%): Exact Ritter dry-bed dam-break wetting wave.
     - `a4_junction_coarse_err` (20%): Asymmetric compound split-rejoin reversal loop (`12` vs `192` cells/reach).
4. **Axis 3 — `X` = All-Regime + Differentiable (`x_points_delta`, up to `+115` pts)**:
   - `x_regime` (`40` pts): 8 dry-tributary, supercritical-junction, mudflat-port-drying, ensemble-fault-isolation, and regime-transition-continuity cases on CPU + Metal.
   - `x_differentiable` (`75` pts): Directional finite-difference checks on 1st-order compound+lateral, 2nd-order 3-way junction, and wet/dry thin-film friction; Metal 4,032-cell VJP parity and `vjp/forward` runtime ratio; 512-parameter (`256 bed + 256 manning`) L-BFGS-B bathymetry+roughness inversion; and `Network.vjp` / `venant.value_and_grad` API surface.
