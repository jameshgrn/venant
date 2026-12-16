# Venant hillclimb results

**Stopped at convergence after 20 experiments.** Both full comparisons passed the hard gates on local commit `8b922f7c7c74312a86813fd21324e2e40c779682` on `feat/hillclimb-diff`. The solver exceeded the 1.80× accuracy goal on both machines. It fell short of the speed, regime, derivative and total score targets for mastery.

## Baseline and final measurements

Timings are in milliseconds. GPU rows show device time. The remaining timing rows show wall time. Ratios and scores use the locked evaluator. A dash means the baseline or platform lacks that measurement.

| Measure | M3 Max v0 | M3 Max final | Dual L40S v0 | Dual L40S final |
|:---|---:|---:|---:|---:|
| Total points | 0.000 | 179.760 | 0.000 | 196.493 |
| Speed | 1.0000× | 1.4646× | 1.0000× | 1.7197× |
| Accuracy | 1.0000× | 1.8692× | 1.0000× | 1.8695× |
| Regimes / 40 | 0 | 30 | 0 | 30 |
| Differentiation / 75 | 0 | 49.047 | 0 | 49.71 |
| W1 · 262k cells | 215.94 | 231.51 | 50.23 | 51.69 |
| W2 · branched 4k | 140.55 | 152.04 | 70.88 | 79.03 |
| W3 · CPU branched 32k | 546.34 | 578.48 | 278.32 | 202.51 |
| W4 · 256 members | 233.36 | 189.17 | 114.22 | 54.44 |
| W4 · GPU | 151.32 | 167.79 | 50.59 | 41.23 |
| W5 · warm start 4k | 146.55 | 4.69 | 199.96 | 5.32 |
| W6 · CUDA 2.1M | — | — | 221.31 | 227.01 |
| W7 · 512 members | — | — | 196.27 | 79.85 |
| W7 · GPU | — | — | 64.56 | 54.86 |
| A1 · Bernoulli stage error (mm) | 20.741 | 5.396 | 20.733 | 5.396 |
| A1 · relative discharge error (%) | 0.9440 | 0.5916 | 0.9455 | 0.5916 |
| A2 · simple wave RMSE (mm) | 6.884 | 3.696 | 6.884 | 3.696 |
| A3 · Ritter RMSE (mm) | 22.623 | 23.149 | 22.623 | 23.150 |
| A4 · coarse junction error | 0.0086515 | 0.0087256 | 0.0086514 | 0.0087256 |
| D4 · VJP / forward | — | 4.429 | — | 3.900 |
| D4 · relative L2 difference | — | 0.0009188 | — | 0.0009085 |

## Changes and limits

- Native backwater integration and direct tree continuity produced the largest speed gains. CPU tiles cache primitive states. Metal uses smaller threadgroups on small grids. W1 and W2 took longer than v0 on both platforms. W3 on the M3 and W6 on River also slowed.
- Python broadcasts sweep parameters into packed arrays. The native sweep dispatch splits equal-layout ensembles of four or more across two CUDA devices when available. Shards have separate CFL clocks. Members within a shard still share a clock and error handling. R7 passed the specified isolation example.
- Wet subcritical ports use characteristics when admissible. Dry and supercritical cases use bounded fluxes or a conservative virtual pool. R1 missed the mainstem discharge tolerance and R3 retained too much tributary water. Both ran to completion.
- The inviscid scheme balances discharge and Bernoulli head across section changes. Uniform rectangular stencils use quadratic reconstruction near smooth crests. Bernoulli and wave errors decreased while Ritter and junction errors rose slightly.
- Both integration orders support checkpointed vector–Jacobian products on CPU, Metal, CUDA and CUDA FP64. The API exposes all 12 input partials and transposes spatial gauge interpolation. The native loss callback and optional Torch bridge retain trajectories. The optional JAX custom VJP recomputes its primal during the backward call.
- For wetting and drying, Python projects a negative initial area to zero only for zero discharge and a magnitude at most the section area at 10⁻⁵ m depth. The pullback takes half the derivative at zero. Gradients at switching surfaces are convention-dependent.
- D5 reduced bed RMSE from 0.3571 to 0.3549 m in the locked inversion, below the 15% scoring threshold. Neither GPU reached a VJP below three forward solves.

## Evidence and stopping rule

The [ledger](ledger.jsonl) records 12 kept and 8 reverted experiments. All R1–R8 and D1–D6 checks executed by iteration 10. Iterations 1–16 have scores on both platforms. For iteration 17 the locked runner reported a permission denial before returning a job ID. The VPN was connected. Remote work stopped until the user authorized a fresh attempt. River scores for 17–20 are absent. Only the Metal host code and ledger changed between the last dual-platform candidate and iteration 20.

The convergence check used the active Metal comparisons during that interruption. Deltas are relative to the most recent kept candidate. The +0.465 gain passed the +0.3 keep threshold while remaining below +0.5. No CUDA gain is inferred from a missing measurement.

| Experiment | Hypothesis | Metal change | Decision |
|---:|:---|---:|:---|
| 17 | Share station metadata and interpolation across sweep members | -0.826 | reverted |
| 18 | Use smaller threadgroups for small grids | +0.465 | kept |
| 19 | Share one halo per RK threadgroup | -3.537 | reverted |
| 20 | Reduce the CFL maximum within one SIMD group | -3.008 | reverted |

River job 9574 restored dual-platform verification. A broader check then exposed a legacy CLI expectation. The last commit aligned the bundle schema and CLI test with supercritical warning behavior. Both platforms were measured again. [Job 9575 manifest](/Users/jakegearon/projects/venant/bench-results/river_hillclimb/venant-hc-20261216T002312Z-8b922f7c7c/CODE_MANIFEST.json) records a clean final commit with two L40S devices confirmed in the CUDA receipt. The evaluator counted 1,493 AVX-512 ZMM references. The River output checksums passed.

All 36 iteration receipt hashes matched the ledger. Six local CTests, 100 selected Python tests, and three optional bridge tests passed. Ruff and ty passed locally. The full River evaluator ran CPU and CUDA CTests and its selected Python checks. The 32-byte FP32 and 64-byte FP64 cell layouts, locked harness files and paper tree were verified. No push or pull request was made.

- [Metal receipt](final_receipt_metal.json) · SHA-256 `5ec993ce286cc23e2cbac18a5df65d6414a7d13f08027b728242eaed938d4b88`
- [Dual L40S receipt](final_receipt_river_2xl40s.json) · SHA-256 `ad0632216ad39de1ee17840ce2c96229b54b8ab77b016300c60f6e39db4c8f9c`

## Changed files

The inventory covers changes since `hillclimb-v0`. The two receipts and this summary remain uncommitted so HEAD identifies the measured code.

### Modified

```text
/Users/jakegearon/projects/venant/CMakeLists.txt
/Users/jakegearon/projects/venant/README.md
/Users/jakegearon/projects/venant/benchmarks/hillclimb/ledger.jsonl
/Users/jakegearon/projects/venant/include/venant/c_api.h
/Users/jakegearon/projects/venant/include/venant/model.hpp
/Users/jakegearon/projects/venant/include/venant/muscl.hpp
/Users/jakegearon/projects/venant/include/venant/physics.hpp
/Users/jakegearon/projects/venant/python/venant/__init__.py
/Users/jakegearon/projects/venant/python/venant/_bundle.py
/Users/jakegearon/projects/venant/python/venant/_core.py
/Users/jakegearon/projects/venant/python/venant/_diagnostics.py
/Users/jakegearon/projects/venant/python/venant/_ensemble.py
/Users/jakegearon/projects/venant/python/venant/_hydraulics.py
/Users/jakegearon/projects/venant/src/c_api.cpp
/Users/jakegearon/projects/venant/src/cpu.cpp
/Users/jakegearon/projects/venant/src/cuda.cu
/Users/jakegearon/projects/venant/src/metal.mm
/Users/jakegearon/projects/venant/src/model.cpp
/Users/jakegearon/projects/venant/src/solver.metal
/Users/jakegearon/projects/venant/tests/test_cli_and_mcp.py
/Users/jakegearon/projects/venant/tests/test_diagnostics.py
/Users/jakegearon/projects/venant/tests/test_ensemble.py
/Users/jakegearon/projects/venant/tests/test_hydraulics.py
/Users/jakegearon/projects/venant/tests/test_python_api.py
/Users/jakegearon/projects/venant/tests/verification.cpp
```

### Added

```text
/Users/jakegearon/projects/venant/benchmarks/hillclimb/SUMMARY.md
/Users/jakegearon/projects/venant/benchmarks/hillclimb/final_receipt_metal.json
/Users/jakegearon/projects/venant/benchmarks/hillclimb/final_receipt_river_2xl40s.json
/Users/jakegearon/projects/venant/include/venant/adjoint.hpp
/Users/jakegearon/projects/venant/include/venant/device_pullback.hpp
/Users/jakegearon/projects/venant/include/venant/device_record.hpp
/Users/jakegearon/projects/venant/include/venant/tangent.hpp
/Users/jakegearon/projects/venant/python/venant/_adjoint.py
/Users/jakegearon/projects/venant/python/venant/autodiff.py
/Users/jakegearon/projects/venant/src/adjoint.cpp
/Users/jakegearon/projects/venant/tests/test_adjoint.py
/Users/jakegearon/projects/venant/tests/test_autodiff.py
```
