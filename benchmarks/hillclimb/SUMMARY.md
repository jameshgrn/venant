# Venant Round 2

**Converged after 23 scored experiments** on `feat/hillclimb-diff`. The full comparisons at `2b9cb0f91bc62c8dfa311aa607006444397fa315` passed every hard gate and regression floor, including all eight regime tests. Metal gained **23.227 points** and River gained **20.396 points** against the locked v1 baselines. Both earned 10/10 for batched gradients.

## What changed

- **Batched adjoints.** `venant.ensemble_vjp` transposes interpolated gauges, packs disjoint GPU events and returns the forward outputs and 12 gradients in input order. Two persistent CUDA workers balance batches of at least four events by cell count. In D7 the bed gradients matched the 16 individual solves with zero measured relative difference. Speedups were 12.869× on Metal and 14.695× on River.
- **Replay.** Metal and CUDA retain 24-step checkpoints on the GPU up to 512 MiB per trajectory. GPU replay skips inactive partials, groups related derivatives and handles the pressure correction directly. CUDA collects time records once per window. Trial 5's four-lane implementation increased W8 to 384 and 115 ms, so the retained kernels use scalar tangents. The nested recording test covered multiple windows. The host fallback above the cap was not stress-tested.
- **Time steps and slopes.** CPU, Metal, CUDA and the adjoint use a second-order CFL ceiling of 0.45 on unconstrained stencils and 0.40 if a shorter neighbor limits spacing. Sign-preserving head and discharge slopes improve the inviscid constriction. Rough-channel stage and velocity slopes use a van Albada mean scaled by local depth and wave speed.
- **CPU.** Apple defaults to the performance-core count. The Linux pool uses cache-line-separated atomic signals with a short spin before parking. Timing varied considerably. W3 for the same M3 solver took 295 ms at trial 19 and 445 ms at verification. This accounted for most of the drop from +30.640 to +23.227 points. EPYC W3 took 278 ms, up from 228 ms at v1. Its 0.8206× speed ratio cleared the 0.80 floor.

GPU events on one device share the limiting step, with a separate clock derivative per event. Heterogeneous adaptive trajectories can differ from separate solves. Timing and volume statistics describe the device batch. CPU events use independent solves.

## Measurements

Times are milliseconds unless marked otherwise. Lower errors and times are better. The v0 column is historical. The v1 evaluator changed the ensemble outliers and regime calibration, added W8 and D7, and raised the gradient maximum from 75 to 85. A dash marks an unavailable measurement. The cumulative accuracy row uses the five v1 weights on the raw errors.

### M3 Max · Metal and ARM CPU

| Measure | v0 | v1 | Final |
|---|---:|---:|---:|
| Accuracy relative to v0 (×) | 1.0000 | 1.8692 | 2.0196 |
| W1 262K cells (ms) | 215.94 | 235.52 | 229.05 |
| W2 4K tree (ms) | 140.55 | 152.17 | 150.59 |
| W3 32K CPU (ms) | 546.34 | 472.04 | 444.51 |
| W4 256 runs (ms) | 233.36 | 192.16 | 191.28 |
| W5 Warm start (ms) | 146.55 | 4.74 | 5.13 |
| W8 4K VJP (ms) | — | 200.56 | 159.35 |
| A1 stage (mm) | 20.741 | 5.396 | 4.712 |
| A1 discharge (%) | 0.944 | 0.592 | 0.465 |
| A2 wave (mm) | 6.884 | 3.696 | 3.731 |
| A3 Ritter (mm) | 22.623 | 23.149 | 23.517 |
| A4 junction | 0.00865 | 0.00873 | 0.00852 |
| Regime points | 0 | 40 | 40 |
| Differentiability points | 0.000 | 52.662 | 62.185 |
| D2 relative error | — | 0.0003541 | 0.0010049 |
| D3 relative error | — | 0.0058088 | 0.0058088 |
| D4 VJP / forward | — | 4.346 | 3.534 |
| D5 inversion (s) | — | 2.738 | 2.645 |
| D7 points | — | 0.000 | 10.000 |
| D7 batch speedup | — | — | 12.869 |

Against v1, overall speed was 1.0615×, single-GPU speed 1.0194×, CPU speed 1.0619× and accuracy 1.0805×. The total was +23.227 points.

### UNC River · two L40S GPUs and EPYC

| Measure | v0 | v1 | Final |
|---|---:|---:|---:|
| Accuracy relative to v0 (×) | 1.0000 | 1.8695 | 2.0199 |
| W1 262K cells (ms) | 50.23 | 52.09 | 47.55 |
| W2 4K tree (ms) | 70.88 | 79.03 | 75.85 |
| W3 32K CPU (ms) | 278.32 | 228.48 | 278.42 |
| W4 256 runs (ms) | 114.22 | 56.61 | 53.08 |
| W5 Warm start (ms) | 199.96 | 5.30 | 5.29 |
| W6 2M cells (ms) | 221.31 | 222.20 | 214.48 |
| W7 512 runs (ms) | 196.27 | 85.91 | 79.69 |
| W8 4K VJP (ms) | — | 90.30 | 78.02 |
| A1 stage (mm) | 20.733 | 5.396 | 4.712 |
| A1 discharge (%) | 0.945 | 0.592 | 0.465 |
| A2 wave (mm) | 6.884 | 3.696 | 3.731 |
| A3 Ritter (mm) | 22.623 | 23.150 | 23.517 |
| A4 junction | 0.00865 | 0.00873 | 0.00852 |
| Regime points | 0 | 40 | 40 |
| Differentiability points | 0.000 | 54.353 | 63.820 |
| D2 relative error | — | 0.0003541 | 0.0009861 |
| D3 relative error | — | 0.0058088 | 0.0058088 |
| D4 VJP / forward | — | 3.893 | 3.436 |
| D5 inversion (s) | — | 1.532 | 1.218 |
| D7 points | — | 0.000 | 10.000 |
| D7 batch speedup | — | — | 14.695 |

Against v1, overall speed was 1.0324×, single-GPU speed 1.0575×, CPU speed 0.8206× and accuracy 1.0805×. The total was +20.396 points.

## Limits and stopping evidence

The solver fell short of the mastery thresholds for overall and single-GPU speed, gradient scores, D4 and total points. River recorded 1,493 ZMM references and 0 packed FMA instructions. Initial area now dominates the larger junction finite-difference error. The worst wetting-front derivative error remained unchanged, and the wave and Ritter errors rose slightly. The 4K CUDA solve still took longer than the 262K solve. The forward ensemble still shares a time step within each shard. Separating outliers increased Metal W4 from 179 to 250 ms in trial 18.

The [ledger](ledger.jsonl) records 6 keeps and 17 reverts. Trial 1 tested batched VJPs and trial 5 tested resident four-lane replay on both platforms. Trials 14 and 16 retained the batched API and device replay. None of the last four hypotheses gained 0.5 points on an affected platform. Deltas use the most recent retained implementation on each machine. The evaluator assigns −1 when a regression floor fails.

| Trial | Change | Metal Δ | River Δ |
|---|---|---:|---:|
| 20 | Sparse Metal sampling | -2.763 | — |
| 21 | Storage derivative masks | -4.798 | -21.396 |
| 22 | Vectorized depth inversion | -7.480 | -21.396 |
| 23 | Predictor reuse | -3.674 | +0.433 |

The locked runner stopped at the single authentication probe in trial 13, before submission. River work stayed suspended through trial 23. Trials 13–18 have no individual River scores. After access recovered, job 9592 verified the retained solver from trial 19. Trial 20 touched only Metal. Each patch for trials 21–23 matched its archive byte for byte before jobs 9593–9595 ran. The ledger marks these later measurements. Trials 21 and 22 missed River’s CPU floor. Trial 23 added 0.433 points there but lost 3.674 on Metal.

Both [Metal](final_receipt_metal.json) and [River](final_receipt_river_2xl40s.json) receipts are full v1 comparisons. The solver files match the measured commit. Only the ledger and closeout files changed afterward. The locked LocalQ runner submitted job 9592 (`venant-hc-20261216T022808Z-2b9cb0f91b`). Its clean Git manifest and output checksums matched. Local checks included CPU and Metal CTest, targeted pytest including diagnostics, Ruff and ty. River ran CPU and CUDA CTest and targeted pytest. The evaluator, runner, baselines, historical archives and paper were checked against the locked revisions. No changes were pushed.

## Modified and added files

- `/Users/jakegearon/projects/venant/CMakeLists.txt`
- `/Users/jakegearon/projects/venant/benchmarks/hillclimb/SUMMARY.md`
- `/Users/jakegearon/projects/venant/benchmarks/hillclimb/final_receipt_metal.json`
- `/Users/jakegearon/projects/venant/benchmarks/hillclimb/final_receipt_river_2xl40s.json`
- `/Users/jakegearon/projects/venant/benchmarks/hillclimb/ledger.jsonl`
- `/Users/jakegearon/projects/venant/include/venant/adjoint.hpp`
- `/Users/jakegearon/projects/venant/include/venant/c_api.h`
- `/Users/jakegearon/projects/venant/include/venant/device_pullback.hpp`
- `/Users/jakegearon/projects/venant/include/venant/device_record.hpp`
- `/Users/jakegearon/projects/venant/include/venant/model.hpp`
- `/Users/jakegearon/projects/venant/include/venant/muscl.hpp`
- `/Users/jakegearon/projects/venant/python/venant/__init__.py`
- `/Users/jakegearon/projects/venant/python/venant/_adjoint.py`
- `/Users/jakegearon/projects/venant/python/venant/_core.py`
- `/Users/jakegearon/projects/venant/src/adjoint.cpp`
- `/Users/jakegearon/projects/venant/src/c_api.cpp`
- `/Users/jakegearon/projects/venant/src/cpu.cpp`
- `/Users/jakegearon/projects/venant/src/cuda.cu`
- `/Users/jakegearon/projects/venant/src/metal.mm`
- `/Users/jakegearon/projects/venant/src/solver.metal`
- `/Users/jakegearon/projects/venant/tests/test_adjoint.py`
- `/Users/jakegearon/projects/venant/tests/test_python_api.py`
