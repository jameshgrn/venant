# Venant Round 2 & Claude Opus Review Hardening (`hillclimb-v1` $\to$ `971ac4e`)

**Completed after 23 autonomous experiments + Linux `WorkerPool` fix + Claude Opus review hardening (`971ac4e`)** on `feat/hillclimb-diff`. Full hardware comparisons passed every hard gate and regression floor, including all eight all-regime tests (`40/40`), batched multi-event VJPs (`10/10`), and `15×` tighter 2nd-order junction gradients (`d2` `1.00e-3 -> 6.36e-5`). Against the locked `v1` baselines, M3 Max Metal gained **`+23.649` points** (`67.12/85` differentiability) and UNC River Dual-L40S + EPYC gained **`+37.325` points** (`68.48/85` differentiability, SLURM job `9597`).

## What changed in Round 2

- **Batched multi-event & dual-GPU adjoints (`venant.ensemble_vjp`).** Transposes interpolated off-center gauges per network, packs disjoint GPU events, and returns `tuple[VJPResult, ...]` (forward outputs + 12 parameter gradients) in input order. On CUDA, two persistent device workers balance batches of `M >= 4` events across both L40S GPUs by cumulative cell count. In `D7`, batched bed gradients matched 16 individual GPU solves with `0.0` measured relative difference at **`12.879×` speedup on M3 Max Metal (`1.488 s -> 0.1155 s`)** and **`14.733×` speedup on Dual L40S (`0.7221 s -> 0.0490 s`)**.
- **Device-resident GPU checkpoint replay.** Metal and CUDA retain 24-step checkpoints in device memory up to `512 MiB` per trajectory, skipping inactive source/storage partials and computing pressure-correction pullbacks directly (`W8` `4,032`-cell 2nd-order VJP: `200.56 -> 156.75 ms` on Metal, `90.30 -> 77.88 ms` on L40S; `D4` `vjp/forward` ratio `3.50×` Metal / `3.45×` L40S). Four-lane `Dual<T, 4>` register tangents (`Trial 5`) spilled VGPRs (`384 ms` Metal / `115 ms` L40S) and were reverted in favor of scalar field-scheduled pullbacks.
- **Courant ceiling & $C^1$ Sweby-TVD / equilibrium slope limiters.** CPU, Metal, CUDA, and the discrete adjoint use a 2nd-order Courant ceiling of `0.45` on uniform stencils (`0.40` across mixed-spacing neighbors). Sign-preserving van Albada head/discharge limiting on inviscid section changes and a globally $C^1$ Sweby-TVD rough-channel limiter (`hydraulic_slope`, clipping opposite-sign extrema with quadratic tangency across $l = 0, r = 0$) lowered `A1` stage error to `4.712 mm` (`0.465%` steady $Q$ error) while cutting `D2` 2nd-order junction finite-difference error `15×` (`1.00e-3 -> 6.36e-5`).
- **Concurrency, CUDA device affinity, & autodiff hardening (`57f2eb7`, `971ac4e`).** Apple Silicon defaults to performance-core count (`hw.perflevel0.logicalcpu`); Linux queries `sched_getaffinity`, separates caller/worker `parked` flags with a `262,144`-pause spin window (`W3 = 112.68 ms` on EPYC, `2.03×` faster than `v1`), respawns cleanly after `fork()`, and captures tile exceptions. CUDA `Trajectory` records `cuda_device` with an RAII device guard across threads/GPUs, `venant_partition_trace` rejects partitions cutting links or junctions, `warm_start` leaves perched zero-flow tributaries at exact `0` depth, and `torch_solve` / `jax_solve` enforce first-order-only checks and immutable `Case` snapshots.

## Measurements (`v0` $\to$ `v1` $\to$ Final `57f2eb7`)

Times are milliseconds unless marked otherwise. Lower errors and times are better.

### M3 Max · Metal and ARM CPU ([final_receipt_metal.json](final_receipt_metal.json))

| Measure | `v0` | `v1` | Final (`57f2eb7`) |
|---|---:|---:|---:|
| Accuracy relative to `v0` (×) | 1.0000 | 1.8692 | **2.0196** |
| `W1` 262K cells (ms) | 215.94 | 235.52 | **230.50** |
| `W2` 4K tree (ms) | 140.55 | 152.17 | **151.85** |
| `W3` 32K CPU (ms) | 546.34 | 472.04 | **343.61** |
| `W4` 256 runs (ms) | 233.36 | 192.16 | **189.30** |
| `W5` Warm start (ms) | 146.55 | 4.74 | **4.87** |
| `W8` 4K VJP (ms) | — | 200.56 | **156.75** |
| `A1` stage (mm) | 20.741 | 5.396 | **4.712** |
| `A1` discharge (%) | 0.944 | 0.592 | **0.465** |
| `A2` wave (mm) | 6.884 | 3.696 | **3.731** |
| `A3` Ritter (mm) | 22.623 | 23.149 | **23.517** |
| `A4` junction | 0.00865 | 0.00873 | **0.00852** |
| Regime points (`r1..r8`) | 0 / 40 | 40 / 40 | **40 / 40** |
| Differentiability points (`d1..d7`) | 0.000 | 52.662 | **62.316 / 85** |
| `D4` VJP / forward ratio | — | 4.346× | **3.501×** |
| `D5` inversion (s) / post. bed RMSE (m) | — | 2.738 / 0.0523 | **2.574 / 0.0584** |
| `D7` batched VJP points / speedup | — | 0.0 / — | **10.0 / 12.879×** |

Against `v1`: overall speed **`1.0330×`**, CPU speed **`1.1000×`**, accuracy **`1.0612×`**, differentiability **`67.119 / 85`** (`D2` `6.36e-5`), Round-2 score **`+23.649` points**.

### UNC River · Dual NVIDIA L40S GPUs and EPYC 9275F ([final_receipt_river_2xl40s.json](final_receipt_river_2xl40s.json), SLURM Job `9597`)

| Measure | `v0` | `v1` | Final (`57f2eb7`) |
|---|---:|---:|---:|
| Accuracy relative to `v0` (×) | 1.0000 | 1.8695 | **2.0199** |
| `W1` 262K cells (ms) | 50.23 | 52.09 | **47.57** |
| `W2` 4K tree (ms) | 70.88 | 79.03 | **75.63** |
| `W3` 32K CPU (ms) | 278.32 | 228.48 | **106.21** |
| `W4` 256 runs (ms) | 114.22 | 56.61 | **52.57** |
| `W5` Warm start (ms) | 199.96 | 5.30 | **5.29** |
| `W6` 2M cells (ms) | 221.31 | 222.20 | **215.20** |
| `W7` 512 runs (ms) | 196.27 | 85.91 | **79.88** |
| `W8` 4K VJP (ms) | — | 90.30 | **77.88** |
| `A1` stage (mm) | 20.733 | 5.396 | **4.712** |
| `A1` discharge (%) | 0.945 | 0.592 | **0.465** |
| `A2` wave (mm) | 6.884 | 3.696 | **3.731** |
| `A3` Ritter (mm) | 22.623 | 23.150 | **23.517** |
| `A4` junction | 0.00865 | 0.00873 | **0.00852** |
| Regime points (`r1..r8`) | 0 / 40 | 40 / 40 | **40 / 40** |
| Differentiability points (`d1..d7`) | 0.000 | 54.353 | **63.782 / 85** |
| `D4` VJP / forward ratio | — | 3.893× | **3.452×** |
| `D5` inversion (s) / post. bed RMSE (m) | — | 1.532 / 0.0552 | **1.219 / 0.0475** |
| `D7` batched VJP points / speedup | — | 0.0 / — | **10.0 / 14.733×** |

Against `v1`: overall speed **`1.1883×`**, single-GPU speed **`1.0543×`**, CPU speed **`2.0276×`** (`112.68 ms`), accuracy **`1.0612×`**, differentiability **`68.480 / 85`** (`D2` `6.71e-5`), Round-2 score **`+37.325` points**.

## Modified and added files (`hillclimb-v1` $\to$ `HEAD`)

- `/Users/jakegearon/projects/venant/CMakeLists.txt`
- `/Users/jakegearon/projects/venant/AGENTS.md`
- `/Users/jakegearon/projects/venant/HANDOVER.md`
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
