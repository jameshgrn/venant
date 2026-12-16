# Autonomous Round-2 Hillclimb Brief (`hillclimb-v1`): `venant` — Speed, Fast GPU Adjoints, Batched `ensemble_vjp`, & Smooth Differentiability (`M3 Max Metal` + `Dual NVIDIA L40S`)

## 1. Context, Dual-Hardware Targets, & Hard Invariants

Round 1 (`hillclimb-v0 -> 8b922f7`, archived in `/Users/jakegearon/projects/venant/benchmarks/hillclimb/SUMMARY_round1.md`) shipped all-regime non-crashing boundaries/junctions (`40/40` on calibrated `r1..r8`), 1.87× moving-water accuracy, native C++ `warm_start`, Dual-L40S 2-shard forward ensembles, and initial checkpointed CPU/Metal/CUDA VJPs + Torch/JAX bridges.

Round 2 (`hillclimb-v1`) starts from that upgraded baseline and targets the **five concrete bottlenecks remaining in `8b922f7`**:
1. **Slow GPU Adjoints (`w8` & `d4`)**: `vjp / forward` is `4.35x` on M3 Max (`0.201 s`) and `3.89x` on L40S (`0.090 s`) due to CPU-host checkpoint copies every 24 steps (`device_record.hpp`) and `16*N` / `8*N` thread-multiplied redundant MUSCL + junction evaluations (`device_pullback.hpp`).
2. **Missing Batched Multi-Event GPU `venant.ensemble_vjp` (`d7`, `0 / 10` pts)**: 16-event / multi-pass SWOT variational assimilation still runs sequential single-case VJPs instead of one batched GPU (and Dual-L40S 2-GPU sharded) forward+adjoint launch.
3. **Single-Grid Forward GPU Speed (`w1`, `w2`, `w6`)**: Round 1 regressed single-GPU forward kernels by `3–10%`; on L40S, `w2` (`4,032` cells = `79.0 ms`) is still **1.52× slower than `262,144` cells (`52.1 ms`)** due to `11,136` kernel launches.
4. **Ensemble Outlier-CFL Drag (`w4`, `w7`) & Linux Multicore CPU Synchronization/FMA (`w3`)**: High-CFL realizations now sit in **both** ensemble halves (`(0,1,128,129)` in `w4`; `(0..3, 256..259)` in `w7`), throttling both GPUs under shared shard `dt`, while `src/cpu.cpp` still executes 6 `std::mutex` + `condition_variable` barriers per $\Delta t$ with `fma_packed_insns == 0` on EPYC.
5. **$C^0$ Slope-Limiter & Wet/Dry Thin-Film Kinks (`d2 = 7.30/15`, `d3 = 3.46/10`)**: Hard boolean switches in `muscl.hpp` and `dry_depth` cutoffs limit 2nd-order junction and wetting-front gradient accuracy.

### Execution Environment & Strictly Forbidden Actions
- **Execution Root**: `/Users/jakegearon/projects/venant`
- **Working Branch**: `feat/hillclimb-diff` (Round-2 harness locked at git tag `hillclimb-v1`).
- **Two Active Hardware Platforms (Use Both!)**:
  1. **Local Inner Loop (~30 s full / ~18 s `--quick`)** — Apple Silicon M3 Max (`Metal` GPU + ARM NEON multicore CPU), scored against `/Users/jakegearon/projects/venant/benchmarks/hillclimb/baseline_v1.json`.
  2. **Remote UNC River Cluster SLURM Outer Loop (~45–55 s)** — **TWO NVIDIA L40S GPUs** (`2 x 46,068 MiB GDDR6`, Ada Lovelace `sm_89`, `96 MB` L2 cache *each* = `192 MB` combined L2, `--gres=gpu:l40s:2`) + Dual-Socket `2 x 24-core` (`96`-thread, AVX-512) AMD EPYC 9275F (`CUDA 13.0`, `g++ 13.3`), scored via `/Users/jakegearon/projects/venant/benchmarks/hillclimb/run_river_2xl40s.sh` against `/Users/jakegearon/projects/venant/benchmarks/hillclimb/baseline_river_2xl40s_v1.json`.
- **Hard Rules**:
  1. **NO GitHub / public git pushes or PRs** (`git push`, `gh pr`, or external publishing are strictly forbidden). Only local git commits on `feat/hillclimb-diff` and bounded `run_river_2xl40s.sh` SLURM staging to `/not_backed_up/jgearon/venant/runs/` are allowed.
  2. **River Cluster Fail-Closed Safety (`river-access` skill)**:
     - Always use `/Users/jakegearon/projects/venant/benchmarks/hillclimb/run_river_2xl40s.sh` (which uses the local `river` and `river_rsync` zsh helpers and submits to SLURM `LocalQ` with `--gres=gpu:l40s:2`).
     - **Never** invoke raw `ssh`, `scp`, `sftp`, or `rsync`, **never** print `$RIVER_PW`, **never** run builds/Python/compute on River's login node, and **never** retry in a loop if `run_river_2xl40s.sh` exits with a connection/auth `STOP` message (avoiding fail2ban).
  3. **Read-Only Sibling Repo**: Never modify `/Users/jakegearon/projects/thalweg`.
  4. **Immutable Files in This Repo (Verified Cryptographically by Gate 1 against `hillclimb-v1` & `feat/venant-baseline`)**:
     - `/Users/jakegearon/projects/venant/paper/` (`0` bytes may change relative to `feat/venant-baseline`).
     - `/Users/jakegearon/projects/venant/benchmarks/hillclimb/evaluate.py` (SHA-256 `9284d0283f9038b460c60a0673b236738cfd1b5f7cd347f6af9210c1f663d583`).
     - `/Users/jakegearon/projects/venant/benchmarks/hillclimb/baseline_v1.json`
     - `/Users/jakegearon/projects/venant/benchmarks/hillclimb/baseline_river_2xl40s_v1.json`
     - `/Users/jakegearon/projects/venant/benchmarks/hillclimb/run_river_2xl40s.sh`
     - Historical Round-1 archives (`baseline_v0.json`, `baseline_river_2xl40s_v0.json`, `round1_receipt_*.json`, `ledger_round1.jsonl`, `SUMMARY_round1.md`).
  5. **32-Byte GPU Cell Budget (Verified by Gate 2)**: `sizeof(venant::Cell<float>) == 32` bytes (`sizeof(VenantCell) == sizeof(venant::Cell<double>) == 64` bytes; `sizeof(venant::State<float>) == 8` bytes). Never bloat `Cell<T>`.
  6. **Zero-Warnings & Clean-Code Discipline**:
     - Always run local Python tools via `uv run --no-sync ...`.
     - Zero warnings across C++/Metal/CUDA builds, `ctest`, `pytest`, `ruff check`, and `ty check`.
     - Replace old code cleanly — no deprecation shims, no commented-out code, no speculative flags.
     - Never run the full multi-minute accuracy-sweep test suite; run targeted `ctest`, targeted `pytest` files (`tests/test_python_api.py`, `tests/test_diagnostics.py`, `tests/test_ensembles.py`, `tests/test_eki.py`, `tests/test_adjoint.py`, `tests/test_autodiff.py`), and the hillclimb evaluators.
     - **macOS Metal Hardware Access**: Run local `ctest -L metal` and `benchmarks/hillclimb/evaluate.py` outside any IOKit-restricted sandbox so `MTLCreateSystemDefaultDevice()` binds to the M3 Max GPU.

---

## 2. Round-2 (`v1`) Dual-Platform Scoreboards & Regression Floors

### A. Local M3 Max Evaluation (~30 s full / ~18 s `--quick`)
```sh
uv run --no-sync python benchmarks/hillclimb/evaluate.py \
  --platform metal \
  --compare benchmarks/hillclimb/baseline_v1.json \
  --output bench-results/hillclimb_latest.json
```

### B. Remote Dual-L40S + 32T EPYC 9275F SLURM Evaluation (~45–55 s end-to-end)
```sh
./benchmarks/hillclimb/run_river_2xl40s.sh \
  --compare benchmarks/hillclimb/baseline_river_2xl40s_v1.json \
  --output bench-results/hillclimb_river_latest.json
```

### Composite Score Formula & Strict Per-Category Regression Floors
A candidate is `eligible_to_keep == true` **if and only if**:
- `hard_gates.all_passed == true` (including `tests/test_adjoint.py` + `tests/test_autodiff.py`, `visible_gpu_count == 2` and `zmm_avx512_insns > 0` on River),
- `speed_geomean_x >= 0.93`, **`single_gpu_geomean_x >= 0.94`** (`w1, w2` on Metal; `w1, w2, w6` on CUDA), and **`cpu_speed_x >= 0.80`** (`w3`),
- `accuracy_geomean_x >= 0.98`,
- **`x_regime.score >= 40.0`** (`8/8` all-regime cases must stay `40.0 / 40.0`).

$$\text{Round-2 Score} = 100 \ln(S_{\text{speed}}) + 100 \ln(S_{\text{accuracy}}) + (S_X - S_{X,\text{v1}})$$

| Sub-Metric | M3 Max `v1` Baseline | Dual-L40S + EPYC `v1` Baseline | Weight (Metal / CUDA) | Exact Bottleneck in `8b922f7` |
|---|---:|---:|---:|---|
| `w1_gpu_2nd_262k_s` (`794` steps) | `0.2355 s` | `0.0521 s` | `24%` / `16%` | 2 RK stages/step (`CFL=0.40`), extra Bernoulli/quadratic branches, duplicate face `reconstruct()` |
| `w2_gpu_2nd_branched_4k_s` (`1,856` steps) | `0.1522 s` | **`0.0790 s`** | `20%` / `14%` | On L40S, `4k` cells is **1.52× slower than `262k`** (`11,136` kernel launches vs 1 persistent cooperative launch) |
| `w3_cpu_2nd_branched_32k_s` (`475` steps) | `0.4720 s` | `0.2285 s` | `20%` / `16%` | 6 `std::mutex`+`cv` barriers/step (`2,850` futex wakes), `128 B/cell` DRAM sweeps, `fma_packed_insns == 0`, libm `cbrt` |
| `w4_ensemble_256_delta_wall_s` | `0.1922 s` (`0.171 s` GPU) | `0.0566 s` (`0.041 s` GPU) | `14%` / `10%` | High-CFL outliers `(0, 1, 128, 129)` sit in **both** shards, throttling global/shard `dt` |
| `w5_warm_start_4k_s` | `0.0047 s` | `0.0053 s` | `4%` / `4%` | Already in C++; keep fast |
| `w6_cuda_2nd_2m_s` (`2.10M` cells, `262` steps) | — | `0.2222 s` | — / `12%` | `96 MB` L2 `cudaAccessPolicyWindow` unused; 2-stage `rk_stage`/`rk_carry` DRAM traffic |
| `w7_dual_l40s_ensemble_512_wall_s` | — | `0.0859 s` (`0.055 s` GPU) | — / `12%` | Outliers `(0..3, 256..259)` throttle **both** L40S shards + `31 ms` `std::async`/vector-split host overhead |
| **`w8_gpu_vjp_4k_s`** (`4,032` cells, `465` steps) | **`0.2006 s`** | **`0.0903 s`** | **`18%` / `16%`** | **Host checkpoint copies every 24 steps + `16*N`/`8*N` thread-multiplied `Dual<T,1>` pullbacks (`5,115` launches!)** |
| `a1_bernoulli_2nd_stage_err_m` / `q_rel_err` | `0.00540 m` / `0.592%` | `0.00540 m` / `0.592%` | `30%` + `15%` | Non-prismatic throat momentum & smooth slope limiting |
| `a2_simple_wave_stage_rmse_m` | `0.00370 m` | `0.00370 m` | `25%` | Smooth $C^1$ limiter accuracy on smooth wave propagation |
| `a3_ritter_stage_rmse_m` | `0.02315 m` | `0.02315 m` | `10%` | Wetting-front rarefaction tip resolution |
| `a4_junction_coarse_err` | `0.00873` | `0.00873` | `20%` | Stage-only `eta_J` junction closure ignores velocity head $u_k^2/(2g)$ |
| `x_regime` (`r1..r8`) | **`40.0 / 40.0`** | **`40.0 / 40.0`** | floor `40.0` | Must remain `40.0 / 40.0` (`8/8` passing) |
| `x_differentiable` (`d1..d7`) | **`52.662 / 85.0`** | **`54.353 / 85.0`** | `+32.3` / `+30.6` headroom | `d2` (`7.3/15`), `d3` (`3.5/10`), `d4` (`13.0–13.9/20`), `d5` (`13.9–14.7/15`), **`d7` (`0/10`, `ensemble_vjp`)** |

---

## 3. Two-Cadence Autonomous Hillclimb Protocol

1. **Inspect State**: Read `/Users/jakegearon/projects/venant/benchmarks/hillclimb/ledger.jsonl` (fresh for Round 2) and `/Users/jakegearon/projects/venant/benchmarks/hillclimb/ledger_round1.jsonl` so Round-1 dead ends are never repeated.
2. **One Falsifiable Hypothesis Per Iteration**: Change one cohesive mechanism at a time across `include/venant/`, `src/`, `python/venant/`, `tests/`, and `CMakeLists.txt`. Remember: whenever forward discrete physics (`physics.hpp`, `muscl.hpp`, time integrator) changes, **update or keep exact parity with the discrete adjoint** (`src/adjoint.cpp`, `include/venant/device_pullback.hpp`) so `d1..d4` Taylor & CPU/GPU VJP checks improve rather than drift!
3. **Inner-Loop Local Verification (~30 s on M3 Max)**:
   - Build (`cmake --build build --parallel`), run targeted tests (including new behavior/edge tests verified to fail when broken), lint (`uv run --no-sync ruff check python tests`, `uv run --no-sync ty check python tests`), and run full non-`--quick` `evaluate.py --platform metal --compare benchmarks/hillclimb/baseline_v1.json --output bench-results/hillclimb_latest.json`.
4. **Outer-Loop Dual-L40S SLURM Verification (~50 s on River)**:
   - Run `./benchmarks/hillclimb/run_river_2xl40s.sh --compare benchmarks/hillclimb/baseline_river_2xl40s_v1.json --output bench-results/hillclimb_river_latest.json` on every iteration touching `include/venant/`, `src/cuda.cu`, `src/cpu.cpp`, `src/c_api.cpp`, `CMakeLists.txt`, `_ensemble.py`, or `_adjoint.py`.
   - *(Fail-closed rule: if `run_river_2xl40s.sh` ever exits with `STOP:` due to transient VPN/SSH loss, do NOT retry in a loop — continue climbing on M3 Max while keeping `src/cuda.cu` in sync, and attempt River again only after several local iterations or at final verification.)*
5. **Keep-or-Revert Rule**:
   - **KEEP** only if all active platform hard gates pass, `eligible_to_keep == true`, AND score improves (`> +0.3` pts or new capability unlocked with `>= -0.2` noise tolerance):
     - Append `"status": "kept"` with `metal_score`, `cuda_2xl40s_score`, sub-metrics, and hypothesis summary to `/Users/jakegearon/projects/venant/benchmarks/hillclimb/ledger.jsonl`,
     - Commit atomically on `feat/hillclimb-diff` (`<= 72`-char imperative subject).
   - **REVERT** otherwise:
     - Restore source files (`git checkout -- include src python tests CMakeLists.txt` and remove untracked source scratch),
     - Append `"status": "reverted"` with root-cause diagnosis to `/Users/jakegearon/projects/venant/benchmarks/hillclimb/ledger.jsonl` and commit the ledger entry.

---

## 4. New Differentiable API Contract for `d7_batched_ensemble_vjp` (`+10` pts)

Keep all Round-1 `VJPResult`, `case_vjp`, `case_value_and_grad`, `Network.vjp`, `value_and_grad`, and `venant.autodiff` (`torch_solve`, `jax_solve`) contracts intact, and add **`venant.ensemble_vjp`** exported from `/Users/jakegearon/projects/venant/python/venant/__init__.py` (and optionally wrapped in `python/venant/autodiff.py`):

```python
def ensemble_vjp(
    networks: Sequence[Network],
    *,
    duration: Any,
    sample_interval: Any,
    cotangent_stage: Sequence[np.ndarray | None] | np.ndarray | None = None,
    cotangent_discharge: Sequence[np.ndarray | None] | np.ndarray | None = None,
    cotangent_final_area: Sequence[np.ndarray | None] | np.ndarray | None = None,
    cotangent_final_discharge: Sequence[np.ndarray | None] | np.ndarray | None = None,
    max_step: float = 180.0,
    cfl: float = 0.45,
    backend: Backend = "auto",
    scheme: Scheme = "second",
    cpu_threads: int = 0,
    batch_steps: int = 0,
    metallib: str | Path | None = None,
) -> tuple[VJPResult, ...]:
```

- **Input Semantics**:
  - `networks`: `M` independent `Network` instances (e.g., 16 storm events or SWOT overpass windows, potentially different topologies/sizes or identical topologies with distinct parameters/forcings). If `M == 0`, return `()`.
  - Each `cotangent_*` argument may be `None`, a length-`M` sequence of per-network arrays (or `None` entries), or a stacked `(M, ...)` array when shapes match.
  - Remember to apply each network's off-center `_GaugeSpec` (`left_cell`, `right_cell`, `weight`) transpose when mapping per-network `cotangent_stage` / `cotangent_discharge` (`shape (n_samples, n_gauges_m)`) into packed cell-gauge cotangents, and slice each member's `VJPResult` (`forward`, `d_bed`, `d_manning`, `d_width`, `d_side_slope`, `d_storage_depth`, `d_storage_slope`, `d_initial_area`, `d_initial_discharge`, `d_boundary_base`, `d_boundary_samples`, `d_source_base`, `d_source_scale`) cleanly back out!
- **`d7` Scoring (`10.0` pts)**:
  - `5.0` accuracy pts when `max_m ||d_bed_batch[m] - d_bed_solo[m]||_2 / ||d_bed_solo[m]||_2 <= 5e-3`.
  - `5.0` speed pts reaching full `5.0/5.0` at **`>= 4.0x` speedup** over 16 sequential `nk.vjp(..., backend=gpu_backend, scheme="second")` calls.
  - On CUDA (`2x L40S`), when `cudaGetDeviceCount() >= 2` and `M >= 4`, shard the packed VJP sub-batches across **both L40S GPUs concurrently** (`device 0` and `device 1`) just like forward `solve_cuda_pair`!

---

## 5. Five High-ROI Technical Campaigns (Grounded in `8b922f7` Code Diagnostics)

### Campaign 1: Device-Resident Checkpoints & 1-Thread-Per-Cell Multi-Lane GPU Pullback (`w8` `2.5–3.5x` faster + `d4` `13.0 -> 20/20` + `d5` `15/15`)
- **Exact Bottleneck #1 — Host Checkpoint Round-Trips (`/Users/jakegearon/projects/venant/include/venant/device_record.hpp:120-150`)**:
  - Currently `trace.checkpoints` is a `std::vector<std::vector<State<Scalar>>>` on the **CPU host**, forcing GPU$\to$CPU synchronization/copies every `Trajectory::window = 24` steps during forward recording and CPU$\to$GPU uploads every window during reverse replay, plus unbatched per-step host dispatch (`11` kernel encodings/launches $\times$ `465` steps = **`5,115` kernel launches** for one `4,032`-cell solve!).
  - **Fix**: Allocate a contiguous **device-resident checkpoint ring/table** `d_checkpoints[num_checkpoints * cell_count]` (`~1.5 MB` for `4,032` cells $\times$ `20` checkpoints; fallback to chunked host paging only if `bytes > 512 MB`). Encode each entire `24..32`-step window replay + reverse pullback inside **a single Metal `MTLCommandBuffer` / single CUDA stream burst (or CUDA Graph)** with zero mid-solve CPU sync!
- **Exact Bottleneck #2 — `16*N` / `8*N` Thread-Multiplied `Dual<T, 1>` Re-Evaluations (`/Users/jakegearon/projects/venant/include/venant/device_pullback.hpp:197-293`)**:
  - `transpose_faces` launches **`16 * face_count` threads**, where each of the 16 threads seeds a single `Dual<T, 1>` input and re-runs the entire `muscl_flux` (or 36-iteration `pool_junction` bisection!). Worse, `transpose_reconstruction` launches **`8 * cell_count` threads**, where each thread calls `from_stencil` 3 times — performing **`48` full 3-cell MUSCL reconstructions + `32` Riemann solves per cell per $\Delta t$** plus heavy global `atomicAdd` contention!
  - **Fix**: Generalize `Dual<T, K>` (`K = 4` or `8` lanes, unrolled in registers) or analytic/cached-intermediate pullbacks so **1 thread per link/port/junction** computes all partial derivatives in **one primal evaluation**, and **1 thread per cell** pushes `(bar_recon_left, bar_recon_right)` back through its own `reconstruct_cell` stencil in **one multi-lane pass** (accumulating neighbor cell cotangents via warp/threadgroup reduction or conflict-free stencil gather instead of 48× redundant work).
  - **Expected Gain**: Cuts `w8_gpu_vjp_4k_s` from `0.201 s -> ~0.065 s` on Metal and `0.090 s -> ~0.028 s` on L40S, drops `d4` `vjp/forward` ratio below **`1.85x`** (`20.0 / 20.0` pts), and drops `d5` L-BFGS-B wall time below `1.2 s` (`+1.5–2` pts).

### Campaign 2: Batched Multi-Event GPU `venant.ensemble_vjp` + Dual-L40S 2-GPU VJP Sharding (`+10.0` pts on `d7`)
- Pack `M` `Case`s into a single disjoint multi-component `Case` (fast vector concatenation in C++ or vectorized NumPy index offset table, zero Python cell-by-cell loops) together with stacked `(n_samples, sum_gauges)` cotangents.
- Run a single batched GPU VJP on Metal (`M = 16` $\times$ `496` cells = `7,936` cells $\implies$ saturates M3 Max GPU in roughly the same wall time as **one** `496`-cell VJP, achieving `8–12x` speedup over 16 sequential launches!).
- On CUDA, when `cudaGetDeviceCount() >= 2` and `M >= 4`, split the `M` cases across **both L40S GPUs (`device 0` and `device 1`)** concurrently via persistent worker threads, achieving `10–16x` speedup over 16 sequential single-GPU VJPs (`10.0 / 10.0` pts on `d7`).

### Campaign 3: Single-Grid Forward GPU Speed — Persistent Cooperative Small-Grid CUDA, L2 Persistence, & Streamlined 2nd-Order Step (`w1`, `w2`, `w6`)
- **L40S Small/Medium Grid Launch Bottleneck (`w2`: `79.0 ms` for `4,032` cells vs `52.1 ms` for `262,144` cells!)**:
  - `4,032` cells occupy only `16` threadblocks of `256` threads (`< 300 KB` total working set — fits 300× inside L40S's `96 MB` L2!), so `w2` spends `> 85%` of its runtime in kernel launch latency across `1,856` steps.
  - Use `cudaLaunchCooperativeKernel` (`cooperative_groups::grid_group::sync()`) in `/Users/jakegearon/projects/venant/src/cuda.cu` for grids that fit resident cooperative occupancy (`cell_count <= max_coop_blocks * 256`), executing an entire `batch_steps` chunk (`e.g., 64–256` steps, including device-side block reduction for `min_dt` and device-side gauge sampling!) inside **ONE kernel launch**! Even a `3–5x` speedup on `w2` (`0.079 s -> 0.018 s`) yields **`+20+` composite points** on CUDA while accelerating `d4`, `d5`, and `w8`!
  - Similarly on Metal (`/Users/jakegearon/projects/venant/src/metal.mm`), minimize encoder transitions per command buffer and fuse small-grid step passes where profitable.
- **L40S `96 MB` L2 Cache Persistence (`w1`, `w6`)**:
  - Configure `cudaStreamAttributeAccessPolicyWindow` (`hitRatio = 1.0`, `hitProp = cudaAccessPropertyPersisting`) on the active stream in `CudaWorkspace` to pin `State` ping-pong (`+ Reconstructions / Cells` up to `64–80 MB` of the `96 MB` L2) in persisting SRAM on each L40S.
- **Streamline 2nd-Order Forward Work (`w1`, `w2`, `w3`, `w6`)**:
  - Audit `reconstructed_flux` (`physics.hpp:139-178`) and `reconstruct_water` (`muscl.hpp:174-228`): eliminate redundant divisions/`sqrt`/`cbrt` on flat or prismatic wet subcritical faces, and test sharing cell reconstructions in `threadgroup` / `__shared__` memory (1 `reconstruct_cell` per thread instead of 2 per face + separate `prepare_faces`).
  - Optionally test a **1-pass Well-Balanced MUSCL-Hancock** scheme (`CFL ~ 0.70–0.80`, cell-local predictor half-step in registers + 1 Riemann flux pass/step, eliminating `rk_stage`/`rk_carry` global DRAM traffic) — keep **only** if `venant_order_convergence`, `a1..a4`, `r1..r8`, and matching discrete adjoint `d2`/`d4` all pass without accuracy loss.

### Campaign 4: Per-Member Ensemble Clocks (`w4`, `w7`) & Lock-Free Tile-Fused AVX-512 / NEON CPU (`w3`)
- **Defeating Bi-Shard Outlier CFL Drag (`w4`, `w7`)**:
  - In `evaluate.py`, `w4` (`256` runs) places `3.2x` inflow / `0.55 n` high-CFL realizations at indices `(0, 1, 128, 129)` and `w7` (`512` runs) places them at `(0..3, 256..259)` — deliberately poisoning **both** halves of a naive `M/2` split!
  - **Two winning designs**:
    1. **Per-member `Clock[m]`** on GPU (each member advances by its own `dt[m]` or integer `2^k` substep multiple within a macro-step, masking inactive/completed members cleanly), **OR**
    2. **Initial wave-speed CFL bucketing + persistent Dual-GPU worker pool** inside `venant_sweep_ensemble`: partition the `M` realizations by initial/boundary characteristic Courant demand into a fast bulk batch (`252` or `504` realizations running at `~2.5x` larger `dt`, sharded across `L40S #0` and `L40S #1`) plus a tiny fast-substepping outlier batch (`4` or `8` realizations), and replace per-call `std::async` + host `Case` vector copying in `solve_cuda_pair` (`src/cuda.cu:1624-1693`) with persistent per-device threads and zero-copy index views!
- **Lock-Free Atomic CPU Barrier, L1 Tile Fusion, & Packed FMA (`/Users/jakegearon/projects/venant/src/cpu.cpp`, `CMakeLists.txt`)**:
  - Replace `WorkerPool`'s `std::mutex` + `std::condition_variable` (`src/cpu.cpp:62-145`, invoked 6× per step!) with a cache-line-aligned atomic sense-reversing spin-then-park barrier, and fuse per-stage interior work into L1-cached tiles (`6 -> 2` barriers/step, eliminating global `128 B/cell` `reconstructions[]` DRAM sweeps). Also on macOS Apple Silicon (`__APPLE__`), `hardware_concurrency()` mixes 12 P-cores + 4 slower E-cores under uniform static partitioning (causing E-core straggler stalls & 15% jitter); query `sysctlbyname("hw.perflevel0.logicalcpu", ...)` for default P-core count (or use dynamic atomic tile claiming)!
  - In `CMakeLists.txt`, ensure native x86-64 builds emit packed FMA (`-march=native` / `-mfma` on EPYC without `-ffast-math`, verifying `fma_packed_insns > 0` alongside `zmm_avx512_insns > 0` in River's Gate 4!) and replace scalar `std::cbrt` in `manning_coeff` (`physics.hpp:47`) with an inline branchless IEEE-754 exponent seed + 2 Halley iterations (`double` & `float`, exact to `< 1 ULP`).

### Campaign 5: Smooth $C^1$ Slope Limiters, Thin-Film Regularization, & Accuracy Polish (`d2`, `d3`, `a1..a4`)
- **`d2_second_order_junction_fd` (`3.54e-4 -> <= 5e-6`, `7.30 -> 15.0 / 15.0` pts)**:
  - `limited_slope` and `safe_face` (`include/venant/muscl.hpp:81-98, 229-238`) use non-differentiable `min`/`max` kinks and a hard discontinuous fallback (`if (!safe_face) return cell_center`) that creates finite-difference slope jumps across `eps = 1e-6`.
  - Replace the hard boolean `safe_face` reset with a continuous $C^1$ positivity limiter (clamping slope smoothly via smooth minimum) and test a $C^1$ differentiable TVD/monotone-preserving limiter (e.g., symmetric van Albada $\phi(a, b) = \frac{(b^2 + \varepsilon^2)a + (a^2 + \varepsilon^2)b}{a^2 + b^2 + 2\varepsilon^2}$ with scale-invariant $\varepsilon \sim 10^{-7} \Delta x$, plus smooth junction regime blending near `Fr = 0.85`). Verify `a1..a4` errors stay equal or lower!
- **`d3_wet_dry_thin_film_fd` (`5.81e-3 -> <= 1e-4`, `3.46 -> 10.0 / 10.0` pts)**:
  - `water()` (`physics.hpp:107-112`) jumps discontinuously from `u = 0` at `a <= dry_a` to `u = q / a` at `a > dry_a`, and `advance_cell` zeroes `q` discontinuously at `a <= dry_a`.
  - Use a $C^1$ thin-film velocity desingularization (e.g., $u = \frac{q \cdot a_{\mathrm{eff}}}{a_{\mathrm{eff}}^2 + a_{\mathrm{reg}}^2}$ with $a_{\mathrm{eff}} = \max(0, a - a_{\mathrm{dry}})$ or smooth cubic transition over $[a_{\mathrm{dry}}, 4 a_{\mathrm{dry}}]$) so `a == 0` still yields exact `u == 0` (preserving lake-at-rest and `r1..r8` dry states to machine zero!) while making $u(a, q)$ and Manning drag continuously differentiable across wetting/drying fronts!

---

## 6. Stopping Condition & Required Final Deliverables

Continue climbing until **either**:
- **Target Round-2 Dual-Platform Mastery Reached**:
  1. `hard_gates.all_passed == true` and `eligible_to_keep == true` on **both** M3 Max Metal and River Dual-L40S CUDA (with `visible_gpu_count == 2`, `zmm_avx512_insns > 0`, and `fma_packed_insns > 0` on River).
  2. `x_regime.score == 40.0` (`8/8` passing on both platforms).
  3. `x_differentiable.score >= 78.0` (`/ 85.0` on both platforms, including `d7_batched_ensemble_vjp >= 8.5 / 10.0` and `d4` `vjp_over_forward_ratio <= 2.1`).
  4. `single_gpu_geomean_x >= 1.45` on M3 Max Metal **and** `single_gpu_geomean_x >= 1.60` on River Dual-L40S.
  5. `speed_geomean_x >= 1.75` on M3 Max Metal **and** `speed_geomean_x >= 2.10` on River Dual-L40S + EPYC.
  6. `accuracy_geomean_x >= 1.05` over `v1` (`>= 1.96x` cumulative over `v0`) on both platforms.
  7. `total_hillclimb_score >= 95.0` above `v1` on M3 Max **and** `>= 110.0` above `v1` on River Dual-L40S (push further if clear headroom remains!),
- **OR Convergence**: At least `20` scored Round-2 iterations are logged in `/Users/jakegearon/projects/venant/benchmarks/hillclimb/ledger.jsonl` AND `4` consecutive distinct hypotheses fail to improve either platform's `total_hillclimb_score` by `>= 0.5` points **after** both Campaign 1 (device-resident multi-lane GPU VJP) and Campaign 2 (`venant.ensemble_vjp`) have been implemented and evaluated.

### Required Final Closeout Artifacts
Leave the final receipts and summary uncommitted (or committed cleanly only after recording the final measured `HEAD` SHA inside `SUMMARY.md`) and do **not** push anywhere:
1. `/Users/jakegearon/projects/venant/benchmarks/hillclimb/ledger.jsonl` — chronological log of every Round-2 kept and reverted experiment across M3 Max and River Dual-L40S.
2. `/Users/jakegearon/projects/venant/benchmarks/hillclimb/final_receipt_metal.json` — full non-`--quick` M3 Max comparison receipt against `baseline_v1.json`.
3. `/Users/jakegearon/projects/venant/benchmarks/hillclimb/final_receipt_river_2xl40s.json` — full non-`--quick` River Dual-L40S SLURM comparison receipt against `baseline_river_2xl40s_v1.json`.
4. `/Users/jakegearon/projects/venant/benchmarks/hillclimb/SUMMARY.md` — concise factual summary of Round-2 architecture/kernel changes, `v0 -> v1 -> final` tables for both M3 Max and Dual-L40S + EPYC, and absolute paths of modified/added files.
