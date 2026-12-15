# Autonomous Hillclimb Brief: `venant` — Fastest, Most Accurate, Differentiable & All-Regime 1D Saint-Venant Solver (`M3 Max Metal` + `Dual NVIDIA L40S`)

## 1. Execution Root, Dual-Hardware Targets, & Hard Invariants

- **Execution Root**: `/Users/jakegearon/projects/venant`
- **Working Branch**: `feat/hillclimb-diff` (branched from `feat/venant-baseline`, harness locked at git tag `hillclimb-v0`).
- **Two Active Hardware Platforms (Use Both!)**:
  1. **Local Inner Loop (~19 s)** — Apple Silicon M3 Max (`Metal` GPU + ARM NEON multicore CPU), scored against `/Users/jakegearon/projects/venant/benchmarks/hillclimb/baseline_v0.json`.
  2. **Remote UNC River Cluster SLURM Outer Loop (~45–60 s)** — **TWO NVIDIA L40S GPUs** (`2 x 46,068 MiB GDDR6`, Ada Lovelace `sm_89`, `96 MB` L2 cache *each* = `192 MB` combined L2, `--gres=gpu:l40s:2`) + Dual-Socket `2 x 24-core` (`96`-thread, AVX-512) AMD EPYC 9275F (`CUDA 13.0`, `g++ 13.3`), scored via `/Users/jakegearon/projects/venant/benchmarks/hillclimb/run_river_2xl40s.sh` against `/Users/jakegearon/projects/venant/benchmarks/hillclimb/baseline_river_2xl40s_v0.json`.
- **Strictly Forbidden Actions**:
  1. **NO GitHub / public git pushes or PRs** (`git push`, `gh pr`, or external publishing are strictly forbidden). Only local git commits on `feat/hillclimb-diff` and bounded `run_river_2xl40s.sh` SLURM staging to `/not_backed_up/jgearon/venant/runs/` are allowed.
  2. **River Cluster Fail-Closed Safety (`river-access` skill)**:
     - Always use `/Users/jakegearon/projects/venant/benchmarks/hillclimb/run_river_2xl40s.sh` (which uses the local `river` and `river_rsync` zsh helpers and submits to SLURM `LocalQ` with `--gres=gpu:l40s:2`).
     - **Never** invoke raw `ssh`, `scp`, `sftp`, or `rsync`, **never** print `$RIVER_PW`, **never** run builds/Python/compute on River's login node, and **never** retry in a loop if `run_river_2xl40s.sh` exits with a connection/auth `STOP` message (avoiding fail2ban).
  3. **Read-Only Sibling Repo**: Never modify `/Users/jakegearon/projects/thalweg`.
  4. **Immutable Files in This Repo (Verified Cryptographically by Gate 1)**:
     - `/Users/jakegearon/projects/venant/paper/` (`0` bytes may change relative to `feat/venant-baseline`).
     - `/Users/jakegearon/projects/venant/benchmarks/hillclimb/evaluate.py` (SHA-256 `1abdd124...` locked inside both baseline JSONs and git tag `hillclimb-v0`).
     - `/Users/jakegearon/projects/venant/benchmarks/hillclimb/baseline_v0.json`
     - `/Users/jakegearon/projects/venant/benchmarks/hillclimb/baseline_river_2xl40s_v0.json`
     - `/Users/jakegearon/projects/venant/benchmarks/hillclimb/run_river_2xl40s.sh`
  5. **32-Byte GPU Cell Budget (Verified by Gate 2)**: `sizeof(venant::Cell<float>)` MUST remain **`32` bytes** (`sizeof(VenantCell) == sizeof(venant::Cell<double>) == 64` bytes; `sizeof(venant::State<float>) == 8` bytes). Never bloat `Cell<T>`; bind auxiliary buffers/tables only when needed.
  6. **Zero-Warnings & Clean-Code Discipline**:
     - Always run local Python tools via `uv run --no-sync ...`.
     - Zero warnings across C++/Metal/CUDA builds, `ctest`, `pytest`, `ruff check`, and `ty check`.
     - Replace old code cleanly — no deprecation shims, no commented-out code, no speculative flags.
     - Never run the full multi-minute accuracy-sweep test suite; run targeted `ctest`, targeted `pytest` files, and the hillclimb evaluators.
     - **macOS Metal Hardware Access**: Run local `ctest -L metal` and `benchmarks/hillclimb/evaluate.py` outside any IOKit-restricted sandbox so `MTLCreateSystemDefaultDevice()` binds to the M3 Max GPU.

---

## 2. Dual-Platform Scoreboards

### A. Fast Local M3 Max Evaluation (~19 s full / ~13 s `--quick`)
```sh
uv run --no-sync python benchmarks/hillclimb/evaluate.py \
  --platform metal \
  --compare benchmarks/hillclimb/baseline_v0.json \
  --output bench-results/hillclimb_latest.json
```

### B. Remote Dual-L40S + 32T EPYC 9275F SLURM Evaluation (~50 s end-to-end)
```sh
./benchmarks/hillclimb/run_river_2xl40s.sh \
  --compare benchmarks/hillclimb/baseline_river_2xl40s_v0.json \
  --output bench-results/hillclimb_river_latest.json
```

### Composite Score Formula (Evaluated on Both Platforms)
When `hard_gates.all_passed == true`, `speed_geomean_x >= 0.97`, and `accuracy_geomean_x >= 0.98`:

$$\text{Total Score} = 100 \ln(S_{\text{speed}}) + 100 \ln(S_{\text{accuracy}}) + \Delta S_X$$

| Sub-Metric | M3 Max `v0` Baseline | Dual-L40S + EPYC `v0` Baseline | Weight (Metal / CUDA) | Key Bottleneck Exposed |
|---|---:|---:|---:|---|
| `w1_gpu_2nd_262k_s` (`794` steps) | `0.2159 s` | `0.0502 s` | `28%` / `16%` | 2 RK stages/step at `CFL=0.40` + warp-edge duplicate `reconstruct()` |
| `w2_gpu_2nd_branched_4k_s` (`1,856` steps) | `0.1406 s` | **`0.0709 s`** | `20%` / `14%` | On L40S, `4k` cells is **slower than `262k` cells** (`38 us/step` launch overhead!) |
| `w3_cpu_2nd_branched_32k_s` (`475` steps) | `0.5463 s` | **`0.2783 s`** | `20%` / `18%` | `0` AVX-512 `%zmm` insns + 6 `std::mutex` futex barriers/step + `128 B/cell` DRAM sweeps |
| `w4_ensemble_256_delta_wall_s` | `0.2334 s` (`0.151 s` GPU) | `0.1142 s` (`0.051 s` GPU) | `20%` / `12%` | `56%` Python packing overhead + 4 high-energy outliers dragging global `dt` + 1 GPU idle |
| `w5_warm_start_4k_s` | `0.1466 s` | `0.2000 s` | `12%` / `8%` | Pure Python `scipy.optimize.brentq` cell-by-cell (`50-100x` faster in C++) |
| `w6_cuda_2nd_2m_s` (`2.10M` cells, `262` steps) | — | `0.2213 s` | — / `14%` | `96 MB` L2 persistence window + 2-stage DRAM traffic |
| `w7_dual_l40s_ensemble_512_wall_s` | — | **`0.1963 s`** (`0.065 s` GPU) | — / `18%` | `67%` Python copy overhead + **`L40S #1` sitting 100% idle** (no 2-GPU sharding yet!) |
| `a1_bernoulli_2nd_stage_err_m` / `q_rel_err` | `0.02074 m` / `0.944%` | `0.02073 m` / `0.945%` | `30%` + `15%` | `ql = ul * a_min` width-step flux truncation (`61.1 mm` 1st-order, `8.52 mm` 2nd-order) |
| `a2_simple_wave_stage_rmse_m` | `0.00688 m` | `0.00688 m` | `25%` | Coarse-grid 2nd-order dispersion & dissipation |
| `a3_ritter_stage_rmse_m` | `0.02262 m` | `0.02262 m` | `10%` | Wetting-front shock capturing |
| `a4_junction_coarse_err` | `0.00865` | `0.00865` | `20%` | Unlimited 1-sided endpoint slopes & stage-only junction closure |
| `x_regime` (`r1..r8`) | `0.0 / 40.0` | `0.0 / 40.0` | `+40` pts | Dry tributaries, supercritical confluences/ports, mudflat drying, ensemble isolation |
| `x_differentiable` (`d1..d6`) | `0.0 / 75.0` | `0.0 / 75.0` | `+75` pts | Exact CPU + Metal + CUDA (`2x L40S`) checkpointed discrete VJP & L-BFGS-B inversion |

---

## 3. Two-Cadence Autonomous Hillclimb Protocol

1. **Inspect State**: Read `/Users/jakegearon/projects/venant/benchmarks/hillclimb/ledger.jsonl` and latest evaluation JSONs so dead ends are never retried.
2. **One Falsifiable Hypothesis Per Iteration**: Formulate one focused hypothesis targeting a specific bottleneck across `include/venant/`, `src/cpu.cpp`, `src/metal.mm`, `src/*.metal`, `src/cuda.cu`, `src/c_api.cpp`, `python/venant/`, and `CMakeLists.txt`.
3. **Inner-Loop Local Verification (~19 s on M3 Max)**:
   - Build locally (`cmake --build build --parallel`), run targeted tests (including new unit/edge tests verified by breaking code first), and run full non-`--quick` `evaluate.py --platform metal --compare benchmarks/hillclimb/baseline_v0.json --output bench-results/hillclimb_latest.json`.
4. **Outer-Loop Dual-L40S SLURM Verification (~50 s on River)**:
   - Run `./benchmarks/hillclimb/run_river_2xl40s.sh --compare benchmarks/hillclimb/baseline_river_2xl40s_v0.json --output bench-results/hillclimb_river_latest.json` **on every iteration that touches `include/venant/`, `src/cuda.cu`, `src/cpu.cpp`, `src/c_api.cpp`, `CMakeLists.txt`, `_ensemble.py`, or `_adjoint.py`** (and at every milestone).
   - *(If River VPN/network ever drops mid-run and `run_river_2xl40s.sh` exits with `STOP:`, do NOT retry River in a loop — continue climbing on M3 Max Metal + CPU while keeping `src/cuda.cu` strictly in sync, and note the network status in `SUMMARY.md`.)*
5. **Keep-or-Revert Rule**:
   - **KEEP** only if all active platform hard gates pass, `eligible_to_keep == true`, AND score improves (`> +0.3` pts or new capability unlocked with `>= -0.2` noise tolerance):
     - Log `"status": "kept"` with both `metal_score` and `cuda_2xl40s_score` in `/Users/jakegearon/projects/venant/benchmarks/hillclimb/ledger.jsonl`,
     - Commit atomically on `feat/hillclimb-diff` (`<= 72`-char imperative subject).
   - **REVERT** otherwise:
     - `git checkout -- include src python tests CMakeLists.txt` and clean untracked code files,
     - Log `"status": "reverted"` with root-cause diagnosis in `/Users/jakegearon/projects/venant/benchmarks/hillclimb/ledger.jsonl` and commit the ledger update.

---

## 4. Exact Differentiable API Contract (Required by `evaluate.py` on CPU, Metal, & CUDA)

Expose from `/Users/jakegearon/projects/venant/python/venant/__init__.py` (backed by C++/Metal/CUDA via `/Users/jakegearon/projects/venant/include/venant/c_api.h` + `/Users/jakegearon/projects/venant/src/c_api.cpp` + `/Users/jakegearon/projects/venant/python/venant/_adjoint.py` + zero-hard-dep `/Users/jakegearon/projects/venant/python/venant/autodiff.py`):

1. **`VJPResult` (`@dataclass(frozen=True, slots=True)`)**:
   - `forward: Result`
   - `d_bed`, `d_width`, `d_side_slope`, `d_manning`, `d_storage_depth`, `d_storage_slope`: each `np.ndarray` (`float64`, shape `(C,)`; `d_bed` is the partial wrt `case.cells["bed"]` holding `case.initial["area"]` fixed!)
   - `d_initial_area`, `d_initial_discharge`: `np.ndarray` (`float64`, shape `(C,)`)
   - `d_boundary_base`: `np.ndarray` (`float64`, shape `(B,)`)
   - `d_boundary_samples`: `np.ndarray` (`float64`, shape `(S,)`, partial wrt `case.boundary_samples["value"]`)
   - `d_source_base`, `d_source_scale`: `np.ndarray` (`float64`, shape `(L,)`)
2. **`venant.case_vjp(case, *, duration, sample_interval, cotangent_stage=None, cotangent_discharge=None, cotangent_final_area=None, cotangent_final_discharge=None, max_step=180.0, cfl=0.45, backend="auto", scheme="second", cpu_threads=0, batch_steps=0, metallib=None) -> VJPResult`** (must support `"cpu"`, `"metal"`, `"cuda"`, `"cuda-fp64"`, `"auto"` and both `"first"` and `"second"` schemes!).
3. **`venant.case_value_and_grad(case, loss_fn, *, duration, sample_interval, ...) -> tuple[float, VJPResult]`**:
   - Runs **one** checkpointed forward pass, calls `loss_val, cot_stage, cot_discharge, cot_final_area, cot_final_discharge = loss_fn(forward_result)`, and runs the reverse pass from the retained checkpoints without repeating the forward solve.
4. **`Network.vjp(self, *, ...)`** and **`venant.value_and_grad(net, loss_fn, *, ...)`**:
   - Remember to transpose off-center linear gauge interpolation weights (`_GaugeSpec.left_cell`, `right_cell`, `weight` in `/Users/jakegearon/projects/venant/python/venant/__init__.py`) when mapping `Network` gauge cotangents to raw `Case` gauge slots!
5. **`venant.autodiff`**:
   - Imports with zero hard dependency on `torch` or `jax`; exposes lazy `torch_solve` (`torch.autograd.Function`) and `jax_solve` (`jax.custom_vjp`) when installed, plus batched multi-GPU `ensemble_vjp` helper if useful.

---

## 5. Deep Research Playbook (5 High-ROI Campaigns Across CPU, Metal, & `2x L40S` CUDA)

### Campaign 1: All-Regime Non-Crashing Boundaries, 3-Way Junctions, & Fault-Isolated Ensembles (`+40 pts` on `X`)
- **Root Cause**: `/Users/jakegearon/projects/venant/include/venant/physics.hpp` (`lines 182–366`) returns `invalid_port() -> {NaN, NaN}` whenever `w.h <= 1e-5` or `|w.u| >= c_eff` (`Fr >= 1`), crashing open ports, 3-way junctions, and entire 256/512-member GPU ensembles.
- **All-Regime Fix (Shared `VENANT_HD` Across CPU, Metal, & CUDA)**:
  1. *Boundaries (`boundary_flux`)*:
     - `stage` boundary ($\eta_b$, $h_b = \max(0, \eta_b - z_b)$): handle dry sills ($h_b = 0$ free critical drainage), dry interior wetting (HLL between interior state and exterior pool $(h_b, 0)$), and supercritical outflow ($\sigma u \ge c \implies$ upwind interior flux `{Q, Q*u}`) smoothly without `NaN` (`r5`, `r6`).
     - `discharge` boundary ($Q_b$): handle zero flow on dry cells (`{0, 0}`), inward flash-flood wetting into dry/supercritical cells (`mass = Q_b` with bounded inflow depth $h_{\mathrm{in}} = \max(h, h_c(|Q_b|), 10 h_{\mathrm{dry}})$, `r2`, `r3`, `r4`, `r5`), and dry-cell outflow clamping.
  2. *3-Way Junctions (`junction_flux`) — Monotone HLL Virtual-Pool Closure*:
     - Fast analytic linear admittance when all 3 branches are wet & subcritical ($\max \mathrm{Fr}_k < 0.90$, $\eta_J > z_{b,k} + h_{\mathrm{dry}}$); smoothly switch/solve monotone scalar HLL mass balance $\Phi(\eta_J) = \sum_{k=1}^3 F_{A,\mathrm{out},k}^{\mathrm{HLL}}(\eta_J) = 0$ via 6–8 bracketed Newton-bisection steps whenever any branch is dry or transcritical/supercritical!
     - Perched dry tributaries ($z_{b,k} > \eta_J, h_k = 0$) automatically yield `{0, 0}` flux (`r1`); supercritical inflow branches ($u_{\mathrm{out},k} > c_k$) automatically lock to upwind $Q_{\mathrm{out},k}$ (`r4`); total mass $\sum F_{A,\mathrm{out},k} = 0$ closes to machine epsilon!
  3. *Upgrade Legacy Crash Tests*:
     - Update old negative open-port throw tests in `/Users/jakegearon/projects/venant/tests/verification.cpp` (`lines 413–440`), `/Users/jakegearon/projects/venant/tests/test_python_api.py` (`lines 235–324`), and `/Users/jakegearon/projects/venant/tests/test_diagnostics.py` (`lines 112–290`) to assert finite mass-conserving all-regime states.
  4. *Per-Member Ensemble Isolation (`r7`)*: Decouple member step sizes/errors so extreme realizations never kill or throttle sibling runs.

### Campaign 2: Non-Prismatic Moving-Water Accuracy & Bounded Endpoint Slopes (`+40 to +80 pts` on Accuracy)
- **Moving-Water Width-Step Fix (`/Users/jakegearon/projects/venant/include/venant/physics.hpp`, `lines 109, 139–175`)**:
  - `water()` divides $Q_L$ by cell $L$'s full `left.width`, then `reconstructed_flux()` sets `width = min(B_L, B_R)` and evaluates `ql = ul * a_conv_l(width_min) = Q_L * (B_min / B_L) != Q_L`, causing `61.1 mm` 1st-order and `8.52 mm` 2nd-order (`0.944%` steady $Q$) errors in `a1`!
  - Evaluate Audusse-reconstructed discharges on each side's own geometry ($q_L^* = u_L A_{\mathrm{conv},L}(h_L^*)$, $q_R^* = u_R A_{\mathrm{conv},R}(h_R^*)$ so $z_{b,L} = z_{b,R} \implies q_L^* \equiv Q_L$ across arbitrary width jumps!) while keeping $\Delta P$ factored on $(h_R^* - h_L^*)$ at the interface mean/well-balanced section so **lake-at-rest (`h_L^* == h_R^*`) still vanishes to exact machine zero (`1e-15` FP64 / `1e-6` FP32)** while moving-water steady Bernoulli error drops dramatically!
- **Endpoint Slope Bounding (`/Users/jakegearon/projects/venant/include/venant/muscl.hpp`, `lines 81–87, 186–189`)**:
  - Bound one-sided slopes when `left_dx == 0` or `right_dx == 0` (at junctions & open ports) and smooth `safe_face` transitions (`a4` + differentiability!).

### Campaign 3: Checkpointed Reverse-Mode Discrete Adjoint on CPU, Metal, & CUDA (`+65 to +75 pts` on `X`)
- **Templated `Dual<T, K>` Local Jacobian-Transpose on `VENANT_HD`**:
  - `include/venant/physics.hpp` and `include/venant/muscl.hpp` are already 100% templated on `template<class T> VENANT_HD`! Overloading `smaller`, `larger`, `fabs`, `sqrt`, and `positive_cbrt` for a tiny stack/register-resident `Dual<T, K>` gives **automatic, bug-free local face/junction/reconstruction Jacobians identically across C++20 CPU, Metal Shading Language, and NVIDIA CUDA**, transposed in a reverse time loop!
- **Implicit Function Theorem for Stiff Quadratic Drag**:
  - Differentiate $Q + \alpha |Q| Q = R$ via $\bar{R} = \bar{Q} / (1 + 2\alpha |Q|)$ and $\bar{\alpha} = -\bar{R} |Q| Q$ — exact, 2 FMAs, unconditionally bounded as $\alpha \to \infty$ in thin-film wet/dry cells (`d3`)!
- **Windowed GPU/CPU Checkpointing**:
  - Record $\{t_n, \Delta t_n, \text{write\_sample}_n\}$ and checkpoint `State<T>` every $K = 16..32$ steps (`< 8 MB` VRAM on `4,032` cells). Recompute each $K$-step window inside GPU memory and propagate $(\bar{A}, \bar{Q})$ backward in batched Metal command buffers and CUDA graphs/streams so `d4`'s `vjp / forward` ratio hits `~1.8–2.4x` (`20/20` pts on both Metal and L40S!).

### Campaign 4: Dual-L40S Multi-GPU Sharding, Persistent Small-Grid Kernels, & `96 MB` L2 Persistence (Massive CUDA Speedups)
1. **Dual-L40S Multi-GPU Ensemble & Batched-VJP Sharding (`w7`: `0.196 s -> < 0.030 s`, `w4`: `0.114 s -> < 0.020 s`)**:
   - River allocates **2x NVIDIA L40S GPUs (`device 0` and `device 1`)**, yet `src/cuda.cu` currently runs everything on `device 0`!
   - Add native C-API `venant_sweep_ensemble` (eliminating `56–67%` Python `_pack_cases` object-copy overhead on both Metal and CUDA!) AND in CUDA, when `cudaGetDeviceCount() >= 2` and `M >= 4`, shard the $M$ realizations evenly across **both L40S GPUs concurrently** using 2 host worker threads (`cudaSetDevice(0)` + `cudaSetDevice(1)` with per-device `CudaWorkspace` pools) — doubling GPU bandwidth to **`> 1.1 TB/s`** AND isolating per-shard CFL!
   - Also support **per-member `Clock[m]`** inside packed ensembles so the 4–8 high-energy outlier realizations in `w4`/`w7` only substep themselves instead of dragging all 256–512 members down!
2. **Eliminating the L40S Small/Medium Launch Bottleneck (`w2`: `0.0709 s` for `4k` cells vs `0.0502 s` for `262k` cells!)**:
   - On L40S, `w2` (`4,032` cells, `1,856` steps) is slower than `262,144` cells purely because `solve_cuda` executes 6 separate kernel launches per step (`11,136` kernel transitions!).
   - For small/medium grids (`<= 32k` cells, where the entire mesh fits inside L40S's `96 MB` L2 cache or a persistent cooperative grid `cudaLaunchCooperativeKernel` with `cooperative_groups::this_grid().sync()`!), fusing `batch_steps` (`64..512` steps) into **ONE persistent cooperative kernel launch** eliminates 99% of inter-kernel launch barriers and can speed up `w2` (and real-river `520–1,600`-cell runs like Sacramento/Willamette) by **`4–10x`**!
3. **L40S `96 MB` L2 Cache Persistence & Warp-Edge Dedup (`w1`: `0.0502 s`, `w6`: `0.2213 s`)**:
   - Each L40S has `96 MB` of L2 cache! Use `cudaStreamSetAttribute(..., cudaStreamAttributeAccessPolicyWindow, ...)` to pin `State` ping-pong buffers (`+ Cells` when `<= 1.5M` cells) in persisting L2 SRAM!
   - In both `src/muscl.metal` and `src/cuda.cu` (`rk_predict` / `rk_finish`), share `recon.right` across `threadgroup` / `__shared__` memory so warp lane `1` never recomputes a duplicate 3-cell global `reconstruct()`.
   - Test **Well-Balanced MUSCL-Hancock** (1 Riemann pass/step at `CFL ~ 0.75` vs 2 passes/step at `CFL = 0.40`, zero `d_rk_stage`/`d_rk_carry` global buffers!) — keep if and only if `venant_order_convergence` and `a1..a4` accuracy strictly hold or improve!

### Campaign 5: Lock-Free Multicore CPU + AVX-512 / NEON Vectorization + C++ `warm_start` (`w3` & `w5`)
1. **Kill Linux Futex Contention + `6 -> 2` Barriers + L1 Tile Fusion (`/Users/jakegearon/projects/venant/src/cpu.cpp`)**:
   - On Linux (`EPYC 9275F`), `WorkerPool` (`cpu.cpp:62-145`) acquires `std::mutex` + `condition_variable::notify_all()` + `done_cv_.wait()` **6 times per $\Delta t$** (`2,850` OS futex wakes in `w3`!) and sweeps a global `128 B/cell` `reconstructions[]` array 6 times.
   - Replace `WorkerPool` sync with a cache-line-padded atomic sense-reversing spin-then-park barrier, fuse reconstruction + MUSCL flux + stage update inside L1-resident tiles (`512` cells + 2-cell halo $\implies$ **`2` barriers/step, zero global `reconstructions[]`/`faces[]` traffic**)!
2. **Unlock EPYC AVX-512 (`%zmm`, currently `0` instructions!) & Apple NEON**:
   - Enable architecture-tuned Release flags in `/Users/jakegearon/projects/venant/CMakeLists.txt` (`-march=native` when not cross-compiling, preserving strict IEEE-754 without `-ffast-math` so Kahan & C-property stay bit-exact!) AND replace scalar libm `std::cbrt` in `manning_coeff` (`physics.hpp:47, 382`) with an inline branchless cube-root + 2 Halley/Newton FP64/FP32 refinements so inner tile loops auto-vectorize into `%zmm` AVX-512 (`w3` on EPYC `0.278 s -> < 0.045 s`, M3 Max `0.546 s -> < 0.14 s`)! Verify `zmm_avx512_insns > 0` in River's `hard_gates.cuda_and_hardware`!
3. **Native C++ `venant_warm_start` (`w5`: `0.147 s` M3 / `0.200 s` EPYC $\to `< 0.004 s`$)**:
   - Move steady GVF backwater integration from Python `scipy.optimize.brentq` into C++ (`src/model.cpp` + `c_api.h`).

---

## 6. Stopping Condition & Required Final Deliverables

Continue climbing until **either**:
- **Target Dual-Platform Mastery Reached**:
  1. `hard_gates.all_passed == true` on **both** M3 Max Metal and River Dual-L40S CUDA (with `visible_gpu_count == 2` and `zmm_avx512_insns > 0` on River!).
  2. `x_regime.score == 40.0` (`8/8` all-regime cases passing on both platforms).
  3. `x_differentiable.score >= 68.0` (`/ 75.0` on both platforms, with GPU `4k` VJP `< 3.0x` forward runtime).
  4. `speed_geomean_x >= 2.20` on M3 Max Metal **and** `speed_geomean_x >= 2.80` on River Dual-L40S + EPYC.
  5. `accuracy_geomean_x >= 1.80` on both platforms.
  6. `total_hillclimb_score >= 250.0` on M3 Max **and** `>= 275.0` on River Dual-L40S (push past `320+` if clear gains remain!),
- **OR Convergence**: At least `20` scored iterations are logged in `/Users/jakegearon/projects/venant/benchmarks/hillclimb/ledger.jsonl` AND `4` consecutive distinct hypotheses fail to improve either platform's `total_hillclimb_score` by `>= 0.5` points after all `x_regime` and `x_differentiable` benchmarks are implemented.

### Required Final Closeout Artifacts
1. `/Users/jakegearon/projects/venant/benchmarks/hillclimb/ledger.jsonl` — chronological log of every kept and reverted experiment across M3 Max and River Dual-L40S.
2. `/Users/jakegearon/projects/venant/benchmarks/hillclimb/final_receipt_metal.json` — full non-`--quick` M3 Max comparison receipt on final `HEAD`.
3. `/Users/jakegearon/projects/venant/benchmarks/hillclimb/final_receipt_river_2xl40s.json` — full non-`--quick` River Dual-L40S SLURM comparison receipt on final `HEAD`.
4. `/Users/jakegearon/projects/venant/benchmarks/hillclimb/SUMMARY.md` — concise factual summary of what now exists, baseline-vs-final tables for both M3 Max and Dual-L40S + EPYC, and absolute paths of modified/added files.
