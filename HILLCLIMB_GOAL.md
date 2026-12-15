# Autonomous Hillclimb Brief: `venant` — Fastest, Most Accurate, Differentiable & All-Regime 1D Saint-Venant Solver

## 1. Execution Root & Hard Invariants

- **Execution Root**: `/Users/jakegearon/projects/venant`
- **Working Branch**: `feat/hillclimb-diff` (branched from `feat/venant-baseline`, harness locked at git tag `hillclimb-v0`).
- **Strictly Forbidden Actions**:
  1. **NO remote git pushes, remotes, or PRs** (`git push`, `gh pr`, or external publishing are strictly forbidden). All commits stay local on `feat/hillclimb-diff`.
  2. **Read-Only Sibling Repo**: Never modify `/Users/jakegearon/projects/thalweg`.
  3. **Immutable Files in This Repo (Verified Cryptographically by Gate 1)**:
     - `/Users/jakegearon/projects/venant/paper/` (`0` bytes may change relative to `feat/venant-baseline`).
     - `/Users/jakegearon/projects/venant/benchmarks/hillclimb/evaluate.py` (SHA-256 locked inside `baseline_v0.json` and git tag `hillclimb-v0`).
     - `/Users/jakegearon/projects/venant/benchmarks/hillclimb/baseline_v0.json`.
  4. **32-Byte GPU Cell Budget (Verified by Gate 2)**: `sizeof(venant::Cell<float>)` MUST remain **`32` bytes** (`sizeof(VenantCell) == sizeof(venant::Cell<double>) == 64` bytes; `sizeof(venant::State<float>) == 8` bytes). Never bloat `Cell<T>`; bind auxiliary buffers/tables only when needed.
  5. **CUDA Header Parity (Verified by Gate 5)**: `nvcc` is not installed on this macOS machine. Whenever you modify shared headers (`/Users/jakegearon/projects/venant/include/venant/*.hpp`, `/Users/jakegearon/projects/venant/include/venant/c_api.h`) or `/Users/jakegearon/projects/venant/src/c_api.cpp`, update `/Users/jakegearon/projects/venant/src/cuda.cu` in lockstep so Linux CUDA builds remain source-compatible.
  6. **Zero-Warnings & Clean-Code Discipline**:
     - Always run Python tools via `uv run --no-sync ...`.
     - Zero warnings across CMake/Clang/Metal builds, `ctest`, `pytest`, `ruff check`, and `ty check`.
     - Replace old code cleanly — no deprecation shims, no dead/commented-out code, no speculative flags.
     - Never run the full multi-minute accuracy-sweep test suite; run targeted `ctest -L cpu`, `ctest -L metal`, targeted `pytest` files, and `benchmarks/hillclimb/evaluate.py`.
     - **Metal Hardware Access Note**: On macOS, run `ctest -L metal` and `benchmarks/hillclimb/evaluate.py` outside any IOKit-restricted terminal sandbox so `MTLCreateSystemDefaultDevice()` binds to the Apple Silicon GPU.

---

## 2. The Scoreboard (`benchmarks/hillclimb/evaluate.py`)

Run the full ~20-second scored evaluation after every candidate change:

```sh
uv run --no-sync python benchmarks/hillclimb/evaluate.py \
  --compare benchmarks/hillclimb/baseline_v0.json \
  --output bench-results/hillclimb_latest.json
```

*(Use `--quick` only for rapid inner-loop debugging; every `git commit` decision MUST use a full non-`--quick` evaluation.)*

### Composite Score Formula
When `hard_gates.all_passed == true`, `speed_geomean_x >= 0.97`, and `accuracy_geomean_x >= 0.98`:

$$\text{Total Score} = 100 \ln(S_{\text{speed}}) + 100 \ln(S_{\text{accuracy}}) + \Delta S_X$$

- **`speed_points = 100 * ln(S_speed)`**: Weighted geometric mean of wall-clock speedups (`t_v0 / t_cur` for fixed physical simulation work, capped at `25x` per item):
  - `w1_metal_2nd_262k_s` (`28%`, v0: `0.237 s`, `794` steps): 262,144-cell Metal 2nd-order compound corridor.
  - `w2_metal_2nd_branched_4k_s` (`20%`, v0: `0.153 s`, `1,856` steps): 63-reach `4,032`-cell Metal 2nd-order tributary tree.
  - `w3_cpu_2nd_branched_32k_s` (`20%`, v0: `0.599 s`, `475` steps): 63-reach `32,256`-cell multicore CPU FP64 2nd-order tree.
  - `w4_ensemble_256_delta_wall_s` (`20%`, v0: `0.241 s` wall / `0.162 s` GPU): 256-member heterogeneous looped-delta `sweep_ensemble` with 4 high-energy outlier members.
  - `w5_warm_start_4k_s` (`12%`, v0: `0.144 s`): Steady GVF `net.warm_start()` on 63-reach `4,032`-cell tree.
- **`accuracy_points = 100 * ln(S_accuracy)`**: Weighted geometric mean of error reductions (`err_v0 / err_cur`, capped at `25x` per item):
  - `a1_bernoulli_2nd_stage_err_m` (`30%`, v0: `0.02074 m`; 2nd-order CPU `8.52 mm`, 1st-order CPU `61.07 mm`) & `a1_bernoulli_2nd_q_rel_err` (`15%`, v0: `0.944%`): Exact non-prismatic inviscid Bernoulli flow across a smooth Venturi + bed hump + steep $C^\infty$ bridge constriction.
  - `a2_simple_wave_stage_rmse_m` (`25%`, v0: `0.00688 m`): Exact pre-shock nonlinear simple wave via characteristics.
  - `a3_ritter_stage_rmse_m` (`10%`, v0: `0.02262 m`): Exact Ritter dry-bed dam-break wetting front.
  - `a4_junction_coarse_err` (`20%`, v0: `0.00865`): Coarse (`12` cells/reach) vs converged (`192` cells/reach) asymmetric compound split-rejoin reversal loop.
- **`x_points_delta` (`0 -> +115` pts, v0: `0.0`)**:
  - `x_regime` (`40.0` pts max, `5` pts each across `r1..r8`): Dry tributaries, flash-flood wetting into wet 3-way junctions, tributaries draining dry, supercritical tributaries entering subcritical junctions, supercritical open ports, tidal mudflat stage port dropping below bed & re-flooding, per-member ensemble fault isolation, and $C^0$ loss continuity across wet $\to$ transcritical $\to$ dry sweeps on **both CPU and Metal**.
  - `x_differentiable` (`75.0` pts max across `d1..d6`): Exact reverse-mode discrete adjoint (`case_vjp`, `case_value_and_grad`, `Network.vjp`, `value_and_grad`, `venant.autodiff`) verified against central differences on 1st-order compound+lateral (`12` pts), 2nd-order 3-way junction reversals (`15` pts), wet/dry thin-film friction (`8` pts), Metal `4,032`-cell GPU VJP parity & `vjp / forward` runtime ratio (`20` pts; finite differences time out and score `0`), `256`-cell (`512`-parameter bed + Manning) L-BFGS-B bathymetry+roughness recovery (`15` pts), and high-level API/bridge (`5` pts).

---

## 3. Autonomous Hillclimb Loop Protocol

Execute an iterative, falsifiable scientific loop:

1. **Inspect State**: Read `/Users/jakegearon/projects/venant/benchmarks/hillclimb/ledger.jsonl` and the latest `bench-results/hillclimb_latest.json` so you never repeat a failed idea.
2. **One Hypothesis Per Iteration**: Formulate a single architectural, numerical, or systems hypothesis with expected impact on `speed_points`, `accuracy_points`, or `x_points_delta`.
3. **Implement & Test**:
   - Edit code cleanly and add targeted unit/edge/failure tests in `/Users/jakegearon/projects/venant/tests/` (verify new tests catch deliberate faults, then fix).
   - Rebuild with `cmake --build build --parallel`.
4. **Evaluate**: Run `evaluate.py --compare benchmarks/hillclimb/baseline_v0.json --output bench-results/hillclimb_latest.json`.
5. **Keep-or-Revert Decision**:
   - **KEEP** if `comparison.eligible_to_keep == true` AND (`total_hillclimb_score > best_score + 0.3` OR a new capability/test passes with zero score regression `>= -0.2`):
     - Append a JSON line to `/Users/jakegearon/projects/venant/benchmarks/hillclimb/ledger.jsonl`:
       `{"iter": k, "status": "kept", "hypothesis": "...", "total_score": ..., "speed_x": ..., "acc_x": ..., "x_score": ..., "commit": "..."}`
     - Commit atomically on `feat/hillclimb-diff` with an imperative `<= 72`-char subject.
   - **REVERT** if any gate fails, `eligible_to_keep == false`, or `total_hillclimb_score` fails to improve:
     - Revert code edits (`git checkout -- include src python tests CMakeLists.txt` and remove any untracked code files),
     - Append a `"status": "reverted"` JSON line to `/Users/jakegearon/projects/venant/benchmarks/hillclimb/ledger.jsonl` documenting the exact failure/metric delta and root cause, and commit `benchmarks/hillclimb/ledger.jsonl` so history persists across iterations.

---

## 4. Exact Differentiable API Contract (Required by `evaluate.py`)

Expose the following clean, typed public symbols from `/Users/jakegearon/projects/venant/python/venant/__init__.py` (implemented in C++/Metal via `/Users/jakegearon/projects/venant/include/venant/c_api.h` + `/Users/jakegearon/projects/venant/src/c_api.cpp` + Python wrapper module `/Users/jakegearon/projects/venant/python/venant/_adjoint.py` and optional zero-hard-dependency `/Users/jakegearon/projects/venant/python/venant/autodiff.py`):

1. **`VJPResult` (`@dataclass(frozen=True, slots=True)`)**:
   - `forward: Result`
   - `d_bed: np.ndarray` (`float64`, shape `(C,)` — partial derivative wrt `case.cells["bed"]` holding `case.initial["area"]` fixed!)
   - `d_width: np.ndarray` (`float64`, shape `(C,)`)
   - `d_side_slope: np.ndarray` (`float64`, shape `(C,)`)
   - `d_manning: np.ndarray` (`float64`, shape `(C,)`)
   - `d_storage_depth: np.ndarray` (`float64`, shape `(C,)`)
   - `d_storage_slope: np.ndarray` (`float64`, shape `(C,)`)
   - `d_initial_area: np.ndarray` (`float64`, shape `(C,)`)
   - `d_initial_discharge: np.ndarray` (`float64`, shape `(C,)`)
   - `d_boundary_base: np.ndarray` (`float64`, shape `(B,)`)
   - `d_boundary_samples: np.ndarray` (`float64`, shape `(S,)` — partial wrt `case.boundary_samples["value"]`)
   - `d_source_base: np.ndarray` (`float64`, shape `(L,)`)
   - `d_source_scale: np.ndarray` (`float64`, shape `(L,)`)
2. **`venant.case_vjp(case, *, duration, sample_interval, cotangent_stage=None, cotangent_discharge=None, cotangent_final_area=None, cotangent_final_discharge=None, max_step=180.0, cfl=0.45, backend="auto", scheme="second", cpu_threads=0, batch_steps=0, metallib=None) -> VJPResult`**
3. **`venant.case_value_and_grad(case, loss_fn, *, duration, sample_interval, ...) -> tuple[float, VJPResult]`**:
   - Runs **one** checkpointed forward pass, invokes `loss_val, cot_stage, cot_discharge, cot_final_area, cot_final_discharge = loss_fn(forward_result)`, and immediately runs the reverse pass from the in-memory checkpoints without repeating the initial forward pass (`~1.5x` faster for L-BFGS-B in `d5`!).
4. **`Network.vjp(self, *, duration, sample_interval, cotangent_stage=None, cotangent_discharge=None, cotangent_final_area=None, cotangent_final_discharge=None, ...) -> VJPResult`** and **`venant.value_and_grad(net, loss_fn, *, ...) -> tuple[float, VJPResult]`**:
   - **Gauge interpolation transpose detail**: When a `Network` gauge lies between two cell centers (`_GaugeSpec.right_cell is not None`), `Network` registers two raw cell gauges in `case.gauges` and linearly interpolates `g = (1 - w)*raw_L + w*raw_R`. `Network.vjp` MUST transpose those weights (`cot_raw_L += (1 - w)*cot_g`, `cot_raw_R += w*cot_g`) before calling `case_vjp`!
5. **`venant.autodiff`**:
   - Imports cleanly with zero hard dependency on `torch` or `jax`. Exposes `torch_solve(...)` (`torch.autograd.Function`) and `jax_solve(...)` (`jax.custom_vjp`) lazily when `torch` or `jax` is installed.

---

## 5. Deep Research Playbook (High-ROI Technical Campaigns)

### Campaign A: All-Regime Non-Crashing Boundaries, 3-Way Junctions, & Fault-Isolated Ensembles (`+40 pts` on `X`)
- **Root Cause**: In `/Users/jakegearon/projects/venant/include/venant/physics.hpp` (`impedance`, `open_port`, `boundary_flux`, `junction_flux`, lines `182–366`), open boundaries and 3-way junctions return `invalid_port() -> {NaN, NaN}` whenever `w.h <= 1e-5` or `|w.u| >= c_eff` (`Fr >= 1`), crashing the entire run (and in ensembles, killing all 256 members if 1 particle touches `Fr >= 1`!).
- **Clean All-Regime Mathematical Solution**:
  1. **Boundaries (`boundary_flux`)**:
     - *Stage boundary* ($\eta_b$): Let $h_b = \max(0, \eta_b - z_b)$. Construct an exterior ghost state on `cell` geometry and evaluate HLL (`reconstructed_flux` on identical bed/geometry) or smooth regime-blended flux:
       - Wet & subcritical interior ($h > h_{\mathrm{dry}}, |u| < c$): if $h_b > h_{\mathrm{dry}}$, use outgoing Riemann invariant / impedance $q_b = Q - \sigma Y (h_b - h)$ when $h_b$ stays subcritical, or HLL Riemann flux between interior $(h, u)$ and exterior $(h_b, u_{\mathrm{ext}})$ (with $u_{\mathrm{ext}} = u + 2\sigma(c - c_b)$ clamped to prevent unphysical reverse cavitation, and $u_{\mathrm{ext}} = 0$ pool state when wetting a dry interior cell or draining over a dry sill $h_b = 0$!).
       - Supercritical outflow ($\sigma u \ge c$, `Fr >= 1` leaving domain): all characteristics exit the domain, so exterior state equals interior state $(h, u)$ (upwind flux `{Q, Q*u}`, `r5_supercritical_open_ports` & `r6_tidal_mudflat_port_drying`!).
       - Supercritical/dry-bed inflow: HLL between interior and exterior pool/inflow state smoothly wets dry cells and captures boundary hydraulic jumps without `NaN`!
     - *Discharge boundary* ($Q_b$, inward flow means $-\sigma Q_b > 0$):
       - If $Q_b == 0$ and $h \le h_{\mathrm{dry}}$: return `{0, 0}` (quiescent dry end).
       - If inward flow enters a dry or supercritical cell ($h \le h_{\mathrm{dry}}$ or $|u| \ge c$): prescribe exact mass flux `mass = Q_b` using a physically bounded inflow depth $h_{\mathrm{in}} = \max(h, h_c(|Q_b|), 10\,h_{\mathrm{dry}})$ where $h_c \approx (Q_b^2 / (g B_0^2))^{1/3}$ is critical depth, giving momentum flux $Q_b (Q_b / A_{\mathrm{conv}}(h_{\mathrm{in}})) + P(h_{\mathrm{in}}) - P(h)$ (`r2_dry_tributary_flash_inflow`, `r4`, `r5`!).
       - If outward flow demanded from a dry cell: clamp outward discharge smoothly to available cell water / zero (`{0, -P(h)}`).
  2. **3-Way Junctions (`junction_flux`) — Monotone HLL Virtual-Pool Closure**:
     - For each branch $k \in \{1, 2, 3\}$ with outward sign $\sigma_k \in \{-1, +1\}$ (`+1` at `right_end`, `-1` at `left_end`) and interior outward velocity $u_{\mathrm{out},k} = \sigma_k u_k$:
       - Define the outward HLL flux $F_k(\eta_J)$ between interior state $(z_{b,k}, h_k, u_{\mathrm{out},k})$ and a virtual junction pool at water-surface elevation $\eta_J$ ($h_{J,k} = \max(0, \eta_J - z_{b,k})$, pool velocity $u_{J,k} = 0$ when dry/backflowing or subcritical characteristic match).
       - Even better: when all active wet branches are subcritical ($\max_k \mathrm{Fr}_k < 0.95$) and $\eta_J > z_{b,k} + h_{\mathrm{dry}}$, the existing fast analytic linear-admittance formula (`physics.hpp:351-365`) is exact and $C^\infty$; when ANY branch is dry ($h_k \le h_{\mathrm{dry}}$ or $\eta_J \le z_{b,k} + h_{\mathrm{dry}}$) or transcritical/supercritical ($\mathrm{Fr}_k \ge 0.90$), solve the scalar mass-conservation equation $\Phi(\eta_J) = \sum_{k=1}^3 F_{A,\mathrm{out},k}^{\mathrm{HLL}}(\eta_J) = 0$ via 6–8 iterations of bracketed Newton-bisection!
       - Check its properties: (a) strictly non-increasing in $\eta_J$; (b) dry perched tributary with $z_{b,k} > \eta_J$ and $h_k = 0$ automatically yields $F_k(\eta_J) = (0, 0)$ (`r1`); (c) supercritical tributary flowing *into* the junction ($u_{\mathrm{out},k} > c_k$) has HLL left speed $u_{\mathrm{out},k} - c_k > 0$, so HLL automatically locks $F_{A,\mathrm{out},k} = \sigma_k Q_k$ independent of $\eta_J$ while subcritical branches absorb the exact mass (`r4`)!; (d) exact mass conservation $F_{A,\mathrm{out},3} = -(F_{A,\mathrm{out},1} + F_{A,\mathrm{out},2})$ to machine precision; (e) smooth Implicit Function Theorem derivative $\mathrm{d}\eta_J = -(\partial \Phi / \partial \eta_J)^{-1} \sum_k (\partial \Phi / \partial U_k)\,\mathrm{d}U_k$ for Campaign C!
  3. **Legacy Crash Tests to Upgrade**:
     - Update the old negative assertions that previously tested for open-port exceptions in:
       - `/Users/jakegearon/projects/venant/tests/verification.cpp` (lines `413–440`: `expect_port_error` cases $\to$ verify finite states & mass conservation instead!)
       - `/Users/jakegearon/projects/venant/tests/test_python_api.py` (lines `235–254`, `282–288`, `318–324`)
       - `/Users/jakegearon/projects/venant/tests/test_diagnostics.py` (lines `112–125`, `245–290`: keep `inspect_network` warning/diagnostic codes informative or adjust tests consistently; Note `evaluate.py` runs `test_python_api.py`, `test_compound_storage.py`, `test_lateral.py`, `test_ensemble.py`, `test_inversion.py`, and `ctest -L cpu` / `ctest -L metal`, while all `tests/*.py` should stay clean).
  4. **Per-Member Ensemble Isolation (`r7_ensemble_fault_isolation`)**:
     - With all-regime ports/junctions + **per-member CFL / sub-domain `Clock[m]`** (or independent member sub-stepping / fallback), member 7's extreme supercritical drain in `r7` neither throws `NaN` nor corrupts/throttles healthy members `0..15`!

### Campaign B: Non-Prismatic Moving-Water Accuracy & Endpoint Reconstruction (`+40 to +80 pts` on Accuracy)
- **Root Cause 1 — Moving-Water Width-Step Flux Truncation (`/Users/jakegearon/projects/venant/include/venant/physics.hpp`, lines `109` & `139–175`)**:
  - `water(left, state_L)` computes `wl.u = Q_L / conveyance_area(left.width, wl.h)`.
  - Then `reconstructed_flux` sets `width = min(left.width, right.width)` and computes `a_conv_l = hl * (width + side_slope * hl)` and **`ql = ul * a_conv_l = Q_L * (width_min / left.width)`**!
  - Whenever $B_L \ne B_R$, steady flow ($Q_L = Q_R = Q_0$) is **truncated by $B_{\min}/B_L$ at the interface**, producing `6.11 cm` 1st-order stage error and `0.944%` steady discharge error in `a1`!
  - **Fix**: Keep Audusse hydrostatic reconstruction for lake-at-rest ($\eta^* = \max(z_{b,L}, z_{b,R})$, $h_L^* = \max(0, \eta_L - \eta^*)$, $h_R^* = \max(0, \eta_R - \eta^*)$), evaluate each side's true discharge with depth-ratio scaling $q_L^* = u_L A_{\mathrm{conv},L}(h_L^*)$ and $q_R^* = u_R A_{\mathrm{conv},R}(h_R^*)$ (so when $z_{b,L} = z_{b,R}$ in moving water, $h_L^* = h_L \implies q_L^* \equiv Q_L$ **identically even when $B_L \ne B_R$**!), and account for the lateral wall-pressure reaction $I_2$ / hydrostatic pressure difference using a well-balanced mean/shared depth $\bar{h} = \frac{1}{2}(h_L^* + h_R^*)$:
    - Notice: $\Delta P_{\mathrm{hydro}} = P(\bar{B}, \bar{m}, h_R^*) - P(\bar{B}, \bar{m}, h_L^*)$ vanishes **to exact machine zero** whenever $h_L^* == h_R^*$ (preserving `1e-15` FP64 and `1e-6` FP32 lake-at-rest in Gate 4!), while $q_L^* = u_L A_{\mathrm{conv},L}(h_L^*)$ and $q_R^* = u_R A_{\mathrm{conv},R}(h_R^*)$ preserve **exact moving-water mass flux $Q_L = Q_R$** and Bernoulli momentum balance across variable-width channels! Test carefully on both `a1` (Bernoulli Venturi + bridge step) AND Gate 4 (bumpy variable-width lake-at-rest)!
- **Root Cause 2 — Unlimited One-Sided Endpoint Slopes (`/Users/jakegearon/projects/venant/include/venant/muscl.hpp`, lines `81–87` & `186–189`)**:
  - At every 3-way junction and boundary cell (`left_dx == 0` or `right_dx == 0`), `limited_slope` returns an unlimited one-sided slope until `!safe_face` abruptly drops the cell to 1st-order `{center, center}` (creating both coarse-junction error in `a4` and a discontinuous threshold for Campaign C's gradients!). Use bounded/zero-clamped or neighbor-consistent endpoint reconstruction and smooth blending in `safe_face`.

### Campaign C: Checkpointed Reverse-Mode Discrete Adjoint on CPU FP64 & Metal GPU (`+65 to +75 pts` on `X`)
- **Key Architectural Advantage of `venant`**:
  - Every physics kernel in `/Users/jakegearon/projects/venant/include/venant/physics.hpp` and `/Users/jakegearon/projects/venant/include/venant/muscl.hpp` is **already templated on `template<class T> VENANT_HD`** using only `smaller`, `larger`, `fabs`, `sqrt`, and `positive_cbrt`!
  - **Register-Resident Local `Dual<T, K>` Jacobian-Transpose Trick**:
    - Each interior face (`reconstructed_flux` or `muscl_flux`) or 3-way junction (`junction_flux`) has tiny fixed local arity! You can either:
      1. Overload `Dual<T, K>` (`VENANT_HD`, works identically in C++20 CPU, Metal Shading Language, and CUDA!) to evaluate exact local face/cell Jacobians in registers with zero manual derivative bugs, and multiply upstream state cotangents $\bar{U}^{n+1}$ by those local Jacobians in reverse time order; **OR**
      2. Write clean, modular `VENANT_HD` reverse pullback functions verified term-by-term against `Dual<double, 1>`.
  - **Implicit Function Theorem for Stiff Manning Drag** (`solve_quadratic_drag` in `physics.hpp:386-391` and `imex_stage1`/`imex_stage2` in `muscl.hpp:27-78`):
    - Forward solves $Q + \alpha |Q| Q = R$ with $\alpha = \Delta t \, g n^2 / (A_{\mathrm{conv}} R_h^{4/3})$.
    - Pullback is algebraic, branch-free, and unconditionally bounded as $\alpha \to \infty$ ($H \to 0$):
      $$\bar{R} = \frac{\bar{Q}}{1 + 2\alpha |Q|}, \qquad \bar{\alpha} = -\bar{R} \, |Q| Q$$
  - **Windowed Checkpointing**:
    - Record the forward step schedule $\{t_n, \Delta t_n, \text{write\_sample}_n\}_{n=0}^{N-1}$ (`~16 B/step`) and save state checkpoints `State<T>` every $K$ steps (e.g. $K = 16$ or $32$; on `4,032` cells $\times$ `1,856` steps, $K = 16$ uses `< 4 MB` of Metal buffer memory!).
    - Backward sweep steps $w = W-1 \downarrow 0$: recompute the $K$ forward states in a preallocated `[K][cells]` ring buffer on GPU/CPU, inject gauge sample cotangents (`hydrograph_sample` pullback onto `cell.bed` and `state.area` / `state.discharge`) whenever `write_sample_n` fired, and propagate $(\bar{A}, \bar{Q})$ backward from $n+1 \to n$ while accumulating parameter gradients `d_bed`, `d_manning`, `d_width`, `d_side_slope`, `d_storage_depth`, `d_storage_slope`, `d_boundary_base`, `d_boundary_samples`, `d_source_base`, `d_source_scale`, plus final `d_initial_area`, `d_initial_discharge` at $n = 0$!
    - On Metal (`d4`), keep the entire $K$-step forward-recompute + backward-adjoint window inside batched `MTLCommandBuffer` dispatches so `vjp_s / forward_s` hits `~1.8–2.5x` (`20/20` points on `d4`!).

### Campaign D: Breaking the CPU, Metal, Ensemble, & Warm-Start Speed Ceilings (`+70 to +140 pts` on Speed)
1. **Native C++ `venant_warm_start` (`w5`: `0.144 s -> < 0.004 s`)**:
   - Port steady GVF backwater integration from Python `scipy.optimize.brentq` (`/Users/jakegearon/projects/venant/python/venant/_hydraulics.py`) into C++ (`/Users/jakegearon/projects/venant/src/model.cpp` + `c_api.h`) using fast bracketed Newton-secant solver!
2. **Multicore CPU L1-Tiled Fusion & NEON Vectorization (`w3`: `0.599 s -> < 0.14 s`)**:
   - In `/Users/jakegearon/projects/venant/src/cpu.cpp` (lines `446–540`), 2nd-order currently executes **6 `run_tiles` thread barriers per time step** and sweeps a global `128 B/cell` `reconstructions[]` vector through DRAM/L3 while calling non-vectorizable libm `std::cbrt` in `manning_coeff`.
   - Fuse reconstruction + flux + stage update inside L1-resident tiles (`512–1,024` contiguous cells + 2-cell halo per thread tile), dropping barriers from **`6/step` to `2/step`**, eliminating the global `reconstructions` & `faces` sweeps, and replacing `r * std::cbrt(r)` with fast vectorizable math (e.g. fast cube-root + 2 Halley/Newton iterations in FP64 to `1e-16` relative accuracy).
3. **Metal 2nd-Order Acceleration (`w1`: `0.237 s`, `w2`: `0.153 s`)**:
   - In `/Users/jakegearon/projects/venant/src/muscl.metal` (lines `137–156` & `255–275`), every warp boundary (`lane == 1`) and group edge recomputes a full 3-cell `reconstruct(link.left, ...)` from global DRAM even though `tid - 1` (`lane == 0` halo thread!) **already reconstructed that exact cell**! Sharing `recon.right` (or compacting `ReconstructedFace` by dropping constant `storage_depth`/`storage_slope`) eliminates all duplicate warp-edge global reads and reconstructions.
   - In `/Users/jakegearon/projects/venant/src/metal.mm` (lines `434–500`), pipeline `MTLCommandBuffer` execution (avoid CPU stall every small batch when no interval boundary is crossed, tune `batch_steps` for `4k`-cell networks where `1,856` steps currently break into multiple synchronous waits), and cache/hint monotonic `BoundarySample` indices instead of full binary search from `0` on every substep.
   - Investigate **Well-Balanced MUSCL-Hancock** (1 Riemann solve per step at `CFL ~ 0.70–0.80` vs 2 Riemann solves per step at `CFL = 0.40`, cutting total GPU passes by `~3x`!) OR threadgroup multi-step temporal blocking — keep ONLY if `venant_order_convergence` and `a1..a4` accuracy strictly hold or improve!
4. **Zero-Copy C++ Ensemble Broadcast & Per-Member CFL Decoupling (`w4`: `0.241 s -> < 0.10 s`)**:
   - In `w4`, `34%` of wall time is Python `sweep_ensemble` copying 256 `Network`/`Case` arrays, AND 4 high-energy outlier realizations (`inflow_scale = 2.6, manning_scale = 0.58`) force all 256 members onto their tiny global `clock.dt`! Moving parametric sweep expansion into C++ and supporting per-member `Clock[m]` (so each member advances at its own `dt_m` and finishes when `interval_m == interval_count`) slashes both host overhead and wasted GPU steps!

---

## 6. Stopping Condition & Required Final Deliverables

Do **not** stop after initial feature implementation. Continue climbing until **either**:
- **Target Mastery Reached**:
  1. `hard_gates.all_passed == true`
  2. `x_regime.score == 40.0` (`8/8` all-regime cases passing)
  3. `x_differentiable.score >= 68.0` (`/ 75.0`, with Metal 4k GPU VJP working and `< 3.0x` forward runtime)
  4. `speed_geomean_x >= 2.20` (`speed_points >= +78`)
  5. `accuracy_geomean_x >= 1.80` (`accuracy_points >= +58`)
  6. `total_hillclimb_score >= 245.0` (keep pushing past `300+` if clear gains remain!),
- **OR Convergence**: At least `20` full scored iterations are logged in `/Users/jakegearon/projects/venant/benchmarks/hillclimb/ledger.jsonl` AND `4` consecutive distinct well-engineered hypotheses fail to improve `total_hillclimb_score` by `>= 0.5` points after all `x_regime` and `x_differentiable` benchmarks are implemented.

### Required Final Closeout Artifacts
1. `/Users/jakegearon/projects/venant/benchmarks/hillclimb/ledger.jsonl` — complete chronological log of every kept and reverted experiment.
2. `/Users/jakegearon/projects/venant/benchmarks/hillclimb/final_receipt.json` — full non-`--quick` output of `evaluate.py --compare benchmarks/hillclimb/baseline_v0.json --output benchmarks/hillclimb/final_receipt.json` on the final committed `HEAD`.
3. `/Users/jakegearon/projects/venant/benchmarks/hillclimb/SUMMARY.md` — concise factual summary of what now exists, baseline-vs-final table across every sub-metric, and absolute paths of modified/added files.
