# Handover: `venant` Differentiable + All-Regime Dual-Platform Hillclimb Complete (`M3 Max Metal` + `Dual NVIDIA L40S`) & Pure-Solver / SWOT Tracks

**Date:** 2026-12-15T22:18:00-05:00  
**Branch:** `feat/hillclimb-diff` (branched from pre-hillclimb snapshot `feat/venant-baseline`; `main` untouched at `f7570ae`)  
**Current Conversation ID:** `67782c4c-e4c6-4f20-8f63-9284ce57c68d` (prior pure-solver paper & SWOT track conversation: `169809bb-b902-43a9-97fa-55b015375f01`)  
**Context:** Completed two rounds of tamper-proof dual-hardware hillclimbing (Round 1 `hillclimb-v0 -> e5233e0`, Round 2 `hillclimb-v1 -> 57f2eb7` + Linux `WorkerPool` SPSC spin-park fix) across local Apple Silicon M3 Max (`Metal` + ARM P-core CPU) and UNC River's SLURM node (`2 x NVIDIA L40S` GPUs + Dual-Socket AVX-512 AMD EPYC 9275F). `paper/` remains byte-identical (`0` diff vs `feat/venant-baseline`), and nothing has been pushed to any remote.

---

## Hard Standing Constraints (Read First!)

1. **NO GitHub / public git pushes without explicit user instruction**: Do not run `git push`, `gh pr`, or publish externally until Jake asks.
2. **Read-only on `/Users/jakegearon/projects/thalweg`**: Never modify `/Users/jakegearon/projects/thalweg`.
3. **Strict two-paper separation**:
   - **Paper 1 (`paper/arxiv/venant_arxiv.tex` & `paper/joss/paper.md`)** is a **100% pure 1D Saint-Venant GPU solver paper** (`0` bytes modified during hillclimbing; verified against `feat/venant-baseline`). Zero SWOT, SWORD, ICESat-2, or EKI mentions belong in `paper/arxiv/` or `paper/joss/`.
   - **Paper 2 (Geomorphology / SWOT Backwater $M_1 \to M_2$ Scour Trough)** lives separately; prototypes and figures from `169809bb` remain in `benchmarks/mississippi_900km/` and `notes/session_169809bb_archive/`.
4. **32-byte GPU cell budget**: `sizeof(venant::Cell<float>) == 32` bytes (`sizeof(venant::Cell<double>) == 64` bytes) in `include/venant/types.hpp`.
5. **River cluster safety (`river-access` skill)**: Use only `river` / `river_rsync` zsh helpers (or `./benchmarks/hillclimb/run_river_2xl40s.sh` on SLURM `LocalQ --gres=gpu:l40s:2`); never invoke raw `ssh`/`scp`/`rsync`, never run compute on River's login node, and stop fail-closed without retry on auth errors.

---

## Completed State Across All Tracks

| Component / Track | Status | Location | Verified Metrics / Notes |
|---|---|---|---|
| **All-Regime Non-Crashing Physics (`r1..r8`)** | **Done (`40/40`)** | `include/venant/physics.hpp`, `include/venant/muscl.hpp` | Dry tributaries, flash-flood dry wetting, tributary draining dry, supercritical confluences & open ports, tidal mudflat sill drying, and fault-isolated ensembles all pass without `NaN` across CPU, Metal, and CUDA. |
| **2.02× Moving-Water & Wave Accuracy** | **Done** | `include/venant/physics.hpp`, `include/venant/muscl.hpp` | Non-prismatic steady Bernoulli stage error dropped `20.74 -> 4.71 mm` (`4.40×`), steady $Q$ error `0.944% -> 0.465%`, transient wave RMSE `6.88 -> 3.73 mm`, while preserving machine-zero lake-at-rest (`1.78e-15 m` FP64, `~1e-6 m` FP32). |
| **Checkpointed CPU/Metal/CUDA Adjoints & `ensemble_vjp`** | **Done** | `include/venant/device_record.hpp`, `include/venant/device_pullback.hpp`, `src/adjoint.cpp`, `python/venant/_adjoint.py`, `python/venant/autodiff.py` | Device-resident GPU checkpointing (`<= 512 MiB`), `case_vjp`, `case_value_and_grad`, `Network.vjp`, `value_and_grad`, lazy `torch_solve` / `jax_solve`, and Dual-L40S sharded `venant.ensemble_vjp` (`12.88×` Metal / `14.73×` Dual-L40S speedup on 16 events with `0.0` rel diff). |
| **Dual-L40S Forward Ensembles, Native C++ `warm_start`, & Lock-Free CPU** | **Done** | `src/cuda.cu`, `src/model.cpp`, `src/cpu.cpp` | Native C++ `warm_start` (`4.9–5.3 ms` on `4k` cells, `29–38×` faster); Dual-L40S sharded `256`/`512` sweeps (`52.6 ms` / `79.9 ms`, `2.17–2.46×` faster); Apple P-core + Linux SPSC spin-park `WorkerPool` (`W3 = 343.6 ms` M3 Max [`1.59×` vs `v0`], **`106.2 ms` EPYC [`2.62×` vs `v0`]**). |
| **Pure Solver Paper 1 (`paper/`)** | **Done & Untouched** | `paper/arxiv/venant_arxiv.pdf`, `paper/arxiv/venant_arxiv_submission.tar.gz`, `paper/joss/paper.md` | Verified `0` bytes changed relative to `feat/venant-baseline`. |
| **SWOT Backwater $M_1 \to M_2$ Prototypes (Paper 2)** | **Ready for Paper 2** | `benchmarks/mississippi_900km/`, `notes/session_169809bb_archive/` | Now has `venant.value_and_grad` and `venant.ensemble_vjp` available for multi-epoch variational SWOT bathymetry + roughness assimilation alongside EKI. |

---

## Hillclimb Provenance & Receipts

- **Round 1 (`hillclimb-v0` [`22b577f`] $\to$ `e5233e0`)**:
  - `benchmarks/hillclimb/SUMMARY_round1.md`, `benchmarks/hillclimb/ledger_round1.jsonl`, `benchmarks/hillclimb/round1_receipt_metal.json` (`+179.760`), `benchmarks/hillclimb/round1_receipt_river_2xl40s.json` (`+196.493`).
- **Round 2 + Linux `WorkerPool` + Claude Opus Review Hardening (`hillclimb-v1` [`864f150`] $\to$ `971ac4e`)**:
  - `benchmarks/hillclimb/SUMMARY.md`, `benchmarks/hillclimb/ledger.jsonl`, `benchmarks/hillclimb/final_receipt_metal.json` (`+23.649` over `v1`, `67.12/85` differentiability), `benchmarks/hillclimb/final_receipt_river_2xl40s.json` (`+37.325` over `v1`, `68.48/85` differentiability, SLURM job `9597`).

---

## Next Steps (Priority Order)

1. **Decide branch integration strategy (local only until Jake approves any remote push)**:
   - Keep `feat/venant-baseline` tagged/preserved for exact Paper-1 historical reproducibility, and merge `feat/hillclimb-diff` into `main` locally when ready for `venant` `v0.2` (differentiable + all-regime + Dual-GPU).
2. **Apply `venant.ensemble_vjp` + `venant.value_and_grad` to Paper 2 (Multi-River SWOT Backwater $M_1 \to M_2$ Bathymetry Inversion)**:
   - Jointly invert longitudinal bed elevation $z_b(x)$ and Manning $n(x)$ across all 13 SWOT `RiverSP` discharge epochs simultaneously in a single Dual-L40S batched L-BFGS-B / Gauss-Newton loop (`< 0.1 s` per 16-epoch gradient evaluation on River's `2 x L40S`!).
3. **Optional future solver architecture tracks (only if needed by Paper 2)**:
   - Persistent cooperative CUDA kernel (`cudaLaunchCooperativeKernel`) for `< 32k`-cell single-network solves on L40S, and smooth thin-film wetting-front regularization if variational inversion ever targets dry floodplain margins.
