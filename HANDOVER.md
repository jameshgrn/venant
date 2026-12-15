# Handover: `venant` 1D Saint-Venant GPU Solver Paper (Complete) & Multi-River SWOT Backwater $M_1 \to M_2$ Research Track

**Date:** 2026-12-15T13:45:00-08:00  
**Prior Conversation ID:** `169809bb-b902-43a9-97fa-55b015375f01`  
**Full Raw Transcript (persists across folder renames):** `/Users/jakegearon/.gemini/antigravity/brain/169809bb-b902-43a9-97fa-55b015375f01/.system_generated/logs/transcript.jsonl` (and `transcript_full.jsonl`)  
**In-Repo Artifact & Review Archive:** `notes/session_169809bb_archive/` (52 figures, HTML explorers, SWOT galleries, bathymetry outreach drafts, writing audit script, and 3 rounds of Codex + Claude Opus adversarial reviews)  
**Context:** Completed the full C++20/Metal/CUDA/Python solver implementation, Linux NVIDIA L40S SLURM benchmarks on UNC's River cluster, three rounds of dual-model (`gpt-6.1-terra` Codex + `claude-opus-5-5` Opus) adversarial review, and full rename from `hydro` $\to$ `venant`. The pure solver manuscript (`paper/arxiv/venant_arxiv.pdf`) and JOSS draft (`paper/joss/paper.md`) are finalized and intentionally separated from the multi-river SWOT backwater geomorphology paper (`benchmarks/mississippi_900km/` + `notes/session_169809bb_archive/`).

---

## Hard Standing Constraints (Read First!)

1. **NO GitHub / public git pushes without explicit user instruction**: User requested `"dont put this in github or anything rn"` — do not push, open PRs, or publish until Jake asks.
2. **Read-only on `/Users/jakegearon/projects/thalweg`**: Never modify `/Users/jakegearon/projects/thalweg`.
3. **Strict two-paper separation**:
   - **Paper 1 (`paper/arxiv/venant_arxiv.tex` & `paper/joss/paper.md`)** is a **100% pure 1D Saint-Venant GPU solver paper** (`Antigravity` [Google DeepMind], `GPT` [OpenAI], `James H. Gearon` [UNC Chapel Hill EMES, `james.gearon@unc.edu`]). Zero SWOT, SWORD, ICESat-2, or EKI mentions belong in `paper/arxiv/` or `paper/joss/`.
   - **Paper 2 (Geomorphology / SWOT Backwater $M_1 \to M_2$ Scour Trough)** lives separately; all prototypes, data staging, and figures from this session are preserved in `benchmarks/mississippi_900km/` and `notes/session_169809bb_archive/`.
4. **Fluvial notation & writing rules**: Always use `B_0` / `B` for width, `H` for depth, `U` for velocity, `\mathrm{Fr}` for Froude number, `\chi` for wetted perimeter, and follow `/Users/jakegearon/projects/final_cross_sectioner/Rules_of_Science_Writing_v4.md` (excluding the banned-words list, verified via `notes/session_169809bb_archive/audit_v4_pure_solver.py`).
5. **Keep `Cell<T>` at `32 B/cell`** in `include/venant/types.hpp` (do not bloat the hot GPU struct).

---

## Current State Across Both Tracks

| Track / Component | Status | Location | Notes |
|---|---|---|---|
| `venant` C++20 / Metal / CUDA / Python rename | **Done (100%)** | `include/venant/`, `src/`, `python/venant/`, `pyproject.toml`, `CMakeLists.txt` | Replaced `hydro` $\to$ `venant` with zero deprecation shims; `ctest -L cpu` (`3/3`), `ctest -L metal` (`3/3`), `pytest` (`26 passed`), `ruff`, and `ty` all pass. |
| Pure solver arXiv paper & tarball (Round-3 revised) | **Done (100%)** | `paper/arxiv/venant_arxiv.tex`, `paper/arxiv/venant_arxiv.pdf`, `paper/arxiv/venant_arxiv_submission.tar.gz` | 22 pages, `0` LaTeX warnings/bad boxes, `0` Ruleset v4 violations, `0` SWOT/stale hits. |
| JOSS companion draft | **Done (100%)** | `paper/joss/paper.md`, `paper/joss/paper.bib` | Synced with `venant` rename and Round-3 metrics. *(Note: JOSS currently restricts AI coauthorship, so Jake plans to self-host / arXiv the agent-coauthored paper.)* |
| River L40S SLURM benchmarks (Jobs `9053–9055, 9063, 9276`) | **Done (100%)** | `bench-results/multi_platform/river_l40s_review/` (`r2_06/`, `r3_07/`) | All L40S CUDA (`FP32+Kahan` & `FP64`), `nsys` LISFLOOD-FP 8.3 pure-kernel profiles, `ncu` permission receipt, EPYC Socket-0 NUMA/SIMD disassembly, and SPRNT 1.3.7 runs retrieved locally. |
| Multi-river SWOT $M_1 \to M_2$ & shear-regime prototypes | **Ready for Paper 2** | `benchmarks/mississippi_900km/`, `notes/session_169809bb_archive/` | 923-km Lower Miss calibration + Case A normal-grade ablation + 13-river SWOT `RiverSP` overlay + $U/u_*$ & $\tau_*$ collapse + bathymetry outreach drafts. |

---

## Track 1 Summary: Pure Solver Paper (`venant`)

- **Core Architecture**:
  - Single header-only templated C++20 physics core (`include/venant/physics.hpp`, `include/venant/muscl.hpp`, `VENANT_HD`) compiled across Apple Metal (`-fno-fast-math`), NVIDIA CUDA (`cuda` `FP32+Kahan` and native `cuda-fp64` with dual-parity `cudaGraphExec_t` replay), and x86/ARM multicore CPUs.
  - Compound trapezoidal active conveyance $A_{\mathrm{conv}}(H)$ separated from quadratic off-channel dead storage $A(H)$; Audusse bed-step hydrostatic reconstruction on shared interface section; cancellation-free factored $\Delta P$; stiffness-blended MC-IMEX-RK2 (`CFL <= 0.40`) with positivity/celerity fallbacks; 32-lane warp register flux shuffles (`__shfl_up_sync` / `simd_shuffle_up`); IEEE-754 Kahan `area_err` register on wetted area $A$.
  - `venant.solve_ensemble` / `venant.sweep_ensemble` packs $M$ realizations of a $C$-cell network into one $(M \times C)$-cell GPU dispatch, exporting zero-copy Arrow PyCapsule streams to DuckDB/Polars/Pandas/xarray.
- **Headline Verified Results**:
  - **Scaling & STREAM Triad**: `36.6×` peak L40S wall speedup over 32-thread single-socket EPYC 9275F FP64 at `262k` cells (`21.7×` at `2.10M` cells: `8.7×` Triad hardware ratio $\times$ `2.8×` utilization advantage over scalar `%xmm` SSE2 CPU loops); `89.7–98.1%` of L40S GDDR6 STREAM Triad (`621.8–680.5 GB/s`) across `2.10–8.39M` cells (`93.5–98.0%` in 1st order on M3 Max Metal).
  - **Ensembles**: `256`-member 520-cell Sacramento Delta runs in `0.531 s` wall (`0.357 s` GPU batch = `279.7 GB/s`, `2.07 ms/run`, `122.2×` faster than 256 sequential GPU launches, `10.7×` faster than 32 independent CPU processes); `256`-member 923-km corridor runs in `1.004 s` wall (`0.295 s` GPU batch = `561.3 GB/s`, `80.9%` Triad).
  - **Competitors**: Beats `LISFLOOD-FP 8.3` by `1.39–7.75×` in matched-order CLI wall time and `55.2×` (`FV1`, `13.8×` per cell-step) to `106.6×` (`FV2`, `26.7×` per cell-step) against unprivileged `nsys` pure GPU kernel sums at `6.36–7.09×` lower Ritter RMSE; beats 32-process `SPRNT 1.3.7` across 64-member reversing Y-junction ensembles by `2.30–36.4×` at `20.8–62.1×` lower self-convergence stage error.
  - **Convective & Field Benchmarks**: Retaining $\partial_x(Q^2 / A_{\mathrm{conv}})$ adds `8.7%` per-step cost and avoids `32.7 cm` steady and `72.0 cm` unsteady flood-pulse constriction stage deficits. Explicit gauge-provenance taxonomy across 1985 Mississippi–Ohio, 2025 Willamette (`154` NHDPlus reaches), 2025 looped Sacramento Delta (`64` reaches, tidal reversals $Q < 0$), and 2025 surveyed Lower Mississippi (`398.5 km`), reporting full uncensored NSE ranges (`-0.40` to `0.97` in $Q$; `-1.13` to `0.98` in raw stage).

---

## Track 2 Summary: SWOT Backwater $M_1 \to M_2$ Geomorphology Research (Preserved Context)

All scripts live in `benchmarks/mississippi_900km/` (and `benchmarks/lower_mississippi/swot_real_inversion.py`, `benchmarks/sacramento_delta/real_swot_eki.py`), and all generated figures/galleries/HTML widgets are archived in `notes/session_169809bb_archive/`:

1. **Lower Mississippi 923-km Calibration & Case A Normal-Grade Experiments** (`benchmarks/mississippi_900km/{calibrate.py, run_case_a.py, plot_normal_grade.py, plot_m2_threshold.py, plot_swot_m2_overlay.py}`):
   - Replacing the natural overdeepened M1 scour trough (`-30 to -45 m` bed below sea level) with a constant normal-grade slope while holding Gulf stage fixed (`Case A`, `notes/session_169809bb_archive/case_a_normal_grade.png`) forces dramatic $M_2$ convective acceleration toward the mouth at flood discharge.
   - On the *existing* surveyed CoNED/eHydro bed (`notes/session_169809bb_archive/swot_m2_overlay.png`), 13 SWOT `RiverSP` epochs track the `venant` Saint-Venant velocity fan right up to the $M_1 \to M_2$ crossover at $Q^* \approx 33.3 \times 10^3\ \mathrm{m^3/s}$ below ORCS — almost dead-on the Bonnet Carré Spillway operational cap (`1.25M cfs = 35.4k m³/s`), which clips modern $M_2$ trough-scour events that historical 1927 / Project Flood discharges (`48k–63k m³/s`) enter!
   - Total sand transport nonlinearity $q_s \propto \tau_*^{5/2} \propto U^5$ comes from **Engelund & Hansen (1967)** (and Nittrouer et al. 2012 / Lamb et al. 2012 backwater morphodynamics), *not* Bagnold.
2. **Multi-River SWOT Fleet, Dimensionless Scaling, & Shear Regimes** (`benchmarks/mississippi_900km/{stage_multi_river_inputs.py, plot_multi_river_swot_m2.py, plot_shear_backwater_regimes.py, plot_morphodynamic_blindspots.py}`):
   - Gallery & interactive explorer: `notes/session_169809bb_archive/multi_river_swot_gallery.md` and `notes/session_169809bb_archive/multi_river_swot_explorer.html`.
   - Velocity-over-shear-velocity ($U / u_* = \sqrt{8 / f} = C_z / \sqrt{g} = R_h^{1/6} / (n \sqrt{g})$) and Shields stress $\tau_*$ regime maps (`notes/session_169809bb_archive/shear_backwater_regimes.png` and `morphodynamic_blindspots.png`) separate friction-controlled vs backwater-controlled momentum balance and highlight where WSE-only inversion goes blind as $\mathrm{Fr} \to 0$ unless high-flow $M_2$ epochs or multi-discharge mass conservation constrain bathymetry.
   - Focus for free-flowing vs regulated rivers + literature-informed bankfull $Q_{\mathrm{bf}}$ (rather than blanket $Q_2$) + humanized bathymetry data-request email drafts for librarian/agency outreach are saved in `notes/session_169809bb_archive/bathymetry_request_emails.md`.

---

## Build & Verification Commands (After Folder Move to `/Users/jakegearon/projects/venant`)

> **macOS CommandLineTools vs Xcode SDK note**: If `/Library/Developer/CommandLineTools/SDKs/MacOSX27.2.sdk` gives a `tapi error: malformed file` during CMake link checks, pass Xcode's SDK explicitly via `-DCMAKE_OSX_SYSROOT` as shown below:

```sh
rm -rf build
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_OSX_SYSROOT=/Applications/Xcode.app/Contents/Developer/Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk
cmake --build build --parallel

ctest --test-dir build -L cpu --output-on-failure
ctest --test-dir build -L metal --output-on-failure
uv run --no-sync pytest -q tests/test_python_api.py tests/test_cli_and_mcp.py tests/test_ensemble.py tests/test_thalweg_hydraulics.py
uv run --no-sync ruff check python tests benchmarks
uv run --no-sync ty check python tests
```

## Next Steps (When Resuming in `/Users/jakegearon/projects/venant`)

1. **Rebuild `build/` once after moving the outer folder** using the CMake snippet above (since CMake caches absolute source paths).
2. **Host / post Paper 1 (`venant`)** whenever ready using `paper/arxiv/venant_arxiv.pdf` and `paper/arxiv/venant_arxiv_submission.tar.gz`.
3. **Spin up Paper 2 (SWOT Backwater $M_1 \to M_2$ & Shear Regimes)** — either in a dedicated new paper repo (`/new-paper` skill) importing `venant`, or continuing from `notes/session_169809bb_archive/multi_river_swot_gallery.md` and `bathymetry_request_emails.md`.
