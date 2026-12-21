# Changelog

All notable changes to `venant` are documented in this file.

## [Unreleased]

### Removed
- Stdio MCP server (`python -m venant.mcp`, the `venant-mcp` script, and its `venant_schema`, `venant_inspect`, `venant_warm_start`, `venant_solve`, and `venant_fit_transect` tools). The JSON CLI covers the same operations, and `venant.fit_transect` remains in the Python API.

### Fixed
- A still pool stays still across an abrupt change of section at the default CFL. The interior face that carries subcritical changes of section or bed now solves the two-section problem: discharge and Bernoulli head are continuous at the face, and each side's outgoing characteristic carries dQ = -/+ (g A / c) dH at that side's own impedance, as at a two-branch junction. Until now the face exchanged water at a mean of its two cells, so a cell r times narrower than its neighbor reacted about (r + 1) / 2 times faster than the time step allowed. A still pool beside a cell 10 times narrower ended 0.84 m from rest in first order and 4.36 m in second order, and one 20 times narrower aborted. Tabulated sections, serial links, a narrow cell on a sill or in a slot, a rectangular cell between trapezoids, and a narrow leveed cell among storage cells failed the same way. All now stay within their 1 mm disturbance with unchanged step counts.
  - Second order still drifts where widths alternate cell to cell by 5:1 or more. From a 1 mm disturbance in a 40-cell pool it ends 11 mm from rest after 2 h at 5:1, and 0.23 to 0.44 m at 10:1, 20:1 and 50:1, where the old face aborted; the old face already drifted at 4:1 (26 mm) and reached 0.37 m at 5:1. First order stays within 0.2 mm at every ratio measured, up to 50:1.
  - Results move wherever this face runs: at changes of section in both orders, at every bed step in first order, and in second order at the bed steps its limiter leaves on an uneven bed. On a uniform trapezoidal reach with 5 cm of cell-to-cell bed noise (dx = 200 m, 4 h flood pulse), gauge stage moves by up to 0.76 mm and discharge by 0.013% of peak in second order, and by 3.37 mm and 0.13% in first order. Second-order runs on smoothly sloped uniform reaches are unchanged bit for bit, because the reconstruction leaves no step at their faces.
  - On the four published bundles (24 h, second order), gauge stage moves by at most 6.1 mm. The tidal discharge at Rio Vista in the Sacramento bundle moves by up to 150 m^3/s (3.6% of peak), toward the converged answer: its largest difference from a 4x refined network falls from 457 to 331 m^3/s.
  - Stage error against each face's own fine grid: on a uniform reach with a smoothly sloped bed, first-order error falls by 2.2 to 2.7% at dx = 50 to 200 m, and second order is unchanged. On flat rectangular channels with a 2.5:1 width step (dx = 25 to 400 m) or a 400 m long 4:1 throat (dx = 25 to 200 m), second-order error falls by a factor of 1.5 to 6.6; a 400 m grid has no cell in the throat, and both faces give the same run there.
  - One measured case is worse in second order on coarse grids: a flood wave through a 3:1 throat on a sloped trapezoidal reach with a normal-depth outlet. Second-order stage error rises by 13.7% at dx = 200 m and 2.0% at 100 m, and falls by 4.6% at 50 m and 19.3% at 25 m. First-order error in that case falls by 15 to 28% at every spacing.
- Hot start continues time-varying forcing. `Network.set_state_from_result(result)` records the result's end time as the read-only `Network.start_time`, and `solve`, `vjp` / `value_and_grad`, `ensemble_vjp`, `solve_ensemble`, and `sweep_ensemble` evaluate boundary, lateral, structure, and breach inputs from that time and report `times` from it. Until now the second leg of a split run evaluated every time-dependent input from t = 0 again: a 500 m^3/s pulse run as 2 h + 2 h ended up to 2.16 m and 350 m^3/s below the continuous 4 h run.
  - `set_state_from_result(result, start_time=...)` places the state at another time; `start_time=0.0` restarts the clock. A result whose epoch differs from the network's needs an explicit `start_time`.
  - `inspect(duration=...)` checks series coverage over `[start_time, start_time + duration]`, and `solve_ensemble` rejects networks with different start times.
  - `warm_start()` and `venant warm-start` evaluate the forcing at `start_time` unless `t0` is given. For a network that starts at zero nothing changes.
  - `to_tables` / `from_tables` and bundles keep a non-zero start time as `start_time_s` (in the `cells` schema metadata and in `manifest.json`). A manifest without the key starts at 0.
- Sweep members can start from their own steady state. `sweep_ensemble(..., warm_start=True)` and `venant sweep --warm-start` solve each member's steady gradually varied flow after its parameters are applied, with the forcing at the network's `start_time`, so the sweep equals `solve_ensemble` over the networks its rows describe, each warm-started. Until now every member started from the base network's initial state: after `warm_start()` on a 20 km reach at 150 m^3/s, the `manning_scale = 2` member began 1.39 m below its own steady stage and was still 0.29 m away after 6 h, so early ensemble spread was spin-up.
  - The default stays `warm_start=False`, which keeps that shared start (with depth held under `bed_offset` and `width_scale`) for a hot-started or observed base state.
  - The steady solves run in Python, one per member, before the dispatch: about 0.1 ms for a 125-cell reach and up to about 12 ms for the branched and looped networks timed. A member whose steady state cannot be solved raises with its `run_id`.

## [0.4.0b1] - 2026-12-18

Public beta release preparing `venant` for standalone Python installation and open scientific use.

### Added
- `scikit-build-core` build backend (`pyproject.toml`, CMake `install(...)` rules, `VENANT_BUILD_TOOLS=OFF`, universal `py3` wheel tag) so `pip install .` / `pip install git+...` compiles and bundles `libvenant_c` and `venant.metallib` inside the installed package.
- Package-local shared library and Metal shader lookup in `python/venant/_core.py`.
- Three standalone runnable examples under `examples/` (`01_river_flood.py`, `02_gpu_ensemble.py`, `03_adjoint_inversion.py`).
- Human-facing technical overview manuscript and figures under `paper/overview/` ([venant_overview.pdf](paper/overview/venant_overview.pdf)).
- Repository metadata and governance files (`CITATION.cff`, `CONTRIBUTING.md`, `CHANGELOG.md`) and standalone wheel smoke tests in GitHub Actions CI.

### Changed
- Exported the remaining 11 structure and storage constants (`BRIDGE_STRUCTURE`, `CULVERT_STRUCTURE`, `PUMP_STRUCTURE`, `STORAGE_LAW_*`, `STORAGE_LINK_*`, `STRUCTURE_FLAG_CIRCULAR`, `total_area_from_depth`) in `venant.__all__`.
- Updated all manuscript figures to Helvetica and parameterized hardcoded local/HPC paths in benchmark scripts via environment variables and CLI flags.
- Corrected Paper-1 companion manuscript arithmetic and Sacramento Delta topology descriptions in `paper/arxiv/venant_arxiv.tex` and `paper/joss/paper.md`.

## [0.3.0] - 2026-12-18

- Added tabulated 3-zone compound cross-sections (`CrossSection.from_transect`) with active overbank conveyance, Boussinesq $\beta(H)$, and zone-wise Manning adjoints.
- Added hydraulic structures (`weir`, `gate`, `tide_gate`, `culvert`, `bridge`, `pump`, parallel compound groups) and differentiable on-device sensor-driven RTC.
- Added quasi-2D floodplain storage cells (`StorageCurve.from_dem`), lateral levee/breach/orifice links, and inter-basin links across CPU, Metal, CUDA, and checkpointed discrete adjoints.
- Verified CUDA 13.0 forward and reverse suites on dual NVIDIA L40S GPUs (`compute-sanitizer` 0 errors) and adopted GNU AGPL-3.0 (`LICENSE`).

## [0.1.0 / Paper-1 baseline] - 2026-12-16

- Initial `venant` release with Apple Metal, NVIDIA CUDA (single- and dual-GPU sharded), and multicore CPU solvers for 1D Saint-Venant river networks, single-dispatch GPU ensembles, checkpointed discrete adjoints, and PyTorch/JAX autodiff bridges.
- Paper-1 pure-1D solver baseline preserved on branch `feat/venant-baseline` (commit `bb95cff`).
