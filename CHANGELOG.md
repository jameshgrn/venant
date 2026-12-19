# Changelog

All notable changes to `venant` are documented in this file.

## [Unreleased]

### Removed
- Stdio MCP server (`python -m venant.mcp`, the `venant-mcp` script, and its `venant_schema`, `venant_inspect`, `venant_warm_start`, `venant_solve`, and `venant_fit_transect` tools). The JSON CLI covers the same operations, and `venant.fit_transect` remains in the Python API.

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
