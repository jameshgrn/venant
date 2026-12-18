# venant

An Apple-silicon Metal, NVIDIA CUDA (single- and multi-GPU), and multicore CPU solver and checkpointed discrete adjoint engine for unsteady 1D and quasi-2D Saint-Venant open-channel flow on connected river–floodplain networks.

`venant` advances total wetted cross-sectional area $A(H)$ and signed discharge $Q$ using a single C++20 header physics core (`include/venant/physics.hpp`, `include/venant/muscl.hpp`) instantiated across CPU (`cpu` FP64, `cpu-fp32`), Apple Metal (`metal`, FP32 + Kahan compensation), and NVIDIA CUDA (`cuda` FP32 + Kahan, `cuda-fp64`). Reaches support both parametric trapezoidal sections (with optional quadratic off-channel dead storage) and pre-tabulated surveyed compound cross-sections (`CrossSection.from_transect`, 3-zone active overbank conveyance with Boussinesq $\beta(H)$), inline hydraulic structures (`weir`, `gate`, `tide_gate`, `culvert`, `bridge`, `pump`, parallel compound groups, and on-device sensor-driven RTC), quasi-2D hypsometric floodplain storage cells (`StorageCurve.from_dem`, lateral levee/breach/orifice links, and inter-basin links), normal-depth and rating-curve boundaries, and dry-bed/transcritical transitions without `NaN` failures while conserving mass.

## Build and test

Requirements: CMake 3.20+, a C++20 compiler, and Python 3.10+ (`uv` recommended). On macOS, Metal shaders require Xcode's Metal Toolchain (`xcodebuild -downloadComponent MetalToolchain`). On Linux with NVIDIA GPUs, CMake auto-detects CUDA when `nvcc` is available (`-DVENANT_ENABLE_CUDA=OFF` disables it).

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel

# Fast CTest verification and order-convergence checks:
ctest --test-dir build -L cpu --output-on-failure
ctest --test-dir build -L metal --output-on-failure   # macOS with Metal GPU
ctest --test-dir build -L cuda --output-on-failure    # Linux with NVIDIA GPU

# Python environment and tests:
uv sync --extra tabular --extra geo --group dev       # add --extra benchmarks for benchmark scripts
uv run --no-sync pytest -q -m "not metal and not cuda and not benchmark"
```

### Native CLI binaries

```sh
./build/venant run --cells 100000 --output hydrographs.csv
./build/venant run --cells 100000 --split-rejoin --output split-rejoin.csv
./build/venant run --scheme second --cells 100000 --output second-order.csv
./build/venant benchmark --backend all --repeats 3 --output-dir bench-results/reproduction
```

`venant run` selects `cuda`, then `metal`, then `cpu` by default (`--backend metal|cuda|cuda-fp64|cpu|cpu-fp32`). `--scheme second` selects MUSCL + IMEX-RK2. `--seed`, `--cells`, `--hours`, and `--sample-seconds` configure synthetic cases. `venant_observed` loads tabulated reach geometry and boundary series and supports `--backend metal|cuda|cuda-fp64|cpu|cpu-fp32`.

## Python API, ensembles, and discrete adjoints

The `python/venant` package binds `libvenant_c` in memory via `ctypes` and NumPy structured arrays:

- **Network construction & I/O**: Build reach networks programmatically (`Network`), from tables (`Network.from_tables`), or from 1-row-per-reach vector hydrography (`Network.from_hydrography`, with serial sliver coalescing and centerline point snapping); ingest arbitrary surveyed transects (`CrossSection.from_transect`, 3-zone active overbank conveyance) or fit trapezoids (`fit_transect`); connect reaches via normal-depth/rating-curve boundaries and inline structures (`add_weir`, `add_gate`, `add_tide_gate`, `add_culvert`, `add_bridge`, `add_pump`, parallel compound structures, and sensor-driven RTC); couple 0D floodplain storage cells (`StorageCurve.from_dem`, `add_storage_cell`, `add_levee_link`, `add_storage_link`, time-evolving levee breaches); compute native C++ steady gradually varied backwater initial conditions (`net.warm_start()`); run pre-flight hydraulic checks (`net.inspect()`); and save/load Parquet + JSON bundles (`net.save()`, `Network.load()`).
- **Zero-copy tabular export**: `Result` and `EnsembleResult` implement the Arrow PyCapsule stream protocol (`__arrow_c_stream__`) for direct DuckDB SQL queries and export to PyArrow, Polars, Pandas, and xarray.
- **Single-dispatch GPU ensembles**: `sweep_ensemble` and `solve_ensemble` pack tens to hundreds of network realizations into a single Metal or CUDA dispatch (automatically sharding `M >= 4` across dual CUDA GPUs).
- **Checkpointed discrete adjoints & autodiff bridges**: `net.vjp()`, `case_vjp()`, `value_and_grad()`, `case_value_and_grad()`, and batched `ensemble_vjp()` compute exact discrete vector-Jacobian products across geometry, 3-zone Manning roughness, initial state, boundaries, rating/pump/RTC curves, inline structures, remote RTC sensors, lateral sources, and quasi-2D storage cells/links on `cpu`, `metal`, `cuda`, and `cuda-fp64`, with device-resident GPU checkpoints (bounded to 512 MiB with host paging fallback) and implicit-function differentiation through `pool_junction`. Lazy PyTorch and JAX bridges live in `venant.autodiff` (`torch_solve`, `jax_solve`).
- **Assimilation primitives**: `decompose_macro_edges`, `project_swath_observations`, `morozov_inflation`, and `eki_update` support ensemble Kalman and SWOT swath inversion workflows.
- **JSON CLI & stdio MCP server**: `python -m venant {schema,inspect,warm-start,solve}` and `python -m venant.mcp`.

See [AGENTS.md](AGENTS.md) for concise API usage examples and invariants.

## Numerics and verification

- **First-order path**: Conservative finite-volume update with hydrostatic bed-step reconstruction, Lipschitz-blended path-conservative Bernoulli (for subcritical non-prismatic transitions, including active compound dead storage via exact $c_{\mathrm{eff}}$) and conservative two-wave HLL (for flat prismatic faces, moving bores, and dry/sonic regimes), plus closed-form quadratic Manning drag. First order preserves subcritical moving Bernoulli equilibria on non-prismatic sections; second order converges at $O(\Delta x^2)$.
- **Second-order path**: Globally $C^1$-smooth Sweby-TVD MUSCL reconstruction (`hydraulic_slope`) of stage and velocity paired with limited section geometry and stiffness-blended two-stage IMEX-RK2 time integration.
- **GPU execution**: Metal and CUDA keep Kahan-compensated wetted-area state, adaptive CFL step selection, endpoint fluxes, water budgets, warp/SIMD-lane flux exchange, and hydrograph sampling on-device across batched command buffers / CUDA Graphs.
- **Verification**: `venant verify` (first- and second-order) tests endpoint/CFL validation, discordant-bed junctions, steady Manning flow, compound storage, lateral inflows/diversions, still water over uneven geometry, Ritter dry-bed dam break, backwater reversal, spatial refinement, split/rejoin storage invariance, and CPU/GPU agreement. `venant_accuracy convergence` verifies smooth first- and second-order spatial convergence rates.

## Benchmarks and papers

- **Multi-platform scaling, roofline, and competitor suite**: [benchmarks/scaling/README.md](benchmarks/scaling/README.md) (Apple M3 Max Metal + NVIDIA L40S CUDA scaling to `8.39M` cells, STREAM Triad bandwidth, `256`-member ensemble amortization, `LISFLOOD-FP 8.3`, and `SPRNT 1.3.7` comparisons).
- **Accuracy race & convergence**: [benchmarks/accuracy/README.md](benchmarks/accuracy/README.md).
- **LISFLOOD-FP Ritter comparison**: [benchmarks/lisflood/README.md](benchmarks/lisflood/README.md).
- **Dual-platform differentiability & all-regime hillclimb receipts**: [benchmarks/hillclimb/SUMMARY.md](benchmarks/hillclimb/SUMMARY.md).
- **Observed and satellite river benchmarks**:
  - **March 1985 Mississippi–Ohio flood**: [benchmarks/observed/README.md](benchmarks/observed/README.md)
  - **Coastal backwater M1-to-M2 transition**: [benchmarks/backwater/README.md](benchmarks/backwater/README.md)
  - **Lower Mississippi replay & blind real-SWOT ES-MDA inversion (`2024–2025`, `392 km`)**: [benchmarks/lower_mississippi/README.md](benchmarks/lower_mississippi/README.md)
  - **December 2025 Willamette River Basin flood (`154` COMIDs, `283 km`)**: [benchmarks/willamette/README.md](benchmarks/willamette/README.md)
  - **Jan–Feb 2025 Northern Sacramento–San Joaquin Delta (`64` COMIDs, `173 km`)**: [benchmarks/sacramento_delta/README.md](benchmarks/sacramento_delta/README.md)
- **Solver papers (pure 1D Saint-Venant GPU solver, Paper 1)**: [paper/arxiv/venant_arxiv.tex](paper/arxiv/venant_arxiv.tex) and [paper/joss/paper.md](paper/joss/paper.md). Pre-v0.2 Paper-1 solver provenance is preserved on branch `feat/venant-baseline` (commit `bb95cff`), and all Paper-1 TeX/Bib/figure PDFs on this branch remain identical to that snapshot.

## License

`venant` is licensed under the GNU Affero General Public License v3.0 ([LICENSE](LICENSE)).
