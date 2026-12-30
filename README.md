# venant

**GPU-accelerated 1D and quasi-2D Saint-Venant river network solver and checkpointed discrete adjoint engine** for Apple Silicon (Metal), NVIDIA GPUs (single- and multi-GPU CUDA), and multicore CPUs.

> **Status:** Pre-release beta (`0.4.0b1`, active benchmarking). Papers: **[9-page Earth-science overview (PDF)](paper/overview/venant_overview.pdf)** · **[22-page full technical manuscript (PDF)](paper/arxiv/venant_arxiv.pdf)**.

![Discretization comparison and 64-member reversing Y-junction benchmark](paper/overview/fig_solver_landscape.png)

`venant` solves the full-momentum 1D Saint-Venant equations on branched and looped river networks using a single C++20 finite-volume physics core (`include/venant/physics.hpp`, `include/venant/muscl.hpp`) compiled across CPU (`cpu` FP64, `cpu-fp32`), Apple Metal (`metal`, FP32 + Kahan compensation), and NVIDIA CUDA (`cuda` FP32 + Kahan, `cuda-fp64`). Packing tens to hundreds of parameter realizations into one GPU dispatch amortizes launch latency down to milliseconds per run without giving up convective momentum, tidal reversals, or dry-bed stability.

## Supported platforms

| Platform | Backends | Requirements |
|---|---|---|
| **macOS (Apple Silicon)** | `metal`, `cpu`, `cpu-fp32` | CMake 3.20+, Xcode Command Line Tools (`xcodebuild -downloadComponent MetalToolchain` for Metal), Python 3.10+ |
| **Linux (x86_64 / arm64)** | `cpu`, `cpu-fp32`, `cuda`, `cuda-fp64` | CMake 3.20+, C++20 compiler, Python 3.10+; CUDA Toolkit (`nvcc`) auto-detected when present |
| **Windows** | Unsupported in beta | — |

## Installation

Install directly from GitHub (compiles `libvenant_c` and, on macOS, `venant.metallib` automatically via `scikit-build-core`):

```sh
pip install "git+https://github.com/jameshgrn/venant.git"
# With DuckDB / Arrow / Polars / Pandas / xarray and GeoPandas extras:
pip install "venant[tabular,geo] @ git+https://github.com/jameshgrn/venant.git"
```

Using `uv`:

```sh
uv pip install "git+https://github.com/jameshgrn/venant.git"
```

To disable CUDA or Metal detection during source builds, pass CMake arguments via `CMAKE_ARGS="-DVENANT_ENABLE_CUDA=OFF"` (or `-DVENANT_ENABLE_METAL=OFF`).

## Quickstart

```python
import numpy as np
import venant

bed = np.linspace(5.0, 0.0, 100)  # 20 km reach (dx = 200 m)

net = venant.Network()
net.add_reach("main", dx=200.0, bed=bed, width=50.0, side_slope=2.0, manning=0.030, initial_stage=bed + 2.0)
net.add_pulse_boundary("main", "left", "discharge", base=150.0, amplitude=500.0, start=1800.0, duration=14400.0)
net.add_normal_boundary("main", "right", slope=2.5e-4)
net.add_gauge("mid", "main", distance_m=10000.0)
net.add_gauge("outlet", "main", distance_m=18000.0)

net.warm_start()  # native C++ steady backwater initial condition
diags = net.inspect(duration=21600.0)
assert not [d for d in diags if d.severity == "error"], diags

res = net.solve(duration=21600.0, sample_interval=600.0, backend="auto", scheme="second")
print(res.device, f"outlet crest = {res.stage[:, 1].max():.2f} m", f"mass residual = {res.volume_residual:.2e} m^3")

# Roughness sweep in one dispatch; warm_start=True starts each member from the steady state of its own roughness
ens = venant.sweep_ensemble(
    net, {"manning_scale": [0.8, 1.0, 1.25]}, duration=21600.0, sample_interval=600.0, warm_start=True
)
print([f"{member.stage[:, 1].max():.2f} m" for member in ens.results])
```

See the runnable scripts in [examples/](examples/):
- [examples/01_river_flood.py](examples/01_river_flood.py) — two-tributary confluence flood wave (`warm_start`, `inspect`, `solve`).
- [examples/02_gpu_ensemble.py](examples/02_gpu_ensemble.py) — 64-member Manning/inflow ensemble in a single dispatch, each member started from its own steady state (`sweep_ensemble(..., warm_start=True)`).
- [examples/03_adjoint_inversion.py](examples/03_adjoint_inversion.py) — recovering Manning's $n$ from stage observations via L-BFGS-B and discrete adjoints (`value_and_grad`).

## Capabilities

- **Network geometry & structures**: Parametric trapezoidal sections (with quadratic off-channel dead storage) and surveyed 3-zone compound cross-sections (`CrossSection.from_transect`, active overbank conveyance with Boussinesq $\beta(H)$); `Network.from_tables` and `Network.from_hydrography` (with sliver coalescing and gauge snapping); normal-depth and rating-curve boundaries; inline hydraulic structures (`weir`, `gate`, `tide_gate`, `culvert`, `bridge`, `pump`, parallel compound groups, and on-device sensor-driven RTC); quasi-2D hypsometric floodplain storage cells (`StorageCurve.from_dem`, levee/breach/orifice links, inter-basin links); native C++ steady backwater `warm_start()` and pre-flight `inspect()`; Parquet + JSON bundle I/O (`save` / `load`).
- **Single-dispatch GPU ensembles**: `sweep_ensemble` and `solve_ensemble` pack tens to hundreds of realizations into one Metal or CUDA dispatch (automatically sharding `M >= 4` across dual CUDA GPUs), alongside native multi-threaded CPU ensembles (`cpu_threads`). Sweep members share the base network's initial state, as a hot-started or observed state should be shared, unless `warm_start=True` starts each from the steady state of its own parameters.
- **Checkpointed discrete adjoints & autodiff**: `net.vjp()`, `value_and_grad()`, and batched `ensemble_vjp()` differentiate through geometry, 3-zone roughness, initial state, boundaries, structures, RTC sensors, lateral sources, and quasi-2D storage cells on `cpu`, `metal`, `cuda`, and `cuda-fp64`, with lazy PyTorch (`torch_solve`) and JAX (`jax_solve`) bridges in `venant.autodiff`.
- **Zero-copy tabular export & CLI**: `Result`, `EnsembleResult`, and whole-network `res.final_profile(net)` implement the Arrow PyCapsule stream protocol (`__arrow_c_stream__`) for direct DuckDB SQL queries and export to PyArrow, Polars, Pandas, and xarray; `net.set_state_from_result(res)` hot-starts the next run from a result's end state and end time (`net.start_time`), so boundary, lateral, structure, and breach forcing continue where that run stopped (`start_time=0.0` restarts the clock); `venant.backends()` / `venant.doctor()` report compiled GPU backends. Includes a JSON CLI (`venant {doctor,schema,inspect,warm-start,solve,sweep}`).

## Numerics and verification

- **First-order path**: Conservative finite-volume update with hydrostatic bed-step reconstruction, Lipschitz-blended path-conservative Bernoulli (for subcritical non-prismatic transitions) and two-wave HLL (for prismatic faces, bores, and dry/sonic transitions), plus closed-form quadratic Manning drag. The Bernoulli face solves the two-section problem: discharge and head are continuous, and each side exchanges water at its own impedance $gA/c$, as at a two-branch junction. At the default CFL a still pool stays still across an isolated abrupt change of width, side slope, storage, or tabulated section in both orders, and across widths that alternate cell to cell in first order.
- **Second-order path**: Globally $C^1$-smooth Sweby-TVD MUSCL reconstruction paired with stiffness-blended two-stage IMEX-RK2 time integration ($O(\Delta x^2)$ spatial convergence). A cell with a port (junction, boundary or structure) on one side takes the limited slopes of its only neighbour, computed from that neighbour's two sides; two cells between two ports keep one-sided slopes. In second order a still pool drifts where widths alternate cell to cell by 5:1 or more.
- **What a gauge reports**: the stage of its cell, and the mass flux through its cell's faces, linear between the two faces at the gauge's position and evaluated from the state at the sample time, as stage is. In steady flow every gauge reads the inflow exactly, on any bed and at boundaries, junctions and structures, and a hot-started run reports what the continuous run reports. `Result.final_flux` is each cell's face-mean flux at the end, which `final_profile` reports; `Result.final_discharge` is the stored discharge, the scheme's momentum variable and the state a hot start resumes from. The two differ where the reconstruction leaves a bed step at a face: in second order on uneven beds (by up to 2.4% below the Mississippi's Old River diversion), and in first order at every sloped face. First-order friction acts on the stored discharge, so it holds uniform flow below normal depth on a slope (1.7% at dx = 10 m, 16% at 100 m and 30% at 200 m on a 1e-3 slope; pinned in `tests/test_known_defects.py`); second order holds normal depth there.
- **GPU precision & batching**: Metal and CUDA keep Kahan-compensated wetted-area state, adaptive CFL stepping, warp/SIMD-lane flux exchange, and hydrograph sampling on-device across batched command buffers / CUDA Graphs.

## Building from source and running tests

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel

# CTest verification and spatial convergence checks:
ctest --test-dir build -L cpu --output-on-failure
ctest --test-dir build -L metal --output-on-failure   # macOS with Metal GPU
ctest --test-dir build -L cuda --output-on-failure    # Linux with NVIDIA GPU

# Python development environment and tests:
uv sync --extra tabular --extra geo --group dev       # add --extra benchmarks for benchmark scripts
uv run --no-sync pytest -q -m "not metal and not cuda and not benchmark"
```

Native CLI benchmark binaries (`./build/venant run`, `./build/venant benchmark`, `./build/venant_observed`) are also built whenever `VENANT_BUILD_TOOLS=ON` (the default). See [AGENTS.md](AGENTS.md) for concise API invariants and developer conventions.

## Papers and benchmarks

- **Human-facing Earth-science overview (9 pp.)**: [paper/overview/venant_overview.pdf](paper/overview/venant_overview.pdf) ([TeX source](paper/overview/venant_overview.tex))
- **Full technical manuscript & JOSS summary (22 pp., Paper 1 pure 1D GPU solver)**: [paper/arxiv/venant_arxiv.pdf](paper/arxiv/venant_arxiv.pdf) ([TeX source](paper/arxiv/venant_arxiv.tex)) and [paper/joss/paper.md](paper/joss/paper.md). The pre-v0.2 Paper-1 solver snapshot is preserved on branch `feat/venant-baseline` (commit `bb95cff`).
- **Benchmark suites**:
  - Head-to-head solver comparisons (`openTELEMAC MASCARET v9.1.1`, `EPA SWMM 5.2.4`, L40S CUDA & Apple M3 Max Metal): [benchmarks/competitors/README.md](benchmarks/competitors/README.md)
  - Multi-platform scaling, roofline, and competitor comparisons (`LISFLOOD-FP 8.3`, `SPRNT 1.3.7`): [benchmarks/scaling/README.md](benchmarks/scaling/README.md)
  - Accuracy race & order convergence: [benchmarks/accuracy/README.md](benchmarks/accuracy/README.md)
  - Observed river replays: [1985 Mississippi–Ohio](benchmarks/observed/README.md), [coastal backwater](benchmarks/backwater/README.md), [Lower Mississippi](benchmarks/lower_mississippi/README.md), [2025 Willamette Basin](benchmarks/willamette/README.md)

## Citation, contributing, and license

- **Cite**: See [CITATION.cff](CITATION.cff) (or click GitHub's "Cite this repository" button).
- **Contribute**: See [CONTRIBUTING.md](CONTRIBUTING.md) and [CHANGELOG.md](CHANGELOG.md).
- **License**: `venant` is licensed under the GNU Affero General Public License v3.0 ([LICENSE](LICENSE)).
