# Agent Guide (`venant`)

Apple-silicon Metal + NVIDIA CUDA (single- & multi-GPU sharded) + multicore CPU solver and checkpointed discrete adjoint engine for unsteady 1D Saint-Venant open-channel flow on connected river networks.

## Core Invariants & Units

- **SI units everywhere**: length/elevation/stage/depth in `m`, area in `m²`, discharge in `m³/s`, velocity in `m/s`, time in `s`, Manning roughness $n$ in `s/m^(1/3)` (`g = 9.80665 m/s²`).
- **32-byte GPU cell ABI**: `sizeof(venant::Cell<float>) == 32` bytes (`sizeof(venant::Cell<double>) == sizeof(VenantCell) == 64` bytes). Never bloat `Cell<T>`.
- **Reach orientation**: each reach runs from `"left"` (index `0`, `distance_m = 0`) to `"right"` (index `count - 1`, `distance_m = length`). `discharge` is signed along the reach (**positive toward `"right"`**, negative on flow reversal).
- **Gauge discharge**: a gauge reports the face mass flux linear between the faces of the cell that holds it, from the state at the sample time. `Result.final_flux` is each cell's face-mean flux at the end (what `final_profile` reports); `Result.final_discharge` is the stored momentum variable that hot start resumes from, and differs from the flux where a face has a bed step. A raw `Case` gives each entry of `gauges` a `gauge_positions` value, 0 at the cell's left face to 1 at its right.
- **All-regime ports, junctions, structures, & wet/dry interiors**: interior cells, `"wall"`/`stage`/`discharge`/`normal`/`rating` boundaries, 3-way `junctions`, inline structures (`weir`, `gate`, `tide_gate`, `culvert`, `bridge`, `pump`, parallel compound groups, sensor-RTC), and quasi-2D storage cells/links handle dry (`depth = 0`, perched tributaries, draining mudflats) and transcritical/supercritical (`Fr >= 1`) states without `NaN` crashes while conserving mass (`net.inspect(...)` flags dry/supercritical open ports as warnings).
- **Workflow rule for real rivers**: always run `net.warm_start()` (native C++ 1D steady backwater GVF) and `net.inspect(duration=...)` before `net.solve(...)` unless exact initial conditions are already known. For a parameter sweep pass `sweep_ensemble(..., warm_start=True)`: members otherwise share the base network's initial state, so after `net.warm_start()` every member whose parameters change the steady flow starts with spin-up.

## Build & Selective Testing

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel

# Fast targeted checks (do not run multi-minute accuracy sweeps routinely):
ctest --test-dir build -L cpu --output-on-failure
ctest --test-dir build -L metal --output-on-failure   # or -L cuda on Linux/NVIDIA
uv run --no-sync pytest -q -m "not metal and not cuda and not benchmark"
uv run --no-sync ruff check python tests benchmarks
uv run --no-sync ruff format --check python tests benchmarks
uv run --no-sync ty check python tests benchmarks
```

## Python API (`python/venant`)

### 1. Fit bathymetry, warm-start, inspect, and solve

```python
import duckdb
import venant

# Optional: surveyed 3-zone compound cross-section (or fit_transect to trapezoid)
xs = venant.CrossSection.from_transect(stations_m, elevations_m, manning=(0.06, 0.028, 0.06), banks=(40.0, 120.0))

net = venant.Network()
net.add_reach("main", dx=250.0, bed=bed_z, section=xs, initial_stage=bed_z + 2.0)
net.add_series_boundary("main", "left", "discharge", times=[0.0, 86400.0], values=[800.0, 2400.0])
net.add_normal_boundary("main", "right", slope=2e-4)  # or add_rating_boundary / add_pulse_boundary(..., "stage")
# Optional inline structures (stack multiple on the same reach pair for parallel compound dams) & sensor-RTC:
# net.add_weir / add_gate(..., sensor=(reach, dist), control_stages=..., control_values=...) / add_tide_gate
# net.add_culvert / add_bridge / add_pump(..., heads=..., discharges=..., sensor=...)
# Optional quasi-2D floodplain storage cells (DEM hypsometry + levee/breach/inter-basin links):
# curve = venant.StorageCurve.from_dem(dem_2d, cell_area_m2=100.0)
# net.add_storage_cell("polder", curve=curve, initial_volume=0.0, rainfall=0.0)
# net.add_levee_link("main", "polder", crest=12.0, length=500.0, start_m=1000.0, end_m=2000.0, kind="weir")
# net.add_storage_link("polder", "polder_2", crest=11.0, width=40.0, kind="orifice", opening=1.5)
# Optional point or distributed lateral inflows (> 0) and diversions/losses (< 0):
net.add_lateral_series("main", times=[0.0, 86400.0], values=[-120.0, -350.0], distance_m=3000.0, name="diversion")
net.add_lateral_pulse("main", base=25.0, start_m=500.0, end_m=2500.0, name="runoff")
net.add_gauge("mid", "main", distance_m=5000.0)

net.warm_start()  # Native C++ steady GVF initial_area & initial_discharge in-place (forcing at t0, default net.start_time)
diags = net.inspect(duration=86400.0)
assert not [d for d in diags if d.severity == "error"], diags

res = net.solve(duration=86400.0, sample_interval=900.0, backend="auto", scheme="second")
# Forward backends: "auto", "cpu", "cpu-fp32", "metal" (Apple Silicon), "cuda" (FP32+Kahan), "cuda-fp64".
# Adjoint backends: "auto", "cpu", "metal", "cuda", "cuda-fp64" ("cpu-fp32" is rejected for vjp/value_and_grad).

# Zero-copy SQL query directly over Result or whole-network Profile via Arrow PyCapsule:
con = duckdb.connect()
con.sql("SELECT gauge, MAX(stage_m) AS crest_m, MAX(froude) AS max_fr FROM res GROUP BY gauge").show()
prof = res.final_profile(net)  # Whole-network cell-center profile (stage, depth, velocity, froude; DuckDB/Arrow/Pandas/Polars)
net.set_state_from_result(res)  # Hot start: res's end state (reaches + storage cells) and end time (net.start_time)
# The next solve / vjp / sweep / ensemble evaluates every time-dependent input from net.start_time and reports
# times from it; inspect(duration=...) checks [start_time, start_time + duration]. start_time=0.0 restarts the clock.
# warm_start() after a hand-over evaluates the forcing at net.start_time unless t0=... says otherwise.
# A split run equals the continuous one to the backend's roundoff when the hand-off is one of the continuous run's sample times.
ds = res.to_xarray()  # or res.to_dataframe(), res.to_polars(), res.to_arrow()
# Backend / environment diagnostics: venant.backends(), venant.doctor(), net.summary()
```

### 2. Tabular & Hydrography Input (`Network.from_tables` / `Network.from_hydrography`)

Pass dicts, Pandas/Polars/GeoPandas DataFrames, PyArrow tables, or DuckDB relations (with optional `epoch=...` or `timestamp` columns in `boundary_series` / `source_series` so `Result` / `EnsembleResult` carry UTC `timestamps`):
- `Network.from_hydrography(reaches, max_dx=500.0, min_reach_length_m=0.0, max_snap_distance_m=..., ...)`: discretizes 1-row-per-reach tables (`reach`, `width`, `length_m` or metric `LineString` `geometry`, `from_node`/`to_node` or `to_reach`, optional `cells`, `dx`, `side_slope`, `manning`, `storage_depth`, `storage_slope`, `initial_stage`/`initial_depth`/`initial_discharge`, and `slope` [topologically integrated from `outlet_bed`] or `up_bed`/`dn_bed` or `bed`), optionally coalesces short serial sliver reaches (`< min_reach_length_m`), and snaps `Point` / `(x, y)` `gauges`, `sources`, and `source_series` onto reach centerlines.
- `cells` (required for `from_tables`): `reach`, `dx`, `bed`, `width`, `initial_stage` (or `initial_area`), optional `cell_index`, `side_slope`, `manning`, `storage_depth`, `storage_slope`, `initial_discharge`.
- Topology (pass `reaches` **or** explicit `junctions`/`links`):
  - `reaches`: `reach` plus either (`from_node`, `to_node`) or directed `to_reach` (scalar, list, or multi-row edge list; degree-1 external ports, degree-2 cell-to-cell serial links, degree-3 junctions, degree-4+ auto-split into 3-way junctions).
  - `junctions` / `links`: explicit 3-way `junctions` (`reach_1..3`, `end_1..3`) and/or serial `links` (`upstream_reach`, `downstream_reach`, matching `net.add_link(up, dn)`).
- `boundaries`: `reach`, `end` (`"left"|"right"`), `kind` (`"wall"|"stage"|"discharge"`), optional `base`, `amplitude`, `start`, `duration`.
- `boundary_series`: `reach`, `end`, `time_s` (or `timestamp`), `value`, optional `kind`.
- `sources` (optional): `reach`, `base`, optional `name`, `distance_m` (point) or `start_m`/`end_m` (interval), `per_meter`, `amplitude`, `start`, `duration`.
- `source_series` (optional): `reach`, `time_s` (or `timestamp`), `value`, optional `name`, `distance_m`, `start_m`, `end_m`, `per_meter`.
- `gauges`: `name` (or `gauge`), `reach`, `distance_m` (or `Point` `geometry` / `x`, `y` in `from_hydrography`).
- `venant.decompose_macro_edges(reaches_df)`: collapse maximal degree-2 reach chains between junctions/ports.

Save/load self-contained Parquet+JSON bundles with `net.save("case_dir")` and `venant.Network.load("case_dir")`. A hot-started network keeps its clock: `manifest.json` stores a non-zero `net.start_time` as `start_time_s`.

### 3. Single- & Multi-GPU Ensembles (`sweep_ensemble` / `solve_ensemble`)

Pack hundreds of parameter realizations into a single native C++/GPU dispatch (automatically sharding across multiple visible CUDA GPUs when `M >= 4`):

```python
params = {"run_id": ["low_n", "base", "high_n"], "manning_scale": [0.85, 1.0, 1.15]}
ens = venant.sweep_ensemble(net, params, duration=86400.0, sample_interval=900.0, warm_start=True, backend="metal")
# warm_start=True: each member's reach state is the steady GVF of its own parameters, forcing at net.start_time, as
# net.warm_start() computes it (one Python steady solve per member before the dispatch, ~0.1-12 ms each). The default,
# warm_start=False, shares net's initial state, holding depth under bed_offset / width_scale: right for a hot-started
# or observed state. venant sweep --warm-start does the same from the CLI.
# Query all runs at once in DuckDB:
con.sql("SELECT run_id, gauge, MAX(stage_m) FROM ens GROUP BY run_id, gauge").show()
```
Supported `sweep_ensemble` parameter columns: `run_id`, `manning_scale`, `manning`, `manning:<reach>`, `n_left`/`n_main`/`n_right` (and `*_scale`, `:<reach>`), `bed_offset`, `bed_offset:<reach>`, `width_scale`, `width_scale:<reach>`, `inflow_scale`, `boundary_scale:<reach>:<end>`, `lateral_scale`, `source_scale:<name>`.

### 4. Checkpointed Discrete Adjoints, Batched `ensemble_vjp`, & PyTorch/JAX Bridges

Compute exact discrete vector-Jacobian products (`VJPResult`: `forward`, `d_bed`, `d_width`, `d_side_slope`, `d_manning`, `d_n_left`, `d_n_main`, `d_n_right`, `d_storage_depth`, `d_storage_slope`, `d_initial_area`, `d_initial_discharge`, `d_boundary_base`, `d_boundary_samples`, `d_source_base`, `d_source_scale`, `d_structure_crest`, `d_structure_width`, `d_structure_coeff`, `d_structure_base`, `d_storage_initial`, `d_storage_rainfall`, `d_storage_link_crest`, `d_storage_link_width`, `d_storage_link_coeff`) on `"cpu"`, `"metal"`, `"cuda"`, or `"cuda-fp64"`:

```python
# Single-pass checkpointed forward + reverse loss gradient (ideal for L-BFGS-B inversion):
def loss_fn(res: venant.Result):
    resid = res.stage[1:] - obs_stage
    cot_stage = np.zeros_like(res.stage)
    cot_stage[1:] = resid
    return 0.5 * float(np.sum(resid * resid)), cot_stage, None, None, None

loss_val, vjp = venant.value_and_grad(net, loss_fn, duration=86400.0, sample_interval=900.0, backend="auto")

# Direct VJP on a Network or raw Case, or batched multi-event / multi-GPU VJP across M networks:
vjp_single = net.vjp(duration=86400.0, sample_interval=900.0, cotangent_stage=cot_s, backend="auto")
vjps_batch = venant.ensemble_vjp(event_nets, duration=86400.0, sample_interval=900.0,
                                 cotangent_stage=event_cots, backend="auto")

# Optional zero-hard-dependency PyTorch (torch.autograd.Function) & JAX (jax.custom_vjp) bridges:
from venant.autodiff import jax_solve, torch_solve
```

## JSON CLI

```sh
# Machine-readable JSON CLI:
uv run python -m venant doctor
uv run python -m venant schema
uv run python -m venant inspect path/to/bundle --duration 86400
uv run python -m venant warm-start path/to/bundle
uv run python -m venant solve path/to/bundle --duration 86400 --sample-interval 900 \
  --backend auto --scheme second --output out.parquet \
  --sql "SELECT gauge, MAX(stage_m) AS peak_stage_m FROM res GROUP BY gauge"
uv run python -m venant sweep path/to/bundle params.csv --duration 86400 --sample-interval 900 \
  --warm-start --backend auto --scheme second --output ens.parquet \
  --sql "SELECT run_id, gauge, MAX(stage_m) AS peak_stage_m FROM ens GROUP BY run_id, gauge"
```
