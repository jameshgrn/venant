# Competitor Benchmarks (`venant` vs. openTELEMAC MASCARET & EPA SWMM)

Matched-physics head-to-head benchmarks comparing `venant` against two open-source 1D Saint-Venant solvers:

- **openTELEMAC MASCARET v9.1.1** (`conda-forge`), driven in-memory through its official `TelApy` Fortran API (`telapy.api.masc.Mascaret`, zero per-step disk I/O):
  - `mascaret_rezo_dt60` / `mascaret_rezo_dt10`: implicit subcritical Preissmann-style kernel (`code=2`).
  - `mascaret_trans_cfl08`: explicit finite-volume transcritical Roe kernel (`code=3`, `CFL=0.8`).
  - `mascaret_casier_dt10`: coupled river + 0D floodplain storage module (`CASIER`, `code=2`, `dt=10 s`).
- **US EPA SWMM 5.2.4** (`USEPA/Stormwater-Management-Model`, Release `-O3` C `runswmm`), dynamic-wave routing (`DYNWAVE`) with minimal tracked-gauge `[REPORT]` output and direct binary `.out` parsing.

All solvers receive matched channel geometry, cell-center bed elevations, Manning roughness, initial conditions, weir coefficients, boundary conditions, and quartic flood hydrographs $Q(t) = Q_0 + \Delta Q \cdot [4 u (1 - u)]^2$ on $[t_0, t_0 + T]$.

![Competitor benchmark summary](fig_competitor_benchmarks.png)

*Accuracy-vs-runtime Pareto frontiers and 64-member ensemble wall times comparing UNC River (1 × NVIDIA L40S and 32 × AMD EPYC 9275F CPU cores, SLURM job `9702`, commit `6a6a9bc`) with an Apple M3 Max laptop running `venant` on Metal (separate macOS host, same physics and meshes). **a**, Experiment 1 (40 km trapezoidal flood wave, $N \in \{100, 400, 1600\}$): midpoint stage RMSE against an $N = 6400$ FP64 reference. **b**, Experiment 2 (Ritter dry-bed dam break, $N \in \{200, 1000, 4000\}$): depth RMSE against the exact analytical profile at $t = 20\text{ s}$ (showing both compute-only and total `TelApy` wall time for MASCARET). **c**, 64-member Manning-roughness ensemble wall times across Experiments 1, 3, and 4, comparing single-GPU packed `venant` (L40S CUDA and M3 Max Metal), native 32-thread `venant` CPU, and 32-process competitor pools (`(×)` indicates wall-time ratio relative to `venant` L40S 2nd-order).*

## Reproducing

The benchmark script [run_mascaret_swmm_bench.py](run_mascaret_swmm_bench.py) reads competitor paths from environment variables or CLI flags (no hardcoded host paths):

```sh
export HOMETEL="/path/to/envs/opentelemac/opentelemac"
export LD_LIBRARY_PATH="${HOMETEL}/lib:/path/to/envs/opentelemac/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="${HOMETEL}/scripts/python3:${HOMETEL}/lib:${PWD}/python:${PWD}"
export VENANT_MASCARET_DATA_DIR="${HOMETEL}/data/mascaret"
export VENANT_SWMM_BIN="/path/to/swmm5/build/bin/Release/runswmm"

# Quick CPU smoke check (~20 s):
python benchmarks/competitors/run_mascaret_swmm_bench.py --workers 4 --smoke --output /tmp/smoke.json

# Full Linux GPU + 32-CPU production run:
python benchmarks/competitors/run_mascaret_swmm_bench.py --workers 32 --output bench-results/competitors_v2/mascaret_swmm_l40s_v2_results.json

# Apple Silicon Metal-only pass (macOS, no MASCARET/SWMM install required):
uv run --no-sync python benchmarks/competitors/run_mascaret_swmm_bench.py --metal-only \
  --output bench-results/competitors_v2/metal_m3max_results.json

# Regenerate the 3-panel figure (PDF + 300-DPI PNG):
uv run --no-sync python benchmarks/competitors/plot_competitor_benchmarks.py \
  --results bench-results/competitors_v2/mascaret_swmm_l40s_v2_results.json \
  --metal-results bench-results/competitors_v2/metal_m3max_results.json
```

Competitor ensembles pre-stage all input files on disk and pre-warm a `spawn` `ProcessPoolExecutor` before timing so wall times measure solver execution rather than file generation or Python worker startup. `venant` CPU ensembles run through the native multi-member C++ thread pool (`venant.sweep_ensemble(..., backend="cpu", cpu_threads=workers)`).

## Reference Runs

- **Linux HPC host (UNC River — L40S + 32-core EPYC)**: commit `6a6a9bc` (2026-12-19, SLURM job `9702`), 1 × NVIDIA L40S (46 GB, `sm_89`, CUDA 13.0.88, driver `580.82.07`), 32 × AMD EPYC 9275F cores (GCC 13.3.0 `-O3 -march=native`). `0` failures across all single runs and 64-member ensembles.
- **Apple Silicon laptop host (Metal)**: Apple M3 Max (macOS, native Metal shader library built from `6a6a9bc` with parallel `storage_step`), run via `--metal-only` on the identical meshes and reference profiles. Note that `venant` Metal rows are cross-host reference points alongside the Linux HPC server.

### Experiment 1 — 40 km Trapezoidal Flood Wave

Trapezoidal reach ($L = 40\text{ km}$, $b_0 = 50\text{ m}$, $m = 2$, $S_0 = 2 \times 10^{-4}$, $n = 0.030$, 12 h duration, $Q_0 = 150\text{ m}^3/\text{s}$, $\Delta Q = 450\text{ m}^3/\text{s}$ over 4 h). Accuracy is midpoint stage RMSE against an $N = 6400$ `venant` FP64 reference (peak stage `10.7438 m`, peak discharge `387.13 m³/s`).

**Single-run scaling (median of 3 runs)**

| Solver | $N=100$ time / RMSE | $N=400$ time / RMSE | $N=1600$ time / RMSE |
|---|---:|---:|---:|
| `venant` CUDA 2nd (L40S) | `53.7 ms` / `0.20 mm` | `228.8 ms` / `0.011 mm` | `0.893 s` / `0.0018 mm` |
| `venant` CUDA 1st (L40S) | `15.0 ms` / `115.6 mm` | `53.8 ms` / `29.3 mm` | `0.209 s` / `7.36 mm` |
| `venant` Metal 2nd (M3 Max) | `123.7 ms` / `0.20 mm` | `425.9 ms` / `0.011 mm` | `1.669 s` / `0.0018 mm` |
| `venant` Metal 1st (M3 Max) | `40.3 ms` / `115.6 mm` | `128.9 ms` / `29.3 mm` | `0.483 s` / `7.36 mm` |
| `venant` CPU 2nd (1 EPYC core) | `33.1 ms` / `0.20 mm` | `515.8 ms` / `0.011 mm` | `8.306 s` / `0.0007 mm` |
| MASCARET REZO `dt=60 s` | `1.134 s` / `1.36 mm` | `108.6 ms` / `1.38 mm` | `0.330 s` / `1.39 mm` |
| MASCARET REZO `dt=10 s` | `147.2 ms` / `0.27 mm` | `461.6 ms` / `0.25 mm` | `1.734 s` / `0.25 mm` |
| MASCARET Transcritical `CFL=0.8` | `91.5 ms` / `3.54 mm` | `803.0 ms` / `0.88 mm` | `11.794 s` / `0.57 mm` |
| SWMM 5.2 `dt=15 s` | `60.8 ms` / `20.7 mm` | `305.6 ms` / `82.0 mm` | `3.651 s` / diverged (`7.52 m`) |
| SWMM 5.2 `dt=5 s` | `173.1 ms` / `23.5 mm` | `828.7 ms` / `102.7 mm` | `5.478 s` / `430.9 mm` |

**64-member Manning-roughness ensemble (1 × L40S & Apple M3 Max vs. 32 × EPYC CPU cores)**

| Solver | $N=400$ wall (`ms/run`) | Ratio vs. `venant` L40S 2nd | $N=1600$ wall (`ms/run`) | Ratio vs. `venant` L40S 2nd |
|---|---:|---:|---:|---:|
| `venant` CUDA 2nd packed (1 L40S) | `0.243 s` (`3.80 ms`) | `1.0×` | `1.132 s` (`17.7 ms`) | `1.0×` |
| `venant` CUDA 1st packed (1 L40S) | `0.061 s` (`0.95 ms`) | `0.25×` | `0.290 s` (`4.54 ms`) | `0.26×` |
| `venant` Metal 2nd packed (M3 Max) | `0.621 s` (`9.70 ms`) | `2.5×` | `4.423 s` (`69.1 ms`) | `3.9×` |
| `venant` Metal 1st packed (M3 Max) | `0.172 s` (`2.69 ms`) | `0.71×` | `1.085 s` (`17.0 ms`) | `0.96×` |
| `venant` CPU 2nd (32 EPYC threads) | `2.087 s` (`32.6 ms`) | `8.6×` | `27.484 s` (`429 ms`) | `24.3×` |
| MASCARET REZO `dt=60 s` (32 cores) | `4.308 s` (`67.3 ms`) | `17.7×` | `3.872 s` (`60.5 ms`) | `3.4×` |
| MASCARET REZO `dt=10 s` (32 cores) | `5.655 s` (`88.4 ms`) | `23.2×` | `7.832 s` (`122.4 ms`) | `6.9×` |
| MASCARET Transcritical (32 cores) | `2.715 s` (`42.4 ms`) | `11.2×` | `30.704 s` (`480 ms`) | `27.1×` |
| SWMM 5.2 `dt=15 s` (32 cores) | `1.616 s` (`25.3 ms`) | `6.6×` | `13.626 s` *(diverged)* | `12.0×` |

### Experiment 2 — Ritter Dry-Bed Dam Break (Analytical Solution)

Frictionless 1000 m unit-width channel, initial step $h_L = 4\text{ m}$ vs. dry bed ($h_R = 0.005\text{ m}$ floor for MASCARET), evaluated at $t = 20\text{ s}$ against the exact Ritter analytical profile.

| Solver | $N=200$ time / RMSE | $N=1000$ time / RMSE | $N=4000$ time / RMSE |
|---|---:|---:|---:|
| `venant` CUDA 2nd (L40S) | `9.33 ms` / `21.0 mm` | `21.1 ms` / `5.00 mm` | `75.8 ms` / `1.39 mm` |
| `venant` CUDA 1st (L40S) | `4.40 ms` / `47.6 mm` | `6.19 ms` / `18.1 mm` | `19.7 ms` / `7.20 mm` |
| `venant` Metal 2nd (M3 Max) | `16.7 ms` / `21.0 mm` | `30.0 ms` / `5.00 mm` | `121.9 ms` / `1.39 mm` |
| `venant` Metal 1st (M3 Max) | `10.0 ms` / `47.6 mm` | `12.8 ms` / `18.1 mm` | `34.2 ms` / `7.20 mm` |
| `venant` CPU 2nd (1 EPYC core) | `1.81 ms` / `21.0 mm` | `54.1 ms` / `4.98 mm` | `771.9 ms` / `1.39 mm` |
| MASCARET Transcritical `CFL=0.8` (compute / total) | `4.81 / 41.0 ms` / `50.3 mm` | `122.0 / 177.5 ms` / `27.5 mm` | `1955 / 2090 ms` / `24.4 mm` |

At $N = 4000$, `venant` CUDA 2nd-order is **17.5× more accurate** and **25.8× faster compute / 27.6× faster total** than MASCARET Transcritical (`venant` Metal 2nd-order on Apple M3 Max matches the exact `1.39 mm` RMSE at **16.0× faster compute / 17.1× faster total**).

### Experiment 3 — Lateral Overflow Weir + 1 km² Floodplain Storage ($N = 100$)

10 km trapezoidal reach with a 100 m lateral levee weir ($C_w = 1.70$, matched $C_d = C_w / (\frac{2}{3}\sqrt{2g})$ and MASCARET $\mu = C_w / \sqrt{2g} = 0.38386$) draining into a 1 km² 0D floodplain polder over 6 h.

**Single-run cross-code comparison**

| Solver | Wall time | Peak polder stage / volume | River / polder RMSE vs. `venant` |
|---|---:|---:|---:|
| `venant` CUDA 2nd (L40S) | `123.6 ms` | `2.803 m` / `813,178 m³` | — |
| `venant` Metal 2nd (M3 Max) | `271.3 ms` | `2.803 m` / `813,178 m³` | `0.000 m` / `0.000 m` |
| `venant` CPU 2nd (1 EPYC core) | `64.2 ms` | `2.803 m` / `813,178 m³` | `0.000 m` / `0.000 m` |
| MASCARET `CASIER` `dt=10 s` | `104.3 ms` (`57.0 ms` compute) | `2.883 m` / `893,447 m³` | `3.4 cm` / `6.3 cm` |
| SWMM 5.2 `dt=10 s` | `58.7 ms` | `2.939 m` / `949,376 m³` | `5.8 cm` / `10.2 cm` |

**64-member ensemble (1 × L40S & Apple M3 Max vs. 32 × EPYC CPU cores)**

| Solver | Wall time (`ms/run`) | Ratio vs. `venant` L40S 2nd |
|---|---:|---:|
| `venant` CUDA 2nd packed (1 L40S) | `144.0 ms` (`2.25 ms`) | `1.0×` |
| `venant` CPU 2nd (32 EPYC threads) | `269.9 ms` (`4.22 ms`) | `1.9×` |
| `venant` Metal 2nd packed (M3 Max) | `385.9 ms` (`6.03 ms`) | `2.7×` |
| SWMM 5.2 `dt=10 s` (32 cores) | `418.6 ms` (`6.54 ms`) | `2.9×` |
| MASCARET `CASIER` `dt=10 s` (32 cores) | `538.5 ms` (`8.41 ms`) | `3.7×` |

### Experiment 4 — 3-Branch Y-Confluence ($N = 350$)

Connected 3-reach network: 10 km `main_up` ($b_0 = 40\text{ m}$, $Q_0 = 120\text{ m}^3/\text{s}$, $\Delta Q = 300\text{ m}^3/\text{s}$) and 10 km delayed `trib` ($b_0 = 20\text{ m}$, $Q_0 = 60\text{ m}^3/\text{s}$, $\Delta Q = 220\text{ m}^3/\text{s}$, +40 min lag) joining a 15 km `main_dn` ($b_0 = 60\text{ m}$, $S_0 = 2 \times 10^{-4}$, $n = 0.030$, $\Delta x = 100\text{ m}$, 10 h duration). Accuracy is downstream gauge (`dn_5km`) stage and discharge RMSE against a 4× refined ($N = 1400$) `venant` FP64 reference (peak stage `7.4721 m`, peak discharge `417.08 m³/s`).

**Single-run accuracy & runtime (median of 3 runs)**

| Solver | Wall time | Downstream stage RMSE | Downstream $Q$ RMSE |
|---|---:|---:|---:|
| `venant` CUDA 2nd (L40S) | `308.8 ms` | `0.015 mm` | `0.002 m³/s` |
| `venant` Metal 2nd (M3 Max) | `477.3 ms` | `0.015 mm` | `0.002 m³/s` |
| `venant` CPU 2nd (1 EPYC core) | `375.5 ms` | `0.015 mm` | `0.002 m³/s` |
| SWMM 5.2 `dt=15 s` | `225.8 ms` | `81.0 mm` | `12.3 m³/s` |
| SWMM 5.2 `dt=5 s` | `624.1 ms` | `140.6 mm` | `22.6 m³/s` |

**64-member ensemble (1 × L40S & Apple M3 Max vs. 32 × EPYC CPU cores)**

| Solver | Wall time (`ms/run`) | Ratio vs. `venant` L40S 2nd |
|---|---:|---:|
| `venant` CUDA 2nd packed (1 L40S) | `273.5 ms` (`4.27 ms`) | `1.0×` |
| `venant` Metal 2nd packed (M3 Max) | `557.7 ms` (`8.71 ms`) | `2.0×` |
| SWMM 5.2 `dt=15 s` (32 cores) | `1.190 s` (`18.59 ms`) | `4.4×` |
| `venant` CPU 2nd (32 EPYC threads) | `1.253 s` (`19.58 ms`) | `4.6×` |

*Note on MASCARET v9.1.1 in Experiment 4*: Driven through `TelApy` (`C_INIT_LIGNE_MASCARET`), MASCARET `REZO` (`code=2`) returned `Erreur dans CALCUL (RESOLUTION DU SYSTEME)` in `rezo_interface.f90` (`Y12M` sparse solver failure on 3-branch junction matrices) and MASCARET Transcritical (`code=3`) stalled on `Bief_3` across tested branch orderings and grid spacings ($\Delta x = 100\text{–}500\text{ m}$), so MASCARET is omitted from Experiment 4 rather than reporting invalid output.
