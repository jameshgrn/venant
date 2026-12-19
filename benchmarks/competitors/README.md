# Competitor Benchmarks (`venant` vs. openTELEMAC MASCARET & EPA SWMM)

Matched-physics head-to-head benchmarks comparing `venant` against two widely used open-source 1D Saint-Venant solvers:

- **openTELEMAC MASCARET v9.1.1** (`conda-forge`), driven in-memory through its official `TelApy` Fortran API (`telapy.api.masc.Mascaret`, zero per-step disk I/O):
  - `mascaret_rezo_dt60` / `mascaret_rezo_dt10`: implicit subcritical Preissmann-style kernel (`code=2`).
  - `mascaret_trans_cfl08`: explicit finite-volume transcritical Roe kernel (`code=3`, `CFL=0.8`).
- **US EPA SWMM 5.2.4** (`USEPA/Stormwater-Management-Model`, Release `-O3` C `runswmm`), dynamic-wave routing (`DYNWAVE`) with minimal 2-gauge `[REPORT]` output and direct binary `.out` parsing.

All three solvers receive the exact same channel geometry, cell-center bed elevations, Manning roughness, initial conditions, boundary conditions, and quartic flood hydrograph $Q(t) = Q_0 + \Delta Q \cdot [4 u (1 - u)]^2$ on $[t_0, t_0 + T]$.

## Reproducing

The script [run_mascaret_swmm_bench.py](run_mascaret_swmm_bench.py) reads competitor paths from environment variables or CLI flags (no hardcoded host paths):

```sh
export HOMETEL="/path/to/envs/opentelemac/opentelemac"
export LD_LIBRARY_PATH="${HOMETEL}/lib:/path/to/envs/opentelemac/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="${HOMETEL}/scripts/python3:${HOMETEL}/lib:${PWD}/python:${PWD}"
export VENANT_MASCARET_DATA_DIR="${HOMETEL}/data/mascaret"
export VENANT_SWMM_BIN="/path/to/swmm5/build/bin/Release/runswmm"

# Quick CPU smoke check (~20 s):
python benchmarks/competitors/run_mascaret_swmm_bench.py --workers 4 --smoke --output /tmp/smoke.json

# Full GPU + 32-CPU run:
python benchmarks/competitors/run_mascaret_swmm_bench.py --workers 32 --output bench-results/competitors/results.json
```

Ensembles pre-stage all competitor input files on disk and pre-warm a `spawn` `ProcessPoolExecutor` before timing so wall times measure solver execution rather than file generation or Python worker startup.

## Reference Run (UNC River — L40S + 32-core AMD EPYC 9275F)

- **Commit**: `c8c7929` (2026-12-19, SLURM job `9684`)
- **Hardware**: 1 × NVIDIA L40S (46 GB, `sm_89`, CUDA 13.0.88, driver `580.82.07`), 32 × AMD EPYC 9275F cores (GCC 13.3.0 `-O3 -march=native`)
- **Reliability**: `0` failures across all single runs and 64-member ensembles.

### Experiment 1 — 40 km Trapezoidal Flood Wave

Trapezoidal reach ($L = 40\text{ km}$, $b_0 = 50\text{ m}$, $m = 2$, $S_0 = 2 \times 10^{-4}$, $n = 0.030$, 12 h duration, $Q_0 = 150\text{ m}^3/\text{s}$, $\Delta Q = 450\text{ m}^3/\text{s}$ over 4 h). Accuracy is midpoint stage RMSE against a `venant cuda-fp64` $N = 6400$ reference (peak stage `10.7438 m`, peak discharge `387.13 m³/s`).

**Single-run scaling (median of 3 runs)**

| Solver | $N=100$ time / RMSE | $N=400$ time / RMSE | $N=1600$ time / RMSE |
|---|---:|---:|---:|
| `venant` CUDA 2nd (L40S) | `53.8 ms` / `0.20 mm` | `228.7 ms` / `0.011 mm` | `0.893 s` / `0.0018 mm` |
| `venant` CUDA 1st (L40S) | `15.0 ms` / `115.6 mm` | `53.9 ms` / `29.3 mm` | `0.209 s` / `7.36 mm` |
| `venant` CPU 2nd (1 core) | `39.0 ms` / `0.20 mm` | `590.8 ms` / `0.011 mm` | `9.394 s` / `0.0007 mm` |
| MASCARET REZO `dt=60 s` | `685.9 ms` / `1.36 mm` | `109.2 ms` / `1.38 mm` | `0.327 s` / `1.39 mm` |
| MASCARET REZO `dt=10 s` | `146.6 ms` / `0.27 mm` | `464.1 ms` / `0.25 mm` | `1.725 s` / `0.25 mm` |
| MASCARET Transcritical `CFL=0.8` | `91.9 ms` / `3.54 mm` | `813.3 ms` / `0.88 mm` | `11.836 s` / `0.57 mm` |
| SWMM 5.2 `dt=15 s` | `60.6 ms` / `20.7 mm` | `304.3 ms` / `82.0 mm` | `3.663 s` / diverged (`7.52 m`) |
| SWMM 5.2 `dt=5 s` | `172.9 ms` / `23.5 mm` | `828.6 ms` / `102.7 mm` | `5.468 s` / `430.9 mm` |

**64-member Manning-roughness ensemble (1 × L40S vs. 32 × EPYC CPU cores)**

| Solver | $N=400$ wall (`ms/run`) | Ratio vs. `venant` L40S 2nd | $N=1600$ wall (`ms/run`) | Ratio vs. `venant` L40S 2nd |
|---|---:|---:|---:|---:|
| `venant` CUDA 2nd packed (1 L40S) | `0.244 s` (`3.81 ms`) | `1.0×` | `1.132 s` (`17.7 ms`) | `1.0×` |
| `venant` CUDA 1st packed (1 L40S) | `0.061 s` (`0.95 ms`) | `0.25×` | `0.291 s` (`4.54 ms`) | `0.26×` |
| `venant` CPU 2nd (32 cores) | `2.387 s` (`37.3 ms`) | `9.8×` | `33.281 s` (`520 ms`) | `29.4×` |
| MASCARET REZO `dt=60 s` (32 cores) | `5.428 s` (`84.8 ms`) | `22.3×` | `3.930 s` (`61.4 ms`) | `3.5×` |
| MASCARET REZO `dt=10 s` (32 cores) | `5.966 s` (`93.2 ms`) | `24.5×` | `8.547 s` (`133.5 ms`) | `7.5×` |
| MASCARET Transcritical (32 cores) | `2.663 s` (`41.6 ms`) | `10.9×` | `29.978 s` (`468 ms`) | `26.5×` |
| SWMM 5.2 `dt=15 s` (32 cores) | `1.526 s` (`23.8 ms`) | `6.3×` | `13.701 s` *(diverged)* | `12.1×` |

### Experiment 2 — Ritter Dry-Bed Dam Break (Analytical Solution)

Frictionless 1000 m unit-width channel, initial step $h_L = 4\text{ m}$ vs. dry bed ($h_R = 0.005\text{ m}$ floor for MASCARET), evaluated at $t = 20\text{ s}$ against the exact Ritter analytical profile.

| Solver | $N=200$ time / RMSE | $N=1000$ time / RMSE | $N=4000$ time / RMSE |
|---|---:|---:|---:|
| `venant` CUDA 2nd (L40S) | `9.40 ms` / `21.0 mm` | `21.2 ms` / `5.00 mm` | `75.8 ms` / `1.39 mm` |
| `venant` CUDA 1st (L40S) | `4.34 ms` / `47.6 mm` | `6.17 ms` / `18.1 mm` | `19.7 ms` / `7.20 mm` |
| `venant` CPU 2nd (1 core) | `2.15 ms` / `21.0 mm` | `62.7 ms` / `4.98 mm` | `918.7 ms` / `1.39 mm` |
| MASCARET Transcritical `CFL=0.8` (compute / total) | `4.77 / 41.0 ms` / `50.3 mm` | `120.6 / 176.2 ms` / `27.5 mm` | `1948 / 2081 ms` / `24.4 mm` |

### Experiment 3 — Lateral Overflow Weir + 1 km² Floodplain Storage ($N=100$)

10 km trapezoidal reach with a 100 m lateral levee weir ($C_w = 1.70$, matched $C_d = C_w / (\frac{2}{3}\sqrt{2g})$) draining into a 1 km² 0D floodplain storage basin over 6 h:

- **Cross-code agreement**: `venant` (`2.803 m` peak polder stage, `813,178 m³` peak volume) vs. `SWMM 5.2 dt=10 s` (`2.939 m`, `949,376 m³`), `5.8 cm` river stage RMSE / `10.2 cm` polder stage RMSE.
- **64-member ensemble**: `venant` CPU 32p (`288 ms`, `4.50 ms/run`), `SWMM 5.2 dt=10 s` 32p (`304 ms`, `4.75 ms/run`), `venant` CUDA packed (`545 ms`, `8.52 ms/run` — launch-overhead bound on 6,400 total cells with storage kernels).
