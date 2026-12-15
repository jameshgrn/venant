# 923-km Lower Mississippi SWORD Hydrodynamic Model & Bed Experiments

1D unsteady Saint-Venant (`venant`, 2nd-order MUSCL-SSPRK2 on Apple Silicon Metal) model of the Lower Mississippi SWORD v17c channel (`outlet_reach_id = 74300100025`) from **Arkansas City, AR (`x_km = +912.14 km`)** to **Southwest Pass / Pilots Station East (`x_km = -10.86 km`)** (`923` cells at `dx = 1,000 m`), spanning **`2024-12-15T00:00:00Z` to `2025-06-01T00:00:00Z`** (`168` days, hourly sampling).

## Data & Geodesy (`ITRF2014 / EGM2008`)

All bed elevations, boundary conditions, gauges, and satellite profiles share a single geodetic vertical reference (**`ITRF2014` ellipsoidal height minus `EGM2008` geoid**):
- **Channel geometry**: CoNED + USACE eHydro surveyed bank-to-bank trapezoids (`-10.86..381.36 km`), 113 vetted USACE eHydro bathymetric surveys up to `912 km`, USGS ADCP hydraulic-depth shape factors (`H_50 / H_thal`), SWOT/SWORD multi-quantile widths (`W_20, W_50, W_80`), and compound off-channel wooded batture flood storage above Baton Rouge.
- **Boundaries & lateral exchanges**:
  - Upstream inflow (`912.14 km`): USACE CWMS Arkansas City hourly discharge (`5,700` to `46,728 m³/s`).
  - Tributaries: USGS daily inflows for the Yazoo (`07288955`), Big Black (`07290000`), and Homochitto (`07292500`) rivers plus distributed minor local runoff.
  - Distributaries: Measured USACE Old River Control Complex hourly diversion (`513.4 km`; Auxiliary + Hydropower + Overbank peaking at `13,081 m³/s`) plus upper (`50..18 km`, Bohemia/Baptiste Collette/Grand/Tiger/Main Pass/Pass a Loutre) and lower (`15..2 km`, South Pass/West Bay) birdfoot delta distributary extractions.
  - Downstream ocean stage (`-10.86 km`): NOAA CO-OPS `8760922` Pilots Station East hourly water level.
- **Assimilation & validation**: 15 mainstem USACE/USGS/NOAA hourly WSE gauges, 7 mainstem discharge stations, and `2,231` SWOT Collection-D (`PIC2_0` / `PGC0_0`) 5-km node-aggregated super-observations across 49 overpasses.

## Reproduction

```sh
# 1. Assemble and datum-align inputs (requires raw SWOT/eHydro/gauge caches if rebuilding from scratch)
uv run --no-sync python benchmarks/mississippi_900km/prepare_inputs.py

# 2. Run 4-round Metal GPU ES-MDA calibration (64 ensemble members/round) and save baseline_bundle/
uv run --no-sync python benchmarks/mississippi_900km/calibrate.py --backend metal

# 3. Run batched 923-km x 168-day backwater scour-trough counterfactual experiments on Metal
uv run --no-sync python benchmarks/mississippi_900km/experiments.py --backend metal
```

## Validation Summary (`168` days hourly, post 48-h spin-up)

| Metric | Prior | Calibrated |
| --- | ---: | ---: |
| Mean 15-gauge hourly WSE RMSE | `1.509 m` | **`0.458 m`** |
| Median 15-gauge hourly WSE RMSE | `1.606 m` | **`0.514 m`** |
| Mainstem WSE NSE (`912..178 km`, 12 gauges) | `0.219–0.758` | **`0.901–0.987`** |
| Belle Chasse (`134.0 km`) WSE RMSE / NSE | `0.358 m` / `0.831` | **`0.298 m` / `0.883`** |
| Pilottown (`14.8 km`) WSE RMSE / NSE | `0.085 m` / `0.827` | **`0.089 m` / `0.811`** |
| Discharge NSE (`Ark City` -> `Belle Chasse`, 7 stations) | `0.898–0.999` | **`0.964–0.998`** |
| SWOT 5-km WSE RMSE (`2,231` super-obs, `49` passes) | `1.708 m` | **`0.728 m`** (`σ_MAD = 0.519 m`) |

## Custom Bed-Profile Experiments

Use `load_calibrated_baseline`, `build_perturbed_network`, and `run_bed_experiments` in `benchmarks/mississippi_900km/experiments.py` to modify the bed (`delta_bed_m`, `bed_m`, or `z_hyd_bed_m`) while keeping geodetic bankfull/batture elevation (`z_bankfull = bed + storage_depth`) fixed and solving all realizations in one Metal GPU dispatch:

```python
import numpy as np
from benchmarks.mississippi_900km.experiments import (
    load_calibrated_baseline,
    run_bed_experiments,
)

baseline = load_calibrated_baseline()
x_km = baseline.geom.cell_x_km  # shape (923,), +911.64 down to -10.36 km

scenarios = {
    "baseline": {},
    "aggrade_2m_below_br": {
        "delta_bed_m": np.where(x_km <= 381.4, 2.0, 0.0),
    },
    "dredge_crossing_bars": {
        "delta_bed_m": -1.5 * np.exp(-0.5 * ((x_km - 250.0) / 40.0) ** 2),
    },
}

ens, channels = run_bed_experiments(baseline, scenarios, backend="metal")
df = ens.to_dataframe()  # Query directly in DuckDB / Polars / Pandas / Xarray
```
