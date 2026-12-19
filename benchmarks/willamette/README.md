# December 2025 Willamette River Basin flood (NHDPlus V2 + USGS)

Blind unsteady 1D Saint-Venant validation across 154 unmodified NHDPlus V2 `COMID` flowlines (283.4 km total channel length in `EPSG:32610`, 141 zero-loss serial links, and 6 tributary 3-way junctions) from Harrisburg to Newberg, Oregon during the December 14–30, 2025 atmospheric-river flood.

## Experimental Design

The entire network is assembled in one `venant.Network.from_hydrography(...)` call directly from USGS GeoServer WFS `wmadata:nhdflowline_network` flowlines, USGS NLDI reach navigation, and USGS WaterData OGC API 15-minute `00060` (discharge) and `00065` (stage) series:

| Role | Stations | Data used |
| --- | --- | --- |
| Upstream inflows (7) | Willamette at Harrisburg (`USGS-14166000`), Long Tom at Monroe (`USGS-14170000`), Marys near Philomath (`USGS-14171000`), Calapooia at Albany (`USGS-14173500`), Santiam at Jefferson (`USGS-14189000`), Luckiamute near Suver (`USGS-14190500`), South Yamhill at McMinnville (`USGS-14194150`) | 15-min UTC `00060` discharge + ADCP `channel-measurements` |
| Downstream tailwater (1) | Willamette at Newberg (`USGS-14197900`, above Willamette Falls) | 15-min UTC `00065` NAVD88 stage + ADCP `channel-measurements` |
| Blind holdouts (3) | **Willamette at Corvallis (`USGS-14171600`)**, **Willamette at Albany (`USGS-14174000`)**, **Willamette at Salem (`USGS-14191000`)** | Withheld from forcing, width fitting, bed conditioning, and roughness estimation; snapped to `COMID` centerlines from WGS84 gauge coordinates |

### Boundary-only hydraulic geometry & DEM bed conditioning

1. **Channel width & roughness (`channel-measurements`)**: Fitting strictly on the 8 boundary gauges' USGS field ADCP transects (`n = 1,590` primary-channel visits) yields Leopold–Maddock bottom-width scaling $W_0 = 2.05 \, Q_{\text{ma}}^{0.683}$ (using NHDPlus `qe_ma` in $\text{m}^3/\text{s}$) and median in-channel Manning roughness $n_{\text{main}} = 0.039$ ($Q_{\text{ma}} \ge 150\text{ m}^3/\text{s}$) and $n_{\text{trib}} = 0.062$ ($Q_{\text{ma}} < 150\text{ m}^3/\text{s}$), paired with trapezoidal floodway flaring (`side_slope = 22` on mainstem/Santiam alluvial floodways, `5` on incised tributaries).
2. **Submerged bed from NHDPlus DEM water-surface elevations**: Because LiDAR/photogrammetric DEMs reflect off the water surface, NHDPlus `maxelevsmo`/`minelevsmo` track low-flow water-surface elevation (`WSE`) rather than thalweg bed. Subtracting Manning equilibrium depth $H_{\text{ma}} = (n \, Q_{\text{ma}} / (W_0 \sqrt{\bar{S}_w}))^{3/5}$ (using 20 km window-smoothed water-surface slope $\bar{S}_w$) recovers shallow gravel-bed depths (`~1.8–2.5 m`) along the upper alluvial corridor while automatically excavating the submerged Newberg Pool (`~8–9 m` deep upstream of Willamette Falls).
3. **Single-dispatch GPU ensemble**: Four corridor roughness multipliers (`1.0×`, `1.2×`, `1.4×`, `1.6×` boundary ADCP $n$, spanning in-channel to sinuous/floodway composite resistance) are packed into a single Apple Silicon Metal launch (`3,380` cells × `1,327,133` second-order MUSCL-SSPRK2 steps in `82.3 s` on M3 Max, relative volume conservation error $4.7 \times 10^{-22}$).

## Reproduce

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel

# Fetch and cache NHDPlus V2 WFS + NLDI + USGS OGC API inputs (~25 requests),
# warm-start, run the 4-member Metal ensemble, export bundle/parquet, and plot:
uv run python benchmarks/willamette/replay.py --fetch --backend metal

# Inspect or solve the exported Parquet+JSON bundle via the CLI:
uv run python -m venant inspect bench-results/willamette/bundle --duration 1382400
```

## Blind Holdout Results (`1.4×` boundary ADCP $n$)

| Station | Role | Discharge NSE | Discharge KGE | Discharge RMSE ($\text{m}^3/\text{s}$) | Volume bias | Stage wave RMSE (m) | Stage KGE | NAVD88 datum offset (m) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Corvallis (`USGS-14171600`) | Blind holdout | 0.909 | 0.896 | 98.5 | -9.8% | 0.18 | 0.977 | -0.30 |
| Albany (`USGS-14174000`) | Blind holdout | 0.907 | 0.890 | 112.0 | -10.0% | 0.25 | 0.929 | -0.61 |
| Salem (`USGS-14191000`) | Blind holdout | 0.903 | 0.896 | 210.8 | -10.0% | 0.30 | 0.878 | +0.77 |
| Newberg (`USGS-14197900`) | Stage outlet (Q check) | 0.785 | 0.835 | 362.6 | -15.6% | 0.07 | 0.987 | +0.24 |

The ~10% negative discharge bias across the three mainstem holdouts matches the ~12% ungauged low-elevation Willamette Valley floor drainage area between the seven headwater gauges and Salem (`6,372` vs. `7,280 sq mi`) when no lateral runoff adjustment is applied.

*(The SWORD/SWOT satellite prior script lives on the `feat/swot-assimilation` branch.)*
