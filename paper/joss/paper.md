---
title: 'venant: Single-dispatch GPU Saint-Venant ensembles (Metal and CUDA) for full-momentum river networks'
tags:
  - Python
  - C++
  - Metal
  - CUDA
  - open-channel hydraulics
  - Saint-Venant equations
  - GPU ensembles
authors:
  - name: Antigravity
    affiliation: 1
  - name: GPT
    affiliation: 2
  - name: James H. Gearon
    affiliation: 3
affiliations:
  - name: Google DeepMind
    index: 1
  - name: OpenAI
    index: 2
  - name: Department of Earth, Marine and Environmental Sciences, University of North Carolina at Chapel Hill, Chapel Hill, NC, USA
    index: 3
date: 14 December 2026
bibliography: paper.bib
---

# Summary

`venant` is an open-source C++20, Metal, CUDA, and Python solver for unsteady one-dimensional (1D) Saint-Venant open-channel flow across branched and looped river networks. The solver advances total wetted cross-sectional area $A(H)$ and signed discharge $Q$ at channel depth $H = \eta - z_b$ and bottom width $B_0$ using conservative hydrostatic bed-step reconstruction [@audusse2004fast], cancellation-free Harten-Lax-van Leer (HLL) Riemann fluxes, implicit backward-Euler or stiffness-blended implicit-explicit quadratic Manning drag, monotonized-central (MC) second-order slope limiting with intra-cell face pressure corrections [@vanleer1977towards], and characteristic common-stage three-way junctions. Cross-sections separate active trapezoidal channel conveyance from quadratic off-channel dead storage, and interior cells resolve wetting and drying directly. To execute probabilistic flood routing and parameter uncertainty sweeps in seconds on workstations and Linux GPU nodes, `venant` concatenates tens to hundreds of network realizations into one Apple-silicon Metal or NVIDIA CUDA launch (`solve_ensemble` and `sweep_ensemble`). Outputs implement the Apache Arrow PyCapsule stream protocol for zero-copy SQL queries in DuckDB and direct export to PyArrow, Polars, Pandas, and xarray.

# Statement of need

Large-scale flood-routing codes frequently drop convective momentum acceleration ($\partial_x (Q^2 / A_{\mathrm{conv}})$) in local-inertia approximations [@bates2010simple] so that Monte Carlo uncertainty sweeps remain affordable. Although accurate on uniform low-Froude reaches, omitting convective velocity-head conversion underpredicts upstream water-surface setup across a synthetic coastal pass constriction by 32.7 cm in steady flow and 72.0 cm during unsteady flood pulses (and shifts steady stage by 10.7 cm across the 76%-diverted surveyed Lower Mississippi crest); retaining convective momentum adds 8.7% per-step arithmetic cost. Existing implicit 1D full-momentum network solvers such as SPRNT [@liu2014sprnt] either pay sparse Newton-Raphson factorization costs at Courant-matched time steps or damp unsteady flood waves at large time steps. Conversely, explicit GPU flood solvers such as LISFLOOD-FP 8.3 [@shaw2024lisflood] discretize two-dimensional rasters and spend memory bandwidth on transverse cells across narrow 1D channel corridors.

`venant` runs 1D full-momentum networks directly across Linux NVIDIA CUDA GPUs (`cuda` FP32+Kahan and `cuda-fp64` with replayable multi-step `cudaGraphExec_t` capture), Apple-silicon Metal GPUs, and multicore x86 and ARM CPUs. The GPU kernels share interior interface fluxes across 32-lane warp and single-instruction multiple-data (SIMD) groups (`__shfl_up_sync` and `simd_shuffle_up`) and accumulate single-precision wetted-area updates with IEEE-754-preserved Kahan compensated summation [@kahan1965pracniques]. End-to-end second-order NVIDIA L40S wall speedup over 32-thread single-socket AMD EPYC 9275F FP64 CPU peaked at 36.6x at $2.62 \times 10^5$ cells (30.0x vs. FP32 CPU; 21.7x at $2.10 \times 10^6$ cells), and Apple M3 Max Metal peaked at 16.8x over 16-thread ARM CPU (13.4x at $8.39 \times 10^6$ cells). Across dendritic meshes of $2.10 \times 10^6$ to $8.39 \times 10^6$ cells, modeled effective GPU batch bandwidth reached 89.7--98.1% of measured GDDR6 STREAM Triad bandwidth [@mccalpin1995stream] on L40S (621.8--680.5 GB/s) and 93.5--98.0% of M3 Max DRAM STREAM Triad in first order (306.8--321.4 GB/s). Kahan compensation held 200,000-step volume-bookkeeping drift to $5.05 \times 10^{-12}$ on CUDA and matched 16-day FP64 river stages to 0.49--4.71 $\mu\mathrm{m}$ root-mean-square error (RMSE) on both GPUs. Packing 256 realizations into `solve_ensemble` amortized step latency on 520- to 923-cell networks, cutting 520-cell Sacramento Delta L40S wall time to 0.531 s (0.357 s GPU batch, 2.07 ms/run, 279.7 GB/s or 40.3% of Triad; 122.2x faster than 256 sequential GPU launches and 10.7x faster than 32 independent EPYC processes) and finishing 256 twenty-four-hour runs across a 923 km synthetic corridor in 1.004 s wall time (0.295 s GPU batch, 561.3 GB/s or 80.9% of Triad, 255.0 runs/s). On external benchmarks, `venant` beat LISFLOOD-FP 8.3 [@delestre2013swashes; @shaw2024lisflood] by 1.39--7.48x in matched-order command-line wall time across $N_x = 800\dots 51{,}200$ and by 55.2--106.6x against Nsight Systems (`nsys`) pure GPU kernel time at $N_x = 51{,}200$ (13.8x per cell-step in first order and 26.7x per raster cell [19.0x per cell-step across 343 adaptive vs. 480 fixed steps] in second order across four transverse rows; 16.0--26.1x on Metal against differential 480-step loop time), and beat 32-process parallel SPRNT 1.3.7 [@liu2014sprnt] by 2.30--36.4x across a 64-member 1,080-cell reversing confluence ensemble ($\Delta t = 1.33\text{--}60\ \mathrm{s}$) at 20.8 to 62.1x lower all-member self-convergence stage error.

# Architecture and verification

The C++20 host solver, Metal shaders (`-fno-fast-math`), and CUDA kernels compile from one header-only template physics core (`include/venant/physics.hpp` and `include/venant/muscl.hpp`). That core instantiates in FP64 and FP32 on the CPU, FP32+Kahan on Metal and CUDA, and native FP64 on CUDA (`ctest -L cpu`, `ctest -L metal`, and `ctest -L cuda`). Both first-order and second-order MC-IMEX-RK2 schemes execute entirely on the GPU across multi-step command batches and CUDA Graphs, achieving empirical spatial convergence rates of $p = 0.99\text{--}1.00$ and $p = 1.99\text{--}2.00$ on smooth unsteady and variable-section analytical solutions and converging to 0.070 mm stage RMSE across a 40% channel-width contraction ($Q = 1{,}000\ \mathrm{m^3\,s^{-1}}$).

The Python package (`python/venant`) ingests 1-row-per-reach vector hydrography (`Network.from_hydrography`), tabular cell meshes (`Network.from_tables`), and surveyed cross-sections (`fit_transect`), and computes steady gradually varied backwater initial conditions (`warm_start`). Observed multi-reach river benchmarks close single-normalized Kahan discrete volume-bookkeeping residuals to $1.5 \times 10^{-12}\text{--}7.3 \times 10^{-11}$ across four systems with explicit separation between boundary/pre-event gauges and untouched interior holdouts: (1) the February 23--March 30, 1985 Mississippi-Ohio confluence flood across three untouched interior daily stage stations (Cairo `RMSE = 0.48 m`, crest `+0.07 m`; Birds Point `0.76 m`; Thompson Landing `1.73 m` under uncalibrated workshop $n = 0.035$, vs. `0.55 m` in a non-blind USACE $n = 0.022$ high-flow sensitivity check); (2) the December 14--30, 2025 154-reach Willamette Basin flood parameterized from boundary USGS acoustic Doppler current profiler transects, 2D 3DHP polygons, 3DEP-tethered monotone bed profiles, VDatum NAVD88 shifts, and Newberg outlet stage/volume closure (blind `1.0x` untouched interior discharge Nash-Sutcliffe efficiency `NSE = 0.962` at Corvallis, `0.969` at Albany, and `0.943` at Salem, with raw NAVD88 stage `NSE` of `0.770`, `-1.13`, and `0.461` and demeaned wave `RMSE = 0.27--0.63 m`; stage-forced Newberg port discharge `NSE = 0.914`); (3) the January 28--February 13, 2025 64-reach looped Northern Sacramento-San Joaquin Delta parameterized from 1:24,000 NHDPlus/3DHP polygons, VDatum EGM2008 tilt, closed winter Delta Cross Channel gates, and the Cache Slough-Liberty Island open-water tidal prism under uniform prior $n = 0.028$ (untouched interior raw stage `NSE = 0.813--0.981` across all five gauges; untouched interior tidal-reversal discharge `NSE = 0.791` in Sutter Slough, `0.711` below Georgiana Slough, `0.709` above Delta Cross Channel, `0.572` in Georgiana Slough, and `-0.40` in Steamboat Slough; stage-forced Rio Vista port discharge `NSE = 0.849`); and (4) the March 20--May 25, 2025 surveyed 398.5 km Lower Mississippi flood crest evaluated temporally blind after January--March pre-flood roughness fitting (Baton Rouge inflow port `1.47 m` RMSE, `+2.06 m` peak; Belle Chasse `0.62 m`, `+0.99 m` peak; spatially and temporally untouched Pilottown stage-rise `RMSE = 0.14 m`).

# References
