# Scaling, Roofline, and Competitor Benchmark Suite

Scripts in this directory generate the multi-platform scaling, STREAM Triad bandwidth, ensemble-dispatch ablation, and external-competitor (`LISFLOOD-FP 8.3`, `SPRNT 1.3.7`) measurements reported in the Paper 1 manuscript (`paper/arxiv/venant_arxiv.tex` and `paper/joss/paper.md`).

All benchmark outputs write under `bench-results/` (gitignored).

## Core Drivers

- `stream_probe.cpp` (built as `./build/venant_stream_probe`): Measures host CPU and GPU (Metal / CUDA) STREAM Triad off-chip bandwidth ceilings.
- `run_suite.py`: End-to-end scaling, roofline, ensemble, ablation (`VENANT_CUDA_NO_{GRAPH,KAHAN,SHUFFLE}`), FP32+Kahan vs. FP64 precision, and competitor benchmark runner.
- `run_lisflood_l40s_only.py`: Paired `LISFLOOD-FP 8.3` CUDA/OpenMP vs. `venant` CUDA/CPU Ritter timing harness (CLI wall time and incremental 480-step loop time).

## Review & Referee Verification Drivers

- `run_review_experiments.py`: Local validation, convective-momentum vs. local-inertia ablation, and smooth-contraction convergence experiments.
- `run_m3max_review_bench.py` / `run_river_review_bench.py`: Extended dendritic scaling (up to `8.39M` cells with quartiles) and real-river ensemble sweeps on Apple M3 Max and UNC River L40S/EPYC.
- `run_r2_local_referee.py` / `run_r2_l40s_referee.py`: Round-2 verification runs (all-64-member `SPRNT` and `venant` self-convergence, Kahan single-normalized field mass budgets).
- `run_r3_local_referee.py` / `run_r3_l40s_referee.py`: Round-3 verification runs (NUMA/affinity, `nsys` kernel timing, `ncu` counter diagnostics, M3 Max 16-thread CPU scaling to `8.39M` cells).

## Figure Renderers

- `plot_multi_platform_benchmarks.py`: Renders `fig_scaling_roofline.pdf`, `fig_ensemble_ablation.pdf`, and `fig_external_competitors.pdf`.
- `plot_observed_rivers.py`: Renders `fig_observed_rivers.pdf` (four observed river validation panels and convective-momentum ablation).
