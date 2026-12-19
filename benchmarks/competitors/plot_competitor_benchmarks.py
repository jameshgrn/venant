"""Generate publication-quality 3-panel competitor benchmark figure (Helvetica, Tufte-minimal).

Reads the JSON output produced by `run_mascaret_swmm_bench.py` and writes vector PDF
and 300-DPI PNG outputs suitable for manuscripts and documentation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.transforms as mtransforms
import numpy as np

# Muted earthy geoscience palette (load-bearing solver identity)
C_VENANT_GPU = "#1B5E8A"  # river blue
C_VENANT_GPU1 = "#5B9BD5"  # lighter river blue (1st order)
C_VENANT_CPU = "#5E7E91"  # muted slate-blue
C_MASCARET = "#3D3D3D"  # charcoal
C_MASCARET_LT = "#7A7A7A"  # mid gray
C_SWMM = "#B86B2B"  # earth ochre
C_GRID = "#EBEBEB"
C_SPINE = "#333333"
C_TEXT = "#1F1F1F"
C_MUTED = "#555555"


def _apply_house_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
            "font.size": 8.5,
            "axes.titlesize": 8.5,
            "axes.titleweight": "normal",
            "axes.labelsize": 8.5,
            "axes.labelweight": "normal",
            "axes.edgecolor": C_SPINE,
            "axes.linewidth": 0.75,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "xtick.color": C_SPINE,
            "ytick.color": C_SPINE,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "xtick.minor.width": 0.45,
            "ytick.minor.width": 0.45,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _format_time_s(val_s: float) -> str:
    if val_s < 1.0:
        return f"{val_s * 1e3:.0f} ms"
    if val_s < 10.0:
        return f"{val_s:.2f} s"
    return f"{val_s:.1f} s"


def _format_ratio(ratio: float) -> str:
    if ratio < 10.0:
        return f"{ratio:.1f}×"
    return f"{ratio:.0f}×"


def _panel_a_flood_pareto(ax: plt.Axes, data: dict[str, Any]) -> None:
    runs = data["exp1_flood_1d"]["single_runs"]

    def series(solver: str, max_rmse: float = 1.0) -> tuple[np.ndarray, np.ndarray, list[int]]:
        pts = [r for r in runs if r["solver"] == solver and r["mid_stage_rmse_m"] < max_rmse]
        pts.sort(key=lambda r: r["cells"])
        return (
            np.array([r["wall_median_s"] for r in pts], dtype=float),
            np.array([r["mid_stage_rmse_m"] * 1e3 for r in pts], dtype=float),
            [int(r["cells"]) for r in pts],
        )

    sizes_map = {100: 18, 400: 34, 1600: 56}

    specs = [
        ("venant_cuda_second", C_VENANT_GPU, "-", "o", True, 1.7),
        ("venant_cpu_second", C_VENANT_CPU, "--", "s", False, 1.3),
        ("mascaret_rezo_dt10", C_MASCARET, "-", "^", True, 1.3),
        ("mascaret_rezo_dt60", C_MASCARET_LT, ":", "^", False, 1.2),
        ("mascaret_trans_cfl08", C_MASCARET, "--", "D", False, 1.25),
        ("swmm52_dt5", C_SWMM, "-", "v", True, 1.3),
    ]

    for solver, color, ls, marker, filled, lw in specs:
        t_s, err_mm, ns = series(solver)
        if len(t_s) == 0:
            continue
        ax.plot(t_s, err_mm, color=color, linestyle=ls, linewidth=lw, zorder=3)
        for xi, yi, ni in zip(t_s, err_mm, ns, strict=True):
            ax.scatter(
                [xi],
                [yi],
                s=sizes_map.get(ni, 30),
                marker=marker,
                facecolors=color if filled else "white",
                edgecolors=color,
                linewidths=1.0,
                zorder=4,
            )

    # Mark SWMM dt=15 stable points (N=100, 400; N=1600 diverges)
    t15, e15, n15 = series("swmm52_dt15", max_rmse=1.0)
    ax.plot(t15, e15, color=C_SWMM, linestyle=":", linewidth=1.1, zorder=2.5)
    for xi, yi, ni in zip(t15, e15, n15, strict=True):
        ax.scatter(
            [xi],
            [yi],
            s=sizes_map.get(ni, 30),
            marker="v",
            facecolors="white",
            edgecolors=C_SWMM,
            linewidths=0.95,
            zorder=3.5,
        )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.02, 24.0)
    ax.set_ylim(3e-4, 1.6e3)
    ax.grid(True, which="major", color=C_GRID, linewidth=0.5, zorder=0)
    ax.set_xlabel("Single-run wall time (s)")
    ax.set_ylabel("Midpoint stage RMSE (mm)")

    # Direct labels positioned strictly in clear whitespace
    ax.text(0.24, 0.0046, "venant L40S (2nd)", color=C_VENANT_GPU, fontsize=7.2, ha="right", va="top")
    ax.text(2.4, 0.011, "venant CPU\n(1 core, 2nd)", color=C_VENANT_CPU, fontsize=6.9, ha="left", va="bottom")
    ax.text(0.90, 0.16, "MASCARET REZO\n(dt = 10 s)", color=C_MASCARET, fontsize=6.9, ha="left", va="top")
    ax.annotate(
        "MASCARET REZO\n(dt = 60 s)",
        xy=(1.13, 1.75),
        xytext=(1.10, 6.0),
        color=C_MASCARET_LT,
        fontsize=6.9,
        ha="left",
        va="bottom",
        arrowprops={"arrowstyle": "-", "color": C_MASCARET_LT, "lw": 0.55, "shrinkA": 2, "shrinkB": 2},
    )
    ax.text(16.5, 1.15, "MASCARET\nTrans.", color=C_MASCARET, fontsize=6.9, ha="right", va="bottom")
    ax.text(2.4, 130.0, "SWMM 5.2\n(dt = 5 s)", color=C_SWMM, fontsize=7.0, ha="left", va="top")
    ax.text(0.026, 130.0, "SWMM 5.2 (dt = 15 s;\nN = 1600 div.)", color=C_SWMM, fontsize=6.6, ha="left", va="bottom")

    ax.text(0.025, 0.00052, "Marker size: N = 100, 400, 1600", color=C_MUTED, fontsize=6.5, ha="left", va="bottom")


def _panel_b_ritter_pareto(ax: plt.Axes, data: dict[str, Any]) -> None:
    runs = data["exp2_ritter"]["runs"]

    def series(solver: str, time_key: str = "wall_median_s") -> tuple[np.ndarray, np.ndarray, list[int]]:
        pts = [r for r in runs if r["solver"] == solver]
        pts.sort(key=lambda r: r["cells"])
        return (
            np.array([r[time_key] for r in pts], dtype=float),
            np.array([r["depth_rmse_m"] * 1e3 for r in pts], dtype=float),
            [int(r["cells"]) for r in pts],
        )

    sizes_map = {200: 18, 1000: 34, 4000: 56}
    specs = [
        ("mascaret_trans_cfl08", "wall_median_s", C_MASCARET_LT, ":", "D", False, 1.1, 3.2),
        ("mascaret_trans_cfl08", "compute_median_s", C_MASCARET, "-", "D", True, 1.4, 3.6),
        ("venant_cpu_second", "wall_median_s", C_VENANT_CPU, ":", "s", False, 1.3, 3.8),
        ("venant_cuda_first", "wall_median_s", C_VENANT_GPU1, "--", "o", False, 1.3, 4.2),
        ("venant_cuda_second", "wall_median_s", C_VENANT_GPU, "-", "o", True, 1.7, 4.5),
    ]

    for solver, tkey, color, ls, marker, filled, lw, z_base in specs:
        t_s, err_mm, ns = series(solver, tkey)
        ax.plot(t_s, err_mm, color=color, linestyle=ls, linewidth=lw, zorder=z_base)
        for xi, yi, ni in zip(t_s, err_mm, ns, strict=True):
            ax.scatter(
                [xi],
                [yi],
                s=sizes_map.get(ni, 30),
                marker=marker,
                facecolors=color if filled else "white",
                edgecolors=color,
                linewidths=1.0,
                zorder=z_base + 0.3,
            )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1.0e-3, 4.8)
    ax.set_ylim(0.75, 115.0)
    ax.grid(True, which="major", color=C_GRID, linewidth=0.5, zorder=0)
    ax.set_xlabel("Single-run wall time (s)")
    ax.set_ylabel("Analytical depth RMSE (mm)")

    ax.text(0.105, 1.24, "venant\nL40S (2nd)", color=C_VENANT_GPU, fontsize=7.2, ha="left", va="center")
    ax.text(0.013, 4.8, "venant L40S\n(1st)", color=C_VENANT_GPU1, fontsize=6.9, ha="right", va="top")
    ax.text(0.32, 3.8, "venant CPU\n(1 core, 2nd)", color=C_VENANT_CPU, fontsize=6.9, ha="left", va="bottom")
    ax.text(0.42, 46.0, "MASCARET Trans.\n(compute / total)", color=C_MASCARET, fontsize=6.9, ha="center", va="bottom")
    ax.text(0.0013, 0.90, "Marker size: N = 200, 1000, 4000", color=C_MUTED, fontsize=6.5, ha="left", va="bottom")


def _panel_c_ensembles(ax: plt.Axes, data: dict[str, Any]) -> None:
    def find_ens(section: str, solver: str, cells: int | None = None) -> float:
        for row in data[section]["ensembles"]:
            if row["solver"] == solver and (cells is None or row.get("cells") == cells):
                return float(row["wall_s"])
        raise KeyError(f"missing {section} / {solver} / cells={cells}")

    groups: list[tuple[str, list[tuple[str, float, str, str, bool]]]] = [
        (
            "Exp 1 · 40 km flood (N = 400, 64 runs)",
            [
                (
                    "venant L40S (2nd)",
                    find_ens("exp1_flood_1d", "venant_cuda_second_packed", 400),
                    C_VENANT_GPU,
                    "o",
                    True,
                ),
                ("SWMM 5.2 dt = 15 s (32 cores)", find_ens("exp1_flood_1d", "swmm52_dt15_32p", 400), C_SWMM, "v", True),
                (
                    "venant CPU (32 threads)",
                    find_ens("exp1_flood_1d", "venant_cpu_32w_second", 400),
                    C_VENANT_CPU,
                    "s",
                    True,
                ),
                (
                    "MASCARET Trans. (32 cores)",
                    find_ens("exp1_flood_1d", "mascaret_trans_cfl08_32p_telapy", 400),
                    C_MASCARET,
                    "D",
                    False,
                ),
                (
                    "MASCARET REZO dt = 60 s (32 cores)",
                    find_ens("exp1_flood_1d", "mascaret_rezo_dt60_32p_telapy", 400),
                    C_MASCARET_LT,
                    "^",
                    False,
                ),
                (
                    "MASCARET REZO dt = 10 s (32 cores)",
                    find_ens("exp1_flood_1d", "mascaret_rezo_dt10_32p_telapy", 400),
                    C_MASCARET,
                    "^",
                    True,
                ),
            ],
        ),
        (
            "Exp 1 · 40 km flood (N = 1600, 64 runs)",
            [
                (
                    "venant L40S (2nd)",
                    find_ens("exp1_flood_1d", "venant_cuda_second_packed", 1600),
                    C_VENANT_GPU,
                    "o",
                    True,
                ),
                (
                    "MASCARET REZO dt = 60 s (32 cores)",
                    find_ens("exp1_flood_1d", "mascaret_rezo_dt60_32p_telapy", 1600),
                    C_MASCARET_LT,
                    "^",
                    False,
                ),
                (
                    "MASCARET REZO dt = 10 s (32 cores)",
                    find_ens("exp1_flood_1d", "mascaret_rezo_dt10_32p_telapy", 1600),
                    C_MASCARET,
                    "^",
                    True,
                ),
                (
                    "SWMM 5.2 dt = 15 s (32 cores, div.)",
                    find_ens("exp1_flood_1d", "swmm52_dt15_32p", 1600),
                    C_SWMM,
                    "v",
                    False,
                ),
                (
                    "venant CPU (32 threads)",
                    find_ens("exp1_flood_1d", "venant_cpu_32w_second", 1600),
                    C_VENANT_CPU,
                    "s",
                    True,
                ),
                (
                    "MASCARET Trans. (32 cores)",
                    find_ens("exp1_flood_1d", "mascaret_trans_cfl08_32p_telapy", 1600),
                    C_MASCARET,
                    "D",
                    False,
                ),
            ],
        ),
        (
            "Exp 3 · Lateral weir + polder (N = 100, 64 runs)",
            [
                (
                    "venant L40S (2nd)",
                    find_ens("exp3_weir_storage", "venant_cuda_second_packed"),
                    C_VENANT_GPU,
                    "o",
                    True,
                ),
                (
                    "venant CPU (32 threads)",
                    find_ens("exp3_weir_storage", "venant_cpu_32w_second"),
                    C_VENANT_CPU,
                    "s",
                    True,
                ),
                ("SWMM 5.2 dt = 10 s (32 cores)", find_ens("exp3_weir_storage", "swmm52_dt10_32p"), C_SWMM, "v", True),
                (
                    "MASCARET CASIER (32 cores)",
                    find_ens("exp3_weir_storage", "mascaret_casier_dt10_32p_telapy"),
                    C_MASCARET,
                    "^",
                    True,
                ),
            ],
        ),
        (
            "Exp 4 · 3-branch confluence (N = 350, 64 runs)",
            [
                (
                    "venant L40S (2nd)",
                    find_ens("exp4_confluence", "venant_cuda_second_packed"),
                    C_VENANT_GPU,
                    "o",
                    True,
                ),
                ("SWMM 5.2 dt = 15 s (32 cores)", find_ens("exp4_confluence", "swmm52_dt15_32p"), C_SWMM, "v", True),
                (
                    "venant CPU (32 threads)",
                    find_ens("exp4_confluence", "venant_cpu_32w_second"),
                    C_VENANT_CPU,
                    "s",
                    True,
                ),
            ],
        ),
    ]

    # Horizontal dot/lollipop rows with dedicated group header rows (zero collision with data)
    y_positions: list[float] = []
    y_labels: list[str] = []
    group_headers: list[tuple[float, str]] = []
    dividers: list[float] = []

    y_cur = 0.0
    for g_idx, (g_title, items) in enumerate(groups):
        if g_idx > 0:
            dividers.append(y_cur - 0.15)
            y_cur += 0.55
        group_headers.append((y_cur, g_title))
        y_cur += 1.0

        base_t = items[0][1]
        for idx_i, (label, wall_s, color, marker, filled) in enumerate(items):
            ax.hlines(y_cur, 0.1, wall_s, color="#DCDCDC", linewidth=1.05, zorder=2)
            ax.scatter(
                [wall_s],
                [y_cur],
                s=34,
                marker=marker,
                facecolors=color if filled else "white",
                edgecolors=color,
                linewidths=1.05,
                zorder=4,
            )
            txt = (
                _format_time_s(wall_s) if idx_i == 0 else f"{_format_time_s(wall_s)} ({_format_ratio(wall_s / base_t)})"
            )
            ax.text(
                wall_s * 1.13,
                y_cur,
                txt,
                color=color if idx_i == 0 else C_TEXT,
                fontsize=6.9,
                va="center",
                ha="left",
            )
            y_positions.append(y_cur)
            y_labels.append(label)
            y_cur += 1.0

    for yd in dividers:
        ax.axhline(yd, color="#E2E2E2", linewidth=0.7, linestyle="-", zorder=1)

    ax.set_xscale("log")
    ax.set_xlim(0.1, 105.0)
    ax.set_ylim(-0.65, y_cur - 0.35)
    ax.invert_yaxis()
    ax.set_yticks(y_positions)
    ax.set_yticklabels(y_labels, fontsize=7.0, color=C_TEXT)
    ax.tick_params(axis="y", length=0, pad=5)
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:g}"))
    ax.grid(True, axis="x", which="major", color=C_GRID, linewidth=0.5, zorder=0)
    ax.set_xlabel("64-member ensemble wall time (s)")

    # Dedicated left-aligned section headers sitting on their own blank rows
    trans = mtransforms.blended_transform_factory(ax.transAxes, ax.transData)
    for yh, g_title in group_headers:
        ax.text(
            0.012,
            yh + 0.05,
            g_title,
            transform=trans,
            fontsize=7.2,
            color=C_MUTED,
            ha="left",
            va="center",
        )


def build_figure(results_path: Path, out_pdf: Path, out_png: Path) -> None:
    _apply_house_style()
    data = json.loads(results_path.read_text(encoding="utf-8"))

    fig = plt.figure(figsize=(7.2, 7.1), dpi=300)
    gs = gridspec.GridSpec(
        2,
        2,
        figure=fig,
        height_ratios=[1.0, 1.65],
        width_ratios=[1.0, 1.0],
        hspace=0.31,
        wspace=0.28,
        left=0.10,
        right=0.98,
        top=0.96,
        bottom=0.068,
    )

    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, :])

    _panel_a_flood_pareto(ax_a, data)
    _panel_b_ritter_pareto(ax_b, data)
    _panel_c_ensembles(ax_c, data)

    # Shift panel c left margin right so full uniform solver labels never clip
    pos_c = ax_c.get_position()
    ax_c.set_position((0.315, pos_c.y0, 0.665, pos_c.height))

    # Bold lowercase Nature-style panel labels aligned cleanly on the page grid
    pos_a = ax_a.get_position()
    pos_b = ax_b.get_position()
    fig.text(0.02, pos_a.y0 + pos_a.height + 0.012, "a", fontsize=10.5, fontweight="bold", va="bottom", ha="left")
    fig.text(
        pos_b.x0 - 0.075, pos_b.y0 + pos_b.height + 0.012, "b", fontsize=10.5, fontweight="bold", va="bottom", ha="left"
    )
    fig.text(0.02, pos_c.y0 + pos_c.height + 0.010, "c", fontsize=10.5, fontweight="bold", va="bottom", ha="left")

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, format="pdf")
    fig.savefig(out_png, format="png", dpi=300)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Plot venant vs MASCARET vs SWMM 5.2 benchmark figure.")
    parser.add_argument(
        "--results",
        type=Path,
        default=Path("bench-results/competitors_v2/mascaret_swmm_l40s_v2_results.json"),
    )
    parser.add_argument("--out-pdf", type=Path, default=Path("benchmarks/competitors/fig_competitor_benchmarks.pdf"))
    parser.add_argument("--out-png", type=Path, default=Path("benchmarks/competitors/fig_competitor_benchmarks.png"))
    args = parser.parse_args()
    build_figure(args.results, args.out_pdf, args.out_png)
    print(f"Wrote {args.out_pdf} and {args.out_png}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
