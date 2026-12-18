"""Render Tufte-minimal multi-platform benchmark figures (Apple M3 Max + Linux NVIDIA L40S) at exact \\textwidth (6.5 in)."""

from __future__ import annotations

import argparse
from collections.abc import Callable
import json
import os
from pathlib import Path
import shutil
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
import numpy as np

# Single body near-black + high-contrast geoscience / Okabe-Ito semantic inks (zero muted gray text)
C_INK = "#1F2328"
C_CUDA = "#C85200"  # Vermilion/ochre — NVIDIA L40S CUDA (FP32+Kahan)
C_CUDA64 = "#7F2704"  # Deep sienna — NVIDIA L40S CUDA FP64
C_METAL = "#0072B2"  # River blue — Apple M3 Max Metal (FP32+Kahan)
C_X86 = "#00796B"  # Slate teal — Linux EPYC 9275F 32-thread CPU
C_ARM_CPU = "#3B82B6"  # Steel blue — Apple M3 Max 16-thread CPU
C_FP32_RAW = "#9C3587"  # Plum — uncompensated FP32
C_LF = "#B27800"  # Dark amber — LISFLOOD-FP 8.3
C_SPRNT = "#332288"  # Indigo — SPRNT 1.3.7


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica", "Helvetica Neue", "Arial", "DejaVu Sans"],
            "mathtext.fontset": "custom",
            "mathtext.rm": "Helvetica",
            "mathtext.it": "Helvetica:italic",
            "mathtext.bf": "Helvetica:bold",
            "mathtext.sf": "Helvetica",
            "mathtext.fallback": "stixsans",
            "font.size": 8.4,
            "axes.labelsize": 8.8,
            "xtick.labelsize": 7.6,
            "ytick.labelsize": 7.6,
            "legend.fontsize": 6.4,
            "axes.linewidth": 0.8,
            "axes.edgecolor": C_INK,
            "axes.labelcolor": C_INK,
            "xtick.color": C_INK,
            "ytick.color": C_INK,
            "text.color": C_INK,
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            "xtick.minor.width": 0.55,
            "ytick.minor.width": 0.55,
            "xtick.major.size": 3.0,
            "ytick.major.size": 3.0,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _tufte_ax(ax: plt.Axes, panel_letter: str, x_off: float = -0.16) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(False)
    ax.text(
        x_off,
        1.04,
        panel_letter,
        transform=ax.transAxes,
        fontsize=10.5,
        fontweight="bold",
        color=C_INK,
        va="bottom",
        ha="left",
    )


def _load_json(path: Path | None) -> Any | None:
    if path is None or not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _series_xy(
    rows: list[dict[str, Any]],
    pred: Callable[[dict[str, Any]], bool],
    x_key: str,
    y_key: str,
) -> tuple[np.ndarray, np.ndarray]:
    pts = sorted(((float(r[x_key]), float(r[y_key])) for r in rows if pred(r)), key=lambda t: t[0])
    if not pts:
        return np.array([]), np.array([])
    xs, ys = zip(*pts)
    return np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.float64)


def _series_xy_iqr(
    rows: list[dict[str, Any]],
    pred: Callable[[dict[str, Any]], bool],
    x_key: str,
    y_key: str,
    iqr_key: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pts = sorted(
        ((float(r[x_key]), float(r[y_key]), float(r.get(iqr_key) or 0.0)) for r in rows if pred(r)),
        key=lambda t: t[0],
    )
    if not pts:
        return np.array([]), np.array([]), np.array([])
    xs, ys, iqrs = zip(*pts)
    return np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.float64), np.asarray(iqrs, dtype=np.float64)


def _fmt_cells(v: float, _pos: int) -> str:
    if v >= 1e6:
        return f"{v / 1e6:.0f}M" if v % 1e6 == 0 else f"{v / 1e6:.1f}M"
    if v >= 1e3:
        return f"{v / 1e3:.0f}k"
    return f"{int(v)}"


def plot_scaling_roofline(
    m3_base: dict[str, Any] | None,
    l40s_base: dict[str, Any] | None,
    m3_rev: dict[str, Any] | None,
    l40s_rev: dict[str, Any] | None,
    _m3_r2: dict[str, Any] | None,
    _l40s_r2: dict[str, Any] | None,
    _l40s_r2_lf: list[dict[str, Any]] | None,
    m3_r3: dict[str, Any] | None,
    _l40s_r3: dict[str, Any] | None,
    out_pdf: Path,
    out_png: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(6.5, 5.30))
    fig.subplots_adjust(left=0.105, right=0.985, bottom=0.095, top=0.945, wspace=0.29, hspace=0.35)
    ax_a, ax_b, ax_c, ax_d = axes.flat
    _tufte_ax(ax_a, "a")
    _tufte_ax(ax_b, "b")
    _tufte_ax(ax_c, "c")
    _tufte_ax(ax_d, "d")

    rows_l = list((l40s_rev or {}).get("extended_scaling_iqr") or (l40s_base or {}).get("mesh_scaling", []))
    rows_m = list((m3_rev or {}).get("extended_scaling_iqr") or (m3_base or {}).get("mesh_scaling", []))
    gcups_key_l = "gcups_wall_median" if (l40s_rev and "extended_scaling_iqr" in l40s_rev) else "wall_gcups"
    gcups_key_m = "gcups_wall_median" if (m3_rev and "extended_scaling_iqr" in m3_rev) else "wall_gcups"
    bw_key_l = "eff_bw_gb_s_median" if (l40s_rev and "extended_scaling_iqr" in l40s_rev) else "achieved_gbps"
    bw_key_m = "eff_bw_gb_s_median" if (m3_rev and "extended_scaling_iqr" in m3_rev) else "achieved_gbps"
    wall_key_l = "wall_median_s" if (l40s_rev and "extended_scaling_iqr" in l40s_rev) else "wall_s"
    wall_key_m = "wall_median_s" if (m3_rev and "extended_scaling_iqr" in m3_rev) else "wall_s"

    # Merge Round-3 225-step M3 Max 16T CPU points at 4.19M and 8.39M cells
    have_m = {(r["scheme"], r["backend"], int(r["cells"])) for r in rows_m}
    for r3 in (m3_r3 or {}).get("m3_extended_cpu_scaling", []):
        if int(r3.get("steps", 0)) >= 100:
            key3 = (r3["scheme"], r3["backend"], int(r3["cells"]))
            if key3 not in have_m:
                rows_m.append(
                    {
                        "scheme": r3["scheme"],
                        "backend": r3["backend"],
                        "cells": int(r3["cells"]),
                        "steps": int(r3["steps"]),
                        wall_key_m: float(r3["wall_s"]["median"]),
                        gcups_key_m: float(r3["wall_gcups_median"]),
                        bw_key_m: float(r3["modeled_bw_gb_s"]["median"]),
                        "eff_bw_gb_s_iqr": float(r3["modeled_bw_gb_s"]["iqr"]),
                    }
                )

    # --- Panel a: 2nd-order wall throughput (GCUPS) across N = 256..8.39M ---
    ax_a.axvspan(210, 640, color="#EFECE6", alpha=0.85, zorder=0)
    ax_a.text(
        370, 2.5, "M3 auto$\\rightarrow$CPU\n(M3 only)", fontsize=5.8, color=C_INK, ha="center", va="top", rotation=90
    )

    if rows_l:
        for b_name, style, col, mfc_c, lbl in (
            ("cuda", "-o", C_CUDA, C_CUDA, "L40S CUDA (FP32+Kahan)"),
            ("cuda-fp64", "--o", C_CUDA64, "white", "L40S CUDA (FP64)"),
            ("cpu", "-^", C_X86, C_X86, "EPYC 32T CPU (FP64)"),
            ("cpu-fp32", ":^", C_X86, "white", "EPYC 32T CPU (FP32)"),
        ):
            x, y = _series_xy(
                rows_l, lambda r, b=b_name: r["scheme"] == "second" and r["backend"] == b, "cells", gcups_key_l
            )
            if len(x):
                ax_a.plot(x, y, style, color=col, lw=1.45, ms=3.1, mfc=mfc_c, label=lbl)

    if rows_m:
        for b_name, style, col, mfc_c, lbl in (
            ("metal", "-s", C_METAL, C_METAL, "M3 Max Metal (FP32+Kahan)"),
            ("cpu", "--s", C_ARM_CPU, C_ARM_CPU, "M3 Max 16T CPU (FP64)"),
            ("cpu-fp32", ":s", C_ARM_CPU, "white", "M3 Max 16T CPU (FP32)"),
        ):
            x, y = _series_xy(
                rows_m, lambda r, b=b_name: r["scheme"] == "second" and r["backend"] == b, "cells", gcups_key_m
            )
            if len(x):
                ax_a.plot(x, y, style, color=col, lw=1.35, ms=3.0, mfc=mfc_c, label=lbl)

    ax_a.set_xscale("log")
    ax_a.set_yscale("log")
    ax_a.set_xlim(210, 1.05e7)
    ax_a.set_ylim(2.5e-4, 5.2)
    ax_a.set_xticks([1e3, 1e4, 1e5, 1e6, 8e6])
    ax_a.xaxis.set_major_formatter(FuncFormatter(_fmt_cells))
    ax_a.set_xlabel("Network cells $N$")
    ax_a.set_ylabel("2nd-order wall throughput (GCUPS)")
    ax_a.legend(frameon=False, loc="lower right", fontsize=5.8, handlelength=1.45, labelspacing=0.12, borderpad=0.1)

    # --- Panel b: Modeled effective bandwidth (GB/s, GPU batch & CPU wall) out to 8.39M ---
    triad_l40s = float((l40s_base or {}).get("stream_triad", {}).get("gpu_gbps") or 693.5)
    triad_m3 = float((m3_base or {}).get("stream_triad", {}).get("gpu_gbps") or 328.1)
    triad_cpu = float((l40s_base or {}).get("stream_triad", {}).get("cpu_mt_gbps") or 79.8)

    if rows_l:
        for sch, b_name, style, col, mfc_c, lbl in (
            ("second", "cuda", "-o", C_CUDA, C_CUDA, "L40S CUDA 2nd (156 B)"),
            ("first", "cuda", "--D", C_CUDA, "white", "L40S CUDA 1st (64 B)"),
            ("second", "cuda-fp64", ":v", C_CUDA64, "white", "L40S FP64 2nd (272 B)"),
            ("second", "cpu", "-^", C_X86, C_X86, "EPYC 32T CPU 2nd (272 B)"),
        ):
            x, y, iqr = _series_xy_iqr(
                rows_l,
                lambda r, s=sch, b=b_name: r["scheme"] == s and r["backend"] == b,
                "cells",
                bw_key_l,
                "eff_bw_gb_s_iqr",
            )
            if len(x):
                if np.any(iqr > 0) and b_name == "cuda":
                    ax_b.fill_between(x, np.maximum(0.1, y - 0.5 * iqr), y + 0.5 * iqr, color=col, alpha=0.16, lw=0)
                ax_b.plot(x, y, style, color=col, lw=1.35, ms=2.9, mfc=mfc_c, label=lbl)
        ax_b.axhline(triad_l40s, color=C_CUDA, ls=":", lw=0.9)
        ax_b.text(250, triad_l40s * 1.13, f"L40S Triad ({triad_l40s:.0f} GB/s)", fontsize=6.0, color=C_CUDA)
        ax_b.axhline(triad_cpu, color=C_X86, ls=":", lw=0.8)
        ax_b.text(250, triad_cpu * 1.11, f"CPU Triad ({triad_cpu:.0f} GB/s)", fontsize=5.8, color=C_X86)
        # 96 MiB (100.7 MB) L2 capacity = 1.20M cells at 84 B/cell (2nd) and 1.57M cells at 64 B/cell (1st)
        ax_b.axvline(1.20e6, ymin=0.45, ymax=0.97, color=C_INK, ls="-.", lw=0.75)
        ax_b.text(1.40e6, 2600.0, "L40S 96 MiB L2\n(1.2–1.6M)", fontsize=5.6, color=C_INK, ha="left", va="top")

    if rows_m:
        for sch, b_name, style, col, mfc_c, lbl in (
            ("second", "metal", "-s", C_METAL, C_METAL, "M3 Metal 2nd (156 B)"),
            ("first", "metal", "--d", C_METAL, "white", "M3 Metal 1st (64 B)"),
            ("second", "cpu", ":s", C_ARM_CPU, "white", "M3 16T CPU 2nd (272 B)"),
        ):
            x, y, iqr = _series_xy_iqr(
                rows_m,
                lambda r, s=sch, b=b_name: r["scheme"] == s and r["backend"] == b,
                "cells",
                bw_key_m,
                "eff_bw_gb_s_iqr",
            )
            if len(x):
                if np.any(iqr > 0) and b_name == "metal":
                    ax_b.fill_between(x, np.maximum(0.1, y - 0.5 * iqr), y + 0.5 * iqr, color=col, alpha=0.16, lw=0)
                ax_b.plot(x, y, style, color=col, lw=1.3, ms=2.8, mfc=mfc_c, label=lbl)
        ax_b.axhline(triad_m3, color=C_METAL, ls=":", lw=0.9)
        ax_b.text(250, triad_m3 * 0.64, f"M3 Triad ({triad_m3:.0f} GB/s)", fontsize=6.0, color=C_METAL)

    ax_b.set_xscale("log")
    ax_b.set_yscale("log")
    ax_b.set_xlim(210, 1.05e7)
    ax_b.set_ylim(0.45, 3600.0)
    ax_b.set_xticks([1e3, 1e4, 1e5, 1e6, 8e6])
    ax_b.xaxis.set_major_formatter(FuncFormatter(_fmt_cells))
    ax_b.set_xlabel("Network cells $N$")
    ax_b.set_ylabel("Effective bandwidth, modeled (GB/s)")
    ax_b.legend(frameon=False, loc="lower right", fontsize=5.3, handlelength=1.4, labelspacing=0.10, borderpad=0.05)

    # --- Panel c: Wall-clock 2nd-order GPU speedup vs same-host multicore FP64 & FP32 CPU ---
    ax_c.axhline(1.0, color=C_INK, ls=":", lw=0.8, zorder=1)
    ax_c.text(2.3e6, 1.13, "1× parity", fontsize=6.2, color=C_INK, ha="right", va="bottom")
    if rows_l:
        for cpu_b, ls_s, mfc_c, lbl in (
            ("cpu", "-o", C_CUDA, "L40S / EPYC 32T (FP64 CPU)"),
            ("cpu-fp32", "--o", "white", "L40S / EPYC 32T (FP32 CPU)"),
        ):
            cpu_map = {
                r["cells"]: float(r[wall_key_l]) for r in rows_l if r["scheme"] == "second" and r["backend"] == cpu_b
            }
            pts = sorted(
                (r["cells"], cpu_map[r["cells"]] / float(r[wall_key_l]))
                for r in rows_l
                if r["scheme"] == "second" and r["backend"] == "cuda" and r["cells"] in cpu_map
            )
            if pts:
                xs, ys = zip(*pts)
                ax_c.plot(xs, ys, ls_s, color=C_CUDA, lw=1.45, ms=3.2, mfc=mfc_c, label=lbl)

    if rows_m:
        for cpu_b, ls_s, mfc_c, lbl in (
            ("cpu", "-s", C_METAL, "M3 Metal / 16T (FP64 CPU)"),
            ("cpu-fp32", "--s", "white", "M3 Metal / 16T (FP32 CPU)"),
        ):
            cpu_map = {
                r["cells"]: float(r[wall_key_m]) for r in rows_m if r["scheme"] == "second" and r["backend"] == cpu_b
            }
            pts = sorted(
                (r["cells"], cpu_map[r["cells"]] / float(r[wall_key_m]))
                for r in rows_m
                if r["scheme"] == "second" and r["backend"] == "metal" and r["cells"] in cpu_map
            )
            if pts:
                xs, ys = zip(*pts)
                ax_c.plot(xs, ys, ls_s, color=C_METAL, lw=1.4, ms=3.1, mfc=mfc_c, label=lbl)

    ax_c.set_xscale("log")
    ax_c.set_yscale("log")
    ax_c.set_xlim(210, 1.05e7)
    ax_c.set_ylim(0.32, 65.0)
    ax_c.set_xticks([1e3, 1e4, 1e5, 1e6, 8e6])
    ax_c.xaxis.set_major_formatter(FuncFormatter(_fmt_cells))
    ax_c.set_xlabel("Network cells $N$")
    ax_c.set_ylabel("2nd-order GPU speedup vs CPU ($\\times$)")
    ax_c.legend(frameon=False, loc="upper left", fontsize=5.9, handlelength=1.45, labelspacing=0.12, borderpad=0.1)

    # --- Panel d: Long-horizon precision & Kahan conservation drift ---
    src_prec = l40s_base if l40s_base is not None else m3_base
    if src_prec is not None:
        prows = src_prec["precision_drift"]
        x, y = _series_xy(prows, lambda r: r["backend"] == "cpu-fp32", "steps", "volume_residual")
        if len(x):
            ax_d.plot(x, y, "-^", color=C_FP32_RAW, lw=1.45, ms=3.4, label="Uncompensated FP32")
        if l40s_base is not None:
            xl, yl = _series_xy(
                l40s_base["precision_drift"], lambda r: r["backend"] == "cuda", "steps", "volume_residual"
            )
            if len(xl):
                ax_d.plot(xl, yl, "-o", color=C_CUDA, lw=1.5, ms=3.3, label="CUDA FP32 + Kahan")
            xl64, yl64 = _series_xy(
                l40s_base["precision_drift"], lambda r: r["backend"] == "cuda-fp64", "steps", "volume_residual"
            )
            if len(xl64):
                ax_d.plot(xl64, yl64, "--o", color=C_CUDA64, lw=1.2, ms=3.0, mfc="white", label="CUDA native FP64")
        if m3_base is not None:
            xm, ym = _series_xy(
                m3_base["precision_drift"], lambda r: r["backend"] == "metal", "steps", "volume_residual"
            )
            if len(xm):
                ax_d.plot(xm, ym, "-s", color=C_METAL, lw=1.35, ms=3.1, label="Metal FP32 + Kahan")
        x64, y64 = _series_xy(prows, lambda r: r["backend"] == "cpu", "steps", "volume_residual")
        if len(x64):
            ax_d.plot(x64, np.maximum(y64, 5e-18), ":", color=C_INK, lw=1.35, label="CPU FP64")

    ax_d.set_xscale("log")
    ax_d.set_yscale("log")
    ax_d.set_ylim(2.5e-18, 8e-1)
    ax_d.yaxis.set_major_locator(LogLocator(base=10.0, subs=(1.0,), numticks=10))
    ax_d.set_xlabel("Adaptive time steps")
    ax_d.set_ylabel("Bookkeeping residual $|\\Delta V - V_{\\mathrm{bc}}| / V_0$")
    ax_d.legend(frameon=False, loc="upper left", fontsize=6.0, handlelength=1.45, labelspacing=0.13, borderpad=0.1)

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)


def plot_ensemble_and_ablation(
    m3_base: dict[str, Any] | None,
    l40s_base: dict[str, Any] | None,
    m3_rev: dict[str, Any] | None,
    l40s_rev: dict[str, Any] | None,
    _m3_r2: dict[str, Any] | None,
    l40s_r2: dict[str, Any] | None,
    _l40s_r2_lf: list[dict[str, Any]] | None,
    _m3_r3: dict[str, Any] | None,
    _l40s_r3: dict[str, Any] | None,
    out_pdf: Path,
    out_png: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(6.5, 5.35))
    fig.subplots_adjust(left=0.105, right=0.985, bottom=0.095, top=0.945, wspace=0.46, hspace=0.35)
    ax_a, ax_b, ax_c, ax_d = axes.flat
    _tufte_ax(ax_a, "a")
    _tufte_ax(ax_b, "b")
    _tufte_ax(ax_c, "c")
    _tufte_ax(ax_d, "d", x_off=-0.34)

    triad_l40s = float((l40s_base or {}).get("stream_triad", {}).get("gpu_gbps") or 693.5)

    # --- Panel a: 520-cell Sacramento Delta 6-h tidal ensemble (ms / member) ---
    if l40s_rev and "ensemble_bandwidth_and_indep_cpu" in l40s_rev:
        er_l = [r for r in l40s_rev["ensemble_bandwidth_and_indep_cpu"] if r["case"] == "sacramento_520"]
        x, y = _series_xy(er_l, lambda r: r["mode"] == "cuda", "members", "ms_per_member_median")
        if len(x):
            ax_a.plot(x, y, "-o", color=C_CUDA, lw=1.6, ms=3.5, label="L40S CUDA packed")
            r256 = next((r for r in er_l if r["mode"] == "cuda" and r["members"] == 256), None)
            if r256:
                pct = 100.0 * float(r256["eff_bw_gb_s_median"]) / triad_l40s
                ax_a.annotate(
                    f"{pct:.0f}% Triad (GPU batch)",
                    xy=(256.0, float(r256["ms_per_member_median"])),
                    xytext=(240.0, 0.72),
                    fontsize=5.7,
                    color=C_CUDA,
                    ha="right",
                    va="bottom",
                    arrowprops={"arrowstyle": "-", "lw": 0.6, "color": C_CUDA},
                )
        x, y = _series_xy(er_l, lambda r: r["mode"] == "cuda-fp64", "members", "ms_per_member_median")
        if len(x):
            ax_a.plot(x, y, "--o", color=C_CUDA64, lw=1.2, ms=3.0, mfc="white", label="L40S CUDA FP64")
        x, y = _series_xy(er_l, lambda r: str(r["mode"]).startswith("cpu_indep_"), "members", "ms_per_member_median")
        if len(x):
            ax_a.plot(x, y, "-^", color=C_X86, lw=1.35, ms=3.3, label="EPYC 32-proc indep.")
        x, y = _series_xy(er_l, lambda r: r["mode"] == "cpu_packed", "members", "ms_per_member_median")
        if len(x):
            ax_a.plot(x, y, ":^", color=C_X86, lw=1.15, ms=2.9, mfc="white", label="EPYC 32T shared-dt")

    if l40s_base:
        er_lb = [r for r in l40s_base.get("ensemble_scaling", []) if r["case"] == "sacramento_520"]
        x_u, y_u = _series_xy(er_lb, lambda r: r["mode"] == "gpu_unbatched_loop", "members", "ms_per_member")
        seq_info = (l40s_r2 or {}).get("seq256_and_warmed_16d", {})
        if "sacramento_256_sequential_measured_wall_s" in seq_info and len(x_u):
            ms_256 = 1000.0 * float(seq_info["sacramento_256_sequential_measured_wall_s"]) / 256.0
            x_u = np.append(x_u, 256.0)
            y_u = np.append(y_u, ms_256)
            lbl_u = "L40S sequential (M=1..256)"
        else:
            lbl_u = "L40S sequential (M≤16)"
        if len(x_u):
            ax_a.plot(x_u, y_u, ":o", color=C_CUDA, lw=1.15, ms=2.7, mfc="white", label=lbl_u)

    if m3_rev and "ensemble_bandwidth_and_indep_cpu" in m3_rev:
        er_m = [r for r in m3_rev["ensemble_bandwidth_and_indep_cpu"] if r["case"] == "sacramento_520"]
        x, y = _series_xy(er_m, lambda r: r["mode"] == "metal", "members", "ms_per_member_median")
        if len(x):
            ax_a.plot(x, y, "-s", color=C_METAL, lw=1.5, ms=3.3, label="M3 Metal packed")
        x, y = _series_xy(er_m, lambda r: str(r["mode"]).startswith("cpu_indep_"), "members", "ms_per_member_median")
        if len(x):
            ax_a.plot(x, y, "--s", color=C_ARM_CPU, lw=1.2, ms=3.0, mfc="white", label="M3 16-proc indep.")

    ax_a.set_xscale("log", base=2)
    ax_a.set_yscale("log")
    ax_a.set_ylim(0.5, 1900.0)
    ax_a.set_xticks([1, 4, 16, 64, 256])
    ax_a.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v)}"))
    ax_a.set_xlabel("Ensemble members $M$ (520-cell Sac.)")
    ax_a.set_ylabel("Wall time per 6-h run (ms)")
    ax_a.legend(frameon=False, loc="lower left", fontsize=5.8, handlelength=1.45, labelspacing=0.12, borderpad=0.1)

    # --- Panel b: 923-km synthetic mainstem corridor 24-h flood throughput (runs/s) ---
    if l40s_rev and "ensemble_bandwidth_and_indep_cpu" in l40s_rev:
        mr_l = [r for r in l40s_rev["ensemble_bandwidth_and_indep_cpu"] if r["case"] == "mississippi_923km"]
        x, y = _series_xy(mr_l, lambda r: r["mode"] == "cuda", "members", "runs_per_s_median")
        if len(x):
            ax_b.plot(x, y, "-o", color=C_CUDA, lw=1.6, ms=3.5, label="L40S CUDA packed")
            r256 = next((r for r in mr_l if r["mode"] == "cuda" and r["members"] == 256), None)
            if r256:
                pct = 100.0 * float(r256["eff_bw_gb_s_median"]) / triad_l40s
                ax_b.annotate(
                    f"{pct:.0f}% Triad (GPU batch)",
                    xy=(256.0, float(r256["runs_per_s_median"])),
                    xytext=(240.0, 520.0),
                    fontsize=5.7,
                    color=C_CUDA,
                    ha="right",
                    va="bottom",
                    arrowprops={"arrowstyle": "-", "lw": 0.6, "color": C_CUDA},
                )
        x, y = _series_xy(mr_l, lambda r: r["mode"] == "cuda-fp64", "members", "runs_per_s_median")
        if len(x):
            ax_b.plot(x, y, "--o", color=C_CUDA64, lw=1.2, ms=3.0, mfc="white", label="L40S CUDA FP64")
        x, y = _series_xy(mr_l, lambda r: str(r["mode"]).startswith("cpu_indep_"), "members", "runs_per_s_median")
        if len(x):
            ax_b.plot(x, y, "-^", color=C_X86, lw=1.35, ms=3.3, label="EPYC 32-proc indep.")
        x, y = _series_xy(mr_l, lambda r: r["mode"] == "cpu_packed", "members", "runs_per_s_median")
        if len(x):
            ax_b.plot(x, y, ":^", color=C_X86, lw=1.15, ms=2.9, mfc="white", label="EPYC 32T shared-dt")

    if m3_rev and "ensemble_bandwidth_and_indep_cpu" in m3_rev:
        mr_m = [r for r in m3_rev["ensemble_bandwidth_and_indep_cpu"] if r["case"] == "mississippi_923km"]
        x, y = _series_xy(mr_m, lambda r: r["mode"] == "metal", "members", "runs_per_s_median")
        if len(x):
            ax_b.plot(x, y, "-s", color=C_METAL, lw=1.5, ms=3.3, label="M3 Metal packed")
        x, y = _series_xy(mr_m, lambda r: str(r["mode"]).startswith("cpu_indep_"), "members", "runs_per_s_median")
        if len(x):
            ax_b.plot(x, y, "--s", color=C_ARM_CPU, lw=1.2, ms=3.0, mfc="white", label="M3 16-proc indep.")

    ax_b.set_xscale("log", base=2)
    ax_b.set_yscale("log")
    ax_b.set_ylim(0.8, 1400.0)
    ax_b.set_xticks([1, 4, 16, 64, 256])
    ax_b.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v)}"))
    ax_b.set_xlabel("Ensemble members $M$ (923-km corridor)")
    ax_b.set_ylabel("Throughput (24-h runs / s)")
    ax_b.legend(frameon=False, loc="upper left", fontsize=5.8, handlelength=1.45, labelspacing=0.12, borderpad=0.1)

    # --- Panel c: Batch submission depth sweep (linear y-axis 0..600 ms shows asymptote cleanly) ---
    if m3_base is not None:
        bs_m = m3_base.get("ablation_and_batch", {}).get("batch_sweep", [])
        x, y = _series_xy(bs_m, lambda r: r["mode"] == "metal_cmdbuf", "batch_steps", "wall_s")
        if len(x):
            ax_c.plot(x, 1e3 * y, "-s", color=C_METAL, lw=1.5, ms=3.3, label="M3 Metal cmd. batch")

    if l40s_base is not None:
        bs_l = l40s_base.get("ablation_and_batch", {}).get("batch_sweep", [])
        x, y = _series_xy(bs_l, lambda r: r["mode"] == "cuda_raw_stream", "batch_steps", "wall_s")
        if len(x):
            ax_c.plot(x, 1e3 * y, "--o", color=C_CUDA, lw=1.35, ms=3.2, mfc="white", label="L40S raw CUDA stream")
        x, y = _series_xy(bs_l, lambda r: r["mode"] == "cuda_graph", "batch_steps", "wall_s")
        if len(x):
            ax_c.plot(x, 1e3 * y, "-o", color=C_CUDA, lw=1.6, ms=3.5, label="L40S CUDA Graph")

    ax_c.set_xscale("log", base=2)
    ax_c.set_ylim(0.0, 615.0)
    ax_c.set_xticks([1, 4, 16, 64, 256, 512])
    ax_c.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v)}"))
    ax_c.set_yticks([0, 150, 300, 450, 600])
    ax_c.set_xlabel("Steps per submission (batch_steps)")
    ax_c.set_ylabel("Single 2-h solve time (ms)")
    ax_c.legend(frameon=False, loc="upper right", fontsize=6.0, handlelength=1.45, labelspacing=0.14, borderpad=0.1)

    # --- Panel d: Six-rung L40S CUDA optimization ladder normalized to Production FP32+Kahan = 1.00x ---
    ladder = (l40s_base or {}).get("ablation_and_batch", {}).get("cuda_ablation_ladder", [])
    if ladder:
        rung_labels = [
            ("1_sync_per_step_noshuf", "Per-step sync"),
            ("2_async_batch64_noshuf", "+ Batch = 64"),
            ("3_async_batch64_warpshuf", "+ Warp shuffle"),
            ("4_cudagraph_warpshuf_fp32_nokahan", "+ Graph (no Kahan)"),
            ("5_cudagraph_warpshuf_fp32_kahan", "Prod. FP32+Kahan"),
            ("6_cudagraph_warpshuf_fp64", "Native CUDA FP64"),
        ]
        y_pos = np.arange(len(rung_labels), dtype=np.float64)
        bar_h = 0.36
        specs = [
            ("sac_1x", "wall_s", "520-cell 2nd (PCIe wall)", C_ARM_CPU, -bar_h / 2),
            ("tree_524k", "gpu_s", "524k-cell 2nd (GPU batch)", C_CUDA, bar_h / 2),
        ]
        for spec_key, metric_key, spec_lbl, col, dy in specs:
            spec_rows = {r["rung"]: r for r in ladder if r["case_spec"] == spec_key}
            prod_key = "5_cudagraph_warpshuf_fp32_kahan"
            if prod_key not in spec_rows:
                continue
            prod_v = float(spec_rows[prod_key][metric_key])
            rel_speed = [prod_v / float(spec_rows[rk][metric_key]) if rk in spec_rows else 0.0 for rk, _ in rung_labels]
            ax_d.barh(y_pos + dy, rel_speed, height=bar_h * 0.90, color=col, alpha=0.92, label=spec_lbl)
            for idx, sp in enumerate(rel_speed):
                va_mode = "bottom" if dy < 0 else "top"
                y_txt = idx + (dy - 0.02 if dy < 0 else dy + 0.02)
                ax_d.text(
                    sp + 0.042,
                    y_txt,
                    f"{sp:.2f}×",
                    va=va_mode,
                    ha="left",
                    fontsize=5.7,
                    color=C_INK if col == C_ARM_CPU else C_CUDA,
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.2},
                )
        # Terminate 1.0x reference line cleanly above rung 5 and separate non-cumulative FP64 baseline
        ax_d.plot([1.0, 1.0], [-0.45, 4.45], color=C_INK, ls=":", lw=0.75, zorder=1)
        ax_d.axhline(4.52, xmin=0.0, xmax=0.52, color=C_INK, ls="--", lw=0.55, alpha=0.55)
        ax_d.set_xlim(0.0, 1.48)
        ax_d.set_ylim(-0.52, 5.58)
        ax_d.set_yticks(y_pos)
        ax_d.set_yticklabels([lbl for _, lbl in rung_labels], fontsize=6.7)
        ax_d.invert_yaxis()
        ax_d.set_xlabel("Relative speed (Prod. FP32+Kahan = 1.0×)")
        ax_d.legend(frameon=False, loc="lower right", fontsize=5.8, labelspacing=0.13, borderpad=0.05)

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)


def plot_external_competitors(
    _m3_base: dict[str, Any] | None,
    _l40s_base: dict[str, Any] | None,
    m3_rev: dict[str, Any] | None,
    l40s_rev: dict[str, Any] | None,
    m3_r2: dict[str, Any] | None,
    l40s_r2: dict[str, Any] | None,
    l40s_r2_lf: list[dict[str, Any]] | None,
    _m3_r3: dict[str, Any] | None,
    l40s_r3: dict[str, Any] | None,
    out_pdf: Path,
    out_png: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(6.5, 5.25))
    fig.subplots_adjust(left=0.105, right=0.985, bottom=0.095, top=0.945, wspace=0.29, hspace=0.36)
    ax_a, ax_b, ax_c, ax_d = axes.flat
    _tufte_ax(ax_a, "a")
    _tufte_ax(ax_b, "b")
    _tufte_ax(ax_c, "c")
    _tufte_ax(ax_d, "d")

    # --- Panel a: L40S CUDA — LISFLOOD-FP 8.3 vs venant (CLI wall & nsys GPU kernel / GPU batch time) ---
    lf_l = l40s_r2_lf if l40s_r2_lf else (l40s_rev or {}).get("lisflood_l40s", [])
    nsys_lf = (l40s_r3 or {}).get("nsys_profiles", {}).get("lisflood_vs_hydro_nsys_kernel", [])
    if lf_l:
        for s_key, y_col, style, col, mfc_c, lbl in (
            ("lisflood_8.3_cuda_fv2", "wall_median_s", ":v", C_LF, "white", "LISFLOOD FV2 (CLI)"),
            ("lisflood_8.3_cuda_fv1", "wall_median_s", "--^", C_LF, "white", "LISFLOOD FV1 (CLI)"),
            ("hydro_cuda_second", "wall_median_s", ":D", C_CUDA, "white", "venant CUDA 2nd (CLI)"),
            ("hydro_cuda_first", "wall_median_s", "--o", C_CUDA, "white", "venant CUDA 1st (CLI)"),
        ):
            x, y = _series_xy(lf_l, lambda r, k=s_key, yc=y_col: r["solver"] == k and yc in r, "nx", y_col)
            if len(x):
                ax_a.plot(x, y, style, color=col, lw=1.25, ms=2.9, mfc=mfc_c, label=lbl)

        if nsys_lf:
            xs_ns = np.array([float(r["nx"]) for r in nsys_lf], dtype=np.float64)
            ys_fv2 = np.array([float(r["lisflood_fv2_nsys_kernel_s"]) for r in nsys_lf], dtype=np.float64)
            ys_fv1 = np.array([float(r["lisflood_fv1_nsys_kernel_s"]) for r in nsys_lf], dtype=np.float64)
            ax_a.plot(xs_ns, ys_fv2, "-.v", color=C_LF, lw=1.4, ms=3.1, mfc=C_LF, label="LISFLOOD FV2 (nsys GPU)")
            ax_a.plot(xs_ns, ys_fv1, "-^", color=C_LF, lw=1.45, ms=3.2, mfc=C_LF, label="LISFLOOD FV1 (nsys GPU)")
        else:
            for s_key, style, lbl in (
                ("lisflood_8.3_cuda_fv2", "-.v", "LISFLOOD FV2 (Δwall)"),
                ("lisflood_8.3_cuda_fv1", "-^", "LISFLOOD FV1 (Δwall)"),
            ):
                x, y = _series_xy(lf_l, lambda r, k=s_key: r["solver"] == k, "nx", "pure_480step_loop_s")
                if len(x):
                    ax_a.plot(x, y, style, color=C_LF, lw=1.4, ms=3.1, mfc=C_LF, label=lbl)

        for s_key, style, mfc_c, lbl in (
            ("hydro_cuda_second", "-.D", C_CUDA, "venant CUDA 2nd (GPU batch)"),
            ("hydro_cuda_first", "-o", C_CUDA, "venant CUDA 1st (GPU batch)"),
        ):
            x, y = _series_xy(lf_l, lambda r, k=s_key: r["solver"] == k, "nx", "gpu_kernel_median_s")
            if len(x):
                ax_a.plot(x, y, style, color=C_CUDA, lw=1.45, ms=3.1, mfc=mfc_c, label=lbl)

    ax_a.set_xscale("log")
    ax_a.set_yscale("log")
    ax_a.set_ylim(1.8e-3, 38.0)
    ax_a.set_xticks([800, 3200, 12800, 51200])
    ax_a.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1000:.1f}k" if v >= 1000 else f"{int(v)}"))
    ax_a.xaxis.set_minor_formatter(NullFormatter())
    ax_a.set_xlabel("Channel cells $N_x$ (L40S; LISFLOOD $4\\times N_x$)")
    ax_a.set_ylabel("CLI wall or GPU time (s)")
    if lf_l:
        ax_a.legend(
            frameon=False,
            loc="upper left",
            ncol=2,
            columnspacing=0.6,
            fontsize=4.95,
            handlelength=1.3,
            labelspacing=0.10,
            borderpad=0.05,
        )

    # --- Panel b: M3 Max Metal — LISFLOOD-FP 8.3 vs venant (distinct markers!) ---
    lf_m = (m3_rev or {}).get("lisflood_m3_differential", [])
    lf_m_iqr = {int(r["nx"]): r for r in (m3_r2 or {}).get("m3_lisflood_paired_iqr", [])}
    if lf_m:
        if lf_m_iqr:
            xs_iqr = np.array(sorted(lf_m_iqr), dtype=np.float64)
            ys_cli = np.array([float(lf_m_iqr[int(nx)]["cli_wall_median_s"]) for nx in xs_iqr], dtype=np.float64)
            ys_dw = np.array([float(lf_m_iqr[int(nx)]["dwall_480step_median_s"]) for nx in xs_iqr], dtype=np.float64)
            ax_b.plot(xs_iqr, ys_cli, "--d", color=C_LF, lw=1.4, ms=3.2, mfc="white", label="LISFLOOD Metal FV1 (CLI)")
            ax_b.plot(xs_iqr, ys_dw, "-d", color=C_LF, lw=1.4, ms=3.2, mfc=C_LF, label="LISFLOOD Metal FV1 (Δwall)")
        else:
            for y_col, style, mfc_c, lbl in (
                ("cli_wall_median_s", "--d", "white", "LISFLOOD Metal FV1 (CLI)"),
                ("pure_480step_loop_s", "-d", C_LF, "LISFLOOD Metal FV1 (Δwall)"),
            ):
                x, y = _series_xy(lf_m, lambda r: r["solver"] == "lisflood_8.3_metal_fv1", "nx", y_col)
                if len(x):
                    ax_b.plot(x, y, style, color=C_LF, lw=1.4, ms=3.2, mfc=mfc_c, label=lbl)

        for s_key, y_col, style, mfc_c, lbl in (
            ("hydro_metal_first", "cli_wall_median_s", "--o", "white", "venant Metal 1st (CLI)"),
            ("hydro_metal_second", "gpu_kernel_median_s", ":^", "white", "venant Metal 2nd (GPU batch)"),
            ("hydro_metal_first", "gpu_kernel_median_s", "-s", C_METAL, "venant Metal 1st (GPU batch)"),
        ):
            x, y = _series_xy(lf_m, lambda r, k=s_key: r["solver"] == k, "nx", y_col)
            if len(x):
                ax_b.plot(x, y, style, color=C_METAL, lw=1.4, ms=3.2, mfc=mfc_c, label=lbl)

    ax_b.set_xscale("log")
    ax_b.set_yscale("log")
    ax_b.set_ylim(2.5e-3, 10.0)
    ax_b.set_xticks([800, 3200, 12800, 51200])
    ax_b.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1000:.1f}k" if v >= 1000 else f"{int(v)}"))
    ax_b.xaxis.set_minor_formatter(NullFormatter())
    ax_b.set_xlabel("Channel cells $N_x$ (M3 Max; LISFLOOD $4\\times N_x$)")
    ax_b.set_ylabel("CLI wall, Δwall, or GPU time (s)")
    ax_b.legend(frameon=False, loc="upper left", fontsize=5.7, handlelength=1.45, labelspacing=0.11, borderpad=0.05)

    # --- Panel c: Native SPRNT 1.3.7 vs venant on 32-core EPYC + L40S (distinct markers!) ---
    sp_nat = (l40s_rev or {}).get("sprnt_native", {}).get("scaling", [])
    if sp_nat:
        for pred_fn, style, col, mfc_c, lbl in (
            (lambda r: r["solver"].endswith("par64_courant_dt"), "-D", C_SPRNT, C_SPRNT, "SPRNT 32p par64 (Cr≈1)"),
            (
                lambda r: r["solver"].endswith("par64_implicit_dt30s"),
                "--s",
                C_SPRNT,
                "white",
                "SPRNT 32p par64 (Δt=30 s)",
            ),
            (lambda r: r["solver"] == "sprnt_1.3.7_1t_courant_dt", ":v", C_SPRNT, "white", "SPRNT 1T 1-run (Cr≈1)"),
            (lambda r: str(r["solver"]).endswith("indep_ens64"), "-^", C_X86, C_X86, "venant EPYC 32p (64-run)"),
            (lambda r: r["solver"] == "hydro_cuda_ens64", "-o", C_CUDA, C_CUDA, "venant L40S packed (64-run)"),
            (lambda r: r["solver"] == "hydro_cuda", "--o", C_CUDA, "white", "venant L40S (1-run)"),
        ):
            x, y = _series_xy(sp_nat, pred_fn, "cells", "wall_median_s")
            if len(x):
                ax_c.plot(x, y, style, color=col, lw=1.4, ms=3.3, mfc=mfc_c, label=lbl)
        ax_c.text(1080, 0.145, "1-run ≈ 64-run\n(launch-bound)", fontsize=5.8, color=C_CUDA, ha="center", va="top")

    ax_c.set_xscale("log")
    ax_c.set_yscale("log")
    ax_c.set_ylim(2.5e-2, 180.0)
    ax_c.set_xticks([120, 360, 1080, 3240])
    ax_c.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v)}"))
    ax_c.xaxis.set_minor_formatter(NullFormatter())
    ax_c.minorticks_off()
    ax_c.set_xlabel("Y-junction cells $N$ (1-h reversal)")
    ax_c.set_ylabel("Measured wall time (s)")
    ax_c.legend(frameon=False, loc="upper left", fontsize=5.6, handlelength=1.45, labelspacing=0.11, borderpad=0.05)

    # --- Panel d: All-64-Member Self-Convergence Accuracy-vs-Runtime Pareto Front (N = 1,080) ---
    sp_par = [r for r in (l40s_rev or {}).get("sprnt_native", {}).get("pareto", []) if int(r["cells"]) == 1080]
    self_conv = (l40s_r2 or {}).get("self_convergence_ens64", {})
    self_map = {
        round(float(r["dt_s"]), 2): float(r["ens64_self_stage_rmse_vs_sprnt27x_mm"])
        for r in self_conv.get("sprnt_pareto_ens64_self_convergence", [])
    }
    if sp_par:
        par_key = next((k for k in sp_par[0] if k.startswith("par64_") and k.endswith("_wall_s")), "single_wall_s")
        sp_sorted = sorted(sp_par, key=lambda r: float(r["dt_s"]))
        xs_p = np.array([float(r[par_key]) for r in sp_sorted], dtype=np.float64)
        if self_map:
            ys_p = np.array([self_map[round(float(r["dt_s"]), 2)] for r in sp_sorted], dtype=np.float64)
            y_lbl = "64-run self-convergence RMSE (mm)"
        else:
            ys_p = np.array([float(r["stage_rmse_vs_81x_mm"]) for r in sp_sorted], dtype=np.float64)
            y_lbl = "Stage RMSE vs fine ref. (mm)"
        ax_d.plot(xs_p, ys_p, "-D", color=C_SPRNT, lw=1.5, ms=3.9, label="SPRNT 32p par64 (Δt = 1.3–60 s)")

        # Label all 6 Δt points with crisp leader lines so there is zero ambiguity between 30 s and 60 s
        offsets: dict[int, tuple[str, tuple[int, int]]] = {
            1: ("1.3 s", (-16, 8)),
            4: ("4 s", (-2, 9)),
            10: ("10 s", (4, 7)),
            15: ("15 s", (-4, 10)),
            30: ("30 s", (-22, -12)),
            60: ("60 s", (-18, 7)),
        }
        for xv, yv, r in zip(xs_p, ys_p, sp_sorted):
            dt_key = 1 if float(r["dt_s"]) < 2.0 else int(round(float(r["dt_s"])))
            lbl_dt, xy_off = offsets.get(dt_key, (f"{dt_key} s", (4, 4)))
            ax_d.annotate(
                lbl_dt,
                xy=(float(xv), float(yv)),
                xytext=xy_off,
                textcoords="offset points",
                fontsize=5.8,
                color=C_SPRNT,
                arrowprops={"arrowstyle": "-", "lw": 0.45, "color": C_SPRNT},
            )
    else:
        y_lbl = "64-run self-convergence RMSE (mm)"

    cross_mm = float(
        self_conv.get("converged_ens64_cross_code_sprnt3240_vs_hydro9720", {}).get("stage_rmse_mm") or 7.96
    )
    ax_d.axhline(cross_mm, color=C_INK, ls=":", lw=0.75, zorder=1)
    ax_d.text(
        0.25, cross_mm * 0.86, f"{cross_mm:.2f} mm cross-code offset", fontsize=5.6, color=C_INK, ha="left", va="top"
    )

    if sp_nat:
        h_1 = next((r for r in sp_nat if r["cells"] == 1080 and r["solver"] == "hydro_cuda"), None)
        h_cuda64 = next((r for r in sp_nat if r["cells"] == 1080 and r["solver"] == "hydro_cuda_ens64"), None)
        h_cpu64 = next((r for r in sp_nat if r["cells"] == 1080 and str(r["solver"]).endswith("indep_ens64")), None)
        h_cuda_err = float(
            self_conv.get("hydro_ens64_N1080_cuda_vs_hydro9720", {}).get("stage_rmse_mm")
            or (h_1 or {}).get("stage_rmse_vs_81x_mm")
            or 0.168
        )
        h_cpu_err = float(self_conv.get("hydro_ens64_N1080_cpu_vs_hydro9720", {}).get("stage_rmse_mm") or h_cuda_err)
        if h_cuda64:
            ax_d.scatter(
                [float(h_cuda64["wall_median_s"])],
                [h_cuda_err],
                s=38,
                marker="o",
                color=C_CUDA,
                zorder=5,
                label="venant L40S packed 64-run",
            )
        if h_cpu64:
            ax_d.scatter(
                [float(h_cpu64["wall_median_s"])],
                [h_cpu_err],
                s=36,
                marker="^",
                color=C_X86,
                zorder=5,
                label="venant EPYC 32p 64-run",
            )

    ax_d.set_xscale("log")
    ax_d.set_yscale("log")
    ax_d.set_xlim(0.22, 16.5)
    ax_d.set_ylim(0.065, 68.0)
    ax_d.yaxis.set_major_locator(LogLocator(base=10.0, subs=(1.0,), numticks=6))
    ax_d.set_xlabel("Measured 64-run ensemble wall time (s)")
    ax_d.set_ylabel(y_lbl)
    ax_d.legend(
        frameon=False,
        loc="lower right",
        fontsize=5.8,
        handlelength=1.45,
        labelspacing=0.13,
        borderpad=0.05,
    )

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Render Tufte-minimal multi-platform benchmark figures.")
    parser.add_argument("--m3-json", type=Path, default=None)
    parser.add_argument("--l40s-json", type=Path, default=None)
    parser.add_argument("--m3-review-json", type=Path, default=None)
    parser.add_argument("--l40s-review-json", type=Path, default=None)
    parser.add_argument("--m3-r2-json", type=Path, default=None)
    parser.add_argument("--l40s-r2-json", type=Path, default=None)
    parser.add_argument("--l40s-r2-lf-json", type=Path, default=None)
    parser.add_argument("--m3-r3-json", type=Path, default=None)
    parser.add_argument("--l40s-r3-json", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--artifact-dir", type=Path, default=None)
    args = parser.parse_args()

    _configure_style()
    repo_root = Path(__file__).resolve().parents[2]
    m3_base = _load_json(args.m3_json)
    l40s_base = _load_json(args.l40s_json)
    m3_rev = _load_json(args.m3_review_json)
    l40s_rev = _load_json(args.l40s_review_json)
    m3_r2 = _load_json(args.m3_r2_json)
    l40s_r2 = _load_json(args.l40s_r2_json)
    l40s_r2_lf = _load_json(args.l40s_r2_lf_json)
    m3_r3 = _load_json(
        args.m3_r3_json or (repo_root / "bench-results/review_experiments/r3_local_referee_results.json")
    )
    l40s_r3 = _load_json(
        args.l40s_r3_json or (repo_root / "bench-results/multi_platform/river_l40s_review/r3_07/r3_l40s_referee.json")
    )
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    figs = [
        ("fig_scaling_roofline", plot_scaling_roofline),
        ("fig_ensemble_ablation", plot_ensemble_and_ablation),
        ("fig_external_competitors", plot_external_competitors),
    ]
    for stem, fn in figs:
        pdf_p = out_dir / f"{stem}.pdf"
        png_p = out_dir / f"{stem}.png"
        fn(m3_base, l40s_base, m3_rev, l40s_rev, m3_r2, l40s_r2, l40s_r2_lf, m3_r3, l40s_r3, pdf_p, png_p)
        print(f"Wrote {pdf_p} and {png_p}")
        if args.artifact_dir is not None:
            args.artifact_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(png_p, args.artifact_dir / f"{stem}.png")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
