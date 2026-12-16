"""Bed-profile perturbation API and backwater scour-trough experiments on the 923-km Mississippi.

Loads the calibrated 923-km Lower Mississippi baseline (`calibrate.py`), provides a general API
to apply arbitrary bed perturbations (`bed_m`, `delta_bed_m`, or `z_hyd_bed_m`) while preserving
geodetic bankfull/levee elevations and all boundary/lateral forcings, and executes batched
counterfactual ensembles in a single Apple Silicon Metal GPU dispatch.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import dataclass
import json
from pathlib import Path
import sys
import time
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (REPO_ROOT, REPO_ROOT / "python"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import venant  # noqa: E402
from benchmarks.mississippi_900km.model import (  # noqa: E402
    DAY_S,
    HOUR_S,
    MAINSTEM_GAUGES,
    PriorGeometry,
    build_network,
    build_survey_prior_geometry,
    load_forcing_and_observations,
    member_channel_arrays,
    rbf_weights,
    unconstrained_to_physical,
)

DEFAULT_INPUTS_DIR = REPO_ROOT / "bench-results/mississippi_900km/inputs"
DEFAULT_CAL_DIR = REPO_ROOT / "bench-results/mississippi_900km/calibrated"
DEFAULT_EXP_DIR = REPO_ROOT / "bench-results/mississippi_900km/experiments/scour_trough"


@dataclass(frozen=True)
class CalibratedBaseline:
    """Self-contained calibrated 923-km baseline state for bed-modification experiments."""

    geom: PriorGeometry
    forcing: dict[str, Any]
    phys_post: dict[str, Any]
    base_channels: dict[str, np.ndarray]


def load_calibrated_baseline(
    inputs_dir: Path = DEFAULT_INPUTS_DIR,
    calibrated_dir: Path = DEFAULT_CAL_DIR,
) -> CalibratedBaseline:
    from benchmarks.mississippi_900km.calibrate import recover_physical_params_from_bundle

    geom = build_survey_prior_geometry(inputs_dir)
    forcing = load_forcing_and_observations(inputs_dir)
    bundle_dir = calibrated_dir / "baseline_bundle"
    if (bundle_dir / "cells.parquet").exists():
        phys_post = recover_physical_params_from_bundle(bundle_dir, geom, forcing)
    else:
        with np.load(calibrated_dir / "posterior_state.npz") as z:
            u_post_med = z["u_post_med"].astype(np.float64)
        phys_post = unconstrained_to_physical(u_post_med)
    base_ch = member_channel_arrays(geom, phys_post)
    return CalibratedBaseline(
        geom=geom,
        forcing=forcing,
        phys_post=phys_post,
        base_channels=base_ch,
    )


def invert_from_hydraulic_bed(
    geom: PriorGeometry,
    target_z_hyd_bed_m: np.ndarray,
) -> np.ndarray:
    """Convert a target hydraulic mean bed profile z_hyd = WSE_50 - A_50/W_50 to trapezoid invert."""
    h_target = np.maximum(geom.wse_p50_m - np.asarray(target_z_hyd_bed_m, dtype=np.float64), 3.0)
    w0 = geom.bottom_width_m
    ss = geom.side_slope
    # For trapezoid at depth d: H = d*(w0 + ss*d)/(w0 + 2*ss*d) => ss*d^2 + (w0 - 2*ss*H)*d - w0*H = 0
    b_coef = w0 - 2.0 * ss * h_target
    disc = np.maximum(b_coef * b_coef + 4.0 * ss * w0 * h_target, 0.0)
    d_req = np.where(
        ss > 1e-8,
        (-b_coef + np.sqrt(disc)) / np.maximum(2.0 * ss, 1e-12),
        h_target,
    )
    return geom.wse_p50_m - np.maximum(d_req, 2.5)


def build_perturbed_network(
    baseline: CalibratedBaseline,
    *,
    bed_m: np.ndarray | None = None,
    delta_bed_m: np.ndarray | Callable[[np.ndarray], np.ndarray] | None = None,
    z_hyd_bed_m: np.ndarray | None = None,
    preserve_bankfull_elevation: bool = True,
) -> tuple[venant.Network, dict[str, np.ndarray]]:
    """Build and warm-start a 923-km Network with a modified bed profile."""
    n_set = sum(x is not None for x in (bed_m, delta_bed_m, z_hyd_bed_m))
    if n_set > 1:
        raise ValueError("specify at most one of bed_m, delta_bed_m, or z_hyd_bed_m")

    if bed_m is not None:
        bed_override = np.asarray(bed_m, dtype=np.float64)
    elif delta_bed_m is not None:
        dz = (
            delta_bed_m(baseline.geom.cell_x_km) if callable(delta_bed_m) else np.asarray(delta_bed_m, dtype=np.float64)
        )
        bed_override = baseline.base_channels["bed"] + dz
    elif z_hyd_bed_m is not None:
        bed_override = invert_from_hydraulic_bed(baseline.geom, np.asarray(z_hyd_bed_m, dtype=np.float64))
    else:
        bed_override = baseline.base_channels["bed"].copy()

    net = build_network(
        baseline.geom,
        baseline.forcing,
        baseline.phys_post,
        bed_override_m=bed_override,
        preserve_bankfull_elevation=preserve_bankfull_elevation,
    )
    ch = member_channel_arrays(
        baseline.geom,
        baseline.phys_post,
        bed_override_m=bed_override,
        preserve_bankfull_elevation=preserve_bankfull_elevation,
    )
    return net, ch


def make_scour_trough_scenarios(baseline: CalibratedBaseline) -> dict[str, dict[str, np.ndarray]]:
    """Construct 6 counterfactual bed profiles testing the Lower Mississippi backwater scour trough."""
    x_km = baseline.geom.cell_x_km
    z_hyd_base = baseline.base_channels["z_hyd_bed"]
    bed_base = baseline.base_channels["bed"]

    # Monotonic un-scoured chordal alluvial grade across the lower-river concave scour bowl:
    # connects the upstream entrance of the trough (~345 km, z_hyd ~ -8.8 m) smoothly at positive
    # seaward bed slope down to the distal mouth depth (-10.86 km, z_hyd ~ -11.4 m => H_50 ~ 11.1 m
    # at Belle Chasse, matching normal-flow pair-inversion depth without an artificial flat sill).
    z_up_anchor = float(np.median(z_hyd_base[(x_km >= 335.0) & (x_km <= 365.0)]))
    z_dn_anchor = float(np.median(z_hyd_base[(x_km >= -10.86) & (x_km <= 10.0)]))
    z_chord = np.interp(
        x_km,
        [-10.86, 350.0],
        [min(z_dn_anchor, z_up_anchor - 2.2), z_up_anchor],
    )
    # Smoothly blend chord into baseline above 350 km so upstream (>380 km) bed is untouched
    taper_lo = 1.0 / (1.0 + np.exp((x_km - 355.0) / 14.0))
    trough_fill_hyd_m = np.maximum(z_chord - z_hyd_base, 0.0) * taper_lo
    trough_fill_hyd_m = rbf_weights(x_km, x_km, 8.0) @ trough_fill_hyd_m

    scenarios: dict[str, dict[str, np.ndarray]] = {}
    for run_id, frac in (
        ("baseline", 0.00),
        ("fill_25pct", 0.25),
        ("fill_50pct", 0.50),
        ("fill_75pct", 0.75),
        ("no_trough_chord_100pct", 1.00),
    ):
        if frac == 0.0:
            bed_s = bed_base.copy()
        else:
            z_target = z_hyd_base + frac * trough_fill_hyd_m
            bed_s = invert_from_hydraulic_bed(baseline.geom, z_target)
        scenarios[run_id] = {"bed_m": bed_s}

    # Counterfactual 6: remove distal Head-of-Passes / Southwest Pass mouth-bar shoaling (< 115 km),
    # extending the deep -22 m scour-trough floor continuously out to East Jetty
    trough_floor_m = float(np.percentile(z_hyd_base[(x_km >= 100.0) & (x_km <= 220.0)], 15))
    mouth_taper = 1.0 / (1.0 + np.exp((x_km - 85.0) / 15.0))
    z_no_shoal = z_hyd_base - np.maximum(z_hyd_base - trough_floor_m, 0.0) * mouth_taper
    scenarios["no_mouth_shoal"] = {"bed_m": invert_from_hydraulic_bed(baseline.geom, z_no_shoal)}
    return scenarios


def run_bed_experiments(
    baseline: CalibratedBaseline,
    scenarios: dict[str, dict[str, np.ndarray]],
    *,
    backend: venant.Backend = "metal",
    preserve_bankfull_elevation: bool = True,
) -> tuple[venant.EnsembleResult, dict[str, dict[str, np.ndarray]]]:
    """Warm-start, pre-flight inspect, and solve all bed experiments in one Metal GPU dispatch."""
    duration_s = float(baseline.forcing["grid_times_s"][-1])
    run_ids = list(scenarios.keys())
    nets: list[venant.Network] = []
    channels_by_id: dict[str, dict[str, np.ndarray]] = {}

    for rid in run_ids:
        spec = scenarios[rid]
        net, ch = build_perturbed_network(
            baseline,
            bed_m=spec.get("bed_m"),
            delta_bed_m=spec.get("delta_bed_m"),
            z_hyd_bed_m=spec.get("z_hyd_bed_m"),
            preserve_bankfull_elevation=preserve_bankfull_elevation,
        )
        diags = net.inspect(duration=duration_s)
        errs = [d for d in diags if d.severity == "error"]
        if errs:
            raise RuntimeError(f"Scenario {rid!r} failed pre-flight inspection: {errs}")
        nets.append(net)
        channels_by_id[rid] = ch

    ens = venant.solve_ensemble(
        nets,
        duration=duration_s,
        sample_interval=HOUR_S,
        backend=backend,
        scheme="second",
        run_ids=run_ids,
    )
    return ens, channels_by_id


def render_experiment_figure(
    out_png: Path,
    out_pdf: Path,
    *,
    baseline: CalibratedBaseline,
    ens: venant.EnsembleResult,
    channels_by_id: dict[str, dict[str, np.ndarray]],
) -> None:
    """Render 6-panel geomorphic analysis of the Lower Mississippi backwater scour-trough experiments."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 8.5,
            "axes.labelsize": 8.5,
            "xtick.labelsize": 7.8,
            "ytick.labelsize": 7.8,
            "legend.fontsize": 6.9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.8,
            "pdf.fonttype": 42,
        }
    )

    fig = plt.figure(figsize=(11.2, 8.8))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.12, 1.0], hspace=0.34, wspace=0.28)

    ax_bed = fig.add_subplot(gs[0, 0])
    ax_vel_lo = fig.add_subplot(gs[0, 1])
    ax_vel_hi = fig.add_subplot(gs[0, 2])

    palette = {
        "baseline": ("#111827", "-", 1.8, "Calibrated bed (full trough)"),
        "fill_25pct": ("#60a5fa", "-", 1.15, "25% trough filled"),
        "fill_50pct": ("#2563eb", "-", 1.25, "50% trough filled"),
        "fill_75pct": ("#d97706", "-", 1.3, "75% trough filled"),
        "no_trough_chord_100pct": ("#dc2626", "-", 1.75, "Monotonic chord (no trough)"),
        "no_mouth_shoal": ("#059669", "--", 1.35, "No mouth-bar shoal (<90 km)"),
    }

    x_cell = baseline.geom.cell_x_km
    bin_km = baseline.forcing["bin_centers_km"]
    days = baseline.forcing["grid_times_s"] / DAY_S
    n_g = len(MAINSTEM_GAUGES)

    # Low-flow window (Days 4..11: Dec 19-26, Q_BR ~ 6,200 m3/s) & Crest window (Days 136..144: Apr 30-May 8)
    lo_win = slice(4 * 24, 11 * 24)
    hi_win = slice(136 * 24, 144 * 24)

    for r_idx, rid in enumerate(ens.run_ids):
        col, ls, lw, lbl = palette[rid]
        ch = channels_by_id[rid]
        stage_swot = ens.stage[r_idx, :, n_g:]
        vel_swot = ens.velocity[r_idx, :, n_g:]

        # Panel a: Bed profiles & flood-crest WSE profiles (0..620 km focus)
        ax_bed.plot(x_cell, ch["z_hyd_bed"], color=col, ls=ls, lw=lw, label=lbl)
        if rid in ("baseline", "fill_50pct", "no_trough_chord_100pct", "no_mouth_shoal"):
            ax_bed.plot(bin_km, np.median(stage_swot[hi_win], axis=0), color=col, ls=ls, lw=lw * 0.85, alpha=0.85)

        # Panel b: Low-flow spatial velocity U(x) (M1 backwater deceleration test)
        u_lo = rbf_weights(bin_km, bin_km, 7.5) @ np.median(vel_swot[lo_win], axis=0)
        ax_vel_lo.plot(bin_km, u_lo, color=col, ls=ls, lw=lw, label=lbl)

        # Panel c: Flood-crest spatial velocity U(x) (M2 flood drawdown / scour attractor test)
        u_hi = rbf_weights(bin_km, bin_km, 7.5) @ np.median(vel_swot[hi_win], axis=0)
        ax_vel_hi.plot(bin_km, u_hi, color=col, ls=ls, lw=lw, label=lbl)

    ax_bed.set_xlim(620.0, -18.0)
    ax_bed.set_ylim(-25.5, 29.5)
    ax_bed.axhline(0.0, color="#cbd5e1", ls=":", lw=0.8)
    ax_bed.set_xlabel("SWORD river distance (km)")
    ax_bed.set_ylabel("Bed & crest WSE (m EGM2008)")
    ax_bed.set_title("Counterfactual beds & flood-crest WSE", fontsize=8.6, pad=4)
    ax_bed.legend(loc="lower left", frameon=False, fontsize=6.2)
    ax_bed.text(-0.16, 1.07, "a", transform=ax_bed.transAxes, fontsize=10, fontweight="bold", va="top")

    ax_vel_lo.set_xlim(520.0, -18.0)
    ax_vel_lo.set_ylim(0.18, 1.60)
    ax_vel_lo.set_xlabel("SWORD river distance (km)")
    ax_vel_lo.set_ylabel("Cross-sectional velocity U (m/s)")
    ax_vel_lo.set_title("Low flow ($Q_{\\mathrm{BR}}$ ≈ 6,200 m³/s): M1 ponding", fontsize=8.6, pad=4)
    ax_vel_lo.text(-0.16, 1.07, "b", transform=ax_vel_lo.transAxes, fontsize=10, fontweight="bold", va="top")

    ax_vel_hi.set_xlim(520.0, -18.0)
    ax_vel_hi.set_ylim(0.38, 2.78)
    ax_vel_hi.set_xlabel("SWORD river distance (km)")
    ax_vel_hi.set_ylabel("Cross-sectional velocity U (m/s)")
    ax_vel_hi.set_title("Flood crest ($Q_{\\mathrm{BR}}$ ≈ 35,400 m³/s): M2 acceleration", fontsize=8.6, pad=4)
    ax_vel_hi.text(-0.16, 1.07, "c", transform=ax_vel_hi.transAxes, fontsize=10, fontweight="bold", va="top")

    # Panels d-f: Stage hydrograph response at Red River Ldg (493 km), Baton Rouge (381 km), New Orleans (178 km)
    name_to_idx = {nm: i for i, (nm, _) in enumerate(MAINSTEM_GAUGES)}
    hydro_panels = [
        ("d", "red_river_ldg", "Red River Ldg / ORCS (493 km)"),
        ("e", "baton_rouge", "Baton Rouge (381 km)"),
        ("f", "new_orleans", "New Orleans / Carrollton (178 km)"),
    ]
    for c_i, (lbl, g_key, title_str) in enumerate(hydro_panels):
        ax = fig.add_subplot(gs[1, c_i])
        g_idx = name_to_idx[g_key]
        for r_idx, rid in enumerate(ens.run_ids):
            col, ls, lw, _ = palette[rid]
            ax.plot(days, ens.stage[r_idx, :, g_idx], color=col, ls=ls, lw=lw)

        # Annotate flood-crest delta (no_trough_chord_100pct minus baseline)
        base_idx = ens.run_ids.index("baseline")
        lin_idx = ens.run_ids.index("no_trough_chord_100pct")
        d_crest = float(np.max(ens.stage[lin_idx, :, g_idx]) - np.max(ens.stage[base_idx, :, g_idx]))
        ax.text(
            0.04,
            0.94,
            f"No-trough crest ΔWSE = {d_crest:+.2f} m",
            transform=ax.transAxes,
            fontsize=7.3,
            color="#dc2626",
            va="top",
            fontweight="bold",
        )
        ax.set_title(title_str, fontsize=8.6, pad=4)
        ax.set_xlim(0.0, float(days[-1]))
        ax.set_xlabel("Days since 2024-12-15")
        if c_i == 0:
            ax.set_ylabel("Stage / WSE (m EGM2008)")
        ax.text(-0.16, 1.07, lbl, transform=ax.transAxes, fontsize=10, fontweight="bold", va="top")

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs-dir", type=Path, default=DEFAULT_INPUTS_DIR)
    parser.add_argument("--calibrated-dir", type=Path, default=DEFAULT_CAL_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_EXP_DIR)
    parser.add_argument("--backend", default="metal", choices=("auto", "metal", "cpu", "cpu-fp32"))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    baseline = load_calibrated_baseline(args.inputs_dir, args.calibrated_dir)
    scenarios = make_scour_trough_scenarios(baseline)

    print(f"Running {len(scenarios)} 923-km x 168-day bed-profile experiments on {args.backend}...", flush=True)
    t0 = time.perf_counter()
    ens, channels_by_id = run_bed_experiments(baseline, scenarios, backend=args.backend)
    wall_s = time.perf_counter() - t0
    print(
        f"Solved {len(scenarios)} bed experiments in {wall_s:.2f}s "
        f"(gpu={ens.gpu_seconds:.2f}s, device={ens.device}, steps={ens.steps})",
        flush=True,
    )

    name_to_idx = {nm: i for i, (nm, _) in enumerate(MAINSTEM_GAUGES)}
    n_g = len(MAINSTEM_GAUGES)
    bin_km = baseline.forcing["bin_centers_km"]
    lo_win = slice(4 * 24, 11 * 24)
    hi_win = slice(136 * 24, 144 * 24)

    band_up = (bin_km >= 250.0) & (bin_km <= 350.0)
    band_trough = (bin_km >= 90.0) & (bin_km <= 190.0)

    base_idx = ens.run_ids.index("baseline")
    report_rows: list[dict[str, Any]] = []
    for r_idx, rid in enumerate(ens.run_ids):
        vel_swot = ens.velocity[r_idx, :, n_g:]
        u_lo_up = float(np.median(vel_swot[lo_win][:, band_up]))
        u_lo_tr = float(np.median(vel_swot[lo_win][:, band_trough]))
        u_hi_up = float(np.median(vel_swot[hi_win][:, band_up]))
        u_hi_tr = float(np.median(vel_swot[hi_win][:, band_trough]))

        crest_deltas = {
            g_nm: float(
                np.max(ens.stage[r_idx, 48:, name_to_idx[g_nm]]) - np.max(ens.stage[base_idx, 48:, name_to_idx[g_nm]])
            )
            for g_nm in (
                "vicksburg",
                "natchez",
                "red_river_ldg",
                "baton_rouge",
                "donaldsonville",
                "new_orleans",
                "belle_chasse",
            )
        }
        row = {
            "scenario": rid,
            "min_z_hyd_bed_m": float(np.min(channels_by_id[rid]["z_hyd_bed"])),
            "belle_chasse_H50_m": float(
                np.interp(134.03, baseline.geom.cell_x_km[::-1], channels_by_id[rid]["h_hyd_p50"][::-1])
            ),
            "low_flow_U_250_350km_m_s": u_lo_up,
            "low_flow_U_90_190km_m_s": u_lo_tr,
            "low_flow_dU_downstream_m_s": u_lo_tr - u_lo_up,
            "crest_U_250_350km_m_s": u_hi_up,
            "crest_U_90_190km_m_s": u_hi_tr,
            "crest_dU_downstream_m_s": u_hi_tr - u_hi_up,
            "crest_wse_change_vs_baseline_m": crest_deltas,
        }
        report_rows.append(row)
        print(
            f"  {rid:22s}: H50_BC={row['belle_chasse_H50_m']:5.1f}m | "
            f"low U: {u_lo_up:.2f}->{u_lo_tr:.2f} m/s ({u_lo_tr - u_lo_up:+.2f}) | "
            f"crest U: {u_hi_up:.2f}->{u_hi_tr:.2f} m/s ({u_hi_tr - u_hi_up:+.2f}) | "
            f"Δcrest BR={crest_deltas['baton_rouge']:+.2f}m NOLA={crest_deltas['new_orleans']:+.2f}m",
            flush=True,
        )

    out_png = args.out_dir / "scour_trough_experiments.png"
    out_pdf = args.out_dir / "scour_trough_experiments.pdf"
    render_experiment_figure(out_png, out_pdf, baseline=baseline, ens=ens, channels_by_id=channels_by_id)

    # Save gauge hydrograph Parquet table (only 16 mainstem gauges for compact fast DuckDB querying)
    ens_df = ens.to_dataframe()
    main_names = {nm for nm, _ in MAINSTEM_GAUGES}
    ens_df[ens_df["gauge"].isin(main_names)].to_parquet(args.out_dir / "experiment_hydrographs.parquet", index=False)

    summary = {
        "wall_seconds": wall_s,
        "gpu_seconds": ens.gpu_seconds,
        "device": ens.device,
        "steps": ens.steps,
        "scenarios": report_rows,
        "figure_png": str(out_png),
        "figure_pdf": str(out_pdf),
    }
    (args.out_dir / "experiment_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nSaved experiment results and figure to {out_png}", flush=True)


if __name__ == "__main__":
    main()
