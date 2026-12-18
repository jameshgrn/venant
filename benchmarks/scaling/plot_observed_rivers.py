"""Render Tufte-minimal river validation and convective-momentum ablation figure at exact \\textwidth (6.5 in)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
from matplotlib.legend_handler import HandlerTuple
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Single near-black + muted geoscience / Okabe-Ito semantic inks (zero muted gray text)
C_INK = "#1F2328"
C_BLUE = "#0072B2"
C_OCHRE = "#C85200"
C_TEAL = "#00796B"
C_SLATE = "#4A5568"

FT = 0.3048
CFS = FT**3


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
            "font.size": 8.5,
            "axes.labelsize": 8.8,
            "xtick.labelsize": 7.7,
            "ytick.labelsize": 7.7,
            "legend.fontsize": 6.9,
            "axes.linewidth": 0.8,
            "axes.edgecolor": C_INK,
            "axes.labelcolor": C_INK,
            "xtick.color": C_INK,
            "ytick.color": C_INK,
            "text.color": C_INK,
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            "xtick.major.size": 3.0,
            "ytick.major.size": 3.0,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _tufte_ax(ax: plt.Axes, panel_letter: str) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(False)
    ax.text(
        -0.16,
        1.04,
        panel_letter,
        transform=ax.transAxes,
        fontsize=10.5,
        fontweight="bold",
        color=C_INK,
        va="bottom",
        ha="left",
    )


def _load_usgs_15min(cache_dir: Path, site_id: str, pcode: str, grid: pd.DatetimeIndex) -> np.ndarray:
    times: list[str] = []
    vals: list[float] = []
    for fp in sorted(cache_dir.glob(f"cont_{site_id}_{pcode}_p*.json")):
        for feat in json.loads(fp.read_text(encoding="utf-8"))["features"]:
            val = feat["properties"].get("value")
            if val is not None:
                times.append(str(feat["properties"]["time"]))
                vals.append(float(val))
    df = pd.DataFrame({"timestamp": pd.to_datetime(times, utc=True), "value": vals})
    df = df.drop_duplicates("timestamp").sort_values("timestamp")
    ser = df.set_index("timestamp")["value"]
    aligned = ser.reindex(ser.index.union(grid)).interpolate("time").bfill().ffill().reindex(grid)
    return aligned.to_numpy(dtype=np.float64)


def render_observed_rivers(repo_root: Path, out_dir: Path, artifact_dir: Path | None = None) -> None:
    _configure_style()
    # Exact 6.50 in delivered \textwidth on US Letter with 1-in margins
    fig, axes = plt.subplots(2, 2, figsize=(6.5, 5.15))
    fig.subplots_adjust(left=0.105, right=0.985, bottom=0.095, top=0.945, wspace=0.29, hspace=0.35)

    # --- Panel a: March 1985 Mississippi-Ohio Confluence (all 3 withheld USACE gauges) ---
    ax_a = axes[0, 0]
    _tufte_ax(ax_a, "a")
    cairo_dir = repo_root / "bench-results/observed/cairo-1985-500m"
    corps_dir = repo_root / "bench-results/observed/diagnostics/corps-inspired-n"
    df_c1 = pd.read_csv(cairo_dir / "first_paired_stage.csv", parse_dates=["archive_time"])
    df_c2 = pd.read_csv(cairo_dir / "second_paired_stage.csv", parse_dates=["archive_time"])
    df_corps = pd.read_csv(corps_dir / "second_paired_stage.csv", parse_dates=["archive_time"])

    c2_tl = df_c2[df_c2["gauge"] == "thompson_landing"].sort_values("archive_time")
    corps_tl = df_corps[df_corps["gauge"] == "thompson_landing"].sort_values("archive_time")
    c2_bp = df_c2[df_c2["gauge"] == "birds_point"].sort_values("archive_time")
    c2_ca = df_c2[df_c2["gauge"] == "cairo"].sort_values("archive_time")
    c1_ca = df_c1[df_c1["gauge"] == "cairo"].sort_values("archive_time")

    sc_tl = ax_a.scatter(c2_tl["archive_time"], c2_tl["observed_stage_m"], s=9, marker="d", color=C_TEAL, zorder=4)
    (ln_tl,) = ax_a.plot(
        c2_tl["archive_time"],
        c2_tl["modeled_stage_m"],
        color=C_TEAL,
        linewidth=1.35,
        zorder=3,
    )
    (ln_tl_cal,) = ax_a.plot(
        corps_tl["archive_time"],
        corps_tl["modeled_stage_m"],
        color=C_TEAL,
        linestyle=":",
        linewidth=1.25,
        zorder=4,
    )
    sc_bp = ax_a.scatter(c2_bp["archive_time"], c2_bp["observed_stage_m"], s=9, marker="^", color=C_OCHRE, zorder=4)
    (ln_bp,) = ax_a.plot(
        c2_bp["archive_time"],
        c2_bp["modeled_stage_m"],
        color=C_OCHRE,
        linewidth=1.35,
        zorder=3,
    )
    sc_ca = ax_a.scatter(c2_ca["archive_time"], c2_ca["observed_stage_m"], s=11, color=C_INK, zorder=5)
    (ln_ca1,) = ax_a.plot(
        c1_ca["archive_time"],
        c1_ca["modeled_stage_m"],
        color=C_SLATE,
        linestyle="--",
        linewidth=1.1,
        zorder=3,
    )
    (ln_ca2,) = ax_a.plot(
        c2_ca["archive_time"],
        c2_ca["modeled_stage_m"],
        color=C_BLUE,
        linewidth=1.55,
        zorder=4,
    )
    ax_a.set_ylabel("Water-surface elev. $\\eta$ (m NGVD29)")
    ax_a.set_xlabel("Date (Feb–Mar 1985, Miss.–Ohio)")
    ax_a.set_xticks(pd.to_datetime(["1985-02-24", "1985-03-06", "1985-03-16", "1985-03-26"]))
    ax_a.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax_a.set_ylim(89.9, 102.3)
    ax_a.legend(
        handles=[(ln_tl, sc_tl), ln_tl_cal, (ln_bp, sc_bp), ln_ca1, (ln_ca2, sc_ca)],
        labels=[
            "Thompson Ldg. 2nd / obs. (RMSE 1.73 m)",
            "Thompson Ldg. USACE n (cal., 0.55 m)",
            "Birds Point 2nd / obs. (0.76 m)",
            "Cairo 1st (0.66 m)",
            "Cairo 2nd / obs. (0.48 m)",
        ],
        handler_map={tuple: HandlerTuple(ndivide=None, pad=0.35)},
        loc="lower center",
        bbox_to_anchor=(0.50, -0.01),
        frameon=False,
        fontsize=5.6,
        handlelength=1.85,
        labelspacing=0.14,
        borderpad=0.1,
    )

    # --- Panel b: Dec 2025 154-reach Willamette Basin flood (withheld Salem & Corvallis Q + GPU ensemble) ---
    ax_b = axes[0, 1]
    _tufte_ax(ax_b, "b")
    will_dir = repo_root / "bench-results/willamette"
    grid_w = pd.date_range("2025-12-14T00:00:00Z", "2025-12-30T00:00:00Z", freq="15min")
    df_will = pd.read_parquet(will_dir / "ensemble_hydrographs.parquet")
    df_will["timestamp"] = pd.to_datetime(df_will["timestamp"], utc=True)

    for site_id, color, obs_ls, name_short, nse_prior in [
        ("USGS-14191000", C_OCHRE, "-", "Salem", "0.943"),
        ("USGS-14171600", C_BLUE, ":", "Corvallis", "0.962"),
    ]:
        obs_qw = _load_usgs_15min(will_dir / "_cache", site_id, "00060", grid_w) * CFS
        sub = df_will[df_will["gauge"] == site_id]
        piv = sub.pivot(index="timestamp", columns="run_id", values="discharge_m3_s").reindex(grid_w)
        ax_b.fill_between(
            grid_w,
            piv.min(axis=1).to_numpy(),
            piv.max(axis=1).to_numpy(),
            color=color,
            alpha=0.26,
            lw=0,
        )
        ax_b.plot(
            grid_w,
            obs_qw,
            color=C_INK,
            linestyle=obs_ls,
            linewidth=1.2,
            label=f"{name_short} USGS obs.",
        )
        ax_b.plot(
            grid_w,
            piv["adcp_x1.0"].to_numpy(),
            color=color,
            linewidth=1.45,
            label=f"{name_short} 1.0× prior (NSE {nse_prior}; 0.8–1.4× range)",
        )

    ax_b.set_ylabel("Discharge $Q$ ($10^3$ m³/s)")
    ax_b.set_xlabel("UTC date (Dec 2025, 154-reach Willamette)")
    ax_b.xaxis.set_major_locator(mdates.DayLocator(bymonthday=[15, 19, 23, 27]))
    ax_b.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax_b.set_ylim(0.0, 4.65e3)
    ax_b.set_yticks([0, 1000, 2000, 3000, 4000])
    ax_b.set_yticklabels(["0", "1", "2", "3", "4"])
    ax_b.legend(loc="upper right", frameon=False, fontsize=5.8, handlelength=1.35, labelspacing=0.14, borderpad=0.1)

    # --- Panel c: Jan-Feb 2025 64-reach looped Sacramento Delta tidal reversals -> flood transition ---
    ax_c = axes[1, 0]
    _tufte_ax(ax_c, "c")
    rev_dir = repo_root / "bench-results/review_experiments"
    df_sac_ens = pd.read_parquet(rev_dir / "sacramento_nhd_ensemble.parquet")
    df_sac_obs = pd.read_parquet(rev_dir / "sacramento_nhd_observed.parquet")
    df_sac_ens["timestamp"] = pd.to_datetime(df_sac_ens["timestamp"], utc=True)
    df_sac_obs["timestamp"] = pd.to_datetime(df_sac_obs["timestamp"], utc=True)

    t_start = pd.Timestamp("2025-01-30T00:00:00Z")
    t_end = pd.Timestamp("2025-02-07T00:00:00Z")
    rv_obs = df_sac_obs[
        (df_sac_obs["gauge"] == "USGS-11455420") & (df_sac_obs["timestamp"].between(t_start, t_end))
    ].sort_values("timestamp")
    rv_ens = df_sac_ens[(df_sac_ens["gauge"] == "USGS-11455420") & (df_sac_ens["timestamp"].between(t_start, t_end))]
    piv_rv = rv_ens.pivot(index="timestamp", columns="run_id", values="discharge_m3_s").reindex(rv_obs["timestamp"])

    ax_c.axhline(0.0, color=C_INK, linestyle=":", linewidth=0.75, zorder=1)
    ax_c.fill_between(
        rv_obs["timestamp"],
        piv_rv.min(axis=1).to_numpy() / 1e3,
        piv_rv.max(axis=1).to_numpy() / 1e3,
        color=C_BLUE,
        alpha=0.24,
        linewidth=0,
        label="4-run range (0.8–1.4× n)",
    )
    ax_c.plot(
        rv_obs["timestamp"],
        rv_obs["obs_q_m3_s"].to_numpy() / 1e3,
        color=C_INK,
        linewidth=1.15,
        label="Rio Vista index-vel. Q (stage-forced port)",
    )
    ax_c.plot(
        rv_obs["timestamp"],
        piv_rv["n_x1.00"].to_numpy() / 1e3,
        color=C_BLUE,
        linewidth=1.45,
        label="Prior n = 0.028 (8-d view; 16-d NSE 0.849)",
    )
    ax_c.text(
        pd.Timestamp("2025-02-02T22:00:00Z"),
        -3.75,
        "Semidiurnal reversal ($Q < 0$)",
        fontsize=6.8,
        color=C_INK,
        va="bottom",
        ha="left",
    )
    ax_c.set_ylabel("Discharge $Q$ ($10^3$ m³/s)")
    ax_c.set_xlabel("UTC date (Jan–Feb 2025, 53-reach N. Sac. Delta)")
    ax_c.set_xticks(pd.to_datetime(["2025-01-30", "2025-02-01", "2025-02-03", "2025-02-05", "2025-02-07"]))
    ax_c.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax_c.set_ylim(-4.15, 6.45)
    ax_c.legend(loc="upper left", frameon=False, fontsize=5.9, handlelength=1.35, labelspacing=0.14, borderpad=0.1)

    # --- Panel d: Convective-momentum setup vs 1D Local-Inertia across coastal pass contraction ---
    ax_d = axes[1, 1]
    _tufte_ax(ax_d, "d")
    local_res = json.loads((rev_dir / "local_review_results.json").read_text(encoding="utf-8"))
    dp = local_res["convective_ablation"]["delta_pass_contraction"]
    x_km = np.asarray(dp["profile_x_km"], dtype=np.float64)
    eta_gvf = np.asarray(dp["profile_eta_gvf_m"], dtype=np.float64)
    eta_sv = np.asarray(dp["profile_eta_sv_m"], dtype=np.float64)
    eta_li = np.asarray(dp["profile_eta_li_m"], dtype=np.float64)

    ax_d.axvspan(10.0, 25.0, color="#EFECE6", alpha=0.85, zorder=0)
    ax_d.plot(
        x_km,
        eta_li,
        color=C_OCHRE,
        linestyle="--",
        linewidth=1.55,
        zorder=3,
        label="Convective flux omitted (−32.7 cm)",
    )
    ax_d.plot(
        x_km,
        eta_sv,
        color=C_BLUE,
        linewidth=1.65,
        zorder=4,
        label="venant Saint-Venant (0.85 mm vs RK45)",
    )
    ax_d.scatter(
        x_km[::11],
        eta_gvf[::11],
        s=14,
        facecolors="none",
        edgecolors=C_INK,
        linewidths=0.95,
        zorder=5,
        label="RK45 non-prismatic GVF ref.",
    )
    # Direct gap callout at x = 7.8 km (well clear of y-axis spine)
    idx_call = int(np.argmin(np.abs(x_km - 7.8)))
    ax_d.annotate(
        "",
        xy=(x_km[idx_call], eta_sv[idx_call]),
        xytext=(x_km[idx_call], eta_li[idx_call]),
        arrowprops={"arrowstyle": "<->", "color": C_OCHRE, "lw": 0.9, "shrinkA": 0, "shrinkB": 0},
    )
    ax_d.text(
        x_km[idx_call] - 0.1,
        eta_li[idx_call] - 0.08,
        "32.7 cm\nvelocity-head deficit",
        fontsize=6.3,
        color=C_OCHRE,
        ha="center",
        va="top",
    )
    ax_d.text(
        17.5, 0.30, "$B_0: 850 \\rightarrow 380$ m\ncontraction", fontsize=6.7, color=C_INK, ha="center", va="bottom"
    )
    ax_d.set_xlim(0.0, 40.0)
    ax_d.set_ylim(0.18, 3.55)
    ax_d.set_xlabel("Distance along 40-km synthetic pass $x$ (km)")
    ax_d.set_ylabel("Water-surface elevation $\\eta$ (m)")
    ax_d.legend(loc="upper right", frameon=False, fontsize=5.9, handlelength=1.35, labelspacing=0.14, borderpad=0.1)

    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = out_dir / "fig_observed_rivers.pdf"
    png_path = out_dir / "fig_observed_rivers.png"
    fig.savefig(pdf_path)
    fig.savefig(png_path, dpi=300)
    plt.close(fig)

    if artifact_dir is not None and artifact_dir.exists():
        shutil.copy2(png_path, artifact_dir / "fig_observed_rivers.png")


def main() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    out_dir = repo_root / "paper/arxiv"
    render_observed_rivers(repo_root, out_dir, artifact_dir=None)


if __name__ == "__main__":
    main()
