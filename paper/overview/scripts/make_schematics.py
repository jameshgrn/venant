"""Generate conceptual explainer schematics and solver-comparison figure for the
human-facing venant overview manuscript (paper/overview/).

House style:
- Helvetica across all figure text and custom Helvetica mathtext.
- Bold restricted exclusively to panel letters (a, b, c).
- Crisp hairline geometry, restrained editorial palette, no rounded pill cards
  or prose headline banners on canvas.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.patches import Polygon, Rectangle

OUT_DIR = Path(__file__).resolve().parent.parent

# Restrained editorial palette unified with fig_observed_rivers.pdf
BLUE = "#1f6fa8"
BLUE_MED = "#5a93be"
BLUE_LIGHT = "#d6e6f2"
BLUE_PALE = "#eef5fa"
OCHRE = "#b84c0e"
OCHRE_LIGHT = "#f8e8de"
TEAL = "#137a63"
TEAL_LIGHT = "#d8ede6"
PURPLE = "#3b2c85"
PURPLE_LIGHT = "#eceaf6"
SAND = "#eee8dc"
BED_BROWN = "#9c8a74"
BED_DARK = "#5b4d3c"
BED_FILL = "#e6dfd2"
DARK = "#1a1a1a"
MID = "#4f4f4f"
RULE_GRAY = "#cccccc"
PALE_GRAY = "#f5f5f5"

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Helvetica Neue", "Arial", "DejaVu Sans"],
        "font.size": 8.0,
        "axes.labelsize": 8.4,
        "xtick.labelsize": 7.6,
        "ytick.labelsize": 7.6,
        "legend.fontsize": 7.4,
        "axes.linewidth": 0.75,
        "lines.linewidth": 1.35,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "mathtext.fontset": "custom",
        "mathtext.rm": "Helvetica",
        "mathtext.it": "Helvetica:italic",
        "mathtext.bf": "Helvetica:bold",
        "mathtext.sf": "Helvetica",
        "mathtext.fallback": "stixsans",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
    }
)


def _panel_label(ax: plt.Axes, letter: str, x: float = -0.02, y: float = 1.03) -> None:
    ax.text(
        x,
        y,
        letter,
        transform=ax.transAxes,
        fontsize=10.2,
        fontweight="bold",
        va="bottom",
        ha="left",
        color=DARK,
    )


def _clean_canvas(ax: plt.Axes, xlim: tuple[float, float], ylim: tuple[float, float]) -> None:
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.axis("off")


def make_fig1_physics() -> None:
    """Figure 1: Cross-section, uniform finite-volume cell slice, and river network topology."""
    fig = plt.figure(figsize=(7.3, 2.85), dpi=300)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.06, 1.22, 1.04], wspace=0.16)

    # --- Panel a: Trapezoidal active channel + off-channel storage ---
    ax = fig.add_subplot(gs[0, 0])
    _clean_canvas(ax, (-0.2, 10.6), (-0.35, 6.2))
    _panel_label(ax, "a", x=0.0, y=1.01)

    gx = [0.0, 0.0, 0.4, 2.15, 2.8, 7.2, 7.85, 9.6, 10.0, 10.0]
    gy = [0.1, 5.0, 4.50, 3.25, 1.15, 1.15, 3.25, 4.50, 5.0, 0.1]
    ax.add_patch(Polygon(list(zip(gx, gy)), closed=True, facecolor=BED_FILL, edgecolor="none", zorder=1))

    eta_y = 4.25
    bank_m = 0.65 / 2.10
    x_lb_eta = 2.15 - bank_m * (eta_y - 3.25)
    x_rb_eta = 7.85 + bank_m * (eta_y - 3.25)
    terr_m = 1.75 / 1.25
    x_lt_eta = 2.15 - terr_m * (eta_y - 3.25)
    x_rt_eta = 7.85 + terr_m * (eta_y - 3.25)

    ax.add_patch(
        Polygon([(x_lt_eta, eta_y), (x_lb_eta, eta_y), (2.15, 3.25)], closed=True, facecolor=TEAL_LIGHT, edgecolor="none", zorder=2)
    )
    ax.add_patch(
        Polygon([(x_rb_eta, eta_y), (x_rt_eta, eta_y), (7.85, 3.25)], closed=True, facecolor=TEAL_LIGHT, edgecolor="none", zorder=2)
    )
    ax.add_patch(
        Polygon([(x_lb_eta, eta_y), (x_rb_eta, eta_y), (7.2, 1.15), (2.8, 1.15)], closed=True, facecolor=BLUE_LIGHT, edgecolor="none", zorder=2)
    )

    ax.plot([2.15, x_lb_eta], [3.25, eta_y], ls="--", lw=0.85, color=TEAL, zorder=4)
    ax.plot([7.85, x_rb_eta], [3.25, eta_y], ls="--", lw=0.85, color=TEAL, zorder=4)
    ax.plot(gx[1:-1], gy[1:-1], color=BED_BROWN, lw=1.2, zorder=5)
    ax.plot([x_lt_eta, x_rt_eta], [eta_y, eta_y], color=BLUE, lw=1.45, zorder=6)

    # Storage depth Hs on right
    ax.plot([2.15, 8.80], [3.25, 3.25], ls=":", lw=0.7, color=MID, zorder=4)
    ax.plot([7.2, 8.80], [1.15, 1.15], ls=":", lw=0.65, color=MID, zorder=4)
    ax.annotate("", xy=(8.60, 3.25), xytext=(8.60, 1.15), arrowprops=dict(arrowstyle="<->", color=MID, lw=0.75, shrinkA=0, shrinkB=0), zorder=7)
    ax.text(8.85, 2.20, r"$H_s$", fontsize=7.6, va="center", ha="left", color=MID)

    # Depth H on left interior
    ax.annotate("", xy=(3.22, eta_y), xytext=(3.22, 1.15), arrowprops=dict(arrowstyle="<->", color=DARK, lw=0.75, shrinkA=0, shrinkB=0), zorder=7)
    ax.text(3.45, 3.65, r"$H$", fontsize=7.8, va="center", ha="left", color=DARK)

    # Active channel label (regular weight, crisp editorial tone)
    ax.text(5.55, 2.28, "Active\nchannel\n" + r"$A_{\mathrm{conv}}$", fontsize=7.3, color=DARK, ha="center", va="center", zorder=7)

    # True-proportion 1 : m slope triangle next to left bank
    y_top_g, y_bot_g = 2.65, 1.65
    x_top_g = 2.15 + bank_m * (3.25 - y_top_g)
    x_bot_g = 2.15 + bank_m * (3.25 - y_bot_g)
    dx_g = x_bot_g - x_top_g
    x_r_g = x_top_g - 0.26
    ax.plot([x_r_g, x_r_g - dx_g], [y_top_g, y_top_g], color=DARK, lw=0.65, zorder=6)
    ax.plot([x_r_g - dx_g, x_r_g - dx_g], [y_bot_g, y_top_g], color=DARK, lw=0.65, zorder=6)
    ax.plot([x_r_g - dx_g, x_r_g], [y_bot_g, y_top_g], color=DARK, lw=0.55, ls=":", zorder=6)
    ax.text(x_r_g - dx_g - 0.12, 0.5 * (y_top_g + y_bot_g), "1", fontsize=7.0, color=DARK, ha="right", va="center")
    ax.text(x_r_g - 0.5 * dx_g, y_top_g + 0.10, r"$m$", fontsize=7.3, color=DARK, ha="center", va="bottom")

    # Bottom width B0
    ax.annotate("", xy=(7.2, 0.65), xytext=(2.8, 0.65), arrowprops=dict(arrowstyle="<->", color=DARK, lw=0.75, shrinkA=0, shrinkB=0), zorder=7)
    ax.text(5.0, 0.50, r"$B_0$", fontsize=7.6, va="top", ha="center", color=DARK)

    # Surface, off-channel storage, and bed callouts
    ax.text(5.15, eta_y + 0.28, r"Water surface $\eta$", fontsize=7.5, color=BLUE, ha="center", va="bottom")
    ax.annotate(
        "Off-channel\nstorage",
        xy=(1.50, 3.85),
        xytext=(0.05, 5.55),
        fontsize=7.2,
        color=TEAL,
        ha="left",
        va="center",
        arrowprops=dict(arrowstyle="->", color=TEAL, lw=0.75, connectionstyle="arc3,rad=0.12"),
    )
    ax.annotate(
        r"Bed $z_b$",
        xy=(6.95, 1.15),
        xytext=(7.80, 0.42),
        fontsize=7.2,
        color=DARK,
        ha="left",
        va="center",
        arrowprops=dict(arrowstyle="->", color=DARK, lw=0.7),
    )

    # --- Panel b: Uniform longitudinal finite-volume slice ---
    ax = fig.add_subplot(gs[0, 1])
    _clean_canvas(ax, (-0.1, 10.6), (-0.35, 6.2))
    _panel_label(ax, "b", x=0.0, y=1.01)

    c_edges = [0.25, 3.10, 7.50, 10.35]
    z_beds = [2.15, 1.48, 1.08]
    etas = [4.60, 4.25, 3.72]

    for k in range(3):
        x0, x1 = c_edges[k], c_edges[k + 1]
        zb, et = z_beds[k], etas[k]
        ax.add_patch(Rectangle((x0, 0.42), x1 - x0, zb - 0.42, facecolor=BED_FILL, edgecolor="none", zorder=1))
        ax.plot([x0, x1], [zb, zb], color=BED_BROWN, lw=0.95, zorder=3)
        ax.plot([x0, x1], [0.42, 0.42], color=BED_BROWN, lw=0.7, zorder=3)
        fill_c = BLUE_LIGHT if k == 1 else BLUE_PALE
        ax.add_patch(Rectangle((x0, zb), x1 - x0, et - zb, facecolor=fill_c, edgecolor="none", zorder=2))
        ax.plot([x0, x1], [et, et], color=BLUE, lw=1.45, zorder=4)

    for xe in c_edges[1:-1]:
        ax.plot([xe, xe], [0.42, 4.95], ls="--", lw=0.75, color=MID, zorder=3)

    for x_end, y_top_e in [(0.25, etas[0]), (10.35, etas[2])]:
        ys = np.linspace(0.42, y_top_e, 25)
        xs = x_end + 0.07 * np.sin(np.linspace(0, 6 * np.pi, 25))
        ax.plot(xs, ys, color=RULE_GRAY, lw=0.75, zorder=5)

    ax.text(1.68, 0.68, r"Cell $i-1$", fontsize=7.2, ha="center", color=MID)
    ax.text(5.30, 0.68, r"Cell $i$", fontsize=7.4, ha="center", color=DARK)
    ax.text(8.92, 0.68, r"Cell $i+1$", fontsize=7.2, ha="center", color=MID)
    ax.text(8.92, 1.22, r"$z_b$", fontsize=7.2, ha="center", color=BED_DARK)

    ax.annotate("", xy=(7.50, 0.16), xytext=(3.10, 0.16), arrowprops=dict(arrowstyle="<->", color=DARK, lw=0.75, shrinkA=0, shrinkB=0))
    ax.text(5.30, -0.02, r"Cell length $\Delta x$", fontsize=7.3, ha="center", va="top", color=DARK)

    ax.annotate("", xy=(3.75, 3.60), xytext=(2.45, 3.60), arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.25), zorder=6)
    ax.text(3.10, 5.05, r"$F_{i-1/2}$", fontsize=7.4, ha="center", va="bottom", color=BLUE)

    ax.annotate("", xy=(8.15, 3.22), xytext=(6.85, 3.22), arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.25), zorder=6)
    ax.text(7.50, 5.05, r"$F_{i+1/2}$", fontsize=7.4, ha="center", va="bottom", color=BLUE)

    ax.text(5.30, 5.65, r"$F = (Q,\; Q^2/A_{\mathrm{conv}} + P(H))$", fontsize=7.3, ha="center", va="center", color=DARK)

    ax.annotate("", xy=(6.55, 2.78), xytext=(4.05, 2.78), arrowprops=dict(arrowstyle="->", color=DARK, lw=1.05), zorder=6)
    ax.text(5.30, 2.94, r"Gravity ($S_0$)", fontsize=7.2, ha="center", color=DARK)

    ax.annotate("", xy=(4.05, 1.92), xytext=(6.55, 1.92), arrowprops=dict(arrowstyle="->", color=BED_DARK, lw=1.05), zorder=6)
    ax.text(5.30, 2.08, r"Bed drag ($n$)", fontsize=7.2, ha="center", color=BED_DARK)

    ax.annotate(
        "Bed step",
        xy=(3.10, 1.82),
        xytext=(0.55, 2.72),
        fontsize=7.1,
        color=MID,
        ha="left",
        va="center",
        arrowprops=dict(arrowstyle="->", color=MID, lw=0.7, connectionstyle="arc3,rad=0.14"),
    )

    # --- Panel c: Branched & looped river network ---
    ax = fig.add_subplot(gs[0, 2])
    _clean_canvas(ax, (-0.3, 10.6), (-0.35, 6.2))
    _panel_label(ax, "c", x=0.0, y=1.01)

    t1_x, t1_y = [0.6, 2.0, 3.4], [5.05, 4.35, 3.55]
    t2_x, t2_y = [0.6, 2.0, 3.4], [2.35, 2.85, 3.55]
    m_x, m_y = [3.4, 4.6, 5.7], [3.55, 3.45, 3.35]
    u_x, u_y = [5.7, 7.25, 8.85], [3.35, 4.45, 3.30]
    l_x, l_y = [5.7, 7.25, 8.85], [3.35, 2.15, 3.30]
    s_x, s_y = [7.25, 7.65], [2.15, 0.85]
    o_x, o_y = [8.85, 10.10], [3.30, 3.30]

    for xs, ys, lw in [
        (t1_x, t1_y, 1.85),
        (t2_x, t2_y, 2.15),
        (m_x, m_y, 2.75),
        (u_x, u_y, 1.85),
        (l_x, l_y, 2.0),
        (s_x, s_y, 1.45),
        (o_x, o_y, 2.95),
    ]:
        ax.plot(xs, ys, color=BLUE, lw=lw, solid_capstyle="round", zorder=2)

    for jx, jy in [(3.4, 3.55), (5.7, 3.35), (8.85, 3.30), (7.25, 2.15)]:
        ax.scatter([jx], [jy], s=38, facecolor="white", edgecolor=DARK, linewidth=1.15, zorder=5)

    ax.scatter([0.6, 0.6], [5.05, 2.35], s=28, marker=">", color=TEAL, zorder=5)
    ax.scatter([10.10], [3.30], s=34, marker="s", facecolor=BLUE_LIGHT, edgecolor=BLUE, lw=1.0, zorder=5)
    ax.plot([7.40, 7.90], [0.85, 0.85], color=DARK, lw=1.6, zorder=5)

    ax.annotate("", xy=(2.50, 4.48), xytext=(1.50, 4.98), arrowprops=dict(arrowstyle="->", color=TEAL, lw=0.9), zorder=6)
    ax.annotate("", xy=(2.50, 2.68), xytext=(1.45, 2.28), arrowprops=dict(arrowstyle="->", color=TEAL, lw=0.9), zorder=6)
    ax.annotate("", xy=(5.10, 3.82), xytext=(3.95, 3.92), arrowprops=dict(arrowstyle="->", color=DARK, lw=0.9), zorder=6)
    ax.annotate("", xy=(10.25, 2.78), xytext=(8.85, 2.78), arrowprops=dict(arrowstyle="<->", color=BLUE, lw=0.95), zorder=6)
    ax.text(9.60, 2.48, r"Tide ($Q \lessgtr 0$)", fontsize=7.1, color=DARK, ha="center", va="top")

    ax.text(0.15, 5.45, "Inflow $Q(t)$", fontsize=7.3, color=TEAL, ha="left", va="bottom")
    ax.text(0.15, 1.92, "Inflow $Q(t)$", fontsize=7.3, color=TEAL, ha="left", va="top")
    ax.text(7.65, 0.56, "Dead-end\nwall", fontsize=7.1, color=DARK, ha="center", va="top")
    ax.text(10.15, 3.78, "Stage\nport", fontsize=7.1, color=DARK, ha="right", va="bottom")
    ax.text(7.25, 4.78, "Looped\nsloughs", fontsize=7.2, color=MID, ha="center", va="bottom")

    ax.annotate(
        "3-way junction\n" + r"common $\eta_J$" + "\ninflow = outflow",
        xy=(3.50, 3.30),
        xytext=(3.15, 0.68),
        fontsize=7.1,
        color=DARK,
        ha="center",
        va="center",
        arrowprops=dict(arrowstyle="->", color=DARK, lw=0.75, connectionstyle="arc3,rad=0.14"),
    )

    fig.savefig(OUT_DIR / "fig_schematic_physics.pdf", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(OUT_DIR / "fig_schematic_physics.png", dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def make_fig2_gpu() -> None:
    """Figure 3: Editorial architectural schematic of GPU packing, step batching, and Kahan compensation."""
    fig = plt.figure(figsize=(7.4, 3.05), dpi=300)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.08, 1.12, 1.12], wspace=0.26)

    # --- Panel a: Single-run occupancy vs 256 packed runs ---
    ax = fig.add_subplot(gs[0, 0])
    _clean_canvas(ax, (-0.1, 10.3), (-0.15, 6.55))
    _panel_label(ax, "a", x=0.0, y=1.01)

    ax.text(0.0, 6.18, "1 run (520 cells)", fontsize=7.5, color=DARK, va="bottom")
    ax.text(10.0, 6.18, "258 ms/run", fontsize=7.2, color=MID, va="bottom", ha="right")

    cols, rows = 12, 3
    tile_w, tile_h = 0.72, 0.42
    x_start, y_top = 0.0, 5.48
    for r in range(rows):
        for c in range(cols):
            active = r == 0 and c == 0
            fc = BLUE if active else PALE_GRAY
            ec = BLUE if active else RULE_GRAY
            ax.add_patch(
                Rectangle(
                    (x_start + c * (tile_w + 0.12), y_top - r * (tile_h + 0.12)),
                    tile_w,
                    tile_h,
                    facecolor=fc,
                    edgecolor=ec,
                    lw=0.5,
                )
            )
    ax.text(5.0, 4.10, "<4% active SMs", fontsize=7.1, color=MID, ha="center", va="top")

    ax.annotate("", xy=(3.15, 3.02), xytext=(3.15, 3.68), arrowprops=dict(arrowstyle="->", color=DARK, lw=0.9))
    ax.text(3.50, 3.35, "Concatenate\n256 copies", fontsize=7.1, color=DARK, va="center", ha="left")

    ax.text(0.0, 2.52, "256 packed runs", fontsize=7.5, color=DARK, va="bottom")
    ax.text(10.0, 2.52, "2.07 ms/run", fontsize=7.3, color=BLUE, va="bottom", ha="right")

    y_bot = 1.85
    for r in range(rows):
        for c in range(cols):
            ax.add_patch(
                Rectangle(
                    (x_start + c * (tile_w + 0.12), y_bot - r * (tile_h + 0.12)),
                    tile_w,
                    tile_h,
                    facecolor=BLUE,
                    edgecolor="white",
                    lw=0.45,
                    alpha=0.86,
                )
            )
    ax.text(5.0, 0.46, "133,120 cells (SMs saturated)", fontsize=7.1, color=MID, ha="center", va="top")

    # --- Panel b: Architectural timing bars & warp register sharing ---
    ax = fig.add_subplot(gs[0, 1])
    _clean_canvas(ax, (-0.1, 10.3), (-0.15, 6.55))
    _panel_label(ax, "b", x=0.0, y=1.01)

    ax.text(0.0, 6.18, "Per-step CPU sync", fontsize=7.5, color=DARK, va="bottom")
    step_w, wait_w = 1.25, 1.95
    tx = 0.0
    for k in range(3):
        ax.add_patch(Rectangle((tx, 5.36), step_w, 0.56, facecolor=BLUE_LIGHT, edgecolor=BLUE, lw=0.65))
        ax.text(tx + 0.5 * step_w, 5.64, f"s{k+1}", fontsize=7.1, ha="center", va="center", color=DARK)
        tx += step_w
        ax.add_patch(Rectangle((tx, 5.36), wait_w, 0.56, facecolor=OCHRE_LIGHT, edgecolor=OCHRE, lw=0.6))
        ax.text(tx + 0.5 * wait_w, 5.64, "wait", fontsize=7.1, ha="center", va="center", color=OCHRE)
        tx += wait_w

    ax.text(0.0, 4.48, "On-GPU batch (64–512 steps)", fontsize=7.5, color=DARK, va="bottom")
    for k in range(3):
        bx = k * step_w
        ax.add_patch(Rectangle((bx, 3.68), step_w, 0.56, facecolor=BLUE_LIGHT, edgecolor=BLUE, lw=0.65))
        ax.text(bx + 0.5 * step_w, 3.96, f"s{k+1}", fontsize=7.1, ha="center", va="center", color=DARK)
    # Crisp thin bracket framing the single submission
    b_end = 3 * step_w
    ax.plot([0.0, 0.0, b_end, b_end], [3.58, 3.50, 3.50, 3.58], color=TEAL, lw=0.85)
    ax.text(b_end + 0.25, 3.96, "1 submission", fontsize=7.0, color=TEAL, va="center", ha="left")

    ax.annotate("", xy=(9.6, 3.16), xytext=(0.0, 3.16), arrowprops=dict(arrowstyle="->", color=MID, lw=0.7))
    ax.text(9.6, 3.04, "Wall time", fontsize=7.0, color=MID, ha="right", va="top")

    ax.plot([0.0, 10.0], [2.56, 2.56], color=RULE_GRAY, lw=0.55)

    ax.text(0.0, 2.12, "Warp flux sharing (32 lanes)", fontsize=7.5, color=DARK, va="bottom")
    lane_x = [0.05, 2.60, 5.15, 7.70]
    lane_labels = [
        "Lane 0\n(halo)",
        "Lane 1\n" + r"cell $i$",
        "Lane 2\n" + r"cell $i\!+\!1$",
        "Lane 3\n" + r"cell $i\!+\!2$",
    ]
    for idx, (lx, lbl) in enumerate(zip(lane_x, lane_labels)):
        fc = SAND if idx == 0 else "white"
        ec = BED_BROWN if idx == 0 else BLUE
        ax.add_patch(Rectangle((lx, 0.46), 2.10, 1.02, facecolor=fc, edgecolor=ec, lw=0.7))
        ax.text(lx + 1.05, 0.97, lbl, fontsize=6.9, ha="center", va="center", color=DARK)

    for idx in range(3):
        x_from = lane_x[idx] + 1.82
        x_to = lane_x[idx + 1] + 0.28
        ax.annotate(
            "",
            xy=(x_to, 1.54),
            xytext=(x_from, 1.54),
            arrowprops=dict(arrowstyle="->", color=BLUE, lw=0.9, connectionstyle="arc3,rad=-0.42"),
        )
        ax.text(0.5 * (x_from + x_to), 1.74, r"$F$", fontsize=7.2, color=BLUE, ha="center", va="bottom")

    # --- Panel c: Crisp register-level Kahan compensation diagram ---
    ax = fig.add_subplot(gs[0, 2])
    _clean_canvas(ax, (-0.1, 10.6), (-0.15, 6.55))
    _panel_label(ax, "c", x=0.0, y=1.01)

    ax.text(0.0, 6.18, "Standard 32-bit (FP32)", fontsize=7.5, color=DARK, va="bottom")
    ax.add_patch(Rectangle((0.0, 5.02), 4.9, 0.90, facecolor=BLUE_PALE, edgecolor=BLUE, lw=0.7))
    ax.text(2.45, 5.47, "Area $A$\n" + r"($\approx 10^4\ \mathrm{m}^2$)", fontsize=7.1, ha="center", va="center", color=DARK)
    ax.text(5.40, 5.47, "+", fontsize=8.6, ha="center", va="center", color=DARK)
    ax.add_patch(Rectangle((5.90, 5.02), 2.15, 0.90, facecolor="white", edgecolor=BLUE, lw=0.7))
    ax.text(6.98, 5.47, "Step\n" + r"$\Delta A$", fontsize=7.1, ha="center", va="center", color=DARK)

    ax.annotate("", xy=(8.65, 4.30), xytext=(7.60, 4.98), arrowprops=dict(arrowstyle="->", color=OCHRE, lw=0.9, ls="--"))
    ax.text(8.75, 4.22, "Low bits\ndropped", fontsize=7.0, color=OCHRE, ha="center", va="top")
    ax.text(0.0, 4.56, r"200k-step drift: $1.2 \times 10^{-4}$", fontsize=7.1, color=OCHRE, va="top")

    ax.plot([0.0, 10.3], [3.50, 3.50], color=RULE_GRAY, lw=0.55)

    ax.text(0.0, 3.06, "FP32 + Kahan compensation", fontsize=7.5, color=DARK, va="bottom")
    ax.add_patch(Rectangle((0.0, 2.08), 3.7, 0.78, facecolor=BLUE_PALE, edgecolor=BLUE, lw=0.7))
    ax.text(1.85, 2.47, "Area $A$\n(32-bit)", fontsize=7.0, ha="center", va="center", color=DARK)
    ax.text(4.12, 2.47, "+", fontsize=8.4, ha="center", va="center", color=DARK)
    ax.add_patch(Rectangle((4.55, 2.08), 1.80, 0.78, facecolor="white", edgecolor=BLUE, lw=0.7))
    ax.text(5.45, 2.47, r"$\Delta A$", fontsize=7.4, ha="center", va="center", color=DARK)

    ax.add_patch(Rectangle((5.35, 0.64), 4.85, 0.78, facecolor=TEAL_LIGHT, edgecolor=TEAL, lw=0.75))
    ax.text(7.78, 1.03, "Compensation\nterm (32-bit)", fontsize=6.9, ha="center", va="center", color=DARK)

    ax.annotate(
        "",
        xy=(7.78, 1.46),
        xytext=(6.45, 2.44),
        arrowprops=dict(arrowstyle="->", color=OCHRE, lw=0.9, connectionstyle="arc3,rad=-0.26"),
    )
    ax.text(7.95, 2.47, "Saved\nlow bits", fontsize=6.9, color=OCHRE, ha="left", va="center")

    ax.annotate(
        "",
        xy=(4.95, 2.02),
        xytext=(5.30, 1.03),
        arrowprops=dict(arrowstyle="->", color=TEAL, lw=0.95, connectionstyle="arc3,rad=-0.30"),
    )
    ax.text(4.55, 1.25, "Added to\nnext step", fontsize=6.9, color=TEAL, ha="right", va="center")

    ax.text(0.0, 0.34, r"200k-step drift: $5.1 \times 10^{-12}$", fontsize=7.1, color=TEAL, va="top")

    fig.savefig(OUT_DIR / "fig_schematic_gpu.pdf", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(OUT_DIR / "fig_schematic_gpu.png", dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def make_fig3_landscape() -> None:
    """Figure 4: Discretization architectures and 64-member reversing Y-junction comparison."""
    fig = plt.figure(figsize=(7.3, 2.95), dpi=300)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.10, 1.0], wspace=0.34)

    # --- Panel a: Same river corridor discretized by 3 architectures ---
    ax = fig.add_subplot(gs[0, 0])
    _clean_canvas(ax, (-0.1, 10.5), (-0.15, 6.4))
    _panel_label(ax, "a", x=-0.01, y=1.02)

    corridor_x0 = 0.0

    # Row 1: Implicit 1D CPU (SPRNT)
    y1 = 5.10
    ax.text(0.0, y1 + 0.74, "Implicit 1D CPU (SPRNT)", fontsize=7.5, color=DARK)
    for k in range(5):
        ax.add_patch(Rectangle((corridor_x0 + k * 0.88, y1), 0.82, 0.46, facecolor=PURPLE_LIGHT, edgecolor=PURPLE, lw=0.65))
    ax.text(4.70, y1 + 0.23, r"1D chain, global solve / $\Delta t$", fontsize=7.1, color=MID, va="center", ha="left")

    # Row 2: Explicit 2D GPU raster (LISFLOOD-FP)
    y2 = 2.78
    ax.text(0.0, y2 + 1.02, "Explicit 2D GPU raster (LISFLOOD-FP)", fontsize=7.5, color=DARK)
    for r in range(4):
        for c in range(10):
            in_ch = r in (1, 2)
            fc = BLUE_LIGHT if in_ch else SAND
            ec = BLUE_MED if in_ch else BED_BROWN
            ax.add_patch(Rectangle((corridor_x0 + c * 0.44, y2 + r * 0.22), 0.42, 0.20, facecolor=fc, edgecolor=ec, lw=0.45))
    ax.text(4.70, y2 + 0.62, r"2D grid (4–10$\times$ across width)", fontsize=7.1, color=DARK, va="center", ha="left")
    ax.text(4.70, y2 + 0.24, "Resolves 2D floodplain flow", fontsize=7.0, color=MID, va="center", ha="left")

    # Row 3: Explicit 1D GPU packed (venant)
    y3 = 0.15
    ax.text(0.0, y3 + 1.40, "Explicit 1D GPU packed (venant)", fontsize=7.5, color=DARK)
    blue_shades = [BLUE_MED, BLUE_LIGHT, BLUE]
    row_labels = ["Run 3", "Run 2", "Run 1"]
    for m in range(3):
        ry = y3 + m * 0.42
        ax.text(0.0, ry + 0.13, row_labels[m], fontsize=6.9, color=MID, va="center", ha="left")
        for k in range(4):
            ax.add_patch(
                Rectangle(
                    (1.20 + k * 0.80, ry),
                    0.74,
                    0.26,
                    facecolor=blue_shades[m],
                    edgecolor=BLUE,
                    lw=0.5,
                )
            )
    ax.text(4.70, y3 + 0.86, r"Packed 1D chains ($M = 64$–$256$)", fontsize=7.1, color=DARK, va="center", ha="left")
    ax.text(4.70, y3 + 0.46, "Local stencil, full momentum", fontsize=7.0, color=MID, va="center", ha="left")

    # --- Panel b: 64-member reversing Y-junction ---
    ax = fig.add_subplot(gs[0, 1])
    _panel_label(ax, "b", x=-0.16, y=1.02)

    sprnt_dt = [1.33, 4, 10, 15, 30, 60]
    sprnt_wall = np.array([11.65, 4.08, 2.13, 1.55, 0.96, 0.74])
    sprnt_rmse = np.array([10.50, 11.52, 14.28, 16.42, 22.07, 31.31])

    ven_gpu_wall, ven_gpu_rmse = 0.320, 0.504
    ven_cpu_wall, ven_cpu_rmse = 4.654, 0.504

    ax.plot(sprnt_wall, sprnt_rmse, "-D", color=PURPLE, lw=1.35, ms=4.0, zorder=4)
    ax.scatter([ven_gpu_wall], [ven_gpu_rmse], s=44, color=BLUE, marker="o", zorder=5)
    ax.scatter([ven_cpu_wall], [ven_cpu_rmse], s=42, color=TEAL, marker="^", zorder=5)

    offsets = {
        1.33: (0, 7, "1.3 s"),
        4: (0, 7, "4 s"),
        10: (5, 7, "10 s"),
        15: (-5, -13, "15 s"),
        30: (-13, -9, "30 s"),
        60: (-12, 5, "60 s"),
    }
    for dt, w, e in zip(sprnt_dt, sprnt_wall, sprnt_rmse):
        dx, dy, txt = offsets[dt]
        ax.annotate(txt, xy=(w, e), xytext=(dx, dy), textcoords="offset points", fontsize=6.9, color=PURPLE, ha="center")

    ax.text(
        1.45,
        52.0,
        "SPRNT 1.3.7 (32 CPU proc.,\n" + r"implicit $\Delta t = 1.3$–$60$ s)",
        fontsize=7.0,
        color=PURPLE,
        ha="left",
        va="top",
    )
    ax.annotate(
        "venant L40S GPU\n(0.32 s, 0.50 mm)",
        xy=(ven_gpu_wall, ven_gpu_rmse),
        xytext=(0.24, 2.10),
        fontsize=7.0,
        color=BLUE,
        ha="left",
        va="bottom",
        arrowprops=dict(arrowstyle="->", color=BLUE, lw=0.8),
    )
    ax.annotate(
        "venant 32-proc CPU\n(4.65 s, 0.50 mm)",
        xy=(ven_cpu_wall, ven_cpu_rmse),
        xytext=(4.65, 2.10),
        fontsize=7.0,
        color=TEAL,
        ha="center",
        va="bottom",
        arrowprops=dict(arrowstyle="->", color=TEAL, lw=0.8),
    )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.20, 18.0)
    ax.set_ylim(0.25, 65.0)

    ax.set_xticks([0.3, 1, 3, 10])
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax.set_yticks([0.5, 1, 2, 5, 10, 30])
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(mticker.NullFormatter())

    ax.set_xlabel("64-run ensemble wall time (s)")
    ax.set_ylabel("Discretization RMSE vs. own ref. (mm)")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(direction="out", length=3, width=0.75)

    fig.savefig(OUT_DIR / "fig_solver_landscape.pdf", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(OUT_DIR / "fig_solver_landscape.png", dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


if __name__ == "__main__":
    make_fig1_physics()
    make_fig2_gpu()
    make_fig3_landscape()
    print(f"Wrote 3 editorial Helvetica schematics to {OUT_DIR}")
