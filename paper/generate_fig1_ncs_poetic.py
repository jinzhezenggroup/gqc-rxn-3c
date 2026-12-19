#!/usr/bin/env python3
"""
Generate a Nature / Nature Computational Science "poetic" (神韵版) Fig. 1 for GQC-Rxn-3c v1.3.

Outputs:
  - paper/nature_draft_figures/nat_fig1_ncs_poetic_v13.{pdf,png,svg}
  - paper/nature_draft_figures/nat_fig1_paradigm_and_dominance.{pdf,png}
  - Copies nat_fig1_paradigm_and_dominance.{pdf,png} and nat_fig1_ncs_poetic_v13.svg
    into ../gqc-rxn-3c-manuscript/figures/ when present.

Typography is sized for comfortable print legibility at full-page Nature Computational Science
width (~183 mm / 7.2 in) on a tightened 14.4 × 9.1 in canvas (minimum font size >= 9.0 pt).
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LightSource, LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import FancyArrowPatch, Rectangle
from mpl_toolkits.mplot3d import proj3d

ROOT = Path(__file__).resolve().parents[1]
SPEC_PATH = ROOT / "manifests" / "v13" / "gqc_rxn_3c_v13_frozen.json"
OUT_DIR = ROOT / "paper" / "nature_draft_figures"
MANUSCRIPT_FIG_DIR = ROOT.parent / "gqc-rxn-3c-manuscript" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

P = {
    "ink": "#111827",
    "text": "#1F2937",
    "muted": "#4B5563",
    "light": "#6B7280",
    "hair": "#CBD5E1",
    "hair_soft": "#E2E8F0",
    "grid": "#E5E7EB",
    "blue": "#2B5B84",
    "blue_dark": "#1E3A5F",
    "blue_mid": "#A9C4DC",
    "blue_pale": "#DCE8F2",
    "blue_wash": "#EBF2F8",
    "crimson": "#A61C1C",
    "crimson_fill": "#FEF7F7",
    "crimson_hair": "#E6CCCC",
    # Bottom data-plot semantic colors (locked across manuscript figures)
    "navy": "#1E3A5F",
    "steel": "#4A7FA7",
    "teal": "#0F766E",
    "pine": "#1B5E4A",
    "ochre": "#B87A1E",
    "terracotta": "#C45B28",
    "plum": "#6D3B7D",
    "violet": "#8A63A8",
}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "mathtext.fontset": "dejavusans",
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.95,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": "#334155",
    "ytick.color": "#334155",
    "xtick.labelsize": 9.8,
    "ytick.labelsize": 9.8,
    "axes.labelsize": 11.0,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
})


def make_silky_pes_cmap() -> LinearSegmentedColormap:
    """Softened RdBu_r matching Panel c heatmap & M-OFDFT silky blue-mist-coral surface."""
    base = plt.colormaps["RdBu_r"]
    colors = base(np.linspace(0.14, 0.86, 256))
    return LinearSegmentedColormap.from_list("silky_rdbu", colors)


def reaction_pes(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """
    Smooth physical two-basin saddle-point potential energy surface:
      - Cool deep reactant basin (R) near x ~ -1.35
      - Cool deeper product basin (P) near x ~ +1.40
      - Dramatic warm flanking ridges at y ~ +-1.45
      - Luminous central saddle pass (TS‡) near x ~ 0.0
    """
    y0 = 0.24 * np.sin(0.95 * x)
    v_rxn = (
        1.12 * np.exp(-1.20 * x**2)
        - 0.22 * np.tanh(1.35 * x)
        + 0.055 * x**4
        - 0.14 * x**2
    )
    v_trans = (0.36 + 0.16 * np.exp(-0.65 * x**2)) * (y - y0) ** 2
    ridge_back = 0.58 * np.exp(-((x + 0.12) ** 2 / 0.85 + (y - 1.48) ** 2 / 0.58))
    ridge_front = 0.44 * np.exp(-((x - 0.18) ** 2 / 0.90 + (y + 1.48) ** 2 / 0.62))
    return v_rxn + v_trans + ridge_back + ridge_front


def draw_arrow(
    ax,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    col: str = "#334155",
    lw: float = 1.35,
    ms: float = 10.5,
    rad: float = 0.0,
    style: str = "-|>,head_length=0.45,head_width=0.25",
    zorder: int = 6,
) -> None:
    """Draw a crisp vector arrow patch between two points in axes coordinates."""
    ax.add_patch(
        FancyArrowPatch(
            (x1, y1),
            (x2, y2),
            arrowstyle=style,
            mutation_scale=ms,
            color=col,
            linewidth=lw,
            connectionstyle=f"arc3,rad={rad}",
            shrinkA=0,
            shrinkB=0,
            zorder=zorder,
        )
    )


def draw_underbracket(
    ax,
    x1: float,
    x2: float,
    y: float,
    drop: float = 0.12,
    col: str = "#64748B",
    lw: float = 0.95,
) -> None:
    """Draw a clean editorial underbracket with centered stem pointing downward."""
    xm = 0.5 * (x1 + x2)
    ax.plot([x1, x1, x2, x2], [y + drop, y, y, y + drop], color=col, lw=lw, zorder=4)
    ax.plot([xm, xm], [y, y - drop * 0.72], color=col, lw=lw, zorder=4)


def draw_3d_saddle_pes(fig) -> None:
    """Render floating silky 3D saddle-point PES with contours, IRC path, and crisp 2D-projected forces."""
    # Positioned inside Zone 1 with clean headroom above the back ridge for the force annotation
    ax3d = fig.add_axes([-0.016, 0.586, 0.308, 0.304], projection="3d")
    ax3d.set_facecolor("none")
    ax3d.set_axis_off()

    gx = np.linspace(-2.05, 2.05, 165)
    gy = np.linspace(-1.72, 1.72, 140)
    X, Y = np.meshgrid(gx, gy)
    Z = reaction_pes(X, Y)

    cmap = make_silky_pes_cmap()
    ls = LightSource(azdeg=305, altdeg=46)
    z_min, z_max = float(Z.min()), float(Z.max())
    rgb = ls.shade(Z, cmap=cmap, vmin=z_min - 0.06, vmax=z_max + 0.06, vert_exag=1.18, blend_mode="soft")

    z_floor = z_min - 0.92
    ax3d.contour(X, Y, Z, levels=12, zdir="z", offset=z_floor, cmap=cmap, linewidths=0.80, alpha=0.62)

    # Rasterized high-res surface avoids Agg polygon seams and keeps vector PDF compact
    ax3d.plot_surface(
        X,
        Y,
        Z,
        facecolors=rgb,
        rstride=1,
        cstride=1,
        linewidth=0,
        edgecolor="none",
        antialiased=False,
        shade=False,
        alpha=0.96,
        rasterized=True,
    )

    # Compute minimum-energy IRC path along x in [-1.44, +1.48]
    x_irc = np.linspace(-1.44, 1.48, 160)
    y_search = np.linspace(-1.0, 1.0, 220)
    y_irc = np.empty_like(x_irc)
    z_irc = np.empty_like(x_irc)
    for k, xv in enumerate(x_irc):
        vals = reaction_pes(np.full_like(y_search, xv), y_search)
        idx = int(np.argmin(vals))
        y_irc[k] = y_search[idx]
        z_irc[k] = vals[idx]

    dz = 0.055
    ax3d.plot(x_irc, y_irc, z_irc + dz, color="white", lw=3.6, alpha=0.84, zorder=20)
    ax3d.plot(x_irc, y_irc, z_irc + dz, color=P["ink"], lw=2.1, zorder=21)

    i_r = int(np.argmin(z_irc[:45]))
    i_ts = int(np.argmax(z_irc[45:115])) + 45
    i_p = int(np.argmin(z_irc[115:])) + 115

    ax3d.view_init(elev=31, azim=-62)
    ax3d.set_xlim(-2.05, 2.05)
    ax3d.set_ylim(-1.72, 1.72)
    ax3d.set_zlim(z_floor - 0.05, z_max + 0.15)
    ax3d.set_box_aspect((1.28, 1.04, 0.72))

    # 2D overlay aligned to ax3d for crisp markers, force vectors, and legible labels
    fig.canvas.draw()
    pos3d = ax3d.get_position()
    ax_ov = fig.add_axes(pos3d, facecolor="none", zorder=30)
    ax_ov.set_xlim(0, 1)
    ax_ov.set_ylim(0, 1)
    ax_ov.axis("off")

    def to_ov(xv: float, yv: float, zv: float) -> tuple[float, float]:
        x2, y2, _ = proj3d.proj_transform(xv, yv, zv, ax3d.get_proj())
        disp = ax3d.transData.transform((x2, y2))
        fig_pt = fig.transFigure.inverted().transform(disp)
        return (fig_pt[0] - pos3d.x0) / pos3d.width, (fig_pt[1] - pos3d.y0) / pos3d.height

    r_pt = to_ov(x_irc[i_r], y_irc[i_r], z_irc[i_r] + dz)
    ts_pt = to_ov(x_irc[i_ts], y_irc[i_ts], z_irc[i_ts] + dz)
    p_pt = to_ov(x_irc[i_p], y_irc[i_p], z_irc[i_p] + dz)

    ax_ov.scatter([r_pt[0], p_pt[0]], [r_pt[1], p_pt[1]], s=40, color=P["blue_dark"], edgecolor="white", lw=1.05, zorder=35)
    ax_ov.scatter([ts_pt[0]], [ts_pt[1]], s=58, color=P["crimson"], edgecolor="white", lw=1.15, zorder=36)

    ax_ov.text(r_pt[0] - 0.036, r_pt[1] - 0.055, "R", fontsize=10.5, fontweight="bold", color=P["blue_dark"], ha="right", va="top", zorder=38)
    ax_ov.text(ts_pt[0] - 0.010, ts_pt[1] + 0.058, "TS$^\\ddagger$", fontsize=10.5, fontweight="bold", color=P["crimson"], ha="center", va="bottom", zorder=38)
    ax_ov.text(p_pt[0] + 0.036, p_pt[1] - 0.044, "P", fontsize=10.5, fontweight="bold", color=P["blue_dark"], ha="left", va="top", zorder=38)

    for idx_f, step_n in [(i_ts + 16, 15), (i_ts + 35, 14)]:
        p0 = to_ov(x_irc[idx_f], y_irc[idx_f], z_irc[idx_f] + dz)
        p1 = to_ov(x_irc[idx_f + step_n], y_irc[idx_f + step_n], z_irc[idx_f + step_n] + dz)
        dx_v, dy_v = p1[0] - p0[0], p1[1] - p0[1]
        norm = np.hypot(dx_v, dy_v)
        ox_v, oy_v = -dy_v / norm * 0.024, dx_v / norm * 0.024
        ax_ov.scatter([p0[0]], [p0[1]], s=30, color=P["crimson"], edgecolor="white", lw=0.85, zorder=36)
        draw_arrow(
            ax_ov,
            p0[0] + ox_v,
            p0[1] + oy_v,
            p1[0] + ox_v,
            p1[1] + oy_v,
            col=P["crimson"],
            lw=1.75,
            ms=10.0,
            zorder=37,
        )

    # Floats in pure white air above the right flank of the 3D saddle (zero ridge overlap)
    fx_lbl, fy_lbl = 1.15, ts_pt[1] + 0.395
    ax_ov.text(
        fx_lbl,
        fy_lbl,
        "Joint $E$ & $\\mathbf{F} = -\\nabla_{\\mathbf{R}} E$",
        fontsize=10.0,
        fontweight="bold",
        color=P["crimson"],
        ha="right",
        va="bottom",
        zorder=38,
    )
    ax_ov.text(
        fx_lbl,
        fy_lbl - 0.025,
        "Reaction $E$ + DF-CCSD(T)/CBS\nforces (150 train / 1,500 set)",
        fontsize=9.0,
        color=P["muted"],
        ha="right",
        va="top",
        linespacing=1.18,
        zorder=38,
    )
    p_ref = to_ov(x_irc[i_ts + 22], y_irc[i_ts + 22], z_irc[i_ts + 22] + dz)
    draw_arrow(
        ax_ov,
        fx_lbl - 0.34,
        fy_lbl - 0.165,
        p_ref[0] + 0.034,
        p_ref[1] + 0.052,
        col=P["crimson"],
        lw=0.95,
        ms=7.0,
        rad=0.14,
        style="->",
        zorder=37,
    )


def draw_panel_a_editorial(fig) -> None:
    """Frameless Nature editorial top strip (Panel a): 3D PES + Compression Spine + Equation Monument."""
    ax = fig.add_axes([0.018, 0.530, 0.964, 0.452], facecolor="none", zorder=5)
    ax.set_xlim(0, 18.0)
    ax.set_ylim(0, 7.8)
    ax.axis("off")

    # Panel label & main title
    ax.text(0.0, 7.76, "a", fontsize=16.5, fontweight="bold", color=P["ink"], ha="left", va="top")
    ax.text(
        0.44,
        7.68,
        "Human–AI analytical discovery and decoupling of GQC-Rxn-3c",
        fontsize=12.2,
        fontweight="bold",
        color=P["ink"],
        ha="left",
        va="top",
    )

    # =========================================================================
    # ZONE 1 CAPTION (Left, around floating 3D Saddle PES)
    # =========================================================================
    ax.text(0.14, 6.72, "Constrained energy & force supervision", fontsize=10.8, fontweight="bold", color=P["ink"], ha="left", va="center")

    # Frameless editorial left-bar note underneath 3D PES contours (wrapped cleanly for large type)
    ax.plot([0.18, 0.18], [0.22, 1.56], color=P["blue_dark"], lw=2.3, solid_capstyle="butt", zorder=6)
    ax.text(0.38, 1.38, "Human physical constraints", fontsize=10.2, fontweight="bold", color=P["ink"], ha="left", va="center")
    ax.text(0.38, 0.88, "Closed-form KS (0 NN) · exact $p/q$", fontsize=9.1, color=P["muted"], ha="left", va="center")
    ax.text(0.38, 0.40, "Stage III–V $\\Delta N_{\\mathrm{param}} \\leq 0$ · family split", fontsize=9.1, color=P["muted"], ha="left", va="center")

    # Subtle flow arrow Zone 1 -> Zone 2
    draw_arrow(ax, 4.92, 3.62, 5.40, 3.62, col="#64748B", lw=1.35, ms=9.5)

    # =========================================================================
    # ZONE 2 (Center, x = 5.50..10.65): Airy Parameter Compression Spine (20 -> 17 -> 17 -> 16*)
    # =========================================================================
    ax.text(5.55, 6.72, "Agent-executed analytical compression", fontsize=10.8, fontweight="bold", color=P["blue"], ha="left", va="center")

    px0, py0 = 6.26, 0.96
    pw, ph = 4.02, 3.74

    def py_map(val: float) -> float:
        return py0 + (val - 14.5) / (21.5 - 14.5) * ph

    ax.plot([px0, px0], [py0, py0 + ph], color="#64748B", lw=0.90, zorder=3)
    ax.plot([px0, px0 + pw], [py0, py0], color="#64748B", lw=0.90, zorder=3)
    for tick_v in (16, 18, 20):
        ty = py_map(tick_v)
        ax.plot([px0 - 0.08, px0], [ty, ty], color="#64748B", lw=0.85, zorder=3)
        ax.plot([px0, px0 + pw], [ty, ty], color=P["hair_soft"], lw=0.70, ls="--", zorder=1)
        ax.text(px0 - 0.15, ty, str(tick_v), fontsize=9.5, color=P["muted"], ha="right", va="center")
    ax.text(px0 - 0.62, py0 + ph / 2, "Fitted parameters", fontsize=10.2, color=P["text"], ha="center", va="center", rotation=90)

    s_x = [px0 + 0.40, px0 + 1.44, px0 + 2.48, px0 + 3.52]
    s_p = [20, 17, 17, 16]
    s_y = [py_map(v) for v in s_p]
    s_names = ["v1.0", "v1.1", "v1.2", "v1.3"]

    ax.fill_between(s_x[:3], [py0] * 3, s_y[:3], color=P["blue_wash"], alpha=0.65, zorder=1)
    ax.fill_between(s_x[2:], [py0] * 2, s_y[2:], color=P["crimson_fill"], alpha=0.85, zorder=1)

    ax.plot(s_x[:3], s_y[:3], color=P["blue"], lw=2.2, zorder=4)
    ax.plot(s_x[2:], s_y[2:], color=P["crimson"], lw=2.4, zorder=4)

    ax.scatter([s_x[0]], [s_y[0]], s=62, facecolor="white", edgecolor="#475569", lw=1.6, zorder=6)
    ax.scatter(s_x[1:3], s_y[1:3], s=68, facecolor=P["blue"], edgecolor="white", lw=0.9, zorder=6)
    ax.scatter([s_x[3]], [s_y[3]], s=290, facecolor=P["crimson"], edgecolor=P["ink"], marker="*", lw=0.95, zorder=7)

    for xx, nm in zip(s_x, s_names):
        ax.plot([xx, xx], [py0 - 0.08, py0], color="#64748B", lw=0.85, zorder=3)
        ax.text(
            xx,
            py0 - 0.24,
            nm,
            fontsize=9.8,
            fontweight="bold" if nm == "v1.3" else "normal",
            color=P["crimson"] if nm == "v1.3" else P["text"],
            ha="center",
            va="top",
        )

    ax.text(s_x[0] + 0.18, s_y[0] + 0.16, "20", fontsize=10.5, fontweight="bold", color=P["muted"], ha="left", va="bottom")
    ax.text(s_x[1] - 0.10, s_y[1] - 0.26, "17", fontsize=10.4, fontweight="bold", color=P["blue"], ha="center", va="top")
    ax.text(s_x[2] + 0.06, s_y[2] + 0.22, "17", fontsize=10.4, fontweight="bold", color=P["blue"], ha="center", va="bottom")
    ax.text(s_x[3] + 0.24, s_y[3] + 0.02, "16", fontsize=11.4, fontweight="bold", color=P["crimson"], ha="left", va="center")

    ax.annotate(
        "heavy-atom diffuse\n+ 1-SRB",
        xy=(0.5 * (s_x[0] + s_x[1]) + 0.06, 0.5 * (s_y[0] + s_y[1]) + 0.05),
        xytext=(s_x[1] + 0.20, py_map(19.45)),
        fontsize=9.0,
        color=P["blue"],
        ha="left",
        va="center",
        linespacing=1.15,
        arrowprops=dict(arrowstyle="->", color=P["blue"], lw=0.95),
        zorder=7,
    )
    ax.annotate(
        "$Z_{\\mathrm{eff}} \\to Z_{\\mathrm{val}}$",
        xy=(0.5 * (s_x[1] + s_x[2]), s_y[1] + 0.09),
        xytext=(0.5 * (s_x[1] + s_x[2]) + 0.02, py_map(18.28)),
        fontsize=9.4,
        color=P["blue"],
        ha="center",
        va="bottom",
        arrowprops=dict(arrowstyle="->", color=P["blue"], lw=0.95),
        zorder=7,
    )
    ax.annotate(
        "$c_{\\mathrm{os},00}{=}1,\\ E(\\mathrm{H})$",
        xy=(0.5 * (s_x[2] + s_x[3]), 0.5 * (s_y[2] + s_y[3]) - 0.08),
        xytext=(s_x[2] - 0.14, py_map(15.10)),
        fontsize=9.2,
        fontweight="bold",
        color=P["crimson"],
        ha="center",
        va="center",
        arrowprops=dict(arrowstyle="->", color=P["crimson"], lw=1.0),
        zorder=7,
    )

    draw_arrow(ax, s_x[0] + 0.14, 4.92, s_x[3] - 0.14, 4.92, col=P["blue"], lw=1.25, ms=9.0, rad=-0.13, zorder=5)
    ax.text(0.5 * (s_x[0] + s_x[3]), 5.95, "3 LLM-guided diagnostic cycles", fontsize=9.8, fontweight="bold", color=P["blue"], ha="center", va="bottom")
    ax.text(0.5 * (s_x[0] + s_x[3]), 5.46, "Implicit adjoint energy + force SCF", fontsize=9.0, color=P["muted"], ha="center", va="bottom")

    # =========================================================================
    # DECOUPLING BOUNDARY (x = 10.90)
    # =========================================================================
    dx = 10.90
    ax.plot([dx, dx], [0.28, 7.05], color="#94A3B8", lw=1.05, ls=(0, (4, 3)), zorder=2)
    ax.text(dx - 0.18, 7.20, "Discovery trajectory", fontsize=9.4, style="italic", color=P["light"], ha="right", va="center")
    ax.text(dx + 0.18, 7.20, "Standalone artifact (LLM discarded)", fontsize=9.4, style="italic", color=P["crimson"], ha="left", va="center")

    draw_arrow(ax, 10.42, 3.62, 11.38, 3.62, col=P["crimson"], lw=1.65, ms=10.8, zorder=6)
    ax.text(
        dx,
        3.94,
        "Freeze",
        fontsize=9.6,
        fontweight="bold",
        color=P["crimson"],
        ha="center",
        va="bottom",
        bbox=dict(boxstyle="square,pad=0.06", fc="white", ec="none"),
        zorder=7,
    )

    # =========================================================================
    # ZONE 3 (Right, x = 11.52..18.00): Frameless Equation + Log Parameter Ruler
    # =========================================================================
    zx, zw = 11.52, 6.48
    ax.plot([zx, zx], [0.42, 6.80], color=P["crimson"], lw=2.6, solid_capstyle="butt", zorder=4)

    ax.text(zx + 0.22, 6.58, "GQC-Rxn-3c", fontsize=12.8, fontweight="bold", color=P["crimson"], ha="left", va="center", zorder=4)
    ax.text(zx + zw, 6.58, "compact XC · 10 train elem. → 72 H–La, Hf–Rn", fontsize=8.8, color=P["muted"], ha="right", va="center", zorder=4)

    # Exact Kohn-Sham energy equation with balanced '+' spacing and non-overlapping two-line descriptors
    ey = 5.64
    ax.text(zx + 0.20, ey, "$E_{\\mathrm{Rxn\\text{-}3c}} = E_0$", fontsize=11.0, color=P["ink"], ha="left", va="center", zorder=4)

    terms = [
        (zx + 2.20, zx + 1.72, zx + 2.68, "$E_{x}^{\\mathrm{RSH}}(\\omega)$", P["blue_dark"], "0 fitted", "10% SR /\n100% LR"),
        (zx + 3.52, zx + 3.02, zx + 4.02, "$E_{\\mathrm{xc}}^{\\mathrm{mGGA}}$", P["blue"], "14 XC", "5 SR-X · 5 SS\n4 OS"),
        (zx + 4.76, zx + 4.34, zx + 5.18, "$E_{\\mathrm{D4}}(s_8)$", P["crimson"], "1 D4", "$s_8$"),
        (zx + 5.88, zx + 5.42, zx + 6.34, "$E_{\\mathrm{1\\text{-}SRB}}(s_1)$", P["crimson"], "1 SRB", "$Z_{\\mathrm{val}},\\ s_1$"),
    ]
    plus_xs = [zx + 1.54, zx + 2.85, zx + 4.18, zx + 5.30]
    for px in plus_xs:
        ax.text(px, ey, "+", fontsize=10.8, color=P["muted"], ha="center", va="center", zorder=4)

    for cx_t, bx1, bx2, eq_str, tcol, top_lbl, bot_lbl in terms:
        ax.text(cx_t, ey, eq_str, fontsize=11.0, color=tcol, ha="center", va="center", zorder=4)
        draw_underbracket(ax, bx1, bx2, ey - 0.44, drop=0.11, col=tcol, lw=0.95)
        ax.text(cx_t, ey - 0.68, top_lbl, fontsize=9.5, fontweight="bold", color=tcol, ha="center", va="top", zorder=4)
        ax.text(cx_t, ey - 1.09, bot_lbl, fontsize=8.8, color=P["muted"], ha="center", va="top", linespacing=1.15, zorder=4)

    # Whisper hairline rule separating analytical form from anti-scaling parameter ruler
    ax.plot([zx + 0.22, zx + zw], [3.76, 3.76], color=P["hair_soft"], lw=0.95, zorder=3)

    # =========================================================================
    # Log-scale parameter ruler: 16 exact rationals vs. literature-verified NN scales
    # =========================================================================
    ax.text(zx + 0.22, 3.44, "Parameter scale: analytical KS vs. neural models", fontsize=10.5, fontweight="bold", color=P["ink"], ha="left", va="center", zorder=4)

    rx0, rx1 = zx + 0.30, zx + zw - 0.12
    log_min, log_max = 0.85, 8.25

    def rx_map(n_params: float) -> float:
        return rx0 + (np.log10(n_params) - log_min) / (log_max - log_min) * (rx1 - rx0)

    yr = 1.26

    ax.add_patch(Rectangle((rx_map(7.5), yr - 0.07), rx_map(65.0) - rx_map(7.5), 0.54, facecolor=P["crimson_fill"], edgecolor="none", zorder=1))
    ax.add_patch(Rectangle((rx_map(1.5e5), yr - 0.07), rx_map(1.2e8) - rx_map(1.5e5), 0.54, facecolor="#F3F4F8", edgecolor="none", zorder=1))

    ax.plot([rx0, rx1], [yr, yr], color="#475569", lw=1.2, zorder=3)
    for exp in range(1, 9):
        tx = rx_map(10.0**exp)
        ax.plot([tx, tx], [yr - 0.15, yr], color="#475569", lw=0.95, zorder=3)
        ax.text(tx, yr - 0.25, f"$10^{{{exp}}}$", fontsize=9.2, color=P["muted"], ha="center", va="top", zorder=4)
    ax.text(0.5 * (rx0 + rx1), 0.40, "Trainable / fitted parameters (log scale)", fontsize=9.5, color=P["text"], ha="center", va="center", zorder=4)

    x_gqc = rx_map(16.0)
    x_skala = rx_map(3.3e5)
    x_aim = rx_map(2.2e6)
    x_mace = rx_map(2.8e7)

    draw_arrow(
        ax,
        x_gqc + 0.26,
        yr + 0.26,
        x_skala - 0.18,
        yr + 0.26,
        col="#64748B",
        lw=1.05,
        ms=7.8,
        style="<->,head_length=0.35,head_width=0.20",
        zorder=5,
    )
    ax.text(
        0.5 * (x_gqc + x_skala) + 0.04,
        yr + 0.40,
        "10$^4$–10$^6$× fewer",
        fontsize=9.4,
        fontweight="bold",
        color=P["muted"],
        ha="center",
        va="bottom",
        zorder=6,
    )

    ax.scatter([x_gqc], [yr], s=290, facecolor=P["crimson"], edgecolor=P["ink"], marker="*", lw=0.95, zorder=8)
    ax.text(
        x_gqc - 0.08,
        yr + 1.12,
        "GQC-Rxn-3c\n(16 rationals)",
        fontsize=9.4,
        fontweight="bold",
        color=P["crimson"],
        ha="left",
        va="center",
        linespacing=1.16,
        zorder=8,
    )
    ax.plot([x_gqc, x_gqc], [yr + 0.24, yr + 0.66], color=P["crimson"], lw=0.95, zorder=6)

    ax.plot([rx_map(1.2e7), rx_map(7.5e7)], [yr, yr], color=P["plum"], lw=3.4, alpha=0.35, solid_capstyle="round", zorder=4)

    ax.scatter([x_skala], [yr], s=86, color=P["pine"], marker="X", edgecolor="white", lw=0.85, zorder=7)
    ax.scatter([x_aim], [yr], s=76, color=P["violet"], marker="v", edgecolor="white", lw=0.85, zorder=7)
    ax.scatter([x_mace], [yr], s=86, color=P["plum"], marker="o", edgecolor="white", lw=0.85, zorder=7)

    # Staggered V-opening stems keep Skala-1.1, AIMNet2-rxn, and MACE-OMOL-0 completely separated
    ax.plot([x_skala, x_skala - 0.56], [yr + 0.16, yr + 1.16], color=P["pine"], lw=0.90, zorder=5)
    ax.text(
        x_skala - 0.60,
        yr + 1.22,
        "Skala-1.1\n(~3–4×10$^5$)",
        fontsize=9.0,
        fontweight="bold",
        color=P["pine"],
        ha="center",
        va="bottom",
        linespacing=1.12,
        zorder=7,
    )

    ax.plot([x_aim, x_aim - 0.14], [yr + 0.16, yr + 0.44], color=P["violet"], lw=0.90, zorder=5)
    ax.text(
        x_aim - 0.18,
        yr + 0.48,
        "AIMNet2-rxn\n(~2×10$^6$)",
        fontsize=8.9,
        color=P["violet"],
        ha="center",
        va="bottom",
        linespacing=1.12,
        zorder=7,
    )

    ax.plot([x_mace, x_mace + 0.24], [yr + 0.16, yr + 1.16], color=P["plum"], lw=0.90, zorder=5)
    ax.text(
        rx1 + 0.10,
        yr + 1.22,
        "MACE-OMOL-0\n(>10$^7$; 10$^8$ frames)",
        fontsize=8.9,
        fontweight="bold",
        color=P["plum"],
        ha="right",
        va="bottom",
        linespacing=1.12,
        zorder=7,
    )


def draw_bottom_half(fig) -> None:
    """Bottom half (Panels b and c) with enlarged publication-legible typography."""
    # =========================================================================
    # PANEL b: Accuracy-Throughput Pareto Frontier (45-atom E+F, RTX 5090)
    # =========================================================================
    ax_p = fig.add_axes([0.068, 0.078, 0.402, 0.378])
    ax_p.grid(axis="both", linestyle="--", linewidth=0.55, alpha=0.25, color="#94A3B8", zorder=0)
    ax_p.set_axisbelow(True)
    ax_p.tick_params(direction="out", length=4.0, width=0.9)

    ax_p.axhspan(0.0, 2.0, color="#EEF7F5", alpha=0.75, zorder=0)
    ax_p.axhline(2.0, color=P["teal"], linestyle=":", linewidth=1.15, alpha=0.80, zorder=1, label="Near-chemical accuracy ($\\leq 2.0$ kcal mol$^{-1}$)")

    ax_p.plot([0.072, 23.21, 118.71], [2.18, 1.82, 1.55], color=P["crimson"], lw=1.85, zorder=3, label="Global Pareto frontier (full-BH9)")
    ax_p.plot([0.30, 18.23, 23.21, 118.71], [3.95, 2.61, 1.82, 1.55], color="#475569", lw=1.40, ls="--", zorder=3, label="Self-consistent electronic-structure frontier")

    pts = [
        ("AIMNet2-rxn*\n(4.48, 13 ms)", 0.013, 4.48, P["violet"], "v", 76, (0.036, 3.25), "center"),
        ("MACE-OMOL-0 (2.18, 72 ms)\nRMSE tail 5.46", 0.072, 2.18, P["plum"], "o", 96, (0.28, 0.76), "center"),
        ("g-xTB\n(3.95, 0.30 s)", 0.30, 3.95, P["steel"], "^", 84, (0.26, 4.92), "center"),
        ("r$^2$SCAN-3c\n(7.62, 16.6 s;\npure mGGA)", 16.59, 7.62, P["ochre"], "D", 84, (155.0, 9.10), "center"),
        ("$\\omega$B97X-3c\n(2.61, 18.2 s)", 18.23, 2.61, P["steel"], "s", 84, (42.0, 4.55), "center"),
        ("M06-2X-D3/TZ\n(1.83, 44.5 s)", 44.46, 1.83, P["terracotta"], "h", 96, (9.5, 0.72), "center"),
        ("$\\omega$B97M-V/TZD\n(1.55, 119 s)", 118.71, 1.55, P["navy"], "P", 108, (225.0, 0.72), "center"),
        ("Skala-1.1/TZ†\n(2.56, 174 s)", 173.75, 2.56, P["pine"], "X", 104, (285.0, 5.15), "center"),
    ]
    for lbl, tx, ty, col, mk, sz, (lx, ly), ha in pts:
        ax_p.scatter([tx], [ty], s=sz, color=col, marker=mk, edgecolor="white", linewidth=0.85, zorder=5)
        ax_p.annotate(
            lbl,
            xy=(tx, ty),
            xytext=(lx, ly),
            fontsize=8.9,
            fontweight="bold" if col in (P["plum"], P["pine"], P["navy"], P["terracotta"]) else "normal",
            color=col if col != P["ochre"] else P["ink"],
            ha=ha,
            va="center",
            linespacing=1.14,
            arrowprops=dict(arrowstyle="->", color=col, lw=0.90),
            zorder=6,
        )

    ax_p.scatter([23.21], [1.82], s=250, color=P["crimson"], marker="*", edgecolor=P["ink"], linewidth=0.95, zorder=7)
    ax_p.annotate(
        "GQC-Rxn-3c (16 exact rationals)\n"
        "1.82 kcal mol$^{-1}$ · 23.2 s (GPU4PySCF 1.9.3)\n"
        "1.9× vs. M06-2X | 5.1× vs. $\\omega$B97M-V | 7.5× vs. Skala-1.1",
        xy=(23.21, 2.02),
        xytext=(1.18, 6.45),
        fontsize=8.3,
        fontweight="bold",
        color=P["crimson"],
        ha="center",
        va="center",
        linespacing=1.18,
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#FFFAFA", edgecolor="#E2BABA", linewidth=0.85),
        arrowprops=dict(arrowstyle="-|>,head_length=0.45,head_width=0.25", color=P["crimson"], lw=1.40),
        zorder=9,
    )

    ax_p.set_xscale("log")
    ax_p.set_xlim(0.0055, 1100.0)
    ax_p.set_ylim(0.0, 10.6)
    ax_p.set_xlabel("Single-RTX 5090 E+F Wall Time (s, log scale)", fontsize=10.8)
    ax_p.set_ylabel("Held-Out BH9 Barrier MAE (kcal mol$^{-1}$)", fontsize=10.8)
    ax_p.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#D8DFE8", framealpha=0.96, fontsize=9.0)

    # =========================================================================
    # PANEL c: Relative Error Heatmap (7 Benchmarks × 6 Methods)
    # =========================================================================
    ax_h = fig.add_axes([0.625, 0.078, 0.295, 0.354])

    rows = [
        "BH9 Held-Out MAE\n(1.82 kcal mol$^{-1}$)",
        "BH9 Tail RMSE\n(2.37 kcal mol$^{-1}$)",
        "GMTKN55-6 Mean\n(1.84 kcal mol$^{-1}$)",
        "CC300 Forces\n(2.52 m$E_{\\mathrm{h}}$ bohr$^{-1}$)",
        "CYCLO70_BH\n(1.61 kcal mol$^{-1}$)",
        "MOBH28 3d–5d TM\n(1.54 kcal mol$^{-1}$)",
        "MOR41 3d–5d TM\n(1.98 kcal mol$^{-1}$)",
    ]
    cols = [
        "r$^2$SCAN\n-3c",
        "$\\omega$B97X\n-3c",
        "M06-2X\n-D3/TZ",
        "MACE-\nOMOL",
        "Skala-\n1.1/TZ",
        "$\\omega$B97M-V\n/TZD",
    ]
    # Full archived precision from manifests/v13/{v13_blind_eval_final,cc300_unified_aggregation_v13,
    # statistical_audit_bootstrap_v13,review_remediation_audits_v13}.json to avoid pre-division rounding drift.
    gqc = np.array([1.8248, 2.3661, 1.8421, 2.5191, 1.613190, 1.543464, 1.977388])
    raw = np.array([
        [7.621231, 2.613583, 1.8327,   2.1816,   2.5635,   1.548020],
        [8.924168, 3.634682, 2.4909,   5.4597,   4.0423,   2.067305],
        [5.0602,   2.0109,   2.4385,   1.9583,   1.1417,   1.6988  ],
        [3.3711,   3.5489,   3.4187,   2.8785,   2.2329,   2.923   ],
        [7.904495, 4.880371, 1.6176,   2.3853,   1.596278, 1.220735],
        [2.619646, 3.049725, 2.433948, 3.185450, 1.944200, 1.653863],
        [3.825906, 3.391341, 6.359934, 4.511210, 3.176120, 1.954510],
    ])
    ratios = raw / gqc[:, None]
    # Strictly matched converged-subset pairs for Skala-1.1/TZVP on MOBH28 (n=46)
    # and MOR41 (n=35) from manifests/v13/statistical_audit_bootstrap_v13.json:
    # MOBH28: 1.9442 / 1.555128 = 1.25x; MOR41: 3.17612 / 1.738506 = 1.83x.
    ratios[5, 4] = 1.944200 / 1.555128
    ratios[6, 4] = 3.176120 / 1.738506

    norm = TwoSlopeNorm(vmin=0.55, vcenter=1.0, vmax=3.0)
    im = ax_h.imshow(np.clip(ratios, 0.55, 3.0), cmap="RdBu_r", norm=norm, aspect="auto")

    ax_h.set_xticks(np.arange(len(cols)))
    ax_h.set_xticklabels(cols, fontsize=9.1)
    ax_h.set_yticks(np.arange(len(rows)))
    ax_h.set_yticklabels(rows, fontsize=9.1)
    ax_h.set_xticks(np.arange(-0.5, len(cols), 1), minor=True)
    ax_h.set_yticks(np.arange(-0.5, len(rows), 1), minor=True)
    ax_h.grid(which="minor", color="white", linestyle="-", linewidth=1.9)
    ax_h.tick_params(which="minor", bottom=False, left=False)
    for sp in ax_h.spines.values():
        sp.set_visible(False)

    ax_h.axvline(3.5, color="#475569", lw=1.25, ls="--", zorder=6)
    ax_h.plot([-0.42, 3.42], [-0.74, -0.74], color=P["crimson"], lw=1.40, clip_on=False)
    ax_h.text(1.5, -0.86, "26/28 lower (1.05–4.90×)\n+ 2 near-equal (1.00×)", fontsize=8.0, fontweight="bold", color=P["crimson"], ha="center", va="bottom", linespacing=1.08, clip_on=False)
    ax_h.plot([3.58, 5.42], [-0.74, -0.74], color="#64748B", lw=1.15, clip_on=False)
    ax_h.text(4.5, -0.86, "5.1–7.5×\nslower", fontsize=8.3, style="italic", color="#475569", ha="center", va="bottom", linespacing=1.08, clip_on=False)

    for i in range(ratios.shape[0]):
        for j in range(ratios.shape[1]):
            val = ratios[i, j]
            fg = "white" if (val >= 2.05 or val <= 0.72) else P["ink"]
            # Honest converged-subset dagger matching Main Text Table 3 (Skala-1.1/TZ on BH9 [512/518], MOBH28 [46/56], MOR41 [35/41])
            suffix = "$^{\\dagger}$" if (j == 4 and i in (0, 1, 5, 6)) else ""
            ax_h.text(
                j,
                i,
                f"{val:.2f}×{suffix}",
                ha="center",
                va="center",
                color=fg,
                fontsize=9.5,
                fontweight="bold" if val >= 1.0 else "normal",
            )

    cax = fig.add_axes([0.930, 0.078, 0.012, 0.354])
    cb = fig.colorbar(im, cax=cax)
    cb.outline.set_linewidth(0.7)
    cb.outline.set_edgecolor("#94A3B8")
    cb.set_ticks([0.6, 1.0, 1.5, 2.0, 2.5, 3.0])
    cb.set_ticklabels(["0.6×", "1.0×", "1.5×", "2.0×", "2.5×", "≥3×"])
    cb.ax.tick_params(labelsize=9.2, length=3.0, width=0.7)
    cb.set_label("Competing / GQC-Rxn-3c Error Ratio", fontsize=9.8, color=P["text"])

    # Aligned Panel b and c headers in figure coordinates so letters sit on one crisp baseline
    fig.text(0.018, 0.502, "b", fontsize=16.5, fontweight="bold", color=P["ink"], ha="left", va="top")
    fig.text(0.042, 0.498, "Accuracy–throughput Pareto frontier (45-atom E+F, single RTX 5090)", fontsize=11.8, fontweight="bold", color=P["ink"], ha="left", va="top")
    fig.text(0.512, 0.502, "c", fontsize=16.5, fontweight="bold", color=P["ink"], ha="left", va="top")
    fig.text(0.536, 0.498, "Relative error vs. GQC-Rxn-3c (>1.0× favours GQC)", fontsize=11.8, fontweight="bold", color=P["ink"], ha="left", va="top")


def main() -> None:
    _ = json.loads(SPEC_PATH.read_text(encoding="utf-8"))
    fig = plt.figure(figsize=(14.4, 9.1), facecolor="white")

    draw_panel_a_editorial(fig)
    draw_3d_saddle_pes(fig)
    draw_bottom_half(fig)

    bg = fig.add_axes([0, 0, 1, 1], facecolor="none", zorder=0)
    bg.set_xlim(0, 1)
    bg.set_ylim(0, 1)
    bg.axis("off")
    bg.plot([0.018, 0.982], [0.518, 0.518], color=P["hair"], lw=0.95)

    for ext in ("png", "pdf", "svg"):
        fig.savefig(OUT_DIR / f"nat_fig1_ncs_poetic_v13.{ext}", bbox_inches="tight", facecolor="white")
    plt.close(fig)

    for ext in ("png", "pdf"):
        shutil.copy2(OUT_DIR / f"nat_fig1_ncs_poetic_v13.{ext}", OUT_DIR / f"nat_fig1_paradigm_and_dominance.{ext}")

    if MANUSCRIPT_FIG_DIR.is_dir():
        for fname in (
            "nat_fig1_paradigm_and_dominance.pdf",
            "nat_fig1_paradigm_and_dominance.png",
            "nat_fig1_ncs_poetic_v13.svg",
        ):
            shutil.copy2(OUT_DIR / fname, MANUSCRIPT_FIG_DIR / fname)
        print(f"Copied manuscript figures into {MANUSCRIPT_FIG_DIR}")

    print(f"Generated nat_fig1_ncs_poetic_v13.{{png,pdf,svg}} and nat_fig1_paradigm_and_dominance.{{png,pdf}} in {OUT_DIR}")


if __name__ == "__main__":
    main()
