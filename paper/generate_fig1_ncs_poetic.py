#!/usr/bin/env python3
"""
Generate a Nature / Nature Computational Science "poetic" (神韵版) Fig. 1 for GQC-Rxn-3c v1.3.

Preserves nat_fig1_ncs_minimal_v13.* untouched and outputs to nat_fig1_ncs_poetic_v13.{pdf,png,svg}.

Aesthetic & structural upgrades inspired by M-OFDFT (NCS 2024 Fig. 1c) & Nature art direction:
  1. Left visual hero: silky-smooth 3D saddle-point reaction potential energy surface
     rendered in the exact softened RdBu_r spectrum of Panel c (creating diagonal color
     resonance across the whole figure), with projected floor contours, an exact
     minimum-energy IRC path (R -> TS‡ -> P), and razor-sharp vector force arrows F = -∇E.
  2. Center analytical spine: airy frameless 20 -> 17 -> 17 -> 16* parameter compression
     trajectory with subtle soft under-curve wash and delicate LLM/adjoint feedback arc.
  3. Right mathematical monument: completely frameless Nature typography (no heavy red
     outer box — only a refined 2.2 pt crimson editorial accent line), big color-coded
     Kohn-Sham equation with crisp brackets, and a sleek proportional H-Rn coverage bar.
  4. Approved bottom half (b, c) preserved intact with harmonized delicate callout styling.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, LightSource, TwoSlopeNorm
from matplotlib.patches import FancyArrowPatch, Rectangle
from mpl_toolkits.mplot3d import proj3d

ROOT = Path(__file__).resolve().parents[1]
SPEC_PATH = ROOT / "manifests" / "v13" / "gqc_rxn_3c_v13_frozen.json"
OUT_DIR = ROOT.parent / "_review-manuscript" / "figures"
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
    # Bottom data-plot semantic colors (locked to approved bottom half)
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
    "axes.linewidth": 0.85,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": "#334155",
    "ytick.color": "#334155",
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "axes.labelsize": 8.8,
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
    # Slightly lift saturation clarity in the pale mid-zone for luminous saddle pass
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
    # Longitudinal reaction profile (double well + slight exoergicity)
    v_rxn = (
        1.12 * np.exp(-1.20 * x**2)
        - 0.22 * np.tanh(1.35 * x)
        + 0.055 * x**4
        - 0.14 * x**2
    )
    # Transverse harmonic confinement + two asymmetric flanking mountain ridges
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
    lw: float = 1.25,
    ms: float = 10.0,
    rad: float = 0.0,
    style: str = "-|>,head_length=0.45,head_width=0.25",
    zorder: int = 6,
) -> None:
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


def draw_underbracket(ax, x1: float, x2: float, y: float, drop: float = 0.11, col: str = "#64748B", lw: float = 0.85) -> None:
    xm = 0.5 * (x1 + x2)
    ax.plot([x1, x1, x2, x2], [y + drop, y, y, y + drop], color=col, lw=lw, zorder=4)
    ax.plot([xm, xm], [y, y - drop * 0.72], color=col, lw=lw, zorder=4)


def draw_3d_saddle_pes(fig) -> None:
    """Render floating silky 3D saddle-point PES with contours, IRC path, and crisp 2D-projected forces."""
    ax3d = fig.add_axes([0.004, 0.614, 0.336, 0.326], projection="3d")
    ax3d.set_facecolor("none")
    ax3d.set_axis_off()

    # Ultra-fine high-resolution surface grid for ceramic-smooth shading (zero facet seams)
    gx = np.linspace(-2.05, 2.05, 165)
    gy = np.linspace(-1.72, 1.72, 140)
    X, Y = np.meshgrid(gx, gy)
    Z = reaction_pes(X, Y)

    cmap = make_silky_pes_cmap()
    ls = LightSource(azdeg=305, altdeg=46)
    z_min, z_max = float(Z.min()), float(Z.max())
    rgb = ls.shade(Z, cmap=cmap, vmin=z_min - 0.06, vmax=z_max + 0.06, vert_exag=1.18, blend_mode="soft")

    # Delicate projected contours floating cleanly beneath the surface (M-OFDFT Fig. 1c style!)
    z_floor = z_min - 0.92
    ax3d.contour(X, Y, Z, levels=12, zdir="z", offset=z_floor, cmap=cmap, linewidths=0.75, alpha=0.62)

    # Velvet-smooth 3D surface: antialiased=False + linewidth=0 + rasterized=True
    # eliminates both Agg polygon seams AND vector PDF bloat!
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

    # Compute exact minimum-energy valley path (IRC) along x in [-1.45, +1.50]
    x_irc = np.linspace(-1.44, 1.48, 160)
    y_search = np.linspace(-1.0, 1.0, 220)
    y_irc = np.empty_like(x_irc)
    z_irc = np.empty_like(x_irc)
    for k, xv in enumerate(x_irc):
        vals = reaction_pes(np.full_like(y_search, xv), y_search)
        idx = int(np.argmin(vals))
        y_irc[k] = y_search[idx]
        z_irc[k] = vals[idx]

    # Elevate path slightly above surface so it never z-clips
    dz = 0.055
    ax3d.plot(x_irc, y_irc, z_irc + dz, color="white", lw=3.3, alpha=0.82, zorder=20)
    ax3d.plot(x_irc, y_irc, z_irc + dz, color=P["ink"], lw=1.9, zorder=21)

    # Locate exact R, TS‡, P on the IRC
    i_r = int(np.argmin(z_irc[:45]))
    i_ts = int(np.argmax(z_irc[45:115])) + 45
    i_p = int(np.argmin(z_irc[115:])) + 115

    # Camera framing for sculptural saddle silhouette
    ax3d.view_init(elev=31, azim=-62)
    ax3d.set_xlim(-2.05, 2.05)
    ax3d.set_ylim(-1.72, 1.72)
    ax3d.set_zlim(z_floor - 0.05, z_max + 0.15)
    ax3d.set_box_aspect((1.28, 1.04, 0.72))

    # Draw figure-locked 2D overlay on top of ax3d for razor-sharp markers, force arrows & labels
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

    # Plot crisp 2D projected dots for R, TS‡, P
    r_pt = to_ov(x_irc[i_r], y_irc[i_r], z_irc[i_r] + dz)
    ts_pt = to_ov(x_irc[i_ts], y_irc[i_ts], z_irc[i_ts] + dz)
    p_pt = to_ov(x_irc[i_p], y_irc[i_p], z_irc[i_p] + dz)

    ax_ov.scatter([r_pt[0], p_pt[0]], [r_pt[1], p_pt[1]], s=32, color=P["blue_dark"], edgecolor="white", lw=0.95, zorder=35)
    ax_ov.scatter([ts_pt[0]], [ts_pt[1]], s=48, color=P["crimson"], edgecolor="white", lw=1.05, zorder=36)

    ax_ov.text(r_pt[0] - 0.032, r_pt[1] - 0.052, "R", fontsize=8.5, fontweight="bold", color=P["blue_dark"], ha="right", va="top", zorder=38)
    ax_ov.text(ts_pt[0] - 0.008, ts_pt[1] + 0.052, "TS$^\\ddagger$", fontsize=8.6, fontweight="bold", color=P["crimson"], ha="center", va="bottom", zorder=38)
    ax_ov.text(p_pt[0] + 0.032, p_pt[1] - 0.042, "P", fontsize=8.5, fontweight="bold", color=P["blue_dark"], ha="left", va="top", zorder=38)

    # Two crisp crimson DF-CCSD(T) force vectors tangent along the saddle descent!
    for idx_f, step_n in [(i_ts + 16, 15), (i_ts + 35, 14)]:
        p0 = to_ov(x_irc[idx_f], y_irc[idx_f], z_irc[idx_f] + dz)
        p1 = to_ov(x_irc[idx_f + step_n], y_irc[idx_f + step_n], z_irc[idx_f + step_n] + dz)
        dx_v, dy_v = p1[0] - p0[0], p1[1] - p0[1]
        norm = np.hypot(dx_v, dy_v)
        ox_v, oy_v = -dy_v / norm * 0.022, dx_v / norm * 0.022
        ax_ov.scatter([p0[0]], [p0[1]], s=24, color=P["crimson"], edgecolor="white", lw=0.75, zorder=36)
        draw_arrow(
            ax_ov,
            p0[0] + ox_v,
            p0[1] + oy_v,
            p1[0] + ox_v,
            p1[1] + oy_v,
            col=P["crimson"],
            lw=1.6,
            ms=9.2,
            zorder=37,
        )

    # Crisp joint energy & force supervision annotation floating in pure white air upper-right of saddle
    fx_lbl, fy_lbl = ts_pt[0] + 0.255, ts_pt[1] + 0.215
    ax_ov.text(
        fx_lbl,
        fy_lbl,
        "Joint $E$ & $\\mathbf{F} = -\\nabla_{\\mathbf{R}} E$",
        fontsize=8.2,
        fontweight="bold",
        color=P["crimson"],
        ha="left",
        va="bottom",
        zorder=38,
    )
    ax_ov.text(
        fx_lbl,
        fy_lbl - 0.024,
        "Reaction $E$ + DF-CCSD(T)/CBS\nforces (1,500 path frames)",
        fontsize=6.85,
        color=P["muted"],
        ha="left",
        va="top",
        linespacing=1.18,
        zorder=38,
    )
    # Subtle thin crimson leader connecting annotation cleanly to the upper force arrow
    p_ref = to_ov(x_irc[i_ts + 22], y_irc[i_ts + 22], z_irc[i_ts + 22] + dz)
    draw_arrow(ax_ov, fx_lbl - 0.012, fy_lbl - 0.015, p_ref[0] + 0.032, p_ref[1] + 0.048, col=P["crimson"], lw=0.75, ms=6.0, rad=0.12, style="->", zorder=37)


def draw_panel_a_editorial(fig) -> None:
    """Frameless Nature editorial top strip (Panel a): 3D PES + Compression Spine + Equation Monument."""
    ax = fig.add_axes([0.025, 0.556, 0.950, 0.414], facecolor="none", zorder=5)
    ax.set_xlim(0, 18.0)
    ax.set_ylim(0, 7.6)
    ax.axis("off")

    # Panel label & crisp title
    ax.text(0.0, 7.52, "a", fontsize=12.4, fontweight="bold", color=P["ink"], ha="left", va="top")
    ax.text(0.35, 7.47, "Human–AI analytical discovery and decoupling of GQC-Rxn-3c", fontsize=9.5, fontweight="bold", color=P["ink"], ha="left", va="top")

    # =========================================================================
    # ZONE 1 CAPTION (Left, underneath floating 3D Saddle PES — completely frameless!)
    # =========================================================================
    ax.text(0.18, 6.80, "Constrained energy & force supervision", fontsize=8.45, fontweight="bold", color=P["ink"], ha="left", va="center")

    # Frameless editorial left-bar note underneath the floating 3D PES contours (y = 0.68..1.66)
    ax.plot([0.22, 0.22], [0.74, 1.66], color=P["blue_dark"], lw=2.0, solid_capstyle="butt", zorder=6)
    ax.text(0.42, 1.44, "Human physical constraints", fontsize=7.85, fontweight="bold", color=P["ink"], ha="left", va="center")
    ax.text(0.42, 0.96, "Closed-form KS (0 NN)  ·  exact $p/q$  ·  $\\Delta N_{\\mathrm{param}} \\leq 0$  ·  family-split holdout", fontsize=7.15, color=P["muted"], ha="left", va="center")

    # Subtle flow arrow Zone 1 -> Zone 2
    draw_arrow(ax, 5.26, 3.85, 5.76, 3.85, col="#64748B", lw=1.2, ms=9.0)

    # =========================================================================
    # ZONE 2 (Center, x = 5.90..11.05): Airy Parameter Compression Spine (20 -> 17 -> 17 -> 16*)
    # =========================================================================
    ax.text(5.92, 6.80, "Autonomous analytical compression", fontsize=8.45, fontweight="bold", color=P["blue"], ha="left", va="center")

    px0, py0 = 6.50, 1.38
    pw, ph = 4.25, 3.45

    def py_map(val: float) -> float:
        return py0 + (val - 14.8) / (21.3 - 14.8) * ph

    # Minimalist hairlines (no heavy boxiness)
    ax.plot([px0, px0], [py0, py0 + ph], color="#64748B", lw=0.8, zorder=3)
    ax.plot([px0, px0 + pw], [py0, py0], color="#64748B", lw=0.8, zorder=3)
    for tick_v in (16, 18, 20):
        ty = py_map(tick_v)
        ax.plot([px0 - 0.07, px0], [ty, ty], color="#64748B", lw=0.75, zorder=3)
        ax.plot([px0, px0 + pw], [ty, ty], color=P["hair_soft"], lw=0.65, ls="--", zorder=1)
        ax.text(px0 - 0.14, ty, str(tick_v), fontsize=7.6, color=P["muted"], ha="right", va="center")
    ax.text(px0 - 0.54, py0 + ph / 2, "Fitted parameters", fontsize=7.9, color=P["text"], ha="center", va="center", rotation=90)

    s_x = [px0 + 0.42, px0 + 1.52, px0 + 2.64, px0 + 3.78]
    s_p = [20, 17, 17, 16]
    s_y = [py_map(v) for v in s_p]
    s_names = ["v1.0", "v1.1", "v1.2", "v1.3"]

    # Whisper-soft editorial area wash under the compression trajectory (gives visual depth!)
    ax.fill_between(s_x[:3], [py0] * 3, s_y[:3], color=P["blue_wash"], alpha=0.65, zorder=1)
    ax.fill_between(s_x[2:], [py0] * 2, s_y[2:], color=P["crimson_fill"], alpha=0.85, zorder=1)

    ax.plot(s_x[:3], s_y[:3], color=P["blue"], lw=2.0, zorder=4)
    ax.plot(s_x[2:], s_y[2:], color=P["crimson"], lw=2.2, zorder=4)

    ax.scatter([s_x[0]], [s_y[0]], s=52, facecolor="white", edgecolor="#475569", lw=1.4, zorder=6)
    ax.scatter(s_x[1:3], s_y[1:3], s=56, facecolor=P["blue"], edgecolor="white", lw=0.8, zorder=6)
    ax.scatter([s_x[3]], [s_y[3]], s=240, facecolor=P["crimson"], edgecolor=P["ink"], marker="*", lw=0.85, zorder=7)

    for xx, nm in zip(s_x, s_names):
        ax.plot([xx, xx], [py0 - 0.07, py0], color="#64748B", lw=0.75, zorder=3)
        ax.text(xx, py0 - 0.22, nm, fontsize=7.9, fontweight="bold" if nm == "v1.3" else "normal", color=P["crimson"] if nm == "v1.3" else P["text"], ha="center", va="top")

    ax.text(s_x[0] + 0.16, s_y[0] + 0.16, "20", fontsize=8.4, fontweight="bold", color=P["muted"], ha="left", va="bottom")
    ax.text(s_x[1] - 0.08, s_y[1] - 0.24, "17", fontsize=8.3, fontweight="bold", color=P["blue"], ha="center", va="top")
    ax.text(s_x[2] + 0.04, s_y[2] + 0.19, "17", fontsize=8.3, fontweight="bold", color=P["blue"], ha="center", va="bottom")
    ax.text(s_x[3] + 0.24, s_y[3] + 0.01, "16", fontsize=9.2, fontweight="bold", color=P["crimson"], ha="left", va="center")

    ax.annotate(
        "heavy-atom diffuse\n+ 1-SRB",
        xy=(0.5 * (s_x[0] + s_x[1]) + 0.06, 0.5 * (s_y[0] + s_y[1]) + 0.05),
        xytext=(s_x[1] + 0.14, py_map(19.65)),
        fontsize=7.15,
        color=P["blue"],
        ha="left",
        va="center",
        linespacing=1.18,
        arrowprops=dict(arrowstyle="->", color=P["blue"], lw=0.8),
        zorder=7,
    )
    ax.annotate(
        "$Z_{\\mathrm{eff}} \\to Z_{\\mathrm{val}}$",
        xy=(0.5 * (s_x[1] + s_x[2]), s_y[1] + 0.08),
        xytext=(0.5 * (s_x[1] + s_x[2]) + 0.04, py_map(18.25)),
        fontsize=7.45,
        color=P["blue"],
        ha="center",
        va="bottom",
        arrowprops=dict(arrowstyle="->", color=P["blue"], lw=0.8),
        zorder=7,
    )
    ax.annotate(
        "$c_{\\mathrm{os},00}{=}1,\\ E(\\mathrm{H})$",
        xy=(0.5 * (s_x[2] + s_x[3]), 0.5 * (s_y[2] + s_y[3]) - 0.08),
        xytext=(s_x[2] - 0.06, py_map(15.35)),
        fontsize=7.35,
        fontweight="bold",
        color=P["crimson"],
        ha="center",
        va="center",
        arrowprops=dict(arrowstyle="->", color=P["crimson"], lw=0.85),
        zorder=7,
    )

    # Subtle forward progression arc (v1.0 -> v1.3) + self-contained caption (zero undefined symbols!)
    draw_arrow(ax, s_x[0] + 0.14, 5.08, s_x[3] - 0.14, 5.08, col=P["blue"], lw=1.15, ms=8.5, rad=-0.14, zorder=5)
    ax.text(0.5 * (s_x[0] + s_x[3]), 6.14, "3 LLM-guided diagnostic cycles", fontsize=7.8, fontweight="bold", color=P["blue"], ha="center", va="bottom")
    ax.text(0.5 * (s_x[0] + s_x[3]), 5.72, "Implicit adjoint energy + force SCF", fontsize=7.2, color=P["muted"], ha="center", va="bottom")

    # =========================================================================
    # DECOUPLING BOUNDARY (x = 11.42)
    # =========================================================================
    dx = 11.40
    ax.plot([dx, dx], [0.68, 6.78], color="#94A3B8", lw=0.95, ls=(0, (4, 3)), zorder=2)
    ax.text(dx - 0.18, 7.02, "Discovery trajectory", fontsize=7.55, style="italic", color=P["light"], ha="right", va="center")
    ax.text(dx + 0.18, 7.02, "Standalone artifact (LLM discarded)", fontsize=7.55, style="italic", color=P["crimson"], ha="left", va="center")

    draw_arrow(ax, 10.96, 3.85, 11.88, 3.85, col=P["crimson"], lw=1.5, ms=10.0, zorder=6)
    ax.text(dx, 4.14, "Freeze", fontsize=7.5, fontweight="bold", color=P["crimson"], ha="center", va="bottom",
            bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none"), zorder=7)

    # =========================================================================
    # ZONE 3 (Right, x = 12.14..17.88): Frameless Equation + Log Parameter Ruler (16 vs 10^5-10^7)
    # =========================================================================
    zx, zw = 12.14, 5.74
    # Single refined vertical crimson editorial accent bar — ZERO outer box
    ax.plot([zx, zx], [0.88, 6.38], color=P["crimson"], lw=2.3, solid_capstyle="butt", zorder=4)

    # Header sitting cleanly on pure white paper (clearer, zero repetition with left zone!)
    ax.text(zx + 0.24, 6.16, "GQC-Rxn-3c", fontsize=10.4, fontweight="bold", color=P["crimson"], ha="left", va="center", zorder=4)
    ax.text(zx + zw, 6.16, "60-line XC · 10 fitted → 86 H–Rn", fontsize=7.65, color=P["muted"], ha="right", va="center", zorder=4)

    # Exact Kohn-Sham energy equation (matching main.tex Eq. 1: symmetric '+' spacing!)
    ey = 5.22
    ax.text(zx + 0.24, ey, "$E_{\\mathrm{Rxn\\text{-}3c}} = E_0$", fontsize=8.9, color=P["ink"], ha="left", va="center", zorder=4)

    # Uniform parameter-count dimension under all 4 terms: 0 + 14 + 1 + 1 = 16!
    terms = [
        (zx + 1.88, zx + 1.46, zx + 2.30, "$E_{x}^{\\mathrm{RSH}}(\\omega)$", P["blue_dark"], "0 fitted", "10% SR / 100% LR"),
        (zx + 3.08, zx + 2.66, zx + 3.50, "$E_{\\mathrm{xc}}^{\\mathrm{mGGA}}$", P["blue"], "14 XC", "5 SR-X · 5 SS · 4 OS"),
        (zx + 4.22, zx + 3.84, zx + 4.60, "$E_{\\mathrm{D4}}(s_8)$", P["crimson"], "1 D4", "$s_8$"),
        (zx + 5.26, zx + 4.88, zx + 5.64, "$E_{\\mathrm{1\\text{-}SRB}}(s_1)$", P["crimson"], "1 SRB", "$Z_{\\mathrm{val}},\\ s_1$"),
    ]
    plus_xs = [zx + 1.28, zx + 2.48, zx + 3.67, zx + 4.74]
    for px in plus_xs:
        ax.text(px, ey, "+", fontsize=8.85, color=P["muted"], ha="center", va="center", zorder=4)

    for cx_t, bx1, bx2, eq_str, tcol, top_lbl, bot_lbl in terms:
        ax.text(cx_t, ey, eq_str, fontsize=8.95, color=tcol, ha="center", va="center", zorder=4)
        draw_underbracket(ax, bx1, bx2, ey - 0.40, drop=0.10, col=tcol, lw=0.85)
        ax.text(cx_t, ey - 0.62, top_lbl, fontsize=7.45, fontweight="bold", color=tcol, ha="center", va="top", zorder=4)
        ax.text(cx_t, ey - 0.98, bot_lbl, fontsize=6.55, color=P["muted"], ha="center", va="top", zorder=4)

    # Whisper hairline rule separating analytical form from anti-scaling parameter ruler
    ax.plot([zx + 0.24, zx + zw], [3.78, 3.78], color=P["hair_soft"], lw=0.85, zorder=3)

    # =========================================================================
    # Log-scale parameter ruler: 16 exact rationals vs. literature-verified NN scales
    # (Markers & colors match Panel b exactly!)
    # =========================================================================
    ax.text(zx + 0.24, 3.44, "Parameter scale: analytical KS vs. neural models", fontsize=8.0, fontweight="bold", color=P["ink"], ha="left", va="center", zorder=4)

    rx0, rx1 = zx + 0.34, zx + zw - 0.08
    log_min, log_max = 0.85, 8.25

    def rx_map(n_params: float) -> float:
        return rx0 + (np.log10(n_params) - log_min) / (log_max - log_min) * (rx1 - rx0)

    yr = 1.72

    # Whisper-soft regime bands sitting cleanly on the ruler spine
    ax.add_patch(Rectangle((rx_map(7.5), yr - 0.06), rx_map(65.0) - rx_map(7.5), 0.50, facecolor=P["crimson_fill"], edgecolor="none", zorder=1))
    ax.add_patch(Rectangle((rx_map(1.5e5), yr - 0.06), rx_map(1.2e8) - rx_map(1.5e5), 0.50, facecolor="#F3F4F8", edgecolor="none", zorder=1))

    # Crisp ruler spine + decade ticks 10^1 .. 10^8
    ax.plot([rx0, rx1], [yr, yr], color="#475569", lw=1.1, zorder=3)
    for exp in range(1, 9):
        tx = rx_map(10.0**exp)
        ax.plot([tx, tx], [yr - 0.13, yr], color="#475569", lw=0.85, zorder=3)
        ax.text(tx, yr - 0.24, f"$10^{{{exp}}}$", fontsize=7.3, color=P["muted"], ha="center", va="top", zorder=4)
    ax.text(0.5 * (rx0 + rx1), 0.96, "Trainable / fitted parameters (log scale)", fontsize=7.45, color=P["text"], ha="center", va="center", zorder=4)

    # Honest literature-verified order-of-magnitude anchors (zero false precision!)
    x_gqc = rx_map(16.0)
    x_skala = rx_map(3.3e5)     # ~2.8-3.9e5 (Luise et al. 2025 / MSR Skala)
    x_aim = rx_map(2.2e6)       # ~2.2e6 single model (Anstine et al. 2025)
    x_mace = rx_map(2.8e7)      # >10^7 extra-large-1024; 10^8 OMol25 frames

    draw_arrow(
        ax,
        x_gqc + 0.24,
        yr + 0.24,
        x_skala - 0.16,
        yr + 0.24,
        col="#64748B",
        lw=0.95,
        ms=7.0,
        style="<->,head_length=0.35,head_width=0.20",
        zorder=5,
    )
    ax.text(
        0.5 * (x_gqc + x_skala) + 0.04,
        yr + 0.36,
        "10$^4$–10$^6$× fewer",
        fontsize=7.4,
        fontweight="bold",
        color=P["muted"],
        ha="center",
        va="bottom",
        zorder=6,
    )

    # Hero crimson star at 16 (matching Center v1.3 and Bottom-Left Pareto!)
    ax.scatter([x_gqc], [yr], s=235, facecolor=P["crimson"], edgecolor=P["ink"], marker="*", lw=0.85, zorder=8)
    ax.text(x_gqc - 0.06, yr + 0.92, "GQC-Rxn-3c\n(16 rationals)", fontsize=7.55, fontweight="bold", color=P["crimson"], ha="left", va="center", linespacing=1.18, zorder=8)
    ax.plot([x_gqc, x_gqc], [yr + 0.22, yr + 0.56], color=P["crimson"], lw=0.85, zorder=6)

    # Subtle honest range bar for MACE-OMOL-0 (>10^7) to convey order without false precision
    ax.plot([rx_map(1.2e7), rx_map(7.5e7)], [yr, yr], color=P["plum"], lw=3.0, alpha=0.35, solid_capstyle="round", zorder=4)

    # Neural competitors (EXACT same markers & colors as Panel b!)
    ax.scatter([x_skala], [yr], s=74, color=P["pine"], marker="X", edgecolor="white", lw=0.75, zorder=7)
    ax.scatter([x_aim], [yr], s=64, color=P["violet"], marker="v", edgecolor="white", lw=0.75, zorder=7)
    ax.scatter([x_mace], [yr], s=74, color=P["plum"], marker="o", edgecolor="white", lw=0.75, zorder=7)

    # Staggered, crisp stems & honest literature-verified labels (ZERO overlap!)
    ax.plot([x_skala, x_skala - 0.24], [yr + 0.16, yr + 0.88], color=P["pine"], lw=0.8, zorder=5)
    ax.text(x_skala - 0.24, yr + 0.96, "Skala-1.1\n(~3–4×10$^5$)", fontsize=6.9, fontweight="bold", color=P["pine"], ha="center", va="bottom", linespacing=1.12, zorder=7)

    ax.plot([x_aim, x_aim + 0.08], [yr + 0.16, yr + 0.42], color=P["violet"], lw=0.8, zorder=5)
    ax.text(x_aim + 0.10, yr + 0.46, "AIMNet2-rxn\n(~2×10$^6$)", fontsize=6.8, color=P["violet"], ha="center", va="bottom", linespacing=1.12, zorder=7)

    ax.plot([x_mace, x_mace + 0.08], [yr + 0.16, yr + 0.88], color=P["plum"], lw=0.8, zorder=5)
    ax.text(x_mace + 0.08, yr + 0.96, "MACE-OMOL-0\n(>10$^7$; 10$^8$ frames)", fontsize=6.8, fontweight="bold", color=P["plum"], ha="center", va="bottom", linespacing=1.12, zorder=7)


def draw_bottom_half(fig) -> None:
    """Approved bottom half (b, c) harmonized seamlessly with frameless editorial tone."""
    # =========================================================================
    # PANEL b: Accuracy-Throughput Pareto Frontier (45-atom E+F, RTX 5090)
    # =========================================================================
    ax_p = fig.add_axes([0.068, 0.078, 0.415, 0.402])
    ax_p.grid(axis="both", linestyle="--", linewidth=0.5, alpha=0.25, color="#94A3B8", zorder=0)
    ax_p.set_axisbelow(True)
    ax_p.tick_params(direction="out", length=3.5, width=0.8)

    ax_p.text(-0.105, 1.115, "b", transform=ax_p.transAxes, fontsize=12.4, fontweight="bold", color=P["ink"], ha="left", va="top")
    ax_p.text(-0.044, 1.110, "Accuracy–throughput Pareto frontier (45-atom E+F, single RTX 5090)", transform=ax_p.transAxes, fontsize=9.2, fontweight="bold", color=P["ink"], ha="left", va="top")

    ax_p.axhspan(0.0, 2.0, color="#EEF7F5", alpha=0.75, zorder=0)
    ax_p.axhline(2.0, color=P["teal"], linestyle=":", linewidth=0.85, alpha=0.65, zorder=1)
    ax_p.text(0.0082, 1.72, "Near-chemical accuracy ($\\leq 2.0$ kcal mol$^{-1}$)", fontsize=6.9, style="italic", color=P["teal"], zorder=2)

    ax_p.plot([0.072, 21.22, 110.23], [2.18, 1.82, 1.55], color=P["crimson"], lw=1.65, zorder=3, label="Global Pareto frontier")
    ax_p.plot([0.30, 21.22, 110.23], [3.95, 1.82, 1.55], color="#475569", lw=1.25, ls="--", zorder=3, label="Self-consistent electronic-structure frontier")

    pts = [
        ("AIMNet2-rxn*\n(4.48, 13 ms)", 0.013, 4.48, P["violet"], "v", 66, (0.015, 6.72), "center"),
        ("MACE-OMOL-0\n(2.18, 72 ms; RMSE tail 5.46)", 0.072, 2.18, P["plum"], "o", 84, (0.20, 5.42), "center"),
        ("g-xTB (3.95, 0.30 s)", 0.30, 3.95, P["steel"], "^", 74, (0.72, 3.95), "left"),
        ("r$^2$SCAN-3c\n(7.62, 15.6 s; pure mGGA)", 15.60, 7.62, P["ochre"], "D", 74, (85.0, 8.85), "center"),
        ("$\\omega$B97X-3c\n(2.61, 50.2 s)", 50.17, 2.61, P["steel"], "s", 74, (34.0, 4.82), "center"),
        ("M06-2X-D3/TZ\n(1.83, 45.5 s)", 45.50, 1.83, P["terracotta"], "h", 86, (15.5, 0.68), "center"),
        ("$\\omega$B97M-V/TZD\n(1.55, 110 s)", 110.23, 1.55, P["navy"], "P", 96, (175.0, 0.68), "center"),
        ("Skala-1.1/TZ\n(2.56, 161 s)", 161.22, 2.56, P["pine"], "X", 92, (280.0, 5.10), "center"),
    ]
    for lbl, tx, ty, col, mk, sz, (lx, ly), ha in pts:
        ax_p.scatter([tx], [ty], s=sz, color=col, marker=mk, edgecolor="white", linewidth=0.75, zorder=5)
        ax_p.annotate(
            lbl,
            xy=(tx, ty),
            xytext=(lx, ly),
            fontsize=6.8,
            fontweight="bold" if col in (P["plum"], P["pine"], P["navy"], P["terracotta"]) else "normal",
            color=col if col != P["ochre"] else P["ink"],
            ha=ha,
            va="center",
            arrowprops=dict(arrowstyle="->", color=col, lw=0.8),
            zorder=6,
        )

    ax_p.scatter([21.22], [1.82], s=320, color=P["crimson"], marker="*", edgecolor=P["ink"], linewidth=0.95, zorder=8)
    ax_p.scatter([26.21], [1.82], s=66, facecolor="white", edgecolor=P["crimson"], marker="o", linewidth=1.65, zorder=7)
    ax_p.annotate(
        "GQC-Rxn-3c (16 exact rationals)\n"
        "1.82 kcal mol$^{-1}$ · ★ 21.2 s CUDA / ○ 26.2 s gpu4pyscf\n"
        "2.4× vs. $\\omega$B97X-3c | 5.2× vs. $\\omega$B97M-V | 7.6× vs. Skala-1.1",
        xy=(21.22, 1.98),
        xytext=(0.58, 7.12),
        fontsize=6.4,
        fontweight="bold",
        color=P["crimson"],
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#FFFAFA", edgecolor="#E2BABA", linewidth=0.7),
        arrowprops=dict(arrowstyle="-|>,head_length=0.45,head_width=0.25", color=P["crimson"], lw=1.25),
        zorder=9,
    )

    ax_p.set_xscale("log")
    ax_p.set_xlim(0.006, 650.0)
    ax_p.set_ylim(0.0, 9.6)
    ax_p.set_xlabel("Single-RTX 5090 E+F Wall Time (s, log scale)")
    ax_p.set_ylabel("Held-Out BH9 Barrier MAE (kcal mol$^{-1}$)")
    ax_p.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#D8DFE8", framealpha=0.96, fontsize=6.7)

    # =========================================================================
    # PANEL c: Relative Error Heatmap (7 Benchmarks × 6 Methods)
    # =========================================================================
    ax_h = fig.add_axes([0.578, 0.078, 0.352, 0.402])
    ax_h.text(-0.185, 1.115, "c", transform=ax_h.transAxes, fontsize=12.4, fontweight="bold", color=P["ink"], ha="left", va="top")
    ax_h.text(-0.120, 1.110, "Relative error vs. GQC-Rxn-3c (>1.0× favours GQC)", transform=ax_h.transAxes, fontsize=9.2, fontweight="bold", color=P["ink"], ha="left", va="top")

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
    gqc = np.array([1.82, 2.37, 1.84, 2.52, 1.61, 1.54, 1.98])
    raw = np.array([
        [7.62, 2.61, 1.83, 2.18, 2.56, 1.55],
        [8.92, 3.63, 2.49, 5.46, 4.04, 2.07],
        [4.94, 2.01, 2.44, 1.96, 1.14, 1.70],
        [3.23, 3.55, 3.25, 2.76, 2.20, 2.92],
        [7.90, 4.88, 1.62, 2.39, 1.60, 1.22],
        [2.62, 3.05, 2.43, 3.19, 1.94, 1.65],
        [3.83, 3.39, 6.36, 4.51, 3.18, 1.95],
    ])
    ratios = raw / gqc[:, None]

    norm = TwoSlopeNorm(vmin=0.55, vcenter=1.0, vmax=3.0)
    im = ax_h.imshow(np.clip(ratios, 0.55, 3.0), cmap="RdBu_r", norm=norm, aspect="auto")

    ax_h.set_xticks(np.arange(len(cols)))
    ax_h.set_xticklabels(cols, fontsize=7.4)
    ax_h.set_yticks(np.arange(len(rows)))
    ax_h.set_yticklabels(rows, fontsize=7.1)
    ax_h.set_xticks(np.arange(-0.5, len(cols), 1), minor=True)
    ax_h.set_yticks(np.arange(-0.5, len(rows), 1), minor=True)
    ax_h.grid(which="minor", color="white", linestyle="-", linewidth=1.8)
    ax_h.tick_params(which="minor", bottom=False, left=False)
    for sp in ax_h.spines.values():
        sp.set_visible(False)

    ax_h.axvline(3.5, color="#475569", lw=1.15, ls="--", zorder=6)
    ax_h.plot([-0.42, 3.42], [-0.72, -0.72], color=P["crimson"], lw=1.25, clip_on=False)
    ax_h.text(1.5, -0.84, "28/28 lower error for GQC-Rxn-3c", fontsize=6.9, fontweight="bold", color=P["crimson"], ha="center", va="bottom", clip_on=False)
    ax_h.plot([3.58, 5.42], [-0.72, -0.72], color="#64748B", lw=1.0, clip_on=False)
    ax_h.text(4.5, -0.84, "5.2–7.6× slower", fontsize=6.7, style="italic", color="#475569", ha="center", va="bottom", clip_on=False)

    for i in range(ratios.shape[0]):
        for j in range(ratios.shape[1]):
            val = ratios[i, j]
            fg = "white" if (val >= 2.05 or val <= 0.72) else P["ink"]
            # Honest converged-subset dagger matching Main Text Table 3 (Skala-1.1/TZ on MOBH28 & MOR41)
            suffix = "$^{\\dagger}$" if (j == 4 and i in (5, 6)) else ""
            ax_h.text(j, i, f"{val:.2f}×{suffix}", ha="center", va="center", color=fg, fontsize=7.55, fontweight="bold" if val >= 1.0 else "normal")

    cax = fig.add_axes([0.942, 0.078, 0.011, 0.402])
    cb = fig.colorbar(im, cax=cax)
    cb.outline.set_linewidth(0.6)
    cb.outline.set_edgecolor("#94A3B8")
    cb.set_ticks([0.6, 1.0, 1.5, 2.0, 2.5, 3.0])
    cb.set_ticklabels(["0.6×", "1.0×", "1.5×", "2.0×", "2.5×", "≥3×"])
    cb.ax.tick_params(labelsize=7.0, length=2.5, width=0.6)
    cb.set_label("Competing / GQC-Rxn-3c Error Ratio", fontsize=7.6, color=P["text"])


def main() -> None:
    _ = json.loads(SPEC_PATH.read_text(encoding="utf-8"))
    fig = plt.figure(figsize=(16.2, 9.4), facecolor="white")

    draw_panel_a_editorial(fig)
    draw_3d_saddle_pes(fig)
    draw_bottom_half(fig)

    bg = fig.add_axes([0, 0, 1, 1], facecolor="none", zorder=0)
    bg.set_xlim(0, 1)
    bg.set_ylim(0, 1)
    bg.axis("off")
    bg.plot([0.025, 0.975], [0.538, 0.538], color=P["hair"], lw=0.85)

    for ext in ("png", "pdf", "svg"):
        fig.savefig(OUT_DIR / f"nat_fig1_ncs_poetic_v13.{ext}", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Generated nat_fig1_ncs_poetic_v13.{{png,pdf,svg}} in {OUT_DIR}")


if __name__ == "__main__":
    main()
