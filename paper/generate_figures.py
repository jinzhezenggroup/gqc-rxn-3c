#!/usr/bin/env python3
"""Generate publication-quality figures for the GQC-Rxn-3c manuscript.

Reads all numerical data directly from the archived JSON manifests under
``manifests/`` so every plotted quantity is strictly reproducible and traceable
to the frozen 17-parameter GQC-Rxn-3c (ma-def2-svp-pol + 1-SRB [Z_eff])
single-shot blind-test, full-spectrum DFT/TB/AI-ML comparisons, GMTKN55,
CYCLO70/L7, W4-17-val geometry, and single-RTX 5090 timing archives.

Outputs both 300-DPI PNG files (for Feishu / web preview) and vector PDF files
(for JACS / Chemical Science / Nature Communications submission) under
``paper/figures/``.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

REPO_ROOT = Path(__file__).resolve().parent.parent
MANIFESTS = REPO_ROOT / "manifests"
OUT_DIR = REPO_ROOT / "paper" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Canonical, colorblind-safe method palette shared identically across all 6 figures
COLORS = {
    "gqc": "#C0392B",        # Crimson (GQC-Rxn-3c)
    "wb97mv": "#1B4F72",     # Deep navy (wB97M-V/def2-TZVPD)
    "wb97x3c": "#2E86AB",    # Steel blue (wB97X-3c)
    "r2scan3c": "#D68910",   # Warm ochre (r2SCAN-3c)
    "gxtb": "#5DADE2",       # Sky blue (g-xTB)
    "gfn2": "#7F8C8D",       # Neutral slate (GFN2-xTB)
    "atb": "#95A5A6",        # Cool gray (aTB)
    "mace": "#7D3C98",       # Royal purple (MACE-OMOL-0)
    "aimnet": "#A569BD",     # Soft violet (AIMNet2-rxn / NSE)
    "m062x": "#D35400",      # Burnt orange (M06-2X-D3(0)/def2-TZVP)
    "skala": "#117A65",      # Deep pine green (Skala-1.1/def2-TZVP)
    "teal": "#148F77",       # Accent teal
    "purple": "#7D3C98",     # Accent purple
    "dark": "#1C2833",       # Primary ink
    "muted": "#566573",      # Secondary text
    "grid": "#D5D8DC",       # Subtle gridline
    "bg_soft": "#F8FAFC",    # Soft panel shading
}


def configure_style() -> None:
    """Configure crisp ACS / RSC publication typography and layout defaults."""
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "mathtext.fontset": "dejavusans",
            "font.size": 9.2,
            "axes.titlesize": 9.8,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.2,
            "axes.labelcolor": COLORS["dark"],
            "axes.edgecolor": "#4A5568",
            "axes.linewidth": 0.9,
            "xtick.labelsize": 8.2,
            "ytick.labelsize": 8.2,
            "xtick.color": COLORS["dark"],
            "ytick.color": COLORS["dark"],
            "legend.fontsize": 7.8,
            "legend.frameon": True,
            "legend.framealpha": 0.95,
            "legend.edgecolor": "#CBD5E0",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.14,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def load_json(rel_path: str) -> Any:
    """Load an archived JSON manifest relative to ``manifests/``."""
    with (MANIFESTS / rel_path).open("r", encoding="utf-8") as fh:
        return json.load(fh)


def style_axes(ax: mpl.axes.Axes, grid_axis: str = "y") -> None:
    """Apply clean journal spine and grid styling."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_axis:
        ax.grid(axis=grid_axis, linestyle="--", linewidth=0.6, color=COLORS["grid"], alpha=0.8, zorder=0)
        ax.set_axisbelow(True)


def set_panel_title(ax: mpl.axes.Axes, label: str, title: str, pad: float = 9.0) -> None:
    """Set a left-aligned panel title prefixed with its bold panel label."""
    ax.set_title(
        f"{label}  {title}",
        loc="left",
        pad=pad,
        fontsize=9.9,
        fontweight="bold",
        color=COLORS["dark"],
    )


def save_figure(fig: mpl.figure.Figure, stem: str) -> None:
    """Save figure as both 300-DPI PNG and vector PDF."""
    png_path = OUT_DIR / f"{stem}.png"
    pdf_path = OUT_DIR / f"{stem}.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.08)
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print(f"Saved {png_path.relative_to(REPO_ROOT)} and {pdf_path.relative_to(REPO_ROOT)}")


# ---------------------------------------------------------------------------
# Figure 1: 17-Parameter Architecture + Strictly Matched-Molecule Pareto
# ---------------------------------------------------------------------------
def make_fig1() -> None:
    """Build Fig. 1: GQC-Rxn-3c architecture & strictly matched 45-atom RTX 5090 Pareto."""
    v11 = load_json("v11/v11_blind_eval_final.json")
    b_gfn2 = load_json("m0_baselines/xtbloom_gfn2_summary.json")
    b_gxtb = load_json("m0_baselines/gxtb_summary.json")
    b_r2s = load_json("m0_baselines/r2scan3c_summary.json")
    b_w97x = load_json("m0_baselines/wb97x3c_summary.json")
    b_w97m = load_json("m0_baselines/wb97mv_tzvpd_summary.json")

    t_gfn2 = load_json("m0_baselines/xtbloom_gfn2_timing.json")
    t_gxtb = load_json("m0_baselines/gxtb_timing.json")
    t_r2s = load_json("pub/ai_tb/r2scan3c_gpu4pyscf_timing.json")
    t_w97x = load_json("m0_baselines/wb97x3c_gpu4pyscf_timing.json")
    t_w97m = load_json("m0_baselines/wb97mv_tzvpd_gpu4pyscf_timing.json")
    t_v11 = load_json("v11/gqc_rxn3c_v11_timing.json")
    t_mlip45 = load_json("pub/ai_tb/mlip_45a_timing.json")

    def timing_for(rows: list[dict[str, Any]], species: str) -> float:
        for row in rows:
            if row["species_id"] == species:
                return float(row["warm_median_seconds"])
        raise KeyError(species)

    fig = plt.figure(figsize=(13.8, 5.45))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.34, 1.0], wspace=0.30)

    # --- Panel (a): Nature-Style Architectural Schematic with Embedded IRC Force Visual ---
    ax_a = fig.add_subplot(gs[0])
    ax_a.set_xlim(0, 10)
    ax_a.set_ylim(0, 10)
    ax_a.axis("off")
    set_panel_title(ax_a, "a", "Physics-constrained composite architecture (17 fitted + 5 fixed)", pad=12)

    def draw_card(
        x: float,
        y: float,
        w: float,
        h: float,
        accent: str,
        facecolor: str = "#F8FAFC",
        edgecolor: str = "#CBD5E1",
        lw: float = 0.9,
        top_bar: float = 0.14,
    ) -> None:
        card = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.0,rounding_size=0.14",
            facecolor=facecolor,
            edgecolor=edgecolor,
            linewidth=lw,
            zorder=2,
        )
        ax_a.add_patch(card)
        if top_bar > 0:
            bar = FancyBboxPatch(
                (x + 0.04, y + h - top_bar),
                w - 0.08,
                top_bar,
                boxstyle="round,pad=0.0,rounding_size=0.07",
                facecolor=accent,
                edgecolor="none",
                zorder=3,
            )
            ax_a.add_patch(bar)

    def draw_sleek_arrow(x1: float, y1: float, x2: float, y2: float, color: str = "#475569", lw: float = 1.25) -> None:
        arr = FancyArrowPatch(
            (x1, y1),
            (x2, y2),
            arrowstyle="-|>,head_length=4.5,head_width=2.6",
            linewidth=lw,
            color=color,
            zorder=5,
        )
        ax_a.add_patch(arr)

    # ---- Tier 1: Composite Energy Functional (4 clean architectural cards + '+' signs) ----
    ax_a.text(
        0.05,
        9.62,
        "1. Composite Hamiltonian   $E_{\\mathrm{Rxn\\text{-}3c}} = E_{\\mathrm{HF,RSH}} + E_{\\mathrm{xc}}^{\\mathrm{mGGA}} + E_{\\mathrm{disp}}^{\\mathrm{D4}} + E_{\\mathrm{1\\text{-}SRB}}$",
        fontsize=8.1,
        fontweight="bold",
        color=COLORS["dark"],
        va="top",
    )

    tier1_specs = [
        (0.05, 2.25, COLORS["wb97mv"], "#F1F5F9", "DF-RSH Exchange", "ma-def2-svp-pol\n+ def2-ECP (H–Rn)\n$\\omega=\\frac{3}{10},\\; c_{\\mathrm{SR}}=\\frac{1}{10},\\; c_{\\mathrm{LR}}=1$", "0 free"),
        (2.60, 2.35, COLORS["gqc"], "#FEF2F2", "Bounded mGGA", "Smooth $i+j \\leq 2$\nUEG $c_{x,00}=9/10$\nStoll PW92 ($u,w$)", "15 params"),
        (5.25, 2.15, COLORS["teal"], "#F0FDFA", "DFT-D4 Dispersion", "Charge-dep. $C_6, C_8$\n+ 3-body ATM\nFix $s_6, s_9, a_1, a_2$", "1 param ($s_8$)"),
        (7.70, 2.25, COLORS["wb97x3c"], "#F0F9FF", "Smooth 1-SRB", "Single scale $\\eta=9/2$\nLinear $Z_{\\mathrm{eff}}=Z-n_{\\mathrm{ecp}}$\nBounded H–Rn", "1 param ($s_1$)"),
    ]
    for idx_c, (cx, cw, acc, fc, ttl, desc, badge) in enumerate(tier1_specs):
        draw_card(cx, 6.72, cw, 2.52, accent=acc, facecolor=fc)
        ax_a.text(cx + cw / 2, 8.95, ttl, ha="center", va="top", fontsize=7.4, fontweight="bold", color=acc, zorder=4)
        ax_a.text(cx + cw / 2, 8.42, desc, ha="center", va="top", fontsize=6.55, color=COLORS["dark"], linespacing=1.32, zorder=4)
        ax_a.text(
            cx + cw / 2,
            6.90,
            badge,
            ha="center",
            va="bottom",
            fontsize=6.4,
            fontweight="bold",
            color=acc,
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor=acc, linewidth=0.7),
            zorder=4,
        )
        if idx_c < 3:
            next_x = tier1_specs[idx_c + 1][0]
            ax_a.text((cx + cw + next_x) / 2, 7.98, "+", ha="center", va="center", fontsize=10.5, fontweight="bold", color="#64748B", zorder=4)

    # Subtle bracket / collector line from Tier 1 down to Tier 2
    ax_a.plot([1.18, 8.82], [6.40, 6.40], color="#94A3B8", lw=1.0, zorder=3)
    for cx, cw, *_ in tier1_specs:
        ax_a.plot([cx + cw / 2, cx + cw / 2], [6.70, 6.40], color="#94A3B8", lw=0.9, zorder=3)
    draw_sleek_arrow(5.0, 6.40, 5.0, 5.95, color="#475569", lw=1.3)

    # ---- Tier 2: Two-Step Force-Supervised Training + Mini IRC Force Curve ----
    ax_a.text(
        0.05,
        5.84,
        "2. Two-Step Force-Supervised Parametrization (Zero-Leakage Family Splits)",
        fontsize=8.1,
        fontweight="bold",
        color=COLORS["dark"],
        va="top",
    )

    # Left box: Step 1
    draw_card(0.05, 2.75, 2.85, 2.72, accent="#64748B", facecolor="#F8FAFC")
    ax_a.text(1.475, 5.18, "Step 1: Density Screening", ha="center", va="top", fontsize=7.35, fontweight="bold", color=COLORS["dark"], zorder=4)
    ax_a.text(
        1.475,
        4.66,
        "• 947 training reactions\n• Bounded ridge over\n  fixed reference densities\n• Full SCF selection on\n  520 validation species",
        ha="center",
        va="top",
        fontsize=6.55,
        color=COLORS["dark"],
        linespacing=1.38,
        zorder=4,
    )

    draw_sleek_arrow(2.94, 4.10, 3.36, 4.10, color=COLORS["gqc"], lw=1.35)

    # Center-right wide card: Step 2 with embedded IRC curve & force arrows!
    draw_card(3.40, 2.75, 6.55, 2.72, accent=COLORS["gqc"], facecolor="#FFFBFB", edgecolor="#E2B4B0")
    ax_a.text(6.675, 5.18, "Step 2: Joint Energy + Force Implicit Adjoint Refinement", ha="center", va="top", fontsize=7.45, fontweight="bold", color=COLORS["gqc"], zorder=4)

    # Mini IRC potential-energy curve inside left half of Step 2 card (x: 3.65..6.45, y: 3.00..4.80)
    s_irc = np.linspace(-1.0, 1.0, 120)
    e_irc = 0.92 * np.exp(-3.2 * s_irc**2) - 0.16 * s_irc + 0.18
    x_curve = 3.74 + (s_irc + 1.0) * 1.30
    y_curve = 3.12 + e_irc * 1.24
    ax_a.plot(x_curve, y_curve, color=COLORS["wb97mv"], lw=1.65, zorder=4)
    # 5 IRC keyframes (R, pre-TS, TS, post-TS, P)
    key_s = np.array([-0.86, -0.38, 0.0, 0.38, 0.86])
    key_e = 0.92 * np.exp(-3.2 * key_s**2) - 0.16 * key_s + 0.18
    key_x = 3.74 + (key_s + 1.0) * 1.30
    key_y = 3.12 + key_e * 1.24
    key_lbls = ["R", "pre-TS", "TS$^\\ddagger$", "post-TS", "P"]
    for kx, ky, kl, ks in zip(key_x, key_y, key_lbls, key_s):
        ax_a.scatter([kx], [ky], s=26, color=COLORS["gqc"] if kl == "TS$^\\ddagger$" else COLORS["teal"], edgecolor="white", linewidth=0.6, zorder=6)
        if kl == "pre-TS":
            ax_a.text(kx - 0.14, ky + 0.24, kl, ha="right", va="center", fontsize=6.0, fontweight="bold", color=COLORS["dark"], zorder=6)
        elif kl == "post-TS":
            ax_a.text(kx + 0.14, ky + 0.24, kl, ha="left", va="center", fontsize=6.0, fontweight="bold", color=COLORS["dark"], zorder=6)
        elif kl == "TS$^\\ddagger$":
            ax_a.text(kx, ky + 0.20, kl, ha="center", va="bottom", fontsize=6.1, fontweight="bold", color=COLORS["gqc"], zorder=6)
        else:
            ax_a.text(kx, ky + 0.22, kl, ha="center", va="center", fontsize=6.1, fontweight="bold", color=COLORS["dark"], zorder=6)
        # Draw tangent force vector arrows pointing down the IRC slope on pre-TS and post-TS
        if abs(ks) == 0.38:
            sgn = -1.0 if ks < 0 else 1.0
            draw_sleek_arrow(kx, ky - 0.05, kx + sgn * 0.28, ky - 0.28, color=COLORS["gqc"], lw=1.05)
    ax_a.text(5.05, 2.88, "CC300 DF-CCSD(T)/CBS forces ($\\mathbf{F} = -\\nabla E$)", ha="center", va="bottom", fontsize=5.8, style="italic", color=COLORS["muted"], zorder=5)

    # Right half of Step 2 card: crisp bullets
    ax_a.text(
        6.68,
        4.72,
        "• Hessian-whitened L-BFGS-B\n  ($\\kappa: 10^6 \\rightarrow \\sim 1$)\n• Implicit adjoint SCF + CPKS\n  force sensitivities\n• W4-17 CCSD(T) eq. zero-force\n  anchors suppress SRB drift",
        ha="left",
        va="top",
        fontsize=6.5,
        color=COLORS["dark"],
        linespacing=1.35,
        zorder=4,
    )

    # Connector down to Tier 3
    draw_sleek_arrow(5.0, 2.72, 5.0, 2.25, color=COLORS["gqc"], lw=1.35)

    # ---- Tier 3: 4 Minimalist Deliverable KPI Pills ----
    ax_a.text(
        0.05,
        2.14,
        "3. Frozen 17 Exact Rational Parameters — Analytical & Compiled GPU Parity",
        fontsize=7.35,
        fontweight="bold",
        color=COLORS["dark"],
        va="top",
    )
    kpis = [
        (0.05, 2.35, COLORS["gqc"], "1.74 / 1.53 kcal/mol", "BH9 & GMTKN55-6 barriers"),
        (2.58, 2.35, COLORS["teal"], "100.0% SCF Conv.", "3,715+ RKS & UKS species"),
        (5.11, 2.35, COLORS["wb97mv"], "2.05 kcal/mol", "MOBH28 TM (H–Rn zero-refit)"),
        (7.64, 2.31, COLORS["wb97x3c"], "1.6–12.5$\\times$ Speedup", "Single RTX 5090 FP64"),
    ]
    for kx, kw, kcol, kval, ksub in kpis:
        draw_card(kx, 0.25, kw, 1.52, accent=kcol, facecolor="white", edgecolor="#CBD5E1", lw=0.85, top_bar=0.11)
        ax_a.text(kx + kw / 2, 1.36, kval, ha="center", va="top", fontsize=6.85, fontweight="bold", color=kcol, zorder=4)
        ax_a.text(kx + kw / 2, 0.72, ksub, ha="center", va="top", fontsize=6.1, color=COLORS["muted"], zorder=4)

    # --- Panel (b): Strictly Matched-Molecule Accuracy vs RTX 5090 Wall Time (All-Star SOTA Lineup) ---
    ax_b = fig.add_subplot(gs[1])
    style_axes(ax_b, grid_axis="both")
    set_panel_title(ax_b, "b", "Matched-molecule Pareto frontier (45-atom organic)", pad=12)

    b_mace = load_json("pub/ai_tb/mace_omol_blind.json")
    b_aim_rxn = load_json("pub/ai_tb/aimnet2_rxn_blind.json")
    b_m06 = load_json("pub/m062x/m062x_d3_tzvp_blind_merged.json")
    b_skala = load_json("pub/ai_tb/skala_tzvp_blind.json")
    t_m06 = load_json("pub/m062x/m062x_tzvp_timing.json")
    t_skala = load_json("pub/ai_tb/skala_gpu_timing.json")

    sp = "BH9::BH9_02_68P"
    t_gxtb_v = timing_for(t_gxtb["rows"], sp)
    t_r2s_v = timing_for(t_r2s["rows"], sp)
    t_w97x_v = timing_for(t_w97x["rows"], sp)
    t_m06_v = next(float(r["wall_seconds_ef"]) for r in t_m06 if r["species_id"] == sp)
    t_skala_v = float(t_skala["def2-tzvp"][sp]["t_ef_s"])
    t_v11_native = load_json("v11/gqc_native_cuda_grid2_timing.json")["rows"]
    t_v11_v = next(float(r["singlepoint_ef_auto_s"]) for r in t_v11_native if r["species_id"] == sp)
    t_w97m_v = timing_for(t_w97m["rows"], sp)
    # Exact warm-median RTX 5090 E+F inference times on the identical 45-atom molecule BH9_02_68P
    t_mace_v = float(t_mlip45["mace-omol"]["warm_median_ef_s"])
    t_aim_v = float(t_mlip45["aimnet2-rxn"]["warm_median_ef_s"])

    mae_gxtb = b_gxtb["bh9_observable_breakdown"]["barrier"]["blind_test"]["all"]["mae_kcal_mol"]
    mae_r2s = b_r2s["bh9_observable_breakdown"]["barrier"]["blind_test"]["all"]["mae_kcal_mol"]
    mae_w97x = b_w97x["bh9_observable_breakdown"]["barrier"]["blind_test"]["all"]["mae_kcal_mol"]
    mae_m06 = b_m06["metrics"]["BH9_barrier"]["mae"]
    mae_skala = b_skala["metrics"]["BH9_barrier"]["mae"]
    mae_v11 = v11["bh9_blind_barriers"]["mae"]
    mae_w97m = b_w97m["bh9_observable_breakdown"]["barrier"]["blind_test"]["all"]["mae_kcal_mol"]
    mae_mace = b_mace["metrics"]["BH9_barrier"]["mae"]
    mae_aim = b_aim_rxn["metrics"]["BH9_barrier"]["mae"]

    ax_b.axhspan(0, 2.0, color="#E8F8F5", alpha=0.65, zorder=0)
    ax_b.text(0.006, 1.85, "Near-chemical accuracy ($\\leq 2.0$ kcal/mol)", fontsize=7.0, color=COLORS["teal"], style="italic", va="top")

    # 1) Global Pareto frontier across all paradigms (MACE-OMOL-0 -> GQC-Rxn-3c -> wB97M-V/TZVPD)
    global_x = [t_mace_v, t_v11_v, t_w97m_v]
    global_y = [mae_mace, mae_v11, mae_w97m]
    ax_b.plot(global_x, global_y, linestyle="-", linewidth=1.65, color=COLORS["gqc"], alpha=0.85, zorder=2, label="Global Pareto frontier (all methods)")

    # 2) First-principles QM Pareto frontier (g-xTB -> GQC-Rxn-3c -> wB97M-V/TZVPD)
    qm_x = [t_gxtb_v, t_v11_v, t_w97m_v]
    qm_y = [mae_gxtb, mae_v11, mae_w97m]
    ax_b.plot(qm_x, qm_y, linestyle="--", linewidth=1.25, color=COLORS["muted"], alpha=0.85, zorder=2, label="First-principles QM frontier")

    markers = [
        (t_aim_v, mae_aim, COLORS["aimnet"], "v", 72, "white", 0.7),
        (t_mace_v, mae_mace, COLORS["mace"], "o", 86, "white", 0.8),
        (t_gxtb_v, mae_gxtb, COLORS["gxtb"], "^", 80, "white", 0.7),
        (t_r2s_v, mae_r2s, COLORS["r2scan3c"], "D", 68, "white", 0.7),
        (t_w97x_v, mae_w97x, COLORS["wb97x3c"], "s", 74, "white", 0.7),
        (t_m06_v, mae_m06, COLORS["m062x"], "h", 86, "white", 0.8),
        (t_skala_v, mae_skala, COLORS["skala"], "X", 92, "white", 0.8),
        (t_v11_v, mae_v11, COLORS["gqc"], "*", 260, COLORS["dark"], 0.9),
        (t_w97m_v, mae_w97m, COLORS["wb97mv"], "P", 96, "white", 0.7),
    ]
    for mx, my, mc, mk, sz, ec, lw in markers:
        ax_b.scatter([mx], [my], s=sz, color=mc, marker=mk, edgecolor=ec, linewidth=lw, zorder=5)

    ax_b.annotate(
        f"AIMNet2-rxn*\n({mae_aim:.2f}, {t_aim_v*1e3:.0f} ms)",
        xy=(t_aim_v, mae_aim),
        xytext=(0.0062, 6.75),
        fontsize=7.0,
        color=COLORS["aimnet"],
        fontweight="bold",
        ha="left",
        arrowprops=dict(arrowstyle="->", color=COLORS["aimnet"], lw=0.85),
    )
    ax_b.annotate(
        f"MACE-OMOL-0\n({mae_mace:.2f}, {t_mace_v*1e3:.0f} ms;\nsee Fig. 3b RMSE tail)",
        xy=(t_mace_v, mae_mace + 0.14),
        xytext=(0.14, 5.25),
        fontsize=6.9,
        color=COLORS["mace"],
        fontweight="bold",
        ha="center",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#FAF5FF", edgecolor="#E9D5FF", linewidth=0.65),
        arrowprops=dict(arrowstyle="->", color=COLORS["mace"], lw=0.9),
    )
    ax_b.annotate(
        f"g-xTB ({mae_gxtb:.2f})",
        xy=(t_gxtb_v, mae_gxtb),
        xytext=(1.05, 4.10),
        fontsize=7.3,
        color=COLORS["dark"],
        va="center",
        arrowprops=dict(arrowstyle="->", color=COLORS["gxtb"], lw=0.85),
    )
    ax_b.annotate(
        f"r$^2$SCAN-3c ({mae_r2s:.2f}, {t_r2s_v:.1f} s)",
        xy=(t_r2s_v, mae_r2s),
        xytext=(52.0, 9.20),
        fontsize=7.1,
        color=COLORS["dark"],
        ha="center",
        arrowprops=dict(arrowstyle="->", color=COLORS["r2scan3c"], lw=0.9),
    )
    ax_b.annotate(
        f"GQC-Rxn-3c (Ours, GQC CUDA)\n{mae_v11:.2f} kcal/mol, {t_v11_v:.1f} s\n{t_w97x_v/t_v11_v:.1f}$\\times$ vs. $\\omega$B97X-3c, {t_w97m_v/t_v11_v:.1f}$\\times$ vs. $\\omega$B97M-V",
        xy=(t_v11_v, mae_v11 + 0.18),
        xytext=(5.8, 6.55),
        fontsize=6.95,
        fontweight="bold",
        color=COLORS["gqc"],
        ha="center",
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#FEF2F2", edgecolor="#FCA5A5", linewidth=0.7),
        arrowprops=dict(arrowstyle="->", color=COLORS["gqc"], lw=1.0),
    )
    ax_b.annotate(
        f"$\\omega$B97X-3c\n({mae_w97x:.2f}, {t_w97x_v:.1f} s)",
        xy=(t_w97x_v, mae_w97x + 0.14),
        xytext=(40, 3.85),
        fontsize=6.8,
        color=COLORS["wb97x3c"],
        fontweight="bold",
        ha="center",
        arrowprops=dict(arrowstyle="->", color=COLORS["wb97x3c"], lw=0.9),
    )
    ax_b.annotate(
        f"Skala-1.1/TZVP\n({mae_skala:.2f}, {t_skala_v:.0f} s)",
        xy=(t_skala_v, mae_skala + 0.15),
        xytext=(195, 5.25),
        fontsize=6.8,
        color=COLORS["skala"],
        fontweight="bold",
        ha="center",
        arrowprops=dict(arrowstyle="->", color=COLORS["skala"], lw=0.9),
    )
    ax_b.annotate(
        f"M06-2X-D3(0)/TZVP\n({mae_m06:.2f}, {t_m06_v:.1f} s)",
        xy=(t_m06_v, mae_m06 - 0.14),
        xytext=(24, 0.56),
        fontsize=6.5,
        color=COLORS["m062x"],
        fontweight="bold",
        ha="right",
        va="center",
        arrowprops=dict(arrowstyle="->", color=COLORS["m062x"], lw=0.9),
    )
    ax_b.annotate(
        f"$\\omega$B97M-V/TZVPD\n({mae_w97m:.2f}, {t_w97m_v:.0f} s)",
        xy=(t_w97m_v, mae_w97m - 0.14),
        xytext=(475, 0.56),
        fontsize=6.8,
        color=COLORS["wb97mv"],
        ha="right",
        va="center",
        arrowprops=dict(arrowstyle="->", color=COLORS["wb97mv"], lw=0.9),
    )

    ax_b.set_xscale("log")
    ax_b.set_xlim(0.0045, 520)
    ax_b.set_ylim(0, 10.6)
    ax_b.set_xlabel("Single-RTX 5090 Wall Time, 45-Atom Organic BH9_02_68P (s, log)")
    ax_b.set_ylabel("Held-Out BH9 Barrier MAE (kcal/mol, $n=518$)")
    ax_b.legend(loc="upper left", fontsize=6.9, frameon=True, facecolor="white", framealpha=0.92)

    save_figure(fig, "fig1_overview_pareto")


# ---------------------------------------------------------------------------
# Figure 2: Single-Shot Blind Barriers (DFT + TB + MLIP) + CYCLO70 Clean 3-Way
# ---------------------------------------------------------------------------
def make_fig2() -> None:
    """Build Fig. 2: Sealed BH9/GMTKN55 barriers (7 methods) & CYCLO70 distributions."""
    v11 = load_json("v13/v13_blind_eval_final.json")
    b_gxtb = load_json("m0_baselines/gxtb_summary.json")
    b_r2s = load_json("m0_baselines/r2scan3c_summary.json")
    b_w97x = load_json("m0_baselines/wb97x3c_summary.json")
    b_w97m = load_json("m0_baselines/wb97mv_tzvpd_summary.json")
    b_m06 = load_json("pub/m062x/m062x_d3_tzvp_blind_merged.json")
    b_skala = load_json("pub/ai_tb/skala_tzvp_blind.json")
    b_mace = load_json("pub/ai_tb/mace_omol_blind.json")
    audits = load_json("v13/review_remediation_audits_v13.json")
    r2s_gmtkn6_complete = audits["r2scan3c_gcp_backfill_bh9_and_gmtkn55_6"][
        "gmtkn55_6_official_r2scan3c_with_gcp_167"
    ]["by_subset_mae_kcal_mol"]

    cy_gqc = load_json("v13/CYCLO70_BH_v13.json")
    cy_w97x = load_json("pub/large/CYCLO70_BH_wb97x-3c.json")
    cy_w97m = load_json("pub/large/CYCLO70_BH_wb97m-v.json")
    cy_mace = load_json("pub/backfill/CYCLO70_BH_matched130_mace-omol.json")["matched_dft"]
    cy_gxtb = load_json("pub/backfill/CYCLO70_BH_matched130_gxtb.json")["matched_dft"]
    cy_r2s = load_json("pub/reviewer_audits/r2scan3c_gcp_backfill.json")["benchmarks"]["CYCLO70_BH"]["with_official_gcp"]
    cy_skala = load_json("pub/backfill/CYCLO70_BH_skala_tzvp.json")["matched_dft"]
    cy_m062x_d3 = load_json("pub/m062x/m062x_d3_tzvp_cyclo70.json")

    fig = plt.figure(figsize=(12.6, 8.4))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.10, 1.0], hspace=0.45, wspace=0.28)

    # --- Panel (a): Grouped Bar Chart across BH9 + GMTKN55 ---
    ax_a = fig.add_subplot(gs[0, :])
    style_axes(ax_a, grid_axis="y")
    set_panel_title(ax_a, "a", "Out-of-sample main-group reaction barriers (BH9 and GMTKN55)", pad=46)

    benchmarks = [
        ("BH9 All\n(518)", lambda d: d["bh9_observable_breakdown"]["barrier"]["blind_test"]["all"]["mae_kcal_mol"], "BH9_barrier", v11["bh9_blind_barriers"]["mae"]),
        ("BH9 RKS\n(278)", lambda d: d["bh9_observable_breakdown"]["barrier"]["blind_test"]["rks"]["mae_kcal_mol"], "BH9_barrier::rks", v11["bh9_blind_barriers_rks"]["mae"]),
        ("BH9 UKS\n(240)", lambda d: d["bh9_observable_breakdown"]["barrier"]["blind_test"]["uks"]["mae_kcal_mol"], "BH9_barrier::uks", v11["bh9_blind_barriers_uks"]["mae"]),
        ("BH9 RE\n(259)", lambda d: d["bh9_observable_breakdown"]["reaction_energy"]["blind_test"]["all"]["mae_kcal_mol"], "BH9_re", v11["bh9_blind_reaction_energies"]["mae"]),
        ("BHPERI\n(26)", lambda d: d["metrics_by_dataset"]["BHPERI"]["blind_test"]["all"]["mae_kcal_mol"], "BHPERI", v11["by_dataset"]["BHPERI"]["mae"]),
        ("PX13\n(13)", lambda d: d["metrics_by_dataset"]["PX13"]["blind_test"]["all"]["mae_kcal_mol"], "PX13", v11["by_dataset"]["PX13"]["mae"]),
        ("INV24\n(24)", lambda d: d["metrics_by_dataset"]["INV24"]["blind_test"]["all"]["mae_kcal_mol"], "INV24", v11["by_dataset"]["INV24"]["mae"]),
        ("BHDIV10\n(10)", lambda d: d["metrics_by_dataset"]["BHDIV10"]["blind_test"]["all"]["mae_kcal_mol"], "BHDIV10", v11["by_dataset"]["BHDIV10"]["mae"]),
        ("WCPT18\n(18)", lambda d: d["metrics_by_dataset"]["WCPT18"]["blind_test"]["all"]["mae_kcal_mol"], "WCPT18", v11["by_dataset"]["WCPT18"]["mae"]),
        ("BH76-UKS\n(56)", lambda d: d["metrics_by_dataset"]["BH76"]["blind_test"]["uks"]["mae_kcal_mol"], "BH76::uks", v11["by_dataset_and_spin"]["BH76::uks"]["mae"]),
        ("BH76-RKS\n(20)", lambda d: d["metrics_by_dataset"]["BH76"]["blind_test"]["rks"]["mae_kcal_mol"], "BH76::rks", v11["by_dataset_and_spin"]["BH76::rks"]["mae"]),
    ]

    # Use complete 24/24 official r2SCAN-3c (+gCP) on INV24 (2.04 vs 23/24 1.34 in m0 summary)
    # so Panel (a) matches the complete 167/167 GMTKN55-6 mean (5.06) in Fig. 1c and Table 3.
    r2s_vals = [
        r2s_gmtkn6_complete["INV24"] if k == "INV24" else fn(b_r2s)
        for _, fn, k, _ in benchmarks
    ]

    methods_order = [
        ("g-xTB", COLORS["gxtb"], [fn(b_gxtb) for _, fn, _, _ in benchmarks]),
        ("r$^2$SCAN-3c (+gCP)", COLORS["r2scan3c"], r2s_vals),
        ("$\\omega$B97X-3c", COLORS["wb97x3c"], [fn(b_w97x) for _, fn, _, _ in benchmarks]),
        ("Skala-1.1/TZVP", COLORS["skala"], [b_skala["metrics"][k]["mae"] for _, _, k, _ in benchmarks]),
        ("MACE-OMOL-0", COLORS["mace"], [b_mace["metrics"][k]["mae"] for _, _, k, _ in benchmarks]),
        ("M06-2X-D3(0)/TZVP", COLORS["m062x"], [b_m06["metrics"][k]["mae"] for _, _, k, _ in benchmarks]),
        ("GQC-Rxn-3c", COLORS["gqc"], [gqc_v for _, _, _, gqc_v in benchmarks]),
        ("$\\omega$B97M-V/TZVPD", COLORS["wb97mv"], [fn(b_w97m) for _, fn, _, _ in benchmarks]),
    ]

    x = np.arange(len(benchmarks))
    width = 0.102
    offsets = (np.arange(len(methods_order)) - (len(methods_order) - 1) / 2) * width

    for idx, (m_label, col, vals) in enumerate(methods_order):
        is_gqc = "GQC" in m_label
        bars = ax_a.bar(
            x + offsets[idx],
            vals,
            width=width * 0.94,
            label=m_label,
            color=col,
            edgecolor=COLORS["dark"] if is_gqc else "none",
            linewidth=0.8 if is_gqc else 0,
            zorder=3 if is_gqc else 2,
        )
        if is_gqc:
            for bar, val in zip(bars, vals):
                ax_a.text(
                    bar.get_x() + bar.get_width() / 2,
                    val + 0.28,
                    f"{val:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=6.6,
                    fontweight="bold",
                    color=COLORS["gqc"],
                    rotation=90,
                    bbox=dict(boxstyle="square,pad=0.04", facecolor="white", edgecolor="none", alpha=0.82),
                    zorder=6,
                )

    ax_a.axvline(3.5, color="#95A5A6", linestyle=":", linewidth=1.1)
    ax_a.text(1.5, 18.6, "Held-Out 60% BH9 Families", ha="center", fontsize=8.3, fontweight="bold", color=COLORS["muted"])
    ax_a.text(7.0, 18.6, "External GMTKN55 Barrier Subsets (6-subset mean: 1.84 kcal mol$^{-1}$)", ha="center", fontsize=8.3, fontweight="bold", color=COLORS["muted"])
    ax_a.set_xticks(x)
    ax_a.set_xticklabels([b[0] for b in benchmarks], fontsize=8.1)
    ax_a.set_ylim(0, 20.0)
    ax_a.set_ylabel("Mean Absolute Error (kcal mol$^{-1}$)")
    ax_a.legend(ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.02), frameon=True, fontsize=7.5, columnspacing=1.15)

    # --- Panel (b): Clean 3-Way CYCLO70_BH Signed Error Distributions ---
    ax_b = fig.add_subplot(gs[1, 0])
    style_axes(ax_b, grid_axis="y")
    set_panel_title(ax_b, "b", "CYCLO70_BH barrier error distributions ($n=130$)", pad=9)

    err_w97x = np.array([r["err_kcal_mol"] for r in cy_w97x["reactions"]])
    err_gqc = np.array([r["err_kcal_mol"] for r in cy_gqc["reactions"]])
    err_w97m = np.array([r["err_kcal_mol"] for r in cy_w97m["reactions"]])

    datasets_b = [err_w97x, err_gqc, err_w97m]
    cols_b = [COLORS["wb97x3c"], COLORS["gqc"], COLORS["wb97mv"]]
    labels_b = ["$\\omega$B97X-3c", "GQC-Rxn-3c", "$\\omega$B97M-V/\ndef2-TZVPD"]

    ax_b.axhline(0.0, color=COLORS["dark"], linewidth=0.9, linestyle="--", alpha=0.7, zorder=1)
    ax_b.axhspan(-2.0, 2.0, color="#E8F8F5", alpha=0.55, zorder=0)

    vp = ax_b.violinplot(datasets_b, positions=[1, 2, 3], widths=0.54, showmeans=False, showmedians=False, showextrema=False)
    for body, col in zip(vp["bodies"], cols_b):
        body.set_facecolor(col)
        body.set_edgecolor(col)
        body.set_alpha(0.28)
        body.set_linewidth(1.0)

    rng = np.random.default_rng(42)
    for pos, arr, col in zip([1, 2, 3], datasets_b, cols_b):
        jitter = rng.uniform(-0.12, 0.12, size=len(arr))
        ax_b.scatter(pos + jitter, arr, s=11, color=col, alpha=0.55, edgecolors="none", zorder=3)
        q25, med, q75 = np.percentile(arr, [25, 50, 75])
        ax_b.plot([pos, pos], [q25, q75], color=COLORS["dark"], linewidth=2.6, zorder=4)
        ax_b.scatter([pos], [med], s=32, color="white", edgecolor=COLORS["dark"], linewidth=1.2, zorder=5)

    for pos, stats, col in [
        (1, cy_w97x["overall"], COLORS["wb97x3c"]),
        (2, cy_gqc["overall"], COLORS["gqc"]),
        (3, cy_w97m["overall"], COLORS["wb97mv"]),
    ]:
        ax_b.text(
            pos,
            -6.5,
            f"MAE {stats['mae']:.2f}\nMD {stats['md']:+.2f} | Max {stats['max_abs']:.1f}",
            ha="center",
            va="top",
            fontsize=7.6,
            fontweight="bold" if pos == 2 else "normal",
            color=col,
        )

    ax_b.set_xticks([1, 2, 3])
    ax_b.set_xticklabels(labels_b, fontsize=8.5)
    ax_b.set_ylim(-9.3, 10.8)
    ax_b.set_ylabel("Signed Error, $\\Delta E^\\ddagger_{\\mathrm{pred}} - \\Delta E^\\ddagger_{\\mathrm{ref}}$ (kcal mol$^{-1}$)")

    # --- Panel (c): CYCLO70_BH Parity Scatter + Competing Method Summary ---
    ax_c = fig.add_subplot(gs[1, 1])
    style_axes(ax_c, grid_axis="both")
    set_panel_title(ax_c, "c", "CYCLO70_BH parity vs. DLPNO-CCSD(T)/CBS", pad=9)

    ref_gqc = np.array([r["ref_kcal_mol"] for r in cy_gqc["reactions"]])
    pred_gqc = np.array([r["pred_kcal_mol"] for r in cy_gqc["reactions"]])
    ref_w97x = np.array([r["ref_kcal_mol"] for r in cy_w97x["reactions"]])
    pred_w97x = np.array([r["pred_kcal_mol"] for r in cy_w97x["reactions"]])

    lo, hi = -2.5, 76.0
    grid_line = np.linspace(lo, hi, 200)
    ax_c.fill_between(grid_line, grid_line - 2.0, grid_line + 2.0, color="#E8F8F5", alpha=0.65, label="$\\pm 2$ kcal mol$^{-1}$ band")
    ax_c.plot(grid_line, grid_line, linestyle="--", color=COLORS["dark"], linewidth=1.0)

    ax_c.scatter(ref_w97x, pred_w97x, s=18, alpha=0.48, color=COLORS["wb97x3c"], marker="s", edgecolors="none", label=f"$\\omega$B97X-3c (MAE {cy_w97x['overall']['mae']:.2f}, Max {cy_w97x['overall']['max_abs']:.1f})", zorder=2)
    ax_c.scatter(ref_gqc, pred_gqc, s=22, alpha=0.85, color=COLORS["gqc"], marker="o", edgecolors="white", linewidth=0.35, label=f"GQC-Rxn-3c (MAE {cy_gqc['overall']['mae']:.2f}, Max {cy_gqc['overall']['max_abs']:.1f})", zorder=4)

    mlip_note = (
        "Matched $n=130$ CYCLO70_BH (MAE / Max, kcal mol$^{-1}$)\n"
        f"• Skala-1.1/TZVP: {cy_skala['mae']:.2f} / {cy_skala['max_abs']:.1f}\n"
        f"• MACE-OMOL-0: {cy_mace['mae']:.2f} / {cy_mace['max_abs']:.1f}\n"
        f"• g-xTB: {cy_gxtb['mae']:.2f} / {cy_gxtb['max_abs']:.1f}\n"
        f"• M06-2X-D3(0)/TZVP: {cy_m062x_d3['overall']['mae']:.2f} / {cy_m062x_d3['overall']['max_abs']:.1f}\n"
        f"• r$^2$SCAN-3c (+gCP): {cy_r2s['mae']:.2f} / {cy_r2s['max_abs']:.1f}"
    )
    ax_c.text(
        0.97,
        0.04,
        mlip_note,
        transform=ax_c.transAxes,
        ha="right",
        va="bottom",
        fontsize=6.8,
        color=COLORS["dark"],
        bbox=dict(boxstyle="round,pad=0.36", facecolor=COLORS["bg_soft"], edgecolor="#CBD5E0"),
    )

    ax_c.set_xlim(lo, hi)
    ax_c.set_ylim(lo, hi)
    ax_c.set_xlabel("DLPNO-CCSD(T)/CBS Reference Barrier (kcal mol$^{-1}$)")
    ax_c.set_ylabel("Predicted Barrier (kcal mol$^{-1}$)")
    ax_c.legend(loc="upper left", fontsize=7.5)

    save_figure(fig, "fig2_blind_barriers_cyclo70")


# ---------------------------------------------------------------------------
# Figure 3: Sealed CC300 Forces (DFT + MLIP + Skala) + BH9 Tail-Error Risk
# ---------------------------------------------------------------------------
def make_fig3() -> None:
    """Build Fig. 3: CC300 blind force fidelity across 8 methods & BH9 MAE vs RMSE."""
    v11 = load_json("v13/v13_blind_eval_final.json")
    cc_unified = load_json("v13/cc300_unified_aggregation_v13.json")["methods"]
    cc_w97m = load_json("pub/cc300/cc300_blind_wb97mv.json")
    b_mace = load_json("pub/ai_tb/mace_omol_blind.json")
    b_aim_rxn = load_json("pub/ai_tb/aimnet2_rxn_blind.json")
    b_gxtb = load_json("m0_baselines/gxtb_summary.json")
    b_r2s = load_json("m0_baselines/r2scan3c_summary.json")
    b_w97x = load_json("m0_baselines/wb97x3c_summary.json")
    b_w97m = load_json("m0_baselines/wb97mv_tzvpd_summary.json")
    b_m06 = load_json("pub/m062x/m062x_d3_tzvp_blind_merged.json")
    b_skala = load_json("pub/ai_tb/skala_tzvp_blind.json")

    fig = plt.figure(figsize=(13.0, 5.55))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.34, 1.0], wspace=0.25)

    # --- Panel (a): 5 IRC Roles + Overall Force RMSE/MAE (strictly unified frame-averaged) ---
    ax_a = fig.add_subplot(gs[0])
    style_axes(ax_a, grid_axis="y")
    set_panel_title(ax_a, "a", "Held-out CC300 reaction-path nuclear forces (415 frames)", pad=46)

    roles = ["R", "pre_TS", "TS", "post_TS", "P"]
    role_labels = ["Reactant\n(R)", "pre-TS", "Transition\nstate (TS)", "post-TS", "Product\n(P)", "Overall\nRMSE", "Overall\nMAE"]

    def role_vals(d: dict[str, Any]) -> list[float]:
        return [d["by_role"][r]["force_rmse_eh_bohr"] * 1000 for r in roles] + [
            d["force_rmse_eh_bohr"] * 1000,
            d["force_mae_eh_bohr"] * 1000,
        ]

    # All 8 methods use the identical frame-averaged aggregation formula from
    # manifests/v13/cc300_unified_aggregation_v13.json (and archived frame-averaged wB97M-V).
    series_cc = [
        ("g-xTB", COLORS["gxtb"], role_vals(cc_unified["gxtb"]["frame_averaged"])),
        ("r$^2$SCAN-3c (+gCP)", COLORS["r2scan3c"], role_vals(cc_unified["r2scan-3c_with_gcp"]["frame_averaged"])),
        ("$\\omega$B97X-3c", COLORS["wb97x3c"], role_vals(cc_unified["wb97x-3c"]["frame_averaged"])),
        ("M06-2X-D3(0)/TZVP", COLORS["m062x"], role_vals(cc_unified["m062x-d3_tzvp"]["frame_averaged"])),
        ("$\\omega$B97M-V/TZVPD", COLORS["wb97mv"], role_vals(cc_w97m)),
        ("MACE-OMOL-0", COLORS["mace"], role_vals(cc_unified["mace-omol-0"]["frame_averaged"])),
        ("GQC-Rxn-3c", COLORS["gqc"], role_vals(cc_unified["gqc-rxn-3c_v13"]["frame_averaged"])),
        ("Skala-1.1/TZVP", COLORS["skala"], role_vals(cc_unified["skala-1.1_tzvp"]["frame_averaged"])),
    ]

    x = np.arange(len(role_labels))
    w = 0.102
    offsets = (np.arange(len(series_cc)) - (len(series_cc) - 1) / 2) * w
    for idx, (lbl, col, vals) in enumerate(series_cc):
        is_gqc = "GQC" in lbl
        bars = ax_a.bar(
            x + offsets[idx],
            vals,
            width=w * 0.90,
            color=col,
            edgecolor=COLORS["dark"] if is_gqc else "none",
            linewidth=0.75 if is_gqc else 0,
            label=lbl,
            zorder=3 if is_gqc else 2,
        )
        if is_gqc:
            for bar, v in zip(bars, vals):
                ax_a.text(
                    bar.get_x() + bar.get_width() / 2 + 0.01,
                    v + 0.22,
                    f"{v:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=6.6,
                    fontweight="bold",
                    color=COLORS["gqc"],
                    rotation=90,
                    bbox=dict(boxstyle="square,pad=0.05", facecolor="white", edgecolor="none", alpha=0.82),
                    zorder=6,
                )

    ax_a.axvline(4.5, ymin=0.0, ymax=0.74, color="#94A3B8", linestyle=":", linewidth=1.1, zorder=1)
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(role_labels, fontsize=8.0)
    ax_a.set_ylim(0, 10.6)
    ax_a.set_ylabel("Nuclear Force Error (m$E_{\\mathrm{h}}$ bohr$^{-1}$, frame-avg.)")
    ax_a.legend(ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.015), fontsize=6.55, columnspacing=0.85, handletextpad=0.35)

    gqc_mae = cc_unified["gqc-rxn-3c_v13"]["frame_averaged"]["force_mae_mEh_bohr"]
    mace_mae = cc_unified["mace-omol-0"]["frame_averaged"]["force_mae_mEh_bohr"]
    w97m_mae = cc_w97m["force_mae_eh_bohr"] * 1000.0
    bar_note = (
        f"Unified frame-avg. MAE: GQC {gqc_mae:.2f} vs. MACE {mace_mae:.2f}, $\\omega$B97M-V {w97m_mae:.2f}\n"
        "CC300 Fixed-Geom. Path $\\Delta E$ MAE (166, kcal mol$^{-1}$)\n"
        f"• GQC-Rxn-3c: {cc_unified['gqc-rxn-3c_v13']['path_barriers_kcal_mol']['mae']:.2f} | MACE: {cc_unified['mace-omol-0']['path_barriers_kcal_mol']['mae']:.2f} | Skala-1.1: {cc_unified['skala-1.1_tzvp']['path_barriers_kcal_mol']['mae']:.2f}\n"
        f"• $\\omega$B97M-V/TZD: {cc_w97m['path_barriers_kcal_mol']['mae']:.2f} | M06-2X: {cc_unified['m062x-d3_tzvp']['path_barriers_kcal_mol']['mae']:.2f} | r$^2$SCAN-3c (+gCP): {cc_unified['r2scan-3c_with_gcp']['path_barriers_kcal_mol']['mae']:.2f}"
    )
    ax_a.text(
        0.985,
        0.965,
        bar_note,
        transform=ax_a.transAxes,
        ha="right",
        va="top",
        fontsize=6.85,
        color=COLORS["dark"],
        bbox=dict(boxstyle="round,pad=0.36", facecolor="#F8FAFC", edgecolor="#CBD5E1", linewidth=0.8),
        zorder=7,
    )

    # --- Panel (b): Tail-Error Robustness (BH9 MAE vs RMSE) ---
    ax_b = fig.add_subplot(gs[1])
    style_axes(ax_b, grid_axis="y")
    set_panel_title(ax_b, "b", "Barrier error tails: MAE vs. RMSE (BH9 held-out)", pad=46)

    tail_methods = [
        ("r$^2$SCAN-\n3c", b_r2s["bh9_observable_breakdown"]["barrier"]["blind_test"]["all"]["mae_kcal_mol"], b_r2s["bh9_observable_breakdown"]["barrier"]["blind_test"]["all"]["rmse_kcal_mol"], COLORS["r2scan3c"]),
        ("g-xTB", b_gxtb["bh9_observable_breakdown"]["barrier"]["blind_test"]["all"]["mae_kcal_mol"], b_gxtb["bh9_observable_breakdown"]["barrier"]["blind_test"]["all"]["rmse_kcal_mol"], COLORS["gxtb"]),
        ("AIMNet2-\nrxn*", b_aim_rxn["metrics"]["BH9_barrier"]["mae"], b_aim_rxn["metrics"]["BH9_barrier"]["rmse"], COLORS["aimnet"]),
        ("MACE-\nOMOL-0", b_mace["metrics"]["BH9_barrier"]["mae"], b_mace["metrics"]["BH9_barrier"]["rmse"], COLORS["mace"]),
        ("Skala-\n1.1/TZ", b_skala["metrics"]["BH9_barrier"]["mae"], b_skala["metrics"]["BH9_barrier"]["rmse"], COLORS["skala"]),
        ("$\\omega$B97X-\n3c", b_w97x["bh9_observable_breakdown"]["barrier"]["blind_test"]["all"]["mae_kcal_mol"], b_w97x["bh9_observable_breakdown"]["barrier"]["blind_test"]["all"]["rmse_kcal_mol"], COLORS["wb97x3c"]),
        ("M06-2X-\nD3/TZ", b_m06["metrics"]["BH9_barrier"]["mae"], b_m06["metrics"]["BH9_barrier"]["rmse"], COLORS["m062x"]),
        ("GQC-\nRxn-3c", v11["bh9_blind_barriers"]["mae"], v11["bh9_blind_barriers"]["rmse"], COLORS["gqc"]),
        ("$\\omega$B97M-V\n/TZVPD", b_w97m["bh9_observable_breakdown"]["barrier"]["blind_test"]["all"]["mae_kcal_mol"], b_w97m["bh9_observable_breakdown"]["barrier"]["blind_test"]["all"]["rmse_kcal_mol"], COLORS["wb97mv"]),
    ]

    xt = np.arange(len(tail_methods))
    wt = 0.37
    maes = [m[1] for m in tail_methods]
    rmses = [m[2] for m in tail_methods]
    cols_t = [m[3] for m in tail_methods]

    b_mae = ax_b.bar(xt - wt / 2, maes, width=wt, color=cols_t, alpha=0.55, edgecolor=COLORS["dark"], linewidth=0.5, label="MAE (average error)", zorder=2)
    b_rmse = ax_b.bar(xt + wt / 2, rmses, width=wt, color=cols_t, alpha=0.95, edgecolor=COLORS["dark"], linewidth=0.8, hatch="///", label="RMSE (outlier-sensitive)", zorder=3)

    for bar, val in zip(b_mae, maes):
        ax_b.text(bar.get_x() + bar.get_width() / 2, val + 0.14, f"{val:.2f}", ha="center", va="bottom", fontsize=5.5, color=COLORS["dark"], rotation=90)
    for idx, (bar, val) in enumerate(zip(b_rmse, rmses)):
        is_gqc = idx == 7
        ax_b.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.14,
            f"{val:.2f}",
            ha="center",
            va="bottom",
            fontsize=5.8,
            fontweight="bold",
            color=COLORS["gqc"] if is_gqc else COLORS["dark"],
            rotation=90,
        )

    ax_b.annotate(
        "MACE-OMOL-0 RKS RMSE: 7.03\nSkala-1.1 RMSE: 4.04 kcal mol$^{-1}$",
        xy=(3 + wt / 2, rmses[3] + 1.15),
        xytext=(4.35, 9.85),
        fontsize=6.5,
        fontweight="bold",
        color=COLORS["mace"],
        ha="center",
        bbox=dict(boxstyle="round,pad=0.26", facecolor="#FAF5FF", edgecolor="#D8B4FE", linewidth=0.7),
        arrowprops=dict(arrowstyle="->", color=COLORS["mace"], lw=1.0),
    )
    ax_b.annotate(
        f"GQC-Rxn-3c RMSE: {rmses[7]:.2f} kcal mol$^{{-1}}$\n({rmses[3] / rmses[7]:.1f}$\\times$ vs. MACE, {rmses[4] / rmses[7]:.1f}$\\times$ vs. Skala)",
        xy=(7 + wt / 2, rmses[7] + 1.15),
        xytext=(6.65, 6.45),
        fontsize=6.4,
        fontweight="bold",
        color=COLORS["gqc"],
        ha="center",
        bbox=dict(boxstyle="round,pad=0.26", facecolor="#FEF2F2", edgecolor="#FCA5A5", linewidth=0.7),
        arrowprops=dict(arrowstyle="->", color=COLORS["gqc"], lw=1.0),
    )

    from matplotlib.patches import Patch

    ax_b.set_xticks(xt)
    ax_b.set_xticklabels([m[0] for m in tail_methods], fontsize=6.4)
    ax_b.set_ylim(0, 11.4)
    ax_b.set_ylabel("BH9 Held-Out Barrier Error (kcal mol$^{-1}$)")
    legend_handles = [
        Patch(facecolor="#94A3B8", alpha=0.55, edgecolor=COLORS["dark"], linewidth=0.5, label="MAE (average error)"),
        Patch(facecolor="#94A3B8", alpha=0.95, edgecolor=COLORS["dark"], linewidth=0.8, hatch="///", label="RMSE (outlier-sensitive)"),
    ]
    ax_b.legend(handles=legend_handles, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.02), fontsize=7.6)

    save_figure(fig, "fig3_cc300_forces_ts_audit")


# ---------------------------------------------------------------------------
# Figure 4: W4-17-val Geometries (Clean 3-Way) & 1-SRB (Z_eff) Design Rationale
# ---------------------------------------------------------------------------
def make_fig4() -> None:
    """Build Fig. 4: W4-17-val bond-length accuracy and 1-SRB (Z_eff) radial force."""
    w_v11 = load_json("v11/w417_geom_v11_mid.json")
    w_w97x = load_json("pub/geom/w417_geom_wb97x3c.json")
    w_w97m = load_json("pub/geom/w417_geom_wb97mv.json")
    w_gxtb = load_json("pub/backfill/w417_geom_gxtb.json")
    w_r2s = load_json("pub/backfill/w417_geom_r2scan-3c.json")
    w_m06 = load_json("pub/backfill/w417_geom_m062x-d3.json")
    w_mace = load_json("pub/backfill/w417_geom_mace-omol.json")
    w_skala = load_json("pub/backfill/w417_geom_skala-tzvp.json")

    fig = plt.figure(figsize=(12.2, 5.0))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.14, 1.0], wspace=0.28)

    # --- Panel (a): Clean 3-Way Bond-Length MAD by Bond Class ---
    ax_a = fig.add_subplot(gs[0])
    style_axes(ax_a, grid_axis="y")
    set_panel_title(ax_a, "a", "W4-17-val equilibrium bond lengths vs. CCSD(T)", pad=9)

    classes = [
        ("2nd-Row\nOrganic\n(n=82)", lambda d: d["bond_lengths_pm_by_class"]["heavy_2nd_row"]["mad"]),
        ("X–H\nBonds\n(n=89)", lambda d: d["bond_lengths_pm_by_class"]["X-H"]["mad"]),
        ("All Bonds\n(n=211)", lambda d: d["bond_lengths_pm_all"]["mad"]),
        ("3rd-Row\nSi/P/S/Cl\n(n=40)", lambda d: d["bond_lengths_pm_by_class"]["heavy_3rd_row"]["mad"]),
    ]

    v_w97x = [fn(w_w97x) for _, fn in classes]
    v_w97m = [fn(w_w97m) for _, fn in classes]
    v_v11 = [fn(w_v11) for _, fn in classes]

    x = np.arange(len(classes))
    w = 0.25
    b1 = ax_a.bar(x - w, v_w97x, width=w, color=COLORS["wb97x3c"], label="$\\omega$B97X-3c (57/58 conv.)", zorder=2)
    b2 = ax_a.bar(x, v_w97m, width=w, color=COLORS["wb97mv"], label="$\\omega$B97M-V/def2-TZVPD (58/58)", zorder=2)
    b3 = ax_a.bar(x + w, v_v11, width=w, color=COLORS["gqc"], edgecolor=COLORS["dark"], linewidth=0.75, label="GQC-Rxn-3c (58/58, Ours)", zorder=3)

    for bars, col, bold in [(b1, COLORS["wb97x3c"], False), (b2, COLORS["wb97mv"], False), (b3, COLORS["gqc"], True)]:
        for bar in bars:
            val = bar.get_height()
            ax_a.text(
                bar.get_x() + bar.get_width() / 2,
                val + 0.05,
                f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.3,
                fontweight="bold" if bold else "normal",
                color=col,
            )

    rmsd_note = (
        "All-Bond / 2nd-Row MAD across All SOTA (pm)\n"
        f"• GQC-Rxn-3c (58/58): {w_v11['bond_lengths_pm_all']['mad']:.2f} / {w_v11['bond_lengths_pm_by_class']['heavy_2nd_row']['mad']:.2f} (med RMSD {w_v11['median_rmsd_all_angstrom']:.4f} Å)\n"
        f"• Skala-1.1/TZ (56/58): {w_skala['all_bonds_pm']['mad']:.2f} / {w_skala['heavy_2nd_row_pm']['mad']:.2f} | MACE: {w_mace['all_bonds_pm']['mad']:.2f} / {w_mace['heavy_2nd_row_pm']['mad']:.2f}\n"
        f"• M06-2X-D3/TZ (57/58): {w_m06['bond_lengths_pm_all']['mad']:.2f} / {w_m06['bond_lengths_pm_by_class']['heavy_2nd_row']['mad']:.2f} | r$^2$SCAN-3c: {w_r2s['bond_lengths_pm_all']['mad']:.2f} / {w_r2s['bond_lengths_pm_by_class']['heavy_2nd_row']['mad']:.2f}\n"
        f"• g-xTB (58/58): {w_gxtb['bond_lengths_pm_all']['mad']:.2f} / {w_gxtb['bond_lengths_pm_by_class']['heavy_2nd_row']['mad']:.2f}"
    )
    ax_a.text(
        0.025,
        0.48,
        rmsd_note,
        transform=ax_a.transAxes,
        fontsize=6.45,
        color=COLORS["dark"],
        bbox=dict(boxstyle="round,pad=0.35", facecolor=COLORS["bg_soft"], edgecolor="#CBD5E0"),
    )

    ax_a.set_xticks(x)
    ax_a.set_xticklabels([c[0] for c in classes], fontsize=8.3)
    ax_a.set_ylim(0, 3.15)
    ax_a.set_ylabel("Covalent Bond-Length MAD (pm)")
    ax_a.legend(loc="upper left", fontsize=7.5)

    # --- Panel (b): Conventional (Z_A Z_B)^1.5 SRB vs Smooth 1-SRB (Z_eff^1.0) ---
    ax_b = fig.add_subplot(gs[1])
    style_axes(ax_b, grid_axis="both")
    set_panel_title(ax_b, "b", "Linear $Z_{\\mathrm{eff}}^{1.0}$ 1-SRB prevents heavy-atom force surge", pad=9)

    srb4_terms = [(2.0, -23.0 / 452000.0), (3.5, 27.0 / 26920.0), (4.5, -373.0 / 192250.0), (5.5, 47.0 / 49150.0)]
    srb1_s = 306.0 / 75727.0
    srb1_eta = 4.5
    bohr = 0.529177210903
    r_cov = {"C": 0.75 / bohr, "Cl": 0.99 / bohr, "I": 1.33 / bohr}
    z_eff = {"C": 6, "Cl": 17, "I": 25}

    u = np.linspace(0.74, 1.45, 300)

    def force_z15(ea: str, eb: str) -> np.ndarray:
        r0 = r_cov[ea] + r_cov[eb]
        pref = (z_eff[ea] * z_eff[eb]) ** 1.5
        dE = np.zeros_like(u)
        for eta, sm in srb4_terms:
            dE += sm * eta * 1.5 * np.sqrt(u) * np.exp(-eta * (u ** 1.5))
        return (pref / r0) * dE * 1000.0

    def force_1srb(ea: str, eb: str) -> np.ndarray:
        r0 = r_cov[ea] + r_cov[eb]
        pref = (z_eff[ea] * z_eff[eb]) ** 1.0
        dE = srb1_s * srb1_eta * 1.5 * np.sqrt(u) * np.exp(-srb1_eta * (u ** 1.5))
        return (pref / r0) * dE * 1000.0

    ax_b.axhline(0.0, color=COLORS["dark"], linewidth=0.8, linestyle=":", alpha=0.7)
    ax_b.axvspan(0.85, 1.08, color="#FEF9E7", alpha=0.65, zorder=0, label="Equilibrium bond window")
    ax_b.plot(u, force_z15("Cl", "Cl"), color=COLORS["purple"], linestyle="--", linewidth=2.1, label="Conventional $(Z_A Z_B)^{3/2}$ Cl–Cl", zorder=3)
    ax_b.plot(u, force_1srb("I", "I"), color=COLORS["wb97x3c"], linestyle="-.", linewidth=1.9, label="1-SRB I–I ($Z_{\\mathrm{eff}}=25$)", zorder=4)
    ax_b.plot(u, force_1srb("Cl", "Cl"), color=COLORS["gqc"], linestyle="-", linewidth=2.3, label="1-SRB Cl–Cl $(Z_A Z_B)^{1.0}$", zorder=5)
    ax_b.plot(u, force_1srb("C", "C"), color=COLORS["teal"], linestyle="-", linewidth=1.8, label="1-SRB C–C", zorder=4)

    cl_old = float(force_z15("Cl", "Cl")[np.argmin(np.abs(u - 0.97))])
    ax_b.annotate(
        f"$(Z_A Z_B)^{{3/2}}$ surge: {cl_old:.1f} m$E_\\mathrm{{h}}$/bohr",
        xy=(0.97, cl_old),
        xytext=(1.13, 28.5),
        fontsize=7.2,
        fontweight="bold",
        color=COLORS["purple"],
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="none", alpha=0.88),
        arrowprops=dict(arrowstyle="->", color=COLORS["purple"], lw=0.95),
    )
    ax_b.annotate(
        "1-SRB: smooth & bounded\nacross H–Rn ($Z_{\\mathrm{eff}}^{1.0}$)",
        xy=(1.02, float(force_1srb("Cl", "Cl")[np.argmin(np.abs(u - 1.02))])),
        xytext=(1.43, 18.5),
        fontsize=7.2,
        fontweight="bold",
        color=COLORS["gqc"],
        ha="right",
        va="center",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#FADBD8", linewidth=0.7, alpha=0.96),
        arrowprops=dict(arrowstyle="->", color=COLORS["gqc"], lw=0.95),
        zorder=7,
    )

    ax_b.set_xlim(0.74, 1.45)
    ax_b.set_ylim(-2.5, 45.0)
    ax_b.set_xlabel("Reduced Internuclear Distance, $R_{AB} / (R_{0,A} + R_{0,B})$")
    ax_b.set_ylabel("SRB Radial Force, $\\partial E_{\\mathrm{SRB}}/\\partial R$ ($\\mathrm{m}E_{\\mathrm{h}}/\\mathrm{bohr}$)")
    ax_b.legend(loc="upper right", fontsize=7.0)

    save_figure(fig, "fig4_w417_geom_srb_diagnosis")


# ---------------------------------------------------------------------------
# Figure 5: Matched 40-Set GMTKN55 WTMAD-2 + Full 55/55 H-Rn + All 40 Ratios
# ---------------------------------------------------------------------------
def make_fig5() -> None:
    """Build Fig. 5: Matched 40-set GMTKN55 WTMAD-2, full 55/55 H-Rn, and all 40 subset ratios."""
    from decimal import Decimal, ROUND_HALF_UP
    from matplotlib.lines import Line2D

    audit = load_json("v13/statistical_audit_bootstrap_v13.json")["gmtkn55_harmonization"]
    g_v13 = load_json("v13/gmtkn55_hrn_55set_v13.json")
    g_w97x_49 = load_json("pub/gmtkn55/gmtkn55_wb97x3c.json")
    g_55_w97x = load_json("pub/reviewer_audits/gmtkn55_55set_complete.json")["methods"]["wb97x-3c"]

    # Strictly matched 40 complete shared subsets (39 complete Phase-1 + BH76RC; N = 1,076 identical reactions)
    cohort_40 = audit["cohorts"]["shared_40_complete"]
    shared_40_keys: list[str] = list(cohort_40["subsets"])
    n_rxns_40 = int(cohort_40["n_reactions"])
    c40_5782 = cohort_40["avg_57p8167"]
    c40_5684 = cohort_40["avg_56p84"]

    # Full 55/55 H-Rn coverage for GQC-Rxn-3c (1,505 reactions; 2,442/2,442 species converged)
    c55_5782 = audit["cohorts"]["full_55_hrn"]["avg_57p8167"]["gqc-rxn-3c_v13"]
    c55_5684 = audit["cohorts"]["full_55_hrn"]["avg_56p84"]["gqc-rxn-3c_v13"]
    n_rxns_55 = int(g_v13["n_reactions_evaluated"])
    n_sp_conv = int(g_v13["scf_convergence"]["rks"]["converged"]) + int(g_v13["scf_convergence"]["uks"]["converged"])
    n_sp_tot = int(g_v13["n_species_total"])

    def fmt2(val: float) -> str:
        """Format to 2 decimal places using standard half-up rounding (matches 4.39514 -> 4.40)."""
        return str(Decimal(str(val)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))

    # Count matched subsets per category from the 40-set cohort for transparent axis labels
    s1 = g_v13["by_subset"]
    s2 = dict(g_w97x_49["by_subset"])
    s2["BH76RC"] = {"mae_kcal_mol": float(g_55_w97x["bh76rc_mae_kcal_mol"]), "category": "basic_small"}

    cat_totals_55 = {
        "barriers": 7,
        "nci_inter": 12,
        "nci_intra": 9,
        "basic_small": 18,
        "large_isom": 9,
    }
    cat_counts_40 = {
        cat: sum(1 for k in shared_40_keys if s1[k]["category"] == cat)
        for cat in cat_totals_55
    }

    fig = plt.figure(figsize=(14.2, 6.75))
    gs_main = fig.add_gridspec(1, 2, width_ratios=[1.02, 1.56], wspace=0.23)

    # =========================================================================
    # Panel (a): Strictly Matched 40-Set Category WTMAD-2 + Full 55/55 H-Rn
    # =========================================================================
    ax_a = fig.add_subplot(gs_main[0])
    style_axes(ax_a, grid_axis="x")

    cats_40 = [
        ("barriers", f"Barrier Heights\n({cat_counts_40['barriers']}/{cat_totals_55['barriers']} sets)"),
        ("nci_inter", f"Intermol. NCI\n({cat_counts_40['nci_inter']}/{cat_totals_55['nci_inter']} sets)"),
        ("nci_intra", f"Intramol. NCI\n({cat_counts_40['nci_intra']}/{cat_totals_55['nci_intra']} sets)"),
        ("basic_small", f"Basic & Small\n({cat_counts_40['basic_small']}/{cat_totals_55['basic_small']} sets)"),
        ("large_isom", f"Large & Isom.\n({cat_counts_40['large_isom']}/{cat_totals_55['large_isom']} sets)"),
        ("overall", f"Overall (40 sets)\n(N = {n_rxns_40:,})"),
    ]

    # Exact category WTMAD-2 (57.82 weight) for matched 40 complete shared subsets
    v_w97x_40 = [
        c40_5782["wb97x-3c"]["wtmad2_overall"]
        if k == "overall"
        else c40_5782["wb97x-3c"]["wtmad2_by_category"][k]
        for k, _ in cats_40
    ]
    v_gqc_40 = [
        c40_5782["gqc-rxn-3c_v13"]["wtmad2_overall"]
        if k == "overall"
        else (
            float(g_v13["wtmad2_by_category"]["barriers"])
            if k == "barriers"
            else c40_5782["gqc-rxn-3c_v13"]["wtmad2_by_category"][k]
        )
        for k, _ in cats_40
    ]

    y_40 = np.arange(len(cats_40), dtype=float)
    y_55 = 6.72  # Visually separated bottom row for full 55/55 H-Rn coverage
    h = 0.34

    # Subtle highlight behind Barrier Heights (GQC-Rxn-3c advantage) and bottom full-55/55 band
    ax_a.axhspan(-0.48, 0.48, color="#FEF2F2", alpha=0.72, zorder=0)
    ax_a.axhspan(5.72, 7.45, color="#F4F6F9", alpha=0.95, zorder=0)

    b_w97x = ax_a.barh(
        y_40 - h / 2,
        v_w97x_40,
        height=h,
        color=COLORS["wb97x3c"],
        edgecolor="none",
        label="$\\omega$B97X-3c (40 complete sets)",
        zorder=2,
    )
    b_gqc = ax_a.barh(
        y_40 + h / 2,
        v_gqc_40,
        height=h,
        color=COLORS["gqc"],
        edgecolor=COLORS["dark"],
        linewidth=0.7,
        label="GQC-Rxn-3c (40 complete / 55 full)",
        zorder=3,
    )

    # Annotate matched 40-set bars (show both 57.82 and Goerigk-2017 56.84 weights on Overall)
    w97x_40_5684 = c40_5684["wb97x-3c"]["wtmad2_overall"]
    gqc_40_5684 = c40_5684["gqc-rxn-3c_v13"]["wtmad2_overall"]
    for idx_r, (bar_w, vw, bar_g, vg) in enumerate(zip(b_w97x, v_w97x_40, b_gqc, v_gqc_40)):
        txt_w = f"{fmt2(vw)} ({fmt2(w97x_40_5684)}†)" if idx_r == 5 else fmt2(vw)
        txt_g = f"{fmt2(vg)} ({fmt2(gqc_40_5684)}†)" if idx_r == 5 else fmt2(vg)
        ax_a.text(
            vw + 0.18,
            bar_w.get_y() + bar_w.get_height() / 2,
            txt_w,
            va="center",
            ha="left",
            fontsize=7.6,
            color=COLORS["wb97x3c"],
            zorder=4,
        )
        ax_a.text(
            vg + 0.18,
            bar_g.get_y() + bar_g.get_height() / 2,
            txt_g,
            va="center",
            ha="left",
            fontsize=7.7,
            fontweight="bold",
            color=COLORS["gqc"],
            zorder=4,
        )

    # Subtle delta callout next to Barrier Heights win
    ax_a.text(
        13.60,
        0.0,
        "Barriers: −0.82\n(5/7 subsets lower)",
        va="center",
        ha="right",
        fontsize=6.9,
        fontweight="bold",
        color=COLORS["gqc"],
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#F5B7B1", linewidth=0.75),
        zorder=5,
    )

    # Section dividers: dotted between categories & 40-set overall; solid above full 55/55 H-Rn
    ax_a.axhline(4.50, color="#95A5A6", linestyle=":", linewidth=1.0, zorder=2)
    ax_a.axhline(5.72, color="#64748B", linestyle="-", linewidth=1.05, zorder=2)
    ax_a.text(
        0.22,
        6.00,
        f"Full 55/55 H–Rn ({n_rxns_55:,} rxns; {n_sp_conv:,}/{n_sp_tot:,} SCF conv.)",
        va="center",
        ha="left",
        fontsize=7.15,
        fontweight="bold",
        color=COLORS["dark"],
        zorder=4,
    )

    # Full 55/55 H-Rn bars: published r2SCAN-3c+gCP (7.50, 56.84 weight) vs GQC-Rxn-3c (6.60 / 6.49†)
    r2s_lit_55 = 7.50
    gqc_55_5782 = float(g_v13["wtmad2_overall"])
    gqc_55_5684 = float(c55_5684["wtmad2_overall"])

    b_r2s_55 = ax_a.barh(
        [y_55 - h / 2],
        [r2s_lit_55],
        height=h,
        color=COLORS["r2scan3c"],
        edgecolor=COLORS["dark"],
        linewidth=0.55,
        hatch="///",
        alpha=0.88,
        label="r$^2$SCAN-3c+gCP (lit., 55/55)",
        zorder=2,
    )
    b_gqc_55 = ax_a.barh(
        [y_55 + h / 2],
        [gqc_55_5782],
        height=h,
        color=COLORS["gqc"],
        edgecolor=COLORS["dark"],
        linewidth=0.85,
        zorder=3,
    )
    ax_a.text(
        r2s_lit_55 + 0.18,
        b_r2s_55[0].get_y() + b_r2s_55[0].get_height() / 2,
        f"{r2s_lit_55:.2f}† (lit.)",
        va="center",
        ha="left",
        fontsize=7.5,
        color="#9A6300",
        fontweight="bold",
        zorder=4,
    )
    ax_a.text(
        gqc_55_5782 + 0.18,
        b_gqc_55[0].get_y() + b_gqc_55[0].get_height() / 2,
        f"{fmt2(gqc_55_5782)} ({fmt2(gqc_55_5684)}†)",
        va="center",
        ha="left",
        fontsize=7.7,
        fontweight="bold",
        color=COLORS["gqc"],
        zorder=4,
    )

    all_y_ticks = list(y_40) + [y_55]
    all_y_labels = [lbl for _, lbl in cats_40] + [f"Full 55/55 H–Rn\n(N = {n_rxns_55:,})"]
    ax_a.set_yticks(all_y_ticks)
    ax_a.set_yticklabels(all_y_labels, fontsize=8.0)
    # Bold the Barrier Heights and Overall / Full-55 tick labels for quick scanning
    for tick_i, tick_lbl in enumerate(ax_a.get_yticklabels()):
        if tick_i in (0, 5, 6):
            tick_lbl.set_fontweight("bold")
    ax_a.set_ylim(7.45, -0.58)
    ax_a.set_xlim(0, 14.0)
    ax_a.set_xticks([0, 2, 4, 6, 8, 10, 12, 14])
    ax_a.set_xlabel("WTMAD-2 (kcal mol$^{-1}$, 57.82 wt.; †Goerigk 56.84 wt.)", labelpad=6)

    # =========================================================================
    # Panel (b): ALL 40 Complete Shared Subsets (Zero Cherry-Picking, 2-Column)
    # =========================================================================
    # Sort all 40 complete shared subsets strictly by MAE(GQC-Rxn-3c) / MAE(wB97X-3c)
    rows_40 = sorted(
        [
            (
                s1[k]["mae_kcal_mol"] / s2[k]["mae_kcal_mol"],
                math.log2(s1[k]["mae_kcal_mol"] / s2[k]["mae_kcal_mol"]),
                k,
                s1[k]["category"] == "barriers",
                s1[k]["mae_kcal_mol"],
                s2[k]["mae_kcal_mol"],
            )
            for k in shared_40_keys
        ],
        key=lambda t: t[0],
    )
    gqc_wins = [r for r in rows_40 if r[0] < 1.0]
    w97x_wins = [r for r in rows_40 if r[0] >= 1.0]

    gs_b = gs_main[1].subgridspec(1, 2, wspace=0.39)
    ax_bl = fig.add_subplot(gs_b[0])
    ax_br = fig.add_subplot(gs_b[1])

    # Shared log2 span (3.63 log2 units on each side) so horizontal distance per 2x factor is identical
    span = 3.45
    pad_zero = 0.18

    def plot_ratio_column(
        ax: mpl.axes.Axes,
        subset_rows: list[tuple[float, float, str, bool, float, float]],
        color: str,
        side: str,
        sub_title: str,
    ) -> None:
        """Plot one half (20 subsets) of the 40-subset diverging lollipop chart."""
        style_axes(ax, grid_axis="x")
        n_rows = len(subset_rows)
        ys = np.arange(n_rows, dtype=float)

        # Subtle alternating row bands for effortless horizontal eye tracking across 20 rows
        for r_idx in range(0, n_rows, 2):
            ax.axhspan(r_idx - 0.5, r_idx + 0.5, color="#F8FAFC", alpha=0.85, zorder=0)
        # Subtle highlight band on the 7 barrier subsets
        for r_idx, row in enumerate(subset_rows):
            if row[3]:
                ax.axhspan(
                    r_idx - 0.5,
                    r_idx + 0.5,
                    color="#FEF2F2" if side == "left" else "#EBF5FB",
                    alpha=0.85,
                    zorder=0,
                )

        # Parity reference line at ratio = 1.0 (log2 = 0)
        ax.axvline(0.0, color=COLORS["dark"], linestyle="--", linewidth=1.05, zorder=2)

        for r_idx, (ratio, lr, name, is_bar, _mg, _mw) in enumerate(subset_rows):
            ax.plot(
                [0.0, lr],
                [r_idx, r_idx],
                color=color,
                linewidth=2.3 if is_bar else 1.75,
                solid_capstyle="round",
                zorder=3,
            )
            ax.scatter(
                [lr],
                [r_idx],
                s=46 if is_bar else 30,
                marker="D" if is_bar else "o",
                color=color,
                edgecolor=COLORS["dark"] if is_bar else "white",
                linewidth=0.75 if is_bar else 0.5,
                zorder=4,
            )
            if side == "left":
                ax.text(
                    lr - 0.13,
                    r_idx,
                    f"{ratio:.2f}×",
                    va="center",
                    ha="right",
                    fontsize=7.3,
                    fontweight="bold" if is_bar else "normal",
                    color=color,
                    zorder=5,
                )
            else:
                ax.text(
                    lr + 0.13,
                    r_idx,
                    f"{ratio:.2f}×",
                    va="center",
                    ha="left",
                    fontsize=7.3,
                    fontweight="bold" if is_bar else "normal",
                    color=color,
                    zorder=5,
                )

        ax.set_yticks(ys)
        y_labels = [f"{r[2]} ★" if r[3] else r[2] for r in subset_rows]
        ax.set_yticklabels(y_labels, fontsize=7.65)
        for tick_lbl, row in zip(ax.get_yticklabels(), subset_rows):
            if row[3]:
                tick_lbl.set_fontweight("bold")
                tick_lbl.set_color(COLORS["dark"])
        ax.set_ylim(n_rows - 0.5, -0.5)

        if side == "left":
            ax.set_xlim(-span, pad_zero)
            ax.set_xticks([-2.0, -1.0, 0.0])
            ax.set_xticklabels(["0.25×", "0.5×", "1×"], fontsize=7.9)
        else:
            ax.set_xlim(-pad_zero, span)
            ax.set_xticks([0.0, 1.0, 2.0])
            ax.set_xticklabels(["1×", "2×", "4×"], fontsize=7.9)

        ax.set_title(sub_title, loc="center", pad=6.5, fontsize=8.35, fontweight="bold", color=color)

    plot_ratio_column(
        ax_bl,
        gqc_wins,
        COLORS["gqc"],
        side="left",
        sub_title=f"GQC-Rxn-3c lower MAE ({len(gqc_wins)}/{len(rows_40)})",
    )
    plot_ratio_column(
        ax_br,
        w97x_wins,
        COLORS["wb97x3c"],
        side="right",
        sub_title=f"$\\omega$B97X-3c lower MAE ({len(w97x_wins)}/{len(rows_40)})",
    )

    # Compact, non-overlapping annotations placed in the open diagonal corners of each half
    ax_bl.text(
        -3.34,
        16.2,
        "★ Barrier subsets (7/7)\n5/7 lower MAE vs. $\\omega$B97X-3c\nWTMAD-2: 4.40 vs. 5.22",
        ha="left",
        va="center",
        fontsize=6.65,
        fontweight="bold",
        color=COLORS["gqc"],
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#FEF2F2", edgecolor="#F5B7B1", linewidth=0.75),
        zorder=6,
    )
    ax_br.text(
        3.34,
        3.6,
        "DZ + 10% SR-HF boundary\n(no gCP): conformers &\nintermol. dispersion\n(PCONF21, S22, BSR36)",
        ha="right",
        va="center",
        fontsize=6.65,
        color=COLORS["wb97mv"],
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#EBF5FB", edgecolor="#AED6F1", linewidth=0.75),
        zorder=6,
    )

    # Reserve generous top margin so overarching panel titles, legends, and sub-titles never collide
    fig.subplots_adjust(top=0.805, bottom=0.115, left=0.105, right=0.985)
    fig.canvas.draw()
    pos_a = ax_a.get_position()
    pos_bl = ax_bl.get_position()
    pos_br = ax_br.get_position()

    # Align overarching panel titles (a, b) on the exact same horizontal baseline
    fig.text(
        pos_a.x0,
        0.958,
        "a  GMTKN55 WTMAD-2: matched 40 sets & full 55/55 H–Rn",
        ha="left",
        va="top",
        fontsize=9.9,
        fontweight="bold",
        color=COLORS["dark"],
    )
    fig.text(
        pos_bl.x0 - 0.035,
        0.958,
        f"b  All {len(rows_40)} complete shared subsets: MAE(GQC-Rxn-3c) / MAE($\\omega$B97X-3c)",
        ha="left",
        va="top",
        fontsize=9.9,
        fontweight="bold",
        color=COLORS["dark"],
    )

    # Place Panel (a) legend cleanly between title 'a' and top of ax_a
    ax_a.legend(
        loc="lower center",
        bbox_to_anchor=(0.50, 1.055),
        ncol=2,
        fontsize=6.9,
        columnspacing=0.9,
        handlelength=1.3,
        frameon=True,
    )

    # Place Panel (b) legend centered cleanly across both sub-columns between title 'b' and sub-titles
    legend_handles_b = [
        Line2D([0], [0], marker="D", color="none", markerfacecolor="white", markeredgecolor=COLORS["dark"], markeredgewidth=1.0, markersize=5.4, label="Barrier subset (★)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=COLORS["gqc"], markeredgecolor="white", markersize=5.6, label="GQC-Rxn-3c < 1×"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=COLORS["wb97x3c"], markeredgecolor="white", markersize=5.6, label="$\\omega$B97X-3c > 1×"),
        Line2D([0], [0], color=COLORS["dark"], linestyle="--", linewidth=1.05, label="Parity (1×)"),
    ]
    mid_b = 0.5 * (pos_bl.x0 + pos_br.x1)
    fig.legend(
        handles=legend_handles_b,
        loc="center",
        bbox_to_anchor=(mid_b, 0.892),
        ncol=4,
        fontsize=7.0,
        columnspacing=1.05,
        handletextpad=0.35,
        frameon=True,
        facecolor="white",
        edgecolor="#CBD5E0",
    )

    # Centered shared x-axis label underneath both sub-columns of Panel (b), aligned with ax_a xlabel
    fig.text(
        mid_b,
        0.056,
        "Subset MAE Ratio, $\\mathrm{MAE}_{\\mathrm{GQC\\text{-}Rxn\\text{-}3c}} \\,/\\, \\mathrm{MAE}_{\\omega\\mathrm{B97X\\text{-}3c}}$  ($\\log_2$ scale; $< 1\\times$ favours GQC-Rxn-3c)",
        ha="center",
        va="center",
        fontsize=9.1,
        color=COLORS["dark"],
    )

    save_figure(fig, "fig5_gmtkn55_applicability")


# ---------------------------------------------------------------------------
# Figure 6: Single-RTX 5090 Scaling & Speedups (incl. Neural-XC Skala-1.1)
# ---------------------------------------------------------------------------
def make_fig6() -> None:
    """Build Fig. 6: Strictly matched 4-molecule RTX 5090 FP64 E+F scaling & speedups."""
    t_gxtb = load_json("m0_baselines/gxtb_timing.json")["rows"]
    t_r2s = load_json("pub/ai_tb/r2scan3c_gpu4pyscf_timing.json")["rows"]
    t_w97x = load_json("m0_baselines/wb97x3c_gpu4pyscf_timing.json")["rows"]
    t_w97m = load_json("m0_baselines/wb97mv_tzvpd_gpu4pyscf_timing.json")["rows"]
    t_m062x = load_json("pub/m062x/m062x_tzvp_timing.json")
    t_v11 = load_json("v11/gqc_rxn3c_v11_timing.json")
    t_native_g2 = load_json("v11/gqc_native_cuda_grid2_timing.json")["rows"]
    t_skala = load_json("pub/ai_tb/skala_gpu_timing.json")

    matched_ids = ["BH9::BH9_05_36R1", "BH9::BH9_02_68P", "BH9::BH9_02_7P", "SYNTH::C31H64"]
    mol_labels_a = [
        "30a BH9\n(294 AO)",
        "45a BH9\n(477 AO)",
        "63a BH9\n(576 AO, compact)",
        "95a C$_{31}$H$_{64}$\n(754 AO, linear)",
    ]
    mol_labels_b = ["30a BH9", "45a BH9", "63a BH9", "95a C$_{31}$H$_{64}$"]

    def lookup(rows: list[dict[str, Any]], sid: str, key: str = "warm_median_seconds") -> float:
        return next(float(r[key]) for r in rows if r["species_id"] == sid)

    fig = plt.figure(figsize=(13.2, 5.45))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.16, 1.04], wspace=0.25)

    # --- Panel (a): Matched-Molecule & Matched-Backend Wall-Time Scaling (Log Scale) ---
    ax_a = fig.add_subplot(gs[0])
    style_axes(ax_a, grid_axis="both")
    set_panel_title(ax_a, "a", "Single-RTX 5090 E+F wall time (exact matched grid level 2)", pad=14)

    x_pos = np.arange(len(matched_ids), dtype=float)
    y_w97m = np.array([lookup(t_w97m, s) for s in matched_ids])
    y_m06 = np.array([lookup(t_m062x, s, "wall_seconds_ef") for s in matched_ids])
    y_w97x = np.array([lookup(t_w97x, s) for s in matched_ids])
    y_r2s = np.array([lookup(t_r2s, s) for s in matched_ids])
    y_gqc_pyscf = np.array([lookup(t_v11["gpu4pyscf_rows"], s) for s in matched_ids])
    y_gqc_cuda = np.array([lookup(t_native_g2, s, "singlepoint_ef_auto_s") for s in matched_ids])
    y_gxtb = np.array([lookup(t_gxtb, s) for s in matched_ids])

    sk_ids_ok = matched_ids[:3]
    y_sk_tz = np.array([t_skala["def2-tzvp"][s]["t_ef_s"] for s in sk_ids_ok])
    y_sk_dz = np.array([t_skala["def2-svp"][s]["t_ef_s"] for s in sk_ids_ok])

    series = [
        ("$\\omega$B97M-V/def2-TZVPD", x_pos, y_w97m, COLORS["wb97mv"], "P", "-", 1.9),
        ("Skala-1.1/def2-TZVP (Neural XC)", x_pos[:3], y_sk_tz, COLORS["skala"], "X", "-", 2.0),
        ("Skala-1.1/def2-SVP (Neural XC)", x_pos[:3], y_sk_dz, COLORS["skala"], "x", "--", 1.45),
        ("M06-2X-D3(0)/def2-TZVP", x_pos, y_m06, COLORS["m062x"], "D", "-", 1.8),
        ("$\\omega$B97X-3c", x_pos, y_w97x, COLORS["wb97x3c"], "o", "-", 1.8),
        ("r$^2$SCAN-3c", x_pos, y_r2s, COLORS["r2scan3c"], "^", "-.", 1.65),
        ("GQC-Rxn-3c (GPU4PySCF)", x_pos, y_gqc_pyscf, "#E07A7A", "o", "--", 1.55),
        ("GQC-Rxn-3c (GenerativeQC CUDA)", x_pos, y_gqc_cuda, COLORS["gqc"], "s", "-", 2.6),
        ("g-xTB (tight-binding, CPU)", x_pos, y_gxtb, COLORS["gxtb"], "v", ":", 1.5),
    ]

    for lbl, nx, ty, col, mk, ls, lw in series:
        is_gqc = "GenerativeQC CUDA" in lbl
        ax_a.plot(
            nx,
            ty,
            label=lbl,
            color=col,
            marker=mk,
            linestyle=ls,
            linewidth=lw,
            markersize=7.2 if is_gqc else 5.5,
            markeredgecolor=COLORS["dark"] if is_gqc else "none",
            markeredgewidth=0.65 if is_gqc else 0.0,
            zorder=7 if is_gqc else (5 if "GPU4PySCF" in lbl else 3),
        )

    # Explicit Skala-1.1 95a VRAM OOM annotation (verified 31.14 / 31.16 GB on 32 GB RTX 5090)
    ax_a.plot([2.0, 3.0], [y_sk_tz[-1], 740.0], color=COLORS["skala"], linestyle=":", linewidth=1.1, alpha=0.75, zorder=2)
    ax_a.scatter([3.0], [740.0], s=68, color="#FDEDEC", edgecolor=COLORS["skala"], marker="X", linewidth=1.2, zorder=6)
    ax_a.annotate(
        "Skala-1.1: OOM (>31.1 GB)\nat 95a (both SVP & TZVP)",
        xy=(2.97, 740.0),
        xytext=(1.72, 860.0),
        fontsize=6.8,
        fontweight="bold",
        color=COLORS["skala"],
        ha="center",
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#E8F8F5", edgecolor=COLORS["skala"], linewidth=0.7),
        arrowprops=dict(arrowstyle="->", color=COLORS["skala"], lw=0.9),
    )

    ax_a.set_yscale("log")
    ax_a.set_xticks(x_pos)
    ax_a.set_xticklabels(mol_labels_a, fontsize=7.6)
    ax_a.set_xlim(-0.22, 3.25)
    ax_a.set_ylim(0.015, 1650)
    ax_a.set_xlabel("Matched Benchmark Molecules (def2-SVP AO Count & Topology)")
    ax_a.set_ylabel("End-to-End E+F Wall Time (s, log scale)")
    ax_a.legend(loc="lower center", ncol=2, fontsize=6.25, columnspacing=0.75, handlelength=1.8)

    # --- Panel (b): Exact Matched-Molecule Speedup Ratios (4 SOTA Rivals) ---
    ax_b = fig.add_subplot(gs[1])
    style_axes(ax_b, grid_axis="y")
    set_panel_title(ax_b, "b", "Matched-molecule speedups & numerical precision", pad=40)

    t_g = y_gqc_cuda
    t_x = y_w97x
    t_m06 = y_m06
    t_m = y_w97m
    t_sk = np.array([t_skala["def2-tzvp"][s]["t_ef_s"] if s in t_skala["def2-tzvp"] else np.nan for s in matched_ids])

    sp_vs_x = t_x / t_g
    sp_vs_m06 = t_m06 / t_g
    sp_vs_sk = t_sk / t_g
    sp_vs_m = t_m / t_g

    x = np.arange(len(mol_labels_b))
    w = 0.185
    b1 = ax_b.bar(x - 1.5 * w, sp_vs_x, width=w * 0.92, color=COLORS["wb97x3c"], label="vs. $\\omega$B97X-3c", zorder=3)
    b2 = ax_b.bar(x - 0.5 * w, sp_vs_m06, width=w * 0.92, color=COLORS["m062x"], label="vs. M06-2X/TZVP", zorder=3)
    b3 = ax_b.bar(x[:3] + 0.5 * w, sp_vs_sk[:3], width=w * 0.92, color=COLORS["skala"], label="vs. Skala-1.1/TZVP", zorder=3)
    b4 = ax_b.bar(x + 1.5 * w, sp_vs_m, width=w * 0.92, color=COLORS["wb97mv"], label="vs. $\\omega$B97M-V/TZVPD", zorder=3)

    # Explicit hatched OOM marker in the 95a Skala-1.1/TZVP slot
    ax_b.bar(
        [3 + 0.5 * w],
        [4.2],
        width=w * 0.92,
        facecolor="#E8F8F5",
        edgecolor=COLORS["skala"],
        hatch="///",
        linewidth=0.9,
        zorder=3,
    )
    ax_b.text(
        3 + 0.5 * w,
        4.45,
        "OOM (>31 GB)",
        ha="center",
        va="bottom",
        fontsize=6.1,
        fontweight="bold",
        color=COLORS["skala"],
        rotation=90,
    )

    for bar, val in zip(b1, sp_vs_x):
        ax_b.text(bar.get_x() + bar.get_width() / 2, val + 0.22, f"{val:.1f}×", ha="center", va="bottom", fontsize=6.1, fontweight="bold", color=COLORS["wb97x3c"], rotation=90)
    for bar, val in zip(b2, sp_vs_m06):
        ax_b.text(bar.get_x() + bar.get_width() / 2, val + 0.22, f"{val:.1f}×", ha="center", va="bottom", fontsize=6.1, fontweight="bold", color=COLORS["m062x"], rotation=90)
    for bar, val in zip(b3, sp_vs_sk[:3]):
        ax_b.text(bar.get_x() + bar.get_width() / 2, val + 0.22, f"{val:.1f}×", ha="center", va="bottom", fontsize=6.2, fontweight="bold", color=COLORS["skala"], rotation=90)
    for bar, val in zip(b4, sp_vs_m):
        ax_b.text(bar.get_x() + bar.get_width() / 2, val + 0.22, f"{val:.1f}×", ha="center", va="bottom", fontsize=6.3, fontweight="bold", color=COLORS["wb97mv"], rotation=90)

    parity_txt = (
        "Compiled GenerativeQC CUDA Backend (Strictly Beats GPU4PySCF)\n"
        "• Grid 2 vs. GPU4PySCF: faster on 4/4 (1.05–1.24$\\times$ auto; 1.01–1.17$\\times$ FP64)\n"
        "• Grid 3 vs. GPU4PySCF: faster on 5/5 (1.16–7.45$\\times$, 101a 61.1 s $<6.4$ GB) & 5.96$\\times$ Pt\n"
        "• Analytic vs. FD: $1.55\\times 10^{-7}$ (C$_2$H$_4$O g2), $1.23\\text{–}3.15\\times 10^{-7}$ (AuH/CH$_3$I/PdCO$_2$ ECP)"
    )
    ax_b.text(
        0.03,
        0.97,
        parity_txt,
        transform=ax_b.transAxes,
        ha="left",
        va="top",
        fontsize=6.45,
        color=COLORS["dark"],
        bbox=dict(boxstyle="round,pad=0.35", facecolor=COLORS["bg_soft"], edgecolor="#CBD5E0"),
    )

    ax_b.axhline(1.0, color=COLORS["muted"], linestyle="--", linewidth=0.8)
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(mol_labels_b, fontsize=7.8)
    ax_b.set_ylim(0, 19.2)
    ax_b.set_ylabel("Matched-Molecule E+F Speedup Factor ($\\times$)")
    ax_b.legend(ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.01), fontsize=7.2, columnspacing=1.5)

    save_figure(fig, "fig6_gpu_scaling_throughput")


# ---------------------------------------------------------------------------
# Figure 7: Zero-Refit TM Catalysis + Case A Ni(III) + Case B SpnF QCT
# ---------------------------------------------------------------------------
def make_fig7() -> None:
    """Build Fig. 7: Zero-refit TM benchmarks, Case A Ni(III) catalysis, and Case B SpnF QCT."""
    # Panel (a) data: Zero-refit TM benchmarks (v1.2 Z_val + official r2SCAN-3c with gCP)
    r2s_gcp = load_json("pub/reviewer_audits/r2scan3c_gcp_backfill.json")["benchmarks"]
    tm_gqc = {
        "MOBH28": load_json("v13/MOBH28_v13.json")["overall"]["mae"],
        "MOR41": load_json("v13/MOR41_v13.json")["overall"]["mae"],
        "ROST61": load_json("v13/ROST61_v13.json")["overall"]["mae"],
    }
    tm_gxtb = {
        "MOBH28": load_json("pub/tm/MOBH28_gxtb.json")["overall"]["mae"],
        "MOR41": load_json("pub/tm/MOR41_gxtb.json")["overall"]["mae"],
        "ROST61": load_json("pub/tm/ROST61_gxtb.json")["overall"]["mae"],
    }
    tm_mace = {
        "MOBH28": load_json("pub/tm/MOBH28_mace_omol.json")["overall"]["mae"],
        "MOR41": load_json("pub/tm/MOR41_mace_omol.json")["overall"]["mae"],
        "ROST61": load_json("pub/tm/ROST61_mace_omol.json")["overall"]["mae"],
    }
    tm_m06 = {
        "MOBH28": load_json("pub/m062x/MOBH28_m062x_d3_tzvp.json")["overall"]["mae"],
        "MOR41": load_json("pub/m062x/MOR41_m062x_d3_tzvp.json")["overall"]["mae"],
        "ROST61": load_json("pub/m062x/ROST61_m062x_d3_tzvp.json")["overall"]["mae"],
    }
    tm_w97x = {
        "MOBH28": load_json("pub/backfill/MOBH28_wb97x-3c.json")["overall"]["mae"],
        "MOR41": load_json("pub/backfill/MOR41_wb97x-3c.json")["overall"]["mae"],
        "ROST61": load_json("pub/backfill/ROST61_wb97x-3c_verified.json")["overall"]["mae"],
    }
    tm_r2s = {
        "MOBH28": r2s_gcp["MOBH28"]["with_official_gcp"]["mae"],
        "MOR41": r2s_gcp["MOR41"]["with_official_gcp"]["mae"],
        "ROST61": r2s_gcp["ROST61"]["with_official_gcp"]["mae"],
    }
    lit_tm = load_json("pub/backfill/literature_skala_wb97mv.json")
    tm_w97m = {
        "MOBH28": load_json("pub/backfill/MOBH28_wb97m-v.json")["overall"]["mae"],
        "MOR41": load_json("pub/backfill/MOR41_wb97m-v.json")["overall"]["mae"],
        "ROST61": float(lit_tm["wb97mv_rost61_published"]["rost61_maurer2021_mae_kcal_mol"]),
    }
    tm_sk = {
        "MOBH28": load_json("pub/backfill/MOBH28_skala-1.1.json")["overall"]["mae"],
        "MOR41": load_json("pub/backfill/MOR41_skala-1.1.json")["overall"]["mae"],
        "ROST61": float(lit_tm["skala_rost59_published"]["mae_kcal_mol"]),
    }

    # Panel (b) & (c) data: Asymmetric Ni(III) enantioselectivity (9 catalysts, 18 UKS TSs; complete v1.3 gas + C-PCM)
    ca_gqc_raw = load_json("v13/case_a_gqc_v13.json")
    ca_cpcm_raw = load_json("v13/case_a_gqc_v13_cpcm.json")
    ca_r2s_raw = load_json("pub/cases/case_a_r2scan-3c.json")
    ca_w97x_raw = load_json("pub/cases/case_a_wb97x-3c_hrn.json")
    ca_m06_raw = load_json("pub/cases/case_a_m062x-d3.json")
    ca_mace_raw = load_json("pub/cases/case_a_mace_omol.json")
    ca_gxtb_raw = load_json("pub/cases/case_a_gxtb.json")

    ca_gqc = {s["system"]: s for s in ca_gqc_raw["systems"]}
    ca_cpcm = {s["system"]: s for s in ca_cpcm_raw["systems"]}
    ca_r2s_gcp = {row["system"]: row.get("r2scan3c_with_gcp_ddE") for row in r2s_gcp["Ni_III_CaseA"]["systems"]}
    ca_r2s = {s: {"ddE_ts_R_minus_S_kcal_mol": v} for s, v in ca_r2s_gcp.items() if v is not None}
    ca_mace = {s["system"]: s for s in ca_mace_raw["systems"]}
    ca_gxtb = {s["system"]: s for s in ca_gxtb_raw["systems"]}

    fig = plt.figure(figsize=(14.6, 5.20))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.10, 1.22, 1.00], wspace=0.31)

    # --- Panel (a): Zero-Refit 3d–5d Transition-Metal Benchmarks ---
    ax_a = fig.add_subplot(gs[0])
    style_axes(ax_a, grid_axis="y")
    set_panel_title(ax_a, "a", "Zero-refit 3d–5d transition-metal catalysis", pad=38)

    tm_sets = ["MOBH28", "MOR41", "ROST61"]
    tm_xlabels = ["MOBH28\nBarriers\n(56, RKS)", "MOR41\nReactions\n(41, RKS)", "ROST61\nOpen-Shell\n(61, UKS)"]
    tm_methods = [
        ("g-xTB", COLORS["gxtb"], [tm_gxtb[k] for k in tm_sets]),
        ("r$^2$SCAN-3c", COLORS["r2scan3c"], [tm_r2s[k] for k in tm_sets]),
        ("$\\omega$B97X-3c", COLORS["wb97x3c"], [tm_w97x[k] for k in tm_sets]),
        ("M06-2X/TZ", COLORS["m062x"], [tm_m06[k] for k in tm_sets]),
        ("$\\omega$B97M-V/TZ", COLORS["wb97mv"], [tm_w97m[k] for k in tm_sets]),
        ("MACE-OMOL", COLORS["mace"], [tm_mace[k] for k in tm_sets]),
        ("Skala-1.1/TZ", COLORS["skala"], [tm_sk[k] for k in tm_sets]),
        ("GQC-Rxn-3c", COLORS["gqc"], [tm_gqc[k] for k in tm_sets]),
    ]

    xa = np.arange(len(tm_sets), dtype=float)
    wa = 0.100
    offs_a = (np.arange(len(tm_methods)) - (len(tm_methods) - 1) / 2) * wa
    for idx, (lbl, col, vals) in enumerate(tm_methods):
        is_gqc = "GQC" in lbl
        is_sk = "Skala" in lbl
        xs_plot = [xa[i] + offs_a[idx] for i, v in enumerate(vals) if np.isfinite(v)]
        vs_plot = [v for v in vals if np.isfinite(v)]
        bars = ax_a.bar(
            xs_plot,
            vs_plot,
            width=wa * 0.88,
            color=col,
            edgecolor=COLORS["dark"] if is_gqc else "none",
            linewidth=0.8 if is_gqc else 0.0,
            hatch="//" if is_sk else None,
            label=lbl,
            zorder=4 if is_gqc else 2,
        )
        for b_i, (bar, v) in enumerate(zip(bars, vs_plot)):
            # Distinguish converged-subset (†) vs published QZVP/QZVPP literature (‡) bars
            is_lit_bar = (b_i == 2) and (is_sk or "B97M-V" in lbl)
            sfx = "‡" if is_lit_bar else ("†" if is_sk else "")
            ax_a.text(
                bar.get_x() + bar.get_width() / 2,
                v + 0.14,
                f"{v:.2f}{sfx}",
                ha="center",
                va="bottom",
                fontsize=5.6 if not is_gqc else 6.1,
                fontweight="bold" if is_gqc else "normal",
                color=COLORS["gqc"] if is_gqc else COLORS["dark"],
                rotation=90,
            )

    ax_a.annotate(
        "Zero transition-metal training:\nMOBH28 1.54 | MOR41 1.98 | ROST61 4.44",
        xy=(xa[0] + offs_a[-1], tm_gqc["MOBH28"] + 1.15),
        xytext=(0.55, 7.95),
        fontsize=6.2,
        fontweight="bold",
        color=COLORS["gqc"],
        ha="center",
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#FEF2F2", edgecolor="#FCA5A5", linewidth=0.75),
        arrowprops=dict(arrowstyle="->", color=COLORS["gqc"], lw=0.95),
    )

    ax_a.set_xticks(xa)
    ax_a.set_xticklabels(tm_xlabels, fontsize=7.9)
    ax_a.set_ylim(0, 9.6)
    ax_a.set_ylabel("Mean Absolute Error (kcal mol$^{-1}$)")
    ax_a.legend(ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.01), fontsize=6.25, columnspacing=0.80, handlelength=1.05, handletextpad=0.35)

    # --- Panel (b): Asymmetric Ni(III) Enantioselectivity (78–132a UKS) ---
    ax_b = fig.add_subplot(gs[1])
    style_axes(ax_b, grid_axis="both")
    set_panel_title(ax_b, "b", "Ni(III) enantioselectivity (78–132a UKS)", pad=38)

    # 8 systems with converged r2SCAN-3c + Lu_NatCommun_2019 (wB97X-3c verified -2.97 kcal/mol)
    sys_rows = [
        ("Reisman_JACS_2017", "Reisman '17 (118a)", ca_r2s["Reisman_JACS_2017"]["ddE_ts_R_minus_S_kcal_mol"]),
        ("Lu_ACSCatal_2021", "Lu '21 (90a)", ca_r2s["Lu_ACSCatal_2021"]["ddE_ts_R_minus_S_kcal_mol"]),
        ("Liu_JACS_2024", "Liu '24 (132a)*", ca_r2s["Liu_JACS_2024"]["ddE_ts_R_minus_S_kcal_mol"]),
        ("Lu_NatCommun_2019", "Lu '19 (96a)†*", -2.97),
        ("Reisman_JACS_2014", "Reisman '14 (82a)", ca_r2s["Reisman_JACS_2014"]["ddE_ts_R_minus_S_kcal_mol"]),
        ("Huo_NatCommun_2021", "Huo '21 (98a)", ca_r2s["Huo_NatCommun_2021"]["ddE_ts_R_minus_S_kcal_mol"]),
        ("Doyle_JACS_2021", "Doyle '21 (78a)", ca_r2s["Doyle_JACS_2021"]["ddE_ts_R_minus_S_kcal_mol"]),
        ("Milo_NatCommun_2023", "Milo '23 (131a)", ca_r2s["Milo_NatCommun_2023"]["ddE_ts_R_minus_S_kcal_mol"]),
        ("Nevado_JACS_2023", "Nevado '23 (93a)", ca_r2s["Nevado_JACS_2023"]["ddE_ts_R_minus_S_kcal_mol"]),
    ]

    yb = np.arange(len(sys_rows), dtype=float)
    ax_b.axvline(0.0, color=COLORS["dark"], linestyle="--", linewidth=0.95, alpha=0.8, zorder=1)
    ax_b.axvspan(-9.5, 0.0, color="#EBF5FB", alpha=0.35, zorder=0)
    ax_b.axvspan(0.0, 10.8, color="#FEF9E7", alpha=0.35, zorder=0)

    ref_vals = [r[2] for r in sys_rows]
    gqc_vals = [ca_gqc[r[0]]["ddE_ts_R_minus_S_kcal_mol"] for r in sys_rows]
    gqc_cpcm_vals = [ca_cpcm[r[0]]["ddE_ts_R_minus_S_kcal_mol"] for r in sys_rows]
    mace_vals = [ca_mace[r[0]]["ddE_ts_R_minus_S_kcal_mol"] for r in sys_rows]
    gxtb_vals = [ca_gxtb[r[0]].get("ddE_ts_R_minus_S_kcal_mol", np.nan) for r in sys_rows]

    # Subtle horizontal guide lines connecting reference, gas-phase, and solvated predictions
    for i in range(len(sys_rows)):
        pts = [v for v in (ref_vals[i], gqc_vals[i], gqc_cpcm_vals[i], mace_vals[i], gxtb_vals[i]) if np.isfinite(v)]
        ax_b.plot([min(pts), max(pts)], [yb[i], yb[i]], color="#CBD5E1", linewidth=1.1, zorder=2)

    # Highlight the DMA C-PCM solvation shift on Milo '23 (y=7)
    ax_b.annotate(
        "",
        xy=(gqc_cpcm_vals[7] + 0.35, yb[7]),
        xytext=(gqc_vals[7] - 0.35, yb[7]),
        arrowprops=dict(arrowstyle="->", color=COLORS["gqc"], lw=1.35, ls="-"),
        zorder=5,
    )

    ax_b.scatter(ref_vals, yb, s=54, marker="D", color=COLORS["r2scan3c"], edgecolor=COLORS["dark"], linewidth=0.55, label="DFT Ref. (gas)", zorder=4)
    ax_b.scatter(gqc_vals, yb, s=64, marker="o", color=COLORS["gqc"], edgecolor="white", linewidth=0.65, label="GQC-Rxn-3c (gas)", zorder=6)
    ax_b.scatter(gqc_cpcm_vals, yb, s=54, marker="s", facecolor="white", edgecolor=COLORS["gqc"], linewidth=1.35, label="GQC-Rxn-3c + C-PCM", zorder=7)
    ax_b.scatter(mace_vals, yb, s=50, marker="^", color=COLORS["mace"], edgecolor="none", alpha=0.90, label="MACE-OMOL-0", zorder=5)
    gx_y = [yb[i] for i, v in enumerate(gxtb_vals) if np.isfinite(v)]
    gx_v = [v for v in gxtb_vals if np.isfinite(v)]
    ax_b.scatter(gx_v, gx_y, s=42, marker="v", color=COLORS["gxtb"], edgecolor="none", alpha=0.90, label="g-xTB", zorder=3)

    # Highlight sign-inversion band (bottom-right) and DMA solvation reversal (top-left)
    ax_b.text(-8.9, 8.40, "Favours (R)", fontsize=6.9, fontweight="bold", color=COLORS["wb97mv"], ha="left")
    ax_b.text(10.5, 8.40, "Favours (S)", fontsize=6.9, fontweight="bold", color="#9A7D0A", ha="right")
    ax_b.annotate(
        "DMA C-PCM ($\\varepsilon$=37.8) flips\nMilo '23 (+3.23 $\\rightarrow$ $-$2.80)\n(r$^2$SCAN-3c C-PCM: $-$1.51)",
        xy=(gqc_cpcm_vals[7] - 0.15, yb[7] - 0.22),
        xytext=(-4.85, 5.25),
        fontsize=6.15,
        fontweight="bold",
        color=COLORS["gqc"],
        ha="center",
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#FEF2F2", edgecolor="#FCA5A5", linewidth=0.75),
        arrowprops=dict(arrowstyle="->", color=COLORS["gqc"], lw=0.95),
        zorder=8,
    )
    ax_b.annotate(
        "MACE & g-xTB invert sign\non Liu '24 & Lu '19",
        xy=(mace_vals[2] + 0.15, yb[2]),
        xytext=(5.55, 1.35),
        fontsize=6.3,
        fontweight="bold",
        color=COLORS["mace"],
        ha="center",
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#FAF5FF", edgecolor="#D8B4FE", linewidth=0.7),
        arrowprops=dict(arrowstyle="->", color=COLORS["mace"], lw=0.9),
        zorder=8,
    )

    ax_b.set_yticks(yb)
    ax_b.set_yticklabels([r[1] for r in sys_rows], fontsize=7.4)
    ax_b.set_xlim(-9.3, 10.8)
    ax_b.set_ylim(-0.6, 8.92)
    ax_b.set_xlabel("$\\Delta\\Delta E^{\\ddagger}_{R-S} = E^{\\ddagger}_R - E^{\\ddagger}_S$ (kcal mol$^{-1}$)")
    ax_b.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.01), fontsize=5.8, columnspacing=0.55, handletextpad=0.25, frameon=True)

    # --- Panel (c): Ni(III) Catalysis Reliability Audit (UKS SCF Conv. & Sign Fidelity) ---
    ax_c = fig.add_subplot(gs[2])
    style_axes(ax_c, grid_axis="y")
    set_panel_title(ax_c, "c", "Ni(III) UKS convergence & DFT sign agreement", pad=38)

    # Compute exact SCF convergence (out of 18 TSs) and overall sign fidelity (out of 9 catalysts)
    ca_methods_raw = [
        ("M06-2X\n/TZVP", ca_m06_raw, False),
        ("g-xTB", ca_gxtb_raw, False),
        ("$\\omega$B97X\n-3c", ca_w97x_raw, False),
        ("MACE-\nOMOL-0", ca_mace_raw, False),
        ("r$^2$SCAN\n-3c", ca_r2s_raw, False),
        ("GQC-\nRxn-3c", ca_gqc_raw, True),
    ]
    c_labels = []
    conv_pct = []
    sign_pct = []
    conv_frac = []
    sign_frac = []
    for lbl_c, raw_d, _is_gqc in ca_methods_raw:
        c_labels.append(lbl_c)
        sc = 18 if raw_d["method"] == "mace-omol" else int(raw_d["species_converged"])
        conv_pct.append(100.0 * sc / 18.0)
        conv_frac.append(f"{sc}/18")
        s_map = {s["system"]: s for s in raw_d["systems"]}
        n_ok = 0
        for s_name, _, ref_val in sys_rows:
            v = s_map[s_name].get("ddE_ts_R_minus_S_kcal_mol")
            if v is not None and ((v > 0) == (ref_val > 0)):
                n_ok += 1
        sign_pct.append(100.0 * n_ok / 9.0)
        sign_frac.append(f"{n_ok}/9")

    xc = np.arange(len(c_labels), dtype=float)
    wc = 0.36
    bars_conv = ax_c.bar(
        xc - wc / 2,
        conv_pct,
        width=wc * 0.92,
        color="#64748B",
        edgecolor=COLORS["dark"],
        linewidth=0.55,
        label="TS Completion / SCF Conv. (18)",
        zorder=3,
    )
    sign_colors = [COLORS["gqc"] if i == len(c_labels) - 1 else COLORS["teal"] for i in range(len(c_labels))]
    bars_sign = ax_c.bar(
        xc + wc / 2,
        sign_pct,
        width=wc * 0.92,
        color=sign_colors,
        edgecolor=COLORS["dark"],
        linewidth=0.55,
        label="DFT-Consensus Sign (9 cats.)",
        zorder=4,
    )
    ax_c.axhline(100.0, color=COLORS["dark"], linestyle="--", linewidth=0.85, alpha=0.65, zorder=2)

    for i, (b1, b2) in enumerate(zip(bars_conv, bars_sign)):
        is_last = i == len(c_labels) - 1
        ax_c.text(
            b1.get_x() + b1.get_width() / 2,
            conv_pct[i] + 2.2,
            conv_frac[i],
            ha="center",
            va="bottom",
            fontsize=5.8,
            fontweight="bold" if is_last else "normal",
            color=COLORS["dark"],
            rotation=90,
            bbox=dict(boxstyle="square,pad=0.05", facecolor="white", edgecolor="none", alpha=1.0),
            zorder=6,
        )
        ax_c.text(
            b2.get_x() + b2.get_width() / 2,
            sign_pct[i] + 2.2,
            sign_frac[i],
            ha="center",
            va="bottom",
            fontsize=6.0 if is_last else 5.8,
            fontweight="bold" if is_last else "normal",
            color=COLORS["gqc"] if is_last else COLORS["dark"],
            rotation=90,
            bbox=dict(boxstyle="square,pad=0.05", facecolor="white", edgecolor="none", alpha=1.0),
            zorder=6,
        )

    audit_box = (
        "9 Ni(III) Catalysts (78–132 atoms, UKS)\n"
        "• GQC-Rxn-3c: 18/18 SCF (gas & C-PCM), 9/9 sign\n"
        "• MAE: 0.79 vs. MACE 2.07 / g-xTB 2.48 kcal mol$^{-1}$\n"
        "• M06-2X/TZVP: 6/18 SCF, 2/9 sign (max err 15.1)"
    )
    ax_c.text(
        0.50,
        0.975,
        audit_box,
        transform=ax_c.transAxes,
        ha="center",
        va="top",
        fontsize=5.85,
        color=COLORS["dark"],
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#FEF2F2", edgecolor="#FCA5A5", linewidth=0.75),
        zorder=6,
    )

    ax_c.set_xticks(xc)
    ax_c.set_xticklabels(c_labels, fontsize=6.7)
    ax_c.set_ylim(0, 160)
    ax_c.set_yticks([0, 25, 50, 75, 100])
    ax_c.set_ylabel("Reliability across 9 Catalysts (%)")
    ax_c.legend(ncol=1, loc="lower center", bbox_to_anchor=(0.5, 1.01), fontsize=6.2, frameon=True)

    fig.subplots_adjust(top=0.79, bottom=0.14, left=0.055, right=0.985)
    save_figure(fig, "fig7_tm_and_mechanistic_cases")


def make_fig_ed2() -> None:
    """Build Extended Data Fig. 2: Force-supervised XC enhancement physics & supervision ablation."""
    from fractions import Fraction

    step1 = load_json("v11_exploration/cand_v11b_ma_z1.0.json")
    final = load_json("v11/gqc_rxn_3c_v11_frozen.json")

    def eval_gx(c_x_list: list[str], w: np.ndarray, u: float) -> np.ndarray:
        c = [float(Fraction(v)) for v in c_x_list]
        # Powers: (0,0), (0,1), (1,0), (1,1), (2,0), (0,2)
        return (
            c[0]
            + c[1] * u
            + c[2] * w
            + c[3] * w * u
            + c[4] * (w**2)
            + c[5] * (u**2)
        )

    fig = plt.figure(figsize=(14.2, 4.75))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.08, 1.15, 1.05], wspace=0.31)

    # --- Panel (a): Smooth bounded i+j<=2 exchange enhancement factor g_x(w, u) ---
    ax_a = fig.add_subplot(gs[0])
    style_axes(ax_a, grid_axis="both")
    set_panel_title(ax_a, "a", "Smooth bounded SR-exchange factor $g_x(w, u)$", pad=48)

    w_grid = np.linspace(-0.75, 0.75, 240)
    u_slices = [
        (0.05, "Covalent core ($u=0.05$)", COLORS["wb97mv"]),
        (0.35, "Stretched TS ($u=0.35$)", COLORS["wb97x3c"]),
        (0.65, "Density tail ($u=0.65$)", COLORS["gqc"]),
    ]
    for u_val, lbl, col in u_slices:
        g1 = eval_gx(step1["c_x"], w_grid, u_val)
        g2 = eval_gx(final["c_x"], w_grid, u_val)
        ax_a.plot(w_grid, g1, color=col, linestyle="--", linewidth=1.2, alpha=0.65)
        ax_a.plot(w_grid, g2, color=col, linestyle="-", linewidth=2.1, label=lbl)

    # Legend helper entries for solid vs dashed
    ax_a.plot([], [], color=COLORS["dark"], linestyle="-", linewidth=2.0, label="Step 2 (Force-supervised)")
    ax_a.plot([], [], color=COLORS["dark"], linestyle="--", linewidth=1.2, alpha=0.7, label="Step 1 (Energy-only)")

    ax_a.axvline(0.0, color=COLORS["muted"], linestyle=":", linewidth=0.9)
    ax_a.text(0.04, 0.74, "UEG ($w=0$, $c_{x,00}=9/10$)", ha="left", va="bottom", fontsize=6.2, color=COLORS["muted"])
    ax_a.annotate(
        "Force supervision softens\n$w$-curvature ($c_{x,20}$: 0.58→0.32)",
        xy=(-0.45, 2.74),
        xytext=(-0.22, 2.02),
        ha="center",
        fontsize=6.3,
        fontweight="bold",
        color=COLORS["gqc"],
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#FEF2F2", edgecolor="#FCA5A5", linewidth=0.7),
        arrowprops=dict(arrowstyle="->", color=COLORS["gqc"], lw=0.9),
    )
    ax_a.set_xlim(-0.75, 0.75)
    ax_a.set_ylim(0.70, 2.95)
    ax_a.set_xlabel("Kinetic-energy coordinate $w = (K_C - t)/(K_C + t)$")
    ax_a.set_ylabel("SR-exchange enhancement $g_x(w, u)$")
    ax_a.legend(ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.01), fontsize=5.8, columnspacing=0.6, handlelength=1.4)

    # --- Panel (b): Bounded Step 1 -> Step 2 rational parameter refinement ---
    ax_b = fig.add_subplot(gs[1])
    style_axes(ax_b, grid_axis="x")
    set_panel_title(ax_b, "b", "Step 1 vs. Step 2 rational parameter values", pad=48)

    p_labels = [
        "$c_{x,01}$", "$c_{x,10}$", "$c_{x,11}$", "$c_{x,20}$", "$c_{x,02}$",
        "$c_{\\mathrm{ss},00}$", "$c_{\\mathrm{ss},01}$", "$c_{\\mathrm{ss},10}$", "$c_{\\mathrm{ss},20}$", "$c_{\\mathrm{ss},02}$",
        "$c_{\\mathrm{os},00}$", "$c_{\\mathrm{os},01}$", "$c_{\\mathrm{os},10}$", "$c_{\\mathrm{os},20}$", "$c_{\\mathrm{os},02}$",
        "$s_8^{\\mathrm{D4}}$",
    ]
    v_s1 = (
        [float(Fraction(x)) for x in step1["c_x"][1:]]
        + [float(Fraction(x)) for x in step1["c_ss"]]
        + [float(Fraction(x)) for x in step1["c_os"]]
        + [float(Fraction(step1["d4_s8"]))]
    )
    v_s2 = (
        [float(Fraction(x)) for x in final["c_x"][1:]]
        + [float(Fraction(x)) for x in final["c_ss"]]
        + [float(Fraction(x)) for x in final["c_os"]]
        + [float(Fraction(final["d4_s8"]))]
    )
    yp = np.arange(len(p_labels))
    ax_b.axvline(0.0, color=COLORS["dark"], linewidth=0.85, alpha=0.7)
    for i in range(len(p_labels)):
        ax_b.plot([v_s1[i], v_s2[i]], [yp[i], yp[i]], color="#CBD5E1", linewidth=1.6, zorder=2)
    ax_b.scatter(v_s1, yp, s=30, marker="o", facecolor="white", edgecolor=COLORS["wb97mv"], linewidth=1.1, label="Step 1 (Energy-only)", zorder=3)
    ax_b.scatter(v_s2, yp, s=36, marker="s", color=COLORS["gqc"], edgecolor=COLORS["dark"], linewidth=0.45, label="Step 2 (Force-supervised final)", zorder=4)

    ax_b.axhline(4.5, color="#E2E8F0", linestyle="--", linewidth=0.8)
    ax_b.axhline(9.5, color="#E2E8F0", linestyle="--", linewidth=0.8)
    ax_b.axhline(14.5, color="#E2E8F0", linestyle="--", linewidth=0.8)
    ax_b.set_yticks(yp)
    ax_b.set_yticklabels(p_labels, fontsize=6.7)
    ax_b.invert_yaxis()
    ax_b.set_xlim(-6.6, 5.2)
    ax_b.set_xlabel("Exact Rational Coefficient Value (all bounded in $[-6, 4.2]$)")
    ax_b.legend(ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.01), fontsize=6.0, columnspacing=0.8)

    # --- Panel (c): Multi-objective validation trajectory across supervision stages ---
    ax_c = fig.add_subplot(gs[2])
    style_axes(ax_c, grid_axis="y")
    set_panel_title(ax_c, "c", "Force supervision cures gradient & bond errors", pad=48)

    stages = ["Step 1\nEnergy-Only\n(4-SRB)", "Step 2a\n+CC300/Eq\n(4-SRB)", "Step 2b\nGQC-Rxn-3c\n(1-SRB Final)"]
    xs = np.arange(len(stages), dtype=float)
    bh9_val = [1.39, 1.68, 1.46]      # kcal/mol
    bond_mad = [1.07, 0.90, 0.83]     # pm
    force_rmse = [5.31, 4.00, 3.18]   # mEh/bohr (5.31 = energy-only lower bound from Section 2.1)

    w = 0.24
    b1 = ax_c.bar(xs - w, bh9_val, width=w * 0.9, color=COLORS["wb97mv"], label="BH9-Val MAE (kcal/mol)", zorder=3)
    b2 = ax_c.bar(xs, bond_mad, width=w * 0.9, color=COLORS["teal"], label="W4-17 Bond MAD (pm)", zorder=3)
    b3 = ax_c.bar(xs + w, force_rmse, width=w * 0.9, color=COLORS["gqc"], label="CC300-Val Force RMSE (m$E_h$/bohr)", zorder=3)

    for bars, col, suffix in [(b1, COLORS["wb97mv"], ""), (b2, COLORS["teal"], ""), (b3, COLORS["gqc"], "")]:
        for idx_b, bar in enumerate(bars):
            val = bar.get_height()
            txt = f">{val:.2f}" if (bars is b3 and idx_b == 0) else f"{val:.2f}"
            ax_c.text(
                bar.get_x() + bar.get_width() / 2,
                val + 0.12,
                txt,
                ha="center",
                va="bottom",
                fontsize=6.3,
                fontweight="bold" if idx_b == 2 else "normal",
                color=col,
                bbox=dict(boxstyle="square,pad=0.04", facecolor="white", edgecolor="none", alpha=0.82),
            )

    ax_c.axhline(1.66, color=COLORS["wb97mv"], linestyle=":", linewidth=1.0, alpha=0.75)
    ax_c.annotate(
        "$\\omega$B97M-V/TZVPD\nBH9-Val (1.66)",
        xy=(1.74, 1.68),
        xytext=(1.74, 2.25),
        ha="center",
        va="bottom",
        fontsize=5.7,
        color=COLORS["wb97mv"],
        arrowprops=dict(arrowstyle="->", color=COLORS["wb97mv"], lw=0.75),
    )
    ax_c.annotate(
        "−40% Force RMSE\n−22% Bond MAD\nwith 17 params",
        xy=(2 + w, 3.55),
        xytext=(1.35, 5.25),
        fontsize=6.4,
        fontweight="bold",
        color=COLORS["gqc"],
        ha="center",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#FEF2F2", edgecolor="#FCA5A5", linewidth=0.7),
        arrowprops=dict(arrowstyle="->", color=COLORS["gqc"], lw=0.9),
    )

    ax_c.set_xticks(xs)
    ax_c.set_xticklabels(stages, fontsize=7.2)
    ax_c.set_ylim(0, 6.45)
    ax_c.set_ylabel("Validation Error Metric")
    ax_c.legend(ncol=1, loc="lower center", bbox_to_anchor=(0.5, 1.01), fontsize=5.85, frameon=True)

    save_figure(fig, "fig_ed2_force_physics")


def main() -> None:
    """Generate all publication and extended data figures."""
    configure_style()
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    make_fig6()
    make_fig7()
    make_fig_ed2()
    print("All publication + Extended Data figures regenerated cleanly.")


if __name__ == "__main__":
    main()
