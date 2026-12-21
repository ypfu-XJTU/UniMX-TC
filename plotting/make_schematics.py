r"""
Generate JSSC / IEEE TCAS-I Publication-Grade Vector Circuit Schematics (Figs. 1-3):
  - fig1_span_entropy_motivation.pdf : Exact intra-block span chasm & coupled causal chain
  - fig2_unimx_architecture.pdf      : Full 5-stage (R1-R5) UniMX-TC DPE-32 circuit architecture
  - fig3_circuit_details.pdf         : (a) Split-Slice CSA & Zero-LZC NVFP4 combiner,
                                       (b) Expanding FP Funnel & 5b Sign-Fold,
                                       (c) Pure 2's-Comp 1-OR-Gate von Neumann RTO

Visually polished pass: zero overlapping labels, zero missing glyphs, pdf.fonttype=42.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
from matplotlib.patches import Polygon, Rectangle, FancyArrowPatch
import matplotlib.pyplot as plt
import numpy as np

mpl.rcParams["pdf.fonttype"] = 42
mpl.rcParams["ps.fonttype"] = 42
mpl.rcParams["font.family"] = "sans-serif"
mpl.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "DejaVu Sans"]
mpl.rcParams["axes.linewidth"] = 0.75
mpl.rcParams["xtick.major.width"] = 0.7
mpl.rcParams["ytick.major.width"] = 0.7
mpl.rcParams["mathtext.fontset"] = "dejavusans"

REPO = Path(__file__).resolve().parents[1]
FIGS = REPO / "figures_reproduced"
FIGS.mkdir(parents=True, exist_ok=True)

C_NAVY = "#1B4F72"
C_BLUE = "#1B76D2"
C_BLUE_BG = "#EBF3FB"
C_TEAL = "#117864"
C_TEAL_BG = "#E8F6F3"
C_ORANGE = "#C85A17"
C_ORANGE_BG = "#FDF0E6"
C_PURPLE = "#5B3A8C"
C_PURPLE_BG = "#F2ECF9"
C_RED = "#B03A2E"
C_RED_BG = "#FDEDEC"
C_GRAY_BG = "#F4F6F7"
C_DARK = "#111111"
C_REG = "#D6EAF8"
C_ICG = "#D4EFDF"


def rect(ax, x, y, w, h, fc="white", ec=C_DARK, lw=0.75, ls="-", zorder=3):
    r = Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder)
    ax.add_patch(r)
    return r


def mux_trap(ax, x, y, w, h, orient="right", fc="#FEF9E7", ec=C_DARK, lw=0.75, zorder=4):
    t = h * 0.20 if orient in ("right", "left") else w * 0.20
    if orient == "right":
        pts = [(x, y), (x + w, y + t), (x + w, y + h - t), (x, y + h)]
    elif orient == "left":
        pts = [(x, y + t), (x + w, y), (x + w, y + h), (x, y + h - t)]
    elif orient == "down":
        pts = [(x, y + h), (x + w, y + h), (x + w - t, y), (x + t, y)]
    else:
        pts = [(x + t, y + h), (x + w - t, y + h), (x + w, y), (x, y)]
    p = Polygon(pts, closed=True, facecolor=fc, edgecolor=ec, linewidth=lw, zorder=zorder)
    ax.add_patch(p)
    return p


def arrow(ax, x0, y0, x1, y1, color=C_DARK, lw=0.8, ls="-", head=6.0, zorder=5):
    a = FancyArrowPatch(
        (x0, y0), (x1, y1),
        arrowstyle=f"-|>,head_length={head*0.55},head_width={head*0.32}",
        color=color, linewidth=lw, linestyle=ls, mutation_scale=1.0, zorder=zorder,
        shrinkA=0, shrinkB=0,
    )
    ax.add_patch(a)
    return a


def bus_slash(ax, x, y, label, dx=0.0, dy=0.14, fontsize=5.8, color=C_DARK, ha="center", va="bottom"):
    ax.plot([x - 0.055, x + 0.055], [y - 0.075, y + 0.075], color=color, lw=0.75, zorder=6)
    ax.text(x + dx, y + dy, label, fontsize=fontsize, color=color, ha=ha, va=va, zorder=7)


def dff_reg(ax, x, y, w, h, label, fc=C_REG, fontsize=5.6):
    rect(ax, x, y, w, h, fc=fc, ec=C_DARK, lw=0.8, zorder=4)
    cx = x + w * 0.5
    tri = Polygon([(cx - 0.07, y), (cx + 0.07, y), (cx, y + 0.11)], closed=True,
                  facecolor="white", edgecolor=C_DARK, lw=0.65, zorder=5)
    ax.add_patch(tri)
    ax.text(x + w * 0.5, y + h * 0.56, label, fontsize=fontsize, ha="center", va="center",
            color=C_DARK, zorder=6)


def or_gate(ax, cx, cy, w=0.92, h=0.56, fc=C_RED_BG, ec=C_RED, lw=0.95, zorder=5):
    xs_back = np.linspace(0, 1, 20)
    x0 = cx - w * 0.5
    by = cy - h * 0.5 + h * xs_back
    bx = x0 + 0.18 * w * np.sin(np.pi * xs_back)
    t = np.linspace(0, 1, 20)
    tx = x0 + w * t
    ty = cy + h * 0.5 * (1.0 - t ** 1.8)
    t2 = np.linspace(1, 0, 20)
    bx2 = x0 + w * t2
    by2 = cy - h * 0.5 * (1.0 - t2 ** 1.8)
    pts = list(zip(bx, by)) + list(zip(tx, ty)) + list(zip(bx2, by2))
    poly = Polygon(pts, closed=True, facecolor=fc, edgecolor=ec, linewidth=lw, zorder=zorder)
    ax.add_patch(poly)
    ax.text(cx + 0.03, cy, "OR", fontsize=5.8, ha="center", va="center", color=C_RED, fontweight="bold", zorder=zorder + 1)


# =============================================================================
# FIG 1: Span-Entropy Chasm & Coupled Architectural Causal Chain (7.16 x 2.52 in)
# =============================================================================
def make_fig1():
    fig = plt.figure(figsize=(7.16, 2.54))
    gs = fig.add_gridspec(1, 2, width_ratios=[0.96, 1.24], wspace=0.10)

    # --- Panel (a) ---
    ax = fig.add_subplot(gs[0, 0])
    fmts = [
        "MXFP4 / NVFP4",
        "W4A6-E2M3",
        "MXFP6-E2M3",
        "W4A6-E3M2",
        "MXFP6-E3M2",
        "W4A8-E4M3",
        "MXFP8-E4M3",
        "MXFP8-E5M2",
    ]
    spans = [9, 11, 13, 14, 19, 24, 36, 67]
    colors = [C_TEAL] * 5 + [C_ORANGE] * 3
    y = np.arange(len(fmts))
    ax.barh(y, spans, height=0.62, color=colors, edgecolor=C_DARK, linewidth=0.55, zorder=3)

    ax.axvline(19.5, color=C_TEAL, linestyle="--", linewidth=0.9, zorder=4)
    ax.axvline(36.0, color=C_ORANGE, linestyle=":", linewidth=0.9, zorder=4)
    ax.axvspan(0, 19.5, color=C_TEAL_BG, alpha=0.55, zorder=1)
    ax.axvspan(19.5, 90, color=C_ORANGE_BG, alpha=0.32, zorder=1)

    for yi, sp in zip(y, spans):
        lbl = f"{sp}b" if sp <= 36 else f"{sp}b (36b funnel)"
        x_txt = 20.6 if sp == 19 else (sp + 1.3)
        ax.text(x_txt, yi, lbl, va="center", ha="left", fontsize=6.2, color=C_DARK)

    # Clean non-overlapping header banners above top bar
    ax.text(8.8, 8.18, "INT Split-Slice\n(≤19b, 0-align)", ha="center", va="center",
            fontsize=5.65, color=C_TEAL, fontweight="bold",
            bbox=dict(boxstyle="square,pad=0.12", fc="white", ec=C_TEAL, lw=0.55))
    ax.text(55.0, 8.18, "FP Funnel Domain\n(36b unsigned CSA)", ha="center", va="center",
            fontsize=5.75, color=C_ORANGE, fontweight="bold",
            bbox=dict(boxstyle="square,pad=0.12", fc="white", ec=C_ORANGE, lw=0.55))

    ax.set_yticks(y)
    ax.set_yticklabels(fmts, fontsize=6.5, color=C_DARK)
    ax.set_xlim(0, 96)
    ax.set_ylim(-0.6, 8.95)
    ax.set_xticks([0, 20, 36, 60, 80])
    ax.tick_params(axis="x", labelsize=6.8)
    ax.set_xlabel("Exact Intra-Block Product Span (bits)", fontsize=7.3, color=C_DARK)
    ax.set_title("(a) Intra-Block Span-Entropy Chasm", fontsize=7.9, pad=5, color=C_DARK)
    ax.grid(axis="x", linestyle="--", linewidth=0.45, alpha=0.55, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # --- Panel (b): Coupled Causal Chain ---
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_xlim(0, 11.4)
    ax2.set_ylim(0, 5.4)
    ax2.axis("off")
    ax2.set_title("(b) Coupled UniMX-TC Arithmetic Chain", fontsize=7.9, pad=5, color=C_DARK)

    # Box 1 (top-left)
    rect(ax2, 0.08, 3.05, 5.10, 2.15, fc=C_TEAL_BG, ec=C_TEAL, lw=0.9)
    ax2.text(2.63, 4.92, "1. Span-Entropy Dual-Domain Split", ha="center", va="center",
             fontsize=5.8, fontweight="bold", color=C_TEAL)
    ax2.text(0.22, 3.92,
             "• 16×4×4 fabric (256 atoms; <0.5× FP32)\n"
             "• INT (≤19b): 2×16×10b Split-Slice CSA\n"
             "  + Zero-LZC 50b NVFP4 combiner\n"
             "• FP (≥24b): 8→36b funnel + 5b sign-fold",
             ha="left", va="center", fontsize=5.35, color=C_DARK, linespacing=1.32)

    # Box 2 (top-right)
    rect(ax2, 6.22, 3.05, 5.10, 2.15, fc=C_ORANGE_BG, ec=C_ORANGE, lw=0.9)
    ax2.text(8.77, 4.92, "2. R1 Shutdown & 41×4 Scaler", ha="center", va="center",
             fontsize=5.8, fontweight="bold", color=C_ORANGE)
    ax2.text(6.36, 3.92,
             "• Inactive domain clamped at R1 register:\n"
             "  0.0000 mW post-route dynamic power\n"
             "• −42.6% MXFP4 power (+1.26% area)\n"
             "• Shared 41×4 UE4M3 scaler: W4A8/W4A6\n"
             "  (−50% weight BW, zero dequantization)",
             ha="left", va="center", fontsize=5.35, color=C_DARK, linespacing=1.24)

    # Box 3 (bottom spanning)
    rect(ax2, 0.08, 0.18, 11.24, 1.98, fc=C_BLUE_BG, ec=C_NAVY, lw=0.95)
    ax2.text(5.70, 1.88, "3. Pure 2's-Complement Round-to-Odd Deferred Normalization (DGDN-ACC)",
             ha="center", va="center", fontsize=6.2, fontweight="bold", color=C_NAVY)
    ax2.text(0.24, 0.96,
             "• Consumes unnormalized 50b 2's-comp sums → eliminates front-end block LZC (−4.6% area)\n"
             "• 10b signed anchor [−512,+511] → 0 clamps in [−254,+254] (+3.8 to +18.7 dB vs. OBSR)\n"
             "• Single 2-input OR RTO (+0.48% area) → 2,253× drift drop, 0 term. dbl-rnd, >96.8% gated",
             ha="left", va="center", fontsize=5.15, color=C_DARK, linespacing=1.34)

    # Clean non-overlapping arrows
    arrow(ax2, 5.18, 4.12, 6.22, 4.12, color=C_DARK, lw=0.9)
    ax2.text(5.70, 4.26, "Enables", ha="center", va="bottom", fontsize=5.2, color=C_DARK)

    arrow(ax2, 1.95, 3.05, 1.95, 2.16, color=C_NAVY, lw=0.9)
    ax2.text(1.82, 2.60, "50b unnorm.\nblock sum", ha="right", va="center", fontsize=5.5, color=C_NAVY)

    arrow(ax2, 3.85, 2.16, 3.85, 3.05, color=C_RED, lw=0.9, ls="--")
    ax2.text(4.00, 2.60, "Eliminates\nblock LZC", ha="left", va="center", fontsize=5.5, color=C_RED)

    arrow(ax2, 8.73, 3.05, 8.73, 2.16, color=C_ORANGE, lw=0.9)
    ax2.text(8.90, 2.60, "41b/50b + UE4M3", ha="left", va="center", fontsize=5.5, color=C_ORANGE)

    fig.subplots_adjust(left=0.13, right=0.99, top=0.90, bottom=0.16)
    out = FIGS / "fig1_span_entropy_motivation.pdf"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print(f"  [FIG] {out.name}")


# =============================================================================
# FIG 2: Full 5-Stage (R1-R5) UniMX-TC DPE-32 Microarchitecture Schematic
# =============================================================================
def make_fig2():
    fig, ax = plt.subplots(figsize=(7.16, 3.56))
    ax.set_xlim(0, 15.85)
    ax.set_ylim(0, 7.65)
    ax.axis("off")

    stage_x = [0.05, 3.25, 7.65, 10.30, 12.88, 14.98]
    stage_labels = [
        ("Stage 1\nCompute Fabric", 1.65),
        ("Stage 2: Mutually Exclusive\nDual-Domain Reduction", 5.45),
        ("Stage 3\nShared Scaler & LSD", 8.98),
        ("Stage 4\nC0/C1 RTO Acc.", 11.59),
        ("Stage 5\nICG Finalizer", 13.93),
    ]
    for i, (lbl, cx) in enumerate(stage_labels):
        bg = C_GRAY_BG if i % 2 == 0 else "#FFFFFF"
        rect(ax, stage_x[i], 0.30, stage_x[i + 1] - stage_x[i], 6.65, fc=bg, ec="none", lw=0, zorder=0)
        ax.text(cx, 7.30, lbl, ha="center", va="center", fontsize=6.4, fontweight="bold", color=C_NAVY)

    for rx, rlbl in [(3.25, "R1"), (7.65, "R2"), (10.30, "R3"), (12.88, "R4"), (14.92, "R5")]:
        ax.plot([rx, rx], [0.30, 6.95], color="#7F8C8D", linestyle="--", linewidth=0.85, zorder=1)
        ax.text(rx, 0.12, rlbl, ha="center", va="center", fontsize=6.5, fontweight="bold", color=C_NAVY)

    # Inputs (x=0.08..0.98) — clean separation from Stage 1 boxes
    ax.text(0.08, 5.75, "W[127:0]\nA[127:0]", ha="left", va="center", fontsize=5.7, color=C_DARK)
    ax.text(0.08, 3.15, "SW0/1[7:0]\nSA0/1[7:0]", ha="left", va="center", fontsize=5.6, color=C_DARK)
    ax.text(0.08, 1.30, "Mode[3:0]\nChSel, Last", ha="left", va="center", fontsize=5.6, color=C_DARK)

    # --- STAGE 1 (x = 1.08..2.92) ---
    rect(ax, 1.08, 4.18, 1.82, 2.48, fc=C_BLUE_BG, ec=C_NAVY, lw=0.85)
    ax.text(1.99, 6.38, "16× Sub-Byte 4×4", ha="center", va="center", fontsize=6.2, fontweight="bold", color=C_NAVY)
    ax.text(1.99, 6.08, "Compute Fabric", ha="center", va="center", fontsize=6.1, fontweight="bold", color=C_NAVY)
    ax.text(1.99, 5.32, "(256 1b atoms)\n• 32× FP4 (2×2)\n• 16× FP6 / W4A6\n• 16× FP8 / W4A8",
            ha="center", va="center", fontsize=5.65, color=C_DARK, linespacing=1.22)
    ax.text(1.99, 4.40, "Pre-R1 INT Pack", ha="center", va="center", fontsize=5.4, color=C_TEAL,
            bbox=dict(boxstyle="square,pad=0.12", fc=C_TEAL_BG, ec=C_TEAL, lw=0.5))

    rect(ax, 1.08, 2.38, 1.82, 1.42, fc=C_ORANGE_BG, ec=C_ORANGE, lw=0.8)
    ax.text(1.99, 3.52, "Parallel FP e_max", ha="center", va="center", fontsize=6.0, fontweight="bold", color=C_ORANGE)
    ax.text(1.99, 2.88, "Pre-Reduction\n(16 → 8 → 4)\n& Scale Exp Add", ha="center", va="center", fontsize=5.65, color=C_DARK)

    rect(ax, 1.08, 0.65, 1.82, 1.32, fc="#F9F9F9", ec=C_DARK, lw=0.7)
    ax.text(1.99, 1.66, "Mode Decode &", ha="center", va="center", fontsize=5.9, fontweight="bold", color=C_DARK)
    ax.text(1.99, 1.12, "Domain Masking\nis_int / is_fp\n(R1 Isolation En)", ha="center", va="center", fontsize=5.55, color=C_DARK)

    arrow(ax, 0.84, 5.75, 1.08, 5.75)
    arrow(ax, 0.88, 3.15, 1.08, 3.15)
    arrow(ax, 0.88, 1.30, 1.08, 1.30)

    # --- R1 Registers (straddling x=3.25) ---
    dff_reg(ax, 3.05, 5.05, 0.40, 1.50, "R1\nINT\n304b", fc=C_TEAL_BG, fontsize=5.5)
    dff_reg(ax, 3.05, 2.02, 0.40, 1.80, "R1\nFP\n256b", fc=C_ORANGE_BG, fontsize=5.5)
    dff_reg(ax, 3.05, 0.68, 0.40, 0.92, "R1\nCtrl", fc=C_REG, fontsize=5.5)

    arrow(ax, 2.90, 5.75, 3.05, 5.75, color=C_TEAL)
    arrow(ax, 2.90, 4.60, 3.05, 3.45, color=C_ORANGE)
    arrow(ax, 2.90, 2.95, 3.05, 2.95, color=C_ORANGE)
    arrow(ax, 2.90, 1.14, 3.05, 1.14)

    # --- STAGE 2 UPPER: Integer Domain (y = 4.35..6.80) ---
    rect(ax, 3.60, 4.32, 3.72, 2.50, fc=C_TEAL_BG, ec=C_TEAL, lw=0.95, zorder=2)
    ax.text(5.46, 6.64, "Integer Domain (u_stage1_int) · 0.0000 mW in FP", ha="center", va="center",
            fontsize=5.15, fontweight="bold", color=C_TEAL, zorder=3)

    rect(ax, 3.72, 5.50, 1.50, 0.92, fc="white", ec=C_DARK, lw=0.75)
    ax.text(4.47, 5.96, "2× 16×10b\nSplit-Slice CSA\n(Tree_A, Tree_B)", ha="center", va="center", fontsize=5.6, color=C_DARK)

    rect(ax, 3.72, 4.46, 1.50, 0.78, fc="white", ec=C_DARK, lw=0.75)
    ax.text(4.47, 4.85, "14b Stitch Add\n(FP6/W4A6 23b)", ha="center", va="center", fontsize=5.55, color=C_DARK)

    rect(ax, 5.45, 5.50, 1.76, 0.92, fc="white", ec=C_DARK, lw=0.75)
    ax.text(6.33, 5.96, "2× 13×8 Local\nNVFP4 Scale Mul\n(UE4M3 mant)", ha="center", va="center", fontsize=5.6, color=C_DARK)

    rect(ax, 5.45, 4.46, 1.76, 0.84, fc="#D1F2EB", ec=C_TEAL, lw=0.8)
    ax.text(6.33, 4.88, "Zero-LZC 50b\nNVFP4 Combiner\n(V_lo<<<(28−d)+22b)", ha="center", va="center", fontsize=5.15, color=C_DARK)

    arrow(ax, 3.45, 5.96, 3.72, 5.96, color=C_TEAL)
    arrow(ax, 4.47, 5.50, 4.47, 5.24, color=C_TEAL)
    arrow(ax, 5.22, 5.96, 5.45, 5.96, color=C_TEAL)
    arrow(ax, 6.33, 5.50, 6.33, 5.30, color=C_TEAL)

    # --- STAGE 2 LOWER: FP Funnel Domain (y = 0.65..3.95) ---
    rect(ax, 3.60, 0.65, 3.72, 3.25, fc=C_ORANGE_BG, ec=C_ORANGE, lw=0.95, zorder=2)
    ax.text(5.46, 3.72, "FP Funnel (u_stage2_fp) · 0.0000 mW in INT", ha="center", va="center",
            fontsize=5.15, fontweight="bold", color=C_ORANGE, zorder=3)

    rect(ax, 3.72, 2.55, 1.54, 0.90, fc="white", ec=C_DARK, lw=0.75)
    ax.text(4.49, 3.00, "Final e_max\n(4 → 2 → 1)\n& Δe_i[5:0]", ha="center", va="center", fontsize=5.6, color=C_DARK)

    rect(ax, 3.72, 0.95, 1.54, 1.25, fc="white", ec=C_DARK, lw=0.75)
    ax.text(4.49, 1.58, "16× Staged\nExpanding Funnel\n8→9→11→15\n→23→36b", ha="center", va="center", fontsize=5.5, color=C_DARK)

    rect(ax, 5.48, 1.25, 1.72, 1.85, fc="#FDEBD0", ec=C_ORANGE, lw=0.8)
    ax.text(6.34, 2.18, "36b Unsigned CSA\n+\n5b Upper Sign-Fold\n(41b lossless E4M3\n& W4A8 sum)", ha="center", va="center", fontsize=5.55, color=C_DARK)

    arrow(ax, 3.45, 3.00, 3.72, 3.00, color=C_ORANGE)
    arrow(ax, 3.45, 2.15, 3.72, 1.75, color=C_ORANGE)
    arrow(ax, 4.49, 2.55, 4.49, 2.20, color=C_ORANGE)
    arrow(ax, 5.26, 1.75, 5.48, 1.98, color=C_ORANGE)

    # Domain Select MUX + R2
    mux_trap(ax, 7.36, 3.25, 0.20, 1.35, orient="right", fc="#FEF9E7", ec=C_DARK)
    arrow(ax, 7.21, 4.88, 7.36, 4.30, color=C_TEAL)
    arrow(ax, 7.20, 2.18, 7.36, 3.55, color=C_ORANGE)

    dff_reg(ax, 7.58, 3.20, 0.36, 1.45, "R2\n50b\n+Exp", fc=C_REG, fontsize=5.4)

    # --- STAGE 3: Shared 41x4 UE4M3 Scaler + Zero-CPA LSD + 1-OR RTO ---
    rect(ax, 8.28, 4.92, 1.76, 1.55, fc=C_PURPLE_BG, ec=C_PURPLE, lw=0.85)
    ax.text(9.16, 6.18, "Shared 41×4", ha="center", va="center", fontsize=6.0, fontweight="bold", color=C_PURPLE)
    ax.text(9.16, 5.52, "UE4M3 Shift-Add\n(W4A8/W4A6-NV;\n0-toggle in 10 modes)", ha="center", va="center", fontsize=5.4, color=C_DARK)

    mux_trap(ax, 8.96, 3.98, 0.40, 0.55, orient="down", fc="#FEF9E7", ec=C_DARK)
    ax.plot([7.94, 8.14], [3.92, 3.92], color=C_DARK, lw=0.8)
    bus_slash(ax, 8.38, 3.92, "50b", dx=0.0, dy=-0.22, fontsize=5.2)
    ax.plot([8.14, 8.14], [3.92, 5.68], color=C_PURPLE, lw=0.8)
    arrow(ax, 8.14, 5.68, 8.28, 5.68, color=C_PURPLE)
    arrow(ax, 9.16, 4.92, 9.16, 4.53, color=C_PURPLE)
    ax.plot([8.14, 8.70], [3.92, 3.92], color=C_DARK, lw=0.8)
    ax.plot([8.70, 8.70], [3.92, 4.68], color=C_DARK, lw=0.8)
    arrow(ax, 8.70, 4.68, 9.04, 4.53, color=C_DARK)

    rect(ax, 8.22, 1.65, 1.74, 1.92, fc=C_BLUE_BG, ec=C_NAVY, lw=0.85)
    ax.text(9.09, 3.28, "Zero-CPA 49b LSD", ha="center", va="center", fontsize=5.85, fontweight="bold", color=C_NAVY)
    ax.text(9.09, 2.48, "x[49:1] ^ x[48:0]\n50b → sQ1.30 Shift\n+ 1-OR-Gate RTO\n(Zero-mute)", ha="center", va="center", fontsize=5.4, color=C_DARK)
    arrow(ax, 9.16, 3.98, 9.16, 3.57)

    # --- R3 Register (widened cleanly for 32b sQ1.30) ---
    dff_reg(ax, 10.06, 1.95, 0.52, 1.38, "R3\n32b\nsQ1.30", fc=C_REG, fontsize=4.55)
    arrow(ax, 9.96, 2.64, 10.06, 2.64)

    # --- STAGE 4: C0/C1 Interleaved Pure 2's-Comp RTO Accumulator ---
    rect(ax, 10.74, 4.92, 1.80, 1.65, fc="#EBF5FB", ec=C_NAVY, lw=0.85)
    ax.text(11.64, 6.28, "C0 / C1 Bank (2×)", ha="center", va="center", fontsize=5.95, fontweight="bold", color=C_NAVY)
    ax.text(11.64, 5.54, "Acc_40b (sQ9.30)\nE_anchor_10b\nValid_1b, Exc\n(No Sticky FF!)", ha="center", va="center", fontsize=5.4, color=C_DARK)

    rect(ax, 10.74, 2.90, 1.80, 1.50, fc="white", ec=C_DARK, lw=0.8)
    ax.text(11.64, 4.08, "Shared 40b >>>", ha="center", va="center", fontsize=5.9, fontweight="bold", color=C_DARK)
    ax.text(11.64, 3.42, "Align smaller exp\n(0 clamps [-254,+254])\n+ 40b 2's-Comp Add", ha="center", va="center", fontsize=5.3, color=C_DARK)

    rect(ax, 10.74, 1.15, 1.80, 1.30, fc=C_RED_BG, ec=C_RED, lw=0.9)
    ax.text(11.64, 2.15, "1-OR RTO + Guard", ha="center", va="center", fontsize=5.85, fontweight="bold", color=C_RED)
    ax.text(11.64, 1.58, "sum[0] |= s_out\nsum[39]^sum[38] >>1", ha="center", va="center", fontsize=5.4, color=C_DARK)

    arrow(ax, 10.56, 2.64, 10.74, 3.50, color=C_NAVY)
    arrow(ax, 11.64, 4.92, 11.64, 4.40, color=C_NAVY)
    arrow(ax, 11.64, 2.90, 11.64, 2.45, color=C_RED)

    # Feedback wire to bank (cleanly outside right edge at x=12.68)
    ax.plot([11.64, 11.64], [1.15, 0.80], color=C_NAVY, lw=0.85)
    ax.plot([11.64, 12.68], [0.80, 0.80], color=C_NAVY, lw=0.85)
    ax.plot([12.68, 12.68], [0.80, 5.74], color=C_NAVY, lw=0.85)
    arrow(ax, 12.68, 5.74, 12.54, 5.74, color=C_NAVY)
    bus_slash(ax, 12.68, 4.65, "40b", dx=-0.10, dy=0.0, fontsize=5.25, ha="right", va="center")

    # Clean non-overlapping critical path highlight along the feedback loop
    ax.plot([11.64, 12.73, 12.73], [0.73, 0.73, 5.74], color=C_RED, lw=1.0, ls=":", zorder=6)
    ax.text(11.64, 0.48, "Crit. path (2.0 ns @ 0.9 V)", ha="center", va="center", fontsize=5.25, color=C_RED)

    # --- R4 Register & Stage 5 ICG Finalizer ---
    dff_reg(ax, 12.90, 2.68, 0.36, 1.48, "R4\n40b\nICG", fc=C_ICG, fontsize=5.3)
    arrow(ax, 12.68, 3.42, 12.90, 3.42, color=C_TEAL)

    rect(ax, 13.38, 1.72, 1.32, 3.55, fc=C_ICG, ec=C_TEAL, lw=0.95)
    ax.text(14.04, 4.98, "ICG-Gated\nFinalizer", ha="center", va="center", fontsize=5.95, fontweight="bold", color=C_TEAL)
    ax.text(14.04, 4.28, "(>96.8% cyc\nclock-gated)", ha="center", va="center", fontsize=5.35, color=C_RED, fontweight="bold")
    ax.text(14.04, 2.88, "• 40b Abs CPA\n• 40b LZC\n• 40b L-Shift\n• 24b IEEE-754\n  RNE + Exc\n(0 term. dbl-rnd)",
            ha="center", va="center", fontsize=5.15, color=C_DARK, linespacing=1.28)
    arrow(ax, 13.26, 3.42, 13.38, 3.42, color=C_TEAL)

    rect(ax, 13.38, 0.68, 1.32, 0.72, fc="white", ec=C_TEAL, lw=0.8)
    ax.text(14.04, 1.04, "Std-Cell ICG\n(98.5% FFs gated)", ha="center", va="center", fontsize=5.15, color=C_TEAL)
    arrow(ax, 14.04, 1.40, 14.04, 1.72, color=C_TEAL)

    dff_reg(ax, 14.78, 2.85, 0.28, 1.15, "R5", fc=C_REG, fontsize=5.35)
    arrow(ax, 14.70, 3.42, 14.78, 3.42)
    arrow(ax, 15.06, 3.42, 15.26, 3.42, color=C_NAVY)
    ax.text(15.30, 3.42, "FP32\n[31:0]", ha="left", va="center", fontsize=5.55, fontweight="bold", color=C_NAVY)

    fig.subplots_adjust(left=0.01, right=0.99, top=0.97, bottom=0.02)
    out = FIGS / "fig2_unimx_architecture.pdf"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print(f"  [FIG] {out.name}")


# =============================================================================
# FIG 3: Three Gate-Level Circuit Details (7.16 x 2.70 in)
# =============================================================================
def make_fig3():
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.72), gridspec_kw={"width_ratios": [1.06, 1.02, 1.06], "wspace": 0.08})

    # --- Panel (a) ---
    ax = axes[0]
    ax.set_xlim(0, 6.2)
    ax.set_ylim(0, 5.2)
    ax.axis("off")
    ax.set_title("(a) Split-Slice CSA & Zero-LZC 50b Combiner", fontsize=7.1, pad=4, color=C_DARK)

    rect(ax, 0.08, 4.25, 6.04, 0.80, fc=C_TEAL_BG, ec=C_TEAL, lw=0.8)
    ax.text(3.10, 4.78, r"$x_i = 2^9 \cdot \mathrm{signed}(x_i[18:9]) + \mathrm{unsigned}(x_i[8:0])$",
            ha="center", va="center", fontsize=6.1, color=C_DARK)
    ax.text(3.10, 4.44, "FP4: 2×(16×9b) independent  |  FP6/W4A6: lo 9b + hi 10b",
            ha="center", va="center", fontsize=5.45, color=C_TEAL)

    rect(ax, 0.12, 2.92, 2.60, 1.00, fc="white", ec=C_DARK, lw=0.8)
    ax.text(1.42, 3.42, "Tree_A (16×10b CSA)\nSub-blk 0 / Lo 9b u.", ha="center", va="center", fontsize=5.75, color=C_DARK)
    rect(ax, 3.48, 2.92, 2.60, 1.00, fc="white", ec=C_DARK, lw=0.8)
    ax.text(4.78, 3.42, "Tree_B (16×10b CSA)\nSub-blk 1 / Hi 10b s.", ha="center", va="center", fontsize=5.75, color=C_DARK)
    arrow(ax, 1.42, 4.25, 1.42, 3.92, color=C_TEAL)
    arrow(ax, 4.78, 4.25, 4.78, 3.92, color=C_TEAL)

    rect(ax, 0.12, 1.88, 2.60, 0.72, fc=C_BLUE_BG, ec=C_NAVY, lw=0.75)
    ax.text(1.42, 2.24, "13×8 Scale Mul (V0: 21b)", ha="center", va="center", fontsize=5.65, color=C_NAVY)
    rect(ax, 3.48, 1.88, 2.60, 0.72, fc=C_BLUE_BG, ec=C_NAVY, lw=0.75)
    ax.text(4.78, 2.24, "13×8 Scale Mul (V1: 21b)", ha="center", va="center", fontsize=5.65, color=C_NAVY)
    arrow(ax, 1.42, 2.92, 1.42, 2.60)
    arrow(ax, 4.78, 2.92, 4.78, 2.60)

    rect(ax, 0.08, 0.18, 6.04, 1.36, fc="#D1F2EB", ec=C_TEAL, lw=0.9)
    ax.text(3.10, 1.32, "Zero-LZC Lossless 50-bit NVFP4 Combiner", ha="center", va="center",
            fontsize=5.95, fontweight="bold", color=C_TEAL)
    rect(ax, 0.18, 0.32, 2.34, 0.76, fc="white", ec=C_DARK, lw=0.7)
    ax.text(1.35, 0.70, "5b d = e_hi − e_lo ≤ 28\nV_lo <<< (28 − d) (49b)", ha="center", va="center", fontsize=5.0, color=C_DARK)
    rect(ax, 2.68, 0.32, 1.80, 0.76, fc="white", ec=C_DARK, lw=0.7)
    ax.text(3.58, 0.70, "22b Hi Add [49:28]\nV_hi + V_lo_sh[48:28]", ha="center", va="center", fontsize=4.65, color=C_DARK)
    rect(ax, 4.64, 0.32, 1.36, 0.76, fc="#FEF9E7", ec=C_DARK, lw=0.7, ls="--")
    ax.text(5.32, 0.70, "28b Lo Wire\n[27:0] (0 GE)", ha="center", va="center", fontsize=5.05, color=C_ORANGE)
    arrow(ax, 2.52, 0.70, 2.68, 0.70)
    arrow(ax, 1.42, 1.88, 1.42, 1.54)
    arrow(ax, 4.78, 1.88, 4.78, 1.54)

    # --- Panel (b) ---
    ax = axes[1]
    ax.set_xlim(0, 6.2)
    ax.set_ylim(0, 5.2)
    ax.axis("off")
    ax.set_title("(b) Expanding FP Funnel & 5b Sign-Fold", fontsize=7.1, pad=4, color=C_DARK)

    widths = [2.45, 2.85, 3.30, 3.85, 4.95]
    labels = [
        "s0 (>>1): 8b → 9b",
        "s1 (>>2): 9b → 11b",
        "s2 (>>4): 11b → 15b",
        "s3 (>>8): 15b → 23b",
        "s4 (>>16): 23b → 36b (unsigned)",
    ]
    ys = [4.46, 3.80, 3.14, 2.48, 1.82]
    for yi, wi, lb in zip(ys, widths, labels):
        rect(ax, 3.10 - wi * 0.5, yi, wi, 0.48, fc=C_ORANGE_BG, ec=C_ORANGE, lw=0.75)
        ax.text(3.10, yi + 0.24, lb, ha="center", va="center", fontsize=5.6, color=C_DARK)
    for j in range(4):
        arrow(ax, 3.10, ys[j], 3.10, ys[j + 1] + 0.48, color=C_ORANGE, lw=0.7)

    rect(ax, 0.14, 0.18, 3.48, 1.24, fc="#FDEBD0", ec=C_ORANGE, lw=0.85)
    ax.text(1.88, 1.00, "36b Unsigned CSA (×16)", ha="center", va="center", fontsize=5.9, fontweight="bold", color=C_ORANGE)
    ax.text(1.88, 0.50, "({36{s_i}} ^ mag_sh) + s_i\nZero −15 LSB bias", ha="center", va="center", fontsize=5.45, color=C_DARK)

    rect(ax, 3.88, 0.18, 2.20, 1.24, fc=C_PURPLE_BG, ec=C_PURPLE, lw=0.85)
    ax.text(4.98, 1.00, "5b Sign-Fold", ha="center", va="center", fontsize=5.9, fontweight="bold", color=C_PURPLE)
    ax.text(4.98, 0.50, "Sum[40:36] −= Σ s_i\n(Tree-external 5b)", ha="center", va="center", fontsize=5.35, color=C_DARK)
    arrow(ax, 3.10, 1.82, 1.88, 1.42, color=C_ORANGE)
    arrow(ax, 3.62, 0.80, 3.88, 0.80, color=C_PURPLE)

    # --- Panel (c) ---
    ax = axes[2]
    ax.set_xlim(0, 6.4)
    ax.set_ylim(0, 5.2)
    ax.axis("off")
    ax.set_title("(c) Gate-Level 1-OR-Gate 2's-Comp RTO", fontsize=7.1, pad=4, color=C_DARK)

    rect(ax, 0.14, 4.38, 2.65, 0.64, fc=C_BLUE_BG, ec=C_NAVY, lw=0.75)
    ax.text(1.46, 4.70, "Acc_40b (sQ9.30)", ha="center", va="center", fontsize=5.7, color=C_NAVY)
    rect(ax, 3.55, 4.38, 2.70, 0.64, fc=C_BLUE_BG, ec=C_NAVY, lw=0.75)
    ax.text(4.90, 4.70, "Blk_32b (sQ1.30)", ha="center", va="center", fontsize=5.7, color=C_NAVY)

    rect(ax, 0.25, 3.10, 2.95, 0.90, fc="white", ec=C_DARK, lw=0.8)
    ax.text(1.72, 3.55, "Shared 40b >>>\n(smaller-exp op)\n→ aligned[39:0]", ha="center", va="center", fontsize=5.65, color=C_DARK)
    rect(ax, 3.65, 3.10, 2.60, 0.90, fc="#FEF9E7", ec=C_ORANGE, lw=0.8)
    ax.text(4.95, 3.55, "Dropped-Bit Mask\ns_out = |(op & mask)", ha="center", va="center", fontsize=5.6, color=C_ORANGE)
    arrow(ax, 1.46, 4.38, 1.46, 4.00)
    arrow(ax, 4.90, 4.38, 2.55, 4.00)
    arrow(ax, 4.90, 4.38, 4.90, 4.00, color=C_ORANGE)

    rect(ax, 0.25, 1.92, 3.25, 0.80, fc=C_BLUE_BG, ec=C_NAVY, lw=0.85)
    ax.text(1.88, 2.32, "40b Pure 2's-Comp Adder\nsum[39:0] = A + B", ha="center", va="center", fontsize=5.75, color=C_NAVY)
    arrow(ax, 1.72, 3.10, 1.72, 2.72)

    or_gate(ax, 4.95, 2.00, w=0.95, h=0.58, fc=C_RED_BG, ec=C_RED, lw=1.0)
    ax.plot([3.50, 4.05, 4.05, 4.52], [2.14, 2.14, 1.86, 1.86], color=C_DARK, lw=0.8)
    ax.text(3.92, 2.28, "sum[0]", fontsize=5.3, ha="center", color=C_DARK)
    ax.plot([4.95, 4.95, 4.18, 4.18, 4.52], [3.10, 2.65, 2.65, 2.14, 2.14], color=C_RED, lw=0.85)
    ax.text(5.10, 2.76, "s_out", fontsize=5.4, ha="left", color=C_RED, fontweight="bold")

    rect(ax, 0.14, 0.18, 6.12, 1.24, fc=C_RED_BG, ec=C_RED, lw=0.85)
    ax.text(3.20, 1.16, "Headroom 1b Guard & Jammed Writeback", ha="center", va="center",
            fontsize=5.85, fontweight="bold", color=C_RED)
    ax.text(3.20, 0.60,
            "ovf = sum[39]^sum[38] → {sum[39], sum[39:2], sum[1]|jam}\n"
            "0 Sticky FF • ±1 LSB for all K • 0 term. dbl-rnd (+0.48% area)",
            ha="center", va="center", fontsize=5.15, color=C_DARK, linespacing=1.32)
    arrow(ax, 1.88, 1.92, 1.88, 1.42, color=C_NAVY)
    arrow(ax, 5.42, 2.00, 5.42, 1.42, color=C_RED)

    fig.subplots_adjust(left=0.01, right=0.99, top=0.90, bottom=0.02)
    out = FIGS / "fig3_circuit_details.pdf"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print(f"  [FIG] {out.name}")


if __name__ == "__main__":
    print("[SCHEMATICS] Rendering polished Figs. 1-3 (pdf.fonttype=42)...")
    make_fig1()
    make_fig2()
    make_fig3()
    print("[SCHEMATICS] Done!")
