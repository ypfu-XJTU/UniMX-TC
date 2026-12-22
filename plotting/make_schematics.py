r"""
Generate JSSC / IEEE TCAS-I Publication-Grade Vector Circuit Schematics (Figs. 1-3):
  - fig1_bit_span_motivation.pdf : Exact intra-block bit-span chasm (9-65b, 7.2x) & coupled causal chain
  - fig2_unimx_architecture.pdf      : Full 5-stage (R1-R5) UniMX-TC DPE-32 circuit architecture (all wires)
  - fig3_circuit_details.pdf         : (a) Split-Slice CSA & Zero-LZC NVFP4 combiner,
                                       (b) 6-Level Expanding FP Funnel (d<36) & 5b Sign-Fold,
                                       (c) Pure 2's-Comp 1-OR-Gate von Neumann RTO

Round-1 revision polish: pure Arial font uniformity, complete active datapath wiring,
zero border overflows or label collisions, pdf.fonttype=42.
"""

from __future__ import annotations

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
mpl.rcParams["mathtext.fontset"] = "custom"
mpl.rcParams["mathtext.rm"] = "Arial"
mpl.rcParams["mathtext.it"] = "Arial:italic"
mpl.rcParams["mathtext.bf"] = "Arial:bold"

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


def arrow(ax, x0, y0, x1, y1, color=C_DARK, lw=0.8, ls="-", head=5.8, zorder=5):
    a = FancyArrowPatch(
        (x0, y0), (x1, y1),
        arrowstyle=f"-|>,head_length={head*0.55},head_width={head*0.32}",
        color=color, linewidth=lw, linestyle=ls, mutation_scale=1.0, zorder=zorder,
        shrinkA=0, shrinkB=0,
    )
    ax.add_patch(a)
    return a


def bus_slash(ax, x, y, label, dx=0.0, dy=0.14, fontsize=5.6, color=C_DARK, ha="center", va="bottom"):
    ax.plot([x - 0.055, x + 0.055], [y - 0.075, y + 0.075], color=color, lw=0.75, zorder=6)
    ax.text(x + dx, y + dy, label, fontsize=fontsize, color=color, ha=ha, va=va, zorder=7)


def dff_reg(ax, x, y, w, h, label, fc=C_REG, fontsize=5.4):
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
# FIG 1: Bit-Span Chasm (9-65b, 7.2x) & Coupled Causal Chain (7.16 x 2.58 in)
# =============================================================================
def make_fig1():
    fig = plt.figure(figsize=(7.16, 2.12))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.00, 1.22], wspace=0.10)

    # --- Panel (a): Exact Eq. (2) Subnormal-Adjusted Signed Spans ---
    ax = fig.add_subplot(gs[0, 0])
    fmts = [
        "MXFP4 / NVFP4",
        "W4A6-E2M3",
        "MXFP6-E2M3",
        "W4A6-E3M2",
        "MXFP6-E3M2",
        "W4A8-E4M3",
        "W4A8-E5M2",
        "MXFP8-E4M3",
        "MXFP8-E5M2",
    ]
    # Exact Eq. (2) signed bit-spans under OCP MX v1.0 subnormal-adjusted exponents
    spans = [9, 11, 13, 14, 19, 23, 37, 37, 65]
    colors = [C_TEAL] * 5 + [C_ORANGE] * 4
    y = np.arange(len(fmts))
    ax.barh(y, spans, height=0.64, color=colors, edgecolor=C_DARK, linewidth=0.55, zorder=3)

    ax.axvline(19.5, color=C_TEAL, linestyle="--", linewidth=0.9, zorder=4)
    ax.axvline(37.0, color=C_ORANGE, linestyle=":", linewidth=0.9, zorder=4)
    ax.axvspan(0, 19.5, color=C_TEAL_BG, alpha=0.55, zorder=1)
    ax.axvspan(19.5, 96, color=C_ORANGE_BG, alpha=0.32, zorder=1)

    for yi, sp in zip(y, spans):
        if sp in (13, 14, 19):
            # Place cleanly inside bar (bold white) to guarantee zero collision with x=19.5 line
            ax.text(sp - 1.0, yi, f"{sp}b", va="center", ha="right",
                    fontsize=5.8, fontweight="bold", color="white", zorder=5)
        elif sp == 37:
            ax.text(sp + 1.4, yi, "37b (36b u.)", va="center", ha="left", fontsize=5.8, color=C_DARK, zorder=5)
        elif sp == 65:
            ax.text(sp + 1.4, yi, "65b (36b fnl.)", va="center", ha="left", fontsize=5.7, color=C_DARK, zorder=5)
        else:
            ax.text(sp + 1.3, yi, f"{sp}b", va="center", ha="left", fontsize=5.9, color=C_DARK, zorder=5)

    # Clean non-overlapping header banners above top bar
    ax.text(9.5, 9.25, "INT Split-Slice\n(≤19b, 0-align)", ha="center", va="center",
            fontsize=5.55, color=C_TEAL, fontweight="bold",
            bbox=dict(boxstyle="square,pad=0.12", fc="white", ec=C_TEAL, lw=0.55))
    ax.text(57.5, 9.25, "FP Funnel Domain\n(36b unsigned CSA + 5b fold)", ha="center", va="center",
            fontsize=5.55, color=C_ORANGE, fontweight="bold",
            bbox=dict(boxstyle="square,pad=0.12", fc="white", ec=C_ORANGE, lw=0.55))

    ax.set_yticks(y)
    ax.set_yticklabels(fmts, fontsize=6.2, color=C_DARK)
    ax.set_xlim(0, 96)
    ax.set_ylim(-0.6, 10.15)
    ax.set_xticks([0, 19, 37, 65, 85])
    ax.tick_params(axis="x", labelsize=6.6)
    ax.set_xlabel("Exact Signed Intra-Block Span $W_{\\mathrm{span}}$ (bits)", fontsize=7.1, color=C_DARK)
    ax.set_title("(a) Intra-Block Bit-Span Chasm (9–65b, 7.2×)", fontsize=7.6, pad=5, color=C_DARK)
    ax.grid(axis="x", linestyle="--", linewidth=0.45, alpha=0.55, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # --- Panel (b): Coupled Causal Chain ---
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_xlim(0, 11.4)
    ax2.set_ylim(0, 5.4)
    ax2.axis("off")
    ax2.set_title("(b) Coupled UniMX-TC Arithmetic Chain", fontsize=7.6, pad=5, color=C_DARK)

    # Box 1 (top-left)
    rect(ax2, 0.08, 3.05, 5.10, 2.15, fc=C_TEAL_BG, ec=C_TEAL, lw=0.9)
    ax2.text(2.63, 4.92, "1. Bit-Span Dual-Domain Split", ha="center", va="center",
             fontsize=5.8, fontweight="bold", color=C_TEAL)
    ax2.text(0.22, 3.92,
             "• 16×4×4 fabric (256 atoms; <0.5× FP32)\n"
             "• INT (≤19b): 2×16×10b Split-Slice CSA\n"
             "  + Zero-LZC 50b NVFP4 combiner\n"
             "• FP (≥23b): 6-lvl 8→36b funnel + 5b fold",
             ha="left", va="center", fontsize=5.3, color=C_DARK, linespacing=1.32)

    # Box 2 (top-right)
    rect(ax2, 6.22, 3.05, 5.10, 2.15, fc=C_ORANGE_BG, ec=C_ORANGE, lw=0.9)
    ax2.text(8.77, 4.92, "2. R1 Shutdown & 41×4 Scaler", ha="center", va="center",
             fontsize=5.8, fontweight="bold", color=C_ORANGE)
    ax2.text(6.36, 3.92,
             "• Inactive domain clamped at R1 register:\n"
             "  0.0000 mW post-route dynamic power\n"
             "• −42.6% MXFP4 power (+1.26% area)\n"
             "• Shared 41×4 UE4M3: W4A8/W4A6\n"
             "  (−50% weight BW, zero dequantization)",
             ha="left", va="center", fontsize=5.3, color=C_DARK, linespacing=1.24)

    # Box 3 (bottom spanning)
    rect(ax2, 0.08, 0.16, 11.24, 2.00, fc=C_BLUE_BG, ec=C_NAVY, lw=0.95)
    ax2.text(5.70, 1.90, "3. Pure 2's-Complement Round-to-Odd Deferred Normalization (DGDN-ACC)",
             ha="center", va="center", fontsize=6.1, fontweight="bold", color=C_NAVY)
    ax2.text(0.20, 0.96,
             "• Consumes unnorm. 50b 2's-comp sums → removes front-end block LZC (−4.6% area)\n"
             "• 10b anchor [−512,+511] → 0 clamps in [−254,+254]; sQ9.23 beats OBSR +3.8–+18.7 dB\n"
             "• 1-OR RTO (+0.48% area): 2,253× drift drop; Stage-5 norm idle >96.8% (K≥1,024)",
             ha="left", va="center", fontsize=5.25, color=C_DARK, linespacing=1.32)

    # Clean non-overlapping arrows
    arrow(ax2, 5.18, 4.12, 6.22, 4.12, color=C_DARK, lw=0.9)
    ax2.text(5.70, 4.26, "Enables", ha="center", va="bottom", fontsize=5.2, color=C_DARK)

    arrow(ax2, 1.95, 3.05, 1.95, 2.16, color=C_NAVY, lw=0.9)
    ax2.text(1.82, 2.60, "50b unnorm.\nblock sum", ha="right", va="center", fontsize=5.45, color=C_NAVY)

    arrow(ax2, 3.85, 2.16, 3.85, 3.05, color=C_RED, lw=0.9, ls="--")
    ax2.text(4.00, 2.60, "Eliminates\nblock LZC", ha="left", va="center", fontsize=5.45, color=C_RED)

    arrow(ax2, 8.73, 3.05, 8.73, 2.16, color=C_ORANGE, lw=0.9)
    ax2.text(8.90, 2.60, "41b/50b + UE4M3", ha="left", va="center", fontsize=5.45, color=C_ORANGE)

    fig.subplots_adjust(left=0.13, right=0.99, top=0.90, bottom=0.16)
    out = FIGS / "fig1_bit_span_motivation.pdf"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print(f"  [FIG] {out.name}")


# =============================================================================
# FIG 2: Full 5-Stage (R1-R5) UniMX-TC DPE-32 Microarchitecture Schematic
# =============================================================================
def make_fig2():
    fig, ax = plt.subplots(figsize=(7.16, 2.94))
    ax.set_xlim(-0.08, 16.62)
    ax.set_ylim(0, 8.08)
    ax.axis("off")

    stage_x = [0.02, 3.25, 7.86, 10.60, 13.42, 15.66]
    stage_labels = [
        ("Stage 1\nCompute Fabric", 1.64),
        ("Stage 2: Mutually Exclusive\nDual-Domain Reduction", 5.56),
        ("Stage 3\nShared Scaler & LSD", 9.23),
        ("Stage 4\nC0/C1 RTO Acc.", 12.01),
        ("Stage 5\nICG Finalizer", 14.54),
    ]
    for i, (lbl, cx) in enumerate(stage_labels):
        bg = C_GRAY_BG if i % 2 == 0 else "#FFFFFF"
        rect(ax, stage_x[i], 0.30, stage_x[i + 1] - stage_x[i], 7.05, fc=bg, ec="none", lw=0, zorder=0)
        ax.text(cx, 7.70, lbl, ha="center", va="center", fontsize=6.25, fontweight="bold", color=C_NAVY)

    for rx, rlbl in [(3.25, "R1"), (7.86, "R2"), (10.60, "R3"), (13.42, "R4"), (15.58, "R5")]:
        ax.plot([rx, rx], [0.30, 7.35], color="#7F8C8D", linestyle="--", linewidth=0.85, zorder=1)
        ax.text(rx, 0.12, rlbl, ha="center", va="center", fontsize=6.4, fontweight="bold", color=C_NAVY)

    # Inputs (cleanly clear of Stage-1 arrowheads)
    ax.text(-0.06, 6.02, "W[127:0]\nA[127:0]", ha="left", va="center", fontsize=5.35, color=C_DARK)
    ax.text(-0.06, 3.32, "SW0/1[7:0]\nSA0/1[7:0]", ha="left", va="center", fontsize=5.25, color=C_DARK)
    ax.text(-0.06, 1.32, "Mode, ChSel\nacc_clr, Last", ha="left", va="center", fontsize=5.2, color=C_DARK)

    # --- STAGE 1 (x = 1.08..2.70 -> generous 0.30-unit clean orthogonal channel to R1!) ---
    rect(ax, 1.08, 4.46, 1.62, 2.58, fc=C_BLUE_BG, ec=C_NAVY, lw=0.85)
    ax.text(1.89, 6.76, "16× Sub-Byte 4×4", ha="center", va="center", fontsize=5.85, fontweight="bold", color=C_NAVY)
    ax.text(1.89, 6.46, "Compute Fabric", ha="center", va="center", fontsize=5.8, fontweight="bold", color=C_NAVY)
    ax.text(1.89, 5.66, "(256 1b atoms)\n• 32× FP4 (2×2)\n• 16× FP6 / W4A6\n• 16× FP8 / W4A8",
            ha="center", va="center", fontsize=5.35, color=C_DARK, linespacing=1.22)
    ax.text(1.89, 4.70, "Pre-R1 INT Pack", ha="center", va="center", fontsize=5.25, color=C_TEAL,
            bbox=dict(boxstyle="square,pad=0.12", fc=C_TEAL_BG, ec=C_TEAL, lw=0.5))

    rect(ax, 1.08, 2.50, 1.62, 1.52, fc=C_ORANGE_BG, ec=C_ORANGE, lw=0.8)
    ax.text(1.89, 3.68, "Scale Decode &\nParallel FP e_max", ha="center", va="center", fontsize=5.45, fontweight="bold", color=C_ORANGE, linespacing=1.15)
    ax.text(1.89, 2.90, "(16 → 8 → 4)\n+ UE4M3 / UE8M0", ha="center", va="center", fontsize=5.25, color=C_DARK, linespacing=1.18)

    rect(ax, 1.08, 0.65, 1.62, 1.40, fc="#F9F9F9", ec=C_DARK, lw=0.7)
    ax.text(1.89, 1.72, "Mode Decode &\nDomain Masking", ha="center", va="center", fontsize=5.45, fontweight="bold", color=C_DARK, linespacing=1.15)
    ax.text(1.89, 1.00, "is_int / is_fp\n(R1 Isolation En)", ha="center", va="center", fontsize=5.25, color=C_DARK, linespacing=1.15)

    arrow(ax, 0.88, 6.02, 1.08, 6.02)
    arrow(ax, 0.94, 3.32, 1.08, 3.32)
    arrow(ax, 0.98, 1.32, 1.08, 1.32)

    # --- R1 Registers (straddling x=3.25, widened slightly to 0.50 for comfortable text margins) ---
    dff_reg(ax, 3.00, 4.92, 0.50, 1.98, "R1\nINT\n304b\n+Scl", fc=C_TEAL_BG, fontsize=5.25)
    dff_reg(ax, 3.00, 2.08, 0.50, 1.88, "R1\nFP\n256b\n+Exp", fc=C_ORANGE_BG, fontsize=5.25)
    dff_reg(ax, 3.00, 0.65, 0.50, 0.96, "R1\nCtrl", fc=C_REG, fontsize=5.3)

    # Orthogonal non-diagonal wires Stage 1 -> R1 (clean white halo bridge at single orthogonal intersection)
    arrow(ax, 2.70, 6.10, 3.00, 6.10, color=C_TEAL)
    ax.plot([2.70, 2.80, 2.80], [4.62, 4.62, 3.66], color=C_ORANGE, lw=0.80, zorder=4)
    arrow(ax, 2.80, 3.66, 3.00, 3.66, color=C_ORANGE)
    # White halo gap on teal horizontal segment crossing x=2.80 at y=3.90
    ax.plot([2.70, 2.91, 2.91], [3.90, 3.90, 5.30], color="white", lw=2.2, zorder=4.5)
    ax.plot([2.70, 2.91, 2.91], [3.90, 3.90, 5.30], color=C_TEAL, lw=0.80, zorder=5)
    arrow(ax, 2.91, 5.30, 3.00, 5.30, color=C_TEAL)
    arrow(ax, 2.70, 2.94, 3.00, 2.94, color=C_ORANGE)
    arrow(ax, 2.70, 1.14, 3.00, 1.14)

    # R1 Ctrl clamp arrows (dashed red) directly clamping R1_FP and R1_INT
    arrow(ax, 3.25, 1.61, 3.25, 2.08, color=C_RED, lw=0.8, ls="--", head=5.0)
    ax.plot([3.50, 3.56, 3.56], [1.13, 1.13, 4.82], color=C_RED, lw=0.72, ls="--", zorder=5)
    arrow(ax, 3.56, 4.82, 3.50, 4.98, color=C_RED, lw=0.72, ls="--", head=4.8)
    # R1 Ctrl -> Stage-2 Domain Select MUX (completely clear of R2 dashed line)
    ax.plot([3.50, 3.56, 3.56, 7.51, 7.51], [0.82, 0.82, 0.42, 0.42, 3.30], color=C_DARK, lw=0.68, ls="--", zorder=4)
    arrow(ax, 7.51, 3.30, 7.51, 3.52, color=C_DARK, lw=0.68, ls="--", head=4.8)
    ax.text(5.56, 0.46, "is_int / mode ctrl (clamps idle R1, selects MUX)",
            ha="center", va="bottom", fontsize=5.2, color=C_RED)

    # --- STAGE 2 UPPER: Integer Domain (y = 4.42..7.28) ---
    rect(ax, 3.62, 4.42, 3.72, 2.86, fc=C_TEAL_BG, ec=C_TEAL, lw=0.95, zorder=2)
    ax.text(5.48, 7.13, "Stage-2 INT (u_stage1_int) · 0.0000 mW in FP", ha="center", va="center",
            fontsize=5.2, fontweight="bold", color=C_TEAL, zorder=3)

    rect(ax, 3.72, 5.78, 1.40, 0.88, fc="white", ec=C_DARK, lw=0.75)
    ax.text(4.42, 6.22, "2× 16×10b\nSplit-Slice CSA\n(Tree_A, Tree_B)", ha="center", va="center", fontsize=5.25, color=C_DARK)

    rect(ax, 3.72, 4.58, 1.40, 0.78, fc="white", ec=C_DARK, lw=0.75)
    ax.text(4.42, 4.97, "14b Stitch Add\n(FP6/W4A6 23b)", ha="center", va="center", fontsize=5.25, color=C_DARK)

    rect(ax, 5.38, 5.78, 1.64, 0.88, fc="white", ec=C_DARK, lw=0.75)
    ax.text(6.20, 6.22, "2× 13×8 Local\nNVFP4 Scale Mul\n(UE4M3 mant)", ha="center", va="center", fontsize=5.25, color=C_DARK)

    rect(ax, 5.38, 4.58, 1.64, 0.82, fc="#D1F2EB", ec=C_TEAL, lw=0.8)
    ax.text(6.20, 4.99, "Zero-LZC 50b\nNVFP4 Combiner\n(V_lo<<<(28−d)+22b)", ha="center", va="center", fontsize=5.2, color=C_DARK)

    # Explicit 3:1 INT MUX merging MX4 bypass, NVFP4 50b, and FP6/W4A6 23b (no shorted wire!)
    mux_trap(ax, 7.12, 4.54, 0.16, 1.18, orient="right", fc="#FEF9E7", ec=C_TEAL, lw=0.72)

    # Active INT wires
    arrow(ax, 3.50, 6.22, 3.72, 6.22, color=C_TEAL)
    ax.plot([3.50, 6.20, 6.20], [6.80, 6.80, 6.66], color=C_TEAL, lw=0.72, ls="-", zorder=5)
    arrow(ax, 6.20, 6.80, 6.20, 6.66, color=C_TEAL, lw=0.72, head=4.8)
    ax.text(4.92, 6.82, "SW/SA", ha="center", va="bottom", fontsize=5.2, color=C_TEAL)
    arrow(ax, 4.42, 5.78, 4.42, 5.36, color=C_TEAL)
    arrow(ax, 5.12, 6.22, 5.38, 6.22, color=C_TEAL)
    # Shift vertical NVFP4 Scale->Combiner arrow right to x=6.78 so MX4 bypass text sits in 100% clear space!
    arrow(ax, 6.78, 5.78, 6.78, 5.40, color=C_TEAL)
    # MX4 bypass -> top input of 3:1 INT MUX (white halo bridge where wire crosses x=6.78; text cleanly at x=5.94!)
    ax.plot([5.12, 5.24, 5.24, 7.06], [6.44, 6.44, 5.58, 5.58], color=C_TEAL, lw=0.74, zorder=5)
    arrow(ax, 7.06, 5.58, 7.12, 5.58, color=C_TEAL, lw=0.74, head=4.4)
    ax.text(5.96, 5.59, "MX4 bypass", ha="center", va="center", fontsize=5.2, color=C_TEAL, zorder=7,
            bbox=dict(boxstyle="square,pad=0.05", fc=C_TEAL_BG, ec="none"))
    # Zero-LZC 50b -> mid input of 3:1 INT MUX
    arrow(ax, 7.02, 5.10, 7.12, 5.10, color=C_TEAL, lw=0.76, head=4.4)
    # 14b Stitch Add (23b) -> bottom input of 3:1 INT MUX
    ax.plot([4.42, 4.42, 7.06], [4.58, 4.48, 4.48], color=C_TEAL, lw=0.76, zorder=5)
    ax.plot([7.06, 7.06], [4.48, 4.70], color=C_TEAL, lw=0.76, zorder=5)
    arrow(ax, 7.06, 4.70, 7.12, 4.70, color=C_TEAL, lw=0.76, head=4.4)
    # 3:1 INT MUX -> Stage-2 Domain Select MUX
    arrow(ax, 7.28, 5.13, 7.42, 4.44, color=C_TEAL, lw=0.82)

    # --- STAGE 2 LOWER: FP Funnel Domain (y = 0.85..4.15) ---
    rect(ax, 3.62, 0.85, 3.72, 3.30, fc=C_ORANGE_BG, ec=C_ORANGE, lw=0.95, zorder=2)
    ax.text(5.48, 3.98, "Stage-2 FP (u_stage2_fp) · 0.0000 mW in INT", ha="center", va="center",
            fontsize=5.2, fontweight="bold", color=C_ORANGE, zorder=3)

    rect(ax, 3.72, 2.74, 1.54, 0.94, fc="white", ec=C_DARK, lw=0.75)
    ax.text(4.49, 3.21, "Final e_max\n(4 → 2 → 1)\n& Δe_i[5:0]", ha="center", va="center", fontsize=5.4, color=C_DARK)

    rect(ax, 3.72, 1.06, 1.54, 1.34, fc="white", ec=C_DARK, lw=0.75)
    ax.text(4.49, 1.73, "16× 6-Lvl Funnel\n8→9→11→15→23\n→36→36b (Δe_i<36)", ha="center", va="center", fontsize=5.2, color=C_DARK)

    rect(ax, 5.46, 1.40, 1.74, 1.92, fc="#FDEBD0", ec=C_ORANGE, lw=0.8)
    ax.text(6.33, 2.36, "36b Unsigned CSA\n+\n5b Upper Sign-Fold\n(41b lossless E4M3\n& W4A8 sum)", ha="center", va="center", fontsize=5.3, color=C_DARK)

    arrow(ax, 3.50, 3.21, 3.72, 3.21, color=C_ORANGE)
    arrow(ax, 3.50, 2.28, 3.72, 1.85, color=C_ORANGE)
    arrow(ax, 4.49, 2.74, 4.49, 2.40, color=C_ORANGE)
    arrow(ax, 5.26, 1.85, 5.46, 2.10, color=C_ORANGE)

    # Domain Select MUX + R2
    mux_trap(ax, 7.42, 3.46, 0.18, 1.30, orient="right", fc="#FEF9E7", ec=C_DARK)
    arrow(ax, 7.20, 2.36, 7.42, 3.74, color=C_ORANGE, lw=0.82)

    dff_reg(ax, 7.62, 3.36, 0.48, 1.50, "R2\n50b\n+Exp", fc=C_REG, fontsize=5.25)
    arrow(ax, 7.60, 4.11, 7.62, 4.11)

    # --- STAGE 3: Shared 41x4 UE4M3 Scaler + Zero-CPA LSD + 1-OR RTO ---
    rect(ax, 8.44, 5.18, 1.82, 1.62, fc=C_PURPLE_BG, ec=C_PURPLE, lw=0.85)
    ax.text(9.35, 6.48, "Shared 41×4", ha="center", va="center", fontsize=5.9, fontweight="bold", color=C_PURPLE)
    ax.text(9.35, 5.80, "UE4M3 Shift-Add\n(W4A8/W4A6-NV;\n0-toggle in 10 modes)", ha="center", va="center", fontsize=5.25, color=C_DARK)

    # Explicit m_W[3:0] scale-mantissa feed from R2 into Shared 41x4 scaler
    ax.plot([7.86, 7.86, 9.35], [4.86, 7.02, 7.02], color=C_PURPLE, lw=0.72, ls="--", zorder=5)
    arrow(ax, 9.35, 7.02, 9.35, 6.80, color=C_PURPLE, lw=0.72, head=4.6)
    ax.text(8.66, 7.06, "m_W[3:0]", ha="center", va="bottom", fontsize=5.2, color=C_PURPLE)

    mux_trap(ax, 9.15, 4.22, 0.40, 0.56, orient="down", fc="#FEF9E7", ec=C_DARK)
    ax.plot([8.10, 8.30], [4.11, 4.11], color=C_DARK, lw=0.8)
    bus_slash(ax, 8.56, 4.11, "50b", dx=0.0, dy=-0.22, fontsize=5.25)
    ax.plot([8.30, 8.30], [4.11, 5.98], color=C_PURPLE, lw=0.8)
    arrow(ax, 8.30, 5.98, 8.44, 5.98, color=C_PURPLE)
    arrow(ax, 9.35, 5.18, 9.35, 4.78, color=C_PURPLE)
    ax.plot([8.30, 8.88], [4.11, 4.11], color=C_DARK, lw=0.8)
    ax.plot([8.88, 8.88], [4.11, 4.92], color=C_DARK, lw=0.8)
    arrow(ax, 8.88, 4.92, 9.22, 4.78, color=C_DARK)

    rect(ax, 8.40, 1.72, 1.84, 2.02, fc=C_BLUE_BG, ec=C_NAVY, lw=0.85)
    ax.text(9.32, 3.44, "Zero-CPA 49b LSD", ha="center", va="center", fontsize=5.75, fontweight="bold", color=C_NAVY)
    ax.text(9.32, 2.58, "x[49:1] ^ x[48:0]\n50b → sQ1.30 Shift\n+ 1-OR-Gate RTO\nis_zero = nan|inf|(x==0)", ha="center", va="center", fontsize=5.2, color=C_DARK)
    arrow(ax, 9.35, 4.22, 9.35, 3.74)

    # --- R3 Register (widened slightly to 0.58) ---
    dff_reg(ax, 10.31, 2.00, 0.58, 1.48, "R3\n32b\nsQ1.30", fc=C_REG, fontsize=5.2)
    arrow(ax, 10.24, 2.74, 10.31, 2.74)

    # --- STAGE 4: C0/C1 Interleaved Pure 2's-Comp RTO Accumulator ---
    rect(ax, 11.04, 5.18, 1.80, 1.72, fc="#EBF5FB", ec=C_NAVY, lw=0.85)
    ax.text(11.94, 6.58, "C0 / C1 Bank (2×)", ha="center", va="center", fontsize=5.85, fontweight="bold", color=C_NAVY)
    ax.text(11.94, 5.82, "Acc_40b (sQ9.30)\nE_anchor_10b\nValid_1b, Exc\n(No Sticky FF!)", ha="center", va="center", fontsize=5.3, color=C_DARK)

    rect(ax, 11.02, 3.05, 1.84, 1.56, fc="white", ec=C_DARK, lw=0.8)
    ax.text(11.94, 4.28, "Shared 40b >>>", ha="center", va="center", fontsize=5.75, fontweight="bold", color=C_DARK)
    ax.text(11.94, 3.58, "Align smaller exp\n(0 clamps [−254,+254])\n+ 40b 2's-Comp Add", ha="center", va="center", fontsize=5.2, color=C_DARK)

    rect(ax, 11.04, 1.22, 1.80, 1.36, fc=C_RED_BG, ec=C_RED, lw=0.9)
    ax.text(11.94, 2.26, "1-OR RTO + Guard", ha="center", va="center", fontsize=5.75, fontweight="bold", color=C_RED)
    ax.text(11.94, 1.66, "jam = sum[0] | s_out\nsum[39]^sum[38] >>1", ha="center", va="center", fontsize=5.25, color=C_DARK)

    arrow(ax, 10.89, 2.74, 11.04, 3.68, color=C_NAVY)
    arrow(ax, 11.94, 5.18, 11.94, 4.61, color=C_NAVY)
    arrow(ax, 11.94, 3.05, 11.94, 2.58, color=C_RED)

    # Post-guard junction UNAMBIGUOUSLY below/after 1-OR RTO + Guard at (12.96, 0.90)!
    ax.plot([11.94, 11.94, 12.96], [1.22, 0.90, 0.90], color=C_NAVY, lw=0.85, zorder=5)
    ax.plot([12.96], [0.90], marker="o", ms=3.4, color=C_NAVY, zorder=8)
    # Branch A (Feedback up to C0/C1 Bank along x=12.96)
    ax.plot([12.96, 12.96], [0.90, 6.04], color=C_NAVY, lw=0.85, zorder=5)
    arrow(ax, 12.96, 6.04, 12.84, 6.04, color=C_NAVY)
    bus_slash(ax, 12.96, 4.86, "40b", dx=-0.09, dy=0.0, fontsize=5.2, ha="right", va="center")
    # Critical path dotted trace along feedback loop
    ax.plot([11.94, 13.02, 13.02], [0.80, 0.80, 6.04], color=C_RED, lw=0.95, ls=":", zorder=6)
    ax.text(11.94, 0.50, "Feedback loop (2.0 ns @ 0.90 V)", ha="center", va="center", fontsize=5.2, color=C_RED)

    # Branch B (Post-guard finalize output to R4: distinct teal route cleanly AFTER 1-OR RTO + Guard!)
    ax.plot([12.96, 13.09, 13.09], [0.90, 0.90, 3.55], color=C_TEAL, lw=0.88, zorder=6)
    arrow(ax, 13.09, 3.55, 13.16, 3.55, color=C_TEAL, lw=0.88, head=5.2)

    # --- R4 Register & Stage 5 ICG Finalizer ---
    dff_reg(ax, 13.16, 2.56, 0.54, 1.98, "R4\n40b\n+Exp\n/Exc\nICG", fc=C_ICG, fontsize=5.2)

    rect(ax, 13.80, 1.98, 1.54, 3.68, fc=C_ICG, ec=C_TEAL, lw=0.95)
    ax.text(14.57, 5.32, "ICG-Gated\nFinalizer", ha="center", va="center", fontsize=5.8, fontweight="bold", color=C_TEAL)
    ax.text(14.57, 4.60, "(>96.8% cyc idle\nfor K ≥ 1,024)", ha="center", va="center", fontsize=5.2, color=C_RED, fontweight="bold")
    ax.text(14.57, 3.12, "• 40b Abs CPA\n• 40b LZC & Shift\n• 24b IEEE-754\n  RNE + Subnorm\n(0 term. dbl-rnd,\n ≤5b cancel.)",
            ha="center", va="center", fontsize=5.2, color=C_DARK, linespacing=1.22)
    arrow(ax, 13.70, 3.55, 13.80, 3.55, color=C_TEAL)

    rect(ax, 13.80, 0.65, 1.54, 0.98, fc="white", ec=C_TEAL, lw=0.8)
    ax.text(14.57, 1.14, "Stage-5 ICG\n(88 FFs = 9.1%;\n98.6% whole-core)", ha="center", va="center", fontsize=5.2, color=C_TEAL)
    arrow(ax, 14.57, 1.63, 14.57, 1.98, color=C_TEAL)

    dff_reg(ax, 15.42, 2.96, 0.34, 1.18, "R5", fc=C_REG, fontsize=5.3)
    arrow(ax, 15.34, 3.55, 15.42, 3.55)
    arrow(ax, 15.76, 3.55, 15.94, 3.55, color=C_NAVY)
    ax.text(15.98, 3.55, "FP32\n[31:0]", ha="left", va="center", fontsize=5.45, fontweight="bold", color=C_NAVY)

    fig.subplots_adjust(left=0.01, right=0.99, top=0.97, bottom=0.02)
    out = FIGS / "fig2_unimx_architecture.pdf"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print(f"  [FIG] {out.name}")


# =============================================================================
# FIG 3: Three Microarchitectural Circuit Details (7.16 x 2.80 in, pure Arial)
# =============================================================================
def make_fig3():
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.36), gridspec_kw={"width_ratios": [1.14, 1.00, 1.08], "wspace": 0.08})

    # --- Panel (a): Generous arrow channel + explicit Lo-Wire [27:0] route! ---
    ax = axes[0]
    ax.set_xlim(0, 6.72)
    ax.set_ylim(0, 5.55)
    ax.axis("off")
    ax.set_title("(a) Split-Slice CSA & Zero-LZC 50b Combiner", fontsize=7.0, pad=4, color=C_DARK)

    rect(ax, 0.08, 4.56, 6.56, 0.84, fc=C_TEAL_BG, ec=C_TEAL, lw=0.8)
    ax.text(3.36, 5.10, "x_i = 2^9 · signed(x_i[18:9]) + unsigned(x_i[8:0])",
            ha="center", va="center", fontsize=5.7, fontweight="bold", color=C_DARK)
    ax.text(3.36, 4.74, "FP4: 2×(16×9b) independent  |  FP6/W4A6: lo 9b + hi 10b",
            ha="center", va="center", fontsize=5.35, color=C_TEAL)

    rect(ax, 0.12, 3.20, 2.82, 1.00, fc="white", ec=C_DARK, lw=0.8)
    ax.text(1.53, 3.70, "Tree_A (16×10b CSA)\nSub-blk 0 / Lo 9b u.", ha="center", va="center", fontsize=5.6, color=C_DARK)
    rect(ax, 3.78, 3.20, 2.82, 1.00, fc="white", ec=C_DARK, lw=0.8)
    ax.text(5.19, 3.70, "Tree_B (16×10b CSA)\nSub-blk 1 / Hi 10b s.", ha="center", va="center", fontsize=5.6, color=C_DARK)
    arrow(ax, 1.53, 4.56, 1.53, 4.20, color=C_TEAL)
    arrow(ax, 5.19, 4.56, 5.19, 4.20, color=C_TEAL)

    rect(ax, 0.10, 2.08, 2.10, 0.78, fc=C_BLUE_BG, ec=C_NAVY, lw=0.75)
    ax.text(1.15, 2.47, "13×8 Scale\nMul (V0: 21b)", ha="center", va="center", fontsize=5.25, color=C_NAVY)
    rect(ax, 2.36, 2.08, 2.00, 0.78, fc="#FEF9E7", ec=C_TEAL, lw=0.75, ls="--")
    ax.text(3.36, 2.47, "14b Stitch Add\n(FP6/W4A6 23b)", ha="center", va="center", fontsize=5.2, color=C_TEAL)
    rect(ax, 4.52, 2.08, 2.10, 0.78, fc=C_BLUE_BG, ec=C_NAVY, lw=0.75)
    ax.text(5.57, 2.47, "13×8 Scale\nMul (V1: 21b)", ha="center", va="center", fontsize=5.25, color=C_NAVY)
    arrow(ax, 1.15, 3.20, 1.15, 2.86)
    arrow(ax, 5.57, 3.20, 5.57, 2.86)
    arrow(ax, 2.60, 3.20, 2.94, 2.86, color=C_TEAL, lw=0.72, ls="--")
    arrow(ax, 4.12, 3.20, 3.78, 2.86, color=C_TEAL, lw=0.72, ls="--")
    ax.text(3.36, 1.91, "→ R2 (23b)", ha="center", va="center", fontsize=5.2, color=C_TEAL, fontweight="bold")

    # Zero-LZC Combiner box with wide 0.28 arrow channel + explicit Lo-Wire [27:0] routing!
    rect(ax, 0.08, 0.08, 6.56, 1.66, fc="#D1F2EB", ec=C_TEAL, lw=0.9)
    ax.text(3.36, 1.52, "Zero-LZC Lossless 50-bit NVFP4 Combiner", ha="center", va="center",
            fontsize=5.8, fontweight="bold", color=C_TEAL)
    rect(ax, 0.16, 0.44, 2.42, 0.84, fc="white", ec=C_DARK, lw=0.7)
    ax.text(1.37, 0.86, "5b d_nv = e_hi−e_lo ≤ 28\nV_lo <<< (28−d_nv) (49b)", ha="center", va="center", fontsize=5.15, color=C_DARK)
    rect(ax, 2.88, 0.44, 2.10, 0.84, fc="white", ec=C_DARK, lw=0.7)
    ax.text(3.93, 0.86, "22b Hi Add [49:28]\nV_hi + V_lo_sh[48:28]", ha="center", va="center", fontsize=5.15, color=C_DARK)
    rect(ax, 5.20, 0.44, 1.36, 0.84, fc="#FEF9E7", ec=C_DARK, lw=0.7, ls="--")
    ax.text(5.88, 0.86, "28b Lo Wire\n[27:0] (0 GE)", ha="center", va="center", fontsize=5.15, color=C_ORANGE)
    # Clean non-colliding arrow in wide 0.30 gap (x=2.58..2.88)
    arrow(ax, 2.58, 0.86, 2.88, 0.86, head=4.6)
    # Explicit Lo-Wire routing from V_lo_sh[27:0] underneath Hi Add into 28b Lo Wire!
    ax.plot([1.37, 1.37, 5.88], [0.44, 0.21, 0.21], color=C_ORANGE, lw=0.80, zorder=5)
    arrow(ax, 5.88, 0.21, 5.88, 0.44, color=C_ORANGE, lw=0.80, head=4.4)
    ax.text(3.93, 0.21, "V_lo_sh[27:0] direct wire", ha="center", va="center", fontsize=5.1, color=C_ORANGE, zorder=6,
            bbox=dict(boxstyle="square,pad=0.04", fc="#D1F2EB", ec="none"))
    arrow(ax, 1.15, 2.08, 1.15, 1.74)
    arrow(ax, 5.57, 2.08, 5.57, 1.74)

    # --- Panel (b): ALL 6 Levels of Expanding FP Funnel (matching unimx_stage2_fp.sv!) ---
    ax = axes[1]
    ax.set_xlim(0, 6.2)
    ax.set_ylim(0, 5.55)
    ax.axis("off")
    ax.set_title("(b) 6-Lvl Expanding Funnel & 5b Sign-Fold", fontsize=7.0, pad=4, color=C_DARK)

    widths = [2.72, 3.04, 3.40, 3.84, 5.08, 5.58]
    labels = [
        "s0 (>>1, Δe_i[0]): 8b → 9b",
        "s1 (>>2, Δe_i[1]): 9b → 11b",
        "s2 (>>4, Δe_i[2]): 11b → 15b",
        "s3 (>>8, Δe_i[3]): 15b → 23b",
        "s4 (>>16, Δe_i[4]): 23b → 36b ([22:3])",
        "s5 (>>32, Δe_i[5]): 36b → 36b (Δe_i<36)",
    ]
    ys = [4.94, 4.30, 3.66, 3.02, 2.38, 1.74]
    for yi, wi, lb in zip(ys, widths, labels):
        rect(ax, 3.10 - wi * 0.5, yi, wi, 0.44, fc=C_ORANGE_BG, ec=C_ORANGE, lw=0.72)
        ax.text(3.10, yi + 0.22, lb, ha="center", va="center", fontsize=5.2, color=C_DARK)
    for j in range(5):
        arrow(ax, 3.10, ys[j], 3.10, ys[j + 1] + 0.44, color=C_ORANGE, lw=0.68, head=4.6)

    rect(ax, 0.14, 0.14, 3.48, 1.28, fc="#FDEBD0", ec=C_ORANGE, lw=0.85)
    ax.text(1.88, 1.02, "36b Unsigned CSA (×16)", ha="center", va="center", fontsize=5.8, fontweight="bold", color=C_ORANGE)
    ax.text(1.88, 0.48, "({36{s_i}} ^ mag_sh) + s_i\nZero −15 LSB bias", ha="center", va="center", fontsize=5.35, color=C_DARK)

    rect(ax, 3.86, 0.14, 2.22, 1.28, fc=C_PURPLE_BG, ec=C_PURPLE, lw=0.85)
    ax.text(4.97, 1.02, "5b Sign-Fold", ha="center", va="center", fontsize=5.8, fontweight="bold", color=C_PURPLE)
    ax.text(4.97, 0.48, "Sum[40:36] −= Σ s_i\n(Tree-external 5b)", ha="center", va="center", fontsize=5.3, color=C_DARK)
    arrow(ax, 3.10, 1.74, 1.88, 1.42, color=C_ORANGE)
    arrow(ax, 3.62, 0.78, 3.86, 0.78, color=C_PURPLE)

    # --- Panel (c): Complete 1-OR-Gate 2's-Comp RTO (+ explicit 8b sign-ext label!) ---
    ax = axes[2]
    ax.set_xlim(0, 6.6)
    ax.set_ylim(0, 5.55)
    ax.axis("off")
    ax.set_title("(c) Microarch. 1-OR-Gate 2's-Comp RTO", fontsize=7.0, pad=4, color=C_DARK)

    rect(ax, 0.16, 4.86, 2.76, 0.56, fc=C_BLUE_BG, ec=C_NAVY, lw=0.75)
    ax.text(1.54, 5.14, "Acc_40b (sQ9.30)", ha="center", va="center", fontsize=5.55, color=C_NAVY)
    rect(ax, 3.68, 4.86, 2.76, 0.56, fc=C_BLUE_BG, ec=C_NAVY, lw=0.75)
    ax.text(5.06, 5.14, "Blk_32b (sQ1.30)", ha="center", va="center", fontsize=5.55, color=C_NAVY)

    # Explicit Exp-Cmp Swap MUX bar (with 0.40 vertical gap above for crisp '8b sign-ext' annotation!)
    rect(ax, 0.16, 3.98, 6.28, 0.48, fc="#FEF9E7", ec=C_DARK, lw=0.75)
    ax.text(3.30, 4.22, "Exp-Cmp Swap MUX (max→A, min→shifter & mask)",
            ha="center", va="center", fontsize=5.2, fontweight="bold", color=C_DARK)
    arrow(ax, 1.54, 4.86, 1.54, 4.46, color=C_NAVY, lw=0.78)
    arrow(ax, 5.06, 4.86, 5.06, 4.46, color=C_NAVY, lw=0.78)
    ax.text(5.18, 4.66, "8b sign-ext", ha="left", va="center", fontsize=5.15, fontweight="bold", color=C_NAVY)

    rect(ax, 1.12, 2.88, 2.48, 0.84, fc="white", ec=C_DARK, lw=0.8)
    ax.text(2.36, 3.30, "Shared 40b >>>\n(smaller-exp op)\n→ op_sh[39:0]", ha="center", va="center", fontsize=5.3, color=C_DARK)
    rect(ax, 3.92, 2.88, 2.52, 0.84, fc="#FEF9E7", ec=C_ORANGE, lw=0.8)
    ax.text(5.18, 3.30, "Dropped-Bit Mask\ns_out = |(op & mask)", ha="center", va="center", fontsize=5.3, color=C_ORANGE)

    # Clean non-crossing outputs from Swap MUX
    ax.plot([0.62, 0.62], [3.98, 2.18], color=C_NAVY, lw=0.82, zorder=5)
    arrow(ax, 0.62, 2.18, 0.96, 2.18, color=C_NAVY, lw=0.82)
    ax.text(0.28, 3.10, "larger-exp\nop (A)", ha="center", va="center", fontsize=5.15, color=C_NAVY, rotation=90)
    arrow(ax, 2.36, 3.98, 2.36, 3.72, color=C_DARK, lw=0.78)
    arrow(ax, 5.18, 3.98, 5.18, 3.72, color=C_ORANGE, lw=0.78)

    # 40b Pure 2's-Comp Adder
    rect(ax, 0.96, 1.78, 2.88, 0.80, fc=C_BLUE_BG, ec=C_NAVY, lw=0.85)
    ax.text(2.40, 2.18, "40b Pure 2's-Comp Adder\nsum[39:0] = A + B", ha="center", va="center", fontsize=5.45, color=C_NAVY)
    arrow(ax, 2.36, 2.88, 2.36, 2.58, color=C_DARK)

    # 1-OR gate cleanly separated from sum[0] and s_out labels
    or_gate(ax, 5.20, 2.04, w=0.92, h=0.52, fc=C_RED_BG, ec=C_RED, lw=1.0)
    ax.plot([3.84, 4.78], [1.91, 1.91], color=C_DARK, lw=0.82, zorder=5)
    ax.text(4.28, 1.80, "sum[0]", fontsize=5.2, ha="center", va="top", color=C_DARK)
    ax.plot([5.18, 5.18, 4.54, 4.54, 4.78], [2.88, 2.58, 2.58, 2.17, 2.17], color=C_RED, lw=0.85, zorder=5)
    ax.text(5.30, 2.68, "s_out", fontsize=5.25, ha="left", va="center", color=C_RED, fontweight="bold")
    ax.plot([5.66, 6.08, 6.08], [2.04, 2.04, 1.44], color=C_RED, lw=0.85, zorder=5)
    arrow(ax, 6.08, 1.60, 6.08, 1.44, color=C_RED, lw=0.85)
    ax.text(6.14, 1.88, "jam", fontsize=5.2, ha="left", va="center", color=C_RED, fontweight="bold")

    rect(ax, 0.16, 0.14, 6.28, 1.30, fc=C_RED_BG, ec=C_RED, lw=0.85)
    ax.text(3.30, 1.18, "Headroom 1b Guard & Writeback (jam = sum[0] | s_out)", ha="center", va="center",
            fontsize=5.15, fontweight="bold", color=C_RED)
    ax.text(3.30, 0.58,
            "ovf = sum[39]^sum[38] → {sum[39], sum[39:2], sum[1]|jam}\n"
            "0 Sticky FF • ±1 LSB sub-LSB excursion (all K) • +0.48% area",
            ha="center", va="center", fontsize=5.15, color=C_DARK, linespacing=1.28)
    arrow(ax, 2.40, 1.78, 2.40, 1.44, color=C_NAVY)

    fig.subplots_adjust(left=0.01, right=0.99, top=0.90, bottom=0.02)
    out = FIGS / "fig3_circuit_details.pdf"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print(f"  [FIG] {out.name}")


if __name__ == "__main__":
    print("[SCHEMATICS] Rendering Standalone Round-3 publication Figs. 1-3 (pure Arial, pdf.fonttype=42)...")
    make_fig1()
    make_fig2()
    make_fig3()
    print("[SCHEMATICS] Done!")
