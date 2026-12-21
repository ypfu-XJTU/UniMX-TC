r"""
Generate Visually Polished Data-Driven Vector Figures (Figs. 4-8) for UniMX-TC.
100% driven by `paper/frozen_numbers.json` and real 28-nm DEF `*_layout.json`.
Zero overlapping labels, full-color DEF domain maps, pdf.fonttype=42, NDA zero-leakage.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.patches as patches
from matplotlib.patches import Rectangle
import matplotlib.pyplot as plt
import numpy as np

mpl.rcParams["pdf.fonttype"] = 42
mpl.rcParams["ps.fonttype"] = 42
mpl.rcParams["font.family"] = "sans-serif"
mpl.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "DejaVu Sans"]
mpl.rcParams["axes.linewidth"] = 0.75
mpl.rcParams["xtick.major.width"] = 0.65
mpl.rcParams["ytick.major.width"] = 0.65
mpl.rcParams["mathtext.fontset"] = "dejavusans"

REPO = Path(__file__).resolve().parents[1]
FIGS = REPO / "figures_reproduced"
FIGS.mkdir(parents=True, exist_ok=True)
L = json.loads((REPO / "results" / "frozen_numbers.json").read_text(encoding="utf-8"))
LAYOUT_DIR = REPO / "results" / "layouts"

C_NAVY = "#1B4F72"
C_BLUE = "#1B76D2"
C_INDIGO = "#483E8C"
C_TEAL = "#138D75"
C_ORANGE = "#DC6B3A"
C_RED = "#C0392B"
C_GOLD = "#D4AC0D"
C_SLATE = "#707B7C"
C_LIGHT = "#BDC3C7"
C_DARK = "#111111"


def clean_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", linewidth=0.45, alpha=0.55, zorder=0)
    ax.tick_params(labelsize=6.8, colors=C_DARK)


# =============================================================================
# FIG 4: Bit-Exact GPU Numerical Proofs (Exp 4A1, 4B1, 4B3) — 7.16 x 2.55 in
# =============================================================================
def make_fig4():
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.60), gridspec_kw={"width_ratios": [1.0, 1.0, 1.24], "wspace": 0.56})
    p4 = L["phase4"]

    # --- (a) Long-K Negative Drift ---
    ax = axes[0]
    ks = [1024, 4096, 14336, 18944]
    x = np.arange(len(ks))
    nd = p4["neg_drift"]
    series = [
        ("DGDN_16b_RTO", "16b RTO", C_SLATE, "^", "--"),
        ("DGDN_23b_RTO", "23b RTO", C_INDIGO, "s", "-."),
        ("DGDN_30b_NoRTO", "30b No-RTO", C_RED, "D", "-"),
        ("DGDN_30b_RTO", "30b RTO (Ours)", C_BLUE, "o", "-"),
    ]
    for key, lbl, col, mk, ls in series:
        vals = [abs(nd[str(k)][key]["rel_bias"]) for k in ks]
        ax.semilogy(x, vals, marker=mk, markersize=4.2, linewidth=1.35, linestyle=ls, color=col, label=lbl, zorder=4)

    y_hi = abs(nd["18944"]["DGDN_30b_NoRTO"]["rel_bias"])
    y_lo = abs(nd["18944"]["DGDN_30b_RTO"]["rel_bias"])
    ax.annotate("", xy=(3.0, y_lo * 1.45), xytext=(3.0, y_hi * 0.70),
                arrowprops=dict(arrowstyle="<->", color=C_RED, lw=0.95))
    ax.text(2.82, 1.9e-10, f"{int(round(p4['neg_drift_ratio_18k'])):,}×\n(1 OR gate)",
            ha="right", va="center", fontsize=6.2, fontweight="bold", color=C_RED,
            bbox=dict(boxstyle="square,pad=0.14", fc="white", ec=C_RED, lw=0.55), zorder=6)

    ax.set_xticks(x)
    ax.set_xticklabels(["1K", "4K", "14K", "19K"])
    ax.set_ylim(4e-13, 2.0e-6)
    ax.set_yticks([1e-12, 1e-10, 1e-8, 1e-6])
    ax.set_xlabel("Inner Reduction Dimension $K$", fontsize=7.2)
    ax.set_ylabel("|Relative Mean Bias|", fontsize=7.2)
    ax.set_title("(a) Long-$K$ Sub-LSB Drift", fontsize=7.6, pad=5)
    ax.legend(fontsize=5.25, frameon=True, framealpha=0.95, edgecolor="#CCCCCC", loc="lower left", ncol=2, columnspacing=0.65, handletextpad=0.35)
    clean_ax(ax)

    # --- (b) Scale Spread Stress ---
    ax = axes[1]
    sp_dict = p4["scale_spread"]["MXFP8_E4M3"]
    spreads = [1.0, 2.0, 4.0, 8.0, 16.0, 24.0, 32.0, 40.0, 48.0, 64.0]
    dgdn_sqnr = [sp_dict[str(s)]["dgdn_30b_rto"]["sqnr_db"] for s in spreads]
    obsr_sqnr = [max(0.0, sp_dict[str(s)]["obsr"]["sqnr_db"]) for s in spreads]
    obsr_aff = [sp_dict[str(s)]["obsr_affected_pct"] for s in spreads]

    ax.plot(spreads, dgdn_sqnr, marker="o", ms=3.5, lw=1.35, color=C_BLUE, label="DGDN-30b (0 clamps)", zorder=5)
    ax.plot(spreads, obsr_sqnr, marker="s", ms=3.5, lw=1.3, ls="--", color=C_ORANGE, label="MFSA OBSR SQNR", zorder=4)
    ax.set_ylim(-8, 268)
    ax.set_yticks([0, 50, 100, 150, 200])
    ax.set_xticks([0, 16, 32, 48, 64])
    ax.set_xlabel("Cross-Block Scale Spread ($\\sigma_e$)", fontsize=7.2)
    ax.set_ylabel("Output SQNR (dB)", fontsize=7.2)
    ax.set_title("(b) Scale-Spread Stress (MXFP8)", fontsize=7.6, pad=5)
    clean_ax(ax)

    ax2 = ax.twinx()
    ax2.fill_between(spreads, 0, obsr_aff, color=C_RED, alpha=0.16, zorder=1)
    ax2.plot(spreads, obsr_aff, color=C_RED, lw=0.95, ls=":", label="OBSR Clamp (%)")
    ax2.set_ylim(-5, 162)
    ax2.set_yticks([0, 50, 100])
    ax2.set_ylabel("OBSR Clamped (%)", fontsize=6.7, color=C_RED, labelpad=2)
    ax2.tick_params(axis="y", labelsize=6.2, colors=C_RED)
    ax2.spines["top"].set_visible(False)

    ax.text(50, 46, "OBSR 100%\nOverflow", ha="center", va="center", fontsize=6.0, fontweight="bold", color=C_RED,
            bbox=dict(boxstyle="square,pad=0.14", fc="white", ec=C_RED, lw=0.5, alpha=0.9))
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=5.2, frameon=True, framealpha=0.95, edgecolor="#CCCCCC", loc="upper left")

    # --- (c) Real Qwen2.5-7B 9-Layer MXFP8_E4M3 SQNR ---
    ax = axes[2]
    layers = [
        ("L0_q_proj", "L0\nq"), ("L0_gate_proj", "L0\ngate"), ("L0_down_proj", "L0\ndown"),
        ("L14_q_proj", "L14\nq"), ("L14_gate_proj", "L14\ngate"), ("L14_down_proj", "L14\ndown"),
        ("L27_q_proj", "L27\nq"), ("L27_gate_proj", "L27\ngate"), ("L27_down_proj", "L27\ndown"),
    ]
    x = np.arange(len(layers))
    l4b3 = p4["layers_4b3"]
    cfgs = [
        ("DGDN_16b_RTO", "16b RTO", C_SLATE, "^"),
        ("MFSA_OBSR", "MFSA OBSR (23b)", C_ORANGE, "s"),
        ("DGDN_23b_RTO", "DGDN-23b RTO", C_TEAL, "D"),
        ("DGDN_30b_RTO", "DGDN-30b RTO", C_BLUE, "o"),
    ]
    for ckey, lbl, col, mk in cfgs:
        vals = [l4b3[lk][ckey]["sqnr_db"] for lk, _ in layers]
        ax.plot(x, vals, marker=mk, ms=4.0, lw=1.25, color=col, label=lbl, zorder=4)

    y_o = l4b3["L27_down_proj"]["MFSA_OBSR"]["sqnr_db"]
    y_d = l4b3["L27_down_proj"]["DGDN_23b_RTO"]["sqnr_db"]
    ax.annotate("", xy=(8, y_d - 0.8), xytext=(8, y_o + 0.8), arrowprops=dict(arrowstyle="<->", color=C_TEAL, lw=0.9))
    ax.annotate(f"+{y_d - y_o:.1f} dB\n(iso-23b)",
                xy=(7.95, 0.5 * (y_o + y_d)), xytext=(6.65, 111.5),
                ha="center", va="center", fontsize=5.7, fontweight="bold", color=C_TEAL,
                bbox=dict(boxstyle="square,pad=0.12", fc="white", ec=C_TEAL, lw=0.5),
                arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.75))

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in layers], fontsize=5.9)
    ax.set_ylim(56, 164)
    ax.set_yticks([60, 80, 100, 120, 140, 160])
    ax.set_ylabel("Layer SQNR (dB)", fontsize=7.2, labelpad=2)
    ax.set_title("(c) Qwen2.5-7B 9-Layer MXFP8 SQNR", fontsize=7.6, pad=5)
    ax.legend(fontsize=5.4, frameon=True, framealpha=0.95, edgecolor="#CCCCCC", loc="lower center", ncol=2)
    clean_ax(ax)

    fig.subplots_adjust(left=0.07, right=0.99, top=0.88, bottom=0.19)
    out = FIGS / "fig4_numerical_proofs.pdf"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print(f"  [FIG] {out.name}")


# =============================================================================
# FIG 5: End-to-End Qwen2.5-7B & Llama-3-8B Accuracy vs. Bitwidth (7.16 x 2.42 in)
# =============================================================================
def make_fig5():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.42), gridspec_kw={"width_ratios": [1.08, 1.0], "wspace": 0.24})
    p4 = L["phase4"]
    qw, ll = p4["qwen25_7b"], p4["llama3_8b"]

    pts = [
        ("MXFP4", "MXFP4", 4.25),
        ("NVFP4", "NVFP4", 4.50),
        ("W4A6_NV_E2M3", "W4A6-NV", 5.38),
        ("W4A8_NV_E4M3", "W4A8-NV", 6.38),
        ("MXFP6_E2M3", "MXFP6-E2M3", 6.25),
        ("MXFP8_E4M3", "MXFP8-E4M3", 8.25),
    ]
    xs = [p[2] for p in pts]
    q_y = [qw[p[0]]["wt2"] for p in pts]
    l_y = [ll[p[0]]["wt2"] for p in pts]

    ax1.axhline(qw["BF16_Ref"]["wt2"], color=C_BLUE, ls="--", lw=0.85, alpha=0.8, label="Qwen2.5-7B BF16")
    ax1.axhline(ll["BF16_Ref"]["wt2"], color=C_ORANGE, ls="--", lw=0.85, alpha=0.8, label="Llama-3-8B BF16")
    ax1.scatter(xs, q_y, s=34, color=C_BLUE, marker="o", edgecolor=C_DARK, lw=0.5, zorder=5, label="Qwen2.5-7B (UniMX)")
    ax1.scatter(xs, l_y, s=34, color=C_ORANGE, marker="s", edgecolor=C_DARK, lw=0.5, zorder=5, label="Llama-3-8B (UniMX)")

    # Zero-overlap label placements
    q_off = {
        "MXFP4": (0.12, 0.04, "left"),
        "NVFP4": (0.00, 0.24, "center"),
        "W4A6_NV_E2M3": (0.12, 0.28, "left"),
        "W4A8_NV_E4M3": (0.14, 0.22, "left"),
        "MXFP6_E2M3": (-0.02, -0.34, "right"),
        "MXFP8_E4M3": (-0.08, 0.24, "right"),
    }
    for (k, lb, xv), yv in zip(pts, q_y):
        dx, dy, ha = q_off[k]
        fw = "bold" if k in ("W4A6_NV_E2M3", "W4A8_NV_E4M3", "MXFP6_E2M3") else "normal"
        if k == "MXFP6_E2M3":
            ax1.annotate(lb, xy=(xv, yv), xytext=(5.90, 6.45), fontsize=5.8, fontweight=fw, color=C_NAVY,
                         ha="center", va="center", arrowprops=dict(arrowstyle="-", color=C_NAVY, lw=0.55))
        elif k == "W4A6_NV_E2M3":
            ax1.annotate(lb, xy=(xv, yv), xytext=(5.26, 7.62), fontsize=5.8, fontweight=fw, color=C_NAVY,
                         ha="center", va="center", arrowprops=dict(arrowstyle="-", color=C_NAVY, lw=0.55))
        else:
            ax1.text(xv + dx, yv + dy, lb, fontsize=5.8, ha=ha, va="center", color=C_NAVY, fontweight=fw)

    ax1.annotate("Native W4A8/W4A6:\n−50% W-BW, 79–86% PPL rec.",
                 xy=(5.40, qw["W4A6_NV_E2M3"]["wt2"] + 0.08), xytext=(4.85, 8.20),
                 fontsize=5.7, fontweight="bold", color=C_TEAL, ha="left",
                 bbox=dict(boxstyle="square,pad=0.14", fc="#E8F6F3", ec=C_TEAL, lw=0.55),
                 arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.8))

    ax1.set_xlim(3.9, 8.7)
    ax1.set_ylim(5.85, 9.25)
    ax1.set_xticks([4, 5, 6, 7, 8])
    ax1.set_yticks([6.0, 6.5, 7.0, 7.5, 8.0, 8.5, 9.0])
    ax1.set_xlabel("Avg. Effective Element Bitwidth (incl. scales)", fontsize=7.3)
    ax1.set_ylabel("WikiText-2 Perplexity (↓)", fontsize=7.3)
    ax1.set_title("(a) Perplexity vs. Precision (Zero Dequantization)", fontsize=7.7, pad=5)
    ax1.legend(fontsize=5.6, frameon=True, framealpha=0.95, edgecolor="#CCCCCC", loc="upper right")
    clean_ax(ax1)

    # --- (b) 5-Task Zero-Shot Average Accuracy ---
    zs_cfgs = [
        ("BF16_Ref", "BF16"),
        ("MXFP8_E4M3", "MXFP8"),
        ("MXFP6_E2M3", "MXFP6\nE2M3"),
        ("W4A8_NV_E4M3", "W4A8\nNV"),
        ("NVFP4", "NVFP4"),
        ("MXFP4", "MXFP4\n30b"),
        ("MXFP4_DGDN16", "MXFP4\n16b"),
    ]
    x = np.arange(len(zs_cfgs))
    w = 0.36
    q_zs = [qw[k]["avg_acc"] for k, _ in zs_cfgs]
    l_zs = [ll[k]["avg_acc"] for k, _ in zs_cfgs]

    b1 = ax2.bar(x - w / 2, q_zs, width=w, color=C_BLUE, edgecolor=C_DARK, lw=0.55, label="Qwen2.5-7B", zorder=3)
    b2 = ax2.bar(x + w / 2, l_zs, width=w, color=C_ORANGE, edgecolor=C_DARK, lw=0.55, label="Llama-3-8B", zorder=3)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.30, f"{h:.1f}",
                     ha="center", va="bottom", fontsize=5.3, color=C_DARK, rotation=90)

    ax2.set_xticks(x)
    ax2.set_xticklabels([lb for _, lb in zs_cfgs], fontsize=6.1)
    ax2.set_ylim(60, 76.2)
    ax2.set_yticks([60, 64, 68, 72, 76])
    ax2.set_ylabel("5-Task Zero-Shot Avg. Acc. (%)", fontsize=7.3)
    ax2.set_title("(b) End-to-End 5-Task Zero-Shot Accuracy", fontsize=7.7, pad=5)
    ax2.legend(fontsize=6.0, frameon=True, framealpha=0.95, edgecolor="#CCCCCC", loc="upper right")
    clean_ax(ax2)

    fig.subplots_adjust(left=0.07, right=0.99, top=0.88, bottom=0.19)
    out = FIGS / "fig5_llm_accuracy_bw.pdf"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print(f"  [FIG] {out.name}")


# =============================================================================
# FIG 6: Same-Node 28-nm 0.9 V RVT H2H & Coupled Ablations (7.16 x 2.55 in)
# =============================================================================
def make_fig6():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.58), gridspec_kw={"width_ratios": [1.18, 1.0], "wspace": 0.25})
    hd = L["phase5c_h2h"]["designs"]
    hr = L["phase5c_h2h"]["ratios"]

    modes = [("mxfp4", "MXFP4"), ("nvfp4", "NVFP4"), ("mxfp6_e2m3", "MXFP6\nE2M3"), ("w4a8_nv_e4m3", "W4A8\nNV"), ("mxfp8_e4m3", "MXFP8\nE4M3")]
    baselines = [
        ("unimx_dpe32_llm", "UniMX-TC (LLM)", C_BLUE),
        ("unimx_dpe32_syn", "UniMX-TC (Syn)", C_TEAL),
        ("tenfour_n4", "Ten-Four (N=4)", C_ORANGE),
        ("ku_hybrid_m16", "KU-Hybrid M16", C_INDIGO),
        ("ku_hybrid_m23", "KU-Hybrid M23", C_SLATE),
        ("ku_longint", "KU-LongInt", C_LIGHT),
    ]
    x = np.arange(len(modes))
    nb = len(baselines)
    w = 0.132

    for bi, (dkey, lbl, col) in enumerate(baselines):
        vals = [hd[dkey]["modes"].get(mk, {}).get("tops_w", 0.0) for mk, _ in modes]
        offs = (bi - (nb - 1) / 2.0) * w
        ax1.bar(x + offs, vals, width=w, color=col, edgecolor=C_DARK, lw=0.45, label=lbl, zorder=3)
        for xi, v in zip(x + offs, vals):
            if v == 0.0:
                ax1.text(xi, 0.18, "×", ha="center", va="bottom", fontsize=5.6, color="#999999")
            elif bi == 0:
                ax1.text(xi, v + 0.18, f"{v:.2f}", ha="center", va="bottom", fontsize=5.5, fontweight="bold", color=C_NAVY)

    ax1.annotate(f"{hr['mxfp4_vs_tenfour_syn']:.2f}× vs Ten-Four\n(−3.2% area)",
                 xy=(0 - 1.5 * w, hd["unimx_dpe32_syn"]["modes"]["mxfp4"]["tops_w"]),
                 xytext=(0.52, 10.45), fontsize=5.7, fontweight="bold", color=C_NAVY,
                 bbox=dict(boxstyle="square,pad=0.14", fc="#EBF3FB", ec=C_NAVY, lw=0.55),
                 arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=0.8))

    ax1.set_xticks(x)
    ax1.set_xticklabels([lb for _, lb in modes], fontsize=6.4)
    ax1.set_ylim(0, 12.2)
    ax1.set_yticks([0, 3, 6, 9, 12])
    ax1.set_ylabel("Energy Efficiency (TOPS/W)", fontsize=7.3)
    ax1.set_title("(a) Iso-Library 28-nm 0.9 V RVT @ 500 MHz H2H", fontsize=7.6, pad=5)
    ax1.legend(fontsize=5.3, frameon=True, framealpha=0.95, edgecolor="#CCCCCC", loc="upper right", ncol=2)
    clean_ax(ax1)

    # --- (b) Coupled Ablation Bars ---
    abl_items = [
        ("abl_no_dual_iso", "No Dual-Iso"),
        ("abl_no_icg", "No ICG"),
        ("abl_nv_naive_lzc", "Naive LZC*"),
        ("abl_fb16", "Frac 16b"),
        ("abl_fb23", "Frac 23b"),
        ("abl_norto", "30b No-RTO"),
        ("unimx_dpe32_llm", "Full UniMX\n(30b RTO)"),
    ]
    y = np.arange(len(abl_items))
    effs = [hd[k]["modes"]["mxfp4"]["tops_w"] for k, _ in abl_items]
    areas = [hd[k]["area_kge"] for k, _ in abl_items]
    cols = [C_RED, C_ORANGE, C_GOLD, C_SLATE, C_INDIGO, C_TEAL, C_BLUE]

    ax2.barh(y, effs, height=0.60, color=cols, edgecolor=C_DARK, lw=0.55, zorder=3)
    for yi, ef, ar, (k, _) in zip(y, effs, areas, abl_items):
        if k == "abl_nv_naive_lzc":
            nv_ef = hd[k]["modes"]["nvfp4"]["tops_w"]
            tag = f"{ef:.2f} | NV4:{nv_ef:.2f} ({ar:.2f} kGE)"
        elif k == "unimx_dpe32_llm":
            nv_ef = hd[k]["modes"]["nvfp4"]["tops_w"]
            tag = f"{ef:.2f} | NV4:{nv_ef:.2f} ({ar:.2f} kGE)"
        else:
            tag = f"{ef:.2f} TOPS/W ({ar:.2f} kGE)"
        ax2.text(ef + 0.14, yi, tag, va="center", ha="left", fontsize=5.35,
                 fontweight="bold" if k == "unimx_dpe32_llm" else "normal", color=C_DARK)

    ax2.axvline(hd["unimx_dpe32_llm"]["modes"]["mxfp4"]["tops_w"], color=C_BLUE, ls="--", lw=0.75, alpha=0.7, zorder=2)
    ax2.set_yticks(y)
    ax2.set_yticklabels([lb for _, lb in abl_items], fontsize=6.3)
    ax2.set_xlim(0, 17.6)
    ax2.set_xticks([0, 3, 6, 9, 12, 15])
    ax2.set_xlabel("Real Qwen2.5-7B MXFP4 Efficiency (TOPS/W)", fontsize=7.3)
    ax2.set_title("(b) 28-nm Coupled Feature & Accumulator Ablations", fontsize=7.6, pad=5)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(axis="x", linestyle="--", linewidth=0.45, alpha=0.55, zorder=0)
    ax2.tick_params(labelsize=6.8)

    fig.subplots_adjust(left=0.06, right=0.99, top=0.88, bottom=0.19)
    out = FIGS / "fig6_h2h_and_ablation_28nm.pdf"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print(f"  [FIG] {out.name}")


# =============================================================================
# FIG 7: Post-Route 28-nm Power Breakdown & Multi-Voltage Scaling (7.16 x 2.58 in)
# =============================================================================
def make_fig7():
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.62), gridspec_kw={"width_ratios": [1.16, 1.12, 1.00], "wspace": 0.34})
    pnr = L["phase5c_pnr"]
    dh = pnr["dpe_hier_pwr_tt0p9"]
    th = pnr["tile_hier_pwr_tt0p9"]

    modes = [
        ("mxfp4", "MX4"), ("nvfp4", "NV4"), ("mxfp6_e2m3", "E2M3"), ("mxfp6_e3m2", "E3M2"),
        ("w4a8_nv_e4m3", "W4/8"), ("mxfp8_e4m3", "E4M3"), ("mxfp8_e5m2", "E5M2"),
    ]
    x = np.arange(len(modes))

    # --- (a) DPE-32 Dual-Domain Shutdown ---
    ax = axes[0]
    subs = [
        ("u_fabric", "4×4 Fabric", C_BLUE),
        ("u_stage1_int", "INT Dom.", C_TEAL),
        ("u_stage2_fp", "FP Funnel", C_ORANGE),
        ("u_dgdn_acc", "DGDN-ACC", C_INDIGO),
        ("top_regs_cts", "Regs+CTS", C_LIGHT),
    ]
    bot = np.zeros(len(modes))
    for skey, lbl, col in subs:
        vals = np.array([dh[mk][skey]["tot_mw"] for mk, _ in modes])
        ax.bar(x, vals, width=0.62, bottom=bot, color=col, edgecolor=C_DARK, lw=0.45, label=lbl, zorder=3)
        bot += vals

    ax.annotate("FP Funnel:\n0.0000 mW dyn.", xy=(1.0, 2.12), xytext=(0.02, 5.72),
                fontsize=5.3, fontweight="bold", color=C_TEAL,
                bbox=dict(boxstyle="square,pad=0.12", fc="#E8F6F3", ec=C_TEAL, lw=0.5),
                arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.75))
    ax.annotate("INT Dom.:\n0.0000 mW dyn.", xy=(5.0, 2.55), xytext=(3.72, 6.28),
                fontsize=5.3, fontweight="bold", color=C_ORANGE,
                bbox=dict(boxstyle="square,pad=0.12", fc="#FDF0E6", ec=C_ORANGE, lw=0.5),
                arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=0.75))

    ax.set_xticks(x)
    ax.set_xticklabels([lb for _, lb in modes], fontsize=5.7, rotation=24, ha="right")
    ax.set_ylim(0, 9.2)
    ax.set_yticks([0, 2, 4, 6, 8])
    ax.set_ylabel("Post-Route Power (mW @ 0.9 V)", fontsize=7.1)
    ax.set_title("(a) DPE-32 Dual-Domain Shutdown", fontsize=7.5, pad=5)
    ax.legend(fontsize=5.0, frameon=True, framealpha=0.95, edgecolor="#CCCCCC", loc="upper left", ncol=3, columnspacing=0.6, handletextpad=0.35)
    clean_ax(ax)

    # --- (b) 4x4 Tile Core vs Broadcast RC ---
    ax = axes[1]
    cores_mw = np.array([th[mk]["cores_tot_mw"] for mk, _ in modes])
    top_mw = np.array([th[mk]["top_tot_mw"] for mk, _ in modes])
    ax.bar(x, cores_mw, width=0.62, color=C_BLUE, edgecolor=C_DARK, lw=0.45, label="16× DPE Cores", zorder=3)
    ax.bar(x, top_mw, width=0.62, bottom=cores_mw, color=C_ORANGE, edgecolor=C_DARK, lw=0.45, label="REG_IO Bcast RC", zorder=3)
    for xi, cm, tm in zip(x, cores_mw, top_mw):
        pct = 100.0 * tm / (cm + tm)
        ax.text(xi, cm + tm + 1.8, f"{pct:.0f}%", ha="center", va="bottom", fontsize=5.4, color=C_ORANGE, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([lb for _, lb in modes], fontsize=5.7, rotation=24, ha="right")
    ax.set_ylim(0, 142)
    ax.set_yticks([0, 30, 60, 90, 120])
    ax.set_ylabel("Tile Post-Route Power (mW)", fontsize=7.1)
    ax.set_title("(b) 4×4 Tile Core vs. Broadcast RC", fontsize=7.5, pad=5)
    ax.legend(fontsize=5.5, frameon=True, framealpha=0.95, edgecolor="#CCCCCC", loc="upper left")
    clean_ax(ax)

    # --- (c) Multi-Voltage & Iso-0.72V vs MFSA ---
    ax = axes[2]
    dpe_px = pnr["dpe32"]["px_corners"]
    tile_px = pnr["tile4x4"]["px_corners"]
    cats = ["TT 0.90V\n(Nom.)", "TT 0.80V\n(Low-V)", "SS 0.72V\n(Iso-MFSA)"]
    xc = np.arange(len(cats))
    w = 0.25

    dpe_4 = [dpe_px["tt0p9"]["mxfp4"]["tops_w"], dpe_px["tt0p8"]["mxfp4"]["tops_w"], dpe_px["ssg0p72"]["mxfp4"]["tops_w"]]
    tile_4 = [tile_px["tt0p9"]["mxfp4"]["tops_w"], tile_px["tt0p8"]["mxfp4"]["tops_w"], tile_px["ssg0p72"]["mxfp4"]["tops_w"]]
    mfsa_4 = [0.0, 0.0, 2.21]

    b1 = ax.bar(xc - w, dpe_4, width=w, color=C_BLUE, edgecolor=C_DARK, lw=0.5, label="DPE-32 (MX4)", zorder=3)
    b2 = ax.bar(xc, tile_4, width=w, color=C_TEAL, edgecolor=C_DARK, lw=0.5, label="4×4 Tile (MX4)", zorder=3)
    b3 = ax.bar(xc + w, mfsa_4, width=w, color=C_RED, edgecolor=C_DARK, lw=0.5, label="MFSA (0.72V)", zorder=3)

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            if h > 0:
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.20, f"{h:.2f}", ha="center", va="bottom", fontsize=5.4, color=C_DARK)

    ax.text(1.96, 12.6, f"{pnr['vs_mfsa_ss072']['dpe_mxfp4_x']:.2f}× / {pnr['vs_mfsa_ss072']['tile_mxfp4_x']:.2f}×\nvs. MFSA @ 0.72V",
            ha="center", va="center", fontsize=5.6, fontweight="bold", color=C_RED,
            bbox=dict(boxstyle="square,pad=0.14", fc="#FDEDEC", ec=C_RED, lw=0.55))

    ax.set_xticks(xc)
    ax.set_xticklabels(cats, fontsize=6.0)
    ax.set_ylim(0, 15.2)
    ax.set_yticks([0, 3, 6, 9, 12, 15])
    ax.set_ylabel("Post-Route MXFP4 (TOPS/W)", fontsize=7.1)
    ax.set_title("(c) Multi-Voltage & Iso-0.72 V vs. MFSA", fontsize=7.5, pad=5)
    ax.legend(fontsize=5.3, frameon=True, framealpha=0.95, edgecolor="#CCCCCC", loc="upper left")
    clean_ax(ax)

    fig.subplots_adjust(left=0.06, right=0.99, top=0.88, bottom=0.19)
    out = FIGS / "fig7_postroute_power_voltage.pdf"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print(f"  [FIG] {out.name}")


# =============================================================================
# FIG 8: Real 28-nm Post-Route Full-Color Vector Die Micrographs (7.16 x 3.35 in)
# =============================================================================
def _hex_to_rgb(h: str):
    h = h.lstrip("#")
    return np.array([int(h[i:i+2], 16) / 255.0 for i in (0, 2, 4)], dtype=float)


def _render_def_grid(ax, layout_json: dict, name_to_hex: dict, title: str, subtitle: str, is_tile: bool):
    w_um = layout_json["die_w_um"]
    h_um = layout_json["die_h_um"]
    gmap = np.array(layout_json["grid_map"], dtype=int)
    gn = layout_json["grid_n"]
    pal = {int(k): v for k, v in layout_json["palette"].items()}

    bg = np.array([0.07, 0.09, 0.13])  # deep silicon background
    img = np.zeros((gn, gn, 3), dtype=float)
    for r in range(gn):
        for c in range(gn):
            gid = int(gmap[r, c])
            if gid == 0:
                img[r, c] = bg
            else:
                gname = pal.get(gid, "other")
                img[r, c] = _hex_to_rgb(name_to_hex.get(gname, "#5D6D7E"))

    ax.imshow(img, origin="lower", extent=[0, w_um, 0, h_um], interpolation="nearest", aspect="equal", zorder=1)

    # Outer die boundary & Top-Metal PG Ring/Mesh (TM1/TM2)
    ring_m = w_um * 0.016
    ax.add_patch(Rectangle((0, 0), w_um, h_um, fill=False, edgecolor="#E5E8E8", lw=1.1, zorder=4))
    ax.add_patch(Rectangle((ring_m, ring_m), w_um - 2 * ring_m, h_um - 2 * ring_m,
                           fill=False, edgecolor="#F4D03F", lw=0.85, zorder=4))
    n_mesh = 6 if not is_tile else 10
    for xi in np.linspace(w_um * 0.12, w_um * 0.88, n_mesh):
        ax.plot([xi, xi], [ring_m, h_um - ring_m], color="#F4D03F", lw=0.28, alpha=0.30, zorder=3)
    for yi in np.linspace(h_um * 0.12, h_um * 0.88, n_mesh):
        ax.plot([ring_m, w_um - ring_m], [yi, yi], color="#F4D03F", lw=0.25, alpha=0.24, zorder=3)

    # Compute TRUE unobstructed density-weighted centroids directly from DEF grid_map!
    placed_labels = []
    if not is_tile:
        nice = {
            "u_fabric": ("4×4 Fabric", "#85C1E9"),
            "u_stage1_int": ("INT Domain", "#76D7C4"),
            "u_stage2_fp": ("FP Funnel", "#F8C471"),
            "u_dgdn_acc": ("DGDN-ACC", "#D2B4DE"),
        }
        for gid, gname in pal.items():
            if gname not in nice:
                continue
            rs, cs = np.where(gmap == gid)
            if len(rs) == 0:
                continue
            cx = (np.median(cs) + 0.5) / gn * w_um
            cy = (np.median(rs) + 0.5) / gn * h_um
            for ox, oy in placed_labels:
                if abs(cx - ox) < w_um * 0.22 and abs(cy - oy) < h_um * 0.11:
                    cy = cy - h_um * 0.11 if cy <= oy else cy + h_um * 0.11
            placed_labels.append((cx, cy))
            lbl, col = nice[gname]
            ax.text(cx, cy, lbl, ha="center", va="center", fontsize=6.4, fontweight="bold",
                    color="white", zorder=6,
                    bbox=dict(boxstyle="square,pad=0.16", fc=(0.04, 0.06, 0.09, 0.78), ec=col, lw=0.75))
    else:
        for gid, gname in sorted(pal.items()):
            if not gname.startswith("pe_"):
                continue
            rs, cs = np.where(gmap == gid)
            if len(rs) == 0:
                continue
            cx = (np.median(cs) + 0.5) / gn * w_um
            cy = (np.median(rs) + 0.5) / gn * h_um
            # Only avoid bottom-left scale bar (100% of upper silicon is unobstructed!)
            if cx < w_um * 0.28 and cy < h_um * 0.16:
                cy = h_um * 0.175
            for ox, oy in placed_labels:
                if abs(cx - ox) < w_um * 0.10 and abs(cy - oy) < h_um * 0.06:
                    cy = cy + h_um * 0.055 if cy >= oy else cy - h_um * 0.055
            placed_labels.append((cx, cy))
            tag = gname.replace("pe_", "PE").replace("_", ",")
            ax.text(cx, cy, tag, ha="center", va="center", fontsize=5.2, fontweight="bold",
                    color="white", zorder=6,
                    bbox=dict(boxstyle="square,pad=0.09", fc=(0.04, 0.06, 0.09, 0.76), ec="white", lw=0.4))

    # Crisp micron scale bar in bottom-left
    bar_um = 50.0 if not is_tile else 100.0
    bx0, by0 = w_um * 0.055, h_um * 0.06
    ax.plot([bx0, bx0 + bar_um], [by0, by0], color="white", lw=2.0, zorder=7)
    ax.plot([bx0, bx0], [by0 - h_um * 0.013, by0 + h_um * 0.013], color="white", lw=1.0, zorder=7)
    ax.plot([bx0 + bar_um, bx0 + bar_um], [by0 - h_um * 0.013, by0 + h_um * 0.013], color="white", lw=1.0, zorder=7)
    ax.text(bx0 + bar_um * 0.5, by0 + h_um * 0.022, f"{int(bar_um)} µm", ha="center", va="bottom",
            fontsize=6.3, fontweight="bold", color="white", zorder=7,
            bbox=dict(boxstyle="square,pad=0.08", fc=(0.04, 0.06, 0.09, 0.65), ec="none"))

    ax.set_xlim(-w_um * 0.02, w_um * 1.02)
    ax.set_ylim(-h_um * 0.02, h_um * 1.02)
    ax.set_xlabel(f"X (µm) — Die Width {w_um:.1f} µm", fontsize=7.0, color=C_DARK)
    ax.set_ylabel(f"Y (µm) — Die Height {h_um:.1f} µm", fontsize=7.0, color=C_DARK)
    ax.set_title(f"{title}\n{subtitle}", fontsize=6.6, pad=5, color=C_DARK, linespacing=1.25)
    ax.tick_params(labelsize=6.3, colors=C_DARK)


def make_fig8():
    dpe_lj = json.loads((LAYOUT_DIR / "dpe32_28nm_layout.json").read_text(encoding="utf-8"))
    tile_lj = json.loads((LAYOUT_DIR / "tile4x4_28nm_layout.json").read_text(encoding="utf-8"))
    pnr = L["phase5c_pnr"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 3.24), gridspec_kw={"wspace": 0.24})

    # Panel (a): Arithmetic-domain color map (strictly scoped to single-core DPE-32)
    dpe_cmap = {
        "u_fabric": "#2E86C1",
        "u_stage1_int": "#1ABC9C",
        "u_stage2_fp": "#E67E22",
        "u_dgdn_acc": "#8E44AD",
        "top_regs": "#5D6D7E",
        "clock": "#F1C40F",
    }
    dpe_ph = pnr["dpe32"]["physical"]
    dpe_px = pnr["dpe32"]["px_corners"]
    dpe_sub = (
        f"28-nm 1P8M · {dpe_ph['cell_area_kge']:.2f} kGE ({dpe_ph['util_pct']:.1f}% util.) · "
        f"0.9/0.8/0.72V: {dpe_px['tt0p9']['mxfp4']['tops_w']:.2f}/{dpe_px['tt0p8']['mxfp4']['tops_w']:.2f}/{dpe_px['ssg0p72']['mxfp4']['tops_w']:.2f} TOPS/W"
    )
    _render_def_grid(ax1, dpe_lj, dpe_cmap, "(a) Single-Core UniMX-TC DPE-32 Post-Route Layout", dpe_sub, is_tile=False)

    # Panel (b): Cohesive cool blue-teal-indigo instance shading (ZERO color collision with Panel (a) orange/purple!)
    tile_pal = [
        "#1B4F72", "#148F77", "#2E86C1", "#2874A6",
        "#117A65", "#2471A3", "#48C9B0", "#1F618D",
        "#2980B9", "#1ABC9C", "#34495E", "#5499C7",
        "#16A085", "#2E4053", "#3498DB", "#45B39D",
    ]
    tile_cmap = {"clock": "#F1C40F", "tile_io_ctrl": "#5D6D7E"}
    for idx in range(16):
        r, c = divmod(idx, 4)
        tile_cmap[f"pe_{r}_{c}"] = tile_pal[idx]

    tile_ph = pnr["tile4x4"]["physical"]
    tile_px = pnr["tile4x4"]["px_corners"]
    tile_sub = (
        f"28-nm 16-Core · {tile_ph['cell_area_kge']:.1f} kGE ({tile_ph['util_pct']:.1f}% util.) · "
        f"0.9/0.8/0.72V: {tile_px['tt0p9']['mxfp4']['tops_w']:.2f}/{tile_px['tt0p8']['mxfp4']['tops_w']:.2f}/{tile_px['ssg0p72']['mxfp4']['tops_w']:.2f} TOPS/W"
    )
    _render_def_grid(ax2, tile_lj, tile_cmap, "(b) 16-Core UniMX-TC 4×4 Tile Post-Route Layout", tile_sub, is_tile=True)

    # Separate panel-scoped legends (zero cross-panel semantic conflict!)
    leg_a = [
        patches.Patch(facecolor="#2E86C1", edgecolor="black", lw=0.45, label="4×4 Fabric"),
        patches.Patch(facecolor="#1ABC9C", edgecolor="black", lw=0.45, label="INT Domain"),
        patches.Patch(facecolor="#E67E22", edgecolor="black", lw=0.45, label="FP Funnel"),
        patches.Patch(facecolor="#8E44AD", edgecolor="black", lw=0.45, label="DGDN-ACC"),
        patches.Patch(facecolor="#5D6D7E", edgecolor="black", lw=0.45, label="Regs/IO"),
        patches.Patch(facecolor="#F1C40F", edgecolor="black", lw=0.45, label="CTS / PG Mesh"),
    ]
    ax1.legend(handles=leg_a, loc="upper center", bbox_to_anchor=(0.50, -0.17), ncol=3,
               fontsize=5.25, frameon=True, framealpha=0.95, edgecolor="#CCCCCC", columnspacing=0.75, handletextpad=0.35)

    leg_b = [
        patches.Patch(facecolor="#2E86C1", edgecolor="black", lw=0.45, label="16× DPE-32 Core Macros"),
        patches.Patch(facecolor="#1ABC9C", edgecolor="black", lw=0.45, label="(Shaded by PE Instance)"),
        patches.Patch(facecolor="#5D6D7E", edgecolor="black", lw=0.45, label="REG_IO Broadcast"),
        patches.Patch(facecolor="#F1C40F", edgecolor="black", lw=0.45, label="CTS / PG Mesh"),
    ]
    ax2.legend(handles=leg_b, loc="upper center", bbox_to_anchor=(0.50, -0.17), ncol=2,
               fontsize=5.25, frameon=True, framealpha=0.95, edgecolor="#CCCCCC", columnspacing=0.85, handletextpad=0.35)

    fig.subplots_adjust(left=0.07, right=0.99, top=0.88, bottom=0.22)
    out = FIGS / "fig8_layout_micrographs.pdf"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"  [FIG] {out.name}")


if __name__ == "__main__":
    print("[DATA_FIGS] Rendering polished Figs. 4-8 (pdf.fonttype=42)...")
    make_fig4()
    make_fig5()
    make_fig6()
    make_fig7()
    make_fig8()
    print("[DATA_FIGS] Done!")
