r"""
Generate Publication-Grade IEEE TCAS-I / JSSC Hardware Schematics (Figs. 1-5) for UniMX-TC.

Architecture & Workflow:
  - Generates 5 native, editable draw.io (.drawio / mxGraph XML) schematics in `figures_drawio/`:
      1. fig1b_coupled_overview.drawio   (composed losslessly with Matplotlib Times New Roman Fig. 1(a))
      2. fig2_unimx_architecture.drawio  (5-stage DPE-32 pipeline, ungated R1_s->R2_s, glitch-free ICG, 1-OR bit-split)
      3. fig3a_split_slice_nvfp4.drawio  (Split-Slice dual CSA, 14-b CPA, Zero-LZC 50-b combiner + bit-field ruler)
      4. fig3b_fp_funnel_signfold.drawio (8-b left-align bar, 6-level expanding funnel, XOR 1's-comp, 5-b sign-fold)
      5. fig3c_rto_stage4.drawio         (Shared 40-b >>>, 40-b CPA, IEEE OR 1-OR RTO, IEEE XOR headroom guard)
  - Exports cropped pure-vector PDFs via local draw.io Desktop CLI (discovered via PATH / OS registry,
    with zero hardcoded machine-specific paths) and composes Fig. 1(a) + Fig. 1(b) at pure vector level.
  - Strict IEEE TCAS-I / JSSC ASIC visual discipline:
      * 100% pure black #000000 Times New Roman typography (zero gray web-UI subtitles or status dots)
      * Authentic IEEE Std 91 curved OR/XOR/AND logic gates, glitch-free ICG (active-low Latch + AND),
        circular +/- adders/subtractors, trapezoidal CSAs/MUXes, explicit register EN pins
      * Strict 90-degree Manhattan orthogonal wires (assertion-enforced)
      * Zero Type-3 fonts, zero unembedded fonts, zero rendered text spans < 4.5 pt
"""
from __future__ import annotations

import html
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pymupdf

mpl.rcParams["pdf.fonttype"] = 42
mpl.rcParams["ps.fonttype"] = 42
mpl.rcParams["font.family"] = "serif"
mpl.rcParams["font.serif"] = ["Times New Roman", "Times", "DejaVu Serif"]
mpl.rcParams["mathtext.fontset"] = "stix"
mpl.rcParams["axes.linewidth"] = 0.72
mpl.rcParams["xtick.major.width"] = 0.62
mpl.rcParams["ytick.major.width"] = 0.62

REPO = Path(__file__).resolve().parents[1]
FIGS = REPO / "figures_reproduced"
DRAWIO_DIR = REPO / "plotting" / "drawio_sources"
FIGS.mkdir(parents=True, exist_ok=True)
DRAWIO_DIR.mkdir(parents=True, exist_ok=True)

# Authentic Visio / IEEE TCAS-I Hardware Palette
C_BLK = "#000000"
C_REG = "#EAECEF"
C_MUX = "#F2F3F5"
C_TEAL = "#1B6B63"
C_TEAL_FILL = "#E8F4F2"
C_COPPER = "#A85824"
C_COPPER_FILL = "#FBF0E8"
C_NAVY = "#1B3B5A"
C_NAVY_FILL = "#EDF2F7"
C_RED = "#9E2A2B"
C_RED_FILL = "#FBEAEA"
C_DIV = "#88929B"

FONT = "Times New Roman"


def sub(txt: str, fs: float = 14.2) -> str:
    return f'<sub style="font-size:{fs:g}px">{txt}</sub>'


def sup(txt: str, fs: float = 12.5) -> str:
    return f'<sup style="font-size:{fs:g}px">{txt}</sup>'


# =============================================================================
# Cross-Platform Portable draw.io CLI Discovery (Zero Hardcoded Private Paths)
# =============================================================================
def find_drawio_cli() -> str:
    env_bin = os.environ.get("DRAWIO_CLI", "").strip()
    if env_bin and Path(env_bin).exists():
        return env_bin
    for name in ("draw.io", "drawio", "draw.io.exe"):
        found = shutil.which(name)
        if found:
            return found
    sys_name = platform.system()
    if sys_name == "Windows":
        cands: list[Path] = []
        for env_var in ("ProgramFiles", "ProgramFiles(x86)", "LOCALAPPDATA"):
            base = os.environ.get(env_var)
            if base:
                cands.append(Path(base) / "draw.io" / "draw.io.exe")
                cands.append(Path(base) / "Programs" / "draw.io" / "draw.io.exe")
        try:
            import winreg
            roots = [
                (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall"),
                (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\WOW6432Node\Microsoft\Windows\CurrentVersion\Uninstall"),
                (winreg.HKEY_CURRENT_USER, r"SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall"),
            ]
            for hkey, subkey in roots:
                try:
                    with winreg.OpenKey(hkey, subkey) as k:
                        for i in range(winreg.QueryInfoKey(k)[0]):
                            try:
                                sk_name = winreg.EnumKey(k, i)
                                with winreg.OpenKey(k, sk_name) as sk:
                                    dname, _ = winreg.QueryValueEx(sk, "DisplayName")
                                    if "draw.io" in str(dname).lower() or "diagrams.net" in str(dname).lower():
                                        for val_name in ("InstallLocation", "UninstallString", "DisplayIcon"):
                                            try:
                                                v, _ = winreg.QueryValueEx(sk, val_name)
                                                v = str(v).strip().strip('"').split(",")[0]
                                                p = Path(v)
                                                if p.is_file():
                                                    cands.append(p.parent / "draw.io.exe")
                                                elif p.is_dir():
                                                    cands.append(p / "draw.io.exe")
                                            except OSError:
                                                pass
                            except OSError:
                                pass
                except OSError:
                    pass
        except ImportError:
            pass
        for c in cands:
            if c.exists():
                return str(c)
    elif sys_name == "Darwin":
        for p in (
            Path("/Applications/draw.io.app/Contents/MacOS/draw.io"),
            Path.home() / "Applications/draw.io.app/Contents/MacOS/draw.io",
        ):
            if p.exists():
                return str(p)
    raise FileNotFoundError(
        "draw.io Desktop CLI not found. Install draw.io (>= v26) or set DRAWIO_CLI."
    )


def export_drawio(dio_bin: str, src: Path, out_pdf: Path, out_png: Path | None = None) -> None:
    if out_png is not None:
        cmd_png = [dio_bin, "-x", "-f", "png", "-s", "2", "-b", "10", "--theme", "light", "-o", str(out_png), str(src)]
        res = subprocess.run(cmd_png, capture_output=True, text=True, timeout=60)
        if res.returncode != 0 or not out_png.exists():
            raise RuntimeError(f"draw.io PNG export failed for {src.name}: {res.stderr}")
    cmd_pdf = [dio_bin, "-x", "-f", "pdf", "--crop", "--theme", "light", "-o", str(out_pdf), str(src)]
    res = subprocess.run(cmd_pdf, capture_output=True, text=True, timeout=60)
    if res.returncode != 0 or not out_pdf.exists():
        raise RuntimeError(f"draw.io PDF export failed for {src.name}: {res.stderr}")


# =============================================================================
# Reusable Orthogonal VLSI Draw.io XML Builder
# =============================================================================
class DrawioBuilder:
    def __init__(self) -> None:
        self._id = 2
        self._cells: list[str] = []

    def next_id(self, prefix: str = "c") -> str:
        cid = f"{prefix}_{self._id}"
        self._id += 1
        return cid

    @staticmethod
    def _esc(val: str) -> str:
        return html.escape(val, quote=True)

    def vertex(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        value: str = "",
        style: str = "",
        parent: str = "1",
        cid: str | None = None,
    ) -> str:
        cid = cid or self.next_id("v")
        self._cells.append(
            f'        <mxCell id="{cid}" value="{self._esc(value)}" '
            f'style="{style}" vertex="1" parent="{parent}">\n'
            f'          <mxGeometry x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" as="geometry" />\n'
            f'        </mxCell>'
        )
        return cid

    def edge(
        self,
        points: list[tuple[float, float]] | None = None,
        style: str = "",
        value: str = "",
        parent: str = "1",
        cid: str | None = None,
    ) -> str:
        cid = cid or self.next_id("e")
        geom_inner: list[str] = []
        if points:
            sx, sy = points[0]
            tx, ty = points[-1]
            geom_inner.append(f'            <mxPoint x="{sx:g}" y="{sy:g}" as="sourcePoint" />')
            geom_inner.append(f'            <mxPoint x="{tx:g}" y="{ty:g}" as="targetPoint" />')
            mid = points[1:-1]
            if mid:
                geom_inner.append('            <Array as="points">')
                for px, py in mid:
                    geom_inner.append(f'              <mxPoint x="{px:g}" y="{py:g}" />')
                geom_inner.append('            </Array>')
        inner_str = "\n".join(geom_inner)
        self._cells.append(
            f'        <mxCell id="{cid}" value="{self._esc(value)}" '
            f'style="{style}" edge="1" parent="{parent}">\n'
            f'          <mxGeometry relative="1" as="geometry">\n'
            f'{inner_str}\n'
            f'          </mxGeometry>\n'
            f'        </mxCell>'
        )
        return cid

    def box(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        title: str,
        subtitle: str = "",
        fill: str = "#FFFFFF",
        stroke: str = C_BLK,
        sw: float = 1.65,
        fs: float = 15.5,
        sub_fs: float = 14.0,
        bold: bool = True,
        dashed: bool = False,
        cid: str | None = None,
    ) -> str:
        t_inner = f"<b>{title}</b>" if bold else title
        val = f'<font style="font-size:{fs:g}px" color="{C_BLK}">{t_inner}</font>'
        if subtitle:
            val += f'<br><font style="font-size:{sub_fs:g}px" color="{C_BLK}">{subtitle}</font>'
        style = (
            f"rounded=0;whiteSpace=wrap;html=1;"
            f"fillColor={fill};strokeColor={stroke};strokeWidth={sw:g};"
            f"fontFamily={FONT};align=center;verticalAlign=middle;"
            f"spacingTop=2;spacingBottom=2;spacingLeft=3;spacingRight=3;"
        )
        if dashed:
            style += "dashed=1;dashPattern=5 3;"
        return self.vertex(x, y, w, h, value=val, style=style, cid=cid)

    def stack_box(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        title: str,
        subtitle: str = "",
        n: int = 3,
        dx: float = -4.0,
        dy: float = -4.0,
        fill: str = "#FFFFFF",
        stroke: str = C_BLK,
        sw: float = 1.65,
        fs: float = 15.5,
        sub_fs: float = 14.0,
    ) -> str:
        for i in range(n - 1, 0, -1):
            bf = "#E5E7EB" if i == n - 1 else "#F3F4F6"
            self.vertex(
                x + i * dx, y + i * dy, w, h, value="",
                style=f"rounded=0;whiteSpace=wrap;html=1;fillColor={bf};strokeColor={stroke};strokeWidth={sw * 0.85:g};",
            )
        return self.box(x, y, w, h, title, subtitle, fill=fill, stroke=stroke, sw=sw, fs=fs, sub_fs=sub_fs)

    def pipe_reg(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        label: str,
        fill: str = C_REG,
        stroke: str = C_BLK,
        fs: float = 15.0,
        en_side: str | None = None,
        en_y: float | None = None,
    ) -> str:
        cid = self.box(x, y, w, h, label, "", fill=fill, stroke=stroke, sw=1.8, fs=fs)
        tw, th = 14, 10
        self.vertex(
            x + (w - tw) / 2, y + h - th, tw, th, value="",
            style=f"triangle;whiteSpace=wrap;html=1;direction=north;fillColor=#FFFFFF;strokeColor={stroke};strokeWidth=1.35;",
        )
        if en_side and en_y is not None:
            ex = x + 1 if en_side == "left" else x + w - 26
            al = "left" if en_side == "left" else "right"
            self.text(ex, en_y - 9, 26, 18, "EN", fs=13.5, bold=True, align=al)
        return cid

    def csa_trap(self, x: float, y: float, w: float, h: float, title: str, subtitle: str = "", fs: float = 14.5, sub_fs: float = 13.0) -> str:
        val = f'<font style="font-size:{fs:g}px" color="{C_BLK}"><b>{title}</b></font>'
        if subtitle:
            val += f'<br><font style="font-size:{sub_fs:g}px" color="{C_BLK}">{subtitle}</font>'
        style = (
            f"shape=trapezoid;perimeter=trapezoidPerimeter;whiteSpace=wrap;html=1;"
            f"fixedSize=1;size=14;flipV=1;fillColor=#FFFFFF;strokeColor={C_BLK};"
            f"strokeWidth=1.65;fontFamily={FONT};align=center;verticalAlign=middle;"
        )
        return self.vertex(x, y, w, h, value=val, style=style)

    def mux_trap(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        orient: str = "right",
        fill: str = C_MUX,
        stroke: str = C_BLK,
        label: str = "",
        fs: float = 13.5,
    ) -> str:
        val = f'<font style="font-size:{fs:g}px" color="{C_BLK}">{label}</font>' if label else ""
        if orient == "right":
            style = (
                f"shape=trapezoid;perimeter=trapezoidPerimeter;whiteSpace=wrap;html=1;"
                f"fixedSize=1;size=12;direction=south;fillColor={fill};strokeColor={stroke};"
                f"strokeWidth=1.65;fontFamily={FONT};align=center;verticalAlign=middle;"
            )
        else:
            style = (
                f"shape=trapezoid;perimeter=trapezoidPerimeter;whiteSpace=wrap;html=1;"
                f"fixedSize=1;size=12;flipV=1;fillColor={fill};strokeColor={stroke};"
                f"strokeWidth=1.65;fontFamily={FONT};align=center;verticalAlign=middle;"
            )
        return self.vertex(x, y, w, h, value=val, style=style)

    def arith_circle(self, cx: float, cy: float, sym: str, r: float = 19, fill: str = "#FFFFFF", stroke: str = C_BLK) -> str:
        val = f'<font style="font-size:21px" color="{C_BLK}"><b>{sym}</b></font>'
        return self.vertex(
            cx - r, cy - r, 2 * r, 2 * r, value=val,
            style=(
                f"ellipse;whiteSpace=wrap;html=1;aspect=fixed;fillColor={fill};"
                f"strokeColor={stroke};strokeWidth=1.75;fontFamily={FONT};"
                f"align=center;verticalAlign=middle;"
            ),
        )

    def logic_gate(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        op: str = "or",
        direction: str = "east",
        fill: str = "#FFFFFF",
        stroke: str = C_BLK,
    ) -> str:
        style = (
            f"shape=mxgraph.electrical.logic_gates.logic_gate;operation={op};"
            f"direction={direction};shadow=0;dashed=0;html=1;"
            f"fillColor={fill};strokeColor={stroke};strokeWidth=1.65;"
        )
        return self.vertex(x, y, w, h, value="", style=style)

    def wire(
        self,
        pts: list[tuple[float, float]],
        color: str = C_BLK,
        sw: float = 1.55,
        dashed: bool = False,
        arrow: bool = True,
        jump: bool = False,
    ) -> str:
        for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
            assert abs(x0 - x1) < 1e-4 or abs(y0 - y1) < 1e-4, f"Diagonal wire: {(x0, y0)} -> {(x1, y1)}"
        end_arrow = "block;endFill=1;endSize=5.5" if arrow else "none;endFill=0"
        style = (
            f"edgeStyle=none;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;"
            f"strokeColor={color};strokeWidth={sw:g};endArrow={end_arrow};startArrow=none;"
        )
        if dashed:
            style += "dashed=1;dashPattern=5 3;"
        if jump:
            style += "jumpStyle=arc;jumpSize=7;"
        return self.edge(points=pts, style=style)

    def dot(self, cx: float, cy: float, color: str = C_BLK, r: float = 3.4) -> str:
        return self.vertex(
            cx - r, cy - r, 2 * r, 2 * r, value="",
            style=f"ellipse;html=1;fillColor={color};strokeColor={color};strokeWidth=0.5;",
        )

    def bubble(self, cx: float, cy: float, r: float = 3.5) -> str:
        return self.vertex(
            cx - r, cy - r, 2 * r, 2 * r, value="",
            style=f"ellipse;html=1;fillColor=#FFFFFF;strokeColor={C_BLK};strokeWidth=1.35;",
        )

    def bus_slash(
        self,
        cx: float,
        cy: float,
        bits: str,
        dx: float = 0,
        dy: float = -22,
        w: float = 48,
        color: str = C_BLK,
        align: str = "center",
        fs: float = 14.0,
    ) -> None:
        self.edge(
            points=[(cx - 5, cy + 5), (cx + 5, cy - 5)],
            style=f"endArrow=none;html=1;strokeColor={color};strokeWidth=1.4;",
        )
        self.text(cx + dx - w / 2, cy + dy, w, 19, bits, fs=fs, color=color, align=align)

    def text(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        val: str,
        fs: float = 14.5,
        color: str = C_BLK,
        bold: bool = False,
        italic: bool = False,
        align: str = "center",
        valign: str = "middle",
        bg: str | None = None,
    ) -> str:
        inner = val
        if italic:
            inner = f"<i>{inner}</i>"
        if bold:
            inner = f"<b>{inner}</b>"
        html_val = f'<font style="font-size:{fs:g}px" color="{color}">{inner}</font>'
        style = (
            f"text;html=1;strokeColor=none;fillColor={bg or 'none'};"
            f"fontFamily={FONT};align={align};verticalAlign={valign};"
            f"whiteSpace=wrap;spacing=1;"
        )
        return self.vertex(x, y, w, h, value=html_val, style=style)

    def to_xml(self, diag_id: str, diag_name: str, page_w: int, page_h: int) -> str:
        cells_xml = "\n".join(self._cells)
        return (
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            '<mxfile host="app.diagrams.net" agent="UniMX-TC Drawio Generator" version="33.0.6">\n'
            f'  <diagram id="{diag_id}" name="{diag_name}">\n'
            f'    <mxGraphModel dx="{page_w}" dy="{page_h}" grid="1" gridSize="10" guides="1" '
            f'tooltips="1" connect="1" arrows="1" fold="1" page="1" pageScale="1" '
            f'pageWidth="{page_w}" pageHeight="{page_h}" math="0" shadow="0" adaptiveColors="auto">\n'
            '      <root>\n'
            '        <mxCell id="0" />\n'
            '        <mxCell id="1" parent="0" />\n'
            f'{cells_xml}\n'
            '      </root>\n'
            '    </mxGraphModel>\n'
            '  </diagram>\n'
            '</mxfile>\n'
        )


# =============================================================================
# FIG 1(a) (Matplotlib Times New Roman) + FIG 1(b) (Native .drawio) -> FIG 1
# =============================================================================
def build_fig1a_pdf(out_pdf: Path) -> None:
    fig, ax = plt.subplots(figsize=(3.14, 2.08))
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
    spans = [9, 11, 13, 14, 19, 23, 37, 37, 65]
    cols = [C_TEAL] * 5 + [C_COPPER] * 4
    y = np.arange(len(fmts))
    ax.barh(y, spans, height=0.62, color=cols, edgecolor=C_BLK, linewidth=0.58, zorder=3)

    ax.axvline(19.0, color=C_TEAL, linestyle="--", linewidth=0.85, zorder=4)
    ax.axvline(37.0, color=C_COPPER, linestyle=":", linewidth=0.85, zorder=4)

    for yi, sp in zip(y, spans):
        if sp in (13, 14, 19):
            ax.text(sp - 0.9, yi, f"{sp}", va="center", ha="right",
                    fontsize=6.3, fontweight="bold", color="white", zorder=5)
        elif sp == 37:
            ax.text(sp + 1.3, yi, "37 (36 u.)", va="center", ha="left", fontsize=6.2, color=C_BLK, zorder=5)
        elif sp == 65:
            ax.text(sp + 1.3, yi, "65 (36 fnl.)", va="center", ha="left", fontsize=6.2, color=C_BLK, zorder=5)
        else:
            ax.text(sp + 1.3, yi, f"{sp}", va="center", ha="left", fontsize=6.3, color=C_BLK, zorder=5)

    ax.text(9.5, 9.20, "INT Domain", ha="center", va="center",
            fontsize=6.25, fontweight="bold", color=C_TEAL,
            bbox=dict(boxstyle="square,pad=0.14", fc=C_TEAL_FILL, ec=C_TEAL, lw=0.6))
    ax.text(55.0, 9.20, "FP Funnel Domain", ha="center", va="center",
            fontsize=6.25, fontweight="bold", color=C_COPPER,
            bbox=dict(boxstyle="square,pad=0.14", fc=C_COPPER_FILL, ec=C_COPPER, lw=0.6))

    ax.set_yticks(y)
    ax.set_yticklabels(fmts, fontsize=6.5, color=C_BLK)
    ax.set_xlim(0, 92)
    ax.set_ylim(-0.65, 10.15)
    ax.set_xticks([0, 19, 37, 65, 85])
    for sp_name in ("top", "right", "bottom", "left"):
        ax.spines[sp_name].set_visible(True)
        ax.spines[sp_name].set_color(C_BLK)
        ax.spines[sp_name].set_linewidth(0.72)
    ax.tick_params(axis="both", direction="in", top=False, right=False, length=2.6, width=0.62, labelsize=6.5, colors=C_BLK)
    ax.set_xlabel(r"Signed Intra-Block Span $W_{\mathrm{span}}$ (bits)", fontsize=7.3, color=C_BLK)
    ax.set_title("(a) 7.2× Intra-Block Bit-Span Split (9–65 b)", fontsize=7.7, fontweight="bold", pad=5, color=C_BLK)
    ax.grid(axis="x", linestyle=":", linewidth=0.45, color="#C8D0D8", alpha=0.85, zorder=0)

    fig.subplots_adjust(left=0.31, right=0.98, top=0.88, bottom=0.18)
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def build_fig1b_xml() -> str:
    b = DrawioBuilder()
    # Canvas ~ 760 x 375 px -> rendered at 3.94 in wide (scale = 0.373 pt/px) -> H ≈ 1.95 in!
    # Font sizes: 15.5-17 px -> 5.8-6.4 pt; 13.5-14.5 px -> 5.0-5.4 pt (ZERO < 4.5 pt!)

    b.text(10, 4, 740, 26, "(b) Coupled Dual-Domain Reduction &amp; Deferred RTO Accumulation",
           fs=17.5, bold=True, align="center")

    # Top Architectural Coupling Feedback Arrow (DGDN-ACC -> Split-Slice Dual CSA)
    b.wire([(608, 104), (608, 62), (306, 62), (306, 104)], color=C_NAVY, sw=1.55, dashed=True)
    b.text(286, 36, 360, 22, "Unnormalized 2's-comp intake removes front-end block LZC",
           fs=14.0, color=C_NAVY, italic=True, align="center")

    # Left: 16x 4x4 Mul Array (UP-LEFT stack -> flush right edge at x=122)
    b.stack_box(
        18, 146, 104, 128,
        "16&times; 4&times;4<br>Mul Array", "(256 atoms)",
        n=3, dx=-4, dy=-4, fs=16, sub_fs=14,
    )

    # R1 INT & R1 FP Pipeline Registers with explicit EN pins!
    b.pipe_reg(150, 96, 38, 106, "R1<br>INT", en_side="left", en_y=182, fs=15)
    b.pipe_reg(150, 222, 38, 106, "R1<br>FP", en_side="left", en_y=308, fs=15)

    b.wire([(122, 180), (134, 180), (134, 142), (150, 142)], sw=1.65)
    b.wire([(122, 236), (134, 236), (134, 268), (150, 268)], sw=1.65)
    # Clamping EN lines from clean bottom-left en_int/fp control bus
    b.wire([(132, 352), (141, 352), (141, 182), (150, 182)], color=C_RED, sw=1.35, dashed=True, jump=True)
    b.dot(141, 308, color=C_RED, r=3.0)
    b.wire([(141, 308), (150, 308)], color=C_RED, sw=1.35, dashed=True)
    b.text(2, 336, 128, 38, "Idle R1 clamped:<br><b>0.0000 mW</b> dyn.", fs=13.5, color=C_RED, align="center")

    # Middle Top: INT Domain; Middle Bottom: FP Funnel Domain
    b.box(
        214, 104, 186, 94,
        "Split-Slice Dual CSA<br>&amp; Zero-LZC Combiner",
        f"<i>W</i>{sub('span')} &le; 19 b &middot; 0 blk LZC",
        fill=C_TEAL_FILL, stroke=C_TEAL, sw=1.7, fs=15, sub_fs=13.5,
    )
    b.box(
        214, 228, 186, 94,
        "6-Lvl Unsigned Funnel<br>&amp; 5-b Sign-Fold CSA",
        f"<i>W</i>{sub('span')} &ge; 23 b &middot; 8 &rarr; 36 b",
        fill=C_COPPER_FILL, stroke=C_COPPER, sw=1.7, fs=15, sub_fs=13.5,
    )
    b.wire([(188, 151), (214, 151)], color=C_TEAL, sw=1.7)
    b.wire([(188, 275), (214, 275)], color=C_COPPER, sw=1.7)

    # Uniform 2:1 Domain MUX with explicit is_int select
    b.mux_trap(424, 160, 24, 106, orient="right")
    b.wire([(400, 151), (412, 151), (412, 188), (424, 188)], color=C_TEAL, sw=1.65)
    b.wire([(400, 275), (412, 275), (412, 238), (424, 238)], color=C_COPPER, sw=1.65)
    b.wire([(436, 286), (436, 259)], sw=1.35, dashed=True)
    b.text(406, 286, 60, 20, "<i>is_int</i>", fs=14, align="center")

    # Right Top: DGDN-ACC (with authentic iconic IEEE OR gate symbol inside!)
    b.vertex(
        496, 104, 250, 124, value="",
        style=f"rounded=0;whiteSpace=wrap;html=1;fillColor={C_NAVY_FILL};strokeColor={C_NAVY};strokeWidth=1.75;",
    )
    b.text(500, 110, 242, 46, "<b>2's-Comp 1-OR RTO<br>Deferred Acc. (DGDN-ACC)</b>", fs=15.2, align="center")
    b.logic_gate(516, 166, 40, 24, op="or", direction="east", fill=C_RED_FILL, stroke=C_RED)
    b.text(564, 160, 174, 38, f"40-b sQ9.30 &middot; 10-b <i>E</i>{sub('anchor')}<br>LSB-only RTO + 1-b guard",
           fs=13.5, align="left")
    b.wire([(504, 172), (516, 172)], sw=1.35, arrow=False)
    b.wire([(504, 184), (516, 184)], color=C_RED, sw=1.35, arrow=False)
    b.wire([(556, 178), (564, 178)], sw=1.35, arrow=False)

    # /50 bus from MUX -> DGDN-ACC
    b.wire([(448, 213), (470, 213), (470, 166), (496, 166)], sw=1.75)
    b.bus_slash(470, 190, "50", dx=18, dy=-9, w=24, align="left", fs=14)

    # Right Bottom: Last-Gated RNE Finalizer + compact ICG Latch/AND icon on left!
    b.box(
        526, 276, 220, 74,
        "Last-Gated RNE Finalizer",
        "Idle &gt;96.8% cyc (<i>K</i> &ge; 1,024)",
        fill=C_MUX, stroke=C_BLK, sw=1.65, dashed=True, fs=15, sub_fs=13.5,
    )
    b.wire([(636, 228), (636, 276)], color=C_TEAL, sw=1.65, dashed=True)
    b.bus_slash(636, 252, "40 (r4_last)", dx=48, dy=-10, w=86, color=C_TEAL, align="left", fs=13.5)

    # Mini Glitch-Free ICG block feeding Finalizer left edge
    b.box(466, 294, 42, 36, "ICG", "", fill="#FFFFFF", stroke=C_BLK, sw=1.4, fs=14.0)
    b.wire([(508, 312), (526, 312)], color=C_RED, sw=1.4, dashed=True)
    b.text(454, 332, 66, 18, "L+AND", fs=14.0, align="center")

    return b.to_xml("fig1b_coupled", "Fig1b-Coupled-Overview", page_w=760, page_h=382)


def compose_fig1_pdf(fig1a_pdf: Path, fig1b_pdf: Path, out_pdf: Path) -> None:
    """Losslessly vector-compose Fig. 1(a) and Fig. 1(b) into one 7.16-in pure-vector PDF."""
    da = pymupdf.open(fig1a_pdf)
    db = pymupdf.open(fig1b_pdf)
    ra = da[0].rect
    rb = db[0].rect

    total_w = 7.16 * 72.0  # 515.52 pt
    gap = 9.0
    # Match visual heights cleanly while preserving exact aspect ratios
    w_a = 228.0
    h_a = w_a * (ra.height / ra.width)
    w_b = total_w - w_a - gap
    h_b = w_b * (rb.height / rb.width)
    out_h = max(h_a, h_b)

    doc = pymupdf.open()
    pg = doc.new_page(width=total_w, height=out_h)
    ya = (out_h - h_a) * 0.5
    yb = (out_h - h_b) * 0.5
    pg.show_pdf_page(pymupdf.Rect(0, ya, w_a, ya + h_a), da, 0)
    pg.show_pdf_page(pymupdf.Rect(w_a + gap, yb, total_w, yb + h_b), db, 0)
    doc.save(out_pdf, garbage=4, deflate=True)
    doc.close()
    da.close()
    db.close()


# =============================================================================
# FIG 2 (Double-Col): 5-Stage DPE-32 Datapath Schematic (v3.2 ASIC Sign-Off)
# =============================================================================
def build_fig2_xml() -> str:
    b = DrawioBuilder()

    stage_headers = [
        (74,   184, "Stage 1: Sub-Byte Fabric"),
        (344,  288, "Stage 2: Dual-Domain Reduction"),
        (706,  176, "Stage 3: Scaler &amp; LSD"),
        (926,  210, "Stage 4: DGDN-ACC"),
        (1214, 134, "Stage 5: Finalizer"),
    ]
    for sx, sw, lbl in stage_headers:
        b.text(sx, 4, sw, 24, lbl, fs=16.5, color=C_BLK, bold=True, align="center")

    for bx in (284, 688, 896, 1184, 1368):
        b.edge(
            points=[(bx, 32), (bx, 480)],
            style=f"endArrow=none;html=1;strokeColor={C_DIV};strokeWidth=1.05;dashed=1;dashPattern=3 4;",
        )

    # Domain & Accumulator Dashed Grouping Frames
    b.vertex(
        344, 60, 288, 192,
        value=f'<font style="font-size:15px" color="{C_TEAL}"><b>Integer Domain (&le;19 b, Fig. 3)</b></font>',
        style=(
            f"rounded=0;whiteSpace=wrap;html=1;fillColor=#FFFFFF;strokeColor={C_TEAL};"
            f"strokeWidth=1.55;dashed=1;dashPattern=6 3;fontFamily={FONT};"
            f"align=left;verticalAlign=top;spacingLeft=8;spacingTop=4;pointerEvents=0;"
        ),
    )
    b.vertex(
        344, 264, 288, 182,
        value=f'<font style="font-size:15px" color="{C_COPPER}"><b>FP Funnel Domain (&ge;23 b, Fig. 4)</b></font>',
        style=(
            f"rounded=0;whiteSpace=wrap;html=1;fillColor=#FFFFFF;strokeColor={C_COPPER};"
            f"strokeWidth=1.55;dashed=1;dashPattern=6 3;fontFamily={FONT};"
            f"align=left;verticalAlign=top;spacingLeft=8;spacingTop=4;pointerEvents=0;"
        ),
    )
    b.vertex(
        926, 52, 210, 394,
        value=f'<font style="font-size:15px" color="{C_NAVY}"><b>Deferred RTO (Fig. 5)</b></font>',
        style=(
            f"rounded=0;whiteSpace=wrap;html=1;fillColor=#FFFFFF;strokeColor={C_NAVY};"
            f"strokeWidth=1.55;dashed=1;dashPattern=6 3;fontFamily={FONT};"
            f"align=left;verticalAlign=top;spacingLeft=8;spacingTop=4;pointerEvents=0;"
        ),
    )

    # Primary Inputs
    b.text(-6, 118, 52, 24, "W, A", fs=15.5, bold=True, align="right")
    b.wire([(48, 130), (92, 130)], sw=1.75)
    b.bus_slash(64, 130, "2&times;128", dx=-2, dy=-22, w=48, fs=14)

    b.text(-6, 246, 52, 24, "SW, SA", fs=15, bold=True, align="right")
    b.wire([(48, 258), (88, 258)], sw=1.65)
    b.bus_slash(64, 258, "4&times;8", dx=-2, dy=-22, w=38, fs=14)

    b.text(-4, 366, 78, 44, "Mode, ChSel<br>acc_clr, Last", fs=13.5, align="right")
    b.wire([(76, 388), (88, 388)], sw=1.5)

    # STAGE 1
    b.stack_box(
        92, 84, 122, 98,
        "16&times; 4&times;4<br>Mul Array", "2&times;2 / 3&times;3 / 4&times;4",
        n=3, dx=-4, dy=-4, fs=15.5, sub_fs=14,
    )
    b.box(
        88, 214, 130, 88,
        f"Scale Decode<br>&amp; 16&rarr;4 <i>e</i>{sub('max')}", "UE8M0 / UE4M3",
        fs=15, sub_fs=14,
    )
    b.box(
        88, 350, 130, 76,
        "Mode &amp; Exc.<br>Decoder", "is_int, is_fp",
        fs=15, sub_fs=14,
    )

    # R1 Bank + UNGATED sideband R1_s
    b.box(266, 36, 36, 34, f"R1{sub('s')}", "", fill=C_REG, stroke=C_BLK, sw=1.65, fs=14)
    b.pipe_reg(266, 74, 36, 134, "R1<br>INT", en_side="left", en_y=190)
    b.pipe_reg(266, 224, 36, 122, "R1<br>FP", en_side="left", en_y=324)
    b.pipe_reg(266, 362, 36, 64, "R1<br>Ctrl", fs=14.5)

    b.wire([(218, 226), (226, 226), (226, 53), (266, 53)], sw=1.35, dashed=True, jump=True)
    b.wire([(214, 114), (266, 114)], sw=1.7)
    b.wire([(218, 240), (235, 240), (235, 148), (266, 148)], sw=1.5, jump=True)
    b.wire([(214, 156), (244, 156), (244, 254), (266, 254)], sw=1.5, jump=True)
    b.wire([(218, 286), (266, 286)], sw=1.55)
    b.wire([(218, 396), (266, 396)], sw=1.5)

    b.wire([(218, 368), (254, 368), (254, 190), (266, 190)], color=C_RED, sw=1.35, dashed=True, jump=True)
    b.dot(254, 324, color=C_RED, r=3.0)
    b.wire([(254, 324), (266, 324)], color=C_RED, sw=1.35, dashed=True)
    b.text(184, 325, 64, 18, "en_int/fp", fs=14.2, color=C_RED, italic=True, align="right")

    # STAGE 2A: Integer Domain (Scale Mul bumped up 4 px so MX4 /14 floats cleanly with zero touch!)
    b.csa_trap(358, 108, 102, 54, "2&times; 16&times;10-b<br>Split CSA", fs=14)
    b.arith_circle(409, 212, "+", r=19)
    b.text(336, 199, 44, 26, "14-b<br>CPA", fs=13.5, bold=True, align="right")

    b.stack_box(
        488, 104, 94, 50,
        "2&times; 13&times;8<br>Scale Mul", "",
        n=2, dx=4.5, dy=-4.5, fs=14,
    )
    b.box(
        484, 190, 102, 46,
        "Zero-LZC<br>50-b Merge", "",
        fill=C_TEAL_FILL, stroke=C_BLK, fs=14,
    )
    b.mux_trap(602, 128, 22, 102, orient="right")
    b.wire([(613, 108), (613, 134)], sw=1.3, dashed=True)
    b.text(586, 88, 52, 18, "sel_sub", fs=14.2, italic=True, align="center")

    b.wire([(302, 134), (364, 134)], sw=1.65)
    b.bus_slash(322, 134, "304", dy=-22, w=34, fs=14)

    b.wire([(302, 88), (540, 88), (540, 99.5)], sw=1.4)
    b.text(544, 76, 48, 20, f"&mu;{sub('0')}, &mu;{sub('1')}", fs=14, align="left")

    b.wire([(409, 162), (409, 193)], sw=1.55)
    b.wire([(454, 134), (488, 134)], sw=1.55)

    # MX4 /14 bypass channel cleanly centered between Scale Mul bottom (154) and Zero-LZC top (190)!
    b.dot(472, 134)
    b.wire([(472, 134), (472, 178), (602, 178)], sw=1.45)
    b.text(476, 157, 62, 18, "MX4 /14", fs=13.5, bold=True, align="center")

    b.wire([(550, 154), (550, 190)], sw=1.5, jump=True)
    b.wire([(586, 206), (602, 206)], sw=1.55)
    b.wire([(428, 212), (452, 212), (452, 242), (592, 242), (592, 218), (602, 218)], sw=1.45)

    # STAGE 2B: FP Funnel Domain
    b.box(
        358, 304, 108, 52,
        f"4&rarr;1 <i>e</i>{sub('max')}<br>&amp; &Delta;<i>e</i>{sub('i')}[5:0]", "",
        fs=14,
    )
    b.stack_box(
        362, 378, 104, 54,
        "16&times; 6-Lvl<br>Funnel", "8 &rarr; 36 b",
        n=2, dx=-4, dy=4, fs=14, sub_fs=13.5,
    )
    b.csa_trap(498, 306, 118, 54, "16-in 36-b<br>Unsigned CSA", fs=14)
    b.arith_circle(557, 404, "&minus;", r=19, fill=C_COPPER_FILL)
    b.text(476, 390, 56, 30, "5-b Sign<br>Fold", fs=13.5, bold=True, align="right")

    b.wire([(302, 290), (328, 290), (328, 330), (358, 330)], sw=1.5)
    b.wire([(302, 258), (313, 258), (313, 405), (362, 405)], sw=1.65)
    b.bus_slash(313, 356, "256", dx=14, dy=-22, w=30, align="center", fs=14)
    b.wire([(412, 356), (412, 378)], sw=1.45)
    b.wire([(466, 405), (472, 405), (472, 294), (557, 294), (557, 306)], sw=1.55)
    b.wire([(557, 360), (557, 385)], sw=1.55)

    # Domain 2:1 MUX + UNIFIED SPINE R2 + R2_s
    b.mux_trap(640, 192, 22, 112, orient="right")
    b.wire([(624, 179), (634, 179), (634, 222), (640, 222)], sw=1.65)
    b.wire([(576, 404), (634, 404), (634, 274), (640, 274)], sw=1.65)

    b.wire([(302, 396), (308, 396), (308, 462), (651, 462), (651, 297)], sw=1.35, dashed=True)
    b.text(404, 462, 170, 20, "is_int (domain select)", fs=13.5, italic=True)

    b.pipe_reg(668, 172, 40, 152, "R2<br>50b")
    b.box(668, 128, 40, 44, f"R2{sub('s')}", "", fill=C_REG, stroke=C_BLK, sw=1.65, fs=14)
    b.wire([(662, 248), (668, 248)], sw=1.75)

    b.wire([(302, 48), (652, 48), (652, 150), (668, 150)], sw=1.35, dashed=True)
    b.text(566, 26, 74, 20, f"<i>m</i>{sub('W')}[3:0]", fs=14, align="center")

    # STAGE 3
    b.box(734, 106, 120, 68, "41&times;4 Scaler", "W4A8 / W4A6-NV", fs=15, sub_fs=13.5)
    b.mux_trap(768, 196, 52, 30, orient="down")
    b.wire([(840, 211), (816, 211)], sw=1.3, dashed=True)
    b.text(820, 189, 56, 18, "is_asym", fs=14.2, italic=True, align="center")

    b.box(726, 256, 134, 92, "49-b XOR LSD<br>&amp; Barrel Shift", "50 b &rarr; sQ1.30 + OR", fs=14.5, sub_fs=13.5)

    b.wire([(708, 150), (734, 150)], sw=1.4, dashed=True)
    b.wire([(708, 248), (717, 248), (717, 128), (734, 128)], sw=1.65)
    b.dot(717, 248)
    b.wire([(717, 248), (717, 182), (782, 182), (782, 196)], sw=1.65)
    b.wire([(806, 174), (806, 196)], sw=1.65)
    b.wire([(794, 226), (794, 256)], sw=1.7)
    b.bus_slash(794, 240, "50", dx=18, dy=-9, w=26, align="left", fs=14)

    b.pipe_reg(876, 172, 40, 152, "R3<br>32b")
    b.wire([(860, 302), (876, 302)], sw=1.7)

    # STAGE 4: DGDN-ACC
    b.stack_box(
        944, 88, 124, 64,
        "C0 / C1 Bank", "40-b sQ9.30, 10-b <i>E</i>",
        n=2, dx=-4, dy=-4, fill=C_NAVY_FILL, fs=14.5, sub_fs=13.5,
    )
    b.box(
        944, 172, 124, 60,
        "Exp Swap &amp;<br>40-b &gt;&gt;&gt; Shift", f"Mask OR &rarr; <i>s</i>{sub('out')}",
        fs=14.5, sub_fs=13.5,
    )
    b.arith_circle(1006, 270, "+", r=19)
    b.text(1030, 256, 56, 28, "40-b<br>CPA", fs=14, bold=True, align="left")

    b.vertex(
        938, 326, 146, 98, value="",
        style=f"rounded=0;whiteSpace=wrap;html=1;fillColor={C_RED_FILL};strokeColor={C_RED};strokeWidth=1.5;",
    )
    b.logic_gate(958, 360, 42, 26, op="or", direction="east", fill="#FFFFFF", stroke=C_BLK)
    b.box(1018, 336, 58, 52, "1-b<br>Guard", "", fill="#FFFFFF", stroke=C_BLK, sw=1.45, fs=13.5)
    b.wire([(1000, 373), (1018, 373)], sw=1.45)
    b.text(940, 398, 142, 22, "1-OR RTO (LSB only)", fs=14.2, color=C_RED, bold=True, align="center")

    b.wire([(916, 248), (934, 248), (934, 202), (944, 202)], sw=1.65)
    b.wire([(1006, 152), (1006, 172)], sw=1.6)
    b.wire([(1006, 232), (1006, 251)], sw=1.6)

    b.wire([(1006, 289), (1006, 306)], sw=1.6, arrow=False)
    b.dot(1006, 306, r=3.0)
    b.wire([(1006, 306), (1006, 346), (1018, 346)], sw=1.55)
    b.text(1012, 304, 52, 18, "[39:1]", fs=14.2, bold=True, align="left")
    b.wire([(1006, 306), (948, 306), (948, 366), (958, 366)], sw=1.4)
    b.text(952, 332, 36, 18, "[0]", fs=14.2, bold=True, align="left")

    b.wire([(944, 220), (933, 220), (933, 380), (958, 380)], color=C_RED, sw=1.35, dashed=True)
    b.text(938, 282, 38, 18, f"<i>s</i>{sub('out')}", fs=14.2, color=C_RED, align="left")

    b.wire([(1076, 362), (1118, 362), (1118, 120), (1068, 120)], color=C_NAVY, sw=1.7)
    b.dot(1118, 248, color=C_NAVY)
    b.wire([(1118, 248), (1164, 248)], color=C_NAVY, sw=1.75)
    b.bus_slash(1118, 180, "40", dx=-22, dy=-9, w=24, color=C_NAVY, align="right", fs=14)

    # STAGE 5 + Glitch-Free ICG
    b.pipe_reg(1164, 172, 40, 152, "R4<br>40b")
    b.vertex(
        1162, 354, 90, 74, value="",
        style=f"rounded=0;whiteSpace=wrap;html=1;fillColor={C_MUX};strokeColor={C_BLK};strokeWidth=1.25;dashed=1;dashPattern=4 2;",
    )
    b.logic_gate(1170, 360, 28, 42, op="and", direction="north", fill="#FFFFFF", stroke=C_BLK)
    b.box(1214, 366, 28, 28, "L", "", fill="#FFFFFF", stroke=C_BLK, sw=1.4, fs=13.5)
    b.bubble(1228, 397.5, r=3.4)
    b.wire([(1214, 380), (1204, 380), (1204, 410), (1191, 410), (1191, 402)], sw=1.35, arrow=False)
    b.wire([(1177, 444), (1177, 402)], sw=1.4, arrow=False)
    b.dot(1177, 418, r=2.8)
    b.wire([(1177, 418), (1228, 418), (1228, 401)], sw=1.35, arrow=False)
    b.wire([(1268, 380), (1242, 380)], sw=1.45)
    b.text(1270, 370, 62, 20, "<i>r4_last</i>", fs=13.5, bold=True, align="left")
    b.wire([(1184, 360), (1184, 324)], sw=1.55)
    b.text(1156, 445, 44, 18, "CLK", fs=13.5, bold=True, align="center")
    b.text(1204, 434, 42, 18, "ICG", fs=13.5, bold=True, align="center")

    b.box(1224, 172, 106, 66, "40-b Abs<br>&amp; LZC", "", fs=15)
    b.box(1224, 258, 106, 74, "40-b &lt;&lt; &amp;<br>24-b RNE", "Subnorm / Sat", fs=15, sub_fs=13.5)

    b.wire([(1204, 205), (1224, 205)], sw=1.65)
    b.wire([(1277, 238), (1277, 258)], sw=1.65)

    b.pipe_reg(1348, 172, 40, 152, "R5<br>32b")
    b.wire([(1330, 295), (1348, 295)], sw=1.7)
    b.wire([(1388, 248), (1410, 248)], sw=1.8, color=C_BLK)
    b.text(1410, 236, 54, 24, "FP32", fs=16, color=C_BLK, bold=True, align="left")

    return b.to_xml("fig2_unimx_dpe32", "Fig2-UniMX-DPE32", page_w=1475, page_h=500)


# =============================================================================
# FIG 3 (Single-Col 3.48 in): Split-Slice CSA & Zero-LZC 50-b NVFP4 Combiner
# =============================================================================
def build_fig3a_xml() -> str:
    b = DrawioBuilder()
    # Canvas: ~570 x 475 px -> scaled to 3.48 in (250.56 pt) => scale ≈ 0.440 pt/px!
    #   14.5 px -> 6.4 pt | 13.0 px -> 5.7 pt | 12.0 px -> 5.3 pt (ALL strictly >= 5.0 pt!)

    # Top Input Register Slice Bar (pure black Times New Roman)
    b.box(20, 12, 244, 38, f"{{0, <i>x</i>{sub('i', 12)}[8:0]}}  /  Sub-blk 0", "",
          fill=C_REG, stroke=C_BLK, sw=1.6, fs=14, bold=False)
    b.box(306, 12, 244, 38, f"<i>x</i>{sub('i', 12)}[18:9] (&times;2{sup('9', 11.5)})  /  Sub-blk 1", "",
          fill=C_REG, stroke=C_BLK, sw=1.6, fs=14, bold=False)

    # Dual Isomorphic 16-in 10-b Split-Slice CSA Trees
    b.csa_trap(44, 84, 196, 58, f"16-in 10-b CSA (<i>T</i>{sub('A', 12)})", "0 mode MUX", fs=14, sub_fs=12.5)
    b.csa_trap(330, 84, 196, 58, f"16-in 10-b CSA (<i>T</i>{sub('B', 12)})", "0 mode MUX", fs=14, sub_fs=12.5)

    b.wire([(142, 50), (142, 84)], sw=1.6)
    b.bus_slash(142, 66, "16&times;10", dx=28, dy=-9, w=48, align="left", fs=13)
    b.wire([(428, 50), (428, 84)], sw=1.6)
    b.bus_slash(428, 66, "16&times;10", dx=28, dy=-9, w=48, align="left", fs=13)

    # Row 3: Outer 13x8 Local Scale Multipliers + Center '+' 14-b FP6/W4A6 Stitch CPA!
    b.box(24, 178, 144, 52, "13&times;8 Mul", f"&times; &mu;{sub('0', 12)} (UE4M3)", fs=14, sub_fs=13)
    b.arith_circle(285, 200, "+", r=19, fill=C_MUX)
    b.text(216, 186, 48, 28, "14-b<br>CPA", fs=13, bold=True, align="right")
    b.box(402, 178, 144, 52, "13&times;8 Mul", f"&times; &mu;{sub('1', 12)} (UE4M3)", fs=14, sub_fs=13)

    # CSA -> 13x8 Mul (/13, /14)
    b.wire([(96, 142), (96, 178)], sw=1.6)
    b.bus_slash(96, 160, "13", dx=-18, dy=-9, w=24, align="right", fs=13)
    b.wire([(474, 142), (474, 178)], sw=1.6)
    b.bus_slash(474, 160, "14", dx=18, dy=-9, w=24, align="left", fs=13)

    # Stitch taps from T_A[12:9] & T_B[13:0] into center '+' 14-b Stitch CPA
    b.wire([(188, 142), (188, 160), (274, 160), (274, 184)], color=C_TEAL, sw=1.4, dashed=True)
    b.wire([(382, 142), (382, 160), (296, 160), (296, 184)], color=C_TEAL, sw=1.4, dashed=True)
    b.wire([(285, 219), (285, 232)], color=C_TEAL, sw=1.45, dashed=True)
    b.text(170, 232, 230, 20, f"FP6 / W4A6: {{Sum, <i>S</i>{sub('lo', 11.5)}[8:0]}} (23 b)",
           fs=13, color=C_TEAL, bold=True, align="center")

    # Bottom Dashed Container: Zero-LZC 50-b NVFP4 Combiner + ZERO-CROSSING 50-b Bit-Field Bar!
    # Title placed cleanly centered between V_0 (x=96) and V_1 (x=474) -> ZERO wire-on-text collision!
    b.vertex(
        12, 256, 546, 224, value="",
        style=(
            f"rounded=0;whiteSpace=wrap;html=1;fillColor=#FFFFFF;strokeColor={C_TEAL};"
            f"strokeWidth=1.55;dashed=1;dashPattern=6 3;pointerEvents=0;"
        ),
    )
    b.text(
        104, 260, 362, 22,
        f'Zero-LZC 50-b Combiner (0 &le; <i>d</i>{sub("nv", 11.5)} = '
        f'<i>e</i>{sub("hi", 11.5)} &minus; <i>e</i>{sub("lo", 11.5)} &le; 28)',
        fs=13.5, color=C_NAVY, bold=True, align="center",
    )

    # Exp Compare & 2x2 Swap Bar
    b.box(32, 286, 506, 30, f"Exp Compare &amp; 2&times;2 Swap  (<i>V</i>{sub('hi', 11.5)} anchored at <i>e</i>{sub('hi', 11.5)}&minus;28)",
          "", fill=C_MUX, sw=1.45, fs=13.2, bold=True)

    # V_0 & V_1 down into Swap Bar
    b.wire([(96, 230), (96, 286)], sw=1.6)
    b.bus_slash(96, 245, "21", dx=-18, dy=-9, w=24, align="right", fs=13)
    b.text(102, 233, 28, 18, f"<i>V</i>{sub('0', 11.5)}", fs=13, align="left")
    b.wire([(474, 230), (474, 286)], sw=1.6)
    b.bus_slash(474, 245, "21", dx=18, dy=-9, w=24, align="left", fs=13)
    b.text(440, 233, 28, 18, f"<i>V</i>{sub('1', 11.5)}", fs=13, align="right")

    # ZERO-CROSSING TOPOLOGY:
    #   LEFT: '+' 22-b Upper CPA (cx=144) receives V_hi (0 shift) from top & [48:28] from right -> drops straight to [49:28]!
    #   RIGHT: sext_49(V_lo) << (28 - d_nv) (x=312..534) receives V_lo from top -> [48:28] left to CPA, [27:0] straight down to [27:0]!
    b.arith_circle(144, 358, "+", r=19, fill=C_TEAL_FILL)
    b.text(46, 344, 72, 30, "22-b<br>CPA", fs=13.5, bold=True, align="right")

    b.box(
        312, 336, 224, 46,
        f"sext{sub('49', 11.5)}(<i>V</i>{sub('lo', 11.5)}) &lt;&lt; (28 &minus; <i>d</i>{sub('nv', 11.5)})",
        "49-b Left Barrel Shifter",
        fs=13.2, sub_fs=12.5,
    )

    # Swap -> '+' Upper CPA (V_hi, 0 shift) & Swap -> Shifter (V_lo)
    b.wire([(144, 316), (144, 339)], sw=1.6)
    b.text(152, 316, 102, 18, f"<i>V</i>{sub('hi', 11.5)} (0 shift)", fs=13, bold=True, align="left")
    b.wire([(424, 316), (424, 336)], sw=1.6)
    b.text(432, 316, 32, 18, f"<i>V</i>{sub('lo', 11.5)}", fs=13, align="left")

    # Shifter -> [48:28] straight LEFT into 22-b CPA!
    b.wire([(312, 358), (163, 358)], sw=1.6)
    b.text(212, 338, 66, 18, "[48:28]", fs=13, bold=True, align="center")

    # '+' Upper CPA -> straight DOWN into [49:28] left field (ZERO crossings!)
    b.wire([(144, 377), (144, 424)], sw=1.65)
    b.text(150, 386, 56, 18, "[49:28]", fs=13, bold=True, align="left")

    # Shifter -> [27:0] straight DOWN into [27:0] right field (0 gates, ZERO crossings!)
    b.wire([(424, 382), (424, 424)], color=C_TEAL, sw=1.65)
    b.text(276, 386, 144, 18, "[27:0] direct (0 gates)", fs=12.8, color=C_TEAL, bold=True, align="right")

    # Authentic MSB-Left 50-bit Partitioned Output Bit-Field Bar (49..28 | 27..0)!
    b.text(32, 406, 24, 16, "49", fs=12.5, bold=True, align="left")
    b.text(230, 406, 24, 16, "28", fs=12.5, bold=True, align="right")
    b.text(260, 406, 24, 16, "27", fs=12.5, bold=True, align="left")
    b.text(516, 406, 24, 16, "0", fs=12.5, bold=True, align="right")
    b.box(32, 424, 224, 42, f"<i>V</i>{sub('hi', 11.5)} + <i>V</i>{sub('lo,sh', 11.5)}[48:28]  (22 b)", "",
          fill=C_TEAL_FILL, stroke=C_BLK, sw=1.65, fs=13.5)
    b.box(256, 424, 282, 42, f"<i>V</i>{sub('lo,sh', 11.5)}[27:0]  (28 b, zero gates)", "",
          fill="#FFFFFF", stroke=C_BLK, sw=1.65, fs=13.5, bold=False)

    return b.to_xml("fig3a_split_slice", "Fig3-Split-Slice-NVFP4", page_w=572, page_h=492)


# =============================================================================
# FIG 4 (Single-Col 3.48 in): 6-Level Expanding Unsigned FP Funnel & Sign-Fold
# =============================================================================
def build_fig3b_xml() -> str:
    b = DrawioBuilder()
    # Canvas: ~570 x 496 px -> scaled to 3.48 in => ~3.02 in tall, 0 Type-3 fonts, MSB-LEFT [40:36]|[35:0]!

    # Top: Authentic 8-Bit Left-Aligned Bit-Field Bar (MSB 7 on left, LSB 0 on right)
    b.text(22, 2, 18, 16, "7", fs=12.5, bold=True, align="left")
    b.text(388, 2, 18, 16, "0", fs=12.5, bold=True, align="right")
    b.box(22, 18, 384, 34,
          f"Left-Aligned 8-b |<i>p</i>{sub('i', 12)}|  (E4M3[7:0], E5M2/W4A8[7:2],[7:3])", "",
          fill=C_REG, stroke=C_BLK, sw=1.6, fs=13.5, bold=False)
    b.text(440, 10, 124, 38, f"<b>&Delta;<i>e</i>{sub('i', 12)}[5:0]</b><br>(<i>e</i>{sub('max', 12)} &minus; <i>e</i>{sub('i', 12)})",
           fs=13.5, color=C_NAVY, align="center")

    # 6 Progressively Expanding Barrel-Shifter Funnel Levels (compact 38-px pitch!)
    levels = [
        (68,  218, "Lvl 0: &gt;&gt; 1",                "8 &rarr; 9 b",   "0", False),
        (106, 246, "Lvl 1: &gt;&gt; 2",                "9 &rarr; 11 b",  "1", False),
        (144, 276, "Lvl 2: &gt;&gt; 4",                "11 &rarr; 15 b", "2", False),
        (182, 308, "Lvl 3: &gt;&gt; 8",                "15 &rarr; 23 b", "3", False),
        (220, 344, "Lvl 4: &gt;&gt; 16 ([22:3])",      "23 &rarr; 36 b", "4", True),
        (258, 376, f"Lvl 5: &gt;&gt; 32 (&Delta;<i>e</i>{sub('i', 11.5)}&lt;36)", "36 &rarr; 36 b", "5", True),
    ]
    cx = 214
    bus_x = 468
    b.wire([(cx, 52), (cx, 68)], sw=1.6)
    b.wire([(bus_x, 50), (bus_x, 272)], color=C_NAVY, sw=1.5, arrow=False)

    for idx, (ly, lw, ltitle, bw_s, bit_k, is_key) in enumerate(levels):
        b.box(
            cx - lw / 2, ly, lw, 26,
            f"{ltitle}  ({bw_s})", "",
            fill=C_COPPER_FILL if is_key else "#FFFFFF",
            stroke=C_COPPER if is_key else C_BLK,
            sw=1.55, fs=13.2, bold=is_key,
        )
        b.dot(bus_x, ly + 13, color=C_NAVY, r=2.8)
        b.wire([(bus_x, ly + 13), (cx + lw / 2, ly + 13)], color=C_NAVY, sw=1.35, dashed=True)
        b.text(bus_x + 8, ly + 4, 86, 18, f"&Delta;<i>e</i>{sub('i', 11.5)}[{bit_k}]",
               fs=13.0, color=C_NAVY, align="left")
        if idx < 5:
            ny = levels[idx + 1][0]
            b.wire([(cx, ly + 26), (cx, ny)], sw=1.55)

    # Conditional 1's-Complement Invert with IEEE XOR Gate (pure ASCII '^' -> ZERO Type-3 font!)
    b.wire([(cx, 284), (cx, 302)], sw=1.6)
    b.vertex(
        154, 302, 398, 34, value="",
        style=f"rounded=0;whiteSpace=wrap;html=1;fillColor={C_MUX};strokeColor={C_BLK};strokeWidth=1.5;",
    )
    b.logic_gate(166, 308, 36, 22, op="xor", direction="east", fill="#FFFFFF", stroke=C_BLK)
    b.text(208, 308, 338, 22, f"Conditional 1's-Comp: ({{36{{<i>s</i>{sub('i', 11.5)}}}}} ^ mag{sub('i', 11.5)}) + <i>s</i>{sub('i', 11.5)}",
           fs=13.0, align="left")

    # ZERO-CROSSING MSB-LEFT BOTTOM LAYOUT:
    b.wire([(390, 336), (390, 354)], sw=1.6)
    b.csa_trap(262, 354, 274, 52, "16-in 36-b Unsigned CSA", "&times;16 lanes &rarr; 41 b", fs=14, sub_fs=12.8)

    b.arith_circle(114, 382, "&minus;", r=20, fill=C_COPPER_FILL)
    b.text(14, 366, 74, 30, "5-b Sign<br>Fold", fs=13.5, bold=True, align="right")

    # Σ s_i (5 b) entering top of '−' subtractor (16 px clear of Conditional 1's-Comp left wall x=154!)
    b.text(72, 308, 76, 22, f"<b>&Sigma; <i>s</i>{sub('i', 11.5)}</b> (5 b)", fs=13.5, color=C_RED, align="center")
    b.wire([(114, 334), (114, 362)], color=C_RED, sw=1.55)

    # CSA [40:36] exits bottom-left -> routes cleanly LEFT into '−' subtractor right side!
    b.wire([(336, 406), (336, 418), (220, 418), (220, 382), (134, 382)], sw=1.6)
    b.text(146, 362, 62, 18, "[40:36]", fs=13.2, bold=True, align="center")

    # Straight vertical drops into MSB-LEFT 41-bit Partitioned Output Bar: 40..36 | 35..0!
    b.wire([(114, 402), (114, 452)], color=C_NAVY, sw=1.65)
    b.wire([(448, 406), (448, 452)], sw=1.6)
    b.text(454, 416, 52, 18, "[35:0]", fs=13.2, bold=True, align="left")

    b.text(28, 434, 24, 16, "40", fs=12.5, bold=True, align="left")
    b.text(216, 434, 24, 16, "36", fs=12.5, bold=True, align="right")
    b.text(246, 434, 24, 16, "35", fs=12.5, bold=True, align="left")
    b.text(532, 434, 20, 16, "0", fs=12.5, bold=True, align="right")
    b.box(28, 452, 214, 38, "Folded MSBs [40:36] (5 b)", "", fill=C_COPPER_FILL, stroke=C_BLK, sw=1.6, fs=13.2)
    b.box(242, 452, 310, 38, "Direct Unsigned Sum [35:0]  &rarr;  41-b Sum", "", fill="#FFFFFF", stroke=C_BLK, sw=1.6, fs=13.2, bold=False)

    return b.to_xml("fig3b_fp_funnel", "Fig4-FP-Funnel-SignFold", page_w=572, page_h=504)


# =============================================================================
# FIG 5 (Single-Col 3.48 in): Pure Two's-Comp 1-OR RTO & 1-b Headroom Guard
# =============================================================================
def build_fig3c_xml() -> str:
    b = DrawioBuilder()
    # Canvas: ~570 x 478 px -> scaled to 3.48 in => scale ≈ 0.440 pt/px!

    # Top Operand Registers
    b.box(20, 12, 224, 38, f"Acc{sub('40b', 11.5)} (sQ9.30)", "", fill=C_REG, sw=1.6, fs=14)
    b.box(322, 12, 232, 38, f"Blk{sub('32b', 11.5)} &rarr; sext 40 b", "", fill=C_REG, sw=1.6, fs=14)

    # 10-b Exp Compare & 2x2 Operand Swap Crossbar
    b.box(20, 82, 534, 40,
          f"10-b Exp Compare (<i>e</i>{sub('b', 11.5)} vs. <i>E</i>{sub('anchor', 11.5)}) &amp; 2&times;2 Swap MUX",
          "", fill=C_MUX, sw=1.6, fs=13.8)
    b.wire([(132, 50), (132, 82)], sw=1.6)
    b.bus_slash(132, 65, "40", dx=18, dy=-9, w=24, align="left", fs=13)
    b.wire([(438, 50), (438, 82)], sw=1.6)
    b.bus_slash(438, 65, "40", dx=18, dy=-9, w=24, align="left", fs=13)

    # Alignment Stage: Left unshifted A/40 | Middle Shared 40-b >>> | Right Dropped-Bit Mask OR
    b.box(134, 154, 186, 56, "Shared 40-b &gt;&gt;&gt;", "Sign-fill (<i>d</i> &ge; 40)", fs=14, sub_fs=13)
    b.box(350, 154, 204, 56, "Dropped-Bit Mask", f"<i>s</i>{sub('out', 11.5)} = |(op &amp; mask)", fill=C_NAVY_FILL, fs=14, sub_fs=13)

    # A/40 at x = 48 leaves wide open pocket (x=54..132) for 40-b 2's-Comp CPA label -> ZERO crossing!
    b.wire([(48, 122), (48, 268), (130, 268)], sw=1.7)
    b.text(4, 174, 40, 20, "<b>A /40</b>", fs=13.5, align="right")

    # Smaller-exp operand splits to Shifter & Dropped-Bit Mask
    b.wire([(227, 122), (227, 154)], sw=1.6)
    b.dot(227, 138, r=3.2)
    b.wire([(227, 138), (452, 138), (452, 154)], sw=1.5)

    # Authentic Circular '+' 40-b 2's-Comp CPA!
    b.arith_circle(152, 268, "+", r=22, fill="#FFFFFF")
    b.text(56, 224, 80, 32, "40-b 2's-<br>Comp CPA", fs=13.2, bold=True, align="center")
    b.wire([(227, 210), (227, 268), (174, 268)], sw=1.65)
    b.text(234, 224, 48, 20, "<b>B /40</b>", fs=13.5, align="left")

    # Authentic IEEE Std 91 Curved 2-Input OR Gate (1-OR RTO) & Curved 2-Input XOR Gate (Headroom Guard)!
    b.logic_gate(418, 248, 56, 34, op="or", direction="east", fill=C_RED_FILL, stroke=C_RED)
    b.text(412, 282, 72, 18, "1-OR RTO", fs=13.0, color=C_RED, bold=True, align="center")

    b.logic_gate(316, 318, 58, 34, op="xor", direction="east", fill="#FFFFFF", stroke=C_BLK)
    b.text(312, 352, 68, 18, "Headroom", fs=12.8, align="center")

    # CPA sum[39:0] vertical trunk at x = 152 -> goes straight down into Headroom Guard MUX!
    b.wire([(152, 290), (152, 384)], sw=1.75)

    # Tap 1: sum[0] -> bottom input of IEEE OR gate
    b.dot(152, 302, r=3.2)
    b.wire([(152, 302), (384, 302), (384, 273), (418, 273)], sw=1.45, arrow=False)
    b.text(230, 282, 64, 18, "sum[0]", fs=13.2, bold=True, align="center")

    # s_out from Dropped-Bit Mask -> top input of IEEE OR gate
    b.wire([(452, 210), (452, 232), (384, 232), (384, 257), (418, 257)], color=C_RED, sw=1.55, arrow=False)
    b.text(460, 216, 40, 18, f"<b><i>s</i>{sub('out', 11.5)}</b>", fs=13.8, color=C_RED, align="left")

    # Tap 2: sum[39], sum[38] -> IEEE XOR gate inputs
    b.dot(152, 326, r=3.0)
    b.dot(152, 344, r=3.0)
    b.wire([(152, 326), (316, 326)], sw=1.4, arrow=False)
    b.wire([(152, 344), (316, 344)], sw=1.4, arrow=False)
    b.text(172, 306, 124, 18, "sum[39], sum[38]", fs=13.0, align="center")

    # Bottom: Wide Uniform Trapezoidal 2:1 Headroom Guard MUX
    b.mux_trap(
        26, 384, 428, 56, orient="down", fill=C_NAVY_FILL, stroke=C_NAVY,
        label="<b>0:</b> {sum[39:1], jam} &nbsp;&nbsp;&nbsp; <b>1:</b> {sum[39], sum[39:2], sum[1] | jam}",
        fs=13.0,
    )

    # jam output from OR gate -> top-right input of Headroom Guard MUX
    b.wire([(474, 265), (512, 265), (512, 370), (402, 370), (402, 384)], color=C_RED, sw=1.6)
    b.text(518, 298, 38, 18, "<b>jam</b>", fs=13.8, color=C_RED, align="left")

    # ovf output from XOR gate -> right select side of Headroom Guard MUX
    b.wire([(374, 335), (476, 335), (476, 412), (448, 412)], sw=1.45, dashed=True)
    b.text(482, 392, 82, 36, f"<b>ovf</b><br>(+1 <i>E</i>{sub('anc', 11.5)})", fs=13.0, align="left")

    # Final output Acc_next[39:0]
    b.wire([(240, 440), (240, 470)], color=C_NAVY, sw=1.75)
    b.text(250, 450, 128, 20, f"<b>Acc{sub('next', 11.5)}[39:0]</b>", fs=14, color=C_NAVY, align="left")

    return b.to_xml("fig3c_rto_stage4", "Fig5-DGDN-ACC-1OR-RTO", page_w=572, page_h=482)


# =============================================================================
# Main Pipeline
# =============================================================================
def main() -> None:
    dio_bin = find_drawio_cli()
    print(f"[SCHEMATICS v3.0 / draw.io] Using CLI: {Path(dio_bin).name}")

    specs = [
        ("fig1b_coupled_overview", build_fig1b_xml, None),
        ("fig2_unimx_architecture", build_fig2_xml, FIGS / "fig2_unimx_architecture.pdf"),
        ("fig3a_split_slice_nvfp4", build_fig3a_xml, FIGS / "fig3a_split_slice_nvfp4.pdf"),
        ("fig3b_fp_funnel_signfold", build_fig3b_xml, FIGS / "fig3b_fp_funnel_signfold.pdf"),
        ("fig3c_rto_stage4", build_fig3c_xml, FIGS / "fig3c_rto_stage4.pdf"),
    ]

    for stem, builder_fn, final_pdf in specs:
        src = DRAWIO_DIR / f"{stem}.drawio"
        src.write_text(builder_fn(), encoding="utf-8")
        out_pdf = final_pdf or (DRAWIO_DIR / f"{stem}.drawio.pdf")
        out_png = DRAWIO_DIR / f"{stem}_preview.png"
        export_drawio(dio_bin, src, out_pdf, out_png)
        print(f"  [DRAWIO] {src.name} -> {out_pdf.name}")

    # Compose Fig. 1(a) (Times New Roman Matplotlib) + Fig. 1(b) (draw.io) -> pure-vector Fig. 1
    fig1a_pdf = DRAWIO_DIR / "fig1a_bitspan.pdf"
    build_fig1a_pdf(fig1a_pdf)
    compose_fig1_pdf(fig1a_pdf, DRAWIO_DIR / "fig1b_coupled_overview.drawio.pdf", FIGS / "fig1_span_entropy_motivation.pdf")
    print("  [FIG] fig1_span_entropy_motivation.pdf (pure-vector composition)")

    # Remove superseded combined 3-panel banner if present
    old_f3 = FIGS / "fig3_circuit_details.pdf"
    if old_f3.exists():
        old_f3.unlink()
    print("[SCHEMATICS v3.0 / draw.io] Done!")


if __name__ == "__main__":
    main()
