# Technology-Agnostic EDA Flow Templates

This directory contains the sanitized, environment-variable-parameterized EDA scripts used for pre-layout synthesis, head-to-head SAIF power analysis, multi-corner multi-mode (MCMM) place-and-route, post-route PrimeTime STA/PX sign-off, and Formality logic equivalence verification of **UniMX-TC**.

Because commercial 28-nm standard-cell libraries, technology files, TLUPlus RC models, and physical verification decks are governed by foundry non-disclosure agreements (NDAs), no proprietary library files or foundry identifiers are included in this repository. Users with access to any standard-cell PDK (e.g., commercial 28-nm CMOS or open-source ASAP7 / Sky130 / FreePDK45) can run these templates by supplying the environment variables listed below.

## Scripts Overview

| Script | EDA Tool | Purpose |
|---|---|---|
| `synth_dc_h2h.tcl` | Synopsys Design Compiler | Iso-library synthesis (`compile_ultra -gate_clock`), optional `-retime`, and single-session `saif_map` multi-mode SAIF power reporting |
| `synth_dc_pnr.tcl` | Synopsys Design Compiler | Clean hierarchy-preserving P&R netlist synthesis (`dpe32_unimx` / `unimx_tile_4x4`), SVF generation, and 1-GE (2-input NAND) area measurement |
| `pnr_icc2_mcmm.tcl` | Synopsys IC Compiler II | 3-corner MCMM P&R (Nominal TT, Slow-Slow Setup, Fast-Fast Hold), top-metal PG ring/mesh & standard-cell rail stitching, CTS, detail routing, filler insertion, and multi-corner SPEF/DEF/GDS export |
| `signoff_pt_px.tcl` | Synopsys PrimeTime / PX | Post-route propagated-clock STA (`0.90 V`, `0.80 V`, `0.72 V`) and 100% RC-SPEF + 100% gate-level SAIF hierarchical power sign-off |
| `signoff_fm_lec.tcl` | Synopsys Formality | Formal equivalence verification (`RTL` vs. post-route gate-level Verilog netlist with SVF guidance) |

## Required Environment Variables

### Pre-Layout Synthesis (`synth_dc_h2h.tcl` / `synth_dc_pnr.tcl`)
```bash
export LIB_28NM="/path/to/stdcell_tt_nominal.db"
export GE_REF_CELL_28NM="NAND2_X1"        # 2-input NAND cell name in your PDK for 1-GE calibration
export DESIGN_TAG="dpe32_unimx"
export TOP_MOD="dpe32_unimx"
export CLK_PORT="clk"
export CLK_NS="2.0"                       # 500 MHz target
export RETIME="0"
export RTL_FILES="rtl/unimx_pkg.sv rtl/icg_cell.sv rtl/unimx_fabric_4x4.sv rtl/unimx_stage1_int.sv rtl/unimx_stage2_fp.sv rtl/unimx_dgdn_acc.sv rtl/dpe32_unimx.sv"
export OUT_DIR="./out_dc"
```

### Post-Route MCMM P&R & Sign-Off (`pnr_icc2_mcmm.tcl` / `signoff_pt_px.tcl` / `signoff_fm_lec.tcl`)
Provide your compiled NDM reference library (`NDM_REF_LIB`), technology file (`TECH_TF`), TLUPlus RC models (`TLU_TYP`, `TLU_MAX`, `TLU_MIN`, `TLU_MAP`), standard-cell well-tap/filler names (`WELLTAP_CELL`, `FILLER_CELLS`, `FILLER_PREFIX`), and corner `.db` libraries (`LIB_DB`) via environment variables before invoking `icc2_shell`, `pt_shell`, and `fm_shell`.

## Open-Source Baseline Attribution (Not Redistributed)

For head-to-head same-library synthesis comparisons in Table IV and Fig. 6, the official upstream RTL repositories were synthesized under identical constraints without modification to their core arithmetic:
- **Ten-Four FEDP (`N=4`)**: Vortex GPGPU Tensor Core (`https://github.com/vortexgpgpu/vortex`, see Rout & Tine, arXiv:2512.00053).
- **KU Leuven Precision-Scalable MX MACs (LongInt, Hybrid M16, Hybrid M23)**: KU Leuven ESAT-MICAS (`https://github.com/KULeuven-MICAS/Precision-Scalable_MX`, see Cuyckens et al., ISLPED 2025 / ASP-DAC 2026).
