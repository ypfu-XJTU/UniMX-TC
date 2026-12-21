# UniMX-TC

**UniMX-TC: A Span-Entropy-Matched Dual-Domain Microscaling Tensor Core With Pure Two's-Complement Round-to-Odd Deferred Normalization**

> Official artifact repository (synthesizable SystemVerilog RTL, cycle-accurate golden model, bit-exact Triton GPU kernels, technology-agnostic EDA flow templates, anonymized benchmark datasets, and figure reproduction scripts) accompanying our IEEE TCAS-I manuscript.

<p align="center">
  <img src="docs/fig2_unimx_architecture.png" alt="UniMX-TC Five-Stage Deterministic Microarchitecture" width="96%"/>
</p>

---

## Highlights

- **Single Coupled Sub-Byte Arithmetic Chain (14 Symmetric & Asymmetric Modes)**: Unifies all five OCP MX v1.0 floating-point formats (**MXFP4**, **MXFP6-E2M3/E3M2**, **MXFP8-E4M3/E5M2**), NVIDIA **NVFP4** (UE4M3 block scales), and zero-dequantization asymmetric **W4A8 / W4A6** inside a 16×4×4 sub-byte fabric (256 1-bit partial-product atoms, <0.5× of one legacy 24×24 FP32 multiplier).
- **Span-Entropy Dual-Domain Splitting & Literal 0.0000 mW Idle Shutdown**: Partitions formats across the exact 19-bit intra-block product bit-span boundary into isomorphic dual 16×10-bit **Split-Slice integer CSA trees** (with a **Zero-LZC lossless 50-bit NVFP4 combiner**) opposite an **8→36-bit expanding unsigned FP funnel** (with tree-external 5-bit sign-folding). Operand clamping at register **R1** freezes the inactive Stage-2 domain to **0.0000 mW** post-route dynamic power (`-42.6%` MXFP4 power for `+1.26%` area).
- **Pure Two's-Complement 1-OR-Gate RTO Deferred Accumulator (`DGDN-ACC`)**: Consumes unnormalized 50-bit two's-complement sums directly, eliminates front-end block LZCs (`-4.6%` area), injects a **single 2-input OR gate** for von Neumann round-to-odd (`+0.17 kGE / +0.48%` area → **`2,253×`** $K=18{,}944$ drift suppression and zero single-step/terminal double rounding), prevents intermediate exponent clamping across $[-254, +254]$ via signed 10-bit anchoring (`+3.8` to `+18.7 dB` over iso-mantissa OBSR across 9 real Qwen2.5-7B layers), and clock-gates the sole 40-bit normalizer/RNE finalizer for `>96.8%` of cycles.
- **Four-Tier Bit-Exact Verification**:
  1. **Golden Python Model** (`model/unimx_golden.py`): `0` mismatches across `200,014` primitive vectors, `44` adversarial/tie-to-even directed tests, and `30,800` multi-mode dot products.
  2. **RTL Simulation** (`tb/tb_dpe32_unimx.sv`): `0` mismatches across `119,665` stimulus cycles and `17,113` finalized IEEE-754 FP32 outputs across all 14 sub-modes.
  3. **Bit-Exact GPU Triton Kernels** (`gpu_eval/src/unimx_triton_acc.py`): `0` bit mismatches across `4,522` multi-mode outputs vs. `unimx_golden.py`, enabling hardware-faithful full-model evaluation on **Qwen2.5-7B**, **Llama-3-8B**, and **BERT-base**.
  4. **Commercial 28-nm Post-Route Sign-Off**: `7/7` real Qwen2.5-7B post-route gate-level VCS pass, Formality `Verification SUCCEEDED`, `100.0%` RC-annotated SPEF & gate-level SAIF, `0/0` PG DRC/floating rails, and transistor-level Calibre LVS **`CORRECT (0 LVS errors)`** on both single-core `DPE-32` and the 16-core `4×4` compute tile.

---

## Key Verified Results Summary

### 1. Same-Library Commercial 28-nm (0.90 V RVT, 500 MHz, `1 GE = 0.2940 µm²`) Head-to-Head

| Design (Same 28-nm 0.90 V RVT Lib.) | Built-In Acc. | Area (kGE) | MXFP4 (TOPS/W) | NVFP4 (TOPS/W) | MXFP6-E2M3 (TOPS/W) | W4A8-NV (TOPS/W) | MXFP8-E4M3 (TOPS/W) | Peak Density (TOPS/mm²) |
|---|:---:|---:|---:|---:|---:|---:|---:|---:|
| KULeuven-LongInt | ✓ | 21.98 | 2.34 | × | 0.96 | × | 0.86 | 1.24 |
| KULeuven-Hybrid M23 | ✓ | 12.77 | 4.10 | × | 1.54 | × | 1.21 | 2.13 |
| KULeuven-Hybrid M16 | ✓ | 10.36 | 4.88 | × | 1.77 | × | 1.45 | 2.63 |
| Ten-Four FEDP (`N=4`, `RT=0`) | × | 36.63 | 3.94 | 4.14 | × | × | 1.91 | 2.97 |
| **UniMX-TC (`Iso-Stim. Syn.`, `RT=0`)** | **✓** | **35.46** | **8.86** | **8.01** | **3.72** | **3.14** | **2.58** | **3.07** |
| **UniMX-TC (`Real Qwen2.5-7B`, `RT=0`)** | **✓** | **35.46** | **9.03** | **7.80** | **3.99** | **3.03** | **2.82** | **3.07** |

### 2. Full 28-nm Post-Route Sign-Off & Multi-Voltage Scaling (100% SPEF + 100% Gate-Level Qwen2.5-7B SAIF)

| Macro (28-nm 1P8M CMOS) | Die Area | Cell Area (Util.) | LVS / Formality / Gate-VCS | TT 0.90 V MXFP4 | TT 0.80 V MXFP4 | SSG 0.72 V 125 °C MXFP4 (vs. MFSA) |
|---|---:|---:|:---:|---:|---:|---:|
| **UniMX-TC DPE-32 (1-Core)** | 0.0262 mm² | 38.40 kGE (59.3%) | `CORRECT` / `PASS` / `7/7` | **8.46 TOPS/W** (500 MHz) | **10.81 TOPS/W** (362 MHz) | **9.09 TOPS/W** (**4.11×**) |
| **UniMX-TC 4×4 Tile (16-Core)** | 0.335 mm² | 616.33 kGE (58.9%) | `CORRECT` / `PASS` / `7/7` | **6.26 TOPS/W** (493 MHz) | **8.01 TOPS/W** (356 MHz) | **7.40 TOPS/W** (**3.35×**) |

<p align="center">
  <img src="docs/fig8_layout_micrographs.png" alt="Post-Route 28-nm Physical Layouts of DPE-32 and 4x4 Tile" width="96%"/>
</p>

### 3. End-to-End Bit-Exact LLM Evaluation (Qwen2.5-7B & Llama-3-8B)

| Format Configuration | Qwen2.5-7B WT2 (↓) | Qwen2.5-7B C4 (↓) | Qwen2.5-7B 5-Task ZS (↑) | Llama-3-8B WT2 (↓) | Llama-3-8B C4 (↓) | Llama-3-8B 5-Task ZS (↑) |
|---|---:|---:|---:|---:|---:|---:|
| BF16 Reference | 6.86 | 11.49 | 70.73% | 6.12 | 9.33 | 70.27% |
| MXFP8-E4M3 | 6.94 | 11.58 | 71.20% | 6.22 | 9.50 | 69.67% |
| **MXFP6-E2M3** | **6.93** | **11.57** | **70.33%** | **6.20** | **9.48** | **69.47%** |
| **W4A6-NV (E2M3)** | **7.13** | **11.86** | -- | **6.57** | **10.09** | -- |
| **W4A8-NV (E4M3)** | **7.14** | **11.85** | **69.00%** | **6.59** | **10.12** | **67.73%** |
| NVFP4 (E2M1) | 7.31 | 12.09 | 69.27% | 6.85 | 10.63 | 66.73% |
| MXFP4 (30b RTO) | 8.74 | 14.09 | 66.27% | 8.29 | 12.82 | 63.93% |

---

## Repository Structure

```text
UniMX-TC/
├── rtl/                        # 100% technology-independent synthesizable SystemVerilog RTL
│   ├── unimx_pkg.sv            # Shared format encodings, bit-widths, and pipeline types
│   ├── unimx_fabric_4x4.sv     # Stage 1: 16x4x4 reconfigurable fabric & R1 domain isolation
│   ├── unimx_stage1_int.sv     # Stage 2 (INT): Dual 16x10b Split-Slice CSA & Zero-LZC 50b combiner
│   ├── unimx_stage2_fp.sv      # Stage 2 (FP): 8->36b expanding unsigned funnel & 5b sign-fold
│   ├── unimx_dgdn_acc.sv       # Stages 3-5: Shared 41x4 scaler, Zero-CPA LSD, 1-OR RTO & ICG finalizer
│   ├── dpe32_unimx.sv          # Top-level single UniMX-TC DPE-32 core (II=1, 5-cycle pipeline)
│   ├── unimx_tile_4x4.sv       # 16-core 4x4 compute tile with 1,144-bit registered I/O broadcast
│   ├── icg_cell.sv             # Portable behavioral ICG wrapper for standard-cell clock gating
│   └── nvscale_microbench/     # Standalone NVFP4 13x8 local vs. radix-4 scale-folding microbenchmark
├── model/
│   ├── unimx_golden.py         # Cycle-accurate Python golden model (pure stdlib, 0 dependencies)
│   └── verify_day1.py          # 200k-vector primitive, 44-case adversarial, 14-mode & TensorGauge suite
├── tb/
│   ├── gen_vcs_vectors.py      # Deterministic 119,665-cycle stimulus & golden expected-state exporter
│   ├── tb_dpe32_unimx.sv       # Cycle-by-cycle bit-exact SystemVerilog verification testbench
│   ├── tb_saif_unimx.sv        # Uniform synthetic SAIF switching-activity testbench
│   ├── tb_llm_trace_dpe32.sv   # Real Qwen2.5-7B trace-driven DPE-32 simulation & SAIF testbench
│   ├── tb_llm_trace_tile4x4.sv # Real Qwen2.5-7B trace-driven 4x4 tile simulation & SAIF testbench
│   └── vcs_vectors_meta.json   # Exact stimulus vector counts & per-mode breakdown
├── gpu_eval/
│   ├── src/                    # Bit-exact Triton kernels (unimx_triton_acc.py) & Exp 4A/4B/4C scripts
│   └── run_gpu_eval.sh         # End-to-end GPU verification & LLM/BERT reproduction runner
├── eda_templates/              # Technology-agnostic DC / ICC2 / PrimeTime / Formality TCL templates
├── results/
│   ├── day1_verification.json  # Phase-1 golden verification & TensorGauge sweep raw JSON
│   ├── phase4/                 # All 49 bit-exact GPU, OBSR-vs-DGDN, BERT, Qwen2.5-7B & Llama-3-8B JSONs
│   ├── frozen_numbers.json     # Sanitized Single-Source-of-Truth metrics ledger driving all paper tables/plots
│   └── layouts/                # Abstract 2D hierarchy cluster maps for Fig. 8 (zero GDS/cell-library IP)
├── plotting/
│   ├── make_schematics.py      # Reproduces publication-grade vector Figs. 1-3 (pdf.fonttype=42)
│   ├── make_data_figures.py    # Reproduces data & layout vector Figs. 4-8 directly from results/
│   └── requirements.txt        # Minimal plotting dependencies (matplotlib, numpy)
├── docs/                       # Preview PNGs for README
├── LICENSE                     # MIT License
└── README.md
```

---

## Quick-Start Reproduction

### 1. Golden Model & Adversarial Arithmetic Proofs (CPU Only, Zero External Dependencies)

```bash
python3 model/verify_day1.py
```
Verifies all 200,014 hardware-primitive vectors, 44 directed corner/poison cases (single- and multi-cycle tie-to-even, $\pm 0.0$, NaN/$\pm\infty$, $C_0/C_1$ isolation), 30,800 dot products across all 14 modes, and the TensorGauge fractional-bitwidth sweep.

### 2. Reproducing All 8 Paper Vector Figures (Figs. 1–8) Directly From `results/`

```bash
pip install -r plotting/requirements.txt
python3 plotting/make_schematics.py
python3 plotting/make_data_figures.py
```
All eight vector PDFs (`pdf.fonttype=42`, zero Type-3 fonts) are emitted into `figures_reproduced/`.

### 3. Bit-Exact RTL Verification (119,665 Cycles Across All 14 Sub-Modes)

```bash
# Step 1: Generate tb/vcs_vectors.hex deterministically from model/unimx_golden.py
python3 tb/gen_vcs_vectors.py

# Step 2: Compile and run with Synopsys VCS (or any IEEE 1800-2017 SystemVerilog simulator)
vcs -full64 -sverilog -timescale=1ns/1ps -o simv_unimx \
    rtl/unimx_pkg.sv rtl/icg_cell.sv rtl/unimx_fabric_4x4.sv \
    rtl/unimx_stage1_int.sv rtl/unimx_stage2_fp.sv \
    rtl/unimx_dgdn_acc.sv rtl/dpe32_unimx.sv tb/tb_dpe32_unimx.sv
./simv_unimx +VEC_FILE=tb/vcs_vectors.hex
```
Expected summary: **`0` mismatches across `119,665` cycles and `17,113` finalized FP32 outputs**.

### 4. Bit-Exact GPU Triton Verification & Full-Model LLM Evaluation (CUDA GPU)

```bash
# Mandatory Gate 0: assert 0-bit FP32 mismatch between GPU Triton kernels and model/unimx_golden.py
python3 gpu_eval/src/01_verify_bitexact_gpu.py

# Full Exp 4A (TensorGauge + BERT), Exp 4B (OBSR vs. DGDN + 9-layer Qwen2.5-7B), Exp 4C (Qwen2.5-7B & Llama-3-8B)
bash gpu_eval/run_gpu_eval.sh
```

### 5. Commercial 28-nm Synthesis, MCMM P&R, and Sign-Off Templates

See [`eda_templates/README.md`](eda_templates/README.md) for the exact Synopsys DC, ICC2, PrimeTime PX, and Formality flow configuration, environment-variable interface, and upstream references for open-source baseline RTLs (**Ten-Four** and **KU Leuven**).

---

## Commercial PDK & NDA Disclosure

In strict compliance with foundry non-disclosure agreements (NDAs), no proprietary PDK files (`.db`, `.lib`, `.lef`, `.tf`, `.tluplus`, `.gds`, Calibre rule decks), foundry cell names, or raw post-route standard-cell netlists are distributed in this repository. All EDA scripts in `eda_templates/` are technology-agnostic templates parameterized via environment variables, and all silicon metrics in `results/frozen_numbers.json` and `results/layouts/` contain only anonymized aggregate measurements and abstract functional-domain grids.

---

## Citation

If you find **UniMX-TC** useful in your research, please cite:

```bibtex
@article{fu2026unimxtc,
  author  = {Fu, Yunpeng and Qu, Zhan and Liang, Junzhe and Liang, Feng},
  title   = {{UniMX-TC}: A Span-Entropy-Matched Dual-Domain Microscaling Tensor Core With Pure Two's-Complement Round-to-Odd Deferred Normalization},
  journal = {IEEE Transactions on Circuits and Systems I: Regular Papers},
  year    = {2026},
  note    = {Submitted / Under Review}
}
```

---

## License

This project is licensed under the **MIT License** — see [LICENSE](LICENSE) for details. Third-party open-source baselines compared in the paper (Ten-Four, KU Leuven Precision-Scalable MX) are not redistributed here and remain under their respective upstream licenses.
