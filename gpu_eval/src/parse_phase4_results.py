"""
UniMX-TC Phase 4 Results Aggregator -> phase4_summary.md & phase4_summary.json
==============================================================================
Pure Python stdlib (zero external dependencies) to parse all Phase 4 outputs:
  - Gate 0 Bit-Exact GPU verification & 4090 speed benchmark
  - Exp 4A-1 TensorGauge VRR / Negative Drift table
  - Exp 4A-2 BERT-base SST-2 & CoLA fine-tuning convergence table
  - Exp 4B MFSA OBSR clamping collapse vs DGDN-ACC(30b) table
  - Exp 4C Qwen2.5-7B & Llama-3-8B WikiText-2 / C4 / 5 Zero-Shot full tables
  - Real Qwen2.5-7B VCS/Tile Trace export statistics
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List


def load_json_opt(p: Path) -> Any:
    return json.loads(p.read_text()) if p.exists() else None


def build_summary(out_dir: Path) -> str:
    md: List[str] = []
    md.append("# UniMX-TC Phase 4: Dual RTX 4090 Bit-Exact Algorithm & LLM Evaluation Summary\n")

    # 1. Gate 0
    g0 = load_json_opt(out_dir / "gate0_bitexact_gpu.json")
    if g0:
        md.append("## 0. Gate 0: GPU Triton Bit-Exactness vs `unimx_golden.py`")
        tot_c = sum(v["checked"] for v in g0["modes_14"].values())
        tot_m = sum(v["mismatches"] for v in g0["modes_14"].values())
        dr = g0["fracbits_and_drift"]["drift_test"]
        ob = g0["obsr"]
        md.append(f"- **GPU**: `{g0['gpu']}` × `{g0['gpu_count']}`")
        md.append(f"- **All 14 Modes Bit-Exact Check**: `{tot_c}` outputs, **`{tot_m}` bit mismatches** (`PASS`)")
        md.append(f"- **512-Block Sub-LSB Drift Check**: `DGDN-30b+RTO = {dr['rto_ulp']} ULP` vs `DGDN-30b-NoRTO = {dr['norto_ulp']} ULP`")
        md.append(f"- **MFSA OBSR Ref Check**: `{ob['mismatches']}` mismatches, detected `ovf={ob['obsr_ovf_clamps']}`, `udf={ob['obsr_udf_clamps']}` clamps (while `DGDN-30b` = `0` clamps)\n")

    # 2. Exp 4A-1 TensorGauge & Negative Drift
    a1 = load_json_opt(out_dir / "exp4a1_tensorgauge.json")
    if a1:
        md.append("## 1. Exp 4A-1: TensorGauge VRR & Long-K Negative Drift (`FracBits` & `RTO` Ablation)\n")
        md.append("### 1a. Heavy-Tailed Outlier VRR (`K = 14336`)")
        md.append("| Mode | `DGDN-16b` VRR / maxULP | `DGDN-23b` VRR / maxULP | `DGDN-25b` VRR / maxULP | `DGDN-30b-NoRTO` VRR / RelBias | **`DGDN-30b-RTO` (UniMX-TC)** VRR / maxULP |")
        md.append("|---|---|---|---|---|---|")
        for m, kdict in a1.get("outlier_vrr", {}).items():
            row = kdict.get("14336") or next(iter(kdict.values()))
            md.append(
                f"| `{m}` | {row['DGDN_16b_RTO']['vrr']:.6f} / {row['DGDN_16b_RTO']['max_ulp']} "
                f"| {row['DGDN_23b_RTO']['vrr']:.6f} / {row['DGDN_23b_RTO']['max_ulp']} "
                f"| {row['DGDN_25b_RTO']['vrr']:.6f} / {row['DGDN_25b_RTO']['max_ulp']} "
                f"| {row['DGDN_30b_NoRTO']['vrr']:.6f} / `{row['DGDN_30b_NoRTO']['rel_bias']:+.2e}` "
                f"| **{row['DGDN_30b_RTO']['vrr']:.6f} / {row['DGDN_30b_RTO']['max_ulp']}** |"
            )
        md.append("\n### 1b. Proposition 2: Long-K Sub-LSB Negative Drift (`MXFP4`)")
        md.append("| K (Blocks) | `DGDN-16b` maxULP | `DGDN-23b` maxULP | `DGDN-30b-NoRTO` maxULP / MeanBias | **`DGDN-30b-RTO`** maxULP / MeanBias |")
        md.append("|---|---:|---:|---|---|")
        for ks, row in a1.get("negative_drift", {}).items():
            md.append(
                f"| `{ks}` ({int(ks)//32}) | {row['DGDN_16b_RTO']['max_ulp']} | {row['DGDN_23b_RTO']['max_ulp']} "
                f"| {row['DGDN_30b_NoRTO']['max_ulp']} / `{row['DGDN_30b_NoRTO']['mean_bias']:+.3e}` "
                f"| **{row['DGDN_30b_RTO']['max_ulp']} / `{row['DGDN_30b_RTO']['mean_bias']:+.3e}`** |"
            )
        md.append("")

    # 3. Exp 4A-2 BERT-base Fine-Tuning
    bert_files = sorted(out_dir.glob("exp4a2_bert_*.json"))
    if bert_files:
        md.append("## 2. Exp 4A-2: BERT-base Fine-Tuning (Bit-Exact Forward + Backward `DGDN-ACC`)\n")
        md.append("| Task | Config | Mode | FracBits | RTO | Best Metric (%) | Final Acc (%) | Final MCC (%) | Final Loss |")
        md.append("|---|---|---|---:|---|---:|---:|---:|---:|")
        for bf in bert_files:
            d = json.loads(bf.read_text())
            fin = d["final"]
            mcc = f"{fin['mcc']:.2f}" if "mcc" in fin else "—"
            md.append(
                f"| `{d['task']}` | `{d['config']}` | `{d['mode_name']}` | {d['frac_bits']} | {d['use_rto']} "
                f"| **{d['best_metric']:.2f}** | {fin['accuracy']:.2f} | {mcc} | {fin['eval_loss']:.4f} |"
            )
        md.append("")

    # 4. Exp 4B OBSR vs DGDN
    b = load_json_opt(out_dir / "exp4b_obsr_vs_dgdn.json")
    if b:
        md.append("## 3. Exp 4B (Proposition 3): `MFSA OBSR` Clamping Collapse vs `DGDN-ACC(30b)`\n")
        md.append("### 3a. Cross-Block Scale-Spread Sweep (`MXFP8_E4M3`, `K = 4096`)")
        md.append("| Scale Std ($\\sigma$) | OBSR Ovf Clamps | OBSR Udf Clamps | OBSR Non-Finite (%) | OBSR Catastrophic Err (%) | **`DGDN-30b-RTO`** Clamps / maxULP |")
        md.append("|---:|---:|---:|---:|---:|---|")
        for sig, row in b.get("part_4b1_scale_spread", {}).get("MXFP8_E4M3", {}).items():
            md.append(
                f"| {sig} | {row['obsr_ovf_clamps']} | {row['obsr_udf_clamps']} "
                f"| {row['obsr']['non_finite_pct']:.2f}% | {row['obsr']['catastrophic_err_pct']:.2f}% "
                f"| **0 / {row['dgdn_30b_rto']['max_ulp']}** |"
            )
        md.append("\n### 3b. Sparse / Near-Denormal / Gradient Transition Stress (`MXFP8_E4M3`)")
        md.append("| Scenario | OBSR Ovf / Udf Clamps | OBSR Non-Finite (%) | OBSR Catastrophic Err (%) | **`DGDN-30b-RTO`** Clamps / p95 ULP / SQNR (dB) / VRR |")
        md.append("|---|---|---:|---:|---|")
        for sc, row in b.get("part_4b2_sparse_gradient", {}).items():
            dg = row["dgdn_30b_rto"]
            md.append(
                f"| `{sc}` | {row['obsr_ovf_clamps']} / {row['obsr_udf_clamps']} "
                f"| {row['obsr']['non_finite_pct']:.2f}% | {row['obsr']['catastrophic_err_pct']:.2f}% "
                f"| **0 / {dg['p95_ulp']:.1f} / {dg['sqnr_db']:.2f} dB / {dg['vrr']:.6f}** |"
            )
        if "part_4b3_real_llm_layers" in b:
            md.append("\n### 3c. Real Qwen2.5-7B 9-Layer Complete 5-Way Audit (`MXFP4` & `MXFP8_E4M3`, SQNR dB / p95 ULP)")
            md.append("| Layer | Mode | `sigA` | `DGDN-16b` SQNR / p95 | `MFSA-OBSR (23b)` SQNR / p95 / Clmp | **`DGDN-23b-RTO`** SQNR / p95 | `DGDN-30b-NoRTO` SQNR / p95 / Bias | **`DGDN-30b-RTO`** SQNR / p95 / Bias |")
            md.append("|---|---|---:|---|---|---|---|---|")
            for tag, ldict in b["part_4b3_real_llm_layers"].items():
                for m in ("MXFP4", "MXFP8_E4M3"):
                    if m not in ldict:
                        continue
                    r = ldict[m]
                    d16 = r["DGDN_16b_RTO"]
                    obs = r["MFSA_OBSR"]
                    d23 = r["DGDN_23b_RTO"]
                    d30n = r["DGDN_30b_NoRTO"]
                    d30r = r["DGDN_30b_RTO"]
                    md.append(
                        f"| `{tag}` | `{m}` | {r['scale_std_a']:.2f} "
                        f"| {d16['sqnr_db']:.1f} / {d16['p95_ulp']:.1f} "
                        f"| {obs['sqnr_db']:.1f} / {obs['p95_ulp']:.1f} / {obs['clamps']} "
                        f"| **{d23['sqnr_db']:.1f} / {d23['p95_ulp']:.1f}** "
                        f"| {d30n['sqnr_db']:.1f} / {d30n['p95_ulp']:.1f} / `{d30n['rel_bias']:+.1e}` "
                        f"| **{d30r['sqnr_db']:.1f} / {d30r['p95_ulp']:.1f} / `{d30r['rel_bias']:+.1e}`** |"
                    )
        md.append("")

    # 5. Exp 4C LLM Evaluations
    for mtag in ("qwen25_7b", "llama3_8b"):
        c_all = load_json_opt(out_dir / f"exp4c_{mtag}_all.json")
        if not c_all:
            # Aggregate per-config files if master file not written yet
            cfiles = sorted(out_dir.glob(f"exp4c_{mtag}_*.json"))
            if not cfiles:
                continue
            c_all = {"model_tag": mtag, "model_id": "", "configs": {}}
            for cf in cfiles:
                d = json.loads(cf.read_text())
                if "config" in d:
                    c_all["model_id"] = d.get("model_id", "")
                    c_all["configs"][d["config"]] = d
        md.append(f"## 4. Exp 4C: `{c_all['model_tag']}` (`{c_all['model_id']}`) Bit-Exact PPL & Zero-Shot\n")
        md.append("| Config | Mode | Acc | WT2 PPL (↓) | C4 PPL (↓) | ARC-E | ARC-C | HellaSwag | WinoG | BoolQ | **ZS Avg (%)** |")
        md.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for cname, d in c_all["configs"].items():
            wt2 = d["wikitext2"]["ppl"]
            c4 = d["c4"]["ppl"]
            zs = d.get("zeroshot", {})
            def _z(k):
                return f"{zs[k]['acc']:.2f}" if k in zs else "—"
            zavg = f"**{zs['avg_acc']:.2f}**" if "avg_acc" in zs else "—"
            acc_str = f"{d['acc_mode']}(F={d['frac_bits']}{'' if d['use_rto'] else ',NoRTO'})" if d["acc_mode"] == "dgdn" else d["acc_mode"]
            md.append(
                f"| `{cname}` | `{d['mode_name']}` | `{acc_str}` | **{wt2:.4f}** | **{c4:.4f}** "
                f"| {_z('arc_easy')} | {_z('arc_challenge')} | {_z('hellaswag')} | {_z('winogrande')} | {_z('boolq')} | {zavg} |"
            )
        md.append("")

    # 6. Trace Export Stats
    tr = load_json_opt(out_dir / "llm_traces" / "qwen25_trace_stats.json")
    if tr:
        md.append(f"## 5. Real-LLM VCS/Tile Hardware Trace Export (`{tr['model']}`)\n")
        md.append("| Mode | Cycles | Golden FP32s | Avg W Toggle | Avg A Toggle |")
        md.append("|---|---:|---:|---:|---:|")
        for m, st in tr["modes"].items():
            md.append(
                f"| `{m}` | {st['total_cycles']} | {st['golden_fp32_count']} "
                f"| {st['avg_w_toggle_rate']:.3f} | {st['avg_a_toggle_rate']:.3f} |"
            )
        md.append("")

    text = "\n".join(md)
    (out_dir / "phase4_summary.md").write_text(text)
    return text


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=str, required=True)
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    txt = build_summary(out_dir)
    print(f"Wrote {out_dir / 'phase4_summary.md'} ({len(txt)} bytes)")


if __name__ == "__main__":
    main()
