"""
UniMX-TC Phase 4 / Real-LLM Hardware Trace Exporter for Phase 5 Gate-Level SAIF
===============================================================================
Captures real post-RMSNorm & post-SiLU activations and weights from Qwen2.5-7B
(Layers 0 q_proj, Layer 14 gate_proj, Layer 27 down_proj) on real WikiText-2
prefill text, quantizes them into exact OCP MX v1.0 / Blackwell NVFP4 hardware
bit encodings, and exports:

  1. Single-core `dpe32_unimx.sv` VCS traces (`traces_dpe32/llm_trace_<mode>.hex`
     + golden FP32 outputs `llm_golden_<mode>.hex` verified by `unimx_golden.py`!):
     2,112 cycles (64 warm-up + 2,048 active steady-state cycles, interleaved C0/C1).
  2. `4x4` Tile (`16x DPE-32`) broadcast VCS traces (`traces_tile4x4/tile_trace_<mode>.hex`):
     4 activation rows x 4 weight columns, 2,112 cycles, ready for Phase 5
     28nm & 40nm Post-Route PrimeTime real-LLM-waveform SAIF power sign-off!
  3. Statistical profile (`qwen25_trace_stats.json`): scale-exponent std, kurtosis,
     zero-lane fraction, and bit-toggle estimates for TCAS-I paper figures.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import torch

SRC_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC_DIR))
for cand in (SRC_DIR.parent.parent / "model", SRC_DIR.parent / "model"):
    if cand.exists():
        sys.path.insert(0, str(cand))

import unimx_golden as ug
from unimx_quant import MODE_CONFIGS, QuantizedBlockTensor, quantize_for_operand


TRACE_MODES = [
    ("mxfp4", "MXFP4"),
    ("nvfp4", "NVFP4"),
    ("mxfp6_e2m3", "MXFP6_E2M3"),
    ("mxfp6_e3m2", "MXFP6_E3M2"),
    ("w4a8_nv_e4m3", "W4A8_NV_E4M3"),
    ("mxfp8_e4m3", "MXFP8_E4M3"),
    ("mxfp8_e5m2", "MXFP8_E5M2"),
]


def pack_vec_128(codes: List[int], elem_bits: int) -> int:
    """Pack element codes LSB-first into exact 128-bit `w_vec_i` / `a_vec_i` bus."""
    val = 0
    mask = (1 << elem_bits) - 1
    for i, c in enumerate(codes):
        val |= (int(c) & mask) << (i * elem_bits)
    return val


def export_mode_traces(
    tag_name: str,
    mode_name: str,
    captured_layers: List[Tuple[str, torch.Tensor, torch.Tensor]],
    out_dpe_dir: Path,
    out_tile_dir: Path,
    total_cycles: int = 2112,  # 64 warm-up + 2048 active cycles
) -> dict:
    cfg = MODE_CONFIGS[mode_name]
    w_bits = {"E2M1": 4, "E2M3": 6, "E3M2": 6, "E4M3": 8, "E5M2": 8}[cfg.w_fmt]
    a_bits = {"E2M1": 4, "E2M3": 6, "E3M2": 6, "E4M3": 8, "E5M2": 8}[cfg.a_fmt]
    step_k = cfg.dpe_step_k  # 32 for FP4, 16 for FP6/FP8/W4A8
    k_steps_per_ch = 32 if step_k == 32 else 64  # K = 1024 per dot product!

    # Quantize all 3 real Qwen2.5-7B layers (mix all 3 depths across the 2,112 cycles!)
    q_layers: List[Tuple[str, QuantizedBlockTensor, QuantizedBlockTensor]] = []
    stats_per_layer = {}
    for lname, x_mat, w_mat in captured_layers:
        qa = quantize_for_operand(x_mat, cfg.a_fmt, cfg.a_scale, cfg.a_block, pad_multiple=32)
        qw = quantize_for_operand(w_mat, cfg.w_fmt, cfg.w_scale, cfg.w_block, pad_multiple=32)
        q_layers.append((lname, qa, qw))
        zero_a = float((qa.ints_i32 == 0).to(torch.float32).mean().item())
        zero_w = float((qw.ints_i32 == 0).to(torch.float32).mean().item())
        # Kurtosis of raw activation tensor
        xf = x_mat.reshape(-1).to(torch.float64)
        mu = xf.mean()
        var = ((xf - mu) ** 2).mean().clamp(min=1e-12)
        kurt = float((((xf - mu) ** 4).mean() / (var * var)).item())
        stats_per_layer[lname] = {
            "zero_frac_a": round(zero_a, 4),
            "zero_frac_w": round(zero_w, 4),
            "scale_std_a": round(float(qa.scale_exp_i32.to(torch.float32).std().item()), 3),
            "scale_std_w": round(float(qw.scale_exp_i32.to(torch.float32).std().item()), 3),
            "act_kurtosis": round(kurt, 2),
        }

    # --- 1. Single-Core `dpe32_unimx` Trace + Golden FP32 Verification ---
    dpe = ug.UniMXDPE32(frac_bits=30, headroom_bits=9)
    dpe.reset()
    dpe_lines: List[str] = []
    golden_lines: List[str] = []

    ch_step = [0, 0]
    ch_dp_idx = [0, 0]
    w_toggles = 0
    a_toggles = 0
    prev_w_bus = 0
    prev_a_bus = 0

    # Pre-fetch CPU lists for fast exact golden packing
    cpu_layers = []
    for lname, qa, qw in q_layers:
        cpu_layers.append((
            lname,
            qa.codes.cpu().tolist(),
            qw.codes.cpu().tolist(),
            qa.scale_codes.cpu().tolist(),
            qw.scale_codes.cpu().tolist(),
            qa.padded_k,
        ))

    for cyc in range(total_cycles):
        ch = cyc & 1
        st = ch_step[ch]
        dp_id = ch_dp_idx[ch]
        acc_clear = 1 if st == 0 else 0
        finalize = 1 if st == (k_steps_per_ch - 1) else 0

        # Rotate across the 3 real LLM layers (Layer 0 q_proj, Layer 14 gate_proj, Layer 27 down_proj)
        lname, ac_all, wc_all, sa_all, sw_all, k_pad = cpu_layers[dp_id % len(cpu_layers)]
        row_a = (dp_id * 2 + ch) % len(ac_all)
        row_w = (dp_id * 3 + ch) % len(wc_all)
        k_steps_avail = k_pad // step_k
        step_idx = (dp_id * k_steps_per_ch + st) % k_steps_avail
        k0 = step_idx * step_k

        w_slice = wc_all[row_w][k0 : k0 + step_k]
        a_slice = ac_all[row_a][k0 : k0 + step_k]
        if mode_name == "NVFP4":
            sb0 = step_idx * 2
            sw0, sa0 = sw_all[row_w][sb0], sa_all[row_a][sb0]
            sw1, sa1 = sw_all[row_w][sb0 + 1], sa_all[row_a][sb0 + 1]
        else:
            sw_idx = step_idx // (cfg.w_block // step_k)
            sa_idx = step_idx // (cfg.a_block // step_k)
            sw0, sa0 = sw_all[row_w][sw_idx], sa_all[row_a][sa_idx]
            sw1, sa1 = 0, 0

        if acc_clear:
            dpe.reset(ch_sel=ch)
        dpe.step(mode_name, w_slice, a_slice, sw0, sa0, sw1, sa1, ch_sel=ch)

        exp_fp32 = 0
        if finalize:
            exp_fp32 = dpe.dgdn.finalize_fp32_bits(ch_sel=ch)
            golden_lines.append(f"{cyc:04d} {ch:1d} {exp_fp32:08x}")
            ch_step[ch] = 0
            ch_dp_idx[ch] += 1
        else:
            ch_step[ch] += 1

        w_bus = pack_vec_128(w_slice, w_bits)
        a_bus = pack_vec_128(a_slice, a_bits)
        if cyc >= 64:
            w_toggles += (w_bus ^ prev_w_bus).bit_count()
            a_toggles += (a_bus ^ prev_a_bus).bit_count()
        prev_w_bus, prev_a_bus = w_bus, a_bus

        # Line format: mode(1h) ch(1b) clr(1b) fin(1b) w_vec(32h) a_vec(32h) sw0(2h) sa0(2h) sw1(2h) sa1(2h)
        dpe_lines.append(
            f"{cfg.hw_mode_id:1x} {ch:1d} {acc_clear:1d} {finalize:1d} "
            f"{w_bus:032x} {a_bus:032x} {sw0:02x} {sa0:02x} {sw1:02x} {sa1:02x}"
        )

    (out_dpe_dir / f"llm_trace_{tag_name}.hex").write_text("\n".join(dpe_lines) + "\n")
    (out_dpe_dir / f"llm_golden_{tag_name}.hex").write_text("\n".join(golden_lines) + "\n")

    # --- 2. 4x4 Tile (`16x DPE-32`) Broadcast Trace (4 A-rows x 4 W-cols) ---
    tile_lines: List[str] = []
    ch_step = [0, 0]
    ch_dp_idx = [0, 0]
    for cyc in range(total_cycles):
        ch = cyc & 1
        st = ch_step[ch]
        dp_id = ch_dp_idx[ch]
        acc_clear = 1 if st == 0 else 0
        finalize = 1 if st == (k_steps_per_ch - 1) else 0

        lname, ac_all, wc_all, sa_all, sw_all, k_pad = cpu_layers[dp_id % len(cpu_layers)]
        k_steps_avail = k_pad // step_k
        step_idx = (dp_id * k_steps_per_ch + st) % k_steps_avail
        k0 = step_idx * step_k

        w_hex = []
        a_hex = []
        sw0_hex, sa0_hex, sw1_hex, sa1_hex = [], [], [], []
        for r in range(4):
            ra = (dp_id * 8 + ch * 4 + r) % len(ac_all)
            rw = (dp_id * 8 + ch * 4 + r) % len(wc_all)
            ws = wc_all[rw][k0 : k0 + step_k]
            as_ = ac_all[ra][k0 : k0 + step_k]
            w_hex.append(f"{pack_vec_128(ws, w_bits):032x}")
            a_hex.append(f"{pack_vec_128(as_, a_bits):032x}")
            if mode_name == "NVFP4":
                sb0 = step_idx * 2
                sw0_hex.append(f"{sw_all[rw][sb0]:02x}")
                sa0_hex.append(f"{sa_all[ra][sb0]:02x}")
                sw1_hex.append(f"{sw_all[rw][sb0+1]:02x}")
                sa1_hex.append(f"{sa_all[ra][sb0+1]:02x}")
            else:
                sw_i = step_idx // (cfg.w_block // step_k)
                sa_i = step_idx // (cfg.a_block // step_k)
                sw0_hex.append(f"{sw_all[rw][sw_i]:02x}")
                sa0_hex.append(f"{sa_all[ra][sa_i]:02x}")
                sw1_hex.append("00")
                sa1_hex.append("00")

        # Line format: mode ch clr fin W0..W3 A0..A3 SW0[0..3] SA0[0..3] SW1[0..3] SA1[0..3]
        tile_lines.append(
            f"{cfg.hw_mode_id:1x} {ch:1d} {acc_clear:1d} {finalize:1d} "
            + " ".join(w_hex) + " " + " ".join(a_hex) + " "
            + "".join(sw0_hex) + " " + "".join(sa0_hex) + " "
            + "".join(sw1_hex) + " " + "".join(sa1_hex)
        )
        if finalize:
            ch_step[ch] = 0
            ch_dp_idx[ch] += 1
        else:
            ch_step[ch] += 1

    (out_tile_dir / f"tile_trace_{tag_name}.hex").write_text("\n".join(tile_lines) + "\n")

    active_cycs = total_cycles - 64
    w_active_bits = step_k * w_bits
    a_active_bits = step_k * a_bits
    return {
        "mode": mode_name,
        "total_cycles": total_cycles,
        "golden_fp32_count": len(golden_lines),
        "avg_w_toggle_rate": round(w_toggles / max(1, active_cycs * w_active_bits), 4),
        "avg_a_toggle_rate": round(a_toggles / max(1, active_cycs * a_active_bits), 4),
        "layers": stats_per_layer,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-7B")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--out-dir", type=str, default=os.environ.get("PHASE4_OUT", str(Path(__file__).resolve().parent.parent / "out")))
    args = parser.parse_args()

    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = torch.device(f"cuda:{args.gpu}")
    out_dir = Path(args.out_dir)
    out_dpe = out_dir / "llm_traces" / "traces_dpe32"
    out_tile = out_dir / "llm_traces" / "traces_tile4x4"
    out_dpe.mkdir(parents=True, exist_ok=True)
    out_tile.mkdir(parents=True, exist_ok=True)

    print("=" * 74)
    print(f"[Trace Export] Extracting Real {args.model} Layer Traces for Phase 5 SAIF")
    print("=" * 74)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    text = "\n\n".join(x for x in ds["text"] if len(x.strip()) > 0)
    input_ids = tokenizer(text[:40000], return_tensors="pt")["input_ids"][:, :512].to(device)

    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map={"": device}
    )
    model.eval()

    hooks_spec = [
        (0, "self_attn", "q_proj", "L0_q_proj"),
        (14, "mlp", "gate_proj", "L14_gate_proj"),
        (len(model.model.layers) - 1, "mlp", "down_proj", "L27_down_proj"),
    ]
    captured: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
    handles = []

    for lid, blk_n, proj_n, tag in hooks_spec:
        lin = getattr(getattr(model.model.layers[lid], blk_n), proj_n)
        def _mk(t=tag, m=lin):
            def _h(_mod, inp, _out):
                xc = inp[0].detach().to(torch.float32).reshape(-1, inp[0].shape[-1])
                captured[t] = (xc[:256].contiguous(), m.weight.detach().to(torch.float32)[:256].contiguous())
            return _h
        handles.append(lin.register_forward_hook(_mk()))

    with torch.no_grad():
        _ = model(input_ids=input_ids)
    for h in handles:
        h.remove()
    del model
    torch.cuda.empty_cache()

    ordered_layers = [(tag, captured[tag][0], captured[tag][1]) for _, _, _, tag in hooks_spec]
    all_stats = {"model": args.model, "modes": {}}

    for tag_name, mode_name in TRACE_MODES:
        st = export_mode_traces(tag_name, mode_name, ordered_layers, out_dpe, out_tile)
        all_stats["modes"][tag_name] = st
        print(
            f"  Exported {tag_name:14s}: {st['total_cycles']} cycs, {st['golden_fp32_count']} golden FP32, "
            f"toggle(W/A)={st['avg_w_toggle_rate']:.3f}/{st['avg_a_toggle_rate']:.3f}"
        )

    stats_path = out_dir / "llm_traces" / "qwen25_trace_stats.json"
    stats_path.write_text(json.dumps(all_stats, indent=2))
    print(f"\nTRACE_EXPORT_PASS: Saved traces & stats to {out_dir / 'llm_traces'}")


if __name__ == "__main__":
    main()
