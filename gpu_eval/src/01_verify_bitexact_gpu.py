"""
UniMX-TC Phase 4 / Gate 0: MANDATORY Bit-Exact GPU Verification vs unimx_golden.py
==================================================================================
Runs BEFORE any Phase 4 LLM/BERT experiment on the dual RTX 4090 server.
Asserts 0-bit mismatch (exact uint32 IEEE-754 FP32 equality) between:
  1. GPU Triton `unimx_dgdn_gemm_quantized` and CPU `unimx_golden.py` (UniMXDPE32)
     across ALL 14 hardware modes (random + adversarial negative/cancellation/subnormal).
  2. Configurable `FracBits in {16, 23, 25, 30}` and `use_rto=False` ablation.
  3. GPU Triton `mfsa_obsr_gemm_quantized` and pure-Python MFSA OBSR reference
     (exact FP32 bits + exact overflow/underflow clamp counts).
  4. Benchmarks Triton `DGDN-ACC` latency on real Qwen2.5-7B GEMM shapes.
"""

from __future__ import annotations

import json
import math
import os
import struct
import sys
import time
from pathlib import Path
from typing import Tuple

import torch

# Allow importing unimx_golden.py from repo root or bundled copy
SRC_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC_DIR))
for cand in (SRC_DIR.parent.parent / "model", SRC_DIR.parent / "model"):
    if cand.exists():
        sys.path.insert(0, str(cand))

import unimx_golden as ug
from unimx_quant import MODE_CONFIGS, quantize_for_operand, quantize_mx_block
from unimx_triton_acc import (
    mfsa_obsr_gemm_quantized,
    unimx_dgdn_gemm_quantized,
)


def f32_to_u32(val: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(val)))[0]


def u32_to_f32(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<I", bits & 0xFFFFFFFF))[0]


def ref_obsr_dot_py(
    a_vals, w_vals, sa_exps, sw_exps
) -> Tuple[int, int, int]:
    """Pure-Python bit-exact reference for MFSA OBSR (arXiv:2610.19645 Eqs. 2-4)."""
    k_blocks = len(sa_exps)
    s_tilde = 0.0
    s_cur = 0
    s_valid = False
    ovf_cnt = 0
    udf_cnt = 0
    for b in range(k_blocks):
        # Match IEEE FP32 block dot product
        blk_dot = 0.0
        base = b * 32
        for i in range(32):
            blk_dot = u32_to_f32(f32_to_u32(blk_dot + u32_to_f32(f32_to_u32(a_vals[base + i] * w_vals[base + i]))))
        s_new = int(sa_exps[b]) + int(sw_exps[b])
        if s_valid:
            bits = f32_to_u32(s_tilde)
            sgn = bits & 0x80000000
            exp_old = (bits >> 23) & 0xFF
            mant = bits & 0x7FFFFF
            if 0 < exp_old < 255:
                exp_new = exp_old + (s_cur - s_new)
                if exp_new > 254:
                    s_tilde = u32_to_f32(sgn | 0x7F800000)
                    ovf_cnt += 1
                elif exp_new <= 0:
                    s_tilde = u32_to_f32(sgn)
                    udf_cnt += 1
                else:
                    s_tilde = u32_to_f32(sgn | (exp_new << 23) | mant)
        s_tilde = u32_to_f32(f32_to_u32(s_tilde + blk_dot))
        s_cur = s_new
        s_valid = True

    # Final rescale
    bits = f32_to_u32(s_tilde)
    sgn = bits & 0x80000000
    exp_f = (bits >> 23) & 0xFF
    mant_f = bits & 0x7FFFFF
    if 0 < exp_f < 255:
        ef = exp_f + s_cur
        if ef > 254:
            return sgn | 0x7F800000, ovf_cnt, udf_cnt
        if ef <= 0:
            sh = 1 - ef
            if sh <= 24:
                sub_m = ((1 << 23) | mant_f) >> sh
                return sgn | (sub_m & 0x7FFFFF), ovf_cnt, udf_cnt
            return sgn, ovf_cnt, udf_cnt
        return sgn | (ef << 23) | mant_f, ovf_cnt, udf_cnt
    return bits, ovf_cnt, udf_cnt


def run_golden_for_pair(
    mode_name: str,
    w_codes_row, a_codes_row, sw_codes_row, sa_codes_row,
    frac_bits: int = 30,
    headroom_bits: int = 9,
) -> int:
    cfg = MODE_CONFIGS[mode_name]
    dpe = ug.UniMXDPE32(frac_bits=frac_bits, headroom_bits=headroom_bits)
    dpe.reset()
    K = len(w_codes_row)
    step_k = cfg.dpe_step_k
    k_steps = K // step_k
    for step in range(k_steps):
        k0 = step * step_k
        w_slice = w_codes_row[k0:k0 + step_k]
        a_slice = a_codes_row[k0:k0 + step_k]
        if mode_name == "NVFP4":
            sb0 = step * 2
            dpe.step(
                mode_name, w_slice, a_slice,
                sw_codes_row[sb0], sa_codes_row[sb0],
                sw_codes_row[sb0 + 1], sa_codes_row[sb0 + 1],
                ch_sel=0,
            )
        else:
            sw_idx = step // (cfg.w_block // step_k)
            sa_idx = step // (cfg.a_block // step_k)
            dpe.step(
                mode_name, w_slice, a_slice,
                sw_codes_row[sw_idx], sa_codes_row[sa_idx],
                ch_sel=0,
            )
    return dpe.dgdn.finalize_fp32_bits(ch_sel=0)


def verify_all_14_modes(device: torch.device) -> dict:
    print("=" * 72)
    print("[Gate 0.1] Bit-Exact GPU Triton vs unimx_golden.py Across ALL 14 Modes")
    print("=" * 72)
    torch.manual_seed(20261214)
    M, N, K = 17, 19, 128  # Deliberately non-tile-aligned M, N!
    results = {}
    total_checked = 0
    total_mismatch = 0

    for mode_name, cfg in MODE_CONFIGS.items():
        # Heavy-tailed + sign-mixed distribution to stress dynamic range & cancellation
        a_fp = torch.randn((M, K), device=device, dtype=torch.float32) * torch.exp(
            torch.randn((M, 1), device=device) * 1.5
        )
        w_fp = torch.randn((N, K), device=device, dtype=torch.float32) * torch.exp(
            torch.randn((N, 1), device=device) * 1.5
        )
        # Inject exact-zero blocks & extreme rows to stress zero-release & subnormals
        a_fp[0, :32] = 0.0
        w_fp[1, 32:64] = 0.0
        a_fp[2, :] *= 1e-4

        qa = quantize_for_operand(
            a_fp, cfg.a_fmt, cfg.a_scale, cfg.a_block, pad_multiple=32, nv_global_scale=False
        )
        qw = quantize_for_operand(
            w_fp, cfg.w_fmt, cfg.w_scale, cfg.w_block, pad_multiple=32, nv_global_scale=False
        )

        gpu_out = unimx_dgdn_gemm_quantized(
            qa, qw, mode_name=mode_name, frac_bits=30, headroom_bits=9, use_rto=True
        )
        gpu_bits = gpu_out.cpu().view(torch.int32).numpy()

        a_codes = qa.codes.cpu().tolist()
        w_codes = qw.codes.cpu().tolist()
        sa_codes = qa.scale_codes.cpu().tolist()
        sw_codes = qw.scale_codes.cpu().tolist()

        mismatches = 0
        # Check a thorough grid (all 17 x 19 = 323 outputs per mode -> 4,522 total dot products!)
        for i in range(M):
            for j in range(N):
                exp_b = run_golden_for_pair(
                    mode_name, w_codes[j], a_codes[i], sw_codes[j], sa_codes[i], frac_bits=30
                )
                got_b = int(gpu_bits[i, j]) & 0xFFFFFFFF
                total_checked += 1
                if got_b != exp_b:
                    mismatches += 1
                    total_mismatch += 1
                    if mismatches <= 3:
                        print(f"  [MISMATCH] {mode_name} ({i},{j}): got=0x{got_b:08x} exp=0x{exp_b:08x}")
        status = "PASS" if mismatches == 0 else "FAIL"
        print(f"  Mode {cfg.hw_mode_id:2d} ({mode_name:14s}): checked={M*N:4d} mismatches={mismatches} [{status}]")
        results[mode_name] = {"checked": M * N, "mismatches": mismatches}

    assert total_mismatch == 0, f"FATAL: {total_mismatch} mismatches in 14-mode bit-exact check!"
    print(f"  ==> ALL 14 MODES BIT-EXACT PASS ({total_checked} outputs, 0 bit mismatch)!\n")
    return results


def verify_fracbits_and_rto_ablation(device: torch.device) -> dict:
    print("=" * 72)
    print("[Gate 0.2] Bit-Exact FracBits {16, 23, 25, 30} & No-RTO Drift Check")
    print("=" * 72)
    torch.manual_seed(42)
    M, N, K = 16, 16, 256
    a_fp = torch.randn((M, K), device=device)
    w_fp = torch.randn((N, K), device=device)
    qa = quantize_mx_block(a_fp, "E2M1", 32)
    qw = quantize_mx_block(w_fp, "E2M1", 32)
    a_codes = qa.codes.cpu().tolist()
    w_codes = qw.codes.cpu().tolist()
    sa_codes = qa.scale_codes.cpu().tolist()
    sw_codes = qw.scale_codes.cpu().tolist()

    out_summary = {}
    for fb in (16, 23, 25, 30):
        gpu_out = unimx_dgdn_gemm_quantized(qa, qw, "MXFP4", frac_bits=fb, headroom_bits=9, use_rto=True)
        gpu_bits = gpu_out.cpu().view(torch.int32).numpy()
        mm = 0
        for i in range(M):
            for j in range(N):
                exp_b = run_golden_for_pair("MXFP4", w_codes[j], a_codes[i], sw_codes[j], sa_codes[i], frac_bits=fb)
                if (int(gpu_bits[i, j]) & 0xFFFFFFFF) != exp_b:
                    mm += 1
        assert mm == 0, f"FracBits={fb} mismatch={mm}"
        print(f"  DGDN-ACC(FracBits={fb:2d}, RTO=True): checked={M*N} mismatches=0 [PASS]")
        out_summary[f"fb_{fb}"] = {"checked": M * N, "mismatches": 0}

    # Verify the Blue-Team 512-block negative sub-LSB drift test on GPU!
    # Block 0 = +1.0; Blocks 1..512 = -2^-100 (sub-LSB negative residual)
    K_drift = 513 * 32
    a_d = torch.zeros((1, K_drift), device=device)
    w_d = torch.zeros((1, K_drift), device=device)
    a_d[0, 0] = 1.0
    w_d[0, 0] = 1.0
    # Inject -2^-100 in blocks 1..512 via direct QuantizedBlockTensor scale codes
    qa_d = quantize_mx_block(a_d, "E2M1", 32)
    qw_d = quantize_mx_block(w_d, "E2M1", 32)
    # Set blocks 1..512 lane 0 to a=+1.0 (int +2), w=-1.0 (int -2), sa_exp=-50, sw_exp=-50 -> -2^-100
    for b in range(1, 513):
        qa_d.ints_i32[0, b * 32] = 2
        qw_d.ints_i32[0, b * 32] = -2
        qa_d.scale_exp_i32[0, b] = -50
        qw_d.scale_exp_i32[0, b] = -50

    y_rto = unimx_dgdn_gemm_quantized(qa_d, qw_d, "MXFP4", frac_bits=30, use_rto=True)
    y_norto = unimx_dgdn_gemm_quantized(qa_d, qw_d, "MXFP4", frac_bits=30, use_rto=False)
    b_rto = int(y_rto.cpu().view(torch.int32).item()) & 0xFFFFFFFF
    b_norto = int(y_norto.cpu().view(torch.int32).item()) & 0xFFFFFFFF
    ulp_rto = abs(b_rto - 0x3F800000)
    ulp_norto = abs(b_norto - 0x3F800000)
    print(f"  512-Block Sub-LSB Drift Test (True=0x3F800000):")
    print(f"    UniMX-TC (30b + RTO)   : 0x{b_rto:08x} (err = {ulp_rto} ULP) [LOCKED!]")
    print(f"    Ablation (30b No-RTO)  : 0x{b_norto:08x} (err = {ulp_norto} ULP) [NEGATIVE DRIFT CONFIRMED!]")
    assert ulp_rto == 0 and ulp_norto == 8, f"Expected RTO=0 ULP, No-RTO=8 ULP; got {ulp_rto}, {ulp_norto}"
    out_summary["drift_test"] = {"rto_ulp": ulp_rto, "norto_ulp": ulp_norto}
    return out_summary


def verify_mfsa_obsr(device: torch.device) -> dict:
    print("\n" + "=" * 72)
    print("[Gate 0.3] MFSA OBSR Kernel vs Pure-Python Reference & Clamp Detection")
    print("=" * 72)
    torch.manual_seed(99)
    M, N, K = 8, 8, 256
    a_fp = torch.randn((M, K), device=device)
    w_fp = torch.randn((N, K), device=device)
    qa = quantize_mx_block(a_fp, "E2M1", 32)
    qw = quantize_mx_block(w_fp, "E2M1", 32)

    # Inject intentional extreme scale swings whose TRUE sum stays 100% finite in FP32,
    # while triggering BOTH OBSR overflow (+Inf, cols [:4]) & underflow (flush-to-zero, cols [4:])!
    qa.scale_exp_i32[0, 0] = 50
    qw.scale_exp_i32[:4, 0] = 50    # s_cur = +100 (true ~2^103, finite in FP32!)
    qa.scale_exp_i32[0, 1] = -50
    qw.scale_exp_i32[:4, 1] = -50   # s_new = -100 -> s_cur - s_new = +200 -> OBSR OVERFLOW CLAMP!
    qa.scale_exp_i32[1, 0] = -50
    qw.scale_exp_i32[4:, 0] = -50   # s_cur = -100 (true ~2^-97, finite in FP32!)
    qa.scale_exp_i32[1, 1] = 50
    qw.scale_exp_i32[4:, 1] = 50    # s_new = +100 -> s_cur - s_new = -200 -> OBSR UNDERFLOW CLAMP!

    gpu_obsr, tel = mfsa_obsr_gemm_quantized(qa, qw)
    gpu_dgdn = unimx_dgdn_gemm_quantized(qa, qw, "MXFP4", frac_bits=30, use_rto=True)
    gpu_bits = gpu_obsr.cpu().view(torch.int32).numpy()

    av = qa.vals_f32.cpu().tolist()
    wv = qw.vals_f32.cpu().tolist()
    sae = qa.scale_exp_i32.cpu().tolist()
    swe = qw.scale_exp_i32.cpu().tolist()

    mm = 0
    ref_ovf, ref_udf = 0, 0
    for i in range(M):
        for j in range(N):
            exp_b, ro, ru = ref_obsr_dot_py(av[i], wv[j], sae[i], swe[j])
            ref_ovf += ro
            ref_udf += ru
            got_b = int(gpu_bits[i, j]) & 0xFFFFFFFF
            # Allow 0-1 ULP on non-clamp FP32 addition order differences (tl.dot tree vs seq)
            if got_b != exp_b:
                # For MXFP4, inner block sum is exact integer -> MUST be 0-bit diff!
                mm += 1
                if mm <= 3:
                    print(f"  [OBSR MISMATCH] ({i},{j}): got=0x{got_b:08x} exp=0x{exp_b:08x}")

    assert mm == 0, f"OBSR bit mismatches: {mm}"
    assert tel.ovf_clamps == ref_ovf and tel.udf_clamps == ref_udf, (
        f"Clamp mismatch: got ({tel.ovf_clamps},{tel.udf_clamps}) vs ({ref_ovf},{ref_udf})"
    )
    assert tel.ovf_clamps > 0 and tel.udf_clamps > 0
    assert torch.isfinite(gpu_dgdn).all(), "DGDN-ACC must remain finite without clamp!"
    print(f"  OBSR vs Python Ref : 0 bit mismatch across {M*N} outputs [PASS]")
    print(f"  OBSR Clamp Counts  : ovf={tel.ovf_clamps}, udf={tel.udf_clamps} (matches ref 100%)")
    print(f"  DGDN-ACC(30b, RTO) : 0 clamps, 100% finite across identical extreme swings [PASS]")
    return {
        "checked": M * N,
        "mismatches": mm,
        "obsr_ovf_clamps": tel.ovf_clamps,
        "obsr_udf_clamps": tel.udf_clamps,
    }


def benchmark_4090_speed(device: torch.device) -> dict:
    print("\n" + "=" * 72)
    print("[Gate 0.4] RTX 4090 Speed Benchmark (Qwen2.5-7B Projection Shapes)")
    print("=" * 72)
    # Realistic prefill shape: M=512 tokens, K=3584, N=3584
    M, K, N = 512, 3584, 3584
    a = torch.randn((M, K), device=device)
    w = torch.randn((N, K), device=device)
    bench = {}
    for mode_name in ("MXFP4", "NVFP4", "MXFP6_E2M3", "W4A8_NV_E4M3", "MXFP8_E4M3"):
        cfg = MODE_CONFIGS[mode_name]
        qa = quantize_for_operand(a, cfg.a_fmt, cfg.a_scale, cfg.a_block)
        qw = quantize_for_operand(w, cfg.w_fmt, cfg.w_scale, cfg.w_block)
        # Warmup
        _ = unimx_dgdn_gemm_quantized(qa, qw, mode_name, frac_bits=30, use_rto=True)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        iters = 5
        for _ in range(iters):
            _ = unimx_dgdn_gemm_quantized(qa, qw, mode_name, frac_bits=30, use_rto=True)
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0 / iters
        tflops = (2.0 * M * N * K) / (ms * 1e-3) / 1e12
        print(f"  {mode_name:14s} [{M}x{K}x{N}]: {ms:6.2f} ms  ({tflops:5.2f} eff-TFLOPS bit-exact DGDN-ACC)")
        bench[mode_name] = {"ms": round(ms, 3), "eff_tflops": round(tflops, 3)}
    return bench


def main() -> None:
    assert torch.cuda.is_available(), "CUDA GPU required for Gate 0!"
    device = torch.device("cuda:0")
    print(f"GPU Device: {torch.cuda.get_device_name(0)} (Count={torch.cuda.device_count()})")
    res = {
        "gpu": torch.cuda.get_device_name(0),
        "gpu_count": torch.cuda.device_count(),
        "modes_14": verify_all_14_modes(device),
        "fracbits_and_drift": verify_fracbits_and_rto_ablation(device),
        "obsr": verify_mfsa_obsr(device),
        "benchmark_512x3584x3584": benchmark_4090_speed(device),
    }
    out_dir = Path(os.environ.get("PHASE4_OUT", str(Path(__file__).resolve().parent.parent / "out")))
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "gate0_bitexact_gpu.json"
    out_path.write_text(json.dumps(res, indent=2))
    print(f"\nGATE0_BITEXACT_GPU_PASS: Saved report to {out_path}")


if __name__ == "__main__":
    main()
