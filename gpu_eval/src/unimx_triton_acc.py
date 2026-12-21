"""
UniMX-TC Phase 4: Bit-Exact GPU Triton Kernels for DGDN-ACC & MFSA OBSR
=======================================================================
Implements 1-to-1 RTL-faithful GPU-accelerated GEMM kernels on NVIDIA RTX 4090
(Ada Lovelace sm_89) using Triton + PyTorch:

  1. `unimx_dgdn_gemm(...)`:
     - Exact intra-block dot products matching `unimx_stage1_int.sv` &
       `unimx_stage2_fp.sv` (using exact IEEE-754 `tl.dot(..., input_precision="ieee")`
       for integer modes, Split-Slice exact `tl.dot` for 41-bit MXFP8-E4M3 and
       45-bit W4A8-NV, and exact 16-lane `8b->36b` unsigned funnel for E5M2!).
     - Exact `DGDN-ACC` Stage-1 Zero-CPA 49b XOR LSD + Stage-2 single-shifter
       pure 2's-complement `>>>` + configurable `FracBits in {16, 23, 25, 30}`
       + configurable 1-OR-gate von Neumann Round-to-Odd (`use_rto=True/False`)
       + 1-bit headroom guard + exact-zero release + Stage-3 exact IEEE-754 RNE.
     - Verified 0-bit mismatch against `unimx_golden.py` in `01_verify_bitexact_gpu.py`.

  2. `mfsa_obsr_gemm(...)`:
     - Faithful implementation of MFSA Online Block-Scale Rebasing (OBSR,
       arXiv:2610.19645 Sec. II-C, Eqs. 2-4): single running FP32 accumulator
       S_tilde + 10-bit running combined scale s_cur, exponent-domain rebase
       `e(S_tilde) += s_cur - s_new`, clamping to +/-Inf (>254) or flush-to-zero
       (<=0), with exact live hardware clamp telemetry (`ovf_clamps`, `udf_clamps`).

  3. `UniMXLinear` & `unimx_matmul_autograd(...)`:
     - Differentiable PyTorch autograd wrapper (FP32 STE / bit-exact forward +
       bit-exact backward GEMMs) for BERT-base fine-tuning (Exp 4A) and LLM
       inference evaluation (Exp 4B / 4C).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

from unimx_quant import (
    FORMAT_SPECS,
    MODE_CONFIGS,
    QuantizedBlockTensor,
    UniMXModeConfig,
    quantize_for_operand,
)


# =============================================================================
# Triton Inline Helpers: Branchless LSD, DGDN-ACC Step, Exact FP32 RNE Packer
# =============================================================================

@triton.jit
def _bit_length_u64(x):
    """Exact branchless bit_length for non-negative int64 x in [0, 2^50 - 1]."""
    p = tl.zeros_like(x)
    rem = x
    h = (rem >> 32) != 0
    p = tl.where(h, p + 32, p)
    rem = tl.where(h, rem >> 32, rem)
    h = (rem >> 16) != 0
    p = tl.where(h, p + 16, p)
    rem = tl.where(h, rem >> 16, rem)
    h = (rem >> 8) != 0
    p = tl.where(h, p + 8, p)
    rem = tl.where(h, rem >> 8, rem)
    h = (rem >> 4) != 0
    p = tl.where(h, p + 4, p)
    rem = tl.where(h, rem >> 4, rem)
    h = (rem >> 2) != 0
    p = tl.where(h, p + 2, p)
    rem = tl.where(h, rem >> 2, rem)
    h = (rem >> 1) != 0
    p = tl.where(h, p + 1, p)
    rem = tl.where(h, rem >> 1, rem)
    p = tl.where(rem != 0, p + 1, p)
    return p


@triton.jit
def _dgdn_acc_step(
    blk_val,       # tl.int64 [BM, BN] signed 50-bit block sum
    blk_exp,       # tl.int32 [BM, BN] signed exponent of LSB of blk_val
    acc_val,       # tl.int64 [BM, BN] running signed W_ACC-bit accumulator
    e_anchor,      # tl.int32 [BM, BN] running signed 10-bit anchor exponent
    acc_valid,     # tl.int1  [BM, BN] bool
    FRAC_BITS: tl.constexpr,
    HEADROOM_BITS: tl.constexpr,
    USE_RTO: tl.constexpr,
):
    """
    100% bit-exact Stage-1 LSD + Stage-2 DGDN-ACC update matching
    `unimx_golden.py:DGDNInterleavedCore` & `unimx_dgdn_acc.sv`.
    """
    W_ACC: tl.constexpr = FRAC_BITS + HEADROOM_BITS + 1
    W_BLK_NORM: tl.constexpr = FRAC_BITS + 2
    DROP_BITS: tl.constexpr = 48 - FRAC_BITS

    one64 = tl.full((), 1, dtype=tl.int64)
    zero64 = tl.full((), 0, dtype=tl.int64)
    neg1_64 = tl.full((), -1, dtype=tl.int64)
    mask50 = (one64 << 50) - 1
    mask49 = (one64 << 49) - 1

    is_nz = blk_val != 0

    # --- Stage 1: Zero-CPA 49-bit XOR Leading-Sign Detector (LSD) ---
    u50 = blk_val & mask50
    diff49 = ((u50 >> 1) ^ u50) & mask49
    p = _bit_length_u64(diff49)  # int64 in [0 .. 49]
    lshift = 49 - p
    val_50 = blk_val << lshift

    if DROP_BITS >= 0:
        drop_mask = (one64 << DROP_BITS) - 1
        s_drop = ((val_50 & drop_mask) != 0).to(tl.int64)
        blk_norm = val_50 >> DROP_BITS
        if USE_RTO:
            blk_norm = blk_norm | s_drop
    else:
        blk_norm = val_50 << (-DROP_BITS)

    e_in = blk_exp + p.to(tl.int32) - 1

    # --- Stage 2: Single-Shifter Pure 2's-Complement Accumulate ---
    acc_init = is_nz & (~acc_valid)
    acc_both = is_nz & acc_valid

    in_gt = e_in > e_anchor
    delta = tl.where(in_gt, e_in - e_anchor, e_anchor - e_in)
    sh_src = tl.where(in_gt, acc_val, blk_norm)
    unsh = tl.where(in_gt, blk_norm, acc_val)
    sh_width = tl.where(in_gt, W_ACC, W_BLK_NORM)
    e_next = tl.where(in_gt, e_in, e_anchor)

    # Exact sra_floor_with_sticky (safe against shift >= 64 UB!)
    big_sh = delta >= sh_width
    d_safe = tl.where(big_sh, 0, delta).to(tl.int64)
    q_small = sh_src >> d_safe
    mask_small = (one64 << d_safe) - 1
    st_small = ((sh_src & mask_small) != 0).to(tl.int64)
    q_big = tl.where(sh_src < 0, neg1_64, zero64)
    st_big = (sh_src != 0).to(tl.int64)

    shifted_op = tl.where(big_sh, q_big, q_small)
    s_out = tl.where(big_sh, st_big, st_small)

    sum_val = unsh + shifted_op
    if USE_RTO:
        sum_val = sum_val | s_out

    # Single 1-bit XOR headroom check: sum[W_ACC-1] ^ sum[W_ACC-2]
    sign_b = (sum_val >> (W_ACC - 1)) & 1
    top_b = (sum_val >> (W_ACC - 2)) & 1
    ovf = (sign_b ^ top_b) != 0
    s_ovf = sum_val & 1
    sum_shr1 = sum_val >> 1
    if USE_RTO:
        sum_shr1 = sum_shr1 | s_ovf
    sum_val = tl.where(ovf, sum_shr1, sum_val)
    e_next = tl.where(ovf, e_next + 1, e_next)

    # Exact-zero release (pure tensor boolean ops for Triton 3.x strictness)
    sum_nz = sum_val != 0
    new_acc = tl.where(acc_init, blk_norm, tl.where(acc_both, tl.where(sum_nz, sum_val, zero64), acc_val))
    new_e = tl.where(acc_init, e_in, tl.where(acc_both, e_next, e_anchor))
    new_vld = acc_init | (acc_both & sum_nz) | ((~is_nz) & acc_valid)
    return new_acc, new_e, new_vld


@triton.jit
def _dgdn_finalize_fp32(
    acc_val,       # tl.int64 [BM, BN]
    e_anchor,      # tl.int32 [BM, BN]
    acc_valid,     # tl.int1  [BM, BN]
    FRAC_BITS: tl.constexpr,
):
    """
    100% bit-exact Stage-3 Post-Accumulation FP32 RNE Normalizer matching
    `unimx_golden.py:encode_fp32_rne` (with sticky=0).
    """
    one64 = tl.full((), 1, dtype=tl.int64)
    zero64 = tl.full((), 0, dtype=tl.int64)
    zero32 = tl.full((), 0, dtype=tl.uint32)
    inf_u32 = tl.full((), 0x7F800000, dtype=tl.uint32)
    mant_mask = tl.full((), 0x7FFFFF, dtype=tl.uint32)

    is_zero = (~acc_valid) | (acc_val == 0)
    is_neg = acc_val < 0
    sign_u32 = tl.where(is_neg, tl.full((), 1, dtype=tl.uint32), zero32) << 31
    mag = tl.where(is_neg, -acc_val, acc_val)
    mag_safe = tl.where(is_zero, one64, mag)

    lead = _bit_length_u64(mag_safe) - 1  # int64 in [0 .. 38]
    exp_lsb = e_anchor - FRAC_BITS        # int32
    exp_unbiased = exp_lsb + lead.to(tl.int32)

    # --- Normal path: exp_unbiased in [-126 .. 127] ---
    rshift = lead.to(tl.int32) - 23
    rs_pos = rshift > 0
    rs_safe = tl.where(rs_pos, rshift, 1).to(tl.int64)
    ls_safe = tl.where(rs_pos, 0, -rshift).to(tl.int64)

    sig24 = tl.where(rs_pos, mag_safe >> rs_safe, mag_safe << ls_safe)
    guard = tl.where(rs_pos, (mag_safe >> (rs_safe - 1)) & 1, zero64)
    low_m = (one64 << (rs_safe - 1)) - 1
    rem_st = tl.where(rs_pos, ((mag_safe & low_m) != 0).to(tl.int64), zero64)

    ru = ((guard == 1) & ((rem_st == 1) | ((sig24 & 1) == 1))).to(tl.int64)
    sig24 = sig24 + ru
    carry = sig24 == (one64 << 24)
    sig24 = tl.where(carry, sig24 >> 1, sig24)
    exp_out = tl.where(carry, exp_unbiased + 1, exp_unbiased)
    norm_ovf = exp_out > 127
    norm_bits = tl.where(
        norm_ovf,
        sign_u32 | inf_u32,
        sign_u32 | (((exp_out + 127).to(tl.uint32)) << 23) | (sig24.to(tl.uint32) & mant_mask),
    )

    # --- Subnormal path: exp_unbiased < -126 ---
    rshift_s = -149 - exp_lsb
    sub_under = rshift_s > (lead.to(tl.int32) + 2)
    rs_s_pos = (rshift_s > 0) & (~sub_under)
    rs_s_safe = tl.where(rs_s_pos, rshift_s, 1).to(tl.int64)
    ls_s_safe = tl.where((rshift_s <= 0) & (~sub_under), -rshift_s, 0).to(tl.int64)
    # Clamp ls_s_safe to prevent UB when in normal/overflow branch
    ls_s_safe = tl.where(ls_s_safe > 24, zero64, ls_s_safe)

    sig_s = tl.where(sub_under, zero64, tl.where(rs_s_pos, mag_safe >> rs_s_safe, mag_safe << ls_s_safe))
    guard_s = tl.where(rs_s_pos, (mag_safe >> (rs_s_safe - 1)) & 1, zero64)
    low_ms = (one64 << (rs_s_safe - 1)) - 1
    rem_sts = tl.where(rs_s_pos, ((mag_safe & low_ms) != 0).to(tl.int64), zero64)

    ru_s = ((guard_s == 1) & ((rem_sts == 1) | ((sig_s & 1) == 1))).to(tl.int64)
    sig_s = sig_s + ru_s
    sub_to_norm = sig_s >= (one64 << 23)
    sub_bits = tl.where(
        sub_to_norm,
        sign_u32 | (tl.full((), 1, dtype=tl.uint32) << 23) | (sig_s.to(tl.uint32) & mant_mask),
        sign_u32 | (sig_s.to(tl.uint32) & mant_mask),
    )

    out_bits = tl.where(
        is_zero,
        zero32,
        tl.where(exp_unbiased > 127, sign_u32 | inf_u32, tl.where(exp_unbiased >= -126, norm_bits, sub_bits)),
    )
    return tl.cast(out_bits, tl.float32, bitcast=True)


# =============================================================================
# Triton Kernels: Integer-Domain Exact Modes (MXFP4, NVFP4, MXFP6, W4A6)
# =============================================================================

@triton.jit
def _dgdn_int_domain_kernel(
    A_ptr, W_ptr, SA_ptr, SW_ptr, WA_sig_ptr, SA_sig_ptr, Out_ptr,
    M, N, K_STEPS,
    stride_am, stride_ak,
    stride_wn, stride_wk,
    stride_sam, stride_sak,
    stride_swn, stride_swk,
    stride_om, stride_on,
    STEP_K: tl.constexpr,        # 32 for MXFP4/NVFP4, 16 for MXFP6/W4A6
    IS_NVFP4: tl.constexpr,      # True for NVFP4 (2x k=16 zero-LZC 50b stitch)
    IS_W_NV: tl.constexpr,       # True for W4A6_NV (multiply sum by 4b UE4M3 sig_w)
    A_SCALE_DIV: tl.constexpr,   # 1 if 1 scale per step (k=32 step=32), 2 if 1 scale per 2 steps (k=32 step=16)
    W_SCALE_DIV: tl.constexpr,   # 1 or 2
    UNIT_SHIFT: tl.constexpr,    # 2 (FP4), 6 (E2M3), 8 (E3M2), 4 (W4A6-E2M3), 5 (W4A6-E3M2)
    FRAC_BITS: tl.constexpr,
    HEADROOM_BITS: tl.constexpr,
    USE_RTO: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_m = offs_m < M
    mask_n = offs_n < N

    acc_val = tl.zeros((BM, BN), dtype=tl.int64)
    e_anchor = tl.zeros((BM, BN), dtype=tl.int32)
    acc_valid = tl.zeros((BM, BN), dtype=tl.int1)

    if IS_NVFP4:
        # 2x k=16 sub-blocks per step (STEP_K == 32), exact Zero-LZC 50-bit stitch
        offs_k16 = tl.arange(0, 16)
        for step in range(0, K_STEPS):
            k0 = step * 32
            k1 = k0 + 16
            sb0 = step * 2
            sb1 = sb0 + 1

            a0 = tl.load(A_ptr + offs_m[:, None] * stride_am + (k0 + offs_k16[None, :]) * stride_ak,
                         mask=mask_m[:, None], other=0.0)
            w0 = tl.load(W_ptr + offs_n[:, None] * stride_wn + (k0 + offs_k16[None, :]) * stride_wk,
                         mask=mask_n[:, None], other=0.0)
            p0 = tl.dot(a0, tl.trans(w0), input_precision="ieee").to(tl.int64)

            a1 = tl.load(A_ptr + offs_m[:, None] * stride_am + (k1 + offs_k16[None, :]) * stride_ak,
                         mask=mask_m[:, None], other=0.0)
            w1 = tl.load(W_ptr + offs_n[:, None] * stride_wn + (k1 + offs_k16[None, :]) * stride_wk,
                         mask=mask_n[:, None], other=0.0)
            p1 = tl.dot(a1, tl.trans(w1), input_precision="ieee").to(tl.int64)

            # Load UE4M3 eff_exp & sig for sub-blocks 0 and 1
            ea0 = tl.load(SA_ptr + offs_m * stride_sam + sb0 * stride_sak, mask=mask_m, other=1)
            ew0 = tl.load(SW_ptr + offs_n * stride_swn + sb0 * stride_swk, mask=mask_n, other=1)
            sa0 = tl.load(SA_sig_ptr + offs_m * stride_sam + sb0 * stride_sak, mask=mask_m, other=0).to(tl.int64)
            sw0 = tl.load(WA_sig_ptr + offs_n * stride_swn + sb0 * stride_swk, mask=mask_n, other=0).to(tl.int64)

            ea1 = tl.load(SA_ptr + offs_m * stride_sam + sb1 * stride_sak, mask=mask_m, other=1)
            ew1 = tl.load(SW_ptr + offs_n * stride_swn + sb1 * stride_swk, mask=mask_n, other=1)
            sa1 = tl.load(SA_sig_ptr + offs_m * stride_sam + sb1 * stride_sak, mask=mask_m, other=0).to(tl.int64)
            sw1 = tl.load(WA_sig_ptr + offs_n * stride_swn + sb1 * stride_swk, mask=mask_n, other=0).to(tl.int64)

            v0 = p0 * (sa0[:, None] * sw0[None, :])
            v1 = p1 * (sa1[:, None] * sw1[None, :])
            e0 = ea0[:, None] + ew0[None, :] - 22
            e1 = ea1[:, None] + ew1[None, :] - 22

            # Exact Zero-LZC 50-bit lossless combiner (0 <= d <= 28)
            ge = e0 >= e1
            v_hi = tl.where(ge, v0, v1)
            e_hi = tl.where(ge, e0, e1)
            v_lo = tl.where(ge, v1, v0)
            e_lo = tl.where(ge, e1, e0)
            d = (e_hi - e_lo).to(tl.int64)
            blk_val = (v_hi << 28) + (v_lo << (28 - d))
            blk_exp = e_hi - 28

            acc_val, e_anchor, acc_valid = _dgdn_acc_step(
                blk_val, blk_exp, acc_val, e_anchor, acc_valid,
                FRAC_BITS, HEADROOM_BITS, USE_RTO,
            )
    else:
        offs_k = tl.arange(0, STEP_K)
        for step in range(0, K_STEPS):
            k0 = step * STEP_K
            a_blk = tl.load(A_ptr + offs_m[:, None] * stride_am + (k0 + offs_k[None, :]) * stride_ak,
                            mask=mask_m[:, None], other=0.0)
            w_blk = tl.load(W_ptr + offs_n[:, None] * stride_wn + (k0 + offs_k[None, :]) * stride_wk,
                            mask=mask_n[:, None], other=0.0)
            blk_val = tl.dot(a_blk, tl.trans(w_blk), input_precision="ieee").to(tl.int64)

            sa_idx = step // A_SCALE_DIV
            sw_idx = step // W_SCALE_DIV
            ea = tl.load(SA_ptr + offs_m * stride_sam + sa_idx * stride_sak, mask=mask_m, other=0)
            ew = tl.load(SW_ptr + offs_n * stride_swn + sw_idx * stride_swk, mask=mask_n, other=0)

            if IS_W_NV:
                sw_sig = tl.load(WA_sig_ptr + offs_n * stride_swn + sw_idx * stride_swk,
                                 mask=mask_n, other=0).to(tl.int64)
                blk_val = blk_val * sw_sig[None, :]
                blk_exp = ea[:, None] + (ew[None, :] - 10) - UNIT_SHIFT
            else:
                blk_exp = ea[:, None] + ew[None, :] - UNIT_SHIFT

            acc_val, e_anchor, acc_valid = _dgdn_acc_step(
                blk_val, blk_exp, acc_val, e_anchor, acc_valid,
                FRAC_BITS, HEADROOM_BITS, USE_RTO,
            )

    out = _dgdn_finalize_fp32(acc_val, e_anchor, acc_valid, FRAC_BITS)
    tl.store(Out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on,
             out, mask=mask_m[:, None] & mask_n[None, :])


# =============================================================================
# Triton Kernel: Exact 41-bit / 45-bit E4M3 & W4A8-E4M3 via Split-Slice tl.dot
# =============================================================================

@triton.jit
def _dgdn_e4m3_split_kernel(
    A_hi_ptr, A_lo_ptr, W_hi_ptr, W_lo_ptr,
    SA_ptr, SW_ptr, SW_sig_ptr, Out_ptr,
    M, N, K_STEPS,
    stride_am, stride_ak,
    stride_wn, stride_wk,
    stride_sam, stride_sak,
    stride_swn, stride_swk,
    stride_om, stride_on,
    IS_W4A8: tl.constexpr,       # True: W is 5b E2M1 (only split A); False: split both A and W
    IS_W_NV: tl.constexpr,       # True: W uses k=16 UE4M3 scale (multiply 41b sum by 4b sig_w)
    W_SCALE_DIV: tl.constexpr,   # 1 for W4A8_NV (k=16), 2 for MXFP8 / W4A8_MX (k=32)
    UNIT_SHIFT: tl.constexpr,    # 18 for E4M3xE4M3, 10 for E2M1xE4M3
    FRAC_BITS: tl.constexpr,
    HEADROOM_BITS: tl.constexpr,
    USE_RTO: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    """
    100% bit-exact Stage-2 FP reduction for MXFP8-E4M3 (41b exact) and
    W4A8-MX/NV-E4M3 (41b / 45b exact) using our own Split-Slice identity:
      a = 512 * a_hi + a_lo  (|a_hi| <= 512, |a_lo| < 512)
      Every 16-lane partial dot product fits in <= 2^22 < 2^24 (100% exact FP32!).
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_m = offs_m < M
    mask_n = offs_n < N
    offs_k = tl.arange(0, 16)

    acc_val = tl.zeros((BM, BN), dtype=tl.int64)
    e_anchor = tl.zeros((BM, BN), dtype=tl.int32)
    acc_valid = tl.zeros((BM, BN), dtype=tl.int1)

    for step in range(0, K_STEPS):
        k0 = step * 16
        a_hi = tl.load(A_hi_ptr + offs_m[:, None] * stride_am + (k0 + offs_k[None, :]) * stride_ak,
                       mask=mask_m[:, None], other=0.0)
        a_lo = tl.load(A_lo_ptr + offs_m[:, None] * stride_am + (k0 + offs_k[None, :]) * stride_ak,
                       mask=mask_m[:, None], other=0.0)

        if IS_W4A8:
            w_lo = tl.load(W_lo_ptr + offs_n[:, None] * stride_wn + (k0 + offs_k[None, :]) * stride_wk,
                           mask=mask_n[:, None], other=0.0)
            p_hi = tl.dot(a_hi, tl.trans(w_lo), input_precision="ieee").to(tl.int64)
            p_lo = tl.dot(a_lo, tl.trans(w_lo), input_precision="ieee").to(tl.int64)
            blk_val = (p_hi << 9) + p_lo
        else:
            w_hi = tl.load(W_hi_ptr + offs_n[:, None] * stride_wn + (k0 + offs_k[None, :]) * stride_wk,
                           mask=mask_n[:, None], other=0.0)
            w_lo = tl.load(W_lo_ptr + offs_n[:, None] * stride_wn + (k0 + offs_k[None, :]) * stride_wk,
                           mask=mask_n[:, None], other=0.0)
            p_hh = tl.dot(a_hi, tl.trans(w_hi), input_precision="ieee").to(tl.int64)
            p_hl = tl.dot(a_hi, tl.trans(w_lo), input_precision="ieee").to(tl.int64)
            p_lh = tl.dot(a_lo, tl.trans(w_hi), input_precision="ieee").to(tl.int64)
            p_ll = tl.dot(a_lo, tl.trans(w_lo), input_precision="ieee").to(tl.int64)
            blk_val = (p_hh << 18) + ((p_hl + p_lh) << 9) + p_ll

        sa_idx = step // 2
        sw_idx = step // W_SCALE_DIV
        ea = tl.load(SA_ptr + offs_m * stride_sam + sa_idx * stride_sak, mask=mask_m, other=0)
        ew = tl.load(SW_ptr + offs_n * stride_swn + sw_idx * stride_swk, mask=mask_n, other=0)

        if IS_W_NV:
            sw_sig = tl.load(SW_sig_ptr + offs_n * stride_swn + sw_idx * stride_swk,
                             mask=mask_n, other=0).to(tl.int64)
            blk_val = blk_val * sw_sig[None, :]
            blk_exp = ea[:, None] + (ew[None, :] - 10) - UNIT_SHIFT
        else:
            blk_exp = ea[:, None] + ew[None, :] - UNIT_SHIFT

        acc_val, e_anchor, acc_valid = _dgdn_acc_step(
            blk_val, blk_exp, acc_val, e_anchor, acc_valid,
            FRAC_BITS, HEADROOM_BITS, USE_RTO,
        )

    out = _dgdn_finalize_fp32(acc_val, e_anchor, acc_valid, FRAC_BITS)
    tl.store(Out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on,
             out, mask=mask_m[:, None] & mask_n[None, :])


# =============================================================================
# Triton Kernel: Exact 16-Lane 8b->36b Unsigned Funnel for MXFP8-E5M2 & W4A8-E5M2
# =============================================================================

@triton.jit
def _dgdn_e5m2_funnel_kernel(
    A_code_ptr, W_code_ptr, SA_ptr, SW_ptr, SW_sig_ptr, Out_ptr,
    M, N, K_STEPS,
    stride_am, stride_ak,
    stride_wn, stride_wk,
    stride_sam, stride_sak,
    stride_swn, stride_swk,
    stride_om, stride_on,
    IS_W4A8: tl.constexpr,
    IS_W_NV: tl.constexpr,
    W_SCALE_DIV: tl.constexpr,
    FRAC_BITS: tl.constexpr,
    HEADROOM_BITS: tl.constexpr,
    USE_RTO: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    """
    100% bit-exact Stage-2 16-lane `8b->36b` unsigned funnel right-shifter
    for MXFP8-E5M2 and W4A8-*-E5M2, matching `unimx_stage2_fp.sv` bit-for-bit.
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_m = offs_m < M
    mask_n = offs_n < N

    acc_val = tl.zeros((BM, BN), dtype=tl.int64)
    e_anchor = tl.zeros((BM, BN), dtype=tl.int32)
    acc_valid = tl.zeros((BM, BN), dtype=tl.int1)

    LEFT_ALIGN: tl.constexpr = 3 if IS_W4A8 else 2
    BASE_SH: tl.constexpr = 48 if IS_W4A8 else 62  # -(base_exp - left_align - 28)

    for step in range(0, K_STEPS):
        k0 = step * 16
        # Pass 1: exact format-left-aligned max product exponent e_max = max(sh_a + sh_w)
        e_max = tl.full((BM, BN), -10000, dtype=tl.int32)
        any_nz = tl.zeros((BM, BN), dtype=tl.int1)

        for lane in tl.static_range(0, 16):
            ac = tl.load(A_code_ptr + offs_m * stride_am + (k0 + lane) * stride_ak, mask=mask_m, other=0).to(tl.int32)
            wc = tl.load(W_code_ptr + offs_n * stride_wn + (k0 + lane) * stride_wk, mask=mask_n, other=0).to(tl.int32)

            ae = (ac >> 2) & 0x1F
            am = ac & 0x3
            asig = tl.where(ae == 0, am, 4 + am)
            ash = tl.where(ae == 0, 0, ae - 1)

            if IS_W4A8:
                we = (wc >> 1) & 0x3
                wm = wc & 0x1
                wsig = tl.where(we == 0, wm, 2 + wm)
                wsh = tl.where(we == 0, 0, we - 1)
            else:
                we = (wc >> 2) & 0x1F
                wm = wc & 0x3
                wsig = tl.where(we == 0, wm, 4 + wm)
                wsh = tl.where(we == 0, 0, we - 1)

            p_nz = (asig[:, None] != 0) & (wsig[None, :] != 0)
            exp_p = ash[:, None] + wsh[None, :]
            e_max = tl.where(p_nz & (exp_p > e_max), exp_p, e_max)
            any_nz = any_nz | p_nz

        # Pass 2: exact unsigned 8b->36b funnel shift & signed accumulate
        blk_val = tl.zeros((BM, BN), dtype=tl.int64)
        for lane in tl.static_range(0, 16):
            ac = tl.load(A_code_ptr + offs_m * stride_am + (k0 + lane) * stride_ak, mask=mask_m, other=0).to(tl.int32)
            wc = tl.load(W_code_ptr + offs_n * stride_wn + (k0 + lane) * stride_wk, mask=mask_n, other=0).to(tl.int32)

            asign = (ac >> 7) & 1
            ae = (ac >> 2) & 0x1F
            am = ac & 0x3
            asig = tl.where(ae == 0, am, 4 + am)
            ash = tl.where(ae == 0, 0, ae - 1)

            if IS_W4A8:
                wsign = (wc >> 3) & 1
                we = (wc >> 1) & 0x3
                wm = wc & 0x1
                wsig = tl.where(we == 0, wm, 2 + wm)
                wsh = tl.where(we == 0, 0, we - 1)
            else:
                wsign = (wc >> 7) & 1
                we = (wc >> 2) & 0x1F
                wm = wc & 0x3
                wsig = tl.where(we == 0, wm, 4 + wm)
                wsh = tl.where(we == 0, 0, we - 1)

            p_sign = asign[:, None] ^ wsign[None, :]
            p_sig = asig[:, None] * wsig[None, :]
            p_nz = p_sig != 0
            sig_n = (p_sig << LEFT_ALIGN).to(tl.int64)
            exp_p = ash[:, None] + wsh[None, :]
            d_i = e_max - exp_p
            in_range = p_nz & (d_i < 36)
            d_safe = tl.where(in_range, d_i, 0).to(tl.int64)
            zero64_e5 = tl.full((), 0, dtype=tl.int64)
            mag_sh = tl.where(in_range, (sig_n << 28) >> d_safe, zero64_e5)
            signed_term = tl.where(p_sign != 0, -mag_sh, mag_sh)
            blk_val = blk_val + signed_term

        sa_idx = step // 2
        sw_idx = step // W_SCALE_DIV
        ea = tl.load(SA_ptr + offs_m * stride_sam + sa_idx * stride_sak, mask=mask_m, other=0)
        ew = tl.load(SW_ptr + offs_n * stride_swn + sw_idx * stride_swk, mask=mask_n, other=0)

        if IS_W_NV:
            sw_sig = tl.load(SW_sig_ptr + offs_n * stride_swn + sw_idx * stride_swk,
                             mask=mask_n, other=0).to(tl.int64)
            blk_val = blk_val * sw_sig[None, :]
            blk_exp = ea[:, None] + (ew[None, :] - 10) + e_max - BASE_SH
        else:
            blk_exp = ea[:, None] + ew[None, :] + e_max - BASE_SH

        blk_val = tl.where(any_nz, blk_val, tl.full((), 0, dtype=tl.int64))
        acc_val, e_anchor, acc_valid = _dgdn_acc_step(
            blk_val, blk_exp, acc_val, e_anchor, acc_valid,
            FRAC_BITS, HEADROOM_BITS, USE_RTO,
        )

    out = _dgdn_finalize_fp32(acc_val, e_anchor, acc_valid, FRAC_BITS)
    tl.store(Out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on,
             out, mask=mask_m[:, None] & mask_n[None, :])


# =============================================================================
# Triton Kernel: Exact MFSA OBSR (arXiv:2610.19645 Sec. II-C, Eqs. 2-4)
# =============================================================================

@triton.jit
def _mfsa_obsr_kernel(
    A_ptr, W_ptr, SA_ptr, SW_ptr, Out_ptr, Ovf_ptr, Udf_ptr,
    M, N, K_BLOCKS,
    stride_am, stride_ak,
    stride_wn, stride_wk,
    stride_sam, stride_sak,
    stride_swn, stride_swk,
    stride_om, stride_on,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    """
    Faithful MFSA Online Block-Scale Rebasing (OBSR) kernel for k=32 MX blocks:
      - Maintains running FP32 S_tilde and 10-bit s_cur (V = 2^s_cur * S_tilde).
      - At each k=32 block boundary:
          s_new = s_a + s_b
          e(S_tilde) += s_cur - s_new
          clamp to +/-Inf if e_new > 254 (ovf_cnt += 1)
          clamp to +/-0.0 if e_new <= 0  (udf_cnt += 1)
          s_cur = s_new
          S_tilde = S_tilde + sum_{i=0..31}(m_a * m_b)   [FP32 RNE]
      - Final output: ldexp(S_tilde, s_cur) to FP32.
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_m = offs_m < M
    mask_n = offs_n < N
    offs_k = tl.arange(0, 32)

    s_tilde = tl.zeros((BM, BN), dtype=tl.float32)
    s_cur = tl.zeros((BM, BN), dtype=tl.int32)
    s_valid = tl.zeros((BM, BN), dtype=tl.int1)
    ovf_cnt = tl.zeros((BM, BN), dtype=tl.int32)
    udf_cnt = tl.zeros((BM, BN), dtype=tl.int32)

    sign_mask = tl.full((), 0x80000000, dtype=tl.uint32)
    mant_mask = tl.full((), 0x007FFFFF, dtype=tl.uint32)
    inf_u32 = tl.full((), 0x7F800000, dtype=tl.uint32)

    for b in range(0, K_BLOCKS):
        k0 = b * 32
        a_blk = tl.load(A_ptr + offs_m[:, None] * stride_am + (k0 + offs_k[None, :]) * stride_ak,
                        mask=mask_m[:, None], other=0.0)
        w_blk = tl.load(W_ptr + offs_n[:, None] * stride_wn + (k0 + offs_k[None, :]) * stride_wk,
                        mask=mask_n[:, None], other=0.0)
        blk_dot = tl.dot(a_blk, tl.trans(w_blk), input_precision="ieee")

        ea = tl.load(SA_ptr + offs_m * stride_sam + b * stride_sak, mask=mask_m, other=0)
        ew = tl.load(SW_ptr + offs_n * stride_swn + b * stride_swk, mask=mask_n, other=0)
        s_new = ea[:, None] + ew[None, :]

        # Rebase S_tilde if already initialized and non-zero finite
        bits = tl.cast(s_tilde, tl.uint32, bitcast=True)
        sgn = bits & sign_mask
        exp_old = ((bits >> 23) & 0xFF).to(tl.int32)
        mant = bits & mant_mask
        is_zero_or_sub = exp_old == 0
        is_special = exp_old == 255
        do_rebase = s_valid & (~is_zero_or_sub) & (~is_special)

        exp_new = exp_old + (s_cur - s_new)
        hit_ovf = do_rebase & (exp_new > 254)
        hit_udf = do_rebase & (exp_new <= 0)
        ok_reb = do_rebase & (~hit_ovf) & (~hit_udf)

        rebased_bits = tl.where(
            hit_ovf,
            sgn | inf_u32,
            tl.where(
                hit_udf,
                sgn,  # flush-to-zero
                tl.where(ok_reb, sgn | (exp_new.to(tl.uint32) << 23) | mant, bits),
            ),
        )
        s_tilde = tl.cast(rebased_bits, tl.float32, bitcast=True)
        ovf_cnt = ovf_cnt + hit_ovf.to(tl.int32)
        udf_cnt = udf_cnt + hit_udf.to(tl.int32)

        # Accumulate new block's unscaled dot product in FP32
        s_tilde = s_tilde + blk_dot
        s_cur = s_new
        s_valid = tl.full((BM, BN), True, dtype=tl.int1)

    # Final rescale: V = S_tilde * 2^s_cur (in IEEE-754 FP32)
    bits_f = tl.cast(s_tilde, tl.uint32, bitcast=True)
    sgn_f = bits_f & sign_mask
    exp_f = ((bits_f >> 23) & 0xFF).to(tl.int32)
    mant_f = bits_f & mant_mask
    is_norm_f = (exp_f > 0) & (exp_f < 255)
    exp_final = exp_f + s_cur
    fin_ovf = is_norm_f & (exp_final > 254)
    fin_udf = is_norm_f & (exp_final <= 0)
    fin_ok = is_norm_f & (~fin_ovf) & (~fin_udf)
    # Handle final subnormal gently (shift mantissa right by 1 - exp_final)
    sub_sh = 1 - exp_final
    fin_sub = fin_udf & (sub_sh <= 24)
    sub_sh_safe = tl.where(fin_sub, sub_sh, 1).to(tl.uint32)
    full_m = (tl.full((), 1, dtype=tl.uint32) << 23) | mant_f
    sub_m = (full_m >> sub_sh_safe) & mant_mask

    out_bits = tl.where(
        fin_ovf,
        sgn_f | inf_u32,
        tl.where(
            fin_sub,
            sgn_f | sub_m,
            tl.where(
                fin_udf,
                sgn_f,
                tl.where(fin_ok, sgn_f | (exp_final.to(tl.uint32) << 23) | mant_f, bits_f),
            ),
        ),
    )
    out_f32 = tl.cast(out_bits, tl.float32, bitcast=True)
    tl.store(Out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on,
             out_f32, mask=mask_m[:, None] & mask_n[None, :])
    tl.store(Ovf_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on,
             ovf_cnt, mask=mask_m[:, None] & mask_n[None, :])
    tl.store(Udf_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on,
             udf_cnt, mask=mask_m[:, None] & mask_n[None, :])


# =============================================================================
# High-Level Python APIs: Quantized GEMM with Bit-Exact DGDN-ACC / OBSR
# =============================================================================

@dataclass
class OBSRTelemetry:
    ovf_clamps: int
    udf_clamps: int
    total_clamps: int
    affected_outputs: int
    total_outputs: int


def unimx_dgdn_gemm_quantized(
    qa: QuantizedBlockTensor,
    qw: QuantizedBlockTensor,
    mode_name: str,
    frac_bits: int = 30,
    headroom_bits: int = 9,
    use_rto: bool = True,
) -> torch.Tensor:
    """
    Bit-exact UniMX-TC DPE-32 GEMM `Y = A @ W^T` on pre-quantized 2D tensors:
      qa: [M, K_pad], qw: [N, K_pad] -> returns FP32 [M, N].
    Matches `unimx_golden.py` and `dpe32_unimx.sv` bit-for-bit!
    """
    cfg = MODE_CONFIGS[mode_name]
    assert qa.ints_i32.ndim == 2 and qw.ints_i32.ndim == 2
    M, K = qa.ints_i32.shape
    N, Kw = qw.ints_i32.shape
    assert K == Kw and K % 32 == 0, f"Shape mismatch: {qa.ints_i32.shape} vs {qw.ints_i32.shape}"

    device = qa.ints_i32.device
    out = torch.empty((M, N), dtype=torch.float32, device=device)

    BM = 64 if M >= 64 else 32
    BN = 64 if N >= 64 else 32
    grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))

    if cfg.is_int_domain:
        a_f32 = qa.ints_i32.to(torch.float32).contiguous()
        w_f32 = qw.ints_i32.to(torch.float32).contiguous()
        sa_e = qa.scale_exp_i32.contiguous()
        sw_e = qw.scale_exp_i32.contiguous()
        sa_s = qa.scale_sig_i32.contiguous()
        sw_s = qw.scale_sig_i32.contiguous()

        is_nvfp4 = (mode_name == "NVFP4")
        is_w_nv = (cfg.w_scale == "UE4M3") and not is_nvfp4
        unit_sh = FORMAT_SPECS[cfg.w_fmt].unit_shift + FORMAT_SPECS[cfg.a_fmt].unit_shift
        a_sdiv = cfg.a_block // cfg.dpe_step_k
        w_sdiv = cfg.w_block // cfg.dpe_step_k
        k_steps = K // cfg.dpe_step_k

        _dgdn_int_domain_kernel[grid](
            a_f32, w_f32, sa_e, sw_e, sw_s, sa_s, out,
            M, N, k_steps,
            a_f32.stride(0), a_f32.stride(1),
            w_f32.stride(0), w_f32.stride(1),
            sa_e.stride(0), sa_e.stride(1),
            sw_e.stride(0), sw_e.stride(1),
            out.stride(0), out.stride(1),
            STEP_K=cfg.dpe_step_k,
            IS_NVFP4=is_nvfp4,
            IS_W_NV=is_w_nv,
            A_SCALE_DIV=a_sdiv,
            W_SCALE_DIV=w_sdiv,
            UNIT_SHIFT=unit_sh,
            FRAC_BITS=frac_bits,
            HEADROOM_BITS=headroom_bits,
            USE_RTO=use_rto,
            BM=BM,
            BN=BN,
        )
    elif cfg.a_fmt == "E4M3":
        # Split-Slice exact 41-bit / 45-bit E4M3 / W4A8-E4M3
        a_int = qa.ints_i32
        a_hi = (a_int >> 9).to(torch.float32).contiguous()
        a_lo = (a_int & 0x1FF).to(torch.float32).contiguous()

        is_w4a8 = (cfg.w_fmt == "E2M1")
        is_w_nv = (cfg.w_scale == "UE4M3")
        w_sdiv = cfg.w_block // 16
        unit_sh = FORMAT_SPECS[cfg.w_fmt].unit_shift + FORMAT_SPECS[cfg.a_fmt].unit_shift
        if is_w4a8:
            w_hi = qw.ints_i32.to(torch.float32).contiguous()  # unused
            w_lo = qw.ints_i32.to(torch.float32).contiguous()
        else:
            w_int = qw.ints_i32
            w_hi = (w_int >> 9).to(torch.float32).contiguous()
            w_lo = (w_int & 0x1FF).to(torch.float32).contiguous()

        sa_e = qa.scale_exp_i32.contiguous()
        sw_e = qw.scale_exp_i32.contiguous()
        sw_s = qw.scale_sig_i32.contiguous()
        k_steps = K // 16

        _dgdn_e4m3_split_kernel[grid](
            a_hi, a_lo, w_hi, w_lo, sa_e, sw_e, sw_s, out,
            M, N, k_steps,
            a_hi.stride(0), a_hi.stride(1),
            w_lo.stride(0), w_lo.stride(1),
            sa_e.stride(0), sa_e.stride(1),
            sw_e.stride(0), sw_e.stride(1),
            out.stride(0), out.stride(1),
            IS_W4A8=is_w4a8,
            IS_W_NV=is_w_nv,
            W_SCALE_DIV=w_sdiv,
            UNIT_SHIFT=unit_sh,
            FRAC_BITS=frac_bits,
            HEADROOM_BITS=headroom_bits,
            USE_RTO=use_rto,
            BM=BM,
            BN=BN,
        )
    else:
        # Exact 16-lane 8b->36b unsigned funnel for E5M2 / W4A8-E5M2
        a_c = qa.codes.contiguous()
        w_c = qw.codes.contiguous()
        sa_e = qa.scale_exp_i32.contiguous()
        sw_e = qw.scale_exp_i32.contiguous()
        sw_s = qw.scale_sig_i32.contiguous()
        is_w4a8 = (cfg.w_fmt == "E2M1")
        is_w_nv = (cfg.w_scale == "UE4M3")
        w_sdiv = cfg.w_block // 16
        k_steps = K // 16
        BM_e5 = 32
        BN_e5 = 32
        grid_e5 = (triton.cdiv(M, BM_e5), triton.cdiv(N, BN_e5))
        _dgdn_e5m2_funnel_kernel[grid_e5](
            a_c, w_c, sa_e, sw_e, sw_s, out,
            M, N, k_steps,
            a_c.stride(0), a_c.stride(1),
            w_c.stride(0), w_c.stride(1),
            sa_e.stride(0), sa_e.stride(1),
            sw_e.stride(0), sw_e.stride(1),
            out.stride(0), out.stride(1),
            IS_W4A8=is_w4a8,
            IS_W_NV=is_w_nv,
            W_SCALE_DIV=w_sdiv,
            FRAC_BITS=frac_bits,
            HEADROOM_BITS=headroom_bits,
            USE_RTO=use_rto,
            BM=BM_e5,
            BN=BN_e5,
        )

    alpha = qa.global_scale * qw.global_scale
    if alpha != 1.0:
        out = out * alpha
    return out


def mfsa_obsr_gemm_quantized(
    qa: QuantizedBlockTensor,
    qw: QuantizedBlockTensor,
) -> Tuple[torch.Tensor, OBSRTelemetry]:
    """
    Faithful MFSA OBSR GEMM on k=32 OCP MX quantized operands (`UE8M0`).
    Returns `(out_f32 [M, N], OBSRTelemetry)`.
    """
    assert qa.scale_type == "UE8M0" and qw.scale_type == "UE8M0"
    assert qa.block_size == 32 and qw.block_size == 32
    M, K = qa.vals_f32.shape
    N, Kw = qw.vals_f32.shape
    assert K == Kw and K % 32 == 0

    device = qa.vals_f32.device
    out = torch.empty((M, N), dtype=torch.float32, device=device)
    ovf = torch.empty((M, N), dtype=torch.int32, device=device)
    udf = torch.empty((M, N), dtype=torch.int32, device=device)

    a_v = qa.vals_f32.contiguous()
    w_v = qw.vals_f32.contiguous()
    sa_e = qa.scale_exp_i32.contiguous()
    sw_e = qw.scale_exp_i32.contiguous()

    BM = 64 if M >= 64 else 32
    BN = 64 if N >= 64 else 32
    grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))

    _mfsa_obsr_kernel[grid](
        a_v, w_v, sa_e, sw_e, out, ovf, udf,
        M, N, K // 32,
        a_v.stride(0), a_v.stride(1),
        w_v.stride(0), w_v.stride(1),
        sa_e.stride(0), sa_e.stride(1),
        sw_e.stride(0), sw_e.stride(1),
        out.stride(0), out.stride(1),
        BM=BM,
        BN=BN,
    )
    ovf_tot = int(ovf.sum().item())
    udf_tot = int(udf.sum().item())
    affected = int(((ovf + udf) > 0).sum().item())
    return out, OBSRTelemetry(
        ovf_clamps=ovf_tot,
        udf_clamps=udf_tot,
        total_clamps=ovf_tot + udf_tot,
        affected_outputs=affected,
        total_outputs=M * N,
    )


def unimx_linear_forward(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    mode_name: str,
    acc_mode: str = "dgdn",        # "dgdn", "obsr", or "fp32_dequant"
    frac_bits: int = 30,
    use_rto: bool = True,
    prequant_w: Optional[QuantizedBlockTensor] = None,
    nv_global_scale: bool = True,
) -> Tuple[torch.Tensor, Optional[OBSRTelemetry]]:
    """
    Drop-in replacement for `F.linear(x, weight, bias)` using exact UniMX-TC
    quantization + hardware-faithful accumulator (`dgdn` / `obsr` / `fp32_dequant`).
    Handles arbitrary leading batch dims `[..., K]`.
    """
    orig_shape = x.shape
    orig_dtype = x.dtype
    x2d = x.reshape(-1, orig_shape[-1])
    cfg = MODE_CONFIGS[mode_name]

    qa = quantize_for_operand(
        x2d, cfg.a_fmt, cfg.a_scale, cfg.a_block, pad_multiple=32, nv_global_scale=nv_global_scale
    )
    if prequant_w is not None:
        qw = prequant_w
    else:
        qw = quantize_for_operand(
            weight, cfg.w_fmt, cfg.w_scale, cfg.w_block, pad_multiple=32, nv_global_scale=nv_global_scale
        )

    tel: Optional[OBSRTelemetry] = None
    if acc_mode == "dgdn":
        y2d = unimx_dgdn_gemm_quantized(
            qa, qw, mode_name=mode_name, frac_bits=frac_bits, headroom_bits=9, use_rto=use_rto
        )
    elif acc_mode == "obsr":
        y2d, tel = mfsa_obsr_gemm_quantized(qa, qw)
    elif acc_mode == "fp32_dequant":
        y2d = torch.matmul(qa.dequantize(), qw.dequantize().t())
    else:
        raise ValueError(f"Unknown acc_mode: {acc_mode}")

    if bias is not None:
        y2d = y2d + bias.to(torch.float32)
    return y2d.to(orig_dtype).reshape(*orig_shape[:-1], weight.shape[0]), tel


class _UniMXLinearAutograd(torch.autograd.Function):
    """
    Differentiable UniMX-TC Linear op for BERT-base fine-tuning (Exp 4A).
    Executes BOTH forward (`Y = X W^T`) AND backward (`dX = dY W`, `dW = dY^T X`)
    through the exact hardware `DGDN-ACC(frac_bits, use_rto)` Triton kernel!
    """

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: Optional[torch.Tensor],
        mode_name: str,
        acc_mode: str,
        frac_bits: int,
        use_rto: bool,
        bwd_quant: bool,
    ) -> torch.Tensor:
        ctx.save_for_backward(x, weight, bias)
        ctx.meta = (mode_name, acc_mode, frac_bits, use_rto, bwd_quant)
        y, _ = unimx_linear_forward(
            x, weight, bias, mode_name=mode_name, acc_mode=acc_mode,
            frac_bits=frac_bits, use_rto=use_rto,
        )
        return y

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        x, weight, bias = ctx.saved_tensors
        mode_name, acc_mode, frac_bits, use_rto, bwd_quant = ctx.meta
        orig_x_shape = x.shape
        x2d = x.reshape(-1, orig_x_shape[-1])
        dy2d = grad_output.reshape(-1, grad_output.shape[-1])

        if not bwd_quant:
            dx2d = torch.matmul(dy2d.to(torch.float32), weight.to(torch.float32))
            dw = torch.matmul(dy2d.to(torch.float32).t(), x2d.to(torch.float32))
        else:
            # dX = dY @ W  (contract over N = out_features)
            dx2d, _ = unimx_linear_forward(
                dy2d, weight.t().contiguous(), None,
                mode_name=mode_name, acc_mode=acc_mode,
                frac_bits=frac_bits, use_rto=use_rto,
            )
            # dW = dY^T @ X (contract over B*S = tokens; long reduction!)
            dw, _ = unimx_linear_forward(
                dy2d.t().contiguous(), x2d.t().contiguous(), None,
                mode_name=mode_name, acc_mode=acc_mode,
                frac_bits=frac_bits, use_rto=use_rto,
            )

        db = dy2d.to(torch.float32).sum(dim=0).to(bias.dtype) if bias is not None else None
        return (
            dx2d.to(x.dtype).reshape(orig_x_shape),
            dw.to(weight.dtype),
            db,
            None, None, None, None, None,
        )


def unimx_linear_autograd(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    mode_name: str,
    acc_mode: str = "dgdn",
    frac_bits: int = 30,
    use_rto: bool = True,
    bwd_quant: bool = True,
) -> torch.Tensor:
    return _UniMXLinearAutograd.apply(
        x, weight, bias, mode_name, acc_mode, frac_bits, use_rto, bwd_quant
    )
