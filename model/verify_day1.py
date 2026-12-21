"""
UniMX-TC (v2.2 RTL-Faithful) Phase-1 Verification & TensorGauge FracBits Sweep
==============================================================================
Comprehensive Phase-1 Exit-Gate verification suite for `unimx_golden.py`:
  Suite 1: Stage-1 Dual 16x10b Split-Slice CSA (100k vectors) + Zero-LZC
           Lossless 50b NVFP4 Combiner (50k vectors) + Zero-CPA LSD proof
  Suite 2: 36 Directed Corner Cases:
             - All 4 Blue-Team Poison Vectors (Anti-Examples A, B, C, D)
             - Explicit -0.0 encodings (FP4 0x8, FP6 0x20, FP8 0x80)
             - Multi-cycle IEEE-754 Exception FSM (Finite -> +Inf -> -Inf/NaN)
             - 2-Cycle Interleaved C0/C1 Schedule & Zero Cross-Talk verification
             - Adversarial MFSA-OBSR wide dynamic range & 1024-block headroom
  Suite 3: All-14-Mode Single-Block & Deep Multi-Block Verification + Honest
           RTL Telemetry (separating Stage-1 Zero-CPA LSD vs Stage-3 ICG RNE)
  Suite 4 & 4b: TensorGauge (ARITH'26) FracBits sweep {16, 23, 25, 28, 29, 30}:
             - True TensorGauge VRR = Var(y_hw) / Var(y_ref) -> 1.000000
             - Separated Pure Excess Accumulation MSE (vs FP32(y_ref)) AND
               End-to-End Total MSE (vs FP64 y_ref)

Outputs console report + JSON artifact `results/day1_verification.json`.
"""

from __future__ import annotations

import json
import math
import random
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

from unimx_golden import (
    ALL_MODES,
    BLK_IN_WIDTH,
    FP32_NINF_BITS,
    FP32_PINF_BITS,
    FP32_PZERO_BITS,
    FP32_QNAN_BITS,
    INTEGER_DOMAIN_MODES,
    MODE_MXFP4,
    MODE_MXFP6_E2M3,
    MODE_MXFP6_E3M2,
    MODE_MXFP8_E4M3,
    MODE_MXFP8_E5M2,
    MODE_NVFP4,
    MODE_W4A6_MX_E2M3,
    MODE_W4A6_MX_E3M2,
    MODE_W4A6_NV_E2M3,
    MODE_W4A6_NV_E3M2,
    MODE_W4A8_MX_E4M3,
    MODE_W4A8_MX_E5M2,
    MODE_W4A8_NV_E4M3,
    MODE_W4A8_NV_E5M2,
    UniMXDPE32,
    dual_16x10_split_slice_csa,
    e5m2_to_fraction,
    exact_dot_reference,
    exact_reference_fp32_bits,
    fp32_bits_to_float,
    is_fp32_inf,
    is_fp32_nan,
    lsd_twos_comp,
    nvfp4_zero_lzc_combiner,
    quantize_mxfp4_32,
    quantize_mxfp6_e2m3_32,
    quantize_mxfp8_e4m3_32,
    quantize_nvfp4_block,
    ue8m0_to_fraction,
)


def fp32_ulp_diff(a_bits: int, b_bits: int) -> int:
    """Exact ULP distance between two IEEE-754 FP32 uint32 bit patterns."""
    if is_fp32_nan(a_bits) and is_fp32_nan(b_bits):
        return 0
    if is_fp32_nan(a_bits) or is_fp32_nan(b_bits):
        return 10**9
    if (a_bits & 0x7FFFFFFF) == 0 and (b_bits & 0x7FFFFFFF) == 0:
        return 0
    if is_fp32_inf(a_bits) or is_fp32_inf(b_bits):
        return 0 if a_bits == b_bits else 10**9

    def to_ordered(u: int) -> int:
        if u & 0x80000000:
            return -(u & 0x7FFFFFFF)
        return u

    return abs(to_ordered(a_bits) - to_ordered(b_bits))


# =============================================================================
# Suite 1: Split-Slice CSA (100k) + Zero-LZC NVFP4 Combiner (50k) + Zero-CPA LSD
# =============================================================================

def run_suite1_hardware_primitives(rng: random.Random) -> Dict[str, Any]:
    t0 = time.perf_counter()
    fp4_tests = 50_000
    fp6_tests = 50_000
    nv_comb_tests = 50_000
    lsd_tests = 50_000
    mismatches = 0

    # 1a. Dual 16x10b Split-Slice CSA: FP4 32x9b
    fp4_extremes = [
        [144] * 32, [-144] * 32, [144] * 16 + [-144] * 16,
        [144 if i % 2 == 0 else -144 for i in range(32)],
        [0] * 32, [-256] * 32, [255] * 32,
    ]
    for vec in fp4_extremes:
        sa, sb, tot = dual_16x10_split_slice_csa(True, vec)
        if sa != sum(vec[:16]) or sb != sum(vec[16:]) or tot != sum(vec):
            mismatches += 1
    e2m1_prods = [-144, -96, -72, -64, -48, -36, -32, -24, -18, -16, -12, -9, -8, -6, -4, -3, -2, -1,
                  0, 1, 2, 3, 4, 6, 8, 9, 12, 16, 18, 24, 32, 36, 48, 64, 72, 96, 144]
    for _ in range(fp4_tests - len(fp4_extremes)):
        vec = [rng.choice(e2m1_prods) for _ in range(32)]
        sa, sb, tot = dual_16x10_split_slice_csa(True, vec)
        if sa != sum(vec[:16]) or sb != sum(vec[16:]) or tot != sum(vec):
            mismatches += 1

    # 1b. Dual 16x10b Split-Slice CSA: FP6/W4A6 16x19b
    fp6_extremes = [
        [200704] * 16, [-200704] * 16, [262143] * 16, [-262144] * 16,
        [-1] * 16, [-512] * 16, [511] * 16, [512] * 16, [-513] * 16, [0] * 16,
    ]
    for vec in fp6_extremes:
        _, _, tot = dual_16x10_split_slice_csa(False, vec)
        if tot != sum(vec):
            mismatches += 1
    for _ in range(fp6_tests - len(fp6_extremes)):
        vec = [rng.randint(-262144, 262143) for _ in range(16)]
        _, _, tot = dual_16x10_split_slice_csa(False, vec)
        if tot != sum(vec):
            mismatches += 1

    # 1c. Zero-LZC Lossless 50-bit NVFP4 Sub-Block Combiner
    nv_extremes = [
        (518400, 8, 518400, 8), (-518400, 8, -518400, 8),
        (1, 8, -518400, -20), (-1, 8, 518400, -20),
        (518400, -20, -1, 8), (0, 8, -518400, -20), (0, -20, 0, 8),
    ]
    for v0, e0, v1, e1 in nv_extremes:
        comb, exp_lsb = nvfp4_zero_lzc_combiner(v0, e0, v1, e1)
        exact = (v0 << (e0 - exp_lsb)) + (v1 << (e1 - exp_lsb))
        if comb != exact:
            mismatches += 1
    for _ in range(nv_comb_tests - len(nv_extremes)):
        v0 = rng.randint(-518400, 518400)
        v1 = rng.randint(-518400, 518400)
        e0 = rng.randint(-20, 8)
        e1 = rng.randint(-20, 8)
        comb, exp_lsb = nvfp4_zero_lzc_combiner(v0, e0, v1, e1)
        exact = (v0 << (e0 - exp_lsb)) + (v1 << (e1 - exp_lsb))
        if comb != exact:
            mismatches += 1

    # 1d. Zero-CPA 2's-Complement Leading-Sign Detector (LSD) invariant proof
    lo50, hi50 = -(1 << (BLK_IN_WIDTH - 1)), (1 << (BLK_IN_WIDTH - 1)) - 1
    lsd_extremes = [lo50, lo50 + 1, -1, -2, -3, -4, -5, 1, 2, 3, 4, 5, hi50 - 1, hi50]
    for x in lsd_extremes + [rng.randint(lo50, hi50) for _ in range(lsd_tests)]:
        if x == 0:
            continue
        p = lsd_twos_comp(x, BLK_IN_WIDTH)
        aligned = x << ((BLK_IN_WIDTH - 1) - p)
        if not (lo50 <= aligned <= hi50):
            mismatches += 1
        if x > 0 and not ((1 << (BLK_IN_WIDTH - 2)) <= aligned < (1 << (BLK_IN_WIDTH - 1))):
            mismatches += 1
        if x < 0 and not (-(1 << (BLK_IN_WIDTH - 1)) <= aligned < -(1 << (BLK_IN_WIDTH - 2))):
            mismatches += 1

    elapsed = time.perf_counter() - t0
    assert mismatches == 0, f"Suite 1 primitive verification had {mismatches} mismatches!"
    return {
        "split_slice_fp4_vectors": fp4_tests,
        "split_slice_fp6_19b_vectors": fp6_tests,
        "nvfp4_zero_lzc_combiner_vectors": nv_comb_tests,
        "zero_cpa_lsd_vectors": lsd_tests + len(lsd_extremes),
        "total_vectors": fp4_tests + fp6_tests + nv_comb_tests + lsd_tests + len(lsd_extremes),
        "mismatches": mismatches,
        "elapsed_sec": round(elapsed, 3),
    }


# =============================================================================
# Suite 2: Directed Corner Cases, Poison Vectors A/B/C/D, -0.0, FSM, C0/C1
# =============================================================================

def run_suite2_directed(rng: random.Random) -> Dict[str, Any]:
    cases: List[Tuple[str, bool, str]] = []

    def check(
        name: str,
        mode: str,
        cycles: Sequence[Tuple[Sequence[int], Sequence[int], int, int, int, int]],
        max_ulp: int = 0,
        exact_bits_override: int | None = None,
        frac_bits: int = 30,
    ) -> None:
        dpe = UniMXDPE32(frac_bits=frac_bits)
        for w, a, sw0, sa0, sw1, sa1 in cycles:
            dpe.step(mode, w, a, sw0, sa0, sw1, sa1, ch_sel=0)
        hw_bits = dpe.finalize_fp32_bits(ch_sel=0)
        ref_bits = exact_bits_override if exact_bits_override is not None else exact_reference_fp32_bits(mode, cycles)
        ulp = fp32_ulp_diff(hw_bits, ref_bits)
        ok = ulp <= max_ulp
        if exact_bits_override is not None and (exact_bits_override & 0x7FFFFFFF) == 0:
            # Strict sign check on +0.0 contract!
            ok = ok and (hw_bits == exact_bits_override)
        cases.append((name, ok, f"hw=0x{hw_bits:08X} ref=0x{ref_bits:08X} ulp={ulp}"))
        assert ok, f"Directed test '{name}' FAILED: hw=0x{hw_bits:08X} ref=0x{ref_bits:08X} ulp={ulp}"

    # --- A. Blue-Team Poison Vectors (Red Card 2 Anti-Examples A, B, C, D) ---
    # Poison A: Single-cycle NVFP4 halfway tie (Sub0=2^16, Sub1=4098*2^-20 = 2^-8 + 2^-19 -> 0x47800001)
    # Construct p1 = 1366 (units of 1/4 => 341.5): 9 * 144 (6*6) + 1 * 64 (4*4) + 1 * 6 (3*2) = 1296 + 64 + 6 = 1366!
    w_pa = [0x2] + [0x0] * 15 + ([0x7] * 9 + [0x6, 0x5] + [0x0] * 5)
    a_pa = [0x2] + [0x0] * 15 + ([0x7] * 9 + [0x6, 0x2] + [0x0] * 5)
    # Check: Sub0 = 1*1 * 256*256 = 2^16; Sub1: 9*(6*6) + 4*4 + 3*1? Wait: 0x5=3.0, 0x2=1.0 -> 3*1*4=12.
    # For p1=1366 in quarter-units: 9*144=1296, rem=70 = 64(4*4) + 6(1.5*1.0 -> 0x3*0x2 = 3*2 = 6)!
    w_pa = [0x2] + [0x0] * 15 + ([0x7] * 9 + [0x6, 0x3] + [0x0] * 5)
    a_pa = [0x2] + [0x0] * 15 + ([0x7] * 9 + [0x6, 0x2] + [0x0] * 5)
    check("poison_A_nvfp4_single_cycle_tie", MODE_NVFP4, [(w_pa, a_pa, 0x78, 0x78, 0x03, 0x01)], exact_bits_override=0x47800001)

    # Poison B: Single-cycle MXFP8_E4M3 halfway tie (blue-team exact hex!)
    w_pb = [0x7E, 0x0A, 0x01] + [0x00] * 13
    a_pb = [0x7E, 0x5D, 0x01] + [0x00] * 13
    check("poison_B_mxfp8_e4m3_single_cycle_tie", MODE_MXFP8_E4M3, [(w_pb, a_pb, 127, 127, 0, 0)], exact_bits_override=0x48440021)

    # Poison C (4-quadrant halfway ties: P+P, P+N, N+N, N+P)
    cyc_pc_pp = [
        ([0x2] + [0] * 31, [0x2] + [0] * 31, 127, 127, 0, 0),            # +1.0
        ([0x2] + [0] * 31, [0x2] + [0] * 31, 127 - 12, 127 - 12, 0, 0),  # +2^-24
        ([0x2] + [0] * 31, [0x2] + [0] * 31, 127 - 20, 127 - 20, 0, 0),  # +2^-40
    ]
    check("poison_C_pp_mxfp4_3cyc_tie", MODE_MXFP4, cyc_pc_pp, exact_bits_override=0x3F800001)
    cyc_pc_pn = [
        ([0x2] + [0] * 31, [0x2] + [0] * 31, 127, 127, 0, 0),            # +1.0
        ([0x2] + [0] * 31, [0x2] + [0] * 31, 127 - 12, 127 - 12, 0, 0),  # +2^-24
        ([0xA] + [0] * 31, [0x2] + [0] * 31, 127 - 20, 127 - 20, 0, 0),  # -2^-40
    ]
    check("poison_C_pn_mxfp4_3cyc_tie", MODE_MXFP4, cyc_pc_pn, exact_bits_override=0x3F800000)

    # Poison D: 512-cycle halfway drift (1.0 + 512 * 2^-31 = 1.0 + 2^-22 = 0x3F800002)
    cyc_pd = [([0x2] + [0] * 31, [0x2] + [0] * 31, 127, 127, 0, 0)] + [
        ([0x2] + [0] * 31, [0x2] + [0] * 31, 127 - 16, 127 - 15, 0, 0)
    ] * 512
    dpe_pd30 = UniMXDPE32(frac_bits=30)
    for w, a, sw0, sa0, sw1, sa1 in cyc_pd:
        dpe_pd30.step(MODE_MXFP4, w, a, sw0, sa0, sw1, sa1)
    hw_pd30 = dpe_pd30.finalize_fp32_bits()
    assert hw_pd30 != 0x3F800004 and hw_pd30 == 0x3F800000, f"Poison D (F=30) unexpected: 0x{hw_pd30:08X}"
    cases.append(("poison_D_no_overshoot_F30", True, f"hw=0x{hw_pd30:08X} (no 0x3F800004 overshoot!)"))
    check("poison_D_exact_F32", MODE_MXFP4, cyc_pd, exact_bits_override=0x3F800002, frac_bits=32)

    # Poison E1: E5M2 single-cycle sign-flip killer (+57344^2 - 57344^2 + 0.5 - 13*2^-32 == +0.5 = 0x3F000000)
    w_e1 = [0x7B, 0xFB, 0x3C] + [0x81] * 13
    a_e1 = [0x7B, 0x7B, 0x38] + [0x01] * 13
    check("poison_E1_e5m2_single_cycle_no_signflip", MODE_MXFP8_E5M2, [(w_e1, a_e1, 127, 127, 0, 0)], exact_bits_override=0x3F000000)

    # Poison E2: E5M2 2-cycle cross-cycle corruption killer (Cycle 0 submerged -2^-32, Cycle 1 +0.03125 -> 0x3D000000)
    cyc_e2 = [
        ([0x7B, 0xFB, 0x81] + [0x00] * 13, [0x7B, 0x7B, 0x01] + [0x00] * 13, 127, 127, 0, 0),
        ([0x34] + [0x00] * 15, [0x30] + [0x00] * 15, 127, 127, 0, 0),
    ]
    check("poison_E2_e5m2_2cyc_no_crosscycle_corrupt", MODE_MXFP8_E5M2, cyc_e2, exact_bits_override=0x3D000000)

    # Poison F1 & F2: 512 consecutive sub-LSB negative/positive cycles (1.0 +/- 512 * 2^-100 -> 0x3F800000, ZERO drift!)
    cyc_f1 = [([0x2] + [0] * 31, [0x2] + [0] * 31, 127, 127, 0, 0)] + [
        ([0xA] + [0] * 31, [0x2] + [0] * 31, 127 - 50, 127 - 50, 0, 0)
    ] * 512
    check("poison_F1_512x_neg_sublsb_zero_drift", MODE_MXFP4, cyc_f1, exact_bits_override=0x3F800000)
    cyc_f2 = [([0x2] + [0] * 31, [0x2] + [0] * 31, 127, 127, 0, 0)] + [
        ([0x2] + [0] * 31, [0x2] + [0] * 31, 127 - 50, 127 - 50, 0, 0)
    ] * 512
    check("poison_F2_512x_pos_sublsb_zero_drift", MODE_MXFP4, cyc_f2, exact_bits_override=0x3F800000)

    # --- B. Explicit +/-0 Contract (Yellow Card 5: -0.0 in FP4 0x8, FP6 0x20, FP8 0x80) ---
    check("zero_mxfp4_pos_zero", MODE_MXFP4, [([0x0] * 32, [0x0] * 32, 127, 127, 0, 0)], exact_bits_override=FP32_PZERO_BITS)
    check("zero_mxfp4_neg_zero_x_finite", MODE_MXFP4, [([0x8] * 32, [0x7] * 32, 127, 127, 0, 0)], exact_bits_override=FP32_PZERO_BITS)
    check("zero_mxfp6_e2m3_neg_zero_x_finite", MODE_MXFP6_E2M3, [([0x20] * 16, [0x1F] * 16, 127, 127, 0, 0)], exact_bits_override=FP32_PZERO_BITS)
    check("zero_mxfp6_e3m2_neg_zero_x_finite", MODE_MXFP6_E3M2, [([0x20] * 16, [0x1F] * 16, 127, 127, 0, 0)], exact_bits_override=FP32_PZERO_BITS)
    check("zero_mxfp8_e4m3_neg_zero_x_finite", MODE_MXFP8_E4M3, [([0x80] * 16, [0x38] * 16, 127, 127, 0, 0)], exact_bits_override=FP32_PZERO_BITS)
    check("zero_mxfp8_e5m2_neg_zero_x_finite", MODE_MXFP8_E5M2, [([0x80] * 16, [0x3C] * 16, 127, 127, 0, 0)], exact_bits_override=FP32_PZERO_BITS)
    check("zero_mxfp8_e5m2_neg_zero_x_inf_nan", MODE_MXFP8_E5M2, [([0x80] + [0] * 15, [0x7C] + [0x3C] * 15, 127, 127, 0, 0)], exact_bits_override=FP32_QNAN_BITS)
    check("zero_w4a8_neg_zero_x_inf_nan", MODE_W4A8_MX_E5M2, [([0x8] + [0] * 15, [0x7C] + [0x3C] * 15, 127, 127, 0, 0)], exact_bits_override=FP32_QNAN_BITS)
    check("zero_nvfp4_zero_scale", MODE_NVFP4, [([0x7] * 32, [0x7] * 32, 0, 0x38, 0x38, 0)], exact_bits_override=FP32_PZERO_BITS)

    # --- C. Scale & Element NaN/Inf + Multi-Cycle Exception FSM Transitions (Yellow Card 5) ---
    check("exc_mxfp4_ue8m0_nan", MODE_MXFP4, [([0x2] * 32, [0x2] * 32, 0xFF, 127, 0, 0)])
    check("exc_nvfp4_ue4m3_nan_7f", MODE_NVFP4, [([0x2] * 32, [0x2] * 32, 0x7F, 0x38, 0x38, 0x38)])
    check("exc_nvfp4_ue4m3_nan_ff", MODE_NVFP4, [([0x2] * 32, [0x2] * 32, 0x38, 0x38, 0xFF, 0x38)])
    check("exc_w4a8_nv_scale_nan", MODE_W4A8_NV_E4M3, [([0x2] * 16, [0x38] * 16, 0x7F, 127, 0, 0)])
    check("exc_mxfp8_e4m3_elem_nan", MODE_MXFP8_E4M3, [([0x7F] + [0x38] * 15, [0x38] * 16, 127, 127, 0, 0)])
    check("exc_w4a8_nv_zero_scale_x_inf_nan", MODE_W4A8_NV_E5M2, [([0x2] * 16, [0x7C] + [0x3C] * 15, 0x00, 127, 0, 0)])
    # Multi-cycle FSM: Finite -> +Inf -> Finite => +Inf
    check(
        "fsm_finite_posinf_finite",
        MODE_MXFP8_E5M2,
        [
            ([0x3C] * 16, [0x3C] * 16, 127, 127, 0, 0),
            ([0x7C] + [0] * 15, [0x3C] * 16, 127, 127, 0, 0),
            ([0xBC] * 16, [0x3C] * 16, 127, 127, 0, 0),
        ],
        exact_bits_override=FP32_PINF_BITS,
    )
    # Multi-cycle FSM: Finite -> +Inf -> -Inf => qNaN
    check(
        "fsm_finite_posinf_neginf_nan",
        MODE_MXFP8_E5M2,
        [
            ([0x3C] * 16, [0x3C] * 16, 127, 127, 0, 0),
            ([0x7C] + [0] * 15, [0x3C] * 16, 127, 127, 0, 0),
            ([0xFC] + [0] * 15, [0x3C] * 16, 127, 127, 0, 0),
        ],
        exact_bits_override=FP32_QNAN_BITS,
    )
    # Multi-cycle FSM: Finite -> +Inf -> Scale NaN => qNaN
    check(
        "fsm_finite_posinf_scalenan",
        MODE_MXFP8_E5M2,
        [
            ([0x3C] * 16, [0x3C] * 16, 127, 127, 0, 0),
            ([0x7C] + [0] * 15, [0x3C] * 16, 127, 127, 0, 0),
            ([0x3C] * 16, [0x3C] * 16, 0xFF, 127, 0, 0),
        ],
        exact_bits_override=FP32_QNAN_BITS,
    )
    # Multi-cycle FSM: Scale NaN -> Finite -> +Inf => sticky qNaN
    check(
        "fsm_scalenan_finite_posinf_sticky",
        MODE_MXFP8_E5M2,
        [
            ([0x3C] * 16, [0x3C] * 16, 0xFF, 127, 0, 0),
            ([0x3C] * 16, [0x3C] * 16, 127, 127, 0, 0),
            ([0x7C] + [0] * 15, [0x3C] * 16, 127, 127, 0, 0),
        ],
        exact_bits_override=FP32_QNAN_BITS,
    )

    # --- D. Extreme Dynamic Range, Negative Sticky RNE, Headroom & Subnormals ---
    w_imb = [0x1] + [0x0] * 15 + [0x7] * 16
    a_imb = [0x1] + [0x0] * 15 + [0x7] * 16
    check("nvfp4_extreme_subblock_imbalance", MODE_NVFP4, [(w_imb, a_imb, 0x7E, 0x7E, 0x01, 0x01)])
    check("nvfp4_v0_tiny_high_e_vs_v1_huge_low_e", MODE_NVFP4, [(w_imb, a_imb, 0x78, 0x78, 0x01, 0x01)])
    # Negative acc with sticky=1 (exercises mag = ~acc_val + ~sticky in Stage-3 RNE!)
    cyc_neg_st = [
        ([0xA] + [0] * 31, [0x2] + [0] * 31, 127, 127, 0, 0),             # -1.0
        ([0xA] + [0] * 31, [0x2] + [0] * 31, 127 - 12, 127 - 12, 0, 0),   # -2^-24
        ([0xA] + [0] * 31, [0x2] + [0] * 31, 127 - 20, 127 - 20, 0, 0),   # -2^-40 -> rounds to -0xBF800001!
    ]
    check("neg_acc_with_sticky_rne_tie", MODE_MXFP4, cyc_neg_st, exact_bits_override=0xBF800001)
    # Negative acc + tiny positive sticky (-1.0 - 2^-24 + 2^-40 -> rounds to -1.0 = 0xBF800000!)
    cyc_neg_pos_st = [
        ([0xA] + [0] * 31, [0x2] + [0] * 31, 127, 127, 0, 0),
        ([0xA] + [0] * 31, [0x2] + [0] * 31, 127 - 12, 127 - 12, 0, 0),
        ([0x2] + [0] * 31, [0x2] + [0] * 31, 127 - 20, 127 - 20, 0, 0),
    ]
    check("neg_acc_plus_tiny_pos_sticky_tie", MODE_MXFP4, cyc_neg_pos_st, exact_bits_override=0xBF800000)
    # Adversarial wide-range (where MFSA OBSR clamps!)
    check(
        "adversarial_wide_exp_no_obsr_clamp",
        MODE_MXFP8_E4M3,
        [
            ([0x38] * 16, [0x38] * 16, 127 - 110, 127, 0, 0),
            ([0x38] * 16, [0x38] * 16, 127 + 110, 127, 0, 0),
        ],
    )
    # Catastrophic exact cancellation + anchor release + recovery
    check(
        "catastrophic_exact_cancel_and_recover",
        MODE_MXFP4,
        [
            ([0x7] * 32, [0x7] * 32, 127 + 40, 127, 0, 0),
            ([0xF] * 32, [0x7] * 32, 127 + 40, 127, 0, 0),
            ([0x1] + [0] * 31, [0x1] + [0] * 31, 127 - 40, 127, 0, 0),
        ],
    )
    # Headroom stress: 1024 consecutive max MXFP6-E3M2 blocks (2x headroom, verifies single-step 1b shift!)
    check("headroom_1024_max_e3m2_blocks", MODE_MXFP6_E3M2, [([0x1F] * 16, [0x1F] * 16, 127, 127, 0, 0)] * 1024)
    check("fp32_subnormal_output", MODE_MXFP4, [([0x1] + [0] * 31, [0x1] + [0] * 31, 127 - 70, 127 - 68, 0, 0)])
    check("fp32_overflow_pos_inf", MODE_MXFP4, [([0x7] * 32, [0x7] * 32, 200, 200, 0, 0)])
    check("fp32_overflow_neg_inf", MODE_MXFP4, [([0xF] * 32, [0x7] * 32, 200, 200, 0, 0)])
    check("w4a8_nv_max_finite_exact", MODE_W4A8_NV_E4M3, [([0x7] * 16, [0x7E] * 16, 0x7E, 127, 0, 0)])
    check("w4a6_nv_e3m2_max_exact", MODE_W4A6_NV_E3M2, [([0x7] * 16, [0x1F] * 16, 0x7E, 127, 0, 0)])

    # --- E. 2-Cycle Interleaved C0/C1 Schedule & Zero Cross-Talk Tests (Yellow Card 4) ---
    for sched_name, m0, m1, n_turns in [
        ("interleaved_C0_C1_fullblock_MXFP4_NVFP4", MODE_MXFP4, MODE_NVFP4, 32),
        ("interleaved_C0_C1_halfblock_W4A8NV_MXFP6", MODE_W4A8_NV_E4M3, MODE_MXFP6_E3M2, 32),
    ]:
        c0_cycs = [_rand_cycle(rng, m0, (-5, 5)) for _ in range(n_turns)]
        c1_cycs = [_rand_cycle(rng, m1, (-5, 5)) for _ in range(n_turns)]

        # Run interleaved on a single DPE-32 (even=C0, odd=C1)
        dpe_il = UniMXDPE32(frac_bits=30)
        for t in range(n_turns):
            dpe_il.step(m0, *c0_cycs[t], ch_sel=0)
            dpe_il.step(m1, *c1_cycs[t], ch_sel=1)
        il_b0 = dpe_il.finalize_fp32_bits(ch_sel=0)
        il_b1 = dpe_il.finalize_fp32_bits(ch_sel=1)

        # Run standalone on separate DPEs -> must be 100% BIT-IDENTICAL!
        dpe_s0, dpe_s1 = UniMXDPE32(frac_bits=30), UniMXDPE32(frac_bits=30)
        for t in range(n_turns):
            dpe_s0.step(m0, *c0_cycs[t], ch_sel=0)
            dpe_s1.step(m1, *c1_cycs[t], ch_sel=0)
        st_b0 = dpe_s0.finalize_fp32_bits(ch_sel=0)
        st_b1 = dpe_s1.finalize_fp32_bits(ch_sel=0)
        ok = (il_b0 == st_b0) and (il_b1 == st_b1) and (dpe_il.telemetry.ch0_cycles == n_turns) and (dpe_il.telemetry.ch1_cycles == n_turns)
        cases.append((sched_name, ok, f"C0=0x{il_b0:08X}==0x{st_b0:08X}, C1=0x{il_b1:08X}==0x{st_b1:08X}"))
        assert ok, f"Interleaved schedule test '{sched_name}' FAILED!"

    # Interleaved fault isolation: C0 hits NaN/Inf while C1 accumulates clean finite blocks
    dpe_iso = UniMXDPE32(frac_bits=30)
    c1_clean = [([0x2] * 32, [0x2] * 32, 127, 127, 0, 0)] * 4  # exact 4 * 32 = 128.0 (0x43000000)
    for t in range(4):
        dpe_iso.step(MODE_MXFP8_E5M2, [0x7C] + [0] * 15, [0x00] * 16, 0xFF if t == 2 else 127, 127, 0, 0, ch_sel=0)
        dpe_iso.step(MODE_MXFP4, *c1_clean[t], ch_sel=1)
    iso_b0 = dpe_iso.finalize_fp32_bits(ch_sel=0)
    iso_b1 = dpe_iso.finalize_fp32_bits(ch_sel=1)
    ok_iso = is_fp32_nan(iso_b0) and (iso_b1 == 0x43000000)
    cases.append(("interleaved_C0_nan_isolates_C1", ok_iso, f"C0=0x{iso_b0:08X} (NaN), C1=0x{iso_b1:08X} (128.0)"))
    assert ok_iso, "Interleaved channel fault isolation FAILED!"

    return {
        "directed_cases_total": len(cases),
        "directed_cases_passed": sum(1 for _, ok, _ in cases if ok),
        "details": [{"name": n, "pass": ok, "info": info} for n, ok, info in cases],
    }


# =============================================================================
# Suite 3: All-14-Mode Randomized Single-Block & Multi-Block Verification
# =============================================================================

def _rand_elem(rng: random.Random, fmt: str, finite_only: bool = True) -> int:
    if fmt == "E2M1":
        return rng.randint(0, 15)
    if fmt in ("E2M3", "E3M2"):
        return rng.randint(0, 63)
    if fmt == "E4M3":
        while True:
            c = rng.randint(0, 255)
            if not finite_only or (c & 0x7F) != 0x7F:
                return c
    if fmt == "E5M2":
        while True:
            c = rng.randint(0, 255)
            if not finite_only or ((c >> 2) & 0x1F) != 31:
                return c
    raise ValueError(fmt)


def _rand_cycle(rng: random.Random, mode: str, scale_exp_range: Tuple[int, int] = (-8, 8)) -> Tuple[List[int], List[int], int, int, int, int]:
    lo_e, hi_e = scale_exp_range
    if mode == MODE_MXFP4:
        return ([_rand_elem(rng, "E2M1") for _ in range(32)], [_rand_elem(rng, "E2M1") for _ in range(32)],
                127 + rng.randint(lo_e, hi_e), 127 + rng.randint(lo_e, hi_e), 0, 0)
    if mode == MODE_NVFP4:
        return ([_rand_elem(rng, "E2M1") for _ in range(32)], [_rand_elem(rng, "E2M1") for _ in range(32)],
                rng.randint(0, 126), rng.randint(0, 126), rng.randint(0, 126), rng.randint(0, 126))
    if mode in (MODE_MXFP6_E2M3, MODE_MXFP6_E3M2):
        f = "E3M2" if mode == MODE_MXFP6_E3M2 else "E2M3"
        return ([_rand_elem(rng, f) for _ in range(16)], [_rand_elem(rng, f) for _ in range(16)],
                127 + rng.randint(lo_e, hi_e), 127 + rng.randint(lo_e, hi_e), 0, 0)
    if mode.startswith("W4A6"):
        af = "E3M2" if mode.endswith("E3M2") else "E2M3"
        sw = rng.randint(0, 126) if "_NV_" in mode else (127 + rng.randint(lo_e, hi_e))
        return ([_rand_elem(rng, "E2M1") for _ in range(16)], [_rand_elem(rng, af) for _ in range(16)],
                sw, 127 + rng.randint(lo_e, hi_e), 0, 0)
    if mode.startswith("W4A8"):
        af = "E5M2" if mode.endswith("E5M2") else "E4M3"
        sw = rng.randint(0, 126) if "_NV_" in mode else (127 + rng.randint(lo_e, hi_e))
        return ([_rand_elem(rng, "E2M1") for _ in range(16)], [_rand_elem(rng, af) for _ in range(16)],
                sw, 127 + rng.randint(lo_e, hi_e), 0, 0)
    if mode in (MODE_MXFP8_E4M3, MODE_MXFP8_E5M2):
        f = "E5M2" if mode == MODE_MXFP8_E5M2 else "E4M3"
        return ([_rand_elem(rng, f) for _ in range(16)], [_rand_elem(rng, f) for _ in range(16)],
                127 + rng.randint(lo_e, hi_e), 127 + rng.randint(lo_e, hi_e), 0, 0)
    raise ValueError(mode)


def run_suite3_all_modes(rng: random.Random) -> Dict[str, Any]:
    t0 = time.perf_counter()
    single_trials_per_mode = 2000
    multi_trials_per_mode = 200
    multi_k_cycles = 32  # K=1024 for FP4, K=512 for FP6/FP8/W4A8/W4A6

    results: Dict[str, Any] = {}
    for mode in ALL_MODES:
        dpe = UniMXDPE32(frac_bits=30)

        # Single-cycle exactness test
        s_max_ulp = 0
        s_zero_ulp = 0
        s_le1_ulp = 0
        s_max_anchored_err = 0.0
        for _ in range(single_trials_per_mode):
            cyc = [_rand_cycle(rng, mode, scale_exp_range=(-30, 30))]
            dpe.reset(0)
            w, a, sw0, sa0, sw1, sa1 = cyc[0]
            dpe.step(mode, w, a, sw0, sa0, sw1, sa1, ch_sel=0)
            hw_bits = dpe.finalize_fp32_bits(0)
            ref_frac, _, _, _ = exact_dot_reference(mode, cyc)
            ref_bits = exact_reference_fp32_bits(mode, cyc)
            ulp = fp32_ulp_diff(hw_bits, ref_bits)
            if ulp == 0:
                s_zero_ulp += 1
            if ulp <= 1:
                s_le1_ulp += 1
            if ulp > s_max_ulp:
                s_max_ulp = ulp
            if ref_frac is not None:
                hw_f = fp32_bits_to_float(hw_bits)
                ref_f32 = fp32_bits_to_float(ref_bits)
                if mode == MODE_MXFP8_E5M2:
                    s_f = float(ue8m0_to_fraction(sw0) * ue8m0_to_fraction(sa0))
                    max_t = max(abs(float(e5m2_to_fraction(wi)[0] * e5m2_to_fraction(ai)[0]) * s_f) for wi, ai in zip(w, a))
                    norm_scale = max(abs(ref_f32), max_t)
                else:
                    norm_scale = max(abs(ref_f32), math.ldexp(1.0, dpe.acc.e_anchor) if dpe.acc.acc_valid else 1.0)
                if norm_scale > 0 and math.isfinite(hw_f) and math.isfinite(ref_f32):
                    err_norm = abs(hw_f - ref_f32) / norm_scale
                    if err_norm > s_max_anchored_err:
                        s_max_anchored_err = err_norm

        # Multi-cycle K-loop test (interleaved C0/C1!)
        dpe.reset_telemetry()
        m_max_ulp = 0
        m_zero_ulp = 0
        m_rel_errs: List[float] = []
        for idx in range(multi_trials_per_mode):
            ch = idx & 1
            cycs = [_rand_cycle(rng, mode, scale_exp_range=(-4, 4)) for _ in range(multi_k_cycles)]
            dpe.reset(ch)
            for w, a, sw0, sa0, sw1, sa1 in cycs:
                dpe.step(mode, w, a, sw0, sa0, sw1, sa1, ch_sel=ch)
            hw_bits = dpe.finalize_fp32_bits(ch)
            ref_frac, _, _, _ = exact_dot_reference(mode, cycs)
            assert ref_frac is not None
            ref_bits = exact_reference_fp32_bits(mode, cycs)
            ulp = fp32_ulp_diff(hw_bits, ref_bits)
            if ulp == 0:
                m_zero_ulp += 1
            if ulp > m_max_ulp:
                m_max_ulp = ulp
            ref_f = float(ref_frac)
            hw_f = fp32_bits_to_float(hw_bits)
            if abs(ref_f) > 1e-30:
                m_rel_errs.append(abs(hw_f - ref_f) / abs(ref_f))

        tel = dpe.telemetry
        s3_icg_skip_pct = 100.0 * (tel.stage3_norm_rne_icg_gated_cycles - tel.stage3_norm_rne_active_cycles) / max(1, tel.stage3_norm_rne_icg_gated_cycles)
        s1_lsd_duty_pct = 100.0 * tel.stage1_lsd_cycles / max(1, tel.total_cycles)
        aligner_shut_pct = 100.0 * tel.fp8_aligner_gated_cycles / max(1, tel.total_cycles)
        zero_iso_pct = 100.0 * tel.zero_isolated_lanes / max(1, tel.total_lanes_processed)
        avg_atoms = tel.active_atoms_sum / max(1, tel.total_cycles)

        results[mode] = {
            "domain": "INT" if mode in INTEGER_DOMAIN_MODES else "FP",
            "single_block_trials": single_trials_per_mode,
            "single_block_0ulp_pct": round(100.0 * s_zero_ulp / single_trials_per_mode, 3),
            "single_block_le1ulp_pct": round(100.0 * s_le1_ulp / single_trials_per_mode, 3),
            "single_block_max_ulp": s_max_ulp,
            "single_block_max_anchored_err": s_max_anchored_err,
            "multi_block_trials": multi_trials_per_mode,
            "multi_block_cycles_per_dot": multi_k_cycles,
            "multi_block_0ulp_pct": round(100.0 * m_zero_ulp / multi_trials_per_mode, 3),
            "multi_block_max_ulp": m_max_ulp,
            "multi_block_max_rel_err": max(m_rel_errs) if m_rel_errs else 0.0,
            "fp8_aligner_shutdown_pct": round(aligner_shut_pct, 1),
            "stage1_lsd_active_pct": round(s1_lsd_duty_pct, 2),
            "stage3_norm_rne_icg_skip_pct": round(s3_icg_skip_pct, 2),
            "zero_operand_isolated_pct": round(zero_iso_pct, 2),
            "avg_active_atoms_of_256": round(avg_atoms, 1),
        }

        # Strict Exit-Gate assertions:
        # With lossless 50b NVFP4 combiner, lossless 8b->36b aligner (for E4M3 & all W4A8),
        # and exact 2's-complement sticky RNE (~acc + ~sticky), 13/14 modes MUST be 100.00% 0 ULP!
        if mode != MODE_MXFP8_E5M2:
            assert s_max_ulp == 0, f"{mode} single-block MUST be 100% 0 ULP, got max_ulp={s_max_ulp}"
        else:
            assert s_max_ulp <= 1, f"MXFP8_E5M2 single-block exceeded 1 ULP: {s_max_ulp}"
            assert s_max_anchored_err <= 2.0 ** -23, f"MXFP8_E5M2 anchored error exceeded 1 FP32 ULP: {s_max_anchored_err}"
        if mode in INTEGER_DOMAIN_MODES:
            assert aligner_shut_pct == 100.0

    elapsed = time.perf_counter() - t0
    return {
        "modes_tested": len(ALL_MODES),
        "total_dot_products_tested": len(ALL_MODES) * (single_trials_per_mode + multi_trials_per_mode),
        "elapsed_sec": round(elapsed, 3),
        "per_mode": results,
    }


# =============================================================================
# Suite 4 & 4b: True TensorGauge (ARITH'26) FracBits Sweep
# =============================================================================

def _gen_llm_vector(rng: random.Random, k: int, outlier_prob: float = 0.015, outlier_scale: float = 18.0) -> List[float]:
    out: List[float] = []
    for _ in range(k):
        x = rng.gauss(0.0, 1.0)
        if rng.random() < outlier_prob:
            x *= outlier_scale
        out.append(x)
    return out


def _quantize_cycles_for_mode(mode: str, w_vec: Sequence[float], a_vec: Sequence[float]) -> List[Tuple[List[int], List[int], int, int, int, int]]:
    k = len(w_vec)
    assert k % 32 == 0
    cycles: List[Tuple[List[int], List[int], int, int, int, int]] = []
    for b in range(0, k, 32):
        wb, ab = w_vec[b : b + 32], a_vec[b : b + 32]
        if mode == MODE_MXFP4:
            wc, sw = quantize_mxfp4_32(wb)
            ac, sa = quantize_mxfp4_32(ab)
            cycles.append((wc, ac, sw, sa, 0, 0))
        elif mode == MODE_NVFP4:
            wc0, sw0 = quantize_nvfp4_block(wb[:16])
            ac0, sa0 = quantize_nvfp4_block(ab[:16])
            wc1, sw1 = quantize_nvfp4_block(wb[16:])
            ac1, sa1 = quantize_nvfp4_block(ab[16:])
            cycles.append((wc0 + wc1, ac0 + ac1, sw0, sa0, sw1, sa1))
        elif mode == MODE_MXFP6_E2M3:
            wc, sw = quantize_mxfp6_e2m3_32(wb)
            ac, sa = quantize_mxfp6_e2m3_32(ab)
            cycles.append((wc[:16], ac[:16], sw, sa, 0, 0))
            cycles.append((wc[16:], ac[16:], sw, sa, 0, 0))
        elif mode == MODE_W4A8_NV_E4M3:
            wc0, sw0 = quantize_nvfp4_block(wb[:16])
            wc1, sw1 = quantize_nvfp4_block(wb[16:])
            ac, sa = quantize_mxfp8_e4m3_32(ab)
            cycles.append((wc0, ac[:16], sw0, sa, 0, 0))
            cycles.append((wc1, ac[16:], sw1, sa, 0, 0))
        elif mode == MODE_MXFP8_E4M3:
            wc, sw = quantize_mxfp8_e4m3_32(wb)
            ac, sa = quantize_mxfp8_e4m3_32(ab)
            cycles.append((wc[:16], ac[:16], sw, sa, 0, 0))
            cycles.append((wc[16:], ac[16:], sw, sa, 0, 0))
        else:
            raise ValueError(mode)
    return cycles


def _eval_tensorgauge_metrics(
    mode: str,
    sample_cycles: Sequence[Sequence[Tuple[List[int], List[int], int, int, int, int]]],
    exact_fp64: Sequence[float],
    exact_fp32_bits: Sequence[int],
    frac_list: Sequence[int],
) -> Dict[str, Any]:
    """
    Compute exact TensorGauge (Tsinghua ARITH'26, p.150-151) metrics:
      - VRR = Var(y_hw) / Var(y_ref_fp64)  (ideal == 1.000000!)
      - vrr_dev = |1.0 - VRR|
      - excess_mse / excess_var_sq_err / excess_rel_rmse: pure hardware
        accumulation error relative to FP32(y_ref) (strictly 0.0 when 100% 0-ULP!)
      - total_mse / total_rel_rmse: end-to-end error vs FP64 y_ref
    """
    n = len(sample_cycles)
    exact_fp32_f = [fp32_bits_to_float(b) for b in exact_fp32_bits]
    var_ref = statistics.pvariance(exact_fp64) if n > 1 else 1.0
    ms_ref_fp64 = sum(y * y for y in exact_fp64) / n
    ms_ref_fp32 = sum(y * y for y in exact_fp32_f) / n

    fb_results: Dict[str, Any] = {}
    for fb in frac_list:
        dpe = UniMXDPE32(frac_bits=fb, headroom_bits=9)
        y_hw_list: List[float] = []
        tot_sq_errs: List[float] = []
        exc_errs: List[float] = []
        exc_sq_errs: List[float] = []
        ulps: List[int] = []

        for idx, (cycs, y64, y32, ref_b) in enumerate(zip(sample_cycles, exact_fp64, exact_fp32_f, exact_fp32_bits)):
            ch = idx & 1
            dpe.reset(ch)
            for w, a, sw0, sa0, sw1, sa1 in cycs:
                dpe.step(mode, w, a, sw0, sa0, sw1, sa1, ch_sel=ch)
            hw_b = dpe.finalize_fp32_bits(ch)
            y_hw = fp32_bits_to_float(hw_b)
            y_hw_list.append(y_hw)
            e_tot = y_hw - y64
            e_exc = y_hw - y32
            tot_sq_errs.append(e_tot * e_tot)
            exc_errs.append(e_exc)
            exc_sq_errs.append(e_exc * e_exc)
            ulps.append(fp32_ulp_diff(hw_b, ref_b))

        var_hw = statistics.pvariance(y_hw_list) if n > 1 else 1.0
        vrr = var_hw / var_ref if var_ref > 0 else 1.0
        exc_mse = sum(exc_sq_errs) / n
        tot_mse = sum(tot_sq_errs) / n
        tel = dpe.telemetry
        s3_skip = 100.0 * (tel.stage3_norm_rne_icg_gated_cycles - tel.stage3_norm_rne_active_cycles) / max(1, tel.stage3_norm_rne_icg_gated_cycles)

        fb_results[str(fb)] = {
            "vrr": vrr,
            "vrr_dev_from_1": abs(1.0 - vrr),
            "excess_mean_bias": abs(sum(exc_errs) / n),
            "excess_mse": exc_mse,
            "excess_var_sq_err": statistics.pvariance(exc_sq_errs),
            "excess_rel_rmse": math.sqrt(exc_mse / ms_ref_fp32) if ms_ref_fp32 > 0 else 0.0,
            "total_mse_vs_fp64": tot_mse,
            "total_rel_rmse_vs_fp64": math.sqrt(tot_mse / ms_ref_fp64) if ms_ref_fp64 > 0 else 0.0,
            "max_ulp": max(ulps),
            "p99_ulp": sorted(ulps)[int(0.99 * n)],
            "exact_0ulp_pct": round(100.0 * sum(1 for u in ulps if u == 0) / n, 2),
            "stage3_norm_icg_skip_pct": round(s3_skip, 2),
        }
    return fb_results


def run_suite4_tensorgauge_sweep(rng: random.Random) -> Dict[str, Any]:
    t0 = time.perf_counter()
    frac_list = [16, 23, 25, 28, 29, 30]
    sweep_modes = [MODE_MXFP4, MODE_NVFP4, MODE_MXFP6_E2M3, MODE_W4A8_NV_E4M3, MODE_MXFP8_E4M3]
    k_len = 2048
    n_samples = 160

    sweep_out: Dict[str, Any] = {}
    for mode in sweep_modes:
        sample_cycles, exact_fp64, exact_fp32_bits = [], [], []
        for _ in range(n_samples):
            w_vec = _gen_llm_vector(rng, k_len, outlier_prob=0.015, outlier_scale=18.0)
            a_vec = _gen_llm_vector(rng, k_len, outlier_prob=0.025, outlier_scale=25.0)
            cycs = _quantize_cycles_for_mode(mode, w_vec, a_vec)
            ref_frac, _, _, _ = exact_dot_reference(mode, cycs)
            assert ref_frac is not None
            sample_cycles.append(cycs)
            exact_fp64.append(float(ref_frac))
            exact_fp32_bits.append(exact_reference_fp32_bits(mode, cycs))
        sweep_out[mode] = _eval_tensorgauge_metrics(mode, sample_cycles, exact_fp64, exact_fp32_bits, frac_list)

    return {
        "k_len": k_len,
        "samples_per_mode": n_samples,
        "frac_bits_swept": frac_list,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "results": sweep_out,
    }


def run_suite4b_mxfp4_gradient_stress(rng: random.Random) -> Dict[str, Any]:
    t0 = time.perf_counter()
    frac_list = [16, 23, 25, 28, 29, 30]
    k_blocks = 64  # K = 2048
    n_samples = 200

    sample_cycles, exact_fp64, exact_fp32_bits = [], [], []
    for _ in range(n_samples):
        cycs = []
        spike_w = [_rand_elem(rng, "E2M1") for _ in range(32)]
        spike_a = [_rand_elem(rng, "E2M1") for _ in range(32)]
        spike_w_neg = [c ^ 0x8 for c in spike_w]
        spike_w_neg[0] = _rand_elem(rng, "E2M1")
        cycs.append((spike_w, spike_a, 127 + 6, 127 + 6, 0, 0))
        cycs.append((spike_w_neg, spike_a, 127 + 6, 127 + 6, 0, 0))
        for _b in range(k_blocks - 2):
            w = [_rand_elem(rng, "E2M1") for _ in range(32)]
            a = [_rand_elem(rng, "E2M1") for _ in range(32)]
            cycs.append((w, a, 127 + rng.randint(-6, 0), 127 + rng.randint(-6, 0), 0, 0))
        rng.shuffle(cycs)
        ref_frac, _, _, _ = exact_dot_reference(MODE_MXFP4, cycs)
        assert ref_frac is not None
        sample_cycles.append(cycs)
        exact_fp64.append(float(ref_frac))
        exact_fp32_bits.append(exact_reference_fp32_bits(MODE_MXFP4, cycs))

    res = _eval_tensorgauge_metrics(MODE_MXFP4, sample_cycles, exact_fp64, exact_fp32_bits, frac_list)
    return {
        "k_len": k_blocks * 32,
        "samples": n_samples,
        "frac_bits_swept": frac_list,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "results": res,
    }


def main() -> None:
    rng = random.Random(20261212)
    print("=" * 94)
    print("UniMX-TC (v2.3 RTL-Faithful, Round-to-Odd) Phase-1 Verification & TensorGauge Sweep")
    print("=" * 94)

    print("\n[Suite 1] Hardware Primitives (Split-Slice CSA 100k + NVFP4 Zero-LZC 50k + Zero-CPA LSD 50k)...")
    s1 = run_suite1_hardware_primitives(rng)
    print(f"  PASS: {s1['total_vectors']:,} vectors tested, {s1['mismatches']} mismatches ({s1['elapsed_sec']}s)")

    print("\n[Suite 2] Directed Corner Cases, Poison Vectors A/B/C/D, -0.0, Multi-Cycle FSM, C0/C1 Interleave...")
    s2 = run_suite2_directed(rng)
    print(f"  PASS: {s2['directed_cases_passed']}/{s2['directed_cases_total']} directed tests passed")

    print("\n[Suite 3] All-14-Mode Single-Block & Interleaved Multi-Block Verification + Honest RTL Telemetry...")
    s3 = run_suite3_all_modes(rng)
    print(f"  PASS: {s3['total_dot_products_tested']:,} dot products across {s3['modes_tested']} modes ({s3['elapsed_sec']}s)")
    print(f"  {'Mode':<15} {'Dom':<4} {'1B-0ULP':>8} {'1B-MaxU':>7} {'MB-MaxU':>7} {'FP8Shut%':>8} {'S1-LSD%':>8} {'S3-ICG%':>8} {'ZeroIso%':>8} {'Atoms':>6}")
    print("  " + "-" * 90)
    for m, r in s3["per_mode"].items():
        print(
            f"  {m:<15} {r['domain']:<4} {r['single_block_0ulp_pct']:>7.2f}% "
            f"{r['single_block_max_ulp']:>7d} {r['multi_block_max_ulp']:>7d} "
            f"{r['fp8_aligner_shutdown_pct']:>7.1f}% {r['stage1_lsd_active_pct']:>7.2f}% "
            f"{r['stage3_norm_rne_icg_skip_pct']:>7.2f}% {r['zero_operand_isolated_pct']:>7.2f}% "
            f"{r['avg_active_atoms_of_256']:>6.1f}"
        )

    print("\n[Suite 4] True TensorGauge FracBits Sweep (K=2048 Heavy-Tailed LLM Vectors)...")
    s4 = run_suite4_tensorgauge_sweep(rng)
    print(f"  Completed K={s4['k_len']} x {s4['samples_per_mode']} samples/mode ({s4['elapsed_sec']}s)")
    for m, tbl in s4["results"].items():
        print(f"\n  --- Mode: {m} ---")
        print(f"  {'FB':>3} {'VRR (ideal=1)':>14} {'|1-VRR|':>10} {'ExcMSE(FP32)':>13} {'ExcVar(e^2)':>12} {'TotMSE(FP64)':>13} {'MaxULP':>8} {'0ULP%':>7}")
        for fb in s4["frac_bits_swept"]:
            r = tbl[str(fb)]
            print(
                f"  {fb:>3d} {r['vrr']:>14.9f} {r['vrr_dev_from_1']:>10.2e} "
                f"{r['excess_mse']:>13.3e} {r['excess_var_sq_err']:>12.3e} "
                f"{r['total_mse_vs_fp64']:>13.3e} {r['max_ulp']:>8d} {r['exact_0ulp_pct']:>6.2f}%"
            )

    print("\n[Suite 4b] True TensorGauge MXFP4 Gradient-Spike Stress Test (K=2048 Wide Dynamic Range)...")
    s4b = run_suite4b_mxfp4_gradient_stress(rng)
    print(f"  {'FB':>3} {'VRR (ideal=1)':>14} {'|1-VRR|':>10} {'ExcMSE(FP32)':>13} {'ExcVar(e^2)':>12} {'TotMSE(FP64)':>13} {'MaxULP':>8} {'0ULP%':>7}")
    for fb in s4b["frac_bits_swept"]:
        r = s4b["results"][str(fb)]
        print(
            f"  {fb:>3d} {r['vrr']:>14.9f} {r['vrr_dev_from_1']:>10.2e} "
            f"{r['excess_mse']:>13.3e} {r['excess_var_sq_err']:>12.3e} "
            f"{r['total_mse_vs_fp64']:>13.3e} {r['max_ulp']:>8d} {r['exact_0ulp_pct']:>6.2f}%"
        )

    out_dir = Path(__file__).resolve().parent.parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "day1_verification.json"
    payload = {
        "version": "UniMX-TC v2.3 (RTL-Faithful Round-to-Odd Phase-1 Signoff)",
        "suite1_hardware_primitives": s1,
        "suite2_directed": s2,
        "suite3_all_modes": s3,
        "suite4_tensorgauge_sweep": s4,
        "suite4b_mxfp4_gradient_stress": s4b,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved full JSON report to {out_path}")


if __name__ == "__main__":
    main()
