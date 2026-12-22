"""
UniMX-TC (v2.3 RTL-Faithful, Round-to-Odd) Bit-Accurate Hardware Golden Model
=============================================================================
1-to-1 gate-level faithful behavioral model of UniMX-TC DPE-32 designed to
match the SystemVerilog RTL (`dpe32_unimx.sv`) bit-for-bit on every cycle:

  1. 16x Sub-Byte Reconfigurable 4x4 Compute Fabric (256 1x1 atoms)
     - FP4 modes split each 4x4 into two diagonal 2x2 tiles (128 active atoms)
     - Pure combinational zero-operand isolation on multiplier inputs
  2. Stage-1 Zero-Redundancy Dual 16x10b Signed Split-Slice Integer CSA Tree
     - Tree_A / Tree_B + single 14-bit splice adder
     - Exact integer domain for MXFP4, NVFP4, MXFP6-E2M3, MXFP6-E3M2, W4A6
  3. NVFP4 Local Scale + Zero-LZC Lossless Sub-Block Combiner
     - 2x (13x8) local scale multipliers -> V0, V1 (21b signed)
     - 5-bit exponent diff d = |e0 - e1| (<=28), single 21b->49b left shifter
       (v_lo << (28 - d)), single 22-bit upper adder -> 50-bit lossless sum
     - 100% operand-isolation shutdown of 16-lane FP8 aligner & CSA in all
       8 integer-domain modes
  4. Stage-2 16-Lane Format-Left-Aligned Lightweight 8b->36b Expansion Aligner
     - Unsigned right shift `mag_sh = (sig_n << 28) >> d_i` + zero-gate-tax
       CSA conditional 2's-complement negation `({37{s}} ^ {1'b0, mag_sh}) + s`
       (when mag_sh==0, ~0+1==0 automatically; zero -15 LSB negative bias!)
     - 100% intra-block lossless for MXFP8-E4M3 & all 4 W4A8 modes; >=34 frac
       bits below MSB for MXFP8-E5M2
     - 16-input CSA (41b signed) + lossless 41x4 shift-add scaler for W4A8-NV
       (shared with 23x4 shift-add for W4A6-NV)
  5. Stage-3 Deterministic 2-Cycle Interleaved (C0, C1) Guarded Deferred-
     Normalization Accumulator (DGDN-ACC) with von Neumann Round-to-Odd:
     - Feedforward Stage-1 (per-cycle, outside feedback loop):
         Zero-CPA 2's-complement Leading-Sign Detector (LSD: x[49:1] ^ x[48:0])
         + 50b left-aligner into sQ1.F + 1-OR-gate von Neumann Round-to-Odd
         (`blk_norm |= s_drop`)
     - Feedback Stage-2 (2-cycle interleaved channels C0/C1, ch_sel in {0,1}):
         Dual state banks (Acc_40b sQ9.30, E_anchor_10b, Valid_1b, Exc) — NO Sticky_1b
         register needed!
         ONE shared 40-bit pure 2's-complement arithmetic right shifter (>>>, sign-bit fill d>=40)
         + ONE 40-bit adder + 1-OR-gate von Neumann Round-to-Odd (`sum |= s_out`)
         + single 1-bit XOR headroom check (`sum[39]^sum[38]`) with Round-to-Odd
         + exact-zero release (`acc == 0 -> valid <= 0`)
         Eliminates single-step and terminal IEEE-754 double rounding under bounded
         cancellation (<= F - 25 = 5 bits at F=30) & bounds infinite-K sub-LSB
         signed excursion within [-1, +1] LSB of bit -30!
     - Post-Accumulation Stage-3 (ICG-gated OFF for >96.8% of K-loop cycles):
         Activated ONLY on finalize (end of K-loop):
         Standard 40b sign-magnitude CPA (`acc[39] ? -acc : acc`) + 40b LZC
         + 40b barrel left-shifter + 24b IEEE-754 RNE FP32 packer

Architecture +/-0 Contract:
  - Each channel bank resets to +0.0 (acc_val=0, acc_valid=0).
  - Under IEEE-754 RNE, (+0.0) + (-0.0) = +0.0, so any exact-zero dot product
    (including -0.0 * finite) produces +0.0 (0x00000000).
  - Negative zero inputs (-0.0: FP4 0x8, FP6 0x20, FP8 0x80) still strictly
    obey IEEE-754 exception rules ((-0.0) * (+/-Inf) -> qNaN).

Pure Python standard library only (zero external dependencies, OS-independent).
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from fractions import Fraction
from typing import List, Optional, Sequence, Tuple


# =============================================================================
# Mode Enumeration
# =============================================================================

MODE_MXFP4 = "MXFP4"                # 32x E2M1 x E2M1, k=32, UE8M0
MODE_NVFP4 = "NVFP4"                # 2x16x E2M1 x E2M1, k=16, UE4M3
MODE_MXFP6_E2M3 = "MXFP6_E2M3"      # 16x E2M3 x E2M3 (half-block/cyc), k=32, UE8M0
MODE_MXFP6_E3M2 = "MXFP6_E3M2"      # 16x E3M2 x E3M2 (half-block/cyc), k=32, UE8M0
MODE_MXFP8_E4M3 = "MXFP8_E4M3"      # 16x E4M3 x E4M3 (half-block/cyc), k=32, UE8M0
MODE_MXFP8_E5M2 = "MXFP8_E5M2"      # 16x E5M2 x E5M2 (half-block/cyc), k=32, UE8M0
MODE_W4A8_MX_E4M3 = "W4A8_MX_E4M3"  # 16x MXFP4 W (UE8M0) x MXFP8-E4M3 A (UE8M0)
MODE_W4A8_MX_E5M2 = "W4A8_MX_E5M2"  # 16x MXFP4 W (UE8M0) x MXFP8-E5M2 A (UE8M0)
MODE_W4A8_NV_E4M3 = "W4A8_NV_E4M3"  # 16x NVFP4 W (UE4M3, k=16) x MXFP8-E4M3 A (UE8M0)
MODE_W4A8_NV_E5M2 = "W4A8_NV_E5M2"  # 16x NVFP4 W (UE4M3, k=16) x MXFP8-E5M2 A (UE8M0)
MODE_W4A6_MX_E2M3 = "W4A6_MX_E2M3"  # 16x MXFP4 W (UE8M0) x MXFP6-E2M3 A (UE8M0)
MODE_W4A6_MX_E3M2 = "W4A6_MX_E3M2"  # 16x MXFP4 W (UE8M0) x MXFP6-E3M2 A (UE8M0)
MODE_W4A6_NV_E2M3 = "W4A6_NV_E2M3"  # 16x NVFP4 W (UE4M3, k=16) x MXFP6-E2M3 A (UE8M0)
MODE_W4A6_NV_E3M2 = "W4A6_NV_E3M2"  # 16x NVFP4 W (UE4M3, k=16) x MXFP6-E3M2 A (UE8M0)

ALL_MODES = (
    MODE_MXFP4,
    MODE_NVFP4,
    MODE_MXFP6_E2M3,
    MODE_MXFP6_E3M2,
    MODE_MXFP8_E4M3,
    MODE_MXFP8_E5M2,
    MODE_W4A8_MX_E4M3,
    MODE_W4A8_MX_E5M2,
    MODE_W4A8_NV_E4M3,
    MODE_W4A8_NV_E5M2,
    MODE_W4A6_MX_E2M3,
    MODE_W4A6_MX_E3M2,
    MODE_W4A6_NV_E2M3,
    MODE_W4A6_NV_E3M2,
)

INTEGER_DOMAIN_MODES = frozenset({
    MODE_MXFP4,
    MODE_NVFP4,
    MODE_MXFP6_E2M3,
    MODE_MXFP6_E3M2,
    MODE_W4A6_MX_E2M3,
    MODE_W4A6_MX_E3M2,
    MODE_W4A6_NV_E2M3,
    MODE_W4A6_NV_E3M2,
})

FP_DOMAIN_MODES = frozenset({
    MODE_MXFP8_E4M3,
    MODE_MXFP8_E5M2,
    MODE_W4A8_MX_E4M3,
    MODE_W4A8_MX_E5M2,
    MODE_W4A8_NV_E4M3,
    MODE_W4A8_NV_E5M2,
})


# =============================================================================
# Bitwidth & Pure 2's-Complement RTL Primitives
# =============================================================================

FP32_QNAN_BITS = 0x7FC00000
FP32_PINF_BITS = 0x7F800000
FP32_NINF_BITS = 0xFF800000
FP32_PZERO_BITS = 0x00000000
FP32_NZERO_BITS = 0x80000000

BLK_IN_WIDTH = 50  # Covers lossless 50b NVFP4, 45b W4A8-NV, 41b MXFP8, 23b MXFP6, 14b MXFP4


def assert_signed(val: int, bits: int, name: str = "wire") -> None:
    lo = -(1 << (bits - 1))
    hi = (1 << (bits - 1)) - 1
    if not (lo <= val <= hi):
        raise ValueError(f"{name}={val} overflows {bits}-bit signed [{lo}, {hi}]")


def assert_unsigned(val: int, bits: int, name: str = "wire") -> None:
    hi = (1 << bits) - 1
    if not (0 <= val <= hi):
        raise ValueError(f"{name}={val} overflows {bits}-bit unsigned [0, {hi}]")


def sra_floor_with_sticky(val: int, shift: int, width: int) -> Tuple[int, int]:
    """
    Exact hardware 2's-complement arithmetic right shift (Verilog `>>>`):
      val == (q << shift) + rem,  0 <= rem < 2^shift,  sticky == (rem != 0).
    ZERO abs() CPA, ZERO negation CPA!
    When shift >= width: q = -1 if val < 0 else 0, sticky = int(val != 0).
    """
    if shift <= 0:
        return val, 0
    if shift >= width:
        if val == 0:
            return 0, 0
        return (-1 if val < 0 else 0), 1
    q = val >> shift
    mask = (1 << shift) - 1
    st = 1 if (val & mask) != 0 else 0
    return q, st


def lsd_twos_comp(val: int, width: int = BLK_IN_WIDTH) -> int:
    """
    Zero-CPA 2's-complement Leading-Sign Detector (LSD):
      diff[width-2:0] = val[width-1:1] ^ val[width-2:0]
      p = bit_length(diff) in [0 .. width-1]
    Theorem: For any non-zero `width`-bit signed integer `val`,
      `val << (width - 1 - p)` fits in `width`-bit signed with NO overflow,
      sign bit at `width-1`, and magnitude in [2^(width-2), 2^(width-1)]!
    Hardware cost: (width-1) 2-input XOR gates + priority encoder (~70 GE, 0 CPA).
    """
    assert_signed(val, width, "lsd_in")
    if val == 0:
        return 0
    u = val & ((1 << width) - 1)
    diff = ((u >> 1) ^ u) & ((1 << (width - 1)) - 1)
    return diff.bit_length()


def fp32_bits_to_float(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<I", bits & 0xFFFFFFFF))[0]


def float_to_fp32_bits(val: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(val)))[0]


def is_fp32_nan(bits: int) -> bool:
    return ((bits >> 23) & 0xFF) == 0xFF and (bits & 0x7FFFFF) != 0


def is_fp32_inf(bits: int) -> bool:
    return ((bits >> 23) & 0xFF) == 0xFF and (bits & 0x7FFFFF) == 0


def encode_fp32_rne(sign: int, mag: int, exp_lsb: int, sticky: int) -> int:
    """
    Convert an exact positive magnitude representing (mag + eps) * 2^exp_lsb
    (where eps == 0 if sticky == 0 else 0 < eps < 1) with sign bit `sign`
    into an IEEE-754 binary32 uint32 using exact Round-to-Nearest-Even (RNE).
    (Runs ONLY ONCE per dot product inside ICG-gated Stage-3 Normalizer/RNE.)
    """
    sign &= 1
    if mag == 0:
        if sticky == 0:
            return (sign << 31)
        # 0 < value < 2^exp_lsb
        if exp_lsb > -149:
            return (sign << 31) | 1
        return (sign << 31)

    lead = mag.bit_length() - 1
    exp_unbiased = exp_lsb + lead

    if exp_unbiased > 127:
        return (sign << 31) | FP32_PINF_BITS

    if exp_unbiased >= -126:
        rshift = lead - 23
        if rshift <= 0:
            sig24 = mag << (-rshift)
            guard = 0
            rem_sticky = sticky
        else:
            sig24 = mag >> rshift
            guard = (mag >> (rshift - 1)) & 1
            low_mask = (1 << (rshift - 1)) - 1
            rem_sticky = 1 if ((mag & low_mask) != 0 or sticky != 0) else 0

        round_up = 1 if (guard == 1 and (rem_sticky == 1 or (sig24 & 1) == 1)) else 0
        sig24 += round_up
        exp_out = exp_unbiased
        if sig24 == (1 << 24):
            sig24 >>= 1
            exp_out += 1
        if exp_out > 127:
            return (sign << 31) | FP32_PINF_BITS
        biased_exp = exp_out + 127
        mant = sig24 & 0x7FFFFF
        return (sign << 31) | (biased_exp << 23) | mant
    else:
        rshift = -149 - exp_lsb
        if rshift <= 0:
            sig = mag << (-rshift)
            guard = 0
            rem_sticky = sticky
        elif rshift > lead + 2:
            return (sign << 31)
        else:
            sig = mag >> rshift
            guard = (mag >> (rshift - 1)) & 1
            low_mask = (1 << (rshift - 1)) - 1
            rem_sticky = 1 if ((mag & low_mask) != 0 or sticky != 0) else 0

        round_up = 1 if (guard == 1 and (rem_sticky == 1 or (sig & 1) == 1)) else 0
        sig += round_up
        if sig == 0:
            return (sign << 31)
        if sig >= (1 << 23):
            return (sign << 31) | (1 << 23) | (sig & 0x7FFFFF)
        return (sign << 31) | sig


def fraction_to_fp32_bits(val: Fraction) -> int:
    """Convert an exact Python Fraction to nearest IEEE-754 FP32 uint32 (RNE)."""
    if val == 0:
        return FP32_PZERO_BITS
    sign = 1 if val < 0 else 0
    aval = -val if sign else val
    num = aval.numerator
    den = aval.denominator
    if den & (den - 1) == 0:
        exp_lsb = -(den.bit_length() - 1)
        return encode_fp32_rne(sign, num, exp_lsb, 0)
    lead_est = num.bit_length() - den.bit_length()
    shift = max(0, 60 - lead_est)
    scaled_num = num << shift
    q, r = divmod(scaled_num, den)
    return encode_fp32_rne(sign, q, -shift, 1 if r != 0 else 0)


# =============================================================================
# OCP MX v1.0 & NVIDIA NVFP4 Element + Scale Decoders
# =============================================================================

def decode_e2m1(code: int) -> Tuple[int, int, int]:
    """FP4 E2M1 [s:1][e:2][m:1], bias=1. Value = (-1)^s * (sig << sh) * 2^-1."""
    code &= 0xF
    s = (code >> 3) & 1
    e = (code >> 1) & 0x3
    m = code & 0x1
    if e == 0:
        return s, m, 0
    return s, 2 + m, e - 1


def e2m1_to_fraction(code: int) -> Fraction:
    s, sig, sh = decode_e2m1(code)
    v = Fraction(sig << sh, 2)
    return -v if s else v


def decode_e2m3(code: int) -> Tuple[int, int, int]:
    """FP6 E2M3 [s:1][e:2][m:3], bias=1. Value = (-1)^s * (sig << sh) * 2^-3."""
    code &= 0x3F
    s = (code >> 5) & 1
    e = (code >> 3) & 0x3
    m = code & 0x7
    if e == 0:
        return s, m, 0
    return s, 8 + m, e - 1


def e2m3_to_fraction(code: int) -> Fraction:
    s, sig, sh = decode_e2m3(code)
    v = Fraction(sig << sh, 8)
    return -v if s else v


def decode_e3m2(code: int) -> Tuple[int, int, int]:
    """FP6 E3M2 [s:1][e:3][m:2], bias=3. Value = (-1)^s * (sig << sh) * 2^-4."""
    code &= 0x3F
    s = (code >> 5) & 1
    e = (code >> 2) & 0x7
    m = code & 0x3
    if e == 0:
        return s, m, 0
    return s, 4 + m, e - 1


def e3m2_to_fraction(code: int) -> Fraction:
    s, sig, sh = decode_e3m2(code)
    v = Fraction(sig << sh, 16)
    return -v if s else v


def decode_e4m3(code: int) -> Tuple[int, int, int, bool]:
    """OCP FP8 E4M3 [s:1][e:4][m:3], bias=7. No Inf; e=15,m=7 is NaN."""
    code &= 0xFF
    s = (code >> 7) & 1
    e = (code >> 3) & 0xF
    m = code & 0x7
    if e == 15 and m == 7:
        return s, 0, 0, True
    if e == 0:
        return s, m, 0, False
    return s, 8 + m, e - 1, False


def e4m3_to_fraction(code: int) -> Optional[Fraction]:
    s, sig, sh, is_nan = decode_e4m3(code)
    if is_nan:
        return None
    v = Fraction(sig << sh, 1 << 9)
    return -v if s else v


def decode_e5m2(code: int) -> Tuple[int, int, int, bool, bool]:
    """IEEE/OCP FP8 E5M2 [s:1][e:5][m:2], bias=15. e=31,m=0 Inf; m!=0 NaN."""
    code &= 0xFF
    s = (code >> 7) & 1
    e = (code >> 2) & 0x1F
    m = code & 0x3
    if e == 31:
        if m == 0:
            return s, 0, 0, True, False
        return s, 0, 0, False, True
    if e == 0:
        return s, m, 0, False, False
    return s, 4 + m, e - 1, False, False


def e5m2_to_fraction(code: int) -> Tuple[Optional[Fraction], bool, int]:
    s, sig, sh, is_inf, is_nan = decode_e5m2(code)
    if is_nan:
        return None, False, s
    if is_inf:
        return None, True, s
    v = Fraction(sig << sh, 1 << 16)
    return (-v if s else v), False, s


def decode_ue8m0(code: int) -> Tuple[int, bool]:
    """OCP UE8M0 scale: 0xFF is NaN, else 2^(code - 127)."""
    code &= 0xFF
    if code == 0xFF:
        return 0, True
    return code - 127, False


def ue8m0_to_fraction(code: int) -> Optional[Fraction]:
    exp, is_nan = decode_ue8m0(code)
    if is_nan:
        return None
    if exp >= 0:
        return Fraction(1 << exp, 1)
    return Fraction(1, 1 << (-exp))


def decode_ue4m3(code: int) -> Tuple[int, int, bool]:
    """NVIDIA Blackwell NVFP4 UE4M3 scale (bit 7 padding); 0x7F is NaN."""
    code &= 0x7F
    if code == 0x7F:
        return 0, 0, True
    e = (code >> 3) & 0xF
    m = code & 0x7
    if e == 0:
        return m, 1, False
    return 8 + m, e, False


def ue4m3_to_fraction(code: int) -> Optional[Fraction]:
    sig, eff_exp, is_nan = decode_ue4m3(code)
    if is_nan:
        return None
    exp = eff_exp - 10
    if exp >= 0:
        return Fraction(sig << exp, 1)
    return Fraction(sig, 1 << (-exp))


# =============================================================================
# Hardware Telemetry & Stage-1 / Stage-2 Datapath Modules
# =============================================================================

@dataclass
class DPE32Telemetry:
    total_cycles: int = 0
    integer_domain_cycles: int = 0
    fp_domain_cycles: int = 0
    fp8_aligner_gated_cycles: int = 0
    # Honest separation: Stage-1 zero-CPA LSD runs every non-zero cycle;
    # Stage-3 heavy FP32 Normalizer (40b sign-mag CPA + 40b LZC + 40b left
    # barrel shifter + 24b RNE) is ICG-gated OFF during all K-loop cycles.
    stage1_lsd_cycles: int = 0
    stage3_norm_rne_active_cycles: int = 0
    stage3_norm_rne_icg_gated_cycles: int = 0
    total_lanes_processed: int = 0
    zero_isolated_lanes: int = 0
    active_atoms_sum: int = 0
    total_atoms_capacity: int = 0
    reanchor_up_events: int = 0
    exact_zero_release_events: int = 0
    headroom_1b_shift_events: int = 0
    ch0_cycles: int = 0
    ch1_cycles: int = 0


def dual_16x10_split_slice_csa(
    is_fp4_dual_mode: bool,
    inputs: Sequence[int],
) -> Tuple[int, int, int]:
    """
    Exact RTL model of Stage-1 Zero-Redundancy Dual 16x10b Signed CSA Trees.
      - FP4 dual mode: 32 x 9b signed -> Tree_A (13b) & Tree_B (13b) -> sum (14b)
      - FP6/W4A6 split-slice: 16 x 19b signed split at bit 9:
          Tree_A sums 16 x {1'b0, x[8:0]} (10b signed) -> sum_a (14b signed >=0)
          Tree_B sums 16 x x[18:9]        (10b signed) -> sum_b (14b signed)
          Splice: total[8:0] = sum_a[8:0]; total[22:9] = sum_b + sum_a[13:9]
    """
    if is_fp4_dual_mode:
        if len(inputs) != 32:
            raise ValueError("FP4 dual mode requires 32 inputs")
        tree_a_in = []
        tree_b_in = []
        for idx, v in enumerate(inputs):
            assert_signed(v, 9, f"fp4_prod[{idx}]")
            assert_signed(v, 10, f"tree_in[{idx}]")
            if idx < 16:
                tree_a_in.append(v)
            else:
                tree_b_in.append(v)
        sum_a = sum(tree_a_in)
        sum_b = sum(tree_b_in)
        assert_signed(sum_a, 13, "tree_a_fp4_sum")
        assert_signed(sum_b, 13, "tree_b_fp4_sum")
        total = sum_a + sum_b
        assert_signed(total, 14, "mxfp4_total_sum")
        return sum_a, sum_b, total
    else:
        if len(inputs) != 16:
            raise ValueError("Split-slice mode requires 16 inputs")
        tree_a_in = []
        tree_b_in = []
        mask19 = (1 << 19) - 1
        for idx, x in enumerate(inputs):
            assert_signed(x, 19, f"split_prod[{idx}]")
            x_u19 = x & mask19
            lo_10s = x_u19 & 0x1FF
            hi_u10 = (x_u19 >> 9) & 0x3FF
            hi_10s = hi_u10 - 1024 if (hi_u10 & 0x200) else hi_u10
            assert_signed(lo_10s, 10, f"lo_10s[{idx}]")
            assert_signed(hi_10s, 10, f"hi_10s[{idx}]")
            tree_a_in.append(lo_10s)
            tree_b_in.append(hi_10s)
        sum_a = sum(tree_a_in)
        sum_b = sum(tree_b_in)
        assert_signed(sum_a, 14, "tree_a_lo_sum")
        assert_signed(sum_b, 14, "tree_b_hi_sum")
        assert sum_a >= 0
        low_9 = sum_a & 0x1FF
        carry_5 = sum_a >> 9
        assert_unsigned(carry_5, 5, "splice_carry")
        upper_14 = sum_b + carry_5
        assert_signed(upper_14, 14, "splice_upper_14")
        total = (upper_14 << 9) | low_9
        assert_signed(total, 23, "split_total_23")
        return sum_a, sum_b, total


def nvfp4_zero_lzc_combiner(
    v0: int, e0: int, v1: int, e1: int
) -> Tuple[int, int]:
    """
    Zero-LZC, 100% lossless NVFP4 2-subblock combiner.
    Inputs:
      v0, v1 : 21-bit signed scaled sub-block sums ([-518400, +518400])
      e0, e1 : 6-bit signed exponents ([-20, +8]) => |e0 - e1| <= 28 (5-bit!)
    Hardware:
      - 5-bit exponent comparator/subtractor: d = e_hi - e_lo in [0..28]
      - 1x 21b->49b left shifter: v_lo_sh = v_lo << (28 - d)
      - v_hi wired at bits [48:28] (0 gates); low bits [27:0] = v_lo_sh[27:0]
      - 1x 22-bit adder: comb[49:28] = sign_ext_22(v_hi) + sign_ext_22(v_lo_sh[48:28])
    Returns: (comb_50s, exp_lsb = e_hi - 28). Zero sticky, zero LZC, zero abs()!
    """
    assert_signed(v0, 21, "nv_v0")
    assert_signed(v1, 21, "nv_v1")
    if e0 >= e1:
        v_hi, e_hi, v_lo, e_lo = v0, e0, v1, e1
    else:
        v_hi, e_hi, v_lo, e_lo = v1, e1, v0, e0

    d = e_hi - e_lo
    assert 0 <= d <= 28, f"NVFP4 sub-block exp diff out of range: {d}"
    sh_lo = 28 - d
    v_lo_sh = v_lo << sh_lo
    assert_signed(v_lo_sh, 49, "nv_vlo_sh_49s")

    # Exact RTL decomposition: low 28 bits pass straight through (0 adder gates),
    # upper 22 bits use a single 22-bit signed adder.
    v_lo_u49 = v_lo_sh & ((1 << 49) - 1)
    low_28 = v_lo_u49 & ((1 << 28) - 1)
    hi_u21 = (v_lo_u49 >> 28) & ((1 << 21) - 1)
    hi_s21 = hi_u21 - (1 << 21) if (hi_u21 & (1 << 20)) else hi_u21
    upper_22 = v_hi + hi_s21
    assert_signed(upper_22, 22, "nv_comb_upper_22s")

    comb_50s = (upper_22 << 28) | low_28
    assert_signed(comb_50s, 50, "nv_comb_50s")
    return comb_50s, e_hi - 28


def exact_shift_add_mul4(val_signed: int, sig_4b: int, val_bits: int = 41) -> int:
    """
    Exact lightweight Wx4 shift-add scaler (~340 GE for W=41) multiplying a
    signed sum by a 4-bit unsigned UE4M3 weight scale significand.
    """
    assert_signed(val_signed, val_bits, "shift_add_in")
    assert_unsigned(sig_4b, 4, "ue4m3_sig_4b")
    p0 = val_signed if (sig_4b & 1) else 0
    p1 = (val_signed << 1) if (sig_4b & 2) else 0
    p2 = (val_signed << 2) if (sig_4b & 4) else 0
    p3 = (val_signed << 3) if (sig_4b & 8) else 0
    out = p0 + p1 + p2 + p3
    assert_signed(out, val_bits + 4, "shift_add_out")
    return out


# =============================================================================
# Stage-3: Deterministic 2-Cycle Interleaved DGDN-ACC (Pure 2's-Complement)
# =============================================================================

@dataclass
class DGDNStage1Pipe:
    """Pipeline register between Feedforward Stage-1 (LSD) and Feedback Stage-2 (ACC)."""
    blk_norm: int = 0       # (frac_bits + 2)-bit signed, sQ1.F fixed-point (RTO jammed!)
    e_in: int = 0           # 10-bit signed exponent of bit F
    is_zero: bool = True
    is_nan: bool = False
    is_inf: bool = False
    inf_sign: int = 0
    ch_sel: int = 0


class DGDNAccumulatorBank:
    """
    Single channel state bank (C0 or C1) of DGDN-ACC.

    Registers per channel (NO Sticky_1b register needed under Round-to-Odd!):
      - acc_val   : W_acc-bit signed 2's-complement (W_acc = frac_bits + headroom + 1;
                    default 30 + 9 + 1 = 40b).
                    Bit 0 carries von Neumann Round-to-Odd (LSB jamming), eliminating
                    single-step and terminal double rounding into FP32 RNE under bounded
                    cancellation (<= F - 25 bits) and bounding sub-LSB drift to [-1, +1] LSB.
      - e_anchor  : 10-bit signed [-512, +511]
      - acc_valid : 1-bit initialized flag (0 == +0.0)
      - exception : is_nan, is_inf, inf_sign
    """

    def __init__(self, frac_bits: int = 30, headroom_bits: int = 9) -> None:
        self.frac_bits = frac_bits
        self.headroom_bits = headroom_bits
        self.w_acc = frac_bits + headroom_bits + 1
        self.half_range = 1 << (frac_bits + headroom_bits - 1)
        self.reset()

    def reset(self) -> None:
        self.acc_val: int = 0
        self.e_anchor: int = 0
        self.acc_valid: bool = False
        self.is_nan: bool = False
        self.is_inf: bool = False
        self.inf_sign: int = 0


class DGDNInterleavedCore:
    """
    Hardware-exact 2-cycle interleaved DGDN-ACC engine with 2 channel banks
    (C0, C1) sharing:
      - Feedforward Stage-1: 1x Zero-CPA LSD + 1x 50b left-aligner (to sQ1.F) + 1 OR gate RTO
      - Feedback Stage-2:    1x 10b exp sub + 1x SINGLE shared 40b `>>>` shifter
                             + 1x 40b adder + 1 OR gate von Neumann Round-to-Odd (`| s_out`)
                             + 1x 1-bit XOR headroom check (`sum[39]^sum[38]`) with RTO
      - Finalize Stage-3:    1x ICG-gated FP32 Normalizer & RNE Unit
                             (standard -acc -> 40b LZC -> 40b LShift -> 24b RNE)
    """

    def __init__(
        self,
        frac_bits: int = 30,
        headroom_bits: int = 9,
        telemetry: Optional[DPE32Telemetry] = None,
    ) -> None:
        self.frac_bits = frac_bits
        self.headroom_bits = headroom_bits
        self.w_acc = frac_bits + headroom_bits + 1
        self.w_blk_norm = frac_bits + 2  # sQ1.F signed: bit (F+1)=sign, bit F=2^0
        self.banks = [
            DGDNAccumulatorBank(frac_bits=frac_bits, headroom_bits=headroom_bits),
            DGDNAccumulatorBank(frac_bits=frac_bits, headroom_bits=headroom_bits),
        ]
        self.telemetry = telemetry

    def reset(self, ch_sel: Optional[int] = None) -> None:
        if ch_sel is None:
            self.banks[0].reset()
            self.banks[1].reset()
        else:
            self.banks[ch_sel & 1].reset()

    def _stage1_lsd_align(
        self,
        blk_val: int,
        blk_exp: int,
        blk_is_nan: bool,
        blk_is_inf: bool,
        blk_inf_sign: int,
        ch_sel: int,
    ) -> DGDNStage1Pipe:
        """
        Feedforward Stage-1 (zero feedback dependency, zero CPA):
        Aligns incoming 50-bit signed `blk_val` into canonical sQ1.F signed
        using Zero-CPA Leading-Sign Detector (LSD: x[49:1] ^ x[48:0]).
        Never amplifies submerged Stage-2 residuals: blk_val == 0 -> is_zero=True.
        Applies 1-OR-gate von Neumann Round-to-Odd (`blk_norm |= s_drop`) when
        exact 50-bit value drops low bits below sQ1.F.
        """
        if blk_is_nan or blk_is_inf:
            return DGDNStage1Pipe(
                is_zero=True,
                is_nan=blk_is_nan,
                is_inf=blk_is_inf,
                inf_sign=blk_inf_sign & 1,
                ch_sel=ch_sel & 1,
            )
        if blk_val == 0:
            return DGDNStage1Pipe(is_zero=True, ch_sel=ch_sel & 1)

        assert_signed(blk_val, BLK_IN_WIDTH, "dgdn_s1_blk_val")

        if self.telemetry is not None:
            self.telemetry.stage1_lsd_cycles += 1

        # Zero-CPA LSD: p in [0 .. 49]
        p = lsd_twos_comp(blk_val, BLK_IN_WIDTH)
        lshift = (BLK_IN_WIDTH - 1) - p  # in [0 .. 49]
        val_aligned_50 = blk_val << lshift
        assert_signed(val_aligned_50, BLK_IN_WIDTH, "dgdn_s1_val_aligned_50")

        # Extract top (F + 2) bits from 50-bit aligned value with von Neumann Round-to-Odd:
        #   If s_drop == 1, true value lies strictly in (blk_norm, blk_norm + 1);
        #   `blk_norm | 1` is the unique odd integer in {blk_norm, blk_norm + 1} (sign-preserving!).
        drop_bits = (BLK_IN_WIDTH - 2) - self.frac_bits  # 48 - F (== 18 for F=30)
        if drop_bits >= 0:
            blk_norm, s_drop = sra_floor_with_sticky(val_aligned_50, drop_bits, BLK_IN_WIDTH)
            blk_norm |= s_drop
        else:
            blk_norm = val_aligned_50 << (-drop_bits)

        assert_signed(blk_norm, self.w_blk_norm, "dgdn_s1_blk_norm")
        # Weight of bit F of blk_norm is 2^(blk_exp + p - 1)
        e_in = blk_exp + p - 1
        assert_signed(e_in, 10, "dgdn_s1_e_in")

        return DGDNStage1Pipe(
            blk_norm=blk_norm,
            e_in=e_in,
            is_zero=False,
            ch_sel=ch_sel & 1,
        )

    def _stage2_accumulate(self, pipe: DGDNStage1Pipe) -> None:
        """
        Feedback Stage-2 (2-cycle interleaved per channel C0/C1):
        Uses ONE single shared 40-bit 2's-complement `>>>` right-shifter,
        ONE 40-bit adder, 1 OR gate von Neumann Round-to-Odd (`sum_val |= s_out`),
        and ONE 1-bit XOR headroom check (NO while loop, NO abs() CPA, NO LZC,
        NO Sticky_1b register, NO infinite-cycle sub-LSB negative drift!).
        """
        if self.telemetry is not None:
            self.telemetry.stage3_norm_rne_icg_gated_cycles += 1
            if pipe.ch_sel == 0:
                self.telemetry.ch0_cycles += 1
            else:
                self.telemetry.ch1_cycles += 1

        bank = self.banks[pipe.ch_sel]

        # Sticky IEEE-754 exception FSM
        if pipe.is_nan or bank.is_nan:
            bank.is_nan = True
            return
        if pipe.is_inf:
            if bank.is_inf and (bank.inf_sign != pipe.inf_sign):
                bank.is_nan = True
            else:
                bank.is_inf = True
                bank.inf_sign = pipe.inf_sign
            return
        if bank.is_inf:
            return

        if pipe.is_zero:
            return

        # First non-zero block initializes anchor directly (0 shift!)
        if not bank.acc_valid:
            bank.e_anchor = pipe.e_in
            bank.acc_val = pipe.blk_norm
            bank.acc_valid = True
            assert_signed(bank.acc_val, self.w_acc, "acc_init_reg")
            return

        # Single shared 40-bit 2's-complement arithmetic right shifter (>>>):
        # Always shift ONLY the smaller-exponent operand!
        if pipe.e_in > bank.e_anchor:
            delta = pipe.e_in - bank.e_anchor
            if self.telemetry is not None:
                self.telemetry.reanchor_up_events += 1
            shifted_op, s_out = sra_floor_with_sticky(bank.acc_val, delta, self.w_acc)
            unshifted_op = pipe.blk_norm
            e_next = pipe.e_in
        else:
            delta = bank.e_anchor - pipe.e_in
            shifted_op, s_out = sra_floor_with_sticky(pipe.blk_norm, delta, self.w_blk_norm)
            unshifted_op = bank.acc_val
            e_next = bank.e_anchor

        # Single 40-bit non-redundant 2's-complement adder + 1-OR-gate von Neumann Round-to-Odd:
        # Proof: when s_out == 1, exact sum lies in (s_floor, s_floor + 1), so `s_floor | 1`
        # is the unique odd integer in that open interval (exact sign preservation & zero
        # runaway sub-LSB drift!).
        sum_val = (unshifted_op + shifted_op) | s_out
        assert_signed(sum_val, self.w_acc, "acc_sum_40s")

        # Single 1-bit XOR headroom check (sum[W-1] ^ sum[W-2]):
        # Guaranteed to restore signed (W-1)-bit range in 1 single step (NO while loop!)
        sign_bit = (sum_val >> (self.w_acc - 1)) & 1
        top_mag_bit = (sum_val >> (self.w_acc - 2)) & 1
        if sign_bit ^ top_mag_bit:
            sum_val, s_ovf = sra_floor_with_sticky(sum_val, 1, self.w_acc)
            sum_val |= s_ovf
            e_next += 1
            assert_signed(e_next, 10, "e_anchor_headroom")
            if self.telemetry is not None:
                self.telemetry.headroom_1b_shift_events += 1

        # Exact-zero release (zero-gate NOR check): cleanly releases anchor on exact cancel
        if sum_val == 0:
            bank.acc_val = 0
            bank.acc_valid = False
            if self.telemetry is not None:
                self.telemetry.exact_zero_release_events += 1
            return

        assert_signed(sum_val, self.w_acc - 1, "acc_post_headroom")
        bank.acc_val = sum_val
        bank.e_anchor = e_next

    def accumulate_block(
        self,
        blk_val: int,
        blk_exp: int,
        blk_is_nan: bool = False,
        blk_is_inf: bool = False,
        blk_inf_sign: int = 0,
        ch_sel: int = 0,
    ) -> None:
        pipe = self._stage1_lsd_align(
            blk_val, blk_exp, blk_is_nan, blk_is_inf, blk_inf_sign, ch_sel
        )
        self._stage2_accumulate(pipe)

    def finalize_fp32_bits(self, ch_sel: int = 0) -> int:
        """
        Stage-3 Post-Accumulation FP32 Normalizer & RNE Unit:
        Clock-gated OFF via single glitch-free `icg_cell.sv` during all K-loop
        cycles; woken ONLY ONCE at end of K-loop.

        Because acc_val carries von Neumann Round-to-Odd at bit 0 (F = 30 >= 25),
        standard sign-magnitude conversion (`acc_val < 0 ? -acc_val : acc_val`) followed
        by IEEE-754 RNE eliminates terminal double rounding whenever cumulative net
        cancellation stays <= F - 25 = 5 bits (0 Sticky_1b flip-flop needed!).
        """
        if self.telemetry is not None:
            self.telemetry.stage3_norm_rne_active_cycles += 1

        bank = self.banks[ch_sel & 1]
        if bank.is_nan:
            return FP32_QNAN_BITS
        if bank.is_inf:
            return FP32_NINF_BITS if bank.inf_sign else FP32_PINF_BITS
        if not bank.acc_valid or bank.acc_val == 0:
            return FP32_PZERO_BITS

        sign = 1 if bank.acc_val < 0 else 0
        mag = -bank.acc_val if sign else bank.acc_val
        exp_lsb = bank.e_anchor - self.frac_bits
        return encode_fp32_rne(sign, mag, exp_lsb, sticky=0)


# =============================================================================
# Complete UniMX-TC DPE-32 Engine (2-Cycle Interleaved C0 / C1)
# =============================================================================

class UniMXDPE32:
    """
    Cycle-accurate, bit-accurate RTL-faithful model of UniMX-TC DPE-32.

    2-Cycle Interleaved Channel Schedule Contract (`ch_sel` in {0, 1}):
      - Even cycles (`ch_sel=0`): accumulate output channel C0
      - Odd  cycles (`ch_sel=1`): accumulate output channel C1
      - Full-block modes (MXFP4/NVFP4, 32 MACs/cyc): 1 complete k=32 block (or
        2x k=16 NVFP4 sub-blocks) per channel turn.
      - Half-block modes (MXFP6/MXFP8/W4A8/W4A6, 16 MACs/cyc): 1 half-block
        (16 lanes) per channel turn; 2 turns complete 1 k=32 block per channel.
    """

    def __init__(self, frac_bits: int = 30, headroom_bits: int = 9) -> None:
        self.telemetry = DPE32Telemetry()
        self.dgdn = DGDNInterleavedCore(
            frac_bits=frac_bits,
            headroom_bits=headroom_bits,
            telemetry=self.telemetry,
        )

    @property
    def acc(self) -> DGDNAccumulatorBank:
        """Convenience alias for channel 0 bank."""
        return self.dgdn.banks[0]

    def reset(self, ch_sel: Optional[int] = None) -> None:
        self.dgdn.reset(ch_sel)

    def reset_telemetry(self) -> None:
        self.telemetry = DPE32Telemetry()
        self.dgdn.telemetry = self.telemetry

    # -------------------------------------------------------------------------
    # Stage-1 Integer-Domain Datapath (MXFP4, NVFP4, MXFP6, W4A6)
    # -------------------------------------------------------------------------
    def _step_mxfp4(
        self, w: Sequence[int], a: Sequence[int], sw: int, sa: int, ch_sel: int
    ) -> None:
        if len(w) != 32 or len(a) != 32:
            raise ValueError("MXFP4 requires 32 weights and 32 activations per cycle")
        ew, w_nan = decode_ue8m0(sw)
        ea, a_nan = decode_ue8m0(sa)
        self.telemetry.integer_domain_cycles += 1
        self.telemetry.fp8_aligner_gated_cycles += 1
        self.telemetry.total_lanes_processed += 32
        self.telemetry.total_atoms_capacity += 256
        if w_nan or a_nan:
            self.dgdn.accumulate_block(0, 0, blk_is_nan=True, ch_sel=ch_sel)
            return

        prods: List[int] = []
        active_atoms = 0
        for i in range(32):
            sw_i, sig_w, sh_w = decode_e2m1(w[i])
            sa_i, sig_a, sh_a = decode_e2m1(a[i])
            if sig_w == 0 or sig_a == 0:
                self.telemetry.zero_isolated_lanes += 1
                prods.append(0)
            else:
                active_atoms += 4
                p_mag = (sig_w * sig_a) << (sh_w + sh_a)
                assert_unsigned(p_mag, 8, "e2m1_pmag")
                prods.append(-p_mag if (sw_i ^ sa_i) else p_mag)
        self.telemetry.active_atoms_sum += active_atoms

        _, _, total_14s = dual_16x10_split_slice_csa(True, prods)
        blk_exp = ew + ea - 2
        self.dgdn.accumulate_block(total_14s, blk_exp, ch_sel=ch_sel)

    def _step_nvfp4(
        self,
        w: Sequence[int],
        a: Sequence[int],
        sw0: int,
        sa0: int,
        sw1: int,
        sa1: int,
        ch_sel: int,
    ) -> None:
        if len(w) != 32 or len(a) != 32:
            raise ValueError("NVFP4 requires 32 weights and 32 activations (2x k=16)")
        sig_sw0, e_sw0, nan_sw0 = decode_ue4m3(sw0)
        sig_sa0, e_sa0, nan_sa0 = decode_ue4m3(sa0)
        sig_sw1, e_sw1, nan_sw1 = decode_ue4m3(sw1)
        sig_sa1, e_sa1, nan_sa1 = decode_ue4m3(sa1)

        self.telemetry.integer_domain_cycles += 1
        self.telemetry.fp8_aligner_gated_cycles += 1
        self.telemetry.total_lanes_processed += 32
        self.telemetry.total_atoms_capacity += 256

        if nan_sw0 or nan_sa0 or nan_sw1 or nan_sa1:
            self.dgdn.accumulate_block(0, 0, blk_is_nan=True, ch_sel=ch_sel)
            return

        prods: List[int] = []
        active_atoms = 0
        for i in range(32):
            sw_i, sig_w, sh_w = decode_e2m1(w[i])
            sa_i, sig_a, sh_a = decode_e2m1(a[i])
            if sig_w == 0 or sig_a == 0:
                self.telemetry.zero_isolated_lanes += 1
                prods.append(0)
            else:
                active_atoms += 4
                p_mag = (sig_w * sig_a) << (sh_w + sh_a)
                prods.append(-p_mag if (sw_i ^ sa_i) else p_mag)
        self.telemetry.active_atoms_sum += active_atoms

        # Stage-1 Dual 16x10b CSA -> P0, P1 (13b signed)
        p0, p1, _ = dual_16x10_split_slice_csa(True, prods)

        # 2x local 4x4 scale mantissa mul (8b) + 2x local 13x8 scale mul (21b signed)
        sf_m0 = sig_sw0 * sig_sa0
        sf_m1 = sig_sw1 * sig_sa1
        assert_unsigned(sf_m0, 8, "nv_sf_m0")
        assert_unsigned(sf_m1, 8, "nv_sf_m1")

        v0 = p0 * sf_m0
        v1 = p1 * sf_m1
        e0 = e_sw0 + e_sa0 - 22
        e1 = e_sw1 + e_sa1 - 22

        # Zero-LZC, 100% lossless 50-bit combiner (5b exp diff + 21b->49b shift + 22b add)
        comb_50s, exp_lsb = nvfp4_zero_lzc_combiner(v0, e0, v1, e1)
        self.dgdn.accumulate_block(comb_50s, exp_lsb, ch_sel=ch_sel)

    def _step_mxfp6(
        self,
        w: Sequence[int],
        a: Sequence[int],
        sw: int,
        sa: int,
        is_e3m2: bool,
        ch_sel: int,
    ) -> None:
        if len(w) != 16 or len(a) != 16:
            raise ValueError("MXFP6 processes 16 lanes/cycle (half-block)")
        ew, w_nan = decode_ue8m0(sw)
        ea, a_nan = decode_ue8m0(sa)
        self.telemetry.integer_domain_cycles += 1
        self.telemetry.fp8_aligner_gated_cycles += 1
        self.telemetry.total_lanes_processed += 16
        self.telemetry.total_atoms_capacity += 256
        if w_nan or a_nan:
            self.dgdn.accumulate_block(0, 0, blk_is_nan=True, ch_sel=ch_sel)
            return

        dec = decode_e3m2 if is_e3m2 else decode_e2m3
        atoms_per_lane = 9 if is_e3m2 else 16
        prod_bits = 19 if is_e3m2 else 13
        base_exp = -8 if is_e3m2 else -6

        prods: List[int] = []
        active_atoms = 0
        for i in range(16):
            sw_i, sig_w, sh_w = dec(w[i])
            sa_i, sig_a, sh_a = dec(a[i])
            if sig_w == 0 or sig_a == 0:
                self.telemetry.zero_isolated_lanes += 1
                prods.append(0)
            else:
                active_atoms += atoms_per_lane
                p_mag = (sig_w * sig_a) << (sh_w + sh_a)
                p_signed = -p_mag if (sw_i ^ sa_i) else p_mag
                assert_signed(p_signed, prod_bits, "mxfp6_prod")
                prods.append(p_signed)
        self.telemetry.active_atoms_sum += active_atoms

        _, _, total_23s = dual_16x10_split_slice_csa(False, prods)
        blk_exp = ew + ea + base_exp
        self.dgdn.accumulate_block(total_23s, blk_exp, ch_sel=ch_sel)

    def _step_w4a6(
        self,
        w: Sequence[int],
        a: Sequence[int],
        sw: int,
        sa: int,
        w_is_nv: bool,
        a_is_e3m2: bool,
        ch_sel: int,
    ) -> None:
        if len(w) != 16 or len(a) != 16:
            raise ValueError("W4A6 processes 16 lanes/cycle")
        ea, a_nan = decode_ue8m0(sa)
        if w_is_nv:
            sig_sw, e_sw, w_nan = decode_ue4m3(sw)
            ew = e_sw - 10
        else:
            ew, w_nan = decode_ue8m0(sw)
            sig_sw = 1

        self.telemetry.integer_domain_cycles += 1
        self.telemetry.fp8_aligner_gated_cycles += 1
        self.telemetry.total_lanes_processed += 16
        self.telemetry.total_atoms_capacity += 256
        if w_nan or a_nan:
            self.dgdn.accumulate_block(0, 0, blk_is_nan=True, ch_sel=ch_sel)
            return

        dec_a = decode_e3m2 if a_is_e3m2 else decode_e2m3
        atoms_per_lane = 6 if a_is_e3m2 else 8
        prod_bits = 14 if a_is_e3m2 else 11
        base_exp = -5 if a_is_e3m2 else -4

        prods: List[int] = []
        active_atoms = 0
        for i in range(16):
            sw_i, sig_w, sh_w = decode_e2m1(w[i])
            sa_i, sig_a, sh_a = dec_a(a[i])
            if sig_w == 0 or sig_a == 0:
                self.telemetry.zero_isolated_lanes += 1
                prods.append(0)
            else:
                active_atoms += atoms_per_lane
                p_mag = (sig_w * sig_a) << (sh_w + sh_a)
                p_signed = -p_mag if (sw_i ^ sa_i) else p_mag
                assert_signed(p_signed, prod_bits, "w4a6_prod")
                prods.append(p_signed)
        self.telemetry.active_atoms_sum += active_atoms

        _, _, total_23s = dual_16x10_split_slice_csa(False, prods)
        if w_is_nv:
            scaled = exact_shift_add_mul4(total_23s, sig_sw, val_bits=23)
            self.dgdn.accumulate_block(scaled, ew + ea + base_exp, ch_sel=ch_sel)
        else:
            self.dgdn.accumulate_block(total_23s, ew + ea + base_exp, ch_sel=ch_sel)

    # -------------------------------------------------------------------------
    # Stage-2 Floating-Point Aligned Datapath (MXFP8 & W4A8)
    # -------------------------------------------------------------------------
    def _step_fp_aligned(
        self,
        w: Sequence[int],
        a: Sequence[int],
        sw: int,
        sa: int,
        w_fmt: str,
        a_fmt: str,
        w_is_nv: bool,
        ch_sel: int,
    ) -> None:
        if len(w) != 16 or len(a) != 16:
            raise ValueError("FP-aligned modes process 16 lanes/cycle")

        ea, a_nan = decode_ue8m0(sa)
        if w_is_nv:
            sig_sw, e_sw, w_nan = decode_ue4m3(sw)
            ew = e_sw - 10
        else:
            ew, w_nan = decode_ue8m0(sw)
            sig_sw = 1

        self.telemetry.fp_domain_cycles += 1
        self.telemetry.total_lanes_processed += 16
        self.telemetry.total_atoms_capacity += 256

        if w_nan or a_nan:
            self.dgdn.accumulate_block(0, 0, blk_is_nan=True, ch_sel=ch_sel)
            return

        if w_fmt == "E4M3" and a_fmt == "E4M3":
            left_align, base_exp, atoms_per_lane = 0, -18, 16
        elif w_fmt == "E5M2" and a_fmt == "E5M2":
            left_align, base_exp, atoms_per_lane = 2, -32, 9
        elif w_fmt == "E2M1" and a_fmt == "E4M3":
            left_align, base_exp, atoms_per_lane = 2, -10, 8
        elif w_fmt == "E2M1" and a_fmt == "E5M2":
            left_align, base_exp, atoms_per_lane = 3, -17, 6
        else:
            raise ValueError(f"Unsupported FP pair {w_fmt} x {a_fmt}")

        lanes: List[Tuple[int, int, int]] = []
        blk_is_nan = False
        blk_is_inf = False
        blk_inf_sign = 0
        active_atoms = 0

        for i in range(16):
            if w_fmt == "E2M1":
                sw_i, sig_w, sh_w = decode_e2m1(w[i])
                inf_w, nan_w = False, False
            elif w_fmt == "E4M3":
                sw_i, sig_w, sh_w, nan_w = decode_e4m3(w[i])
                inf_w = False
            else:
                sw_i, sig_w, sh_w, inf_w, nan_w = decode_e5m2(w[i])

            if a_fmt == "E4M3":
                sa_i, sig_a, sh_a, nan_a = decode_e4m3(a[i])
                inf_a = False
            else:
                sa_i, sig_a, sh_a, inf_a, nan_a = decode_e5m2(a[i])

            if nan_w or nan_a:
                blk_is_nan = True
                continue

            p_sign = sw_i ^ sa_i
            if inf_w or inf_a:
                if (inf_w and sig_a == 0 and not inf_a) or (inf_a and sig_w == 0 and not inf_w):
                    blk_is_nan = True
                elif w_is_nv and sig_sw == 0:
                    blk_is_nan = True
                else:
                    if blk_is_inf and blk_inf_sign != p_sign:
                        blk_is_nan = True
                    else:
                        blk_is_inf = True
                        blk_inf_sign = p_sign
                continue

            if sig_w == 0 or sig_a == 0:
                self.telemetry.zero_isolated_lanes += 1
                lanes.append((0, 0, 0))
            else:
                active_atoms += atoms_per_lane
                sig_p = sig_w * sig_a
                sig_norm = sig_p << left_align
                assert_unsigned(sig_norm, 8, "fp_sig_norm_8b")
                exp_p = sh_w + sh_a
                assert_unsigned(exp_p, 6, "fp_exp_p_6b")
                lanes.append((p_sign, sig_norm, exp_p))

        self.telemetry.active_atoms_sum += active_atoms

        if blk_is_nan or blk_is_inf:
            self.dgdn.accumulate_block(
                0, 0,
                blk_is_nan=blk_is_nan,
                blk_is_inf=blk_is_inf,
                blk_inf_sign=blk_inf_sign,
                ch_sel=ch_sel,
            )
            return

        nz_exps = [exp_p for (_, sig_n, exp_p) in lanes if sig_n != 0]
        if not nz_exps:
            self.dgdn.accumulate_block(0, 0, ch_sel=ch_sel)
            return
        e_max = max(nz_exps)

        # 16-lane Lightweight 8b->36b Expansion Aligner (sig_norm[7:0] at [35:28]):
        #   - 100% LOSSLESS for MXFP8-E4M3 (d<=28), W4A8-E4M3 (d<=16), W4A8-E5M2 (d<=31)
        #   - Unsigned right shift `mag_sh = (sig_n << 28) >> d_i` (0 when d_i >= 37 ->
        #     eliminates -15 LSB negative bias in MXFP8-E5M2!)
        #   - Zero-gate-tax RTL CSA negation: `({37{p_sign}} ^ {1'b0, mag_sh}) + p_sign`
        #     (when mag_sh == 0 and p_sign == 1, ~37'd0 + 1 == 37'd0 automatically!).
        aligned_sum = 0
        for p_sign, sig_n, exp_p in lanes:
            if sig_n == 0:
                continue
            d_i = e_max - exp_p
            val_u = sig_n << 28
            assert_unsigned(val_u, 36, "fp_expand_36u")
            mag_sh = 0 if d_i >= 37 else (val_u >> d_i)
            al_i = -mag_sh if p_sign else mag_sh
            assert_signed(al_i, 37, "fp_aligned_lane_37s")
            aligned_sum += al_i

        assert_signed(aligned_sum, 41, "fp_csa_sum_41s")
        blk_exp = e_max + base_exp - left_align - 28 + ew + ea

        if w_is_nv:
            if sig_sw == 0:
                self.dgdn.accumulate_block(0, 0, ch_sel=ch_sel)
                return
            scaled_45s = exact_shift_add_mul4(aligned_sum, sig_sw, val_bits=41)
            self.dgdn.accumulate_block(scaled_45s, blk_exp, ch_sel=ch_sel)
        else:
            self.dgdn.accumulate_block(aligned_sum, blk_exp, ch_sel=ch_sel)

    # -------------------------------------------------------------------------
    # Unified Single-Cycle Step Entry Point (with 2-Cycle Channel Select)
    # -------------------------------------------------------------------------
    def step(
        self,
        mode: str,
        w: Sequence[int],
        a: Sequence[int],
        sw: int,
        sa: int,
        sw1: int = 0,
        sa1: int = 0,
        ch_sel: int = 0,
    ) -> None:
        self.telemetry.total_cycles += 1
        ch = ch_sel & 1
        if mode == MODE_MXFP4:
            self._step_mxfp4(w, a, sw, sa, ch)
        elif mode == MODE_NVFP4:
            self._step_nvfp4(w, a, sw, sa, sw1, sa1, ch)
        elif mode == MODE_MXFP6_E2M3:
            self._step_mxfp6(w, a, sw, sa, is_e3m2=False, ch_sel=ch)
        elif mode == MODE_MXFP6_E3M2:
            self._step_mxfp6(w, a, sw, sa, is_e3m2=True, ch_sel=ch)
        elif mode == MODE_MXFP8_E4M3:
            self._step_fp_aligned(w, a, sw, sa, "E4M3", "E4M3", False, ch)
        elif mode == MODE_MXFP8_E5M2:
            self._step_fp_aligned(w, a, sw, sa, "E5M2", "E5M2", False, ch)
        elif mode == MODE_W4A8_MX_E4M3:
            self._step_fp_aligned(w, a, sw, sa, "E2M1", "E4M3", False, ch)
        elif mode == MODE_W4A8_MX_E5M2:
            self._step_fp_aligned(w, a, sw, sa, "E2M1", "E5M2", False, ch)
        elif mode == MODE_W4A8_NV_E4M3:
            self._step_fp_aligned(w, a, sw, sa, "E2M1", "E4M3", True, ch)
        elif mode == MODE_W4A8_NV_E5M2:
            self._step_fp_aligned(w, a, sw, sa, "E2M1", "E5M2", True, ch)
        elif mode == MODE_W4A6_MX_E2M3:
            self._step_w4a6(w, a, sw, sa, w_is_nv=False, a_is_e3m2=False, ch_sel=ch)
        elif mode == MODE_W4A6_MX_E3M2:
            self._step_w4a6(w, a, sw, sa, w_is_nv=False, a_is_e3m2=True, ch_sel=ch)
        elif mode == MODE_W4A6_NV_E2M3:
            self._step_w4a6(w, a, sw, sa, w_is_nv=True, a_is_e3m2=False, ch_sel=ch)
        elif mode == MODE_W4A6_NV_E3M2:
            self._step_w4a6(w, a, sw, sa, w_is_nv=True, a_is_e3m2=True, ch_sel=ch)
        else:
            raise ValueError(f"Unknown UniMX-TC mode: {mode}")

    def finalize_fp32_bits(self, ch_sel: int = 0) -> int:
        return self.dgdn.finalize_fp32_bits(ch_sel)

    def finalize_float(self, ch_sel: int = 0) -> float:
        return fp32_bits_to_float(self.finalize_fp32_bits(ch_sel))


# =============================================================================
# Exact Infinite-Precision Mathematical Reference (fractions.Fraction)
# =============================================================================

def exact_dot_reference(
    mode: str,
    cycles: Sequence[Tuple[Sequence[int], Sequence[int], int, int, int, int]],
) -> Tuple[Optional[Fraction], bool, bool, int]:
    """
    Compute the mathematically exact infinite-precision dot product over a
    sequence of cycles (w, a, sw0, sa0, sw1, sa1).
    """
    total = Fraction(0)
    is_nan = False
    is_inf = False
    inf_sign = 0

    def add_inf(sgn: int) -> None:
        nonlocal is_nan, is_inf, inf_sign
        if is_inf and inf_sign != sgn:
            is_nan = True
        else:
            is_inf = True
            inf_sign = sgn

    for w, a, sw0, sa0, sw1, sa1 in cycles:
        if is_nan:
            break
        if mode == MODE_MXFP4:
            fw = ue8m0_to_fraction(sw0)
            fa = ue8m0_to_fraction(sa0)
            if fw is None or fa is None:
                is_nan = True
                break
            s = sum(e2m1_to_fraction(wi) * e2m1_to_fraction(ai) for wi, ai in zip(w, a))
            total += s * fw * fa
        elif mode == MODE_NVFP4:
            fw0, fa0 = ue4m3_to_fraction(sw0), ue4m3_to_fraction(sa0)
            fw1, fa1 = ue4m3_to_fraction(sw1), ue4m3_to_fraction(sa1)
            if fw0 is None or fa0 is None or fw1 is None or fa1 is None:
                is_nan = True
                break
            s0 = sum(e2m1_to_fraction(wi) * e2m1_to_fraction(ai) for wi, ai in zip(w[:16], a[:16]))
            s1 = sum(e2m1_to_fraction(wi) * e2m1_to_fraction(ai) for wi, ai in zip(w[16:], a[16:]))
            total += s0 * fw0 * fa0 + s1 * fw1 * fa1
        elif mode in (MODE_MXFP6_E2M3, MODE_MXFP6_E3M2):
            fw, fa = ue8m0_to_fraction(sw0), ue8m0_to_fraction(sa0)
            if fw is None or fa is None:
                is_nan = True
                break
            fn = e3m2_to_fraction if mode == MODE_MXFP6_E3M2 else e2m3_to_fraction
            s = sum(fn(wi) * fn(ai) for wi, ai in zip(w, a))
            total += s * fw * fa
        elif mode in (MODE_W4A6_MX_E2M3, MODE_W4A6_MX_E3M2, MODE_W4A6_NV_E2M3, MODE_W4A6_NV_E3M2):
            w_nv = mode in (MODE_W4A6_NV_E2M3, MODE_W4A6_NV_E3M2)
            a_e3m2 = mode in (MODE_W4A6_MX_E3M2, MODE_W4A6_NV_E3M2)
            fw = ue4m3_to_fraction(sw0) if w_nv else ue8m0_to_fraction(sw0)
            fa = ue8m0_to_fraction(sa0)
            if fw is None or fa is None:
                is_nan = True
                break
            fn_a = e3m2_to_fraction if a_e3m2 else e2m3_to_fraction
            s = sum(e2m1_to_fraction(wi) * fn_a(ai) for wi, ai in zip(w, a))
            total += s * fw * fa
        else:
            w_nv = mode in (MODE_W4A8_NV_E4M3, MODE_W4A8_NV_E5M2)
            fw = ue4m3_to_fraction(sw0) if w_nv else ue8m0_to_fraction(sw0)
            fa = ue8m0_to_fraction(sa0)
            if fw is None or fa is None:
                is_nan = True
                break
            w_fmt = "E2M1" if mode.startswith("W4A8") else ("E4M3" if mode == MODE_MXFP8_E4M3 else "E5M2")
            a_fmt = "E4M3" if mode.endswith("E4M3") else "E5M2"
            blk_sum = Fraction(0)
            for wi, ai in zip(w, a):
                if w_fmt == "E2M1":
                    vw, inf_w, sgn_w = e2m1_to_fraction(wi), False, (wi >> 3) & 1
                elif w_fmt == "E4M3":
                    vw = e4m3_to_fraction(wi)
                    inf_w, sgn_w = False, (wi >> 7) & 1
                    if vw is None:
                        is_nan = True
                        break
                else:
                    vw, inf_w, sgn_w = e5m2_to_fraction(wi)
                    if vw is None and not inf_w:
                        is_nan = True
                        break

                if a_fmt == "E4M3":
                    va = e4m3_to_fraction(ai)
                    inf_a, sgn_a = False, (ai >> 7) & 1
                    if va is None:
                        is_nan = True
                        break
                else:
                    va, inf_a, sgn_a = e5m2_to_fraction(ai)
                    if va is None and not inf_a:
                        is_nan = True
                        break

                if inf_w or inf_a:
                    if (inf_w and not inf_a and va == 0) or (inf_a and not inf_w and vw == 0) or (fw == 0):
                        is_nan = True
                        break
                    add_inf(sgn_w ^ sgn_a)
                else:
                    blk_sum += vw * va
            if not is_nan and not is_inf:
                total += blk_sum * fw * fa

    if is_nan:
        return None, True, False, 0
    if is_inf:
        return None, False, True, inf_sign
    return total, False, False, 0


def exact_reference_fp32_bits(
    mode: str,
    cycles: Sequence[Tuple[Sequence[int], Sequence[int], int, int, int, int]],
) -> int:
    frac, is_nan, is_inf, inf_sign = exact_dot_reference(mode, cycles)
    if is_nan:
        return FP32_QNAN_BITS
    if is_inf:
        return FP32_NINF_BITS if inf_sign else FP32_PINF_BITS
    assert frac is not None
    return fraction_to_fp32_bits(frac)


# =============================================================================
# Block Quantizers (for LLM / Gaussian TensorGauge Sweeps)
# =============================================================================

_E2M1_TABLE = [(float(e2m1_to_fraction(c)), c) for c in range(16)]
_E2M3_TABLE = [(float(e2m3_to_fraction(c)), c) for c in range(64)]
_E3M2_TABLE = [(float(e3m2_to_fraction(c)), c) for c in range(64)]
_E4M3_TABLE = [
    (float(e4m3_to_fraction(c)), c)
    for c in range(256)
    if e4m3_to_fraction(c) is not None
]
_UE4M3_TABLE = [
    (float(ue4m3_to_fraction(c)), c)
    for c in range(127)
]


def _nearest_code(val: float, table: Sequence[Tuple[float, int]]) -> int:
    best_c = table[0][1]
    best_d = abs(val - table[0][0])
    for v, c in table:
        d = abs(val - v)
        if d < best_d:
            best_d = d
            best_c = c
    return best_c


def quantize_ue8m0_block(vals: Sequence[float], max_elem: float, table: Sequence[Tuple[float, int]]) -> Tuple[List[int], int]:
    amax = max((abs(x) for x in vals), default=0.0)
    if amax == 0.0:
        return [0] * len(vals), 127
    exp = math.floor(math.log2(amax)) - math.floor(math.log2(max_elem))
    code_s = max(0, min(254, exp + 127))
    scale = math.ldexp(1.0, code_s - 127)
    inv_s = 1.0 / scale
    codes = [_nearest_code(x * inv_s, table) for x in vals]
    return codes, code_s


def quantize_nvfp4_block(vals: Sequence[float]) -> Tuple[List[int], int]:
    amax = max((abs(x) for x in vals), default=0.0)
    if amax == 0.0:
        return [0] * len(vals), 0
    target_s = amax / 6.0
    code_s = _nearest_code(min(448.0, max(2.0 ** -9, target_s)), _UE4M3_TABLE[1:])
    scale = float(ue4m3_to_fraction(code_s))
    inv_s = 1.0 / scale
    codes = [_nearest_code(x * inv_s, _E2M1_TABLE) for x in vals]
    return codes, code_s


def quantize_mxfp4_32(vals: Sequence[float]) -> Tuple[List[int], int]:
    return quantize_ue8m0_block(vals, 6.0, _E2M1_TABLE)


def quantize_mxfp6_e2m3_32(vals: Sequence[float]) -> Tuple[List[int], int]:
    return quantize_ue8m0_block(vals, 7.5, _E2M3_TABLE)


def quantize_mxfp6_e3m2_32(vals: Sequence[float]) -> Tuple[List[int], int]:
    return quantize_ue8m0_block(vals, 28.0, _E3M2_TABLE)


def quantize_mxfp8_e4m3_32(vals: Sequence[float]) -> Tuple[List[int], int]:
    return quantize_ue8m0_block(vals, 448.0, _E4M3_TABLE)
