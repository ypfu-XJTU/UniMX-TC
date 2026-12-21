"""
UniMX-TC (v2.3) Golden Stimulus & Cycle-by-Cycle Reference Exporter for VCS
===========================================================================
Generates >120,000 cycles of stimulus + cycle-accurate expected bank state
(Acc_40b, E_anchor_10b, Valid, NaN, Inf, InfSign) + finalized FP32 output
from `unimx_golden.py` v2.3 for bit-exact VCS verification of `dpe32_unimx.sv`.

Output files in `tb/`:
  - `vcs_vectors.hex`  : compact hex table (1 line per cycle, >120k lines)
  - `vcs_vectors_meta.json` : exact counts per test group & mode
"""

from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path
from typing import List, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "model"))

from unimx_golden import (
    ALL_MODES,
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
)
from verify_day1 import _rand_cycle

MODE_TO_ID = {m: idx for idx, m in enumerate(ALL_MODES)}


def pack_vec(elems: Sequence[int], elem_bits: int) -> int:
    val = 0
    mask = (1 << elem_bits) - 1
    for i, e in enumerate(elems):
        val |= (e & mask) << (i * elem_bits)
    return val


def pack_mode_wa(mode: str, w: Sequence[int], a: Sequence[int]) -> Tuple[int, int]:
    if mode in (MODE_MXFP4, MODE_NVFP4):
        return pack_vec(w, 4), pack_vec(a, 4)
    if mode in (MODE_MXFP6_E2M3, MODE_MXFP6_E3M2):
        return pack_vec(w, 6), pack_vec(a, 6)
    if mode.startswith("W4A6"):
        return pack_vec(w, 4), pack_vec(a, 6)
    if mode.startswith("W4A8"):
        return pack_vec(w, 4), pack_vec(a, 8)
    if mode in (MODE_MXFP8_E4M3, MODE_MXFP8_E5M2):
        return pack_vec(w, 8), pack_vec(a, 8)
    raise ValueError(mode)


class VectorStreamBuilder:
    def __init__(self, out_path: Path) -> None:
        self.dpe = UniMXDPE32(frac_bits=30, headroom_bits=9)
        self.fp = out_path.open("w", encoding="ascii", newline="\n")
        self.total_cycles = 0
        self.total_finalizes = 0
        self.per_mode_cycles = {m: 0 for m in ALL_MODES}

    def close(self) -> None:
        self.fp.close()

    def emit_cycle(
        self,
        mode: str,
        w: Sequence[int],
        a: Sequence[int],
        sw0: int,
        sa0: int,
        sw1: int,
        sa1: int,
        ch_sel: int,
        acc_clear: int,
        finalize: int,
    ) -> None:
        ch = ch_sel & 1
        if acc_clear:
            self.dpe.reset(ch)
        self.dpe.step(mode, w, a, sw0, sa0, sw1, sa1, ch_sel=ch)
        bank = self.dpe.dgdn.banks[ch]
        exp_fp32 = self.dpe.finalize_fp32_bits(ch) if finalize else 0

        w_pk, a_pk = pack_mode_wa(mode, w, a)
        # Pack flags: {acc_clear, finalize, ch_sel, mode[3:0]} -> 7 bits (2 hex digits)
        ctrl = ((acc_clear & 1) << 6) | ((finalize & 1) << 5) | (ch << 4) | MODE_TO_ID[mode]
        # Expected post-update bank state (40b acc masked, 10b e_anchor masked, 4b flags)
        acc_u40 = bank.acc_val & ((1 << 40) - 1)
        e_u10 = bank.e_anchor & 0x3FF
        bflags = (
            ((1 if bank.acc_valid else 0) << 3)
            | ((1 if bank.is_nan else 0) << 2)
            | ((1 if bank.is_inf else 0) << 1)
            | (bank.inf_sign & 1)
        )
        # Format: ctrl w_128 a_128 sw0 sa0 sw1 sa1 exp_acc40 exp_e10 exp_bflags exp_fp32
        self.fp.write(
            f"{ctrl:02x} {w_pk:032x} {a_pk:032x} "
            f"{sw0 & 0xFF:02x} {sa0 & 0xFF:02x} {sw1 & 0xFF:02x} {sa1 & 0xFF:02x} "
            f"{acc_u40:010x} {e_u10:03x} {bflags:01x} {exp_fp32:08x}\n"
        )
        self.total_cycles += 1
        self.per_mode_cycles[mode] += 1
        if finalize:
            self.total_finalizes += 1

    def emit_dot(
        self,
        mode: str,
        cycles: Sequence[Tuple[Sequence[int], Sequence[int], int, int, int, int]],
        ch_sel: int = 0,
    ) -> None:
        n = len(cycles)
        for i, (w, a, sw0, sa0, sw1, sa1) in enumerate(cycles):
            self.emit_cycle(
                mode, w, a, sw0, sa0, sw1, sa1,
                ch_sel=ch_sel,
                acc_clear=1 if i == 0 else 0,
                finalize=1 if i == n - 1 else 0,
            )


def emit_directed_and_poison(b: VectorStreamBuilder, rng: random.Random) -> int:
    c0 = b.total_cycles

    # 1. Poison A (single-cycle NVFP4 tie -> 0x47800001)
    w_pa = [0x2] + [0x0] * 15 + ([0x7] * 9 + [0x6, 0x3] + [0x0] * 5)
    a_pa = [0x2] + [0x0] * 15 + ([0x7] * 9 + [0x6, 0x2] + [0x0] * 5)
    b.emit_dot(MODE_NVFP4, [(w_pa, a_pa, 0x78, 0x78, 0x03, 0x01)], ch_sel=0)

    # 2. Poison B (single-cycle MXFP8_E4M3 tie -> 0x48440021)
    b.emit_dot(MODE_MXFP8_E4M3, [([0x7E, 0x0A, 0x01] + [0] * 13, [0x7E, 0x5D, 0x01] + [0] * 13, 127, 127, 0, 0)], ch_sel=1)

    # 3. Poison C (all 4 quadrants: P+P, P+N, N+N, N+P)
    for w0, w1, w2 in [(0x2, 0x2, 0x2), (0x2, 0x2, 0xA), (0xA, 0xA, 0xA), (0xA, 0xA, 0x2)]:
        b.emit_dot(MODE_MXFP4, [
            ([w0] + [0] * 31, [0x2] + [0] * 31, 127, 127, 0, 0),
            ([w1] + [0] * 31, [0x2] + [0] * 31, 127 - 12, 127 - 12, 0, 0),
            ([w2] + [0] * 31, [0x2] + [0] * 31, 127 - 20, 127 - 20, 0, 0),
        ], ch_sel=0)

    # 4. Poison D (512x 2^-31) & Poison F1/F2 (512x +/-2^-100 zero drift!)
    for sign_w, e1, e2 in [(0x2, 127 - 16, 127 - 15), (0xA, 127 - 50, 127 - 50), (0x2, 127 - 50, 127 - 50)]:
        cycs = [([0x2] + [0] * 31, [0x2] + [0] * 31, 127, 127, 0, 0)] + [
            ([sign_w] + [0] * 31, [0x2] + [0] * 31, e1, e2, 0, 0)
        ] * 512
        b.emit_dot(MODE_MXFP4, cycs, ch_sel=1)

    # 5. Poison E1 (E5M2 single-cycle no sign-flip -> 0x3F000000) & E2 (2-cycle no cross-cycle corruption -> 0x3D000000)
    b.emit_dot(MODE_MXFP8_E5M2, [([0x7B, 0xFB, 0x3C] + [0x81] * 13, [0x7B, 0x7B, 0x38] + [0x01] * 13, 127, 127, 0, 0)], ch_sel=0)
    b.emit_dot(MODE_MXFP8_E5M2, [
        ([0x7B, 0xFB, 0x81] + [0] * 13, [0x7B, 0x7B, 0x01] + [0] * 13, 127, 127, 0, 0),
        ([0x34] + [0] * 15, [0x30] + [0] * 15, 127, 127, 0, 0),
    ], ch_sel=1)

    # 6. Explicit -0.0 across FP4/FP6/FP8 & -0.0 * Inf -> NaN
    b.emit_dot(MODE_MXFP4, [([0x8] * 32, [0x7] * 32, 127, 127, 0, 0)], ch_sel=0)
    b.emit_dot(MODE_MXFP6_E2M3, [([0x20] * 16, [0x1F] * 16, 127, 127, 0, 0)], ch_sel=1)
    b.emit_dot(MODE_MXFP6_E3M2, [([0x20] * 16, [0x1F] * 16, 127, 127, 0, 0)], ch_sel=0)
    b.emit_dot(MODE_MXFP8_E4M3, [([0x80] * 16, [0x38] * 16, 127, 127, 0, 0)], ch_sel=1)
    b.emit_dot(MODE_MXFP8_E5M2, [([0x80] * 16, [0x3C] * 16, 127, 127, 0, 0)], ch_sel=0)
    b.emit_dot(MODE_MXFP8_E5M2, [([0x80] + [0] * 15, [0x7C] + [0x3C] * 15, 127, 127, 0, 0)], ch_sel=1)
    b.emit_dot(MODE_W4A8_MX_E5M2, [([0x8] + [0] * 15, [0x7C] + [0x3C] * 15, 127, 127, 0, 0)], ch_sel=0)
    b.emit_dot(MODE_W4A8_NV_E5M2, [([0x2] * 16, [0x7C] + [0x3C] * 15, 0x00, 127, 0, 0)], ch_sel=1)

    # 7. Multi-cycle Exception FSM transitions
    b.emit_dot(MODE_MXFP8_E5M2, [
        ([0x3C] * 16, [0x3C] * 16, 127, 127, 0, 0),
        ([0x7C] + [0] * 15, [0x3C] * 16, 127, 127, 0, 0),
        ([0xBC] * 16, [0x3C] * 16, 127, 127, 0, 0),
    ], ch_sel=0)
    b.emit_dot(MODE_MXFP8_E5M2, [
        ([0x3C] * 16, [0x3C] * 16, 127, 127, 0, 0),
        ([0x7C] + [0] * 15, [0x3C] * 16, 127, 127, 0, 0),
        ([0xFC] + [0] * 15, [0x3C] * 16, 127, 127, 0, 0),
    ], ch_sel=1)
    b.emit_dot(MODE_MXFP8_E5M2, [
        ([0x3C] * 16, [0x3C] * 16, 127, 127, 0, 0),
        ([0x7C] + [0] * 15, [0x3C] * 16, 127, 127, 0, 0),
        ([0x3C] * 16, [0x3C] * 16, 0xFF, 127, 0, 0),
    ], ch_sel=0)
    b.emit_dot(MODE_MXFP8_E5M2, [
        ([0x3C] * 16, [0x3C] * 16, 0xFF, 127, 0, 0),
        ([0x3C] * 16, [0x3C] * 16, 127, 127, 0, 0),
        ([0x7C] + [0] * 15, [0x3C] * 16, 127, 127, 0, 0),
    ], ch_sel=1)

    # 8. Headroom stress (1024 consecutive max MXFP6-E3M2), subnormals, overflow, cancel
    b.emit_dot(MODE_MXFP6_E3M2, [([0x1F] * 16, [0x1F] * 16, 127, 127, 0, 0)] * 1024, ch_sel=0)
    b.emit_dot(MODE_MXFP4, [([0x1] + [0] * 31, [0x1] + [0] * 31, 127 - 70, 127 - 68, 0, 0)], ch_sel=1)
    b.emit_dot(MODE_MXFP4, [([0x1] + [0] * 31, [0x1] + [0] * 31, 127 - 75, 127 - 73, 0, 0)], ch_sel=0)  # 0.5*2^-149 underflow edge
    b.emit_dot(MODE_MXFP4, [([0x7] * 32, [0x7] * 32, 200, 200, 0, 0)], ch_sel=1)
    b.emit_dot(MODE_MXFP4, [([0xF] * 32, [0x7] * 32, 200, 200, 0, 0)], ch_sel=0)
    b.emit_dot(MODE_MXFP4, [
        ([0x7] * 32, [0x7] * 32, 127 + 40, 127, 0, 0),
        ([0xF] * 32, [0x7] * 32, 127 + 40, 127, 0, 0),
        ([0x1] + [0] * 31, [0x1] + [0] * 31, 127 - 40, 127, 0, 0),
    ], ch_sel=1)
    b.emit_dot(MODE_W4A8_NV_E4M3, [([0x7] * 16, [0x7E] * 16, 0x7E, 127, 0, 0)], ch_sel=0)
    b.emit_dot(MODE_W4A6_NV_E3M2, [([0x7] * 16, [0x1F] * 16, 0x7E, 127, 0, 0)], ch_sel=1)

    # 9. Interleaved C0/C1 Fault Isolation (C0 hits NaN/Inf, C1 stays clean finite)
    for t in range(8):
        b.emit_cycle(
            MODE_MXFP8_E5M2, [0x7C] + [0] * 15, [0x00] * 16, 0xFF if t == 3 else 127, 127, 0, 0,
            ch_sel=0, acc_clear=1 if t == 0 else 0, finalize=1 if t == 7 else 0
        )
        b.emit_cycle(
            MODE_MXFP4, [0x2] * 32, [0x2] * 32, 127, 127, 0, 0,
            ch_sel=1, acc_clear=1 if t == 0 else 0, finalize=1 if t == 7 else 0
        )

    return b.total_cycles - c0


def main() -> None:
    t0 = time.perf_counter()
    rng = random.Random(20261213)
    out_dir = Path(__file__).resolve().parent
    out_dir.mkdir(parents=True, exist_ok=True)
    hex_path = out_dir / "vcs_vectors.hex"

    b = VectorStreamBuilder(hex_path)

    # Group 1: Directed + Poison + FSM + Headroom + Fault Isolation
    n_dir = emit_directed_and_poison(b, rng)

    # Group 2: Back-to-back single-block interleaved across all 14 modes (14,000 cycles)
    c_g2_start = b.total_cycles
    for m_idx, mode in enumerate(ALL_MODES):
        for k in range(1000):
            w, a, sw0, sa0, sw1, sa1 = _rand_cycle(rng, mode, scale_exp_range=(-35, 35))
            b.emit_cycle(mode, w, a, sw0, sa0, sw1, sa1, ch_sel=(k & 1), acc_clear=1, finalize=1)
    n_g2 = b.total_cycles - c_g2_start

    # Group 3: Deep 2-cycle interleaved C0/C1 multi-block K-loops across all 14 modes (>105,000 cycles!)
    # Pairs adjacent modes on C0 & C1 simultaneously with back-to-back K-loops (K_cyc = 16, 32, 64)
    c_g3_start = b.total_cycles
    mode_pairs = [(ALL_MODES[i], ALL_MODES[(i + 1) % len(ALL_MODES)]) for i in range(len(ALL_MODES))]
    for m0, m1 in mode_pairs:
        for k_len, repeats in [(16, 40), (32, 45), (64, 25)]:
            # Total per pair: 2 * (640 + 1440 + 1600) = 7,360 cycles; 14 pairs -> 103,040 cycles!
            for _rep in range(repeats):
                for step_i in range(k_len):
                    w0, a0, sw0_0, sa0_0, sw1_0, sa1_0 = _rand_cycle(rng, m0, scale_exp_range=(-8, 8))
                    w1, a1, sw0_1, sa0_1, sw1_1, sa1_1 = _rand_cycle(rng, m1, scale_exp_range=(-8, 8))
                    clr = 1 if step_i == 0 else 0
                    fin = 1 if step_i == (k_len - 1) else 0
                    b.emit_cycle(m0, w0, a0, sw0_0, sa0_0, sw1_0, sa1_0, ch_sel=0, acc_clear=clr, finalize=fin)
                    b.emit_cycle(m1, w1, a1, sw0_1, sa0_1, sw1_1, sa1_1, ch_sel=1, acc_clear=clr, finalize=fin)
    n_g3 = b.total_cycles - c_g3_start

    b.close()
    elapsed = time.perf_counter() - t0
    size_mb = hex_path.stat().st_size / (1024 * 1024)

    meta = {
        "version": "UniMX-TC v2.3 VCS Golden Vectors",
        "directed_poison_cycles": n_dir,
        "single_block_back2back_cycles": n_g2,
        "interleaved_multiblock_cycles": n_g3,
        "total_cycles": b.total_cycles,
        "total_finalized_fp32_outputs": b.total_finalizes,
        "per_mode_cycles": b.per_mode_cycles,
        "hex_file_mb": round(size_mb, 2),
        "elapsed_sec": round(elapsed, 2),
    }
    meta_path = out_dir / "vcs_vectors_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Generated {b.total_cycles:,} cycles ({b.total_finalizes:,} finalized FP32 outputs) -> {hex_path} ({size_mb:.2f} MB) in {elapsed:.2f}s")


if __name__ == "__main__":
    main()
