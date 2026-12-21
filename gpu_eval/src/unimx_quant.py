"""
UniMX-TC Phase 4: Exact OCP MX v1.0 & NVIDIA Blackwell NVFP4 Quantizers
=======================================================================
100% bit-faithful to `unimx_golden.py` (v2.3) and `dpe32_unimx.sv` (v2.6).

Provides:
  1. Pure-Python LUT builders directly verified against `unimx_golden.py`
     decoders (works on any Python 3.8+ machine without torch/numpy for local
     unit testing).
  2. Vectorized PyTorch GPU quantizers (`quantize_mx_block`, `quantize_nvfp4_block`,
     `quantize_dequant_tensor`) producing BOTH:
       - Exact hardware bit encodings (`uint8` element codes + `uint8` UE8M0 /
         UE4M3 block scales), ready for bit-exact Triton `DGDN-ACC` / `OBSR`
         kernels and VCS real-layer `.hex` trace export;
       - Exact decoded integer/FP32 tensors bit-identical to decoding those codes.

Format table (strict OCP MX v1.0 Section 6.3 + Blackwell NVFP4):
  - E2M1  : 4-bit [s:1][e:2][m:1], bias=1, emax_elem=2, max=6.0,     unit=2^-1, k=32 (MX) / k=16 (NV)
  - E2M3  : 6-bit [s:1][e:2][m:3], bias=1, emax_elem=2, max=7.5,     unit=2^-3, k=32
  - E3M2  : 6-bit [s:1][e:3][m:2], bias=3, emax_elem=4, max=28.0,    unit=2^-4, k=32
  - E4M3  : 8-bit [s:1][e:4][m:3], bias=7, emax_elem=8, max=448.0,   unit=2^-9, k=32 (no Inf; 0x7F/0xFF=NaN)
  - E5M2  : 8-bit [s:1][e:5][m:2], bias=15, emax_elem=15, max=57344, unit=2^-16, k=32
  - UE8M0 : 8-bit unsigned power-of-two 2^(code-127), finite 0..254 (0xFF=NaN)
  - UE4M3 : 7-bit unsigned [0][e:4][m:3], bias=7, finite 0..126 (0x7F=NaN), max=448.0
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

try:
    import torch
    HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore
    HAS_TORCH = False


# =============================================================================
# Exact Format Metadata & Pure-Python LUT Generators (0-Error vs unimx_golden)
# =============================================================================

@dataclass(frozen=True)
class FormatSpec:
    name: str
    bits: int
    n_pos: int          # Number of non-negative finite codes (0 .. n_pos-1)
    sign_shift: int     # Bit position of sign bit
    emax_elem: int      # Largest power-of-two exponent of normal element (OCP MX v1.0 Table 1)
    max_val: float      # Maximum finite magnitude
    unit_shift: int     # Element = (-1)^s * int_val * 2^(-unit_shift)
    block_size: int     # Default block size k
    scale_type: str     # "UE8M0" or "UE4M3"


FORMAT_SPECS: Dict[str, FormatSpec] = {
    "E2M1": FormatSpec("E2M1", 4, 8, 3, 2, 6.0, 1, 32, "UE8M0"),
    "E2M3": FormatSpec("E2M3", 6, 32, 5, 2, 7.5, 3, 32, "UE8M0"),
    "E3M2": FormatSpec("E3M2", 6, 32, 5, 4, 28.0, 4, 32, "UE8M0"),
    "E4M3": FormatSpec("E4M3", 8, 127, 7, 8, 448.0, 9, 32, "UE8M0"),
    "E5M2": FormatSpec("E5M2", 8, 124, 7, 15, 57344.0, 16, 32, "UE8M0"),
    "UE4M3": FormatSpec("UE4M3", 7, 127, 7, 8, 448.0, 9, 16, "UE4M3"),
}


def build_pos_luts_py(fmt: str) -> Tuple[List[float], List[int], List[float]]:
    """
    Build exact non-negative finite lookup tables for `fmt`:
      - vals[c]  : exact float value for magnitude code c in [0 .. n_pos-1]
      - ints[c]  : exact integer `sig << sh` such that vals[c] == ints[c] * 2^(-unit_shift)
      - mids[c]  : exact RNE midpoint 0.5 * (vals[c] + vals[c+1]) for c in [0 .. n_pos-2]
    Matches `unimx_golden.py` decoders bit-for-bit.
    """
    vals: List[float] = []
    ints: List[int] = []

    if fmt == "E2M1":
        for c in range(8):
            e = (c >> 1) & 0x3
            m = c & 0x1
            iv = m if e == 0 else ((2 + m) << (e - 1))
            ints.append(iv)
            vals.append(math.ldexp(float(iv), -1))
    elif fmt == "E2M3":
        for c in range(32):
            e = (c >> 3) & 0x3
            m = c & 0x7
            iv = m if e == 0 else ((8 + m) << (e - 1))
            ints.append(iv)
            vals.append(math.ldexp(float(iv), -3))
    elif fmt == "E3M2":
        for c in range(32):
            e = (c >> 2) & 0x7
            m = c & 0x3
            iv = m if e == 0 else ((4 + m) << (e - 1))
            ints.append(iv)
            vals.append(math.ldexp(float(iv), -4))
    elif fmt in ("E4M3", "UE4M3"):
        for c in range(127):  # 0x00..0x7E finite; 0x7F is NaN
            e = (c >> 3) & 0xF
            m = c & 0x7
            iv = m if e == 0 else ((8 + m) << (e - 1))
            ints.append(iv)
            vals.append(math.ldexp(float(iv), -9))
    elif fmt == "E5M2":
        for c in range(124):  # 0x00..0x7B finite; 0x7C=Inf, 0x7D..0x7F=NaN
            e = (c >> 2) & 0x1F
            m = c & 0x3
            iv = m if e == 0 else ((4 + m) << (e - 1))
            ints.append(iv)
            vals.append(math.ldexp(float(iv), -16))
    else:
        raise ValueError(f"Unsupported format: {fmt}")

    # Verify strict monotonicity
    for i in range(len(vals) - 1):
        assert vals[i] < vals[i + 1], f"Non-monotonic LUT for {fmt} at {i}"
    mids = [0.5 * (vals[i] + vals[i + 1]) for i in range(len(vals) - 1)]
    return vals, ints, mids


def rne_quantize_scalar_py(x: float, fmt: str) -> Tuple[int, float]:
    """
    Pure-Python exact IEEE-754 RNE scalar quantizer (for unit testing).
    Returns (encoded_code, decoded_float).
    """
    spec = FORMAT_SPECS[fmt]
    vals, _, mids = build_pos_luts_py(fmt)
    sign = 1 if math.copysign(1.0, x) < 0.0 else 0
    a = abs(x)

    if fmt == "UE4M3":
        sign = 0
    # Binary search for first j with mids[j] >= a
    lo, hi = 0, len(mids)
    while lo < hi:
        mid = (lo + hi) >> 1
        if mids[mid] < a:
            lo = mid + 1
        else:
            hi = mid
    idx = lo
    if idx < len(mids) and a == mids[idx] and (idx & 1) == 1:
        idx += 1
    code = (sign << spec.sign_shift) | idx if fmt != "UE4M3" else idx
    v = -vals[idx] if sign else vals[idx]
    return code, v


def decode_ue4m3_parts_py() -> Tuple[List[int], List[int]]:
    """Return (sig[0..126], eff_exp[0..126]) matching unimx_golden.decode_ue4m3."""
    sigs, effs = [], []
    for c in range(127):
        e = (c >> 3) & 0xF
        m = c & 0x7
        if e == 0:
            sigs.append(m)
            effs.append(1)
        else:
            sigs.append(8 + m)
            effs.append(e)
    return sigs, effs


# =============================================================================
# Mode Registry (Maps Experiment Mode Names to Exact Hardware Configs)
# =============================================================================

@dataclass(frozen=True)
class UniMXModeConfig:
    name: str
    hw_mode_id: int         # Matches unimx_pkg::MODE_* in RTL (0..13)
    w_fmt: str              # E2M1 / E2M3 / E3M2 / E4M3 / E5M2
    a_fmt: str              # E2M1 / E2M3 / E3M2 / E4M3 / E5M2
    w_scale: str            # UE8M0 or UE4M3
    a_scale: str            # UE8M0 or UE4M3
    w_block: int            # 32 or 16
    a_block: int            # 32 or 16
    dpe_step_k: int         # 32 (FP4 full-block) or 16 (half-block)
    is_int_domain: bool     # True -> Stage-1 exact int; False -> Stage-2 FP


MODE_CONFIGS: Dict[str, UniMXModeConfig] = {
    "MXFP4": UniMXModeConfig("MXFP4", 0, "E2M1", "E2M1", "UE8M0", "UE8M0", 32, 32, 32, True),
    "NVFP4": UniMXModeConfig("NVFP4", 1, "E2M1", "E2M1", "UE4M3", "UE4M3", 16, 16, 32, True),
    "MXFP6_E2M3": UniMXModeConfig("MXFP6_E2M3", 2, "E2M3", "E2M3", "UE8M0", "UE8M0", 32, 32, 16, True),
    "MXFP6_E3M2": UniMXModeConfig("MXFP6_E3M2", 3, "E3M2", "E3M2", "UE8M0", "UE8M0", 32, 32, 16, True),
    "MXFP8_E4M3": UniMXModeConfig("MXFP8_E4M3", 4, "E4M3", "E4M3", "UE8M0", "UE8M0", 32, 32, 16, False),
    "MXFP8_E5M2": UniMXModeConfig("MXFP8_E5M2", 5, "E5M2", "E5M2", "UE8M0", "UE8M0", 32, 32, 16, False),
    "W4A8_MX_E4M3": UniMXModeConfig("W4A8_MX_E4M3", 6, "E2M1", "E4M3", "UE8M0", "UE8M0", 32, 32, 16, False),
    "W4A8_MX_E5M2": UniMXModeConfig("W4A8_MX_E5M2", 7, "E2M1", "E5M2", "UE8M0", "UE8M0", 32, 32, 16, False),
    "W4A8_NV_E4M3": UniMXModeConfig("W4A8_NV_E4M3", 8, "E2M1", "E4M3", "UE4M3", "UE8M0", 16, 32, 16, False),
    "W4A8_NV_E5M2": UniMXModeConfig("W4A8_NV_E5M2", 9, "E2M1", "E5M2", "UE4M3", "UE8M0", 16, 32, 16, False),
    "W4A6_MX_E2M3": UniMXModeConfig("W4A6_MX_E2M3", 10, "E2M1", "E2M3", "UE8M0", "UE8M0", 32, 32, 16, True),
    "W4A6_MX_E3M2": UniMXModeConfig("W4A6_MX_E3M2", 11, "E2M1", "E3M2", "UE8M0", "UE8M0", 32, 32, 16, True),
    "W4A6_NV_E2M3": UniMXModeConfig("W4A6_NV_E2M3", 12, "E2M1", "E2M3", "UE4M3", "UE8M0", 16, 32, 16, True),
    "W4A6_NV_E3M2": UniMXModeConfig("W4A6_NV_E3M2", 13, "E2M1", "E3M2", "UE4M3", "UE8M0", 16, 32, 16, True),
}


# =============================================================================
# PyTorch GPU Vectorized Exact Quantizers (Cached Device LUTs)
# =============================================================================

_TORCH_LUT_CACHE: Dict[Tuple[str, str], Tuple["torch.Tensor", "torch.Tensor", "torch.Tensor"]] = {}
_UE4M3_PARTS_CACHE: Dict[str, Tuple["torch.Tensor", "torch.Tensor"]] = {}


def _get_torch_luts(fmt: str, device: "torch.device"):
    key = (fmt, str(device))
    if key not in _TORCH_LUT_CACHE:
        vals, ints, mids = build_pos_luts_py(fmt)
        t_vals = torch.tensor(vals, dtype=torch.float32, device=device)
        # E5M2 max integer magnitude is 7 << 29 (3.76e9 > int32 max 2.15e9), so use int64 for E5M2
        int_dtype = torch.int64 if fmt == "E5M2" else torch.int32
        t_ints = torch.tensor(ints, dtype=int_dtype, device=device)
        t_mids = torch.tensor(mids, dtype=torch.float32, device=device)
        _TORCH_LUT_CACHE[key] = (t_vals, t_ints, t_mids)
    return _TORCH_LUT_CACHE[key]


def _get_ue4m3_parts(device: "torch.device"):
    key = str(device)
    if key not in _UE4M3_PARTS_CACHE:
        sigs, effs = decode_ue4m3_parts_py()
        _UE4M3_PARTS_CACHE[key] = (
            torch.tensor(sigs, dtype=torch.int32, device=device),
            torch.tensor(effs, dtype=torch.int32, device=device),
        )
    return _UE4M3_PARTS_CACHE[key]


def rne_quantize_tensor_torch(
    x: "torch.Tensor",
    fmt: str,
) -> Tuple["torch.Tensor", "torch.Tensor", "torch.Tensor"]:
    """
    Vectorized exact IEEE-754 RNE quantization of float32 tensor `x` to `fmt`.
    Returns:
      - codes    : uint8 tensor of exact hardware bit codes
      - vals_f32 : float32 tensor of exact decoded element values
      - ints_i32 : int32 tensor of exact signed integer values `(-1)^s * (sig << sh)`
    """
    spec = FORMAT_SPECS[fmt]
    t_vals, t_ints, t_mids = _get_torch_luts(fmt, x.device)
    xf = x.to(torch.float32)
    neg = xf < 0
    a = xf.abs().contiguous()
    # searchsorted finds first j where t_mids[j] >= a
    idx = torch.searchsorted(t_mids, a, right=False)
    # Exact tie-to-even check
    in_bounds = idx < t_mids.numel()
    safe_idx = idx.clamp(max=t_mids.numel() - 1)
    is_tie = in_bounds & (a == t_mids[safe_idx]) & ((idx & 1) == 1)
    idx = idx + is_tie.to(idx.dtype)

    mag_val = t_vals[idx]
    mag_int = t_ints[idx]

    if fmt == "UE4M3":
        codes = idx.to(torch.uint8)
        return codes, mag_val, mag_int

    sign_bit = neg.to(torch.uint8)
    codes = (sign_bit << spec.sign_shift) | idx.to(torch.uint8)
    vals_f32 = torch.where(neg, -mag_val, mag_val)
    ints_i32 = torch.where(neg, -mag_int, mag_int)
    return codes, vals_f32, ints_i32


@dataclass
class QuantizedBlockTensor:
    """Hardware-exact block-quantized representation along the last dim K."""
    fmt: str
    scale_type: str              # "UE8M0" or "UE4M3"
    block_size: int              # 32 or 16
    orig_k: int
    padded_k: int
    codes: "torch.Tensor"        # [..., K_pad] uint8 element bit codes
    ints_i32: "torch.Tensor"     # [..., K_pad] int32 signed `(-1)^s * (sig << sh)`
    vals_f32: "torch.Tensor"     # [..., K_pad] float32 unscaled element values
    scale_codes: "torch.Tensor"  # [..., K_pad // block_size] uint8 UE8M0 or UE4M3 codes
    scale_f32: "torch.Tensor"    # [..., K_pad // block_size] float32 decoded block scale
    global_scale: float          # 1.0 for OCP MX; per-tensor FP32 scale for NVFP4
    # Pre-decoded scale fields for bit-exact Triton kernels:
    scale_exp_i32: "torch.Tensor"  # UE8M0: code-127; UE4M3: eff_exp (1..15)
    scale_sig_i32: "torch.Tensor"  # UE8M0: all 1s;   UE4M3: sig (0..15)

    def dequantize(self) -> "torch.Tensor":
        """Exact float32 dequantized tensor [..., orig_k]."""
        s = self.scale_f32.unsqueeze(-1)
        v = self.vals_f32.view(*self.scale_f32.shape, self.block_size)
        out = (v * s).reshape(*self.vals_f32.shape)
        if self.global_scale != 1.0:
            out = out * self.global_scale
        if self.padded_k != self.orig_k:
            out = out[..., :self.orig_k]
        return out


def pad_last_dim(x: "torch.Tensor", multiple: int) -> Tuple["torch.Tensor", int]:
    orig_k = x.shape[-1]
    rem = orig_k % multiple
    if rem == 0:
        return x, orig_k
    pad_len = multiple - rem
    return torch.nn.functional.pad(x, (0, pad_len), value=0.0), orig_k


def quantize_mx_block(
    x: "torch.Tensor",
    fmt: str,
    block_size: int = 32,
    pad_multiple: int = 32,
) -> QuantizedBlockTensor:
    """
    Exact OCP MX v1.0 Section 6.3 block quantization along the last dimension K.
    Uses UE8M0 power-of-two shared scales (all-zero block -> code 127, scale=1.0).
    """
    spec = FORMAT_SPECS[fmt]
    xp, orig_k = pad_last_dim(x.to(torch.float32), pad_multiple)
    padded_k = xp.shape[-1]
    nb = padded_k // block_size
    xb = xp.view(*xp.shape[:-1], nb, block_size)

    amax = xb.abs().amax(dim=-1)  # [..., nb]
    # Exact floor(log2(amax)) even for FP32 subnormals via frexp:
    #   amax = m * 2^e with m in [0.5, 1.0) => floor(log2(amax)) == e - 1
    _, fexp = torch.frexp(amax)
    raw_exp = fexp.to(torch.int32) - 1
    is_zero = amax == 0.0
    shared_exp = (raw_exp - spec.emax_elem).clamp(-127, 127)
    shared_exp = torch.where(is_zero, torch.zeros_like(shared_exp), shared_exp)

    scale_codes = (shared_exp + 127).to(torch.uint8)
    # Exact power-of-two float32 via ldexp (handles shared_exp == -127 subnormal!)
    scale_f32 = torch.ldexp(torch.ones_like(amax), shared_exp)
    scaled_xb = torch.ldexp(xb, -shared_exp.unsqueeze(-1))

    codes_b, vals_b, ints_b = rne_quantize_tensor_torch(scaled_xb, fmt)
    out_shape = (*xp.shape[:-1], padded_k)
    return QuantizedBlockTensor(
        fmt=fmt,
        scale_type="UE8M0",
        block_size=block_size,
        orig_k=orig_k,
        padded_k=padded_k,
        codes=codes_b.reshape(out_shape),
        ints_i32=ints_b.reshape(out_shape),
        vals_f32=vals_b.reshape(out_shape),
        scale_codes=scale_codes,
        scale_f32=scale_f32,
        global_scale=1.0,
        scale_exp_i32=shared_exp.to(torch.int32),
        scale_sig_i32=torch.ones_like(shared_exp, dtype=torch.int32),
    )


def quantize_nvfp4_block(
    x: "torch.Tensor",
    block_size: int = 16,
    pad_multiple: int = 32,
    use_global_scale: bool = True,
) -> QuantizedBlockTensor:
    """
    Exact NVIDIA Blackwell NVFP4 two-level block quantization (arXiv:2509.25149):
      - Per-tensor FP32 global scale S_global = amax_tensor / (448.0 * 6.0)
      - Per-block (k=16) unsigned UE4M3 scale (0x00..0x7E, max 448.0)
      - Per-element E2M1 (max 6.0) via exact IEEE-754 RNE
    """
    xp, orig_k = pad_last_dim(x.to(torch.float32), pad_multiple)
    padded_k = xp.shape[-1]
    nb = padded_k // block_size

    if use_global_scale:
        t_amax = float(xp.abs().max().item())
        global_scale = (t_amax / (448.0 * 6.0)) if t_amax > 0.0 else 1.0
        if global_scale == 0.0 or not math.isfinite(global_scale):
            global_scale = 1.0
        x_norm = xp / global_scale
    else:
        global_scale = 1.0
        x_norm = xp

    xb = x_norm.view(*xp.shape[:-1], nb, block_size)
    amax = xb.abs().amax(dim=-1)
    ideal_scale = (amax / 6.0).clamp(0.0, 448.0)

    s_codes, s_vals, _ = rne_quantize_tensor_torch(ideal_scale, "UE4M3")
    # Avoid dividing non-zero tiny blocks by 0 -> bump to min positive UE4M3 (code 1 = 2^-9)
    tiny_nz = (amax > 0.0) & (s_codes == 0)
    if tiny_nz.any():
        t_u_vals, _, _ = _get_torch_luts("UE4M3", xp.device)
        s_codes = torch.where(tiny_nz, torch.ones_like(s_codes), s_codes)
        s_vals = torch.where(tiny_nz, t_u_vals[1].expand_as(s_vals), s_vals)

    safe_s = torch.where(s_vals == 0.0, torch.ones_like(s_vals), s_vals)
    scaled_xb = torch.where(
        (s_vals == 0.0).unsqueeze(-1),
        torch.zeros_like(xb),
        xb / safe_s.unsqueeze(-1),
    )

    codes_b, vals_b, ints_b = rne_quantize_tensor_torch(scaled_xb, "E2M1")
    sigs_lut, effs_lut = _get_ue4m3_parts(xp.device)
    s_idx = s_codes.to(torch.long)
    out_shape = (*xp.shape[:-1], padded_k)

    return QuantizedBlockTensor(
        fmt="E2M1",
        scale_type="UE4M3",
        block_size=block_size,
        orig_k=orig_k,
        padded_k=padded_k,
        codes=codes_b.reshape(out_shape),
        ints_i32=ints_b.reshape(out_shape),
        vals_f32=vals_b.reshape(out_shape),
        scale_codes=s_codes,
        scale_f32=s_vals,
        global_scale=global_scale,
        scale_exp_i32=effs_lut[s_idx],
        scale_sig_i32=sigs_lut[s_idx],
    )


def quantize_for_operand(
    x: "torch.Tensor",
    fmt: str,
    scale_type: str,
    block_size: int,
    pad_multiple: int = 32,
    nv_global_scale: bool = True,
) -> QuantizedBlockTensor:
    if scale_type == "UE4M3":
        assert fmt == "E2M1" and block_size == 16
        return quantize_nvfp4_block(
            x, block_size=16, pad_multiple=pad_multiple, use_global_scale=nv_global_scale
        )
    return quantize_mx_block(x, fmt=fmt, block_size=block_size, pad_multiple=pad_multiple)
