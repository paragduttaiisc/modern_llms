"""MXFP4 (OCP microscaling) in plain torch, matching MLX's `mxfp4` mode
bit for bit, for the accuracy simulation and the MLX export.

Each value is FP4 E2M1 ({0, .5, 1, 1.5, 2, 3, 4, 6} with a sign), with one
power-of-two scale (E8M0: a biased exponent byte, 2^(byte - 127)) per 32
consecutive values along the input dimension, and no per-tensor scale.

MLX picks the exponent ceil(log2(amax(block) / 6)), so the block max never
clips (the OCP spec's floor(log2(amax)) - 2 can clip it to 6), and rounds
values half-to-even onto the E2M1 grid, keeping the sign of values that
round to zero (-0); checked against mx.quantize on random weights (every
code and scale byte equal). Packing is NVFP4's: two codes
per byte, element 2j in the low nibble, which as little-endian uint32 is
MLX's layout.

`mse` also tries the next smaller exponent per block (finer steps, the
largest values clip at 6) and keeps whichever has the smaller squared
error, like the NVFP4 exporter's MSE block scales.
"""
import torch

from .nvfp4 import _codes_to_float, _e2m1_codes

BLOCK = 32
FP4_MAX = 6.0


def _qdq_codes(xb: torch.Tensor, e: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """xb [..., n, 32] fp32, e [..., n] exponents -> (codes, dequantized)."""
    s = torch.exp2(e.float()).unsqueeze(-1)
    x = (xb / s).clamp(-FP4_MAX, FP4_MAX)
    # MLX keeps the sign of negative values that round to 0 (code 8, -0)
    codes = _e2m1_codes(x) | ((x < 0).to(torch.uint8) << 3)
    return codes, _codes_to_float(codes) * s


def quantize(w: torch.Tensor, mse: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    """w: [..., K] (K % 32 == 0). Returns (packed uint8 [..., K/2],
    E8M0 scale bytes uint8 [..., K/32])."""
    K = w.shape[-1]
    assert K % BLOCK == 0, w.shape
    xb = w.float().reshape(*w.shape[:-1], K // BLOCK, BLOCK)
    amax = xb.abs().amax(-1)
    e = torch.ceil(torch.log2(amax / FP4_MAX)).clamp(-127, 127)
    e = torch.where(amax > 0, e, torch.full_like(e, -127))
    codes, deq = _qdq_codes(xb, e)
    if mse:
        e2 = (e - 1).clamp(min=-127)
        codes2, deq2 = _qdq_codes(xb, e2)
        better = ((deq2 - xb).square().sum(-1) < (deq - xb).square().sum(-1))
        e = torch.where(better, e2, e)
        codes = torch.where(better.unsqueeze(-1), codes2, codes)
    codes = codes.reshape(*w.shape[:-1], K)
    packed = codes[..., 0::2] | (codes[..., 1::2] << 4)
    return packed.contiguous(), (e + 127).to(torch.uint8)


def dequantize(packed: torch.Tensor, scale: torch.Tensor,
               dtype: torch.dtype = torch.float32) -> torch.Tensor:
    codes = torch.stack([packed & 0x0F, packed >> 4], -1).flatten(-2)
    v = _codes_to_float(codes)
    K = v.shape[-1]
    s = torch.exp2(scale.float() - 127).unsqueeze(-1)
    return (v.reshape(*v.shape[:-1], K // BLOCK, BLOCK) * s).reshape(v.shape).to(dtype)


def qdq(w: torch.Tensor, mse: bool = False) -> torch.Tensor:
    return dequantize(*quantize(w, mse), dtype=w.dtype)
