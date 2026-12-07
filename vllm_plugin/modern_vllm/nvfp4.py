"""NVFP4 in plain torch: quantize, pack, dequantize, fake-quantize.

NVFP4 stores each value as FP4 E2M1 (sign + {0, .5, 1, 1.5, 2, 3, 4, 6}),
with one FP8 E4M3 scale per 16 consecutive values along the input
dimension and one fp32 scale per tensor:

    x ~= e2m1 * fp8_block_scale / global_scale
    global_scale = 448 * 6 / amax(tensor)      (FP8 max * FP4 max)
    fp8_block_scale = fp8(global_scale * amax(block) / 6)

`global_scale` is the multiplier form that compressed-tensors checkpoints
store (`weight_global_scale`, `input_global_scale`) and that vLLM inverts
on load. Rounding is round-half-to-even onto the E2M1 grid, as in vLLM's
reference (`nvfp4_emulation_utils.ref_nvfp4_quant`) and the hardware
conversion. Packing is two codes per byte, element 2j in the low nibble.

Activations are quantized at run time the same way with a calibrated
global scale (W4A4); fake_quant reproduces that numerically.

Pure torch (no vLLM import), so the quantizer and the accuracy simulation
run in the training env too.
"""
import torch

FP4_MAX = 6.0
FP8_MAX = 448.0
BLOCK = 16
E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def global_scale_from_amax(amax: torch.Tensor) -> torch.Tensor:
    """Per-tensor multiplier: maps the tensor's amax to FP8 max * FP4 max."""
    return (FP8_MAX * FP4_MAX) / amax.float().clamp_min(1e-12)


def _e2m1_codes(x: torch.Tensor) -> torch.Tensor:
    """x: fp32 already scaled into [-6, 6]. Returns uint8 codes
    (bit 3 = sign, bits 0-2 = index into E2M1_VALUES), ties to even
    (0.25->0, 0.75->1, 1.25->1, 1.75->2, 2.5->2, 3.5->4, 5->4)."""
    a = x.abs()
    mag = ((a > 0.25).to(torch.uint8) + (a >= 0.75).to(torch.uint8)
           + (a > 1.25).to(torch.uint8) + (a >= 1.75).to(torch.uint8)
           + (a > 2.5).to(torch.uint8) + (a >= 3.5).to(torch.uint8)
           + (a > 5.0).to(torch.uint8))
    sign = ((x < 0) & (mag > 0)).to(torch.uint8)
    return mag | (sign << 3)


def _codes_to_float(codes: torch.Tensor) -> torch.Tensor:
    table = torch.tensor(E2M1_VALUES, device=codes.device)
    v = table[(codes & 0x7).long()]
    return torch.where((codes & 0x8) != 0, -v, v)


def _block_scales(xb: torch.Tensor, gs: torch.Tensor) -> torch.Tensor:
    """xb: [..., nblocks, 16] fp32. FP8 block scales (still as fp32
    values that are exactly representable in E4M3)."""
    bmax = xb.abs().amax(-1)
    s = (gs * bmax / FP4_MAX).clamp(max=FP8_MAX)
    return s.to(torch.float8_e4m3fn).float()


def _scaled(xb: torch.Tensor, s: torch.Tensor, gs: torch.Tensor) -> torch.Tensor:
    deq = s / gs  # the block's dequant scale
    inv = torch.where(deq > 0, 1.0 / deq, torch.zeros_like(deq))
    return (xb * inv.unsqueeze(-1)).clamp(-FP4_MAX, FP4_MAX)


MSE_SHRINK = (1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7)


def _mse_block_scales(xb: torch.Tensor, gs: torch.Tensor) -> torch.Tensor:
    """Per block, the FP8 scale among shrunk versions of the max-based one
    (bigger values clip at 6, the rest round more finely) that gives the
    smallest squared error after quantize-dequantize."""
    s0 = _block_scales(xb, gs)
    best_s, best_err = s0, None
    for f in MSE_SHRINK:
        s = (s0 * f).to(torch.float8_e4m3fn).float()
        v = _codes_to_float(_e2m1_codes(_scaled(xb, s, gs)))
        err = (v * (s / gs).unsqueeze(-1) - xb).square().sum(-1)
        if best_err is None:
            best_s, best_err = s, err
        else:
            better = err < best_err
            best_s = torch.where(better, s, best_s)
            best_err = torch.where(better, err, best_err)
    return best_s


def quantize(w: torch.Tensor, gs: torch.Tensor | None = None, mse: bool = False
             ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """w: [..., K] (K % 16 == 0), quantized along the last dim.
    gs: per-tensor global scale (multiplier form); from amax(w) if None.
    mse: pick each block's scale to minimize squared error (weights only:
    the hardware computes activation block scales from the block max).
    Returns (packed uint8 [..., K/2], block scales fp8 [..., K/16],
    gs fp32 0-dim)."""
    K = w.shape[-1]
    assert K % BLOCK == 0, w.shape
    xb = w.float().reshape(*w.shape[:-1], K // BLOCK, BLOCK)
    if gs is None:
        gs = global_scale_from_amax(w.abs().amax())
    gs = gs.float().to(w.device)
    s = _mse_block_scales(xb, gs) if mse else _block_scales(xb, gs)
    codes = _e2m1_codes(_scaled(xb, s, gs)).reshape(*w.shape[:-1], K)
    packed = codes[..., 0::2] | (codes[..., 1::2] << 4)
    return packed.contiguous(), s.to(torch.float8_e4m3fn), gs


def dequantize(packed: torch.Tensor, scale: torch.Tensor, gs: torch.Tensor,
               dtype: torch.dtype = torch.float32) -> torch.Tensor:
    lo, hi = packed & 0x0F, packed >> 4
    codes = torch.stack([lo, hi], -1).flatten(-2)
    v = _codes_to_float(codes)
    K = v.shape[-1]
    vb = v.reshape(*v.shape[:-1], K // BLOCK, BLOCK)
    out = vb * (scale.float() / gs.float().to(v.device)).unsqueeze(-1)
    return out.reshape(v.shape).to(dtype)


def fake_quant(x: torch.Tensor, gs: torch.Tensor) -> torch.Tensor:
    """Quantize-dequantize along the last dim (what an NVFP4 GEMM sees for
    an activation with calibrated global scale gs). Same dtype out."""
    K = x.shape[-1]
    xb = x.float().reshape(*x.shape[:-1], K // BLOCK, BLOCK)
    gs = gs.float().to(x.device)
    s = _block_scales(xb, gs)
    v = _codes_to_float(_e2m1_codes(_scaled(xb, s, gs)))
    return (v * (s / gs).unsqueeze(-1)).reshape(x.shape).to(x.dtype)
