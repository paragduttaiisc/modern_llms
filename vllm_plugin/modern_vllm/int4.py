"""INT4 weight-only quantize-dequantize, for comparing with NVFP4 in the
accuracy simulation (tests/sim_accuracy.py). Not used by vLLM loading.

Groups of `group` consecutive inputs (128, as in GPTQ / AWQ checkpoints
that vLLM runs with Marlin), fp16 scales:
  * symmetric (GPTQ sym=True): levels -8..7 times scale = 2 * amax / 15;
  * asymmetric (AWQ, GPTQ sym=False): 0..15 with a per-group zero point,
    scale = (max - min) / 15 over a range that always contains 0.
`mse` shrinks each group's range by up to 30% (GPTQ's `mse` option, in
2% steps) and keeps the one with the smallest squared error.
"""
import torch

SHRINK = tuple(1.0 - 0.02 * i for i in range(16))


def qdq(w: torch.Tensor, group: int = 128, sym: bool = True, mse: bool = False
        ) -> torch.Tensor:
    K = w.shape[-1]
    assert K % group == 0, w.shape
    x = w.float().reshape(*w.shape[:-1], K // group, group)
    best = best_err = None
    for f in SHRINK if mse else (1.0,):
        if sym:
            amax = x.abs().amax(-1, keepdim=True) * f
            scale = (2 * amax / 15).clamp_min(1e-12).half().float()
            d = (x / scale).round().clamp(-8, 7) * scale
        else:
            hi = (x.amax(-1, keepdim=True) * f).clamp_min(0)
            lo = (x.amin(-1, keepdim=True) * f).clamp_max(0)
            scale = ((hi - lo) / 15).clamp_min(1e-12).half().float()
            zero = (-lo / scale).round().clamp(0, 15)
            d = ((x / scale).round() + zero).clamp(0, 15).sub(zero) * scale
        err = (d - x).square().sum(-1, keepdim=True)
        if best is None or best_err is None:
            best, best_err = d, err
        else:
            better = err < best_err
            best = torch.where(better, d, best)
            best_err = torch.where(better, err, best_err)
    assert best is not None
    return best.reshape(w.shape).to(w.dtype)
