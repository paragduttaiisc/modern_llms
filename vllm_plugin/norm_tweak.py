"""Norm tweaking: after NVFP4 quantization, train only the norm gains (and
the unembedding bias) so the quantized model's next-token distributions
match the bf16 model's.

    python vllm_plugin/norm_tweak.py <ckpt> --data <SFT dir> --out norms.safetensors [--a16]

The quantized model is simulated by QuantHooks (dequantized NVFP4 weights,
fake-quantized activations with straight-through gradients for W4A4).
Trainable: every RMSNorm gain (rms_norm1/2, q_norm, k_norm, rms_norm_f) and
lm_head.bias, about 75k parameters; every NVFP4 weight stays as quantized.
Loss: KL(bf16 || quantized) over all positions of SFT training
conversations; the teacher runs the same module with the original gains
swapped in. The output holds the tuned tensors under the checkpoint's
names; quantize_nvfp4.py --norms and sim_accuracy.py --norms apply them.
Activation scales are calibrated before tuning; quantize_nvfp4.py
recalibrates with the tuned norms.
"""
import argparse
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, ".."), HERE]

from quantize_nvfp4 import QuantHooks, calibrate, conversations  # noqa: E402


def norm_params(model) -> dict[str, torch.nn.Parameter]:
    return {n: p for n, p in model.named_parameters()
            if n.endswith("norm.weight") or ".rms_norm" in n or n.startswith("rms_norm")
            or n == "lm_head.bias"}


@torch.no_grad()
def swap_in(params: dict[str, torch.nn.Parameter], values: dict[str, torch.Tensor]) -> None:
    for n, v in values.items():
        params[n].copy_(v)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("ckpt")
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--a16", action="store_true")
    p.add_argument("--mse", action=argparse.BooleanOptionalAction, default=True,
                   help="weight block scales by squared error (default) or block max")
    p.add_argument("--n-calib", type=int, default=512)
    p.add_argument("--steps", type=int, default=1024, help="conversations to train on")
    p.add_argument("--accum", type=int, default=8, help="conversations per update")
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--max-len", type=int, default=2048)
    args = p.parse_args()

    from safetensors.torch import save_file

    from model import Model
    model = Model.from_pretrained(args.ckpt, dtype=torch.bfloat16).cuda()  # pyright: ignore[reportCallIssue]
    model.eval()  # no dropout; gradients still flow
    hooks = QuantHooks(model)
    calib_path = os.path.join(args.data, "train_000")
    if not args.a16:
        calibrate(hooks, conversations(calib_path, args.n_calib, args.max_len))
    hooks.quantize_weights(mse=args.mse)
    mode = "w4a16" if args.a16 else "w4a4"

    for q in model.parameters():
        q.requires_grad_(False)
    params = norm_params(model)
    # The tied lm_head.weight shares the embedding; only its bias is trained
    params = {n: q for n, q in params.items() if q.dim() == 1}
    for q in params.values():
        q.data = q.data.float()  # fp32 master values; cast where used
        q.requires_grad_(True)
    orig = {n: q.detach().clone() for n, q in params.items()}
    print(f"tuning {len(params)} tensors, {sum(q.numel() for q in params.values())} "
          f"values, mode {mode}", flush=True)
    opt = torch.optim.Adam(params.values(), lr=args.lr)

    t0 = time.time()
    run_kl = 0.0
    # A different window order (seed) than calibration and than evaluation
    for k, (ids, _) in enumerate(conversations(calib_path, args.steps, args.max_len, seed=2)):
        ids = ids[None].cuda()
        tuned = {n: q.detach().clone() for n, q in params.items()}
        hooks.mode = "off"
        swap_in(params, orig)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            ref = model(ids).logits.float().log_softmax(-1)
        swap_in(params, tuned)
        hooks.mode = mode
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lp = model(ids).logits.float().log_softmax(-1)
        kl = (ref.exp() * (ref - lp)).sum(-1).mean()
        (kl / args.accum).backward()
        run_kl += kl.item()
        if (k + 1) % args.accum == 0:
            opt.step()
            opt.zero_grad(set_to_none=True)
        if (k + 1) % 64 == 0:
            drift = max((params[n] - orig[n]).abs().max().item() for n in params)
            print(f"{k + 1}: KL {run_kl / 64:.4f}  max |gain change| {drift:.4f}  "
                  f"{time.time() - t0:.0f}s", flush=True)
            run_kl = 0.0
    hooks.mode = "off"
    save_file({n: q.detach().to(torch.bfloat16).cpu().contiguous() for n, q in params.items()},
              args.out, metadata={"mode": mode, "mse": str(args.mse)})
    print("wrote", args.out)


if __name__ == "__main__":
    main()
