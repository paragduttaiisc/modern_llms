"""NVFP4 accuracy in simulation (training code, no vLLM): bf16 vs NVFP4
weight-only (W4A16) vs NVFP4 weights + activations (W4A4), on held-out SFT
conversations per group.

    python vllm_plugin/tests/sim_accuracy.py <ckpt> --data <SFT dir> [--n 64] [--int4]

--int4 adds weight-only INT4 with groups of 128 (what GPTQ / AWQ checkpoints
run with Marlin on GPUs without FP4): symmetric and asymmetric (zero point),
each with plain rounding and with MSE-chosen clipping (modern_vllm/int4.py).

Per group and variant, over the loss tokens: mean NLL (and its change vs
bf16), mean KL(bf16 || quantized) of the next-token distribution, and
top-1 agreement with bf16. Activation scales are calibrated on --calib
conversations from a training shard, as quantize_nvfp4.py does.
"""
import argparse
import json
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", ".."), os.path.join(HERE, "..")]

from quantize_nvfp4 import (  # noqa: E402
    QuantHooks,
    calibrate,
    conversations,
    load_norms,
)

GROUPS = ["chat", "code", "tools", "math", "agent", "safety"]
# variant -> (QuantHooks mode, alternative weight set or None for NVFP4)
NVFP4_VARIANTS = {"off": ("off", None), "w4a16": ("w4a16", None), "w4a4": ("w4a4", None)}
INT4_VARIANTS = {  # name -> (sym, mse)
    "int4_sym": (True, False), "int4_sym_mse": (True, True),
    "int4_asym": (False, False), "int4_asym_mse": (False, True),
}


@torch.no_grad()
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("ckpt")
    p.add_argument("--data", required=True)
    p.add_argument("--n", type=int, default=64, help="conversations per group")
    p.add_argument("--n-calib", type=int, default=512)
    p.add_argument("--max-len", type=int, default=2048)
    p.add_argument("--out", default=None, help="write results JSON here")
    p.add_argument("--mse", action=argparse.BooleanOptionalAction, default=True,
                   help="weight block scales by squared error (default) or block max")
    p.add_argument("--norms", help="tuned norm gains (norm_tweak.py) for the NVFP4 variants")
    p.add_argument("--int4", action="store_true", help="also INT4 g128 weight-only variants")
    args = p.parse_args()
    variants: dict[str, tuple[str, str | None]] = dict(NVFP4_VARIANTS)
    if args.int4:
        variants.update({k: ("w4a16", k) for k in INT4_VARIANTS})

    from model import Model
    model = Model.from_pretrained(args.ckpt, dtype=torch.bfloat16).cuda().eval()  # pyright: ignore[reportCallIssue]
    params = dict(model.named_parameters())
    orig, tuned = {}, {}
    if args.norms:  # quantized variants use the tuned gains, bf16 the originals
        orig = load_norms(model, args.norms)
        tuned = {n: params[n].detach().clone() for n in orig}

    def use(values):
        with torch.no_grad():
            for n, v in values.items():
                params[n].copy_(v)

    hooks = QuantHooks(model)
    t0 = time.time()
    n_tok = calibrate(hooks, conversations(os.path.join(args.data, "train_000"),
                                           args.n_calib, args.max_len))
    hooks.quantize_weights(mse=args.mse)
    if args.int4:
        use(orig)  # INT4 never uses tuned norms
        for k, (sym, mse) in INT4_VARIANTS.items():
            hooks.quantize_int4(k, sym, mse)
    print(f"calibration: {n_tok} tokens, {time.time() - t0:.0f}s", flush=True)

    results = {}
    for g in GROUPS:
        acc = {v: {"nll": 0.0, "kl": 0.0, "top1": 0.0} for v in variants}
        n = 0
        for ids, mask in conversations(os.path.join(args.data, f"val_{g}_000"), args.n,
                                       args.max_len, seed=1):
            ids = ids.cuda()
            tgt = mask[1:].cuda()
            y = ids[1:][tgt]
            lp = {}
            for v, (mode, alt) in variants.items():
                use(tuned if mode != "off" and alt is None else orig)
                hooks.mode, hooks.use_alt = mode, alt
                lp[v] = model(ids[None]).logits[0, :-1][tgt].float().log_softmax(-1)
            hooks.mode, hooks.use_alt = "off", None
            ref = lp["off"]
            top_ref = ref.argmax(-1)
            for v in variants:
                acc[v]["nll"] -= lp[v].gather(-1, y[:, None]).sum().item()
                acc[v]["kl"] += (ref.exp() * (ref - lp[v])).sum().item()
                acc[v]["top1"] += (lp[v].argmax(-1) == top_ref).sum().item()
            n += len(y)
        r = {v: {k: round(x / n, 5) for k, x in acc[v].items()} for v in variants}
        for v in list(variants)[1:]:
            r[v]["dnll"] = round(r[v]["nll"] - r["off"]["nll"], 5)
        results[g] = {"tokens": n, **r}
        print(json.dumps({g: results[g]}), flush=True)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
