"""Quality of quantized MLX model folders vs the bf16 MLX model, measured
in MLX itself on held-out SFT conversations (what runs is what's scored):

    python mlx_port/eval_mlx.py --data data/SFT --ref models/mlx_bf16 \\
        models/mlx_nvfp4 models/mlx_int4 ... [--n 32] [--out quality.json]

Per group (chat, code, tools, math, agent, safety) and model, over the loss
tokens of `--n` conversations: the change in mean next-token NLL vs bf16
(ΔNLL, nats), KL(bf16 || model) and top-1 agreement with bf16; same
conversations and metrics as vllm_plugin/tests/sim_accuracy.py (whose
numbers come from the training code in simulation). The bf16 log-probs are
cached in --ref-cache (npz of float16 log-probs at the loss positions).
"""
import argparse
import json
import os
import time

import numpy as np

GROUPS = ["chat", "code", "tools", "math", "agent", "safety"]


def conversations(prefix: str, n: int, max_len: int = 2048, min_len: int = 16,
                  seed: int = 1):
    """Same selection as vllm_plugin/quantize_nvfp4.conversations (seed 1 =
    sim_accuracy's validation draw), in numpy: (tokens [T], loss mask [T])."""
    tok = np.load(prefix + ".tokens.npy", mmap_mode="r")
    seg = np.load(prefix + ".seg.npy", mmap_mode="r")
    msk = np.load(prefix + ".mask.npy", mmap_mode="r")
    out = 0
    for w in np.random.default_rng(seed).permutation(len(tok)):
        s = np.asarray(seg[w])
        starts = np.flatnonzero(np.r_[True, s[1:] != s[:-1]])
        ends = np.r_[starts[1:], len(s)]
        for a, b in zip(starts, ends, strict=True):
            if s[a] == 255 or b - a < min_len:
                continue
            b = min(b, a + max_len)
            m = np.asarray(msk[w, a:b]).astype(bool)
            if not m[1:].any():
                continue
            yield np.asarray(tok[w, a:b]).astype(np.int64), m
            out += 1
            if out >= n:
                return


def log_probs(model, ids: np.ndarray, mask: np.ndarray):
    """[n_loss, V] float32 log-probs at the loss positions (predicting
    ids[1:][mask[1:]])."""
    import mlx.core as mx
    logits = model(mx.array(ids[None]))[0, :-1]
    sel = mx.array(np.flatnonzero(mask[1:]))
    lg = logits[sel].astype(mx.float32)
    return lg - mx.logsumexp(lg, axis=-1, keepdims=True)


def main() -> None:
    import mlx.core as mx
    from mlx_lm import load
    p = argparse.ArgumentParser()
    p.add_argument("models", nargs="+")
    p.add_argument("--ref", required=True, help="bf16 MLX folder")
    p.add_argument("--data", required=True, help="SFT dir with val_<group>_000.* shards")
    p.add_argument("--n", type=int, default=32, help="conversations per group")
    p.add_argument("--max-len", type=int, default=2048)
    p.add_argument("--ref-cache", default=None, help="npz of bf16 log-probs (made if missing)")
    p.add_argument("--out")
    a = p.parse_args()
    convs = {g: list(conversations(os.path.join(a.data, f"val_{g}_000"), a.n, a.max_len))
             for g in GROUPS}

    cache = a.ref_cache or f"ref_lp_n{a.n}.npz"
    if os.path.exists(cache):
        ref = dict(np.load(cache))
    else:
        model, _ = load(a.ref, trust_remote_code=True)
        ref = {}
        for g in GROUPS:
            for i, (ids, m) in enumerate(convs[g]):
                lp = log_probs(model, ids, m)
                ref[f"{g}_{i}"] = np.array(lp.astype(mx.float16))
        np.savez(cache, **ref)
        del model
        mx.clear_cache()

    results = {}
    for path in a.models:
        t0 = time.time()
        model, _ = load(path, trust_remote_code=True)
        r = {}
        for g in GROUPS:
            nll = ref_nll = kl = top = 0.0
            n = 0
            for i, (ids, m) in enumerate(convs[g]):
                lp = log_probs(model, ids, m)
                rl = mx.array(ref[f"{g}_{i}"]).astype(mx.float32)
                y = mx.array(ids[1:][m[1:]])[:, None]
                nll -= mx.take_along_axis(lp, y, axis=-1).sum().item()
                ref_nll -= mx.take_along_axis(rl, y, axis=-1).sum().item()
                kl += (mx.exp(rl) * (rl - lp)).sum().item()
                top += (mx.argmax(lp, -1) == mx.argmax(rl, -1)).sum().item()
                n += len(y)
            r[g] = {"dnll": round((nll - ref_nll) / n, 5), "kl": round(kl / n, 5),
                    "top1": round(top / n, 5), "tokens": n}
        mean = {k: round(sum(r[g][k] for g in GROUPS) / len(GROUPS), 5)
                for k in ("dnll", "kl", "top1")}
        results[path] = {"mean": mean, **r}
        print(json.dumps({path: {"mean": mean, "s": round(time.time() - t0)}}), flush=True)
        del model
        mx.clear_cache()
    if a.out:
        with open(a.out, "w") as f:
            json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
