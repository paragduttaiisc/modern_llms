"""Speed and memory of MLX model folders on an Apple GPU:

    python mlx_port/bench_mlx.py models/mlx_bf16 models/mlx_nvfp4 ... [--out bench.json]

Per folder: weight memory, prefill time for one prompt of 256 ... 8192
tokens, and greedy decode throughput with 1 ... 64 sequences of the same
length decoded together (a 256-token prompt each, then 128 new tokens).
Random token ids; the numbers don't depend on the text.
"""
import argparse
import json
import time

import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache


def prefill(model, n: int, chunk: int = 2048) -> float:
    """Seconds to prefill n tokens into a fresh cache, in mlx-lm's
    2048-token chunks."""
    ids = mx.random.randint(0, 49000, (1, n))
    cache = make_prompt_cache(model)
    mx.eval(model(ids[:, :8], cache=make_prompt_cache(model)))  # warm-up
    t = time.perf_counter()
    for i in range(0, n, chunk):
        mx.eval(model(ids[:, i:i + chunk], cache=cache))
    return time.perf_counter() - t


def decode(model, batch: int, prompt: int = 256, steps: int = 128) -> float:
    """Generated tokens per second, `batch` sequences decoded in lockstep."""
    cache = make_prompt_cache(model)
    logits = model(mx.random.randint(0, 49000, (batch, prompt)), cache=cache)
    tok = mx.argmax(logits[:, -1], axis=-1)
    mx.eval(tok)
    t = time.perf_counter()
    for _ in range(steps):
        logits = model(tok[:, None], cache=cache)
        tok = mx.argmax(logits[:, -1], axis=-1)
        mx.async_eval(tok)
    mx.eval(tok)
    return batch * steps / (time.perf_counter() - t)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("models", nargs="+")
    p.add_argument("--prefill", default="256,1024,4096,8192")
    p.add_argument("--batches", default="1,4,16,64")
    p.add_argument("--out")
    a = p.parse_args()
    results = {}
    for path in a.models:
        mx.clear_cache()
        mx.reset_peak_memory()
        model, _ = load(path, trust_remote_code=True)
        mx.eval(model.parameters())
        weights = mx.get_active_memory() / 2**30
        r: dict = {"weights_gib": round(weights, 2), "prefill_ms": {}, "decode_tok_s": {}}
        for n in map(int, a.prefill.split(",")):
            mx.reset_peak_memory()
            r["prefill_ms"][n] = round(1000 * prefill(model, n), 1)
            r[f"peak_gib_prefill_{n}"] = round(mx.get_peak_memory() / 2**30, 2)
        for b in map(int, a.batches.split(",")):
            r["decode_tok_s"][b] = round(decode(model, b), 1)
        results[path] = r
        print(json.dumps({path: r}), flush=True)
        del model
    if a.out:
        with open(a.out, "w") as f:
            json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
