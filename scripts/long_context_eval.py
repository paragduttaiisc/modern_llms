"""Measure how well a checkpoint uses long context.

Two tests, both cheap (a few minutes on one A100):

  - Loss by position: the mean next-token loss in position buckets (0-512,
    512-1k, 1k-2k, 2k-4k, 4k-8k) over the first `--length` tokens of held-out
    documents that are at least that long. A model that uses its context
    keeps lowering its loss deeper into a document; a model past its
    trained length gets worse there instead.
  - Passkey retrieval: a 5-digit number hidden at several depths in
    repetitive filler text of several lengths, followed by a question. The
    answer is greedy-decoded; the score is the fraction answered exactly.

    python scripts/long_context_eval.py --save-dir=models/<Run>/checkpoint-<step> \\
        --docs=data/LongMix/val_000000.npy

Results are printed, saved as JSON next to the checkpoint, and, with
`--wandb-run-name`, logged to that WandB run at `--wandb-step` as
`eval/long_loss_<bucket>` and `eval/passkey_<length>`.
"""
import argparse
import json
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model import Model
from utils import get_tokenizer

EOS = 0
BUCKETS = [(0, 512), (512, 1024), (1024, 2048), (2048, 4096), (4096, 8192),
           (8192, 16384)]
FILLER = ("The grass is green. The sky is blue. The sun is yellow. "
          "Here we go. There and back again. ")


@torch.no_grad()
def token_losses(model: Model, ids: torch.Tensor) -> torch.Tensor:
    """Per-position next-token loss [T - 1] for one sequence [T].

    The loss runs over chunks of the (bf16) logits, so the [T, vocab]
    logits never exist in fp32 at once (8k x 49k would be 1.6 GB).
    """
    logits = model(ids[None]).logits[0, :-1]
    targets = ids[1:]
    return torch.cat([
        F.cross_entropy(logits[s:s + 1024].float(), targets[s:s + 1024],
                        reduction="none")
        for s in range(0, logits.shape[0], 1024)])


def long_docs(path: str, length: int, n: int, seed: int) -> list[np.ndarray]:
    """The first `length + 1` tokens of up to `n` documents that long."""
    a = np.load(path, mmap_mode="r")
    eos = np.flatnonzero(np.asarray(a) == EOS)
    starts = np.concatenate([[0], eos[:-1] + 1])
    lens = eos - starts
    idx = list(np.flatnonzero(lens >= length + 1))
    random.Random(seed).shuffle(idx)
    return [np.asarray(a[starts[i]:starts[i] + length + 1], dtype=np.int64)
            for i in idx[:n]]


def loss_by_position(model, docs, device) -> dict[str, float]:
    total = None
    for d in docs:
        loss = token_losses(model, torch.from_numpy(d).to(device)).cpu()
        total = loss if total is None else total + loss
    assert total is not None
    mean = total / len(docs)
    return {f"{lo}-{hi}": float(mean[lo:hi].mean())
            for lo, hi in BUCKETS if lo < len(mean)}


@torch.no_grad()
def greedy(model, ids: torch.Tensor, n_new: int) -> list[int]:
    from transformers import DynamicCache
    cache = DynamicCache()
    out = model(ids[None], past_key_values=cache, use_cache=True)
    new = []
    for _ in range(n_new):
        nxt = out.logits[0, -1].argmax()
        new.append(int(nxt))
        out = model(nxt.view(1, 1), past_key_values=cache, use_cache=True)
    return new


def passkey(model, tok, lengths, depths, trials, device, seed):
    rng = random.Random(seed)
    filler = tok.encode(FILLER, add_special_tokens=False)
    question = tok.encode("\nWhat is the pass key? The pass key is",
                          add_special_tokens=False)
    scores = {}
    for length in lengths:
        hits, n = 0, 0
        for depth in depths:
            for _ in range(trials):
                key = str(rng.randint(10000, 99999))
                needle = tok.encode(f" The pass key is {key}. Remember it. "
                                    f"{key} is the pass key. ",
                                    add_special_tokens=False)
                n_fill = length - len(needle) - len(question)
                hay = (filler * (n_fill // len(filler) + 1))[:n_fill]
                cut = int(depth * n_fill)
                ids = hay[:cut] + needle + hay[cut:] + question
                gen = greedy(model, torch.tensor(ids, device=device), 6)
                hits += key in tok.decode(gen)
                n += 1
        scores[str(length)] = hits / n
        print(f"passkey @ {length}: {hits}/{n}", flush=True)
    return scores


def main(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = Model.from_pretrained(args.save_dir, dtype=torch.bfloat16)
    model = model.to(device).eval()  # pyright: ignore[reportCallIssue, reportArgumentType]
    tok = get_tokenizer()
    print(f"{args.save_dir}: block size {model.config.block_size}, RoPE theta "
          f"{getattr(model.config, 'rope_theta', 10000.0):g}")
    t0 = time.time()
    docs = long_docs(args.docs, args.length, args.n_docs, args.seed)
    print(f"{len(docs)} documents of >= {args.length + 1} tokens")
    losses = loss_by_position(model, docs, device)
    for k, v in losses.items():
        print(f"loss {k:>10}: {v:.4f}")
    lengths = [n for n in (1024, 2048, 4096, 6144, 8192) if n <= args.length]
    keys = passkey(model, tok, lengths, [0.1, 0.3, 0.5, 0.7, 0.9],
                   args.passkey_trials, device, args.seed)
    print(f"Took {(time.time() - t0) / 60:.1f} min")
    result = {"loss_by_position": losses, "passkey": keys,
              "n_docs": len(docs), "length": args.length}
    out = args.output or os.path.join(args.save_dir, "long_context_eval.json")
    with open(out, "w") as f:
        json.dump(result, f, indent=2)
    print("Saved", out)
    if args.wandb_run_name:
        from eval_harness import log_metrics_to_wandb
        metrics = {f"eval/long_loss_{k}": v for k, v in losses.items()}
        metrics.update({f"eval/passkey_{k}": v for k, v in keys.items()})
        log_metrics_to_wandb(metrics, args.wandb_run_name, args.wandb_step,
                             args.wandb_project, args.wandb_entity)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--save-dir", required=True, help="Checkpoint directory")
    parser.add_argument("--docs", required=True, help="A token shard (.npy) with held-out long documents")
    parser.add_argument("--length", type=int, default=8192, help="Tokens per document for the loss test, and the longest passkey context")
    parser.add_argument("--n-docs", type=int, default=100)
    parser.add_argument("--passkey-trials", type=int, default=4, help="Trials per (length, depth)")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--output", default=None)
    parser.add_argument("--wandb-run-name", default=None)
    parser.add_argument("--wandb-step", type=int, default=0)
    parser.add_argument("--wandb-project", default="improved-transformer")
    parser.add_argument("--wandb-entity", default="statsml-csa-iisc")
    main(parser.parse_args())
