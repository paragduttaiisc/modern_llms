"""LoRA fine-tuning on a chat task file (scripts/lora/prepare_tasks.py).

    torchrun --nproc_per_node=2 scripts/lora/train_lora.py \\
        --init models/GRPO-s3v3/step_200 --task-dir data/LoRA/spider \\
        --frac 0.05 --out models/LoRA/spider-f05

    # VLM tasks: --init is the LLM, --vlm-ckpt the VLM checkpoint for the vision side
    torchrun --nproc_per_node=2 scripts/lora/train_lora.py \\
        --init models/GRPO-VLM-ground-f1/step_200 --vlm-ckpt $VLM_CKPT \\
        --task-dir data/LoRA/embspatial --frac 0.05 --out models/LoRA/embspatial-f05

Data: the first `--frac` of train.jsonl (rows are pre-shuffled, so smaller
fractions are subsets of larger ones). The loss is on the assistant turn only
(`utils.chat.render`'s mask). 256 rows from past the 20% mark of train.jsonl
(never in any fraction's training set) give a held-out loss after each epoch.

Model: the base in bf16 (RoPE frequencies kept fp32, as checkpoints store
them) with `utils.lora` adapters (default: attention + MoE experts, rank 16,
alpha 32); everything else frozen. For VLM tasks the LLM sits inside the VLM
(`grpo.build_vlm`: frozen bf16 vision encoders and projector) and only the
LLM gets adapters. Every rank holds the whole model; only the adapter
gradients are all-reduced.

Step: `--batch-seqs` sequences, split over ranks and packed into windows of
`--pack-len` tokens (each sequence attends only to itself: segment_ids).
Loss = sum of token cross-entropies / number of trained tokens in the step
(over all ranks). AdamW on the adapters, linear warmup, cosine to 0.

Output (--out): `adapter.safetensors` (adapters only) + `lora_config.json`,
and the merged model as a normal checkpoint (config.json + model.safetensors
with --init's keys and dtypes) for the eval scripts; for VLM tasks also a VLM
checkpoint folder (`vlm/`: vlm_config.json + vlm_trainable.safetensors with
the merged LLM) for scripts/vlm/eval_vlm.py.
"""
import argparse
import base64
import json
import math
import os
import shutil
import sys
import time

import torch
import torch.distributed as dist
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts", "rl"))

from model import Model  # noqa: E402
from utils.lora import (  # noqa: E402
    add_lora,
    count,
    lora_parameters,
    lora_state_dict,
    merge_lora,
)

N_IMAGE_TOKENS = 144


def load_rows(path: str, start: int, stop: int) -> list[dict]:
    rows = []
    with open(path) as f:
        for i, line in enumerate(f):
            if i >= stop:
                break
            if i >= start:
                rows.append(json.loads(line))
    return rows


def tokenize(rows: list[dict], tok, max_len: int) -> list[dict]:
    from utils.chat import render
    from vlm.data import to_chat
    out, dropped = [], 0
    for r in rows:
        msgs = to_chat(r["messages"], N_IMAGE_TOKENS) if r.get("images") else r["messages"]
        ids, mask = render(tok, msgs)
        if len(ids) > max_len or not any(mask):
            dropped += 1
            continue
        out.append({"ids": ids, "mask": mask,
                    "images": [base64.b64decode(b) for b in r.get("images", [])]})
    if dropped:
        print(f"dropped {dropped} rows longer than {max_len} tokens", flush=True)
    return out


def pack(seqs: list[dict], L: int) -> list[list[dict]]:
    """First-fit decreasing into windows of L tokens."""
    wins: list[list[dict]] = []
    room: list[int] = []
    for s in sorted(seqs, key=lambda s: -len(s["ids"])):
        n = len(s["ids"])
        for k, r in enumerate(room):
            if r >= n:
                wins[k].append(s)
                room[k] -= n
                break
        else:
            wins.append([s])
            room.append(L - n)
    return wins


def window_batch(win: list[dict], L: int, dev, vlm: bool) -> dict:
    ids = torch.zeros(L, dtype=torch.long)
    pos = torch.zeros(L, dtype=torch.long)
    seg = torch.full((L,), len(win), dtype=torch.long)
    tgt = torch.full((L,), -100, dtype=torch.long)
    o = 0
    for k, s in enumerate(win):
        n = len(s["ids"])
        t = torch.tensor(s["ids"])
        ids[o:o + n] = t
        pos[o:o + n] = torch.arange(n)
        seg[o:o + n] = k
        m = torch.tensor(s["mask"][1:], dtype=torch.bool)  # position j predicts token j + 1
        tgt[o:o + n - 1] = torch.where(m, t[1:], torch.tensor(-100))
        o += n
    b = {"input_ids": ids[None].to(dev), "position_ids": pos[None].to(dev),
         "segment_ids": seg[None].to(dev), "tgt": tgt.to(dev)}
    if vlm:
        from vlm.data import load_crop
        imgs = [im for s in win for im in s["images"]]
        if imgs:
            b["pixel_values"] = torch.stack([load_crop(im) for im in imgs]).to(dev)
            b["image_tokens"] = torch.full((len(imgs),), N_IMAGE_TOKENS, device=dev)
    return b


def loss_sum(model, win: list[dict], a, dev) -> tuple[torch.Tensor, int]:
    b = window_batch(win, a.pack_len, dev, bool(a.vlm_ckpt))
    tgt = b.pop("tgt")
    out = model(**b, use_cache=False)
    idx = (tgt != -100).nonzero().squeeze(1)
    logits = out.logits[0, idx].float()
    return F.cross_entropy(logits, tgt[idx], reduction="sum"), idx.numel()


def heldout_loss(model, seqs: list[dict], a, dev, rank: int, world: int) -> float:
    model.eval()
    tot = torch.zeros(2, device=dev)
    with torch.no_grad():
        for win in pack(seqs[rank::world], a.pack_len):
            ls, n = loss_sum(model, win, a, dev)
            tot += torch.stack([ls, torch.tensor(float(n), device=dev)])
    dist.all_reduce(tot)
    model.train()
    return (tot[0] / tot[1]).item()


def load_llm(path: str, dev):
    """bf16 model with the checkpoint's fp32 RoPE frequencies."""
    m = Model.from_pretrained(path, torch_dtype=torch.float32)
    for n, p in m.named_parameters():
        if "rotary_emb" not in n:
            p.data = p.data.to(torch.bfloat16)
    m.config.block_checkpoint = True
    return m.to(dev)


def save(llm, model, a, init_dtypes: dict) -> None:
    from safetensors.torch import save_file
    os.makedirs(a.out, exist_ok=True)
    save_file(lora_state_dict(llm), os.path.join(a.out, "adapter.safetensors"))
    with open(os.path.join(a.out, "lora_config.json"), "w") as f:
        json.dump(vars(a), f, indent=1)
    merge_lora(llm)
    sd = llm.state_dict()
    out = {k: sd[k].detach().to(init_dtypes[k]).contiguous().cpu() for k in init_dtypes}
    save_file(out, os.path.join(a.out, "model.safetensors"), metadata={"format": "pt"})
    for f in ("config.json", "generation_config.json"):
        if os.path.exists(os.path.join(a.init, f)):
            shutil.copy(os.path.join(a.init, f), a.out)
    if a.vlm_ckpt:
        from safetensors import safe_open
        vd = os.path.join(a.out, "vlm")
        os.makedirs(vd, exist_ok=True)
        shutil.copy(os.path.join(a.vlm_ckpt, "vlm_config.json"), vd)
        src = safe_open(os.path.join(a.vlm_ckpt, "vlm_trainable.safetensors"), "pt")
        vt = {}
        for k in src.keys():  # noqa: SIM118 (safe_open has no __iter__)
            t = src.get_tensor(k)
            vt[k] = out[k[4:]].to(t.dtype) if k.startswith("llm.") else t
        save_file(vt, os.path.join(vd, "vlm_trainable.safetensors"), metadata={"format": "pt"})
    print(f"saved {a.out}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--init", required=True, help="LLM checkpoint folder")
    p.add_argument("--vlm-ckpt", default=None, help="VLM checkpoint (vision side) for image tasks")
    p.add_argument("--task-dir", required=True)
    p.add_argument("--frac", type=float, required=True, help="fraction of train.jsonl")
    p.add_argument("--out", required=True)
    p.add_argument("--epochs", type=float, default=3)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--alpha", type=float, default=32)
    p.add_argument("--targets", default="attn,experts")
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--warmup-frac", type=float, default=0.05)
    p.add_argument("--batch-seqs", type=int, default=16)
    p.add_argument("--pack-len", type=int, default=8192)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--max-steps", type=int, default=None, help="cap (smoke tests)")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    dev = torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))
    torch.cuda.set_device(dev)
    torch.manual_seed(a.seed)

    from utils import get_tokenizer
    tok = get_tokenizer()
    train_path = os.path.join(a.task_dir, "train.jsonl")
    with open(train_path) as f:
        n_all = sum(1 for _ in f)
    n = max(1, round(a.frac * n_all))
    train = tokenize(load_rows(train_path, 0, n), tok, a.pack_len)
    lo = math.ceil(0.2 * n_all)
    held = tokenize(load_rows(train_path, lo, lo + 256), tok, a.pack_len)
    steps_per_epoch = math.ceil(len(train) / a.batch_seqs)
    total = math.ceil(a.epochs * steps_per_epoch)
    if a.max_steps:
        total = min(total, a.max_steps)
    if rank == 0:
        print(f"{len(train)} train rows ({a.frac:.0%} of {n_all}), {len(held)} held-out, "
              f"{total} steps of {a.batch_seqs} seqs", flush=True)

    llm = load_llm(a.init, dev)
    from safetensors import safe_open
    with safe_open(os.path.join(a.init, "model.safetensors"), "pt") as f:
        init_dtypes = {k: f.get_slice(k).get_dtype() for k in f.keys()}  # noqa: SIM118
    dmap = {"BF16": torch.bfloat16, "F32": torch.float32, "F16": torch.float16, "I64": torch.int64}
    init_dtypes = {k: dmap[v] for k, v in init_dtypes.items()}
    model = llm
    if a.vlm_ckpt:
        from grpo import build_vlm
        model = build_vlm(llm, a.vlm_ckpt).to(dev)
    names = add_lora(llm, rank=a.rank, alpha=a.alpha, targets=a.targets)
    lp, other = count(llm)
    if rank == 0:
        print(f"LoRA on {len(names)} weights: {lp / 1e6:.1f}M trainable params "
              f"({100 * lp / other:.2f}% of the LLM's {other / 1e9:.2f}B)", flush=True)
    params = lora_parameters(llm)
    opt = torch.optim.AdamW(params, lr=a.lr, betas=(0.9, 0.999), weight_decay=0.0)
    warm = max(1, round(a.warmup_frac * total))

    def lr_at(s: int) -> float:
        if s < warm:
            return (s + 1) / warm
        return 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)

    os.makedirs(a.out, exist_ok=True)
    log = open(os.path.join(a.out, "log.jsonl"), "a") if rank == 0 else None  # noqa: SIM115
    h0 = heldout_loss(model, held, a, dev, rank, world)
    if rank == 0:
        print(f"step 0 heldout_loss {h0:.4f}", flush=True)
        log.write(json.dumps({"step": 0, "heldout_loss": h0}) + "\n")  # pyright: ignore[reportOptionalMemberAccess]
    g = torch.Generator().manual_seed(a.seed)
    order: list[int] = []
    model.train()
    t0 = time.time()
    for step in range(total):
        if len(order) < a.batch_seqs:
            order += torch.randperm(len(train), generator=g).tolist()
        batch, order = order[:a.batch_seqs], order[a.batch_seqs:]
        mine = [train[i] for i in batch[rank::world]]
        n_tok = torch.tensor(float(sum(sum(s["mask"][1:]) for s in mine)), device=dev)
        dist.all_reduce(n_tok)
        tot = 0.0
        for win in pack(mine, a.pack_len):
            ls, _ = loss_sum(model, win, a, dev)
            (ls / n_tok).backward()
            tot += ls.item()
        grads = [p.grad if p.grad is not None else torch.zeros_like(p) for p in params]
        flat = torch.cat([gr.flatten() for gr in grads])
        dist.all_reduce(flat)
        o = 0
        for p_, gr in zip(params, grads, strict=True):
            p_.grad = flat[o:o + gr.numel()].view_as(gr)
            o += gr.numel()
        gn = torch.nn.utils.clip_grad_norm_(params, a.max_grad_norm).item()
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        lt = torch.tensor(tot, device=dev)
        dist.all_reduce(lt)
        rec = {"step": step + 1, "loss": lt.item() / n_tok.item(), "grad_norm": gn,
               "lr": sched.get_last_lr()[0], "time": time.time() - t0}
        end_epoch = (step + 1) % steps_per_epoch == 0 or step + 1 == total
        if end_epoch:
            rec["heldout_loss"] = heldout_loss(model, held, a, dev, rank, world)
        if rank == 0:
            log.write(json.dumps(rec) + "\n")  # pyright: ignore[reportOptionalMemberAccess]
            log.flush()  # pyright: ignore[reportOptionalMemberAccess]
            if (step + 1) % 10 == 0 or end_epoch or step == 0:
                print(" ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}"
                               for k, v in rec.items()), flush=True)
    if rank == 0:
        save(llm, model, a, init_dtypes)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
