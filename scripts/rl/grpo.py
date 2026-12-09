"""GRPO with verifiable rewards: FSDP2 trainer + vLLM rollout servers.

    CUDA_VISIBLE_DEVICES=0,1,2,3,4,5 torchrun --nproc_per_node=6 scripts/rl/grpo.py \\
        --init models/VLM-Stage3-v3/checkpoint-5000/llm --vllm-model models/s3v3_vllm \\
        --rollout-gpus 6,7 --out models/GRPO-s3v3 --wandb-run-name GRPO-s3v3

Each step:
  1. Rank 0 asks every rollout server (`rollout.py`, one vLLM engine per
     rollout GPU, started by rank 0 in the vLLM env) for n_prompts / servers
     prompts with `group_size` sampled answers each, graded there (1 = right,
     0 = wrong, truncated or unformatted).
  2. Advantages are group-normalized: (r - mean) / (std + 1e-6) per prompt
     (--no-std-norm: r - mean). Groups whose answers all score the same carry
     no signal and are dropped.
  3. The sequences are packed into windows of --pack-len tokens (each
     sequence attends only to itself: `Model.forward`'s segment_ids) and
     spread over the training ranks.
  4. Loss: token-level mean over every response token in the batch of
     -min(w, C) * A * log pi(token), w = pi(token) / pi_vllm(token) with
     both at the rollout temperature (log softmax(z / T)), detached. One
     optimizer step per batch, so the policy that sampled is the one being
     differentiated; w only corrects the bf16 numerical gap between vLLM and
     the trainer (truncated importance sampling, C = --tis-cap). No KL term.
  5. The new weights go to /dev/shm as bf16 safetensors (training names) and
     the servers reload them in place.

With --async-rollout, step k+1's rollouts are generated while step k trains,
by weights one step older (w then also corrects that staleness).

Training weights are fp32 (bf16 compute through FSDP2's MixedPrecisionPolicy):
RL learning rates are small enough that bf16 weights would round most Muon
updates away. Optimizer: `build_muon_optimizer` (Muon / AdamW by name), LR =
--lr-mult x the pretraining peaks (Muon 0.02, AdamW 1e-3), linear warmup, then
constant.

Eval (greedy, no-think, by the rollout servers) on GSM8K test, MATH-500 and
MBPP test at step 0 and every --eval-every steps. Checkpoints (config.json +
bf16 model.safetensors, same keys as --init) every --save-every steps.

VLM mode (--vlm-ckpt <VLM checkpoint>, --init = its llm/ folder): grounding
and pointing tasks served by `vlm_rollout.py` (vLLM fed prompt embeddings
with the image features scattered in). The trainer wraps the LLM in the VLM;
vision encoders, projector and marker embeddings stay frozen in bf16 and
outside FSDP (`ignored_params`), so only the LLM trains, and the vision side
of the checkpoint stays valid:

    CUDA_VISIBLE_DEVICES=0,1,2,3,4,5 torchrun --nproc_per_node=6 scripts/rl/grpo.py \\
        --init $CK/llm --vllm-model models/s3v3_vllm --vlm-ckpt $CK \\
        --mix refcoco=0.4,roborefit=0.3,robopoint=0.3 --max-tokens 256 \\
        --eval-max-tokens 256 --rollout-gpus 6,7 --out models/GRPO-VLM-ground-f1
"""
import argparse
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
from datetime import timedelta

import torch
import torch.distributed as dist

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT)

from model import Model  # noqa: E402
from utils.train_utils import build_muon_optimizer  # noqa: E402

PRETRAIN_MUON_LR, PRETRAIN_ADAMW_LR = 2e-2, 1e-3


# ---- rollout servers (rank 0) ---------------------------------------------

class Rollouts:
    """Starts the rollout servers in the vLLM env and talks to them."""

    def __init__(self, a):
        from multiprocessing.connection import Client
        gpus = a.rollout_gpus.split(",")
        # The servers must not see torchrun's variables (vLLM would read
        # RANK / WORLD_SIZE / MASTER_* as its own).
        env0 = {k: v for k, v in os.environ.items()
                if k not in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE",
                             "GROUP_RANK", "GROUP_WORLD_SIZE", "ROLE_RANK",
                             "ROLE_WORLD_SIZE", "ROLE_NAME", "MASTER_ADDR", "MASTER_PORT")
                and not k.startswith("TORCHELASTIC")}
        self.procs, self.conns = [], []
        for i, g in enumerate(gpus):
            script = "vlm_rollout.py" if a.vlm_ckpt else "rollout.py"
            cmd = [a.vllm_python, os.path.join(HERE, script), "--model", a.vllm_model,
                   "--port", str(a.port + i), "--server", f"{i}/{len(gpus)}",
                   "--seed", str(a.seed), "--mix", a.mix, "--gpu-mem", str(a.gpu_mem),
                   "--max-model-len", str(a.max_model_len)]
            if a.vlm_ckpt:
                cmd += ["--vlm-ckpt", os.path.abspath(a.vlm_ckpt),
                        "--eval-limit", str(a.eval_limit)]
            log = open(os.path.join(a.out, f"rollout_{i}.log"), "a")  # noqa: SIM115
            self.procs.append(subprocess.Popen(
                cmd, env=dict(env0, CUDA_VISIBLE_DEVICES=g), stdout=log,
                stderr=subprocess.STDOUT, cwd=ROOT))
        for i, proc in enumerate(self.procs):
            while True:
                try:
                    conn = Client(("127.0.0.1", a.port + i), authkey=b"grpo")
                    break
                except ConnectionRefusedError:
                    if proc.poll() is not None:
                        raise RuntimeError(f"rollout server {i} exited; see rollout_{i}.log")
                    time.sleep(5)
            assert conn.recv()[0] == "ready"
            self.conns.append(conn)

    def send(self, cmd: str, args: list) -> None:
        for conn, arg in zip(self.conns, args, strict=True):
            conn.send((cmd, arg))

    def recv(self) -> tuple[list, float]:
        res = [conn.recv() for conn in self.conns]
        return [r for r, _ in res], max(t for _, t in res)

    def call(self, cmd: str, args: list) -> tuple[list, float]:
        self.send(cmd, args)
        return self.recv()

    def stop(self) -> None:
        self.send("stop", [None] * len(self.conns))
        for p in self.procs:
            p.wait(timeout=120)


def request_rollouts(ro: Rollouts, a) -> None:
    n = len(ro.conns)
    per = [a.n_prompts // n + (i < a.n_prompts % n) for i in range(n)]
    ro.send("rollout", [{"n_prompts": k, "group_size": a.group_size,
                         "temperature": a.temperature, "top_p": 1.0,
                         "max_tokens": a.max_tokens} for k in per])


# ---- batch building (rank 0) ----------------------------------------------

def build_batch(groups: list[dict], a, world: int) -> tuple[list[list], dict]:
    """Advantages, packing and the split over ranks. Returns per-rank lists
    of windows (a window is a list of sequences; None = an empty window, so
    every rank runs the same number of forward/backward passes) and stats."""
    stats: dict = {}
    seqs = []
    for t in sorted({g["task"] for g in groups}):
        rs = [r["reward"] for g in groups if g["task"] == t for r in g["responses"]]
        if rs:
            stats[f"reward/{t}"] = sum(rs) / len(rs)
    all_r = [r for g in groups for r in g["responses"]]
    stats["reward/mean"] = sum(r["reward"] for r in all_r) / len(all_r)
    stats["rollout/format"] = sum(r["format"] for r in all_r) / len(all_r)
    stats["rollout/truncated"] = sum(r["truncated"] for r in all_r) / len(all_r)
    stats["rollout/resp_len"] = sum(len(r["ids"]) for r in all_r) / len(all_r)
    n_signal = 0
    for g in groups:
        rs = [r["reward"] for r in g["responses"]]
        mean, std = sum(rs) / len(rs), statistics.pstdev(rs)
        if std == 0:
            continue
        n_signal += 1
        for r in g["responses"]:
            adv = (r["reward"] - mean) / (std + 1e-6) if a.std_norm else r["reward"] - mean
            ids = g["prompt_ids"] + r["ids"]
            if len(ids) > a.pack_len:
                raise ValueError(f"sequence of {len(ids)} tokens > --pack-len")
            # VLM groups carry their images (encoded bytes, one object per
            # group, which pickling shares between its sequences)
            seqs.append({"ids": ids, "n_prompt": len(g["prompt_ids"]),
                         "lp": r["logprobs"], "adv": adv,
                         "images": g.get("images", []),
                         "image_tokens": g.get("image_tokens", [])})
    stats["rollout/signal_groups"] = n_signal / len(groups)
    stats["rollout/all_right_groups"] = sum(
        all(r["reward"] >= 1 for r in g["responses"]) for g in groups) / len(groups)
    # First-fit decreasing into windows, then longest-first onto the rank
    # with the fewest tokens.
    windows: list[list] = []
    room: list[int] = []
    for s in sorted(seqs, key=lambda s: -len(s["ids"])):
        n = len(s["ids"])
        k = next((i for i, r in enumerate(room) if r >= n), None)
        if k is None:
            windows.append([])
            room.append(a.pack_len)
            k = len(windows) - 1
        windows[k].append(s)
        room[k] -= n
    per_rank: list[list] = [[] for _ in range(world)]
    load = [0] * world
    for w in sorted(windows, key=lambda w: -sum(len(s["ids"]) for s in w)):
        r = min(range(world), key=lambda i: (load[i], len(per_rank[i])))
        per_rank[r].append(w)
        load[r] += sum(len(s["ids"]) for s in w)
    n_max = max(len(p) for p in per_rank)
    for p in per_rank:
        p += [None] * (n_max - len(p))
    stats["train/loss_tokens"] = sum(len(s["lp"]) for s in seqs)
    stats["train/windows"] = len(windows)
    return per_rank, stats


def window_tensors(win: list[dict] | None, L: int, dev) -> dict:
    ids = torch.zeros(L, dtype=torch.long)
    pos = torch.zeros(L, dtype=torch.long)
    seg = torch.full((L,), len(win or []), dtype=torch.long)  # padding: own segment
    tgt = torch.zeros(L, dtype=torch.long)
    mask = torch.zeros(L, dtype=torch.bool)
    lp_old = torch.zeros(L)
    adv = torch.zeros(L)
    o = 0
    for k, s in enumerate(win or []):
        n, np_ = len(s["ids"]), s["n_prompt"]
        ids[o:o + n] = torch.tensor(s["ids"])
        pos[o:o + n] = torch.arange(n)
        seg[o:o + n] = k
        # Position j predicts token j + 1: the response tokens np_ .. n-1
        # are predicted at positions np_-1 .. n-2.
        sl = slice(o + np_ - 1, o + n - 1)
        tgt[sl] = ids[o + np_:o + n]
        mask[sl] = True
        lp_old[sl] = torch.tensor(s["lp"])
        adv[sl] = s["adv"]
        o += n
    t = {"ids": ids, "pos": pos, "seg": seg, "tgt": tgt, "mask": mask,
         "lp_old": lp_old, "adv": adv}
    return {k: v.to(dev, non_blocking=True) for k, v in t.items()}


# ---- training --------------------------------------------------------------

def image_inputs(win: list[dict] | None, dev) -> dict:
    """VLM model inputs for a window: every sequence's images in order."""
    imgs = [(b, n) for s in (win or []) for b, n in
            zip(s.get("images", []), s.get("image_tokens", []), strict=True)]
    if not imgs:
        return {}
    from vlm.data import load_crop
    return {"pixel_values": torch.stack([load_crop(b) for b, _ in imgs]).to(dev),
            "image_tokens": torch.tensor([n for _, n in imgs], device=dev)}


def train_step(model, opt, sched, my_windows: list, n_tokens: int, a, dev) -> dict:
    world = dist.get_world_size()
    model.train()
    acc = torch.zeros(6, device=dev)  # tokens, sum log-ratio, sum |log-ratio|, clipped, sum lp, sum w
    for win in my_windows:
        t = window_tensors(win, a.pack_len, dev)
        out = model(input_ids=t["ids"][None], position_ids=t["pos"][None],
                    segment_ids=t["seg"][None], use_cache=False,
                    **(image_inputs(win, dev) if a.vlm_ckpt else {}))
        logits = out.logits[0]
        idx = t["mask"].nonzero().squeeze(1)
        z = logits[idx].float() / a.temperature
        lp = z.gather(1, t["tgt"][idx, None]).squeeze(1) - torch.logsumexp(z, -1)
        log_ratio = lp.detach() - t["lp_old"][idx]
        w = log_ratio.exp().clamp(max=a.tis_cap)
        pg = -(w * t["adv"][idx] * lp).sum()
        # x world: FSDP averages gradients over ranks; the 0 * logits term
        # keeps a graph through every layer for an empty window.
        loss = pg * world / n_tokens + 0.0 * logits[-1].float().sum()
        loss.backward()
        acc += torch.stack([
            torch.tensor(float(idx.numel()), device=dev), log_ratio.sum(),
            log_ratio.abs().sum(), (log_ratio.exp() > a.tis_cap).float().sum(),
            lp.detach().sum(), w.sum()])
        del out, logits, z, lp, loss
    gn = torch.nn.utils.clip_grad_norm_(model.parameters(), a.max_grad_norm)
    if hasattr(gn, "full_tensor"):
        gn = gn.full_tensor()
    opt.step()
    sched.step()
    opt.zero_grad(set_to_none=True)
    dist.all_reduce(acc)
    n = acc[0].clamp_min(1)
    return {"train/grad_norm": float(gn),
            "train/log_ratio": float(acc[1] / n),  # mean log pi - log pi_vllm
            "train/abs_log_ratio": float(acc[2] / n),
            "train/tis_clipped": float(acc[3] / n),
            "train/neg_logp": float(-acc[4] / n),
            "train/mean_w": float(acc[5] / n)}


def save_weights(model, keys: dict[str, torch.dtype], path: str, rank: int,
                 prefix: str = "") -> None:
    """safetensors with the --init checkpoint's keys and dtypes (bf16 weights,
    fp32 RoPE frequencies), written by rank 0. `prefix`: the LLM's prefix in
    the model's state dict ("llm." in the VLM)."""
    from safetensors.torch import save_file
    from torch.distributed.checkpoint.state_dict import (
        StateDictOptions,
        get_model_state_dict,
    )
    sd = get_model_state_dict(model, options=StateDictOptions(
        full_state_dict=True, cpu_offload=True))
    if rank == 0:
        os.makedirs(path, exist_ok=True)
        out = {k: sd[prefix + k].to(dt).contiguous() for k, dt in keys.items()}
        tmp = os.path.join(path, "model.safetensors.tmp")
        save_file(out, tmp, metadata={"format": "pt"})
        os.replace(tmp, os.path.join(path, "model.safetensors"))
    del sd


def eval_metrics(results: list[dict]) -> dict:
    """Servers return per-task sums with a count "n"; logged as means
    ("correct" as "acc")."""
    m = {}
    for task in results[0]:
        tot = {k: sum(r[task][k] for r in results) for k in results[0][task]}
        for k, v in tot.items():
            if k != "n":
                m[f"eval/{task}_{'acc' if k == 'correct' else k}"] = v / max(1, tot["n"])
    return m


def build_vlm(llm, ckpt: str):
    """The VLM around `llm` with the checkpoint's vision encoders, projector
    and marker embeddings (bf16, frozen); its LLM weights are not used."""
    from safetensors.torch import load_file

    from utils import get_tokenizer
    from vlm.model import VLM, VisionTower
    with open(os.path.join(ckpt, "vlm_config.json")) as f:
        cfg = json.load(f)

    def path(p: str) -> str:
        return p if os.path.isabs(p) else os.path.join(ROOT, p)

    tok = get_tokenizer()
    ids = [tok.convert_tokens_to_ids(t)
           for t in ("<|image_pad|>", "<|vision_start|>", "<|vision_end|>")]
    vlm = VLM(llm, VisionTower(path(cfg["siglip"]), path(cfg["dino"])), *ids)
    sd = {k: v for k, v in load_file(os.path.join(ckpt, "vlm_trainable.safetensors")).items()
          if not k.startswith("llm.")}
    missing, unexpected = vlm.load_state_dict(sd, strict=False)
    missing = [k for k in missing if not k.startswith("llm.")]
    if missing or unexpected:
        raise ValueError(f"VLM checkpoint: missing {missing[:5]}, unexpected {unexpected[:5]}")
    for n, p in vlm.named_parameters():
        if not n.startswith("llm."):
            p.requires_grad_(False)
            p.data = p.data.to(torch.bfloat16)
    return vlm


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--init", required=True, help="training checkpoint folder (config.json + model.safetensors)")
    p.add_argument("--vllm-model", required=True, help="vLLM folder of --init (vllm_plugin/convert.py)")
    p.add_argument("--vllm-python", default=os.path.expanduser("~/miniconda3/envs/vllm/bin/python"))
    p.add_argument("--rollout-gpus", default="6,7", help="physical GPU ids for the rollout servers")
    p.add_argument("--out", required=True)
    p.add_argument("--shm-dir", default=None, help="weight hand-off folder (default /dev/shm/<out name>)")
    p.add_argument("--port", type=int, default=29600)
    p.add_argument("--n-steps", type=int, default=200)
    p.add_argument("--n-prompts", type=int, default=64)
    p.add_argument("--group-size", type=int, default=8)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--max-tokens", type=int, default=1024)
    p.add_argument("--eval-max-tokens", type=int, default=1024)
    p.add_argument("--mix", default="gsm8k=0.35,math=0.45,mbpp=0.2")
    p.add_argument("--lr-mult", type=float, default=0.002, help="x pretraining peak LRs (Muon 0.02, AdamW 1e-3)")
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--muon-wd", type=float, default=0.0)
    p.add_argument("--adamw-wd", type=float, default=0.0)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--tis-cap", type=float, default=2.0)
    p.add_argument("--no-std-norm", dest="std_norm", action="store_false")
    p.add_argument("--pack-len", type=int, default=8192)
    p.add_argument("--max-model-len", type=int, default=4096)
    p.add_argument("--gpu-mem", type=float, default=0.85)
    p.add_argument("--no-activation-checkpointing", dest="ckpt", action="store_false")
    p.add_argument("--async-rollout", action="store_true")
    p.add_argument("--eval-every", type=int, default=25)
    p.add_argument("--save-every", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--vlm-ckpt", default=None,
                   help="VLM checkpoint (vlm_config.json + vlm_trainable.safetensors): train the "
                        "LLM inside the VLM on image tasks (vlm_rollout.py); vision stays frozen")
    p.add_argument("--eval-limit", type=int, default=1000, help="VLM eval: items per task")
    p.add_argument("--wandb-run-name", default=None)
    p.add_argument("--wandb-project", default="improved-transformer")
    p.add_argument("--wandb-entity", default="statsml-csa-iisc")
    a = p.parse_args()

    dist.init_process_group("nccl", timeout=timedelta(minutes=60))
    rank, world = dist.get_rank(), dist.get_world_size()
    local = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    dev = torch.device("cuda", local)
    torch.manual_seed(a.seed)
    shm = a.shm_dir or os.path.join("/dev/shm", os.path.basename(os.path.normpath(a.out)))
    if rank == 0:
        os.makedirs(a.out, exist_ok=True)
        os.makedirs(shm, exist_ok=True)
        with open(os.path.join(a.out, "args.json"), "w") as f:
            json.dump(vars(a), f, indent=1)

    # Rollout servers first: they take minutes to start, the model load
    # overlaps with it.
    ro = Rollouts(a) if rank == 0 else None
    if ro is not None:
        request_rollouts(ro, a)

    from safetensors import safe_open
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
    with safe_open(os.path.join(a.init, "model.safetensors"), "pt") as f:
        st_dtypes = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}
        keys = {k: st_dtypes[f.get_slice(k).get_dtype()] for k in f.keys()}  # noqa: SIM118 (safe_open, not a dict)
    llm = Model.from_pretrained(a.init, dtype=torch.float32)
    llm.config.block_checkpoint = a.ckpt
    if llm.config.dropout != 0:
        raise ValueError("packed windows need dropout 0 (FlexAttention)")
    # rotary_embedding_torch keeps its (frozen) frequencies as a Parameter,
    # which FSDP's mixed precision would cast to bf16; the checkpoints store
    # them in fp32 and vLLM uses them so. A buffer keeps its dtype.
    freqs = llm.rotary_emb.freqs.data
    del llm.rotary_emb.freqs
    llm.rotary_emb.register_buffer("freqs", freqs)
    model, prefix, ignored = llm, "", None
    if a.vlm_ckpt:
        model = build_vlm(llm, a.vlm_ckpt)
        prefix = "llm."
        # The frozen vision side stays out of FSDP: plain bf16 on every rank
        ignored = {p for n, p in model.named_parameters() if not n.startswith("llm.")}
    model.to(dev)
    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    for blk in llm.layers:
        fully_shard(blk, mp_policy=mp)
    fully_shard(model, mp_policy=mp, ignored_params=ignored)
    opt = build_muon_optimizer(
        llm, llm.config, muon_lr=PRETRAIN_MUON_LR * a.lr_mult, muon_wd=a.muon_wd,
        adamw_lr=PRETRAIN_ADAMW_LR * a.lr_mult, adamw_wd=a.adamw_wd, betas=(0.9, 0.95),
        eps=1e-8, compile_update=False, verbose=rank == 0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / a.warmup))

    run = None
    if rank == 0 and a.wandb_run_name:
        import wandb
        run = wandb.init(project=a.wandb_project, entity=a.wandb_entity,
                         name=a.wandb_run_name, config=vars(a))

    def log(step: int, m: dict) -> None:
        if rank != 0:
            return
        print(f"step {step} " + " ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}"
                                         for k, v in m.items()), flush=True)
        with open(os.path.join(a.out, "log.jsonl"), "a") as f:
            f.write(json.dumps({"step": step, **m}) + "\n")
        if run is not None:
            run.log(m, step=step)

    def save_checkpoint(step: int) -> None:
        d = os.path.join(a.out, f"step_{step}")
        save_weights(model, keys, d, rank, prefix)
        if rank == 0:
            for fn in ("config.json", "generation_config.json"):
                if os.path.exists(os.path.join(a.init, fn)):
                    shutil.copy(os.path.join(a.init, fn), d)

    def evaluate() -> dict:
        res, t_eval = ro.call("eval", [{"max_tokens": a.eval_max_tokens}] * len(ro.conns))
        return {**eval_metrics(res), "time/eval": t_eval}

    # Order of server calls per step (W_s = weights before step s; rollouts
    # for step 0 were requested before the model load):
    #   sync:  recv batch s (W_s) | train | reload W_s+1 | [eval] | request s+1
    #   async: recv batch s (W_s-1) | reload W_s | [eval] | request s+1 | train
    pending_eval = a.eval_every > 0  # the step-0 baseline
    for step in range(a.n_steps):
        t0 = time.time()
        last = step + 1 == a.n_steps
        obj: list = [None]
        if ro is not None:
            groups, t_gen = ro.recv()
            groups = [g for gs in groups for g in gs]
            if a.async_rollout and step > 0:
                ro.call("reload", [shm] * len(ro.conns))
            if pending_eval:
                log(step, evaluate())
                pending_eval = False
            if a.async_rollout and not last:
                request_rollouts(ro, a)
            per_rank, stats = build_batch(groups, a, world)
            stats["time/generate"] = t_gen
            obj = [(per_rank, stats)]
        dist.broadcast_object_list(obj, src=0)
        per_rank, stats = obj[0]
        t1 = time.time()
        if stats["train/loss_tokens"] > 0:
            stats.update(train_step(model, opt, sched, per_rank[rank],
                                    stats["train/loss_tokens"], a, dev))
        else:
            sched.step()
        t2 = time.time()
        save_weights(model, keys, shm, rank, prefix)
        t3 = time.time()
        if ro is not None:
            do_eval = a.eval_every > 0 and ((step + 1) % a.eval_every == 0 or last)
            if a.async_rollout:
                pending_eval = do_eval
            else:
                ro.call("reload", [shm] * len(ro.conns))
                if do_eval:
                    stats.update(evaluate())
                if not last:
                    request_rollouts(ro, a)
            stats.update({"time/train": t2 - t1, "time/save": t3 - t2,
                          "time/step": time.time() - t0,
                          "lr/muon": float(sched.get_last_lr()[0])})
            log(step + 1, stats)
        if a.save_every > 0 and ((step + 1) % a.save_every == 0 or last):
            save_checkpoint(step + 1)
        dist.barrier()

    if ro is not None:
        if pending_eval:  # async: the final weights
            ro.call("reload", [shm] * len(ro.conns))
            log(a.n_steps, evaluate())
        ro.stop()
        with open(os.path.join(a.out, "DONE"), "w") as f:
            f.write("done\n")
        if run is not None:
            run.finish()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
