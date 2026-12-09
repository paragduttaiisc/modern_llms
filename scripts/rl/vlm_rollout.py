"""vLLM rollout server for GRPO on image tasks (`grpo.py --vlm-ckpt`).

Same protocol as `rollout.py` (rollout / eval / reload / stop), but prompts
carry an image. vLLM runs only the LLM, fed with prompt embeddings
(`enable_prompt_embeds`): the server holds the VLM's frozen vision tower,
projector and marker embeddings plus a copy of the policy's token-embedding
table (reloaded with the weights) and builds each prompt's embeddings like
`VLM.embed`: token embeddings, the marker deltas on `<|vision_start|>` /
`<|vision_end|>`, and the projected image features over the `<|image_pad|>`
positions (144 per image). Prompts are rendered like `vlm.generate`.

Training tasks (the converted training shards in data/VLM, made by
scripts/vlm/convert_vlm.py; coordinates on the 0-1000 grid):
  - refcoco: referring expression -> `<box>` turns of RefCOCO/+/g train;
  - roborefit: robot requests -> box, or a point (RoboRefIt train);
  - robopoint: "Answer with points." object / free-space pointing (RoboPoint).
Rewards: box = IoU with the reference box (continuous); a point request = 1
if the first point is inside the reference box; points = F1 of precision
(share of predicted points within POINT_RADIUS of a reference point) and
recall (share of reference points within POINT_RADIUS of a prediction);
RoboPoint's references are samples of the target region. Precision alone was
gamed: the first run learned to answer with one safe point (4.6 -> 1.7 points
per Where2Place answer). Unparsable or truncated answers get 0.

Eval (greedy, `eval_vlm`'s loaders and scoring, first --eval-limit items per
task): refcoco_val, roborefit_testA/B, where2place (points in the free-space
mask, plus `n_pts`, points per answer), robopoint_heldout (the last RoboPoint
shard, never trained on; the training reward's F1, precision and recall), and
mmbench / pope as checks that other skills hold.

Top-level imports stay stdlib-only (plus eval_vlm and rollout, which are):
the grading pool's spawned processes import this module.
"""
import argparse
import glob
import json
import os
import random
import re
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "scripts", "vlm"))
sys.path.insert(0, ROOT)

import eval_vlm as ev  # noqa: E402
from rollout import Sampler, serve  # noqa: E402

EVAL_TASKS = ("refcoco_val", "roborefit_testA", "roborefit_testB", "where2place",
              "mmbench", "pope")
SPECIAL = re.compile(r"<\|[a-z_]+\|>")
POINT_RADIUS = 60.0  # 0-1000 grid, as eval_vlm's robot-tool scoring
HELDOUT = "robopoint_heldout"  # eval on the last RoboPoint shard (sorted name)


def points_prf(pts: list, ref: list, r: float = POINT_RADIUS) -> tuple[float, float, float]:
    """(precision, recall, F1) of predicted points against reference points."""
    if not pts or not ref:
        return 0.0, 0.0, 0.0
    p = ev._near(pts, ref, r)
    rc = ev._near(ref, pts, r)
    return p, rc, (2 * p * rc / (p + rc) if p + rc else 0.0)


def _namespaces() -> None:
    """Register `vlm` and `utils` as bare packages. Their __init__ files
    import the trainer (muonium, accelerate), which the vLLM env lacks;
    vlm.model, vlm.data and utils.chat don't need it."""
    for name in ("vlm", "utils"):
        if name not in sys.modules:
            m = types.ModuleType(name)
            m.__path__ = [os.path.join(ROOT, name)]
            sys.modules[name] = m


def _turns(meta: dict) -> list[tuple[str, str]]:
    """(user text, assistant answer) pairs of a single-image conversation."""
    msgs, out = meta["messages"], []
    for u, r in zip(msgs[::2], msgs[1::2], strict=False):
        c = u["content"]
        text = "".join(p["text"] for p in c if p["type"] == "text") if isinstance(c, list) else c
        out.append((text, r.get("content") or ""))
    return out


def items_of(src: str, meta: dict, jpgs: list[bytes], rng: random.Random) -> list[dict]:
    if len(jpgs) != 1:
        return []
    base = {"task": src, "images": jpgs}
    turns = _turns(meta)
    if src == "refcoco":  # up to 2 box turns per image
        out = []
        for k, (q, ans) in enumerate(turns):
            if ans.startswith("<box") and (b := ev.parse_box(ans)):
                out.append({**base, "id": f"{meta['id']}/{k}", "kind": "box", "text": q, "ref": b})
        rng.shuffle(out)
        return out[:2]
    q, ans = turns[0]
    if src == "roborefit":
        kind = "box" if ans.startswith("<box") else "point_in_box"
        return [{**base, "id": meta["id"], "kind": kind, "text": q, "ref": meta["box"]}]
    if src == "robopoint":
        pts = ev.parse_points(ans)
        return [{**base, "id": meta["id"], "kind": "points", "text": q, "ref": pts}] if pts else []
    raise ValueError(src)


def load_train(sources: list[str], n_per_source: int, seed: int) -> dict[str, list[dict]]:
    from vlm.data import iter_tar
    rng = random.Random(seed)
    out: dict[str, list[dict]] = {}
    for src in sources:
        files = sorted(glob.glob(os.path.join(ROOT, f"data/VLM/{src}/*.tar")))
        if src == "robopoint":
            files = files[:-1]  # the last shard is the held-out eval
        rng.shuffle(files)
        items: list[dict] = []
        for f in files:
            for meta, jpgs in iter_tar(f):
                items += items_of(src, meta, jpgs, rng)
            if len(items) >= 2 * n_per_source:
                break
        rng.shuffle(items)
        out[src] = items[:n_per_source]
    return out


def load_heldout(limit: int) -> list[dict]:
    """The first `limit` points items of the last RoboPoint shard."""
    from vlm.data import iter_tar
    f = max(glob.glob(os.path.join(ROOT, "data/VLM/robopoint/*.tar")))
    rng, out = random.Random(0), []
    for meta, jpgs in iter_tar(f):
        out += [{**it, "task": HELDOUT} for it in items_of("robopoint", meta, jpgs, rng)]
        if len(out) >= limit:
            break
    return out[:limit]


def _clean(text: str) -> str:
    return SPECIAL.sub("", text.split("</think>")[-1]).strip()


def score(job: tuple[str, object, str, bool]) -> tuple[float, bool]:
    """(reward, answer parsed) for one training answer. Runs in a pool process."""
    kind, ref, text, truncated = job
    body = _clean(text)
    if kind == "box":
        b = ev.parse_box(body) if "<box" in body else None
        ok = b is not None and b[2] > b[0] and b[3] > b[1]
        r = ev.iou(b, ref) if ok else 0.0  # pyright: ignore[reportArgumentType]
    else:
        pts = ev.parse_points(body)
        ok = bool(pts)
        if kind == "point_in_box":
            x1, y1, x2, y2 = ref  # pyright: ignore[reportGeneralTypeIssues]
            r = float(ok and x1 <= pts[0][0] <= x2 and y1 <= pts[0][1] <= y2)
        else:
            r = points_prf(pts, ref)[2] if ok else 0.0
    return (0.0 if truncated else float(r)), ok


def eval_score(job: tuple[dict, str]) -> dict:
    ex, pred = job
    body = _clean(pred)
    if ex.get("task") == HELDOUT:
        pts = ev.parse_points(body)
        p, r, f1 = points_prf(pts, ex["ref"])
        return {"f1": f1, "precision": p, "recall": r, "n_pts": len(pts)}
    s = ev.score(ex, body)
    if ex["kind"] == "pope":
        return {"acc": float(s["pred_yes"] == s["gt_yes"])}
    out = {k: v for k, v in s.items() if k in ("acc", "iou")}
    if ex["kind"] == "points":
        out["n_pts"] = len(ev.parse_points(body))
    return out



class VLMServer:
    def __init__(self, a):
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor
        self.pool = ProcessPoolExecutor(a.grade_procs, mp_context=mp.get_context("spawn"))
        _namespaces()
        import torch
        from safetensors.torch import load_file
        from transformers import AutoTokenizer
        from vllm import LLM

        from utils.chat import render_text
        from vlm.data import load_crop, to_chat
        from vlm.model import Projector, VisionTower

        self.torch, self.render, self.to_chat, self.load_crop = torch, render_text, to_chat, load_crop
        self.idx, self.nserv = map(int, a.server.split("/"))
        self.tok = AutoTokenizer.from_pretrained(a.model)
        t2i = self.tok.convert_tokens_to_ids
        self.stop = [t2i("<|im_end|>"), t2i("<|endoftext|>")]
        self.pad_id, self.start_id, self.end_id = (
            t2i("<|image_pad|>"), t2i("<|vision_start|>"), t2i("<|vision_end|>"))

        with open(os.path.join(a.vlm_ckpt, "vlm_config.json")) as f:
            cfg = json.load(f)

        def path(p: str) -> str:
            return p if os.path.isabs(p) else os.path.join(ROOT, p)

        sd = load_file(os.path.join(a.vlm_ckpt, "vlm_trainable.safetensors"))
        self.vision = VisionTower(path(cfg["siglip"]), path(cfg["dino"]))
        vis = {k[7:]: v for k, v in sd.items() if k.startswith("vision.")}
        if not set(vis) <= set(self.vision.state_dict()):
            # Newer transformers renamed DINOv2's attention (the vllm env's is newer).
            ren = {"attention.attention.query.": "attention.q_proj.",
                   "attention.attention.key.": "attention.k_proj.",
                   "attention.attention.value.": "attention.v_proj.",
                   "attention.output.dense.": "attention.o_proj."}
            for o, n in ren.items():
                vis = {k.replace(o, n): v for k, v in vis.items()}
        self.vision.load_state_dict(vis)
        d = sd["marker_emb_delta"].shape[1]
        self.proj = Projector(self.vision.out_dim, d)
        self.proj.load_state_dict({k[13:]: v for k, v in sd.items()
                                   if k.startswith("mm_projector.")})
        self.delta = sd["marker_emb_delta"].cuda().to(torch.bfloat16)
        for m in (self.vision, self.proj):
            m.to("cuda", torch.bfloat16).eval().requires_grad_(False)
        self.load_embeddings(os.path.join(a.model, "model.safetensors"))

        self.llm = LLM(model=a.model, dtype="bfloat16", max_model_len=a.max_model_len,
                       gpu_memory_utilization=a.gpu_mem, seed=a.seed + self.idx,
                       logprobs_mode="processed_logprobs", enable_prompt_embeds=True)
        mix = {k: float(v) for k, v in (kv.split("=") for kv in a.mix.split(","))}
        self.sampler = Sampler(load_train(list(mix), a.n_per_source, a.seed * 1000 + self.idx),
                               mix, a.seed * 1000 + self.idx)
        self.eval_tasks = {}
        for t in EVAL_TASKS:
            loader = ev.TASKS[t][0]
            items = [ex for _, ex in zip(range(a.eval_limit), loader(path(ev.BENCH)), strict=False)]
            self.eval_tasks[t] = items[self.idx::self.nserv]
        self.eval_tasks[HELDOUT] = load_heldout(a.eval_limit)[self.idx::self.nserv]

    def load_embeddings(self, weights: str) -> None:
        from safetensors import safe_open
        with safe_open(weights, "pt", device="cuda") as f:
            self.emb = f.get_tensor("tok_emb_table.weight").to(self.torch.bfloat16)

    def prompts(self, items: list[dict]) -> tuple[list[list[int]], list]:
        """Token ids and prompt embeddings [T, d] (CPU bf16) per item."""
        torch = self.torch
        ids_all = []
        for it in items:
            messages = it.get("messages") or ev._user(it["text"], len(it["images"]))
            text, _ = self.render(self.to_chat(messages, 144), it.get("tools"),
                                  add_generation_prompt=True)
            ids_all.append(self.tok(text, add_special_tokens=False).input_ids)
        crops = [self.load_crop(b) for it in items for b in it["images"]]
        feats = []
        with torch.no_grad():
            for i in range(0, len(crops), 32):
                pix = torch.stack(crops[i:i + 32]).cuda()
                feats.append(self.proj(self.vision(pix).to(torch.bfloat16), 144))
        img = torch.cat(feats) if feats else None
        embeds, k = [], 0
        for ids, it in zip(ids_all, items, strict=True):
            t = torch.tensor(ids, device="cuda")
            e = self.emb[t].clone()
            e[t == self.start_id] += self.delta[0]
            e[t == self.end_id] += self.delta[1]
            n_img = len(it["images"])
            pad = (t == self.pad_id).nonzero().squeeze(1)
            if pad.numel() != 144 * n_img:
                raise ValueError(f"{pad.numel()} image pads for {n_img} images")
            if n_img:
                e[pad] = img[k:k + n_img].reshape(-1, e.shape[1])  # pyright: ignore[reportOptionalSubscript]
            k += n_img
            embeds.append(e.cpu())
        return ids_all, embeds

    def rollout(self, cfg: dict) -> list[dict]:
        from vllm import SamplingParams
        draws = self.sampler.draw(cfg["n_prompts"])
        ids_all, embeds = self.prompts([it for _, it in draws])
        sp = SamplingParams(n=cfg["group_size"], temperature=cfg["temperature"],
                            top_p=cfg["top_p"], max_tokens=cfg["max_tokens"],
                            stop_token_ids=self.stop, skip_special_tokens=False, logprobs=0)
        outs = self.llm.generate([{"prompt_embeds": e} for e in embeds], sp, use_tqdm=False)
        groups, jobs = [], []
        for (task, it), ids, out in zip(draws, ids_all, outs, strict=True):
            resp = []
            for o in out.outputs:
                tids = list(o.token_ids)
                lps = [d[t].logprob for d, t in zip(o.logprobs, tids, strict=True)]
                trunc = o.finish_reason == "length"
                resp.append({"ids": tids, "logprobs": lps, "truncated": trunc})
                jobs.append((it["kind"], it["ref"], o.text, trunc))
            groups.append({"task": task, "id": it["id"], "prompt_ids": ids,
                           "images": it["images"], "image_tokens": [144] * len(it["images"]),
                           "responses": resp})
        scores = iter(self.pool.map(score, jobs, chunksize=8))
        for g in groups:
            for r in g["responses"]:
                r["reward"], r["format"] = next(scores)
        return groups

    def evaluate(self, cfg: dict) -> dict:
        from vllm import SamplingParams
        res = {}
        for task, items in self.eval_tasks.items():
            if not items:
                continue
            max_tokens = 256 if task == HELDOUT else ev.TASKS[task][1]
            sp = SamplingParams(temperature=0.0, max_tokens=max_tokens,
                                stop_token_ids=self.stop, skip_special_tokens=False)
            _, embeds = self.prompts(items)
            outs = self.llm.generate([{"prompt_embeds": e} for e in embeds], sp, use_tqdm=False)
            sc = list(self.pool.map(eval_score, [(ex, o.outputs[0].text)
                                                 for ex, o in zip(items, outs, strict=True)],
                                    chunksize=8))
            tot = {"n": len(items)}
            for s in sc:
                for k, v in s.items():
                    tot[k] = tot.get(k, 0.0) + v
            res[task] = tot
        return res

    def reload(self, path: str) -> None:
        self.llm.collective_rpc("reload_weights", kwargs={"weights_path": path})
        self.llm.reset_prefix_cache()
        self.load_embeddings(os.path.join(path, "model.safetensors"))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="vLLM folder of the VLM's LLM (convert.py)")
    p.add_argument("--vlm-ckpt", required=True, help="VLM checkpoint (vision side)")
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--server", default="0/1", help="index/count, for the eval-set shard")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--mix", default="refcoco=0.4,roborefit=0.3,robopoint=0.3")
    p.add_argument("--n-per-source", type=int, default=20000)
    p.add_argument("--eval-limit", type=int, default=1000)
    p.add_argument("--gpu-mem", type=float, default=0.7)
    p.add_argument("--max-model-len", type=int, default=4096)
    p.add_argument("--grade-procs", type=int, default=16)
    a = p.parse_args()
    serve(VLMServer(a), a.port)


if __name__ == "__main__":
    main()
