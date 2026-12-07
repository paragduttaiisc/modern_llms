"""VLM benchmarks: greedy generation with `vlm.generate` and small scorers.

lmms-eval isn't used: its model adapters expect HF processor-style models,
and our scorers are a few lines each. Prompts follow the LLaVA conventions,
and grounding/pointing prompts use the formats the model was trained on
(0-1000 grid `<box>` / `<point(s)>` tags, see scripts/vlm/convert_vlm.py).

Tasks (data in `--bench-dir`, downloaded parquet/jsonl from the HF hub; held-out
shards in data/VLM/val):
  - `mmmu` (MMMU val, 900), `mmbench` (MMBench en dev, 4.3k; plain accuracy,
    not CircularEval), `scienceqa` (ScienceQA-IMG test, 2k), `cvbench`
    (CV-Bench 2D + 3D, 2.6k): multiple choice, scored by the answer letter.
  - `textvqa` (val, 5k; VQA accuracy), `chartqa` (test, 2.5k; relaxed
    accuracy), `docvqa` (val, 5.3k; ANLS), `ocrbench` (1k; score out of 1000).
  - `pope` (9k; accuracy and F1 per split: random, popular, adversarial).
  - `refcoco_val` / `refcoco_testA` / `refcoco_testB`: referring expression
    -> box, accuracy at IoU >= 0.5.
  - `where2place` (100): free-space pointing, the share of predicted points
    inside the target mask (RoboPoint's metric).
  - Robotics: `erqa` (400, MCQ), `embspatial` (EmbSpatial-Bench, 3.6k, MCQ),
    `robospatial` (RoboSpatial-Home, 350: yes/no, and points in free space
    scored by the mask).
  - Held-out task accuracy from converted shards in data/VLM/val
    (`_shard_task`): `robovqa_val` and `sharerobot_planning_val` (stage 2
    val shards; token F1 and exact match), `robo2vlm_test` (letter),
    `roborefit_testA/B` (IoU >= 0.5), `erqa_val` (F1/EM) and
    `robot_tools_val` (tool calls: `name_acc` and argument accuracy).

Every image is squashed to a 384x384 crop, as in training, so documents and
charts are read at low resolution.

**Overlap with training** (see `scripts/vlm/image_overlap.py`):
  - `<task>_clean_*`: RefCOCO examples whose COCO image has no grounding
    annotation in training (RefCOCO-family train splits, VG; RefCOCOg's
    train split holds ~61-65% of RefCOCO's val/test images), and POPE
    examples whose image is in none of our COCO-based sources (by COCO id).
  - `imgclean_<metric>`: the metrics without the examples whose image was
    found in the training shards by perceptual hash, when
    `<bench-dir>/image_overlap.json` exists.

    python scripts/vlm/eval_vlm.py --ckpt=models/VLM-Stage2/checkpoint-10000 \\
        --gpus=0,1,2,3,4,5,6,7 --output=.../vlm_bench.json
    python scripts/vlm/eval_vlm.py --ckpt=... --tasks=pope,mmmu --limit=16

`--gpus` starts one shard per GPU (every N-th example of every task); each
writes per-example predictions as JSONL next to `--output`, and the parent
scores the union. Finished shards are kept and reused on a rerun;
`--merge-only` (with the same `--gpus`) just rescores them.
The JSON has `vlm_metrics`, which `scripts/eval_harness.py --log-results`
logs to WandB as `eval/vlm_<metric>`.
"""
import argparse
import ast
import glob
import io
import json
import os
import re
import string
import subprocess
import sys
import time
from collections import Counter, defaultdict

sys.path.insert(0, os.getcwd())

BENCH = "data/VLM/bench"
MC_SUFFIX = "Answer with the option's letter from the given choices directly."
SHORT_SUFFIX = "Answer the question using a single word or phrase."
LETTERS = string.ascii_uppercase


# ---------------------------------------------------------------- loaders
def _rows(pattern: str):
    import pyarrow.parquet as pq
    for f in sorted(glob.glob(pattern)):
        yield from pq.read_table(f).to_pylist()


def _img(x) -> bytes:
    return x["bytes"] if isinstance(x, dict) else x


def _user(text: str, n_images: int) -> list[dict]:
    parts = [{"type": "image", "index": i} for i in range(n_images)]
    return [{"role": "user", "content": parts + [{"type": "text", "text": text}]}]


def _mc_text(question: str, options: list[str], hint: str = "") -> str:
    q = (f"Hint: {hint}\n" if hint else "") + question
    return q + "\n" + "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(options)) \
        + "\n" + MC_SUFFIX


def load_mmmu(d):
    for r in _rows(f"{d}/MMMU/data/validation-*.parquet"):
        imgs = [_img(r[f"image_{k}"]) for k in range(1, 8) if r.get(f"image_{k}")]
        opts = ast.literal_eval(r["options"]) if r["options"] else []
        if r["question_type"] == "multiple-choice" and opts:
            text, kind = _mc_text(r["question"], opts), "mc"
        else:
            text, kind = r["question"] + "\n" + SHORT_SUFFIX, "open"
        yield {"id": r["id"], "images": imgs, "text": text, "kind": kind, "answer": r["answer"],
                   "options": opts, "group": r["id"].split("_")[1] if "_" in r["id"] else ""}


def load_mmbench(d):
    for r in _rows(f"{d}/MMBench/en/dev-*.parquet"):
        opts = [r[c] for c in "ABCD" if r.get(c) and str(r[c]) != "nan"]
        hint = r["hint"] if r.get("hint") and str(r["hint"]) != "nan" else ""
        yield {"id": str(r["index"]), "images": [_img(r["image"])],
                   "text": _mc_text(r["question"], opts, hint), "kind": "mc",
                   "answer": r["answer"], "options": opts, "group": r.get("category", "")}


def load_scienceqa(d):
    for i, r in enumerate(_rows(f"{d}/ScienceQA/ScienceQA-IMG/test-*.parquet")):
        if not r.get("image"):
            continue
        yield {"id": str(i), "images": [_img(r["image"])],
                   "text": _mc_text(r["question"], r["choices"], r.get("hint") or ""),
                   "kind": "mc", "answer": LETTERS[r["answer"]], "options": r["choices"],
                   "group": r.get("subject", "")}


def load_cvbench(d):
    for name in ("test_2d", "test_3d"):
        for r in _rows(f"{d}/CV-Bench/{name}.parquet"):
            yield {"id": f"{name}_{r['idx']}", "images": [_img(r["image"])],
                       "text": _mc_text(r["question"], r["choices"]), "kind": "mc",
                       "answer": r["answer"].strip("()"), "options": r["choices"],
                       "group": f"{r['type']}_{r['task']}"}


def load_textvqa(d):
    for r in _rows(f"{d}/textvqa/data/validation-*.parquet"):
        yield {"id": str(r["question_id"]), "images": [_img(r["image"])],
                   "text": r["question"] + "\n" + SHORT_SUFFIX, "kind": "vqa",
                   "answers": r["answers"]}


def load_chartqa(d):
    for i, r in enumerate(_rows(f"{d}/ChartQA/data/test-*.parquet")):
        yield {"id": str(i), "images": [_img(r["image"])],
                   "text": r["question"] + "\n" + SHORT_SUFFIX, "kind": "relaxed",
                   "answers": [r["answer"]], "group": r.get("type", "")}


def load_docvqa(d):
    for r in _rows(f"{d}/DocVQA/DocVQA/validation-*.parquet"):
        yield {"id": str(r["questionId"]), "images": [_img(r["image"])],
                   "text": r["question"] + "\n" + SHORT_SUFFIX, "kind": "anls",
                   "answers": r["answers"]}


def load_ocrbench(d):
    for i, r in enumerate(_rows(f"{d}/OCRBench/data/test-*.parquet")):
        ans = r["answer"] if isinstance(r["answer"], list) else [r["answer"]]
        yield {"id": str(i), "images": [_img(r["image"])], "text": r["question"],
                   "kind": "ocrbench", "answers": ans, "group": r.get("question_type", "")}


def _coco_seen(d) -> set[int]:
    """COCO image ids that appear in any of our training sources: the
    RefCOCO family's train splits, VG, OneVision's ShareGPT4V-COCO and
    LLaVA-CoT's COCO images (302 of POPE's 500 images)."""
    path = f"{d}/coco_seen_ids.json"
    if not os.path.exists(path):
        return set()
    with open(path) as f:
        return set(json.load(f))


def load_pope(d):
    seen = _coco_seen(d)
    for r in _rows(f"{d}/POPE/data/test-*.parquet"):
        coco_id = int(r["image_source"].split("_")[-1])  # COCO_val2014_<id>
        yield {"id": f"{r['category']}_{r['question_id']}", "images": [_img(r["image"])],
               "text": r["question"] + "\n" + SHORT_SUFFIX, "kind": "pope",
               "answer": r["answer"].strip().lower(), "group": r["category"],
               "subset": "seen" if coco_id in seen else "clean"}


def _train_coco_ids(d) -> set[int]:
    """COCO image ids with grounding annotations in our training data: the
    RefCOCO/RefCOCO+/RefCOCOg train splits and Visual Genome's COCO images.
    RefCOCOg's (umd) split is not image-disjoint from RefCOCO's (unc), so
    ~61-65% of RefCOCO val/test images are in RefCOCOg train; with VG, ~77%.
    The id lists come from the raw parquet / VG image_data.json."""
    path = f"{d}/refcoco_image_ids.json"
    if not os.path.exists(path):
        return set()
    with open(path) as f:
        ids = json.load(f)
    out = set().union(*[set(v) for k, v in ids.items() if k.endswith("|train")])
    vg = f"{d}/vg_coco_ids.json"
    if os.path.exists(vg):
        with open(vg) as f:
            out |= set(json.load(f))
    return out


def _refcoco(split):
    def load(d):
        from PIL import Image
        seen = _train_coco_ids(d)
        for r in _rows(f"{d}/RefCOCO/data/{split}-*.parquet"):
            img = _img(r["image"])
            w, h = Image.open(io.BytesIO(img)).size
            x, y, bw, bh = r["bbox"]
            sents = r["answer"] if isinstance(r["answer"], list) else [r["answer"]]
            coco_id = int(r["file_name"].split("_")[2])  # COCO_train2014_<id>_<ann>.jpg
            yield {"id": str(r["question_id"]), "images": [img],
                   "text": f"Give the bounding box of {sents[0].strip()}.", "kind": "box",
                   "box": [1000 * x / w, 1000 * y / h, 1000 * (x + bw) / w,
                           1000 * (y + bh) / h],
                   "subset": "seen" if coco_id in seen else "clean"}
    return load


ROBOPOINT_FORMAT_RE = re.compile(r"\s*Your answer should be formatted as a list of tuples.*$",
                                 re.DOTALL)


def _mask_path(base: str, image: str) -> str:
    stem = image.rsplit(".", 1)[0]
    png = f"{base}/masks/{stem}.png"  # lossless when present
    return png if os.path.exists(png) else f"{base}/masks/{stem}.jpg"


def load_where2place(d):
    """Free-space pointing; category "seen"/"unseen" (relation types seen in
    RoboPoint's training data, which ours includes)."""
    base = f"{d}/where2place"
    with open(f"{base}/point_questions.jsonl") as f:
        rows = [json.loads(line) for line in f]
    for r in rows:
        with open(f"{base}/images/{r['image']}", "rb") as im:
            img = im.read()
        q = ROBOPOINT_FORMAT_RE.sub("", r["text"]).strip() + " Answer with points."
        yield {"id": str(r["question_id"]), "images": [img], "text": q, "kind": "points",
               "mask": _mask_path(base, r["image"]),
               "group": r.get("category", "")}


def load_erqa(d):
    """ERQA (Google's embodied reasoning QA, 400): multiple choice with the
    choices inside the question; images first, in order."""
    for r in _rows(f"{d}/ERQA/data/test-*.parquet"):
        imgs = [_img(x) for x in r["images"]]
        q = r["question"].strip() + "\n" + MC_SUFFIX
        n = len(re.findall(r"(?:^|\s)([A-H])\.\s", r["question"]))
        yield {"id": r["question_id"], "images": imgs, "text": q, "kind": "mc",
               "answer": r["answer"].strip(), "options": ["x"] * max(n, 4),
               "group": r.get("question_type", "")}


def load_robospatial(d):
    """RoboSpatial-Home (350): spatial configuration and compatibility
    (yes/no) and context (points in free space, scored by the mask)."""
    for i, r in enumerate(_rows(f"{d}/RoboSpatial-Home/data/*.parquet")):
        img, cat = _img(r["img"]), r["category"]
        k = f"{cat}_{i}"
        if cat == "context":
            q = ROBOPOINT_FORMAT_RE.sub("", r["question"]).strip() + " Answer with points."
            yield {"id": k, "images": [img], "text": q, "kind": "points",
                   "mask": _img(r["mask"]), "group": cat}
        else:
            yield {"id": k, "images": [img], "text": r["question"], "kind": "yesno",
                   "answer": r["answer"].strip().lower(), "group": cat}


def load_embspatial(d):
    """EmbSpatial-Bench (3.6k): egocentric spatial relations, 4 options."""
    for r in _rows(f"{d}/EmbSpatial-Bench/data/test-*.parquet"):
        opts = r["answer_options"]
        opts = ast.literal_eval(opts) if isinstance(opts, str) else opts
        yield {"id": str(r["question_id"]), "images": [_img(r["image"])],
               "text": _mc_text(r["question"], opts), "kind": "mc",
               "answer": LETTERS[int(r["answer"])], "options": opts,
               "group": r.get("relation", "")}


VAL_DIR = "data/VLM/val"


def _shard_task(src: str, kind: str):
    """Held-out converted shards (data/VLM/val/<src>, made by convert_vlm.py
    and held out of training): the user turn and images as trained, scored
    against the reference answer. Kinds: mc (letter), box (IoU >= 0.5),
    tools (robot tool calls), text (token F1 and exact match)."""
    def load(d):
        from vlm.data import iter_tar
        val = os.path.join(os.path.dirname(os.path.abspath(d)), "val") \
            if not os.path.isdir(VAL_DIR) else VAL_DIR
        for f in sorted(glob.glob(f"{val}/{src}/*.tar")):
            for meta, jpgs in iter_tar(f):
                ref = meta["messages"][1]
                ex = {"id": meta["id"], "images": jpgs, "kind": kind,
                      "messages": [meta["messages"][0]], "tools": meta.get("tools"),
                      "group": meta.get("task") or ""}
                if kind == "mc":
                    ex.update(answer=meta.get("answer") or ref["content"].strip()[:1],
                              options=["x"] * 8)
                elif kind == "box":
                    ex["box"] = meta["box"]
                elif kind == "tools":
                    ex["calls"] = ref.get("tool_calls") or []
                    ex["group"] = meta.get("orig_source", "")
                else:
                    ex["answer"] = ref["content"]
                yield ex
    return load


TASKS = {
    "mmmu": (load_mmmu, 32), "mmbench": (load_mmbench, 8),
    "scienceqa": (load_scienceqa, 8), "cvbench": (load_cvbench, 8),
    "textvqa": (load_textvqa, 24), "chartqa": (load_chartqa, 24),
    "docvqa": (load_docvqa, 32), "ocrbench": (load_ocrbench, 48),
    "pope": (load_pope, 8),
    "refcoco_val": (_refcoco("val"), 64), "refcoco_testA": (_refcoco("testA"), 64),
    "refcoco_testB": (_refcoco("testB"), 64),
    "where2place": (load_where2place, 160),
    # Robotics benchmarks
    "erqa": (load_erqa, 16), "robospatial": (load_robospatial, 160),
    "embspatial": (load_embspatial, 8),
    # Held-out task accuracy (stage 2 val shards and stage 3 held-out sets)
    "robovqa_val": (_shard_task("cosmos_robovqa", "text"), 128),
    "sharerobot_planning_val": (_shard_task("sharerobot_planning", "text"), 64),
    "robo2vlm_test": (_shard_task("robo2vlm_test", "mc"), 8),
    "roborefit_testA": (_shard_task("roborefit_testA", "box"), 64),
    "roborefit_testB": (_shard_task("roborefit_testB", "box"), 64),
    "erqa_val": (_shard_task("erqa_val", "text"), 64),
    "robot_tools_val": (_shard_task("robot_tools_val", "tools"), 256),
}


# ---------------------------------------------------------------- scorers
def mc_letter(pred: str, options: list[str]) -> str:
    p = pred.strip()
    m = re.match(r"^\(?([A-Z])(?:[\).:\s]|$)", p)
    if m:
        return m.group(1)
    m = re.search(r"\b([A-Z])\b", p)
    if m and LETTERS.index(m.group(1)) < max(len(options), 1):
        return m.group(1)
    for i, o in enumerate(options):  # the option text itself
        if str(o).strip().lower() == p.lower():
            return LETTERS[i]
    return ""


_ARTICLES = re.compile(r"\b(a|an|the)\b")
_PUNCT = re.compile(r"[^\w\s]")


def norm(s: str) -> str:
    s = s.lower().strip().rstrip(".")
    s = _PUNCT.sub("", s)
    return " ".join(_ARTICLES.sub(" ", s).split())


def vqa_acc(pred: str, answers: list[str]) -> float:
    """The VQA metric: mean over leave-one-out subsets of min(1, matches/3)."""
    p, gts = norm(pred), [norm(a) for a in answers]
    accs = []
    for i in range(len(gts)):
        others = gts[:i] + gts[i + 1:]
        accs.append(min(1.0, sum(g == p for g in others) / 3))
    return sum(accs) / len(accs)


def strip_period(pred: str) -> str:
    """The model ends short answers with a period ("103.7.", "0.28.")."""
    p = pred.strip()
    return p[:-1].rstrip() if p.endswith(".") else p


def relaxed(pred: str, answers: list[str]) -> float:
    pred = strip_period(pred)

    def num(s):
        try:
            return float(s.strip().rstrip("%").replace(",", ""))
        except ValueError:
            return None
    for a in answers:
        pa, pp = num(a), num(pred)
        if pa is not None and pp is not None:
            if (pa == 0 and pp == 0) or (pa != 0 and abs(pp - pa) / abs(pa) <= 0.05):
                return 1.0
        elif norm(pred) == norm(a):
            return 1.0
    return 0.0


def anls(pred: str, answers: list[str], tau: float = 0.5) -> float:
    def lev(a, b):
        prev = list(range(len(b) + 1))
        for i, ca in enumerate(a, 1):
            cur = [i]
            for j, cb in enumerate(b, 1):
                cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
            prev = cur
        return prev[-1]
    best = 0.0
    p = " ".join(strip_period(pred).lower().split())
    for a in answers:
        a = " ".join(a.lower().split())
        d = lev(p, a) / max(len(p), len(a), 1)
        best = max(best, 1 - d if d < tau else 0.0)
    return best


def ocrbench(pred: str, answers: list[str], qtype: str) -> float:
    p = pred.lower().strip()
    for a in answers:
        a = str(a).lower().strip()
        if qtype == "Handwritten Mathematical Expression Recognition":
            if a.replace(" ", "") in p.replace(" ", ""):
                return 1.0
        elif a in p:
            return 1.0
    return 0.0


_NUM = re.compile(r'(?:x\d*|y\d*)="(\d+)"')


def parse_box(pred: str):
    m = re.search(r'x1="(\d+)"\s+y1="(\d+)"\s+x2="(\d+)"\s+y2="(\d+)"', pred)
    if m:
        return [float(v) for v in m.groups()]
    nums = re.findall(r"\d+(?:\.\d+)?", pred)
    return [float(v) for v in nums[:4]] if len(nums) >= 4 else None


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def parse_points(pred: str) -> list[tuple[float, float]]:
    xs = [float(v) for v in re.findall(r'x\d*="(\d+)"', pred)]
    ys = [float(v) for v in re.findall(r'y\d*="(\d+)"', pred)]
    return list(zip(xs, ys))


def points_in_mask(pred: str, mask) -> float:
    """Share of predicted points (0-1000 grid) inside the mask (a path or
    encoded image bytes)."""
    import numpy as np
    from PIL import Image
    pts = parse_points(pred)
    if not pts:
        return 0.0
    src = io.BytesIO(mask) if isinstance(mask, bytes) else mask
    m = np.asarray(Image.open(src).convert("L")) > 127
    h, w = m.shape
    inside = [m[min(h - 1, int(y / 1000 * h)), min(w - 1, int(x / 1000 * w))]
              for x, y in pts]
    return float(np.mean(inside))


def token_f1(pred: str, ref: str) -> float:
    p, r = norm(pred).split(), norm(ref).split()
    common = sum((Counter(p) & Counter(r)).values())
    if not p or not r or not common:
        return float(p == r)
    prec, rec = common / len(p), common / len(r)
    return 2 * prec * rec / (prec + rec)


_TOOL_CALL = re.compile(r"<\|tool_start\|>(.*?)<\|tool_end\|>", re.DOTALL)


def parse_tool_calls(pred: str) -> list[dict]:
    out = []
    for c in _TOOL_CALL.findall(pred):
        try:
            j = json.loads(c)
        except json.JSONDecodeError:
            continue
        if isinstance(j, dict):
            out.append(j)
    return out


def _near(pts, ref, r: float = 60.0) -> float:
    """Share of predicted points within r (0-1000 grid) of a reference point."""
    if not pts:
        return 0.0
    ok = [any((x - a) ** 2 + (y - b) ** 2 <= r * r for a, b in ref) for x, y in pts]
    return sum(ok) / len(ok)


def tool_score(pred: str, ref: list[dict]) -> dict:
    """Robot tool calls vs the reference: `name_acc` (same tool names in
    order) and `acc`: execute_action sequences match exactly (normalized
    text); grasp_region IoU >= 0.5; point_to / follow_trajectory: share of
    points within 60 (of 1000) of a reference point."""
    calls = parse_tool_calls(pred)
    names_ok = [c.get("name") for c in calls] == [c["name"] for c in ref]
    out = {"name_acc": float(names_ok), "acc": 0.0}
    if not names_ok or not ref:
        return out
    kind = ref[0]["name"]
    args = [c.get("arguments") or {} for c in calls]
    try:
        if kind == "execute_action":
            out["acc"] = float(all(norm(str(a.get("action", ""))) == norm(r["arguments"]["action"])
                                   for a, r in zip(args, ref)))
        elif kind == "grasp_region":
            out["acc"] = float(iou([float(v) for v in args[0]["box"]],
                                   [float(v) for v in ref[0]["arguments"]["box"]]) >= 0.5)
        else:
            out["acc"] = _near([tuple(map(float, p)) for p in args[0]["points"]],
                               [tuple(p) for p in ref[0]["arguments"]["points"]])
    except (KeyError, TypeError, ValueError, IndexError):
        out["acc"] = 0.0
    return out


def score(ex: dict, pred: str) -> dict:
    k = ex["kind"]
    if k == "yesno":
        return {"acc": float(norm(pred).startswith(ex["answer"]))}
    if k == "text":
        return {"f1": token_f1(pred, ex["answer"]),
                "em": float(norm(pred) == norm(ex["answer"]))}
    if k == "tools":
        return tool_score(pred, ex["calls"])
    if k == "mc":
        return {"acc": float(mc_letter(pred, ex["options"]) == ex["answer"])}
    if k == "open":
        return {"acc": float(norm(pred) == norm(str(ex["answer"]))
                             or norm(str(ex["answer"])) in norm(pred).split())}
    if k == "vqa":
        return {"acc": vqa_acc(pred, ex["answers"])}
    if k == "relaxed":
        return {"acc": relaxed(pred, ex["answers"])}
    if k == "anls":
        return {"anls": anls(pred, ex["answers"])}
    if k == "ocrbench":
        return {"acc": ocrbench(pred, ex["answers"], ex.get("group", ""))}
    if k == "pope":
        p = norm(pred)
        return {"pred_yes": float(p.startswith("yes")), "gt_yes": float(ex["answer"] == "yes")}
    if k == "box":
        b = parse_box(pred)
        return {"acc": float(b is not None and iou(b, ex["box"]) >= 0.5),
                "iou": iou(b, ex["box"]) if b else 0.0}
    if k == "points":
        return {"acc": points_in_mask(pred, ex["mask"])}
    raise ValueError(k)


def aggregate(task: str, recs: list[dict]) -> dict[str, float]:
    out: dict[str, float] = {}
    if not recs:
        return out
    if task == "pope":
        by = defaultdict(list)
        for r in recs:
            by[r["group"]].append(r)
        f1s, accs = [], []
        for g, rs in sorted(by.items()):
            tp = sum(r["pred_yes"] * r["gt_yes"] for r in rs)
            fp = sum(r["pred_yes"] * (1 - r["gt_yes"]) for r in rs)
            fn = sum((1 - r["pred_yes"]) * r["gt_yes"] for r in rs)
            acc = sum(r["pred_yes"] == r["gt_yes"] for r in rs) / len(rs)
            f1 = 2 * tp / max(2 * tp + fp + fn, 1)
            out[f"pope_{g}_acc"], out[f"pope_{g}_f1"] = acc, f1
            out[f"pope_{g}_yes_ratio"] = sum(r["pred_yes"] for r in rs) / len(rs)
            f1s.append(f1)
            accs.append(acc)
        out["pope_f1"], out["pope_acc"] = sum(f1s) / len(f1s), sum(accs) / len(accs)
        clean = [r for r in recs if r.get("subset") == "clean"]
        if clean:  # images in none of our training sources
            out["pope_clean_acc"] = sum(r["pred_yes"] == r["gt_yes"] for r in clean) / len(clean)
            out["pope_clean_n"] = float(len(clean))
        return out
    key = "anls" if task == "docvqa" else "f1" if "f1" in recs[0] else "acc"
    if "em" in recs[0]:
        out[f"{task}_em"] = sum(r["em"] for r in recs) / len(recs)
    if "name_acc" in recs[0]:
        out[f"{task}_name_acc"] = sum(r["name_acc"] for r in recs) / len(recs)
    out[f"{task}_{key}"] = sum(r[key] for r in recs) / len(recs)
    if task == "ocrbench":
        out["ocrbench_score"] = sum(r["acc"] for r in recs)
    if task in ("chartqa", "cvbench", "where2place", "erqa", "robospatial", "embspatial",
                "robo2vlm_test", "sharerobot_planning_val", "robot_tools_val"):
        by = defaultdict(list)
        for r in recs:
            by[r["group"].split("_")[0] if task == "cvbench" else r["group"]].append(r[key])
        for g, v in sorted(by.items()):
            if g:
                out[f"{task}_{g}_{key}"] = sum(v) / len(v)
    if task.startswith("refcoco"):
        out[f"{task}_miou"] = sum(r["iou"] for r in recs) / len(recs)
        clean = [r["acc"] for r in recs if r.get("subset") == "clean"]
        if clean:  # images without grounding annotations in our training data
            out[f"{task}_clean_acc"] = sum(clean) / len(clean)
            out[f"{task}_clean_n"] = float(len(clean))
    return out


# ---------------------------------------------------------------- running
def run_shard(args, shard: int, n_shards: int, path: str) -> None:
    import torch

    from vlm.generate import generate, load_vlm
    done = set()
    if os.path.exists(path):
        with open(path) as f:
            done = {(r["task"], r["id"]) for r in map(json.loads, f)}
    vlm, tok = load_vlm(args.ckpt, "cuda")
    with open(path, "a") as f:
        for task in args.tasks.split(","):
            loader, max_new = TASKS[task]
            exs = [ex for i, ex in enumerate(loader(args.bench_dir))
                   if (args.limit is None or i < args.limit) and i % n_shards == shard]
            exs = [ex for ex in exs if (task, ex["id"]) not in done]
            t0 = time.time()
            for b in range(0, len(exs), args.batch_size):
                batch = exs[b:b + args.batch_size]
                items = [(ex.get("messages") or _user(ex["text"], len(ex["images"])),
                          ex["images"], ex.get("tools")) for ex in batch]
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    preds = generate(vlm, tok, items, max_new_tokens=max_new)
                for ex, pred in zip(batch, preds):
                    rec = {"task": task, "id": ex["id"], "group": ex.get("group", ""),
                           "subset": ex.get("subset", ""),
                           "pred": pred, **score(ex, pred)}
                    f.write(json.dumps(rec) + "\n")
                f.flush()
            print(f"[shard {shard}] {task}: {len(exs)} in {time.time() - t0:.0f}s", flush=True)


def merge(args, paths: list[str]) -> dict:
    by_task = defaultdict(dict)
    for p in paths:
        with open(p) as f:
            for r in map(json.loads, f):
                by_task[r["task"]][r["id"]] = r
    overlap = {}
    path = os.path.join(args.bench_dir, "image_overlap.json")
    if os.path.exists(path):  # scripts/vlm/image_overlap.py
        with open(path) as f:
            overlap = json.load(f)
    metrics, counts = {}, {}
    for task in args.tasks.split(","):
        recs = list(by_task[task].values())
        counts[task] = len(recs)
        metrics.update(aggregate(task, recs))
        seen = set(overlap.get(task, {}).get("ids", []))
        if seen:  # the same metrics without examples whose image is in training
            clean = [r for r in recs if r["id"] not in seen]
            counts[f"{task}_imgclean"] = len(clean)
            metrics.update({f"imgclean_{k}": v for k, v in aggregate(task, clean).items()
                            if "_clean_" not in k})
    refs = [metrics[f"refcoco_{s}_acc"] for s in ("val", "testA", "testB")
            if f"refcoco_{s}_acc" in metrics]
    if refs:
        metrics["refcoco_acc"] = sum(refs) / len(refs)
    return {"vlm_metrics": metrics, "counts": counts, "ckpt": args.ckpt}


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--ckpt", required=True)
    p.add_argument("--tasks", default=",".join(TASKS))
    p.add_argument("--bench-dir", default=BENCH)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--limit", type=int, default=None, help="first N examples per task")
    p.add_argument("--gpus", default=None, help="e.g. 0,1,2,3: one shard per GPU")
    p.add_argument("--shard", default=None, help="i/N (internal)")
    p.add_argument("--output", default=None)
    p.add_argument("--merge-only", action="store_true",
                   help="only rescore the saved shard predictions (e.g. after image_overlap.py)")
    args = p.parse_args()
    out = args.output or os.path.join(args.ckpt, "eval", "vlm_bench.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    stem = out.removesuffix(".json")
    if args.shard:
        i, n = map(int, args.shard.split("/"))
        run_shard(args, i, n, f"{stem}.shard{i}of{n}.jsonl")
        return
    gpus = args.gpus.split(",") if args.gpus else [None]
    n = len(gpus)
    procs = []
    if args.merge_only:
        gpus = []
    for i, g in enumerate(gpus):
        env = dict(os.environ)
        if g is not None:
            env["CUDA_VISIBLE_DEVICES"] = g
        cmd = [sys.executable, __file__, *sys.argv[1:], f"--shard={i}/{n}", f"--output={out}"]
        cmd = [c for c in cmd if not c.startswith("--gpus")]
        procs.append(subprocess.Popen(cmd, env=env))
    if any(pr.wait() for pr in procs):
        raise SystemExit("a shard failed; rerun to redo only the missing examples")
    res = merge(args, [f"{stem}.shard{i}of{n}.jsonl" for i in range(n)])
    with open(out, "w") as f:
        json.dump(res, f, indent=1)
    for k, v in res["vlm_metrics"].items():
        print(f"{k:34s} {v:.4f}")
    print(json.dumps(res["counts"]))


if __name__ == "__main__":
    main()
