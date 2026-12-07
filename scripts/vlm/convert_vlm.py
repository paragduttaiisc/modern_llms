#!/usr/bin/env python
"""Convert raw VLM sources into WebDataset shards in the SFT chat format.

Usage: convert_vlm.py <source> [--workers N] [--limit-chunks K] [--out DIR]

Each sample in a shard is `<key>.json` plus `<key>.<i>.jpg` for its images:

    {"id": ..., "source": ..., "task": ...,
     "images": [{"label": str | None}, ...],       # one entry per <key>.<i>.jpg
     "enable_thinking": false,
     "messages": [                                  # utils/chat.py schema, plus
       {"role": "user", "content": [                # list content with image parts
          {"type": "image", "index": 0},
          {"type": "text", "text": "..."}]},
       {"role": "assistant", "content": "...", "reasoning_content": "..."}, ...]}

- **Text is not tokenized here:** the VLM data loader renders it with
  `utils/chat.py` (plus image blocks), so a tokenizer or template change
  needs no reconversion.
- **Images:** RGB JPEG, quality 90, longest side at most 768 px (LLaVA-Video frames: 384 px).
- **Coordinates:** integers on a 0-1000 grid, relative to the image:
  `<point x="512" y="307">cup</point>`, `<points x1=".." y1=".." x2=".." ...>cups</points>`
  and `<box x1=".." y1=".." x2=".." y2="..">cup</box>`.
- **Output:** `<out>/<source>/<source>-<chunk>-<n>.tar` (~5,000 samples or
  1 GB each), `<chunk>.done` markers so a rerun resumes, then `stats.json`
  and `DONE`.
- **Not done here:** n-gram decontamination against eval questions and
  benchmark-image dedup run when the training mix is assembled.
"""
import argparse
import glob
import hashlib
import http.client
import io
import json
import os
import random
import re
import sys
import tarfile
import time
import urllib.request
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool

from PIL import Image, ImageDraw

Image.MAX_IMAGE_PIXELS = 200_000_000
RAW = "/data3/parag/vlm/raw"
OUT = "/data3/parag/vlm/shards"
MAX_SIDE = 768
VIDEO_SIDE = 384  # LLaVA-Video frames (many per sample, never tiled)
# Same pattern as utils/chat.py SPECIAL_RE: such text would become special tokens
SPECIAL_RE = re.compile(r"<\|[a-z_0-9]+\|>|</?think>")


# Errors that bad source data raises (corrupt or truncated images, archives
# and videos, missing members, dead links): such samples are skipped.
BAD_DATA = (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile, tarfile.TarError,
            Image.DecompressionBombError, http.client.HTTPException)


def load_json(path: str):
    with open(path) as f:
        return json.load(f)


def read_bytes(path: str) -> bytes:
    with open(path, "rb") as f:
        return f.read()


# ---------------------------------------------------------------- utilities

def encode_image(src, max_side: int = MAX_SIDE) -> tuple[bytes, int, int]:
    """JPEG bytes (longest side <= max_side) and the ORIGINAL width/height."""
    img = src if isinstance(src, Image.Image) else Image.open(io.BytesIO(src))
    w, h = img.size
    if img.format == "JPEG":
        img.draft("RGB", (max_side, max_side))  # fast DCT downscale
    img = img.convert("RGB")
    s = max_side / max(img.size)
    if s < 1:
        img = img.resize((max(1, round(img.width * s)), max(1, round(img.height * s))),
                         Image.BICUBIC)
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=90)
    return buf.getvalue(), w, h


def g(v: float, size: float) -> int:
    """Pixel coordinate -> 0..1000 grid."""
    return max(0, min(1000, round(1000 * v / size)))


def box_tag(x1, y1, x2, y2, w, h, label: str) -> str:
    return (f'<box x1="{g(x1, w)}" y1="{g(y1, h)}" x2="{g(x2, w)}" y2="{g(y2, h)}">'
            f'{label}</box>')


def point_tag(x, y, w, h, label: str) -> str:
    return f'<point x="{g(x, w)}" y="{g(y, h)}">{label}</point>'


def points_tag(pts, w, h, label: str) -> str:
    if len(pts) == 1:
        return point_tag(*pts[0], w, h, label)
    attrs = " ".join(f'x{i}="{g(x, w)}" y{i}="{g(y, h)}"' for i, (x, y) in enumerate(pts, 1))
    return f"<points {attrs}>{label}</points>"


def clean(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def user(text: str, n_images: int = 0, labels=None) -> dict:
    parts = []
    for i in range(n_images):
        if labels and labels[i]:
            parts.append({"type": "text", "text": labels[i] + "\n"})
        parts.append({"type": "image", "index": i})
    if n_images:
        parts.append({"type": "text", "text": text})
        return {"role": "user", "content": parts}
    return {"role": "user", "content": text}


def bot(text: str, reasoning: str = "") -> dict:
    m = {"role": "assistant", "content": text}
    if reasoning:
        m["reasoning_content"] = reasoning
    return m


def has_special(sample: dict) -> bool:
    for m in sample["messages"]:
        for k in ("content", "reasoning_content"):
            v = m.get(k)
            if isinstance(v, list):
                v = " ".join(p.get("text", "") for p in v)
            if v and SPECIAL_RE.search(v):
                return True
    return False


class ShardWriter:
    def __init__(self, prefix: str, max_count=5000, max_bytes=1 << 30):
        self.prefix, self.max_count, self.max_bytes = prefix, max_count, max_bytes
        self.n_shard, self.tar, self.count, self.bytes = 0, None, 0, 0
        self.total = 0

    def _open(self):
        if self.tar:
            self.tar.close()
            os.rename(self.path + ".tmp", self.path)
        self.path = f"{self.prefix}-{self.n_shard:03d}.tar"
        self.tar = tarfile.open(self.path + ".tmp", "w")  # noqa: SIM115  (closed in _open/close)
        self.n_shard += 1
        self.count = self.bytes = 0

    def _add(self, name, data: bytes):
        ti = tarfile.TarInfo(name)
        ti.size, ti.mtime, ti.mode = len(data), 0, 0o644
        self.tar.addfile(ti, io.BytesIO(data))
        self.bytes += len(data) + 1024

    def write(self, sample: dict, images: list[bytes]) -> bool:
        assert len(images) == len(sample["images"]), sample["id"]
        if has_special(sample):
            return False
        if self.tar is None or self.count >= self.max_count or self.bytes >= self.max_bytes:
            self._open()
        key = re.sub(r"[^A-Za-z0-9_-]", "_", sample["id"])
        self._add(f"{key}.json", json.dumps(sample, ensure_ascii=False).encode())
        for i, b in enumerate(images):
            self._add(f"{key}.{i}.jpg", b)
        self.count += 1
        self.total += 1
        return True

    def close(self):
        if self.tar:
            self.tar.close()
            os.rename(self.path + ".tmp", self.path)
            self.tar = None


_ZIPS: dict = {}


def zread(zip_path: str, name: str) -> bytes:
    z = _ZIPS.get(zip_path)
    if z is None:
        z = _ZIPS[zip_path] = zipfile.ZipFile(zip_path)
    return z.read(name)


def coco_image(image_id: int) -> bytes:
    name = f"{image_id:012d}.jpg"
    idx = _coco_index()
    for split in ("train2017", "val2017"):
        if f"{split}/{name}" in idx:
            return zread(f"{RAW}/coco2017/{split}.zip", f"{split}/{name}")
    raise KeyError(image_id)


_COCO_IDX = None


def _coco_index():
    global _COCO_IDX
    if _COCO_IDX is None:
        _COCO_IDX = set()
        for split in ("train2017", "val2017"):
            _COCO_IDX.update(zipfile.ZipFile(f"{RAW}/coco2017/{split}.zip").namelist())
    return _COCO_IDX


# ------------------------------------------------------------------ prompts

CAPTION_PROMPTS = [
    "Describe this image in detail.", "What is in this image? Describe it thoroughly.",
    "Give a detailed description of the image.", "Describe everything you see in the picture.",
    "Write a detailed caption for this image.", "Explain what this image shows.",
    "Can you describe the scene in this image?", "Tell me what is happening in this image.",
    "Provide a thorough description of the photo.", "Describe the image.",
]
BOX_PROMPTS = [
    "Give the bounding box of {}.", "Where is {}? Answer with a box.",
    "Locate {} in the image and give its bounding box.", "Draw a box around {}.",
    "Find {} and output its box coordinates.",
]
SENTENCE_BOX_PROMPTS = [
    'Give the bounding box of the region described as "{}".',
    'Find the part of the image where {}. Answer with a box.',
    'Locate this description in the image and give its box: "{}".',
]
POINT_PROMPTS = [
    "Point to {}.", "Where is {}? Answer with a point.", "Point at {} in the image.",
    "Show me {} by pointing to it.", "Give a point on {}.",
]
REGION_PROMPTS = [
    "What is in the region {}?", "Describe the region {} briefly.",
    "Briefly describe what is inside {}.", "What does the area {} show?",
]
POINT_ALL_PROMPTS = [
    "Point to all the {}.", "Point to every {} in the image.", "Mark each {} with a point.",
    "Where are the {}? Point to each one.",
]
COUNT_PROMPTS = [
    "How many {} are there?", "Count the {} in the image.", "How many {} can you see?",
    "Count the number of {}.",
]


def bare_box(x1, y1, x2, y2, w, h) -> str:
    return f'<box x1="{g(x1, w)}" y1="{g(y1, h)}" x2="{g(x2, w)}" y2="{g(y2, h)}"></box>'


# ------------------------------------------------------------------ sources
# Each source: chunks() -> list of picklable chunk descriptions (in the parent),
# and convert(chunk, writer, rng) -> None (in a worker).

class Recap558K:
    """LLaVA-ReCap-558K: one dense caption per image (stage 1)."""

    def chunks(self):
        import pyarrow.parquet as pq
        out = []  # 40 row groups (~4,000 images) per chunk
        for f in sorted(glob.glob(f"{RAW}/LLaVA-ReCap-558K/data/*.parquet")):
            n = pq.ParquetFile(f).num_row_groups
            out += [(f, list(range(k, min(n, k + 40)))) for k in range(0, n, 40)]
        return out

    def convert(self, chunk, w: ShardWriter, rng):
        import pyarrow.parquet as pq
        f, rgs = chunk
        for r in pq.ParquetFile(f).read_row_groups(rgs).to_pylist():
            caps = [c["value"] for c in r["conversations"] if c["from"] == "gpt"]
            if not caps or not r["image"] or not r["image"]["bytes"]:
                continue
            try:
                jpg, _, _ = encode_image(r["image"]["bytes"])
            except BAD_DATA:
                continue
            w.write({"id": f"recap558k_{r['id']}", "source": "recap558k", "task": "caption",
                     "images": [{"label": None}], "enable_thinking": False,
                     "messages": [user(rng.choice(CAPTION_PROMPTS), 1), bot(caps[0].strip())]},
                    [jpg])


def mask_point(polys, w, h, bbox):
    """A point inside the object mask, near its centroid (falls back to the box centre)."""
    x1, y1, x2, y2 = bbox
    try:
        s = 4  # rasterize at 1/4 resolution
        m = Image.new("L", (max(1, w // s), max(1, h // s)))
        d = ImageDraw.Draw(m)
        for p in polys:
            if len(p) >= 6:
                d.polygon([(p[i] / s, p[i + 1] / s) for i in range(0, len(p), 2)], fill=1)
        px = m.load()
        pts = [(x, y) for y in range(m.height) for x in range(m.width) if px[x, y]]
        if pts:
            cx = sum(p[0] for p in pts) / len(pts)
            cy = sum(p[1] for p in pts) / len(pts)
            bx, by = min(pts, key=lambda p: (p[0] - cx) ** 2 + (p[1] - cy) ** 2)
            return (bx + 0.5) * s, (by + 0.5) * s
    except (TypeError, IndexError, *BAD_DATA):  # malformed polygon: box centre
        pass
    return (x1 + x2) / 2, (y1 + y2) / 2


class RefCOCO:
    """RefCOCO, RefCOCO+ and RefCOCOg train splits, grouped per COCO image:
    expression -> box (50%), expression -> point inside the mask (30%),
    box -> expression (20%). Up to 8 turns per image."""

    def chunks(self):
        import pyarrow.parquet as pq
        per_image = defaultdict(list)
        for name in ("refcoco", "refcocoplus", "refcocog"):
            for f in glob.glob(f"{RAW}/{name}/data/train-*.parquet"):
                t = pq.read_table(f, columns=["image_id", "bbox", "captions", "raw_anns",
                                              "split"]).to_pylist()
                for r in t:
                    if r["split"] != "train":
                        continue
                    seg = json.loads(r["raw_anns"]).get("segmentation")
                    polys = seg if isinstance(seg, list) else []
                    per_image[r["image_id"]].append(
                        (r["bbox"], [clean(c) for c in r["captions"] if clean(c)], polys))
        ids = sorted(per_image)
        return [[(i, per_image[i]) for i in ids[k:k + 1000]] for k in range(0, len(ids), 1000)]

    def convert(self, chunk, w: ShardWriter, rng):
        for image_id, refs in chunk:
            try:
                jpg, W, H = encode_image(coco_image(image_id))
            except BAD_DATA:
                continue
            rng.shuffle(refs)
            msgs, seen = [], set()
            for bbox, caps, polys in refs:
                caps = [c for c in caps if c not in seen]
                if not caps:
                    continue
                cap = rng.choice(caps)
                seen.add(cap)
                x, y, bw, bh = bbox
                b = (x, y, x + bw, y + bh)
                u = rng.random()
                if u < 0.5:
                    q, a = rng.choice(BOX_PROMPTS).format(cap), box_tag(*b, W, H, cap)
                elif u < 0.8:
                    px, py = mask_point(polys, W, H, b)
                    q, a = rng.choice(POINT_PROMPTS).format(cap), point_tag(px, py, W, H, cap)
                else:
                    q, a = rng.choice(REGION_PROMPTS).format(bare_box(*b, W, H)), cap
                msgs += [user(q, 0 if msgs else 1), bot(a)]
                if len(msgs) >= 16:
                    break
            if msgs:
                w.write({"id": f"refcoco_{image_id}", "source": "refcoco", "task": "grounding",
                         "images": [{"label": None}], "enable_thinking": False,
                         "messages": msgs}, [jpg])


class VisualGenome:
    """Visual Genome region descriptions: phrase -> box (60%), box -> phrase
    (40%), up to 10 distinct regions per image, skipping tiny (<1% of the
    image) and near-full (>90%) regions."""

    def chunks(self):
        idx = {}
        for zp in ("images.zip", "images2.zip"):
            for n in zipfile.ZipFile(f"{RAW}/visual_genome/{zp}").namelist():
                if n.endswith(".jpg"):
                    idx[int(os.path.basename(n)[:-4])] = (zp, n)
        regions = json.loads(zread(f"{RAW}/visual_genome/region_descriptions.json.zip",
                                   "region_descriptions.json"))
        items = []
        for r in regions:
            iid = r["id"]
            if iid in idx and r["regions"]:
                items.append((iid, idx[iid],
                              [(clean(x["phrase"]), x["x"], x["y"], x["width"], x["height"])
                               for x in r["regions"]]))
        return [items[k:k + 1000] for k in range(0, len(items), 1000)]

    def convert(self, chunk, w: ShardWriter, rng):
        for iid, (zp, name), regs in chunk:
            try:
                jpg, W, H = encode_image(zread(f"{RAW}/visual_genome/{zp}", name))
            except BAD_DATA:
                continue
            rng.shuffle(regs)
            msgs, seen = [], set()
            for phrase, x, y, bw, bh in regs:
                key = phrase.lower().rstrip(".")
                area = bw * bh / (W * H)
                if not phrase or key in seen or not 0.01 <= area <= 0.9 or len(phrase) > 120:
                    continue
                seen.add(key)
                b = (x, y, min(W, x + bw), min(H, y + bh))
                if rng.random() < 0.6:
                    # VG phrases are often sentences ("cars are parked ..."), which
                    # read badly inside "Where is {}?"; quote those instead
                    if re.search(r"\b(is|are|has|have)\b", key):
                        q = rng.choice(SENTENCE_BOX_PROMPTS).format(key)
                    else:
                        q = rng.choice(BOX_PROMPTS).format(key)
                    a = box_tag(*b, W, H, key)
                else:
                    q, a = rng.choice(REGION_PROMPTS).format(bare_box(*b, W, H)), phrase
                msgs += [user(q, 0 if msgs else 1), bot(a)]
                if len(msgs) >= 20:
                    break
            if msgs:
                w.write({"id": f"vg_{iid}", "source": "vg", "task": "grounding",
                         "images": [{"label": None}], "enable_thinking": False,
                         "messages": msgs}, [jpg])


class SAT:
    """SAT spatial QA (train split; simulated indoor scenes, 1-2 images).
    The answer options are listed in the question, answer = the option text."""
    BATCH, STRIDE = 200, 32  # chunk k takes batches k, k+32, ...

    def chunks(self):
        return [(f"{RAW}/SAT/SAT_train.parquet", k) for k in range(self.STRIDE)]

    def convert(self, chunk, w: ShardWriter, rng):
        import pyarrow.parquet as pq
        f, k = chunk
        for b, batch in enumerate(pq.ParquetFile(f).iter_batches(batch_size=self.BATCH)):
            if b % self.STRIDE != k:
                continue
            for j, r in enumerate(batch.to_pylist()):
                try:
                    imgs = [encode_image(x)[0] for x in r["image_bytes"]]
                except BAD_DATA:
                    continue
                n = len(imgs)
                labels = [f"Image {i + 1}:" for i in range(n)] if n > 1 else None
                opts = list(r["answers"])
                rng.shuffle(opts)
                q = clean(r["question"]) + "\nOptions: " + ", ".join(opts) + \
                    "\nAnswer with one of the options."
                w.write({"id": f"sat_{b * self.BATCH + j}", "source": "sat",
                         "task": f"spatial_{r['question_type']}",
                         "images": [{"label": (labels[i] if labels else None)} for i in range(n)],
                         "enable_thinking": False,
                         "messages": [user(q, n, labels), bot(clean(r["correct_answer"]))]},
                        imgs)


class PixmoPoints:
    """PixMo-Points: images fetched from their original URLs (sha256-checked;
    dead links are skipped). Per image, up to 8 labels, each either "point to
    all X" (points) or "how many X" (points, then the count)."""

    def chunks(self):
        import pyarrow.parquet as pq
        per = defaultdict(list)
        for f in sorted(glob.glob(f"{RAW}/pixmo-points/data/*.parquet")):
            for r in pq.read_table(f).to_pylist():
                per[(r["image_url"], r["image_sha256"])].append(
                    (clean(r["label"]), r["count"], [(p["x"], p["y"]) for p in r["points"] or []]))
        items = sorted(per.items())
        return [items[k:k + 500] for k in range(0, len(items), 500)]

    @staticmethod
    def fetch(url_sha):
        url, sha = url_sha
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            data = urllib.request.urlopen(req, timeout=15).read()
            return data if hashlib.sha256(data).hexdigest() == sha else None
        except BAD_DATA:
            return None

    def convert(self, chunk, w: ShardWriter, rng):
        with ThreadPoolExecutor(16) as ex:
            datas = list(ex.map(self.fetch, [k for k, _ in chunk]))
        for ((url, sha), labels), data in zip(chunk, datas):
            if data is None:
                continue
            try:
                jpg, W, H = encode_image(data)
            except BAD_DATA:
                continue
            rng.shuffle(labels)
            msgs = []
            for label, count, pts in labels[:8]:
                if not label:
                    continue
                pts = [(x * W / 100, y * H / 100) for x, y in pts]  # percent -> pixels
                ptxt = points_tag(pts, W, H, label) if pts else ""
                if rng.random() < 0.5:
                    q = rng.choice(POINT_ALL_PROMPTS).format(label)
                    a = ptxt or f"There are no {label} in the image."
                else:
                    q = rng.choice(COUNT_PROMPTS).format(label)
                    n = len(pts) if pts else (count or 0)
                    if n == 0:
                        a = "There are none."
                    else:
                        a = (ptxt + "\n" if ptxt else "") + \
                            ("There is 1." if n == 1 else f"There are {n}.")
                msgs += [user(q, 0 if msgs else 1), bot(a)]
            if msgs:
                w.write({"id": f"pixmo_{sha[:16]}", "source": "pixmo_points", "task": "pointing",
                         "images": [{"label": None}], "enable_thinking": False,
                         "messages": msgs}, [jpg])


# ------------------------------------------------------------ wave 2: embodied

EXTRACT = "/data3/parag/vlm/extract"


def video_frames(data: bytes, n: int = 8, max_side: int = MAX_SIDE) -> list[tuple[bytes, float]]:
    """n evenly spaced frames (first and last included) as (JPEG, time in s).
    Frames are counted from the stream header when it has a count (else in a
    first decoding pass); only the kept frames are converted to images."""
    import av
    with av.open(io.BytesIO(data)) as c:
        total = c.streams.video[0].frames
    if not total:
        with av.open(io.BytesIO(data)) as c:
            total = sum(1 for _ in c.decode(c.streams.video[0]))
    if not total:
        return []
    k = min(n, total)
    want = {round(i * (total - 1) / max(1, k - 1)) for i in range(k)}
    out, t0 = [], None
    with av.open(io.BytesIO(data)) as c:
        for i, f in enumerate(c.decode(c.streams.video[0])):
            t = float(f.time or 0)
            t0 = t if t0 is None else t0
            if i in want:
                out.append((encode_image(f.to_image(), max_side)[0], t - t0))
            if i >= max(want):
                break
    return out


def even_subset(items: list, n: int) -> list:
    """At most n items, evenly spaced, keeping the first and the last."""
    if len(items) <= n:
        return items
    return [items[round(i * (len(items) - 1) / (n - 1))] for i in range(n)]


COSMOS_FORMAT_RE = re.compile(r"\s*Please answer the question in the following format:.*$", re.DOTALL)
THINK_ANSWER_RE = re.compile(r"<think>(.*?)</think>\s*<answer>(.*?)</answer>", re.DOTALL)


class CosmosRoboVQA:
    """Cosmos-Reason1 SFT, RoboVQA part (the only part with videos): 8 frames per
    10 s clip, labelled with their time. Reasoning samples become think-mode
    turns (reasoning_content + answer); understanding samples are plain
    descriptions. A subset: 60k understanding + 25k from each reasoning file.
    The selected samples are written once to a JSON table; each chunk is one
    clip archive, read once, converting the samples of the clips inside it."""
    N_UNDERSTAND, N_REASON = 60_000, 25_000
    TABLE = f"{EXTRACT}/cosmos_robovqa_selected.json"

    def chunks(self):
        root = f"{RAW}/Cosmos-Reason1-SFT/robovqa"
        if not os.path.exists(self.TABLE):
            rng = random.Random(0)
            by_video = defaultdict(list)
            files = [(f"{root}/robovqa_understanding.json", self.N_UNDERSTAND, False)] + \
                [(f, self.N_REASON, True)
                 for f in sorted(glob.glob(f"{root}/robovqa_reasoning_*.json"))]
            for f, n, reasoning in files:
                d = load_json(f)
                for k, x in enumerate(rng.sample(d, min(n, len(d)))):
                    conv = [c for c in x["conversations"] if c["role"] != "system"]
                    if len(conv) == 2:
                        by_video[os.path.basename(x["video"])].append(
                            (conv[0]["content"], conv[1]["content"], reasoning,
                             f"{os.path.basename(f)[:-5]}_{k}"))
                del d
            os.makedirs(EXTRACT, exist_ok=True)
            with open(self.TABLE + ".tmp", "w") as f:
                json.dump(by_video, f)
            os.rename(self.TABLE + ".tmp", self.TABLE)
        return sorted(glob.glob(f"{root}/clips/clips_part_*.tar.gz"))

    _table = None

    def convert(self, part, w: ShardWriter, rng):
        if CosmosRoboVQA._table is None:
            CosmosRoboVQA._table = load_json(self.TABLE)
        table = CosmosRoboVQA._table
        with tarfile.open(part, "r|gz") as tar:
            for m in tar:
                name = os.path.basename(m.name)
                if name not in table:
                    continue
                try:
                    frames = video_frames(tar.extractfile(m).read())
                except BAD_DATA:
                    continue
                if len(frames) < 2:
                    continue
                labels = [f"Frame {i + 1} ({t:.1f}s):" for i, (_, t) in enumerate(frames)]
                jpgs = [j for j, _ in frames]
                for q, a, reasoning, sid in table[name]:
                    q = clean(COSMOS_FORMAT_RE.sub("", q))
                    if reasoning:
                        mt = THINK_ANSWER_RE.search(a)
                        if not mt:
                            continue
                        reply = bot(mt.group(2).strip(), mt.group(1).strip())
                    else:
                        reply = bot(a.strip())
                    w.write({"id": f"cosmos_robovqa_{sid}", "source": "cosmos_robovqa",
                             "task": "embodied_reasoning" if reasoning else "video_description",
                             "images": [{"label": lab} for lab in labels],
                             "enable_thinking": reasoning,
                             "messages": [user(q, len(jpgs), labels), reply]}, jpgs)


AFFORDANCE_PROMPTS = [
    "Where should the robot act to {}? Answer with a box.",
    "Give the affordance region for the task \"{}\" as a box.",
    "Which part of the scene should the gripper interact with to {}? Answer with a box.",
    "To {}, where should the robot grasp? Give a bounding box.",
]
TRAJECTORY_PROMPTS = [
    "Predict the gripper's trajectory to {}. Answer with a sequence of points.",
    "Draw the end-effector path for the task \"{}\" as points in order.",
    "How should the robot arm move to {}? Give its 2D trajectory as points.",
    "Give the trajectory, as ordered points, that the gripper should follow to {}.",
]


class ShareRobotAffTraj:
    """ShareRobot affordance (instruction -> box) and trajectory (instruction
    -> ordered points) on single robot frames; coordinates are image pixels."""

    def chunks(self):
        root = f"{RAW}/ShareRobot"
        items = [("affordance", x) for x in load_json(f"{root}/affordance/affordance.json")]
        items += [("trajectory", x) for x in load_json(f"{root}/trajectory/trajectory.json")]
        return [items[k:k + 1000] for k in range(0, len(items), 1000)]

    def convert(self, chunk, w: ShardWriter, rng):
        for kind, x in chunk:
            try:
                jpg, W, H = encode_image(read_bytes(f"{RAW}/ShareRobot/{kind}/images/{x['image_path']}"))
            except BAD_DATA:
                continue
            instr = clean(x["instruction"]).rstrip(".")
            if kind == "affordance":
                a = x["affordance"]
                ans = bare_box(a["x"], a["y"], a["x"] + a["width"], a["y"] + a["height"], W, H)
                q = rng.choice(AFFORDANCE_PROMPTS).format(instr)
            else:
                if len(x["trajectory"]) < 2:
                    continue
                ans = points_tag(x["trajectory"], W, H, "")
                q = rng.choice(TRAJECTORY_PROMPTS).format(instr)
            w.write({"id": f"sharerobot_{kind}_{x['id']}", "source": "sharerobot_afftraj",
                     "task": kind, "images": [{"label": None}], "enable_thinking": False,
                     "messages": [user(q, 1), bot(ans)]}, [jpg])


class ShareRobotPlanning:
    """ShareRobot planning QA (10 task types) on robot episodes, up to 8 frames
    (evenly spaced, first and last kept). Only the episodes in the downloaded
    13/65 image-archive parts are present. "<step>" markup -> "step"."""

    def chunks(self):
        hits = glob.glob(f"{EXTRACT}/sharerobot_planning/**/rt_frames_success", recursive=True)
        base = os.path.dirname(hits[0])
        items = []
        for f in sorted(glob.glob(f"{RAW}/ShareRobot/planning/train/*.json")):
            for k, x in enumerate(load_json(f)):
                ims = x.get("image") or []
                if ims and os.path.exists(f"{base}/{ims[-1]}") and os.path.exists(f"{base}/{ims[0]}"):
                    items.append((base, x["task"], k, ims, x["conversations"]))
        random.Random(0).shuffle(items)
        return [items[k:k + 2000] for k in range(0, len(items), 2000)]

    @staticmethod
    def _text(s: str) -> str:
        s = re.sub(r"(<image>\s*)+", "", s)
        return clean(re.sub(r"<([^<>|]+)>", r'"\1"', s))

    def convert(self, chunk, w: ShardWriter, rng):
        for base, task, k, ims, conv in chunk:
            ims = even_subset(ims, 8)
            try:
                jpgs = [encode_image(read_bytes(f"{base}/{p}"))[0] for p in ims]
            except BAD_DATA:
                continue
            labels = [f"Frame {i + 1}:" for i in range(len(jpgs))]
            msgs = []
            for i in range(0, len(conv) - 1, 2):
                if conv[i]["from"] != "human" or conv[i + 1]["from"] != "gpt":
                    break
                msgs += [user(self._text(conv[i]["value"]), 0 if msgs else len(jpgs),
                              None if msgs else labels), bot(self._text(conv[i + 1]["value"]))]
            if msgs:
                w.write({"id": f"sharerobot_plan_{task}_{k}", "source": "sharerobot_planning",
                         "task": task.lower(), "images": [{"label": lab} for lab in labels],
                         "enable_thinking": False, "messages": msgs}, jpgs)


TUPLES_RE = re.compile(r"^\s*\[\s*(\(\s*[-0-9.]+\s*,\s*[-0-9.]+\s*\)\s*,?\s*)+\]\s*$")
ROBOPOINT_FORMAT_RE = re.compile(r"\s*Your answer should be formatted as a list of tuples.*$", re.DOTALL)


class RoboPoint:
    """RoboPoint pointing data: object_ref / region_ref (synthetic scenes, from
    the downloaded first part of each image archive) and its COCO pointing
    samples. "[(x, y), ...]" in 0-1 -> <points> on the 0-1000 grid; the
    format instructions become "Answer with points." Its generic LLaVA VQA and
    VG region data are skipped (other sources cover them)."""

    def chunks(self):
        d = load_json(f"{RAW}/robopoint/robopoint_1432k.json")
        ext = {"object_ref": f"{EXTRACT}/robopoint_object_ref",
               "region_ref": f"{EXTRACT}/robopoint_region_ref"}
        have = {k: set(os.listdir(f"{v}/{k}")) for k, v in ext.items()}
        items = []
        for x in d:
            img = x.get("image")
            if not img:
                continue
            top = img.split("/")[0]
            if top in ext:
                if os.path.basename(img) in have[top]:
                    items.append((f"{ext[top]}/{img}", x["id"], x["conversations"]))
            elif top == "coco" and any(TUPLES_RE.match(c["value"]) for c in x["conversations"]
                                       if c["from"] == "gpt"):
                items.append((f"coco:{int(os.path.basename(img)[:-4])}", x["id"],
                              x["conversations"]))
        del d
        random.Random(0).shuffle(items)
        return [items[k:k + 2000] for k in range(0, len(items), 2000)]

    def convert(self, chunk, w: ShardWriter, rng):
        for path, sid, conv in chunk:
            try:
                raw = coco_image(int(path[5:])) if path.startswith("coco:") else read_bytes(path)
                jpg, _, _ = encode_image(raw)
            except BAD_DATA:
                continue
            msgs, ok = [], True
            for i in range(0, len(conv) - 1, 2):
                q = conv[i]["value"].replace("<image>", "").strip()
                a = conv[i + 1]["value"].strip()
                if TUPLES_RE.match(a):
                    pts = [(float(x), float(y)) for x, y in
                           re.findall(r"\(\s*([-0-9.]+)\s*,\s*([-0-9.]+)\s*\)", a)]
                    a = points_tag(pts, 1, 1, "")
                    q = ROBOPOINT_FORMAT_RE.sub("", q).strip() + " Answer with points."
                elif "[(" in a:
                    ok = False
                    break
                msgs += [user(q, 0 if msgs else 1), bot(a)]
            if ok and msgs:
                w.write({"id": f"robopoint_{sid}", "source": "robopoint", "task": "pointing",
                         "images": [{"label": None}], "enable_thinking": False,
                         "messages": msgs}, [jpg])


# ------------------------------------------------------- wave 2: general (LLaVA)

def llava_messages(conv: list[dict], n_images: int, labels=None) -> list[dict] | None:
    """LLaVA-style turns ({"from": "human"/"gpt", "value"}) -> chat messages.

    Each "<image>" (or "<video>") marker in a human turn becomes the next image
    part, in order; images without a marker go at the start of the first
    turn. Returns None if the markers outnumber the images or the turns do not
    alternate human/gpt.
    """
    msgs, k = [], 0
    roles = {"human": "user", "user": "user", "gpt": "assistant", "assistant": "assistant"}
    for i, c in enumerate(conv):
        role = roles.get(c.get("from") or c.get("role"))
        text = c.get("value") if "value" in c else c.get("content")
        if role is None or text is None or role != ("user" if i % 2 == 0 else "assistant"):
            return None
        if role == "assistant":
            msgs.append(bot(text.strip()))
            continue
        pieces = re.split(r"<image>|<video>", text)
        parts = []
        if i == 0:
            n_marked = len(pieces) - 1
            for _ in range(n_images - n_marked):  # unmarked images first
                if labels and labels[k]:
                    parts.append({"type": "text", "text": labels[k] + "\n"})
                parts.append({"type": "image", "index": k})
                k += 1
        for j, piece in enumerate(pieces):
            if j:
                if k >= n_images:
                    return None
                if parts and parts[-1]["type"] == "text" and \
                        not parts[-1]["text"].endswith(("\n", " ")):
                    parts[-1]["text"] += "\n"
                if labels and labels[k]:
                    parts.append({"type": "text", "text": labels[k] + "\n"})
                parts.append({"type": "image", "index": k})
                k += 1
            piece = piece.strip("\n") if j == 0 or j == len(pieces) - 1 else piece
            if piece.strip():
                parts.append({"type": "text", "text": piece.strip() if not parts else piece})
        if not parts:
            return None
        if all(p["type"] == "text" for p in parts):
            msgs.append({"role": "user", "content": "".join(p["text"] for p in parts)})
        else:
            msgs.append({"role": "user", "content": parts})
    if k != n_images or len(msgs) < 2 or msgs[-1]["role"] != "assistant":
        return None
    return msgs


class OneVision:
    """LLaVA-OneVision single-image instruction data (the downloaded subsets:
    web pages, document renders, UI and memes were excluded at download).
    Text-only subsets (magpie, Evol-Instruct) are skipped: text skills come
    from replaying the text SFT data. task = the subset name."""

    def chunks(self):
        import pyarrow.parquet as pq
        out = []
        for f in sorted(glob.glob(f"{RAW}/LLaVA-OneVision-Data/*/*.parquet")):
            n = pq.ParquetFile(f).num_row_groups
            out += [(f, list(range(k, min(n, k + 20)))) for k in range(0, n, 20)]
        return out

    def convert(self, chunk, w: ShardWriter, rng):
        import pyarrow.parquet as pq
        f, rgs = chunk
        subset = os.path.basename(os.path.dirname(f))
        for r in pq.ParquetFile(f).read_row_groups(rgs).to_pylist():
            img = r.get("image")
            if not img or not img.get("bytes"):
                continue
            msgs = llava_messages(r["conversations"], 1)
            if msgs is None:
                continue
            try:
                jpg, _, _ = encode_image(img["bytes"])
            except BAD_DATA:
                continue
            w.write({"id": f"ov_{subset}_{r['id']}", "source": "onevision", "task": subset,
                     "images": [{"label": None}], "enable_thinking": False,
                     "messages": msgs}, [jpg])


class M4Instruct:
    """M4-Instruct (LLaVA-NeXT-Interleave) multi-image, multi-view and
    multi-frame samples (the image-editing, story-generation and DreamSim
    sets were not downloaded; its video JSON needs LLaVA-Hound videos, which
    were not either). Images come from the per-dataset zips; samples with more
    than 12 images are skipped. "<image>" markers keep their places."""
    MAX_IMAGES = 12

    def chunks(self):
        root = f"{RAW}/M4-Instruct-Data"
        where = {}
        for z in sorted(glob.glob(f"{root}/*.zip")):
            try:
                for n in zipfile.ZipFile(z).namelist():
                    if not n.endswith("/"):
                        where[n] = z
            except zipfile.BadZipFile:
                continue
        items = []
        for x in load_json(f"{root}/m4_instruct_annotations.json"):
            ims = x.get("image") or []
            if isinstance(ims, str):
                ims = [ims]
            if not ims or len(ims) > self.MAX_IMAGES:
                continue
            paths = [where.get(p) for p in ims]
            if all(paths):
                dataset = (x.get("metadata") or {}).get("dataset", "") or ims[0].split("/")[0]
                # sample_id is unique only within a dataset
                items.append((f"{dataset}_{x.get('sample_id', len(items))}",
                              list(zip(paths, ims)), x["conversations"], dataset))
        random.Random(0).shuffle(items)
        return [items[k:k + 2000] for k in range(0, len(items), 2000)]

    def convert(self, chunk, w: ShardWriter, rng):
        for sid, ims, conv, dataset in chunk:
            msgs = llava_messages(conv, len(ims))
            if msgs is None:
                continue
            try:
                jpgs = [encode_image(zread(z, n))[0] for z, n in ims]
            except BAD_DATA:
                continue
            w.write({"id": f"m4_{sid}", "source": "m4_instruct",
                     "task": dataset,
                     "images": [{"label": None} for _ in jpgs], "enable_thinking": False,
                     "messages": msgs}, jpgs)


class LLaVAVideo:
    """LLaVA-Video-178K, the downloaded clips (0-30 s academic / ActivityNet /
    NExT-QA / PerceptionTest, 30-60 s NExT-QA / PerceptionTest): captions,
    open-ended and multiple-choice QA, 8 evenly spaced frames labelled with
    their time. LLaVA-Hound is skipped (its videos are not downloaded). Each
    chunk is one video archive, read once."""
    TABLE = f"{EXTRACT}/llava_video_table.json"

    def chunks(self):
        root = f"{RAW}/LLaVA-Video-178K"
        if not os.path.exists(self.TABLE):
            by_video = defaultdict(list)
            for f in sorted(glob.glob(f"{root}/*_s_*/*_processed.json")):
                for x in load_json(f):
                    by_video[x["video"]].append((x["id"], x["data_source"], x["conversations"]))
            os.makedirs(EXTRACT, exist_ok=True)
            with open(self.TABLE + ".tmp", "w") as fh:
                json.dump(by_video, fh)
            os.rename(self.TABLE + ".tmp", self.TABLE)
        return sorted(glob.glob(f"{root}/*_s_*/*_videos_*.tar.gz"))

    _table = None

    def convert(self, part, w: ShardWriter, rng):
        if LLaVAVideo._table is None:
            LLaVAVideo._table = load_json(self.TABLE)
        table = LLaVAVideo._table
        with tarfile.open(part, "r|gz") as tar:
            for m in tar:
                samples = table.get(m.name) or table.get(m.name.lstrip("./"))
                if not samples or not m.isfile():
                    continue
                try:
                    # 384 px: frames are never tiled and train as 384 x 384 crops
                    frames = video_frames(tar.extractfile(m).read(), max_side=VIDEO_SIDE)
                except BAD_DATA:
                    continue
                if len(frames) < 2:
                    continue
                labels = [f"Frame {i + 1} ({t:.1f}s):" for i, (_, t) in enumerate(frames)]
                jpgs = [j for j, _ in frames]
                for sid, src, conv in samples:
                    # The one "<image>" marker stands for the whole video
                    conv = [dict(c, value=c["value"].replace("<image>", "<image>" * len(jpgs), 1))
                            if i == 0 else c for i, c in enumerate(conv)]
                    msgs = llava_messages(conv, len(jpgs), labels)
                    if msgs is None:
                        continue
                    w.write({"id": f"llava_video_{src}_{sid}", "source": "llava_video",
                             "task": src, "images": [{"label": lab} for lab in labels],
                             "enable_thinking": False, "messages": msgs}, jpgs)


class ConcatFile(io.RawIOBase):
    """Read-only, seekable view of files concatenated in order (a zip that
    was cut with `split`), so zipfile can read it without joining the parts."""

    def __init__(self, paths: list[str]) -> None:
        self.paths = paths
        self.sizes = [os.path.getsize(p) for p in paths]
        self.starts = [sum(self.sizes[:i]) for i in range(len(paths))]
        self.total, self.pos = sum(self.sizes), 0
        self.fhs = [open(p, "rb") for p in paths]  # noqa: SIM115  (closed in close())

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, off: int, whence: int = 0) -> int:
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.total + off
        return self.pos

    def readinto(self, b) -> int:
        n, done = len(b), 0
        while done < n and self.pos < self.total:
            i = max(k for k, st in enumerate(self.starts) if st <= self.pos)
            fh = self.fhs[i]
            fh.seek(self.pos - self.starts[i])
            chunk = fh.read(min(n - done, self.starts[i] + self.sizes[i] - self.pos))
            if not chunk:
                break
            b[done:done + len(chunk)] = chunk
            done += len(chunk)
            self.pos += len(chunk)
        return done

    def close(self) -> None:
        for fh in self.fhs:
            fh.close()
        super().close()


COT_TAG_RE = re.compile(r"<(SUMMARY|CAPTION|REASONING|CONCLUSION)>(.*?)</\1>", re.DOTALL)


class LLaVACoT:
    """LLaVA-CoT-100k: structured reasoning answers. SUMMARY + CAPTION +
    REASONING become the think-mode reasoning (as plain paragraphs), the
    CONCLUSION the answer. Images are read from the split image.zip parts
    without joining them."""

    def chunks(self):
        rows = []
        with open(f"{RAW}/LLaVA-CoT-100k/train.jsonl") as f:
            for line in f:
                x = json.loads(line)
                if x.get("image"):
                    rows.append((x["id"], x["image"], x["conversations"]))
        random.Random(0).shuffle(rows)
        return [rows[k:k + 2000] for k in range(0, len(rows), 2000)]

    _zip = None
    _names = None

    def _open(self):
        if LLaVACoT._zip is None:
            parts = sorted(glob.glob(f"{RAW}/LLaVA-CoT-100k/image.zip.part-*"))
            LLaVACoT._zip = zipfile.ZipFile(io.BufferedReader(ConcatFile(parts), 1 << 20))
            names = {}
            for n in LLaVACoT._zip.namelist():
                names[n] = n
                names.setdefault(n.split("/", 1)[-1], n)  # without a top folder
            LLaVACoT._names = names
        return LLaVACoT._zip, LLaVACoT._names

    def convert(self, chunk, w: ShardWriter, rng):
        z, names = self._open()
        for sid, img, conv in chunk:
            name = names.get(img) or names.get(img.lstrip("./"))
            if name is None:
                continue
            msgs, ok = [], True
            for i in range(0, len(conv) - 1, 2):
                q = conv[i]["value"].replace("<image>", "").strip()
                parts = {k: clean(v) for k, v in COT_TAG_RE.findall(conv[i + 1]["value"])}
                if "CONCLUSION" not in parts:
                    ok = False
                    break
                reasoning = "\n\n".join(parts[k] for k in ("SUMMARY", "CAPTION", "REASONING")
                                        if parts.get(k))
                msgs += [user(q, 0 if msgs else 1), bot(parts["CONCLUSION"], reasoning)]
            if not ok or not msgs:
                continue
            try:
                jpg, _, _ = encode_image(z.read(name))
            except BAD_DATA:
                continue
            w.write({"id": f"llava_cot_{sid}", "source": "llava_cot",
                     "task": img.split("/")[0], "images": [{"label": None}],
                     "enable_thinking": True, "messages": msgs}, [jpg])


OCR_PROMPTS = [
    "Read all the text in the image.", "What does the text in this image say?",
    "Transcribe the text in the image.", "Write out the text shown in the image.",
    "Extract the text from this image.",
]


class SynthDoG:
    """SynthDoG-en (the downloaded ~1/4 of its train split): synthetic
    document renders -> their full text, a small OCR share of the mix."""

    def chunks(self):
        return sorted(glob.glob(f"{RAW}/synthdog-en/data/train-*.parquet"))

    def convert(self, f, w: ShardWriter, rng):
        import pyarrow.parquet as pq
        for k, r in enumerate(pq.read_table(f).to_pylist()):
            try:
                text = json.loads(r["ground_truth"])["gt_parse"]["text_sequence"].strip()
                jpg, _, _ = encode_image(r["image"]["bytes"])
            except (TypeError, *BAD_DATA):
                continue
            if not text:
                continue
            w.write({"id": f"synthdog_{os.path.basename(f)[:11]}_{k}", "source": "synthdog",
                     "task": "ocr", "images": [{"label": None}], "enable_thinking": False,
                     "messages": [user(rng.choice(OCR_PROMPTS), 1), bot(text)]}, [jpg])


# ------------------------------------------------------- stage 3: robotics

MC_SUFFIX = "Answer with the option's letter from the given choices directly."


class Robo2VLM:
    """Robo2VLM-1: multiple-choice VQA on real robot frames from Open
    X-Embodiment (scene, spatial, goal, interaction questions). `split`
    "train" uses the downloaded subset of the train files; "test" (6.7k) is
    held out for task accuracy. Answers are the option letter."""

    def __init__(self, split: str = "train"):
        self.split = split

    def chunks(self):
        return sorted(glob.glob(f"{RAW}/Robo2VLM-1/data/{self.split}-*.parquet"))

    def convert(self, f, w: ShardWriter, rng):
        import ast

        import pyarrow.parquet as pq
        for r in pq.read_table(f).to_pylist():
            ch = r["choices"]
            if isinstance(ch, str):
                ch = ast.literal_eval(ch)
            try:
                jpg, _, _ = encode_image(r["image"]["bytes"])
                ans = "ABCDEFGH"[int(r["correct_answer"])]
            except (TypeError, IndexError, *BAD_DATA):
                continue
            q = clean(r["question"]) + "\n" + "\n".join(
                f"{'ABCDEFGH'[i]}. {clean(str(c))}" for i, c in enumerate(ch)) + "\n" + MC_SUFFIX
            w.write({"id": f"robo2vlm_{r['id']}", "source": "robo2vlm",
                     "task": r["id"].split("_")[0], "images": [{"label": None}],
                     "enable_thinking": False, "answer": ans,
                     "messages": [user(q, 1), bot(ans)]}, [jpg])


class RoboRefIt:
    """RoboRefIt: referring expressions in cluttered robot scenes (often
    phrased as requests, "pass me the glue stick") -> box (70%) or a point
    at the box centre (30%). `split` train, or testA/testB (held out; box
    only)."""

    def __init__(self, split: str = "train"):
        self.split = split

    def chunks(self):
        return sorted(glob.glob(f"{RAW}/RoboRefIt/data/{self.split}-*.parquet"))

    def convert(self, f, w: ShardWriter, rng):
        import pyarrow.parquet as pq
        cols = ["sample_id", "image", "expression", "bbox"]
        for r in pq.read_table(f, columns=cols).to_pylist():
            try:
                jpg, W, H = encode_image(r["image"]["bytes"])
            except (TypeError, *BAD_DATA):
                continue
            x1, y1, x2, y2 = r["bbox"]
            if not (x2 > x1 and y2 > y1):
                continue
            exp = clean(r["expression"])
            box = [g(x1, W), g(y1, H), g(x2, W), g(y2, H)]
            if self.split != "train" or rng.random() < 0.7:
                q = f'Give the bounding box of the object this request refers to: "{exp}"'
                a = f'<box x1="{box[0]}" y1="{box[1]}" x2="{box[2]}" y2="{box[3]}"></box>'
            else:
                q = f'Point to the object this request refers to: "{exp}"'
                a = f'<point x="{(box[0] + box[2]) // 2}" y="{(box[1] + box[3]) // 2}"></point>'
            w.write({"id": f"roborefit_{r['sample_id']}", "source": "roborefit",
                     "task": "grounding", "images": [{"label": None}],
                     "enable_thinking": False, "box": box,
                     "messages": [user(q, 1), bot(a)]}, [jpg])


def _held_out(key: str, n_mod: int = 14) -> bool:
    return int(hashlib.md5(key.encode()).hexdigest(), 16) % n_mod == 0


class ERQA:
    """RoboBrain 2.0's ERQA-style training subset (7k embodied-reasoning
    questions). Every 14th sample by id hash (~500) is held out (`split`
    "val")."""

    def __init__(self, split: str = "train"):
        self.split = split

    def chunks(self):
        return [0]

    def convert(self, _, w: ShardWriter, rng):
        base = f"{RAW}/RoboBrain2.0-ERQA-Train-Data-Subset"
        for r in load_json(f"{base}/ERQA_data_7k.json"):
            if _held_out(str(r["id"])) != (self.split == "val"):
                continue
            paths = r["image"] if isinstance(r["image"], list) else [r["image"]]
            try:
                jpgs = [encode_image(read_bytes(f"{base}/image/{p}"))[0] for p in paths]
            except BAD_DATA:
                continue
            msgs = llava_messages(r["conversations"], len(jpgs))
            if msgs is None:
                continue
            w.write({"id": f"erqa_{r['id']}", "source": "erqa", "task": "embodied_qa",
                     "images": [{"label": None}] * len(jpgs), "enable_thinking": False,
                     "messages": msgs}, jpgs)


ROBOT_TOOLS = [
    {"name": "execute_action", "description": (
        "Carry out one manipulation step with the robot arm, described as a "
        "short imperative phrase (e.g. \"grasp the cup\")."),
     "parameters": {"type": "object", "properties": {
         "action": {"type": "string", "description": "The step to perform."}},
         "required": ["action"]}},
    {"name": "point_to", "description": (
        "Mark one or more image locations for the robot to act on, as [x, y] "
        "pairs on a 0-1000 grid relative to the image (x right, y down)."),
     "parameters": {"type": "object", "properties": {
         "points": {"type": "array", "items": {"type": "array", "items": {
             "type": "integer"}}, "description": "[[x, y], ...]"}},
         "required": ["points"]}},
    {"name": "grasp_region", "description": (
        "Act on the object inside a box [x1, y1, x2, y2] (0-1000 grid)."),
     "parameters": {"type": "object", "properties": {
         "box": {"type": "array", "items": {"type": "integer"}}},
         "required": ["box"]}},
    {"name": "follow_trajectory", "description": (
        "Move the end effector through image waypoints [[x, y], ...] (0-1000 "
        "grid), in order."),
     "parameters": {"type": "object", "properties": {
         "points": {"type": "array", "items": {"type": "array", "items": {
             "type": "integer"}}}}, "required": ["points"]}},
]
# Stage 2 held these shards out (data/VLM/val on Mriya); they give the
# tool-call val split
STAGE2_VAL_SHARDS = {"sharerobot_planning-00001-000.tar", "robopoint-00040-000.tar",
                     "sharerobot_afftraj-00010-000.tar"}
_STEP = re.compile(r'\d+-"([^"]+)"')
_XY = re.compile(r'x\d*="(\d+)"\s+y\d*="(\d+)"')
_BOX = re.compile(r'x1="(\d+)"\s+y1="(\d+)"\s+x2="(\d+)"\s+y2="(\d+)"')
PLAN_TASKS = {"planning_task", "planning_with_context_task", "generative_affordance_task",
              "planning_remaining_steps_task"}
_FORMAT_TAIL = re.compile(r"\s*(Answer with (a box|points|a point|a sequence of points)\.|"
                          r"Give a bounding box\.|Give its 2D trajectory as points\.)\s*$")


def robot_tool_calls(meta: dict) -> list[dict] | None:
    """The ground-truth answer of a ShareRobot / RoboPoint sample as robot
    tool calls, or None when it is not an action (yes/no, descriptions)."""
    ans = meta["messages"][1]["content"].strip()
    src, task = meta["source"], meta.get("task")
    if src == "sharerobot_planning" and task in PLAN_TASKS:
        steps = _STEP.findall(ans) if task == "planning_remaining_steps_task" \
            else [ans.strip().strip('"')]
        steps = [s.strip() for s in steps if s.strip()]
        return [{"name": "execute_action", "arguments": {"action": s}}
                for s in steps] or None
    if src == "robopoint":
        pts = [[int(x), int(y)] for x, y in _XY.findall(ans)]
        return [{"name": "point_to", "arguments": {"points": pts}}] if pts else None
    if src == "sharerobot_afftraj":
        b = _BOX.search(ans) if ans.startswith("<box") else None
        if b:
            return [{"name": "grasp_region",
                     "arguments": {"box": [int(v) for v in b.groups()]}}]
        pts = [[int(x), int(y)] for x, y in _XY.findall(ans)]
        return [{"name": "follow_trajectory", "arguments": {"points": pts}}] if pts else None
    return None


def iter_shard(path: str):
    """(json, [jpg bytes]) per sample of a converted shard (as vlm/data.py)."""
    with tarfile.open(path) as tar:
        key, meta, imgs = None, None, {}
        for ti in tar:
            k, rest = ti.name.split(".", 1)
            if k != key:
                if meta is not None:
                    yield meta, [imgs[i] for i in range(len(imgs))]
                key, meta, imgs = k, None, {}
            data = tar.extractfile(ti).read()  # pyright: ignore[reportOptionalMemberAccess]
            if rest == "json":
                meta = json.loads(data)
            else:
                imgs[int(rest.split(".")[0])] = data
        if meta is not None:
            yield meta, [imgs[i] for i in range(len(imgs))]


ROBOT_TOOL_P = {"sharerobot_planning": 0.4, "robopoint": 0.3, "sharerobot_afftraj": 1.0}


class RobotTools:
    """ShareRobot planning / affordance / trajectory and RoboPoint answers
    re-posed as robot tool calls (ROBOT_TOOLS offered in the system prompt),
    from the converted shards. The calls equal the ground truth, so they can
    be checked exactly (and serve as RL rewards later). Planning samples are
    taken with probability 0.4, RoboPoint 0.3, affordance/trajectory all.
    `split` "val" converts all of the shards stage 2 held out."""

    def __init__(self, split: str = "train"):
        self.split = split

    def chunks(self):
        return [f for src in ROBOT_TOOL_P for f in sorted(glob.glob(f"{OUT}/{src}/*.tar"))
                if (os.path.basename(f) in STAGE2_VAL_SHARDS) == (self.split == "val")]

    def convert(self, f, w: ShardWriter, rng):
        for meta, jpgs in iter_shard(f):
            if self.split == "train" and rng.random() > ROBOT_TOOL_P[meta["source"]]:
                continue
            calls = robot_tool_calls(meta)
            if not calls:
                continue
            parts = [dict(p) for p in meta["messages"][0]["content"]]
            if parts[-1]["type"] == "text":  # the format instruction no longer applies
                parts[-1]["text"] = _FORMAT_TAIL.sub("", parts[-1]["text"]).strip() \
                    or parts[-1]["text"]
            w.write({**meta, "id": f"tools_{meta['id']}", "source": "robot_tools",
                     "orig_source": meta["source"], "tools": ROBOT_TOOLS,
                     "messages": [{"role": "user", "content": parts},
                                  {"role": "assistant", "content": "", "tool_calls": calls}]},
                    jpgs)


SOURCES = {"recap558k": Recap558K, "refcoco": RefCOCO, "vg": VisualGenome, "sat": SAT,
           "pixmo_points": PixmoPoints, "cosmos_robovqa": CosmosRoboVQA,
           "sharerobot_afftraj": ShareRobotAffTraj, "sharerobot_planning": ShareRobotPlanning,
           "robopoint": RoboPoint, "onevision": OneVision,
           "m4_instruct": M4Instruct, "llava_video": LLaVAVideo,
           "llava_cot": LLaVACoT, "synthdog": SynthDoG,
           # stage 3 (the *_val / *_test sources are held out for task accuracy)
           "robo2vlm": Robo2VLM, "robo2vlm_test": lambda: Robo2VLM("test"),
           "roborefit": RoboRefIt, "roborefit_testA": lambda: RoboRefIt("testA"),
           "roborefit_testB": lambda: RoboRefIt("testB"),
           "erqa": ERQA, "erqa_val": lambda: ERQA("val"),
           "robot_tools": RobotTools, "robot_tools_val": lambda: RobotTools("val")}


# ------------------------------------------------------------------- runner

def _work(args):
    name, out_dir, ci, chunk = args
    done = f"{out_dir}/{ci:05d}.done"
    if os.path.exists(done):
        return load_json(done)
    for f in glob.glob(f"{out_dir}/{name}-{ci:05d}-*"):
        os.remove(f)  # partial output of an interrupted run
    rng = random.Random(f"{name}-{ci}")
    w = ShardWriter(f"{out_dir}/{name}-{ci:05d}")
    t = time.time()
    SOURCES[name]().convert(chunk, w, rng)
    w.close()
    st = {"samples": w.total, "shards": w.n_shard, "sec": round(time.time() - t, 1)}
    with open(done, "w") as f:
        json.dump(st, f)
    return st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("source", choices=sorted(SOURCES))
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit-chunks", type=int, default=0, help="test on the first K chunks")
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    out_dir = f"{a.out}/{a.source}"
    os.makedirs(out_dir, exist_ok=True)
    t = time.time()
    chunks = SOURCES[a.source]().chunks()
    print(f"[{a.source}] {len(chunks)} chunks (listed in {time.time() - t:.0f}s)", flush=True)
    if a.limit_chunks:
        chunks = chunks[:a.limit_chunks]
    jobs = [(a.source, out_dir, i, c) for i, c in enumerate(chunks)]
    total = defaultdict(float)
    with Pool(a.workers) as pool:
        for k, st in enumerate(pool.imap_unordered(_work, jobs), 1):
            for key, v in st.items():
                total[key] += v
            if k % max(1, len(jobs) // 20) == 0 or k == len(jobs):
                print(f"[{a.source}] {k}/{len(jobs)} chunks, {int(total['samples'])} samples, "
                      f"{time.time() - t:.0f}s", flush=True)
    size = sum(os.path.getsize(f) for f in glob.glob(f"{out_dir}/*.tar"))
    stats = {"source": a.source, "chunks": len(jobs), "samples": int(total["samples"]),
             "shards": int(total["shards"]), "gb": round(size / 1e9, 2),
             "complete": not a.limit_chunks}
    with open(f"{out_dir}/stats.json", "w") as f:
        json.dump(stats, f, indent=1)
    print(stats, flush=True)
    if not a.limit_chunks:
        open(f"{out_dir}/DONE", "w").close()


if __name__ == "__main__":
    sys.exit(main())
