"""Packed multimodal training windows from the WebDataset shards.

The shards are made by `scripts/vlm/convert_vlm.py`: each sample is
`<key>.json` (chat messages whose user content may hold image parts) plus
`<key>.<i>.jpg`. Here every sample is

1. **rendered** with `utils/chat.py`; an image part becomes
   `<|vision_start|>` + N x `<|image_pad|>` + `<|vision_end|>` + newline, with
   N = 144 (single images; 64 with probability `p64`) or 64 (3+ images);
2. **packed** greedily with other samples into windows of `block_size + 1`
   tokens (per-sample segment ids, padding = segment 255), the same layout as
   `SFTDataset`, so RoPE restarts and attention stays within each sample;
3. **yielded** as `SFTDataset.example(...)` fields plus `pixel_values` (uint8
   [n, 3, 384, 384], each image squashed to a square crop) and
   `image_tokens` [n] (144 or 64 per image).

**Text replay** (`text_manifest`, `text_frac`): a share of the training
windows are whole text windows of the text SFT build (`data/SFT`, made by
`scripts/build_sft_mix.py`, same 8,193-token layout) with no images, so chat,
tool and think skills keep training. Each stream walks its own slice of a
seeded permutation of those windows.

**Streams:** every (rank, DataLoader worker) pair reads its own subset of the
shards (training) or every k-th sample (eval), so no batch is duplicated
across ranks. Training mixes sources by weight, shuffles with a buffer, and
loops forever with a new shard order per epoch. A resumed run reshuffles
with a different seed instead of skipping exactly.
"""
import glob
import io
import json
import os
import random
import tarfile

import numpy as np
import torch
from PIL import Image
from torch.utils.data import IterableDataset, get_worker_info

from utils.chat import render_text
from utils.data_utils import SFTDataset

from .model import CROP

PAD_SEG = 255


def image_block(n_tokens: int) -> str:
    return "<|vision_start|>" + "<|image_pad|>" * n_tokens + "<|vision_end|>\n"


def to_chat(messages: list[dict], n_tokens: int) -> list[dict]:
    """Replace image parts by their token block (text content for chat.py)."""
    out = []
    for m in messages:
        c = m.get("content")
        if isinstance(c, list):
            c = "".join(image_block(n_tokens) if p["type"] == "image" else p["text"]
                        for p in c)
            m = {**m, "content": c}
        out.append(m)
    return out


def load_crop(jpg: bytes) -> torch.Tensor:
    img = Image.open(io.BytesIO(jpg))
    img.draft("RGB", (CROP, CROP))
    img = img.convert("RGB").resize((CROP, CROP), Image.BICUBIC)
    return torch.from_numpy(np.asarray(img).copy()).permute(2, 0, 1)


def iter_tar(path: str):
    """Yield (json dict, [jpg bytes]) per sample of one shard."""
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


class VLMDataset(IterableDataset):
    """Packed VLM windows (see the module doc).

    Args:
        sources: list of (glob of .tar shards, weight).
        tokenizer: the project tokenizer.
        block_size: model context; windows are block_size + 1 tokens.
        train: shuffle, mix and loop forever (else read once, in order).
        p64: probability of 64 tokens (instead of 144) for 1-2 image samples.
        max_images: cap on images per window (encoder memory).
        seed: base seed; add the resume step to reshuffle on restarts.
        exclude: JSON file with {"ids": [...]}: sample ids to skip, e.g. the
            training samples whose image matches a benchmark image
            (scripts/vlm/image_overlap.py --blocklist).
    """

    def __init__(self, sources: list[tuple[str, float]], tokenizer, block_size: int,
                 train: bool = True, p64: float = 0.3, max_images: int = 48,
                 shuffle_buffer: int = 2000, seed: int = 0,
                 text_manifest: str | None = None, text_frac: float = 0.0,
                 exclude: str | None = None) -> None:
        self.sources = []
        for pattern, weight in sources:
            shards = sorted(glob.glob(pattern))
            if not shards:
                raise FileNotFoundError(pattern)
            self.sources.append((shards, weight))
        self.exclude: set[str] = set()
        if exclude:
            with open(exclude) as f:
                self.exclude = set(json.load(f)["ids"])
        self.tok = tokenizer
        self.window = block_size + 1
        self.train, self.p64, self.max_images = train, p64, max_images
        self.shuffle_buffer, self.seed = shuffle_buffer, seed
        self.pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
        self.image_pad_id = tokenizer.convert_tokens_to_ids("<|image_pad|>")
        self.text_frac = text_frac if train else 0.0
        self.text_prefixes: list[str] = []
        if self.text_frac > 0:
            if not text_manifest:
                raise ValueError("text_frac > 0 needs text_manifest")
            self.text_prefixes = _manifest_prefixes(text_manifest, "train", self.window)

    # --------------------------------------------------------------- streams
    def _stream_index(self) -> tuple[int, int]:
        rank = int(os.environ.get("RANK", 0))
        world = int(os.environ.get("WORLD_SIZE", 1))
        info = get_worker_info()
        wid, nw = (info.id, info.num_workers) if info else (0, 1)
        return rank * nw + wid, world * nw

    def _samples_of(self, shards: list[str], rng: random.Random, sid: int, n: int):
        epoch = 0
        while True:
            order = list(range(len(shards)))
            if self.train:
                random.Random(f"{self.seed}-{epoch}").shuffle(order)
            # Training: whole shards per stream (stride n, wrapping if there
            # are fewer shards than streams). Eval: every n-th sample.
            mine = [shards[order[i % len(order)]] for i in
                    range(sid, max(len(order), n), n)] if self.train else shards
            k = 0
            for path in mine:
                for item in iter_tar(path):
                    if item[0].get("id") in self.exclude:
                        continue
                    if self.train or k % n == sid:
                        yield item
                    k += 1
            if not self.train:
                return
            epoch += 1

    def _mixed(self, rng: random.Random, sid: int, n: int):
        its = [self._samples_of(s, rng, sid, n) for s, _ in self.sources]
        weights = [w for _, w in self.sources]
        if not self.train:
            for it in its:
                yield from it
            return
        buf = []
        while True:
            i = rng.choices(range(len(its)), weights)[0]
            buf.append(next(its[i]))
            if len(buf) >= self.shuffle_buffer:
                yield buf.pop(rng.randrange(len(buf)))

    # --------------------------------------------------------------- samples
    def encode(self, meta: dict, jpgs: list[bytes], rng: random.Random):
        """-> (ids, mask, crops, tokens per image) or None if unusable."""
        n_img = len(jpgs)
        n_tok = 64 if n_img > 2 or rng.random() < self.p64 else 144
        text, spans = render_text(to_chat(meta["messages"], n_tok), meta.get("tools"),
                                  enable_thinking=meta.get("enable_thinking", False))
        enc = self.tok(text, add_special_tokens=False, return_offsets_mapping=True)
        ids = enc["input_ids"]
        if len(ids) > self.window or ids.count(self.image_pad_id) != n_img * n_tok:
            return None
        mask, k = [], 0
        for start, _ in enc["offset_mapping"]:
            while k < len(spans) and spans[k][1] <= start:
                k += 1
            mask.append(int(k < len(spans) and spans[k][0] <= start))
        try:
            crops = [load_crop(j) for j in jpgs]
        except Exception:  # noqa: BLE001  (corrupt image: skip the sample)
            return None
        return ids, mask, crops, [n_tok] * n_img

    def _window(self, items) -> dict[str, torch.Tensor]:
        tokens = np.full(self.window, self.pad_id, dtype=np.int64)
        mask = np.zeros(self.window, dtype=np.int64)
        seg = np.full(self.window, PAD_SEG, dtype=np.int64)
        crops, counts, pos = [], [], 0
        for s, (ids, m, c, nt) in enumerate(items):
            tokens[pos:pos + len(ids)] = ids
            mask[pos:pos + len(ids)] = m
            seg[pos:pos + len(ids)] = s
            pos += len(ids)
            crops += c
            counts += nt
        ex = SFTDataset.example(tokens, mask, seg)
        # An image block cut by the window's last token would leave a pad
        # token in the inputs without a feature: the packer never does that
        # (samples are never split), so input pads == features.
        ex["pixel_values"] = torch.stack(crops) if crops else \
            torch.zeros(0, 3, CROP, CROP, dtype=torch.uint8)
        ex["image_tokens"] = torch.tensor(counts, dtype=torch.long)
        n_pad_in = int((ex["input_ids"] == self.image_pad_id).sum())
        if n_pad_in != sum(counts):  # last token of the window was a pad
            raise AssertionError((n_pad_in, sum(counts)))
        return ex

    def _text_windows(self, sid: int, n: int):
        """Endless text-only windows: this stream's slice of a seeded
        permutation of all text SFT windows, a new permutation per epoch."""
        arrays = [{k: np.load(f"{p}.{k}.npy", mmap_mode="r")
                   for k in ("tokens", "mask", "seg")} for p in self.text_prefixes]
        counts = [a["tokens"].shape[0] for a in arrays]
        starts = np.cumsum([0] + counts)
        epoch = 0
        while True:
            perm = np.random.default_rng([self.seed, epoch, 7]).permutation(starts[-1])
            for g in perm[sid::n]:
                f = int(np.searchsorted(starts, g, side="right")) - 1
                r = int(g - starts[f])
                a = arrays[f]
                yield text_example(a["tokens"][r], a["mask"][r], a["seg"][r])
            epoch += 1

    def __iter__(self):
        sid, n = self._stream_index()
        text = self._text_windows(sid, n) if self.text_frac > 0 else None
        trng = random.Random(f"{self.seed}-text{sid}")
        for ex in self._vlm_windows(sid, n):
            while text is not None and trng.random() < self.text_frac:
                yield next(text)
            yield ex

    def _vlm_windows(self, sid: int, n: int):
        rng = random.Random(f"{self.seed}-stream{sid}")
        items, used, n_img = [], 0, 0
        for meta, jpgs in self._mixed(rng, sid, n):
            e = self.encode(meta, jpgs, rng)
            if e is None:
                continue
            # Window = block_size + 1 tokens; the final token is only a
            # target, so a sample must not end on an image pad there.
            if items and (used + len(e[0]) > self.window
                          or n_img + len(e[2]) > self.max_images):
                yield self._window(items)
                items, used, n_img = [], 0, 0
            items.append(e)
            used += len(e[0])
            n_img += len(e[2])
        if items:
            yield self._window(items)


def _manifest_prefixes(manifest: str, subset: str, window: int) -> list[str]:
    with open(manifest) as f:
        data = json.load(f)
    if data["window"] != window:
        raise ValueError(f"{manifest}: window {data['window']} != {window}")
    root = os.path.dirname(os.path.abspath(manifest))
    return [os.path.join(root, p) for p in data[subset]]


def text_example(tokens, mask, seg) -> dict[str, torch.Tensor]:
    """A packed text SFT window as a VLM example (no images)."""
    ex = SFTDataset.example(np.asarray(tokens), np.asarray(mask), np.asarray(seg))
    ex["pixel_values"] = torch.zeros(0, 3, CROP, CROP, dtype=torch.uint8)
    ex["image_tokens"] = torch.zeros(0, dtype=torch.long)
    return ex


class TextWindows(IterableDataset):
    """One validation split of the text SFT build (e.g. `val_chat`), read
    once in order and split across ranks/workers, in the VLM batch format:
    text-regression loss during VLM training."""

    def __init__(self, manifest: str, subset: str, block_size: int,
                 max_windows: int | None = None) -> None:
        self.prefixes = _manifest_prefixes(manifest, subset, block_size + 1)
        self.max_windows = max_windows

    def __iter__(self):
        rank = int(os.environ.get("RANK", 0))
        world = int(os.environ.get("WORLD_SIZE", 1))
        info = get_worker_info()
        wid, nw = (info.id, info.num_workers) if info else (0, 1)
        # Window k goes to rank k % world (so every rank gets the same count
        # when max_windows is a multiple of world), then to that rank's
        # workers in turn.
        k = 0
        for p in self.prefixes:
            a = {key: np.load(f"{p}.{key}.npy", mmap_mode="r")
                 for key in ("tokens", "mask", "seg")}
            for r in range(a["tokens"].shape[0]):
                if self.max_windows is not None and k >= self.max_windows:
                    return
                if k % world == rank and (k // world) % nw == wid:
                    yield text_example(a["tokens"][r], a["mask"][r], a["seg"][r])
                k += 1


def collate(batch: list[dict]) -> dict[str, torch.Tensor]:
    out = {k: torch.stack([b[k] for b in batch]) for k in batch[0]
           if k not in ("pixel_values", "image_tokens")}
    out["pixel_values"] = torch.cat([b["pixel_values"] for b in batch])
    out["image_tokens"] = torch.cat([b["image_tokens"] for b in batch])
    return out
