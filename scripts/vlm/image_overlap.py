"""Benchmark images that also appear in the training shards.

Two stages per training image:

1. **Candidates:** a 64-bit difference hash (dHash: 9x8 grayscale, sign of
   horizontal gradients) within Hamming distance 4 of a benchmark image's,
   with an aspect ratio within 3% (the converter keeps it), found through 5
   band indexes (pigeonhole: a hash within distance 4 shares one band
   exactly). Resizing to 768 px plus JPEG q90 moves the hash by <= 4 bits
   for ~95% of images (tested on ChartQA/TextVQA), so this is a lower bound.
2. **Verification:** the Pearson correlation of 128x128 grayscale
   thumbnails must be >= 0.995. Stage 1 alone is not enough for templated
   images: different ChartQA charts collide in dHash and still correlate up
   to 0.992 at 128 px, while re-encoded copies correlate >= 0.997.

Near-constant images (fewer than 8 or more than 56 dHash bits set: blank
pages, flat colours) are never matched.

Writes `<bench>/image_overlap.json` (`--output`): per task, the ids of the examples
with a matched image and match counts by training source.
`eval_vlm.py` then reports `<task>_clean_<metric>` on the other examples.

    python scripts/vlm/image_overlap.py --workers=64   # from the repo root
"""
import argparse
import glob
import io
import json
import os
import sys
import tarfile
from collections import Counter, defaultdict
from multiprocessing import Pool

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

SKIP_SOURCES = {"llava_video", "bench", "val", "encoders"}  # video frames, non-shards
BANDS = [(0, 13), (13, 13), (26, 13), (39, 13), (52, 12)]  # (shift, bits)
THUMB, MIN_CORR = 128, 0.995

# Benchmark side, set in the parent before the pool forks (shared read-only)
_HASH: np.ndarray
_AR: np.ndarray
_THUMB: np.ndarray
_INDEX: list[dict[int, list[int]]]
_MAX_DIST = 4


def band_keys(h: int) -> list[int]:
    return [(h >> s) & ((1 << n) - 1) for s, n in BANDS]


def dhash(img: Image.Image) -> int | None:
    img.draft("L", (64, 64))
    a = np.asarray(img.convert("L").resize((9, 8), Image.BILINEAR), dtype=np.int16)
    bits = (a[:, 1:] > a[:, :-1]).flatten()
    if not 8 <= bits.sum() <= 56:
        return None
    return int(np.packbits(bits).view(">u8")[0])


def thumb(data: bytes) -> np.ndarray:
    img = Image.open(io.BytesIO(data))
    img.draft("L", (2 * THUMB, 2 * THUMB))
    return np.asarray(img.convert("L").resize((THUMB, THUMB), Image.BILINEAR), np.uint8)


def corr(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(np.float32).ravel()
    b = b.astype(np.float32).ravel()
    a, b = a - a.mean(), b - b.mean()
    return float(a @ b / (np.sqrt((a @ a) * (b @ b)) + 1e-6))


def describe(data: bytes) -> tuple[int, float] | None:
    """(dHash, aspect ratio), or None for unreadable or flat images."""
    try:
        img = Image.open(io.BytesIO(data))
        ar = img.size[0] / img.size[1]
        h = dhash(img)
    except Exception:  # noqa: BLE001
        return None
    return None if h is None else (h, ar)


def shard_matches(path: str) -> tuple[str, int, list[tuple[int, str]]]:
    """-> (source, images read, [(benchmark index, training sample id)]),
    once per matching training image."""
    n, hits, sid = 0, [], ""
    try:
        with tarfile.open(path) as tar:
            for ti in tar:
                if ti.name.endswith(".json"):  # comes before its images
                    sid = json.loads(tar.extractfile(ti).read())["id"]  # pyright: ignore[reportOptionalMemberAccess]
                    continue
                if not ti.name.endswith(".jpg"):
                    continue
                data = tar.extractfile(ti).read()  # pyright: ignore[reportOptionalMemberAccess]
                n += 1
                d = describe(data)
                if d is None:
                    continue
                h, ar = d
                cands = set()
                for b, key in enumerate(band_keys(h)):
                    cands.update(_INDEX[b].get(key, ()))
                cands = [i for i in cands
                         if (h ^ int(_HASH[i])).bit_count() <= _MAX_DIST
                         and abs(ar / _AR[i] - 1) < 0.03]
                if cands:
                    t = thumb(data)
                    hits += [(i, sid) for i in cands if corr(t, _THUMB[i]) >= MIN_CORR]
    except (tarfile.TarError, OSError) as e:
        print(f"skip {path}: {e}", flush=True)
    return path.split("/")[-2], n, hits


def main():
    global _HASH, _AR, _THUMB, _INDEX, _MAX_DIST
    p = argparse.ArgumentParser()
    p.add_argument("--bench-dir", default="data/VLM/bench")
    p.add_argument("--shards", default="data/VLM")
    p.add_argument("--workers", type=int, default=64)
    p.add_argument("--max-dist", type=int, default=4)
    p.add_argument("--tasks", default=None, help="comma-separated (default: all)")
    p.add_argument("--output", default=None,
                   help="per-task overlap JSON (default <bench-dir>/image_overlap.json)")
    p.add_argument("--blocklist", default=None,
                   help="also write the ids of the matching training samples here "
                        "(train_vlm.py --exclude-samples)")
    p.add_argument("--sources", default=None,
                   help="comma-separated training sources to scan (default: all)")
    args = p.parse_args()
    _MAX_DIST = args.max_dist

    import eval_vlm as E
    tasks = args.tasks.split(",") if args.tasks else list(E.TASKS)
    # Unique benchmark images (by bytes), each with the (task, id)s using it
    uniq: dict[bytes, int] = {}
    users: list[list[tuple[str, str]]] = []
    hashes, ars, thumbs = [], [], []
    n_imgs = Counter()
    for task in tasks:
        for ex in E.TASKS[task][0](args.bench_dir):
            for im in ex["images"]:
                n_imgs[task] += 1
                if im not in uniq:
                    d = describe(im)
                    if d is None:
                        uniq[im] = -1
                        continue
                    uniq[im] = len(users)
                    users.append([])
                    hashes.append(d[0])
                    ars.append(d[1])
                    thumbs.append(thumb(im))
                if uniq[im] >= 0:
                    users[uniq[im]].append((task, ex["id"]))
        print(f"{task}: hashed ({len(users)} unique images so far)", flush=True)
    del uniq
    _HASH = np.array(hashes, dtype=np.uint64)
    _AR = np.array(ars)
    _THUMB = np.stack(thumbs)
    _INDEX = [defaultdict(list) for _ in BANDS]
    for i, h in enumerate(hashes):
        for b, key in enumerate(band_keys(h)):
            _INDEX[b][key].append(i)

    paths = [f for f in sorted(glob.glob(f"{args.shards}/*/*.tar"))
             if f.split("/")[-2] not in SKIP_SOURCES
             and (not args.sources or f.split("/")[-2] in args.sources.split(","))]
    print(f"{len(paths)} training shards", flush=True)
    matched: dict[int, Counter] = defaultdict(Counter)
    n_train = Counter()
    block: dict[str, str] = {}  # training sample id -> its source
    with Pool(args.workers) as pool:
        for k, (src, n, hits) in enumerate(pool.imap_unordered(shard_matches, paths)):
            n_train[src] += n
            for i, sid in hits:
                matched[i][src] += 1
                block[sid] = src
            if k % 100 == 0:
                print(f"{k}/{len(paths)} shards, {len(matched)} benchmark images matched",
                      flush=True)
    out = {}
    for task in tasks:
        ids, by_src, n_hit = set(), Counter(), 0
        for i, srcs in matched.items():
            us = [eid for t, eid in users[i] if t == task]
            if us:
                n_hit += 1
                ids.update(us)
                by_src.update(srcs.keys())
        out[task] = {"images": n_imgs[task], "matched_images": n_hit,
                     "matched_examples": len(ids), "ids": sorted(ids),
                     "by_source": dict(by_src.most_common())}
        print(f"{task:15s} {len(ids):6d} examples ({n_hit} unique images) use a "
              f"training image; by source {dict(by_src.most_common(4))}")
    out["_train_images"] = dict(n_train)
    if args.blocklist:
        with open(args.blocklist, "w") as f:
            json.dump({"ids": sorted(block), "by_source": Counter(block.values()),
                       "tasks": tasks}, f)
        print(f"blocklist: {len(block)} training samples "
              f"{dict(Counter(block.values()).most_common())}")
    with open(args.output or f"{args.bench_dir}/image_overlap.json", "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
