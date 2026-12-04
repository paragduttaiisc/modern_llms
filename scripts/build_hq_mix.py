"""Build a ~10B-token high-quality mix for continued pretraining.

Downloads curated datasets from the HF Hub, filters and decontaminates
them, tokenizes them with the project tokenizer, and writes shards in the
same format as the main corpus: 1-D uint16 `.npy` files of exactly
`--shard-tokens` tokens (default 2e7), each document followed by
<|endoftext|> (id 0), documents running across shard boundaries. Unlike
the main corpus (one source per shard), documents from every source are
shuffled together, so each shard is a mix of all sources.

Stages (each can be rerun; finished work is skipped):

    python scripts/build_hq_mix.py decon  --out OUT
    python scripts/build_hq_mix.py tokenize --out OUT --workers 16
    python scripts/build_hq_mix.py mix --out OUT

  - decon: 13-word n-grams (lowercased \\w+ words, hashed) of the eval
    sets we report (HellaSwag, MMLU, GSM8K, HumanEval, MBPP, ARC, ...).
    A training document containing any of them is dropped.
  - tokenize: for each source, downloads files (in a seeded random order)
    and tokenizes them until the source's token quota is reached. One
    output per input file: `tok/<source>/<n>.bin` (uint16 tokens, EOS
    after each document) and `<n>.len.npy` (document lengths incl. EOS).
  - mix: takes documents per source in file order up to its quota,
    shuffles all documents together, writes `shards/val_000000.npy`
    (the first `--val-tokens` tokens) and `shards/shard_NNNNNN.npy`, and
    a summary in `shards/stats.json`. A trailing partial shard is dropped.

Gated datasets need HF_TOKEN in the environment (none of the defaults are
gated).

Other builders (`scripts/build_long_mix.py`) reuse these stages with their
own source lists. Extra source keys they use:
  - "local": a local directory of files instead of a Hub repo ("repo" and
    "prefix" are then ignored).
  - "min_tokens": drop documents shorter than this (EOS included), so the
    quota counts only documents that are kept.
  - "batch": documents read per batch (default 1024); smaller for very
    long documents such as books, which bounds a worker's memory.
  - "tok_dir": at the mix stage, take documents from another build's
    `tok/<name>` (already tokenized) instead of this build's.
"""
import argparse
import gzip
import json
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

# Each source: Hub repo, file prefix, format, token quota, optional filter.
SOURCES = [
    {"name": "fineweb_edu4", "repo": "HuggingFaceFW/fineweb-edu",
         "prefix": "sample/100BT/", "fmt": "parquet", "quota": 3.0e9,
         "columns": ["text", "int_score"], "min_int_score": 4},
    {"name": "finemath4", "repo": "HuggingFaceTB/finemath",
         "prefix": "finemath-4plus/", "fmt": "parquet", "quota": 1.5e9},
    {"name": "cosmopedia_v2", "repo": "HuggingFaceTB/smollm-corpus",
         "prefix": "cosmopedia-v2/", "fmt": "parquet", "quota": 1.0e9},
    {"name": "opc_algorithmic", "repo": "OpenCoder-LLM/opc-annealing-corpus",
         "prefix": "algorithmic_corpus/", "fmt": "jsonl", "quota": 0.95e9},
    {"name": "opc_snippet", "repo": "OpenCoder-LLM/opc-annealing-corpus",
         "prefix": "synthetic_code_snippet/", "fmt": "jsonl", "quota": 0.8e9},
    {"name": "opc_qa", "repo": "OpenCoder-LLM/opc-annealing-corpus",
         "prefix": "synthetic_qa/", "fmt": "jsonl", "quota": 0.75e9},
    {"name": "tulu_math", "repo": "allenai/dolmino-mix-1124",
         "prefix": "data/math/tulu_math/", "fmt": "jsonl", "quota": 0.25e9},
    {"name": "tinygsm_mind", "repo": "allenai/dolmino-mix-1124",
         "prefix": "data/math/tinyGSM-MIND/", "fmt": "jsonl", "quota": 0.35e9},
    {"name": "mathcoder2", "repo": "allenai/dolmino-mix-1124",
         "prefix": "data/math/mathcoder2-synthmath/", "fmt": "jsonl", "quota": 0.3e9},
    {"name": "metamath", "repo": "allenai/dolmino-mix-1124",
         "prefix": "data/math/metamath-owmfilter/", "fmt": "jsonl", "quota": 0.1e9},
    # Two multi-GB files: each is split into 16 line-interleaved chunks so
    # several workers can share one file.
    {"name": "wiki", "repo": "allenai/dolmino-mix-1124",
         "prefix": "data/wiki/", "fmt": "jsonl", "quota": 0.5e9, "split": 16},
    {"name": "stackexchange", "repo": "allenai/dolmino-mix-1124",
         "prefix": "data/stackexchange/", "fmt": "jsonl", "quota": 0.5e9},
]

# Eval sets for decontamination: (repo, config, splits).
EVAL_SETS = [
    ("Rowan/hellaswag", None, ["validation", "test"]),
    ("cais/mmlu", "all", ["test", "validation", "dev"]),
    ("openai/gsm8k", "main", ["test"]),
    ("openai/openai_humaneval", None, ["test"]),
    ("google-research-datasets/mbpp", "full", ["test"]),
    ("allenai/ai2_arc", "ARC-Challenge", ["test"]),
    ("allenai/ai2_arc", "ARC-Easy", ["test"]),
    ("allenai/openbookqa", "main", ["test"]),
    ("allenai/winogrande", "winogrande_xl", ["validation"]),
    ("ybisk/piqa", None, ["validation"]),
]

NGRAM = 13
EOS_ID = 0
WORD_RE = re.compile(r"\w+")
# Odd multipliers for a polynomial hash of NGRAM word hashes (uint64,
# wrapping), fixed so every process computes the same n-gram keys.
_POWS = (np.random.default_rng(1234).integers(
    1, 2**63, size=NGRAM, dtype=np.uint64) * np.uint64(2) + np.uint64(1))


def ngram_keys(text: str) -> np.ndarray:
    """Hashed 13-word n-grams of `text` (lowercased \\w+ words), uint64."""
    import xxhash
    words = WORD_RE.findall(text.lower())
    if len(words) < NGRAM:
        return np.empty(0, dtype=np.uint64)
    h = np.fromiter((xxhash.xxh64_intdigest(w) for w in words),
                    dtype=np.uint64, count=len(words))
    win = np.lib.stride_tricks.sliding_window_view(h, NGRAM)
    with np.errstate(over="ignore"):
        return (win * _POWS).sum(axis=1, dtype=np.uint64)


def _strings(x):
    """All strings inside a (nested) dataset row value."""
    if isinstance(x, str):
        yield x
    elif isinstance(x, dict):
        for v in x.values():
            yield from _strings(v)
    elif isinstance(x, (list, tuple)):
        for v in x:
            yield from _strings(v)


def cmd_decon(args):
    from datasets import load_dataset
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    keys, report = [], {}
    for repo, config, splits in EVAL_SETS:
        for split in splits:
            name = f"{repo}:{config}:{split}"
            try:
                ds = load_dataset(repo, config, split=split)
            except Exception as e:  # noqa: BLE001
                print(f"SKIP {name}: {type(e).__name__}: {str(e)[:150]}")
                report[name] = f"skipped: {type(e).__name__}"
                continue
            n0 = sum(len(k) for k in keys)
            for row in ds:
                keys.append(ngram_keys(" ".join(_strings(row))))
            n = sum(len(k) for k in keys) - n0
            print(f"{name}: {len(ds)} rows, {n} n-grams")
            report[name] = {"rows": len(ds), "ngrams": n}
    all_keys = np.unique(np.concatenate(keys))
    np.save(out / "decon_ngrams.npy", all_keys)
    (out / "decon_report.json").write_text(json.dumps(report, indent=1))
    print(f"saved {len(all_keys)} unique n-grams")


# ---------------------------------------------------------------- tokenize

_W: dict = {}


def _worker_init(out: str):
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["RAYON_NUM_THREADS"] = "1"
    from tokenizers import Tokenizer
    _W["tok"] = Tokenizer.from_file(
        str(Path(out) / "tokenizer" / "tokenizer.json"))
    _W["decon"] = np.load(Path(out) / "decon_ngrams.npy")


def _iter_docs(path: str, src: dict, chunk: int, n_chunks: int,
               batch: int = 1024):
    """Batches of (text, keep) from one downloaded file. JSONL files can be
    read as chunk `chunk` of `n_chunks` (every n_chunks-th line)."""
    if src["fmt"] == "parquet":
        import pyarrow.parquet as pq
        pf = pq.ParquetFile(path)
        for b in pf.iter_batches(batch_size=batch,
                                 columns=src.get("columns", ["text"])):
            d = b.to_pydict()
            texts = d["text"]
            if "min_int_score" in src:
                keep = [s is not None and s >= src["min_int_score"]
                        for s in d["int_score"]]
            else:
                keep = [True] * len(texts)
            yield texts, keep
    else:
        opener = gzip.open if path.endswith(".gz") else open
        with opener(path, "rt", encoding="utf-8") as f:
            texts = []
            for i, line in enumerate(f):
                if n_chunks > 1 and i % n_chunks != chunk:
                    continue
                line = line.strip()
                if not line:
                    continue
                texts.append(json.loads(line).get("text") or "")
                if len(texts) == batch:
                    yield texts, [True] * len(texts)
                    texts = []
            if texts:
                yield texts, [True] * len(texts)


def _process_file(job):
    """Download one file, filter/decontaminate/tokenize it, save outputs."""
    src, (path, chunk, n_chunks), idx, out, max_docs = job
    from huggingface_hub import hf_hub_download
    tok, decon = _W["tok"], _W["decon"]
    odir = Path(out) / "tok" / src["name"]
    odir.mkdir(parents=True, exist_ok=True)
    stem = odir / f"{idx:05d}"
    if (stem.with_suffix(".len.npy")).exists():
        return json.loads(stem.with_suffix(".json").read_text())
    t0 = time.time()
    if src.get("local"):
        local = path
    else:
        local = hf_hub_download(src["repo"], path, repo_type="dataset",
                                local_dir=str(Path(out) / "raw" / src["name"]))
    t_dl = time.time() - t0
    chunks, lens = [], []
    st: dict[str, Any] = {"source": src["name"], "file": path, "chunk": chunk, "idx": idx, "docs_seen": 0,
              "docs_filtered": 0, "docs_contaminated": 0, "docs_empty": 0,
              "docs_short": 0, "docs_kept": 0, "tokens": 0}
    min_tokens = src.get("min_tokens", 0)
    for texts, keep in _iter_docs(local, src, chunk, n_chunks,
                                  batch=src.get("batch", 1024)):
        if max_docs and st["docs_seen"] >= max_docs:
            break
        st["docs_seen"] += len(texts)
        kept = []
        for text, k in zip(texts, keep):
            if not k:
                st["docs_filtered"] += 1
                continue
            if not text or not text.strip():
                st["docs_empty"] += 1
                continue
            keys = ngram_keys(text)
            if len(keys):
                pos = np.searchsorted(decon, keys)
                pos[pos == len(decon)] = 0
                if np.any(decon[pos] == keys):
                    st["docs_contaminated"] += 1
                    continue
            kept.append(text)
        if not kept:
            continue
        for enc in tok.encode_batch(kept, add_special_tokens=False):
            ids = enc.ids
            ids.append(EOS_ID)
            if len(ids) < min_tokens:
                st["docs_short"] += 1
                continue
            chunks.append(np.asarray(ids, dtype=np.uint16))
            lens.append(len(ids))
    st["docs_kept"] = len(lens)
    st["tokens"] = int(sum(lens))
    st["sec_download"] = round(t_dl, 1)
    st["sec_total"] = round(time.time() - t0, 1)
    tmp = stem.with_suffix(".bin.tmp")
    with open(tmp, "wb") as f:
        f.writelines(c.tobytes() for c in chunks)
    os.replace(tmp, stem.with_suffix(".bin"))
    stem.with_suffix(".json").write_text(json.dumps(st))
    np.save(str(stem) + ".len.tmp.npy", np.asarray(lens, dtype=np.uint32))
    os.replace(str(stem) + ".len.tmp.npy", stem.with_suffix(".len.npy"))
    return st


def _list_files(src: dict, seed: int) -> list[tuple[str, int, int]]:
    """(path, chunk, n_chunks) jobs for a source, in a seeded random order."""
    from huggingface_hub import HfApi
    exts = (".parquet", ".jsonl", ".jsonl.gz", ".json.gz")
    if src.get("local"):
        files = sorted(str(p) for p in Path(src["local"]).iterdir()
                       if p.name.endswith(exts))
    else:
        files = sorted(
            f.path for f in HfApi().list_repo_tree(
                src["repo"], repo_type="dataset", recursive=True,
                # The listing needs a directory; the prefix may also cover
                # part of a file name (e.g. "data/train-").
                path_in_repo=src["prefix"].rsplit("/", 1)[0])
            if hasattr(f, "size") and f.path.startswith(src["prefix"])
            and f.path.endswith(exts))
    k = src.get("split", 1)
    jobs = [(f, c, k) for f in files for c in range(k)]
    random.Random(f"{seed}:{src['name']}").shuffle(jobs)
    return jobs


def cmd_tokenize(args, all_sources=None):
    out = Path(args.out)
    scale = args.scale
    sources = [s for s in (all_sources or SOURCES)
               if not args.only or s["name"] in args.only
               if not s.get("tok_dir")]
    files = {s["name"]: _list_files(s, args.seed) for s in sources}
    for s in sources:
        print(f"{s['name']}: {len(files[s['name']])} files, "
              f"quota {s['quota'] * scale / 1e9:.3f}B", flush=True)
    with open(out / "tokenize_log.jsonl", "a") as log:
        _schedule(args, sources, files, out, scale, log)


def _schedule(args, sources, files, out, scale, log):
    """Keep `args.workers` files in flight, favouring the source furthest
    from its quota, until every source has (about) reached its quota.
    Files finished in an earlier run are returned from their saved stats
    by `_process_file`, so a rerun resumes."""
    import multiprocessing as mp
    done = {s["name"]: 0 for s in sources}       # tokens finished
    n_done = {s["name"]: 0 for s in sources}     # files finished
    nxt = {s["name"]: 0 for s in sources}        # next file index
    inflight: dict[str, list] = {s["name"]: [] for s in sources}
    quota = {s["name"]: s["quota"] * scale for s in sources}

    def est_per_file(name):
        return done[name] / n_done[name] if n_done[name] else None

    def need(s):
        """True if more files should be started for source s."""
        name = s["name"]
        if nxt[name] >= len(files[name]):
            return False
        target = s["quota"] * scale * 1.02
        per = est_per_file(name)
        if per is None:  # unknown yield: at most 2 files until one is done
            return len(inflight[name]) < 2
        return done[name] + per * len(inflight[name]) < target

    ctx = mp.get_context("spawn")
    with ctx.Pool(args.workers, initializer=_worker_init,
                  initargs=(str(out),), maxtasksperchild=50) as pool:
        while True:
            started = True
            while started and sum(len(v) for v in inflight.values()) \
                    < args.workers:
                started = False
                cands = [s for s in sources if need(s)]
                if not cands:
                    break
                # The source furthest from its quota goes first.
                s = min(cands, key=lambda s: done[s["name"]]
                        / (s["quota"] * scale))
                name = s["name"]
                job = (s, files[name][nxt[name]], nxt[name], str(out),
                       args.max_docs_per_file)
                inflight[name].append(pool.apply_async(_process_file, (job,)))
                nxt[name] += 1
                started = True
            if not any(inflight.values()):
                break
            time.sleep(1)
            for name, lst in inflight.items():
                for r in [r for r in lst if r.ready()]:
                    lst.remove(r)
                    st = r.get()
                    done[name] += st["tokens"]
                    n_done[name] += 1
                    log.write(json.dumps(st) + "\n")
                    log.flush()
                    print(f"[{time.strftime('%H:%M:%S')}] {name} "
                          f"#{st['idx']} +{st['tokens'] / 1e6:.1f}M "
                          f"(kept {st['docs_kept']}/{st['docs_seen']}, "
                          f"contam {st['docs_contaminated']}) "
                          f"{done[name] / 1e9:.3f}/"
                          f"{quota[name] / 1e9:.3f}B "
                          f"dl {st['sec_download']}s tot {st['sec_total']}s",
                          flush=True)
    for s in sources:
        name = s["name"]
        flag = "" if done[name] >= s["quota"] * scale else "  (SHORT)"
        print(f"{name}: {done[name] / 1e9:.3f}B from {n_done[name]} "
              f"files{flag}")


# ---------------------------------------------------------------- mix

def cmd_mix(args, all_sources=None):
    out = Path(args.out)
    sdir = out / "shards"
    sdir.mkdir(exist_ok=True)
    sources = [s for s in (all_sources or SOURCES)
               if not args.only or s["name"] in args.only]
    mmaps, doc_file, doc_off, doc_len, doc_src = [], [], [], [], []
    per_source = {}
    for si, s in enumerate(sources):
        quota = s["quota"] * args.scale
        tdir = Path(s["tok_dir"]) if s.get("tok_dir") else out / "tok" / s["name"]
        min_tokens = s.get("min_tokens", 0)
        stems = sorted(p.name[:-len(".len.npy")]
                       for p in tdir.glob("*.len.npy"))
        taken = 0
        for stem in stems:
            if taken >= quota:
                break
            lens = np.load(tdir / f"{stem}.len.npy").astype(np.int64)
            if not len(lens):
                continue
            offs = np.concatenate([[0], np.cumsum(lens)[:-1]])
            if min_tokens:  # documents from a build without this filter
                keep = lens >= min_tokens
                offs, lens = offs[keep], lens[keep]
                if not len(lens):
                    continue
            # Whole documents until the quota is reached.
            room = quota - taken
            k = int(np.searchsorted(np.cumsum(lens), room, side="left")) + 1
            k = min(k, len(lens))
            fi = len(mmaps)
            mmaps.append(np.memmap(tdir / f"{stem}.bin", dtype=np.uint16,
                                   mode="r"))
            doc_file.append(np.full(k, fi, dtype=np.int32))
            doc_off.append(offs[:k])
            doc_len.append(lens[:k])
            doc_src.append(np.full(k, si, dtype=np.int16))
            taken += int(lens[:k].sum())
        per_source[s["name"]] = {"tokens": taken, "quota": int(quota)}
        print(f"{s['name']}: {taken / 1e9:.3f}B / {quota / 1e9:.3f}B")
    doc_file = np.concatenate(doc_file)
    doc_off = np.concatenate(doc_off)
    doc_len = np.concatenate(doc_len)
    doc_src = np.concatenate(doc_src)
    total = int(doc_len.sum())
    print(f"total {total / 1e9:.3f}B tokens, {len(doc_len)} documents")

    order = np.random.default_rng(args.seed).permutation(len(doc_len))
    shard_tokens = args.shard_tokens
    n_val = args.val_tokens // shard_tokens
    n_train = (total - n_val * shard_tokens) // shard_tokens
    names = [f"val_{i:06d}.npy" for i in range(n_val)]\
        + [f"shard_{i:06d}.npy" for i in range(n_train)]

    buf = np.empty(shard_tokens, dtype=np.uint16)
    fill = 0
    shard_i = 0
    src_tokens = np.zeros((len(names), len(sources)), dtype=np.int64)
    for d in order:
        if shard_i >= len(names):
            break
        f, o, n = int(doc_file[d]), int(doc_off[d]), int(doc_len[d])
        pos = 0
        while pos < n and shard_i < len(names):
            take = min(n - pos, shard_tokens - fill)
            buf[fill:fill + take] = mmaps[f][o + pos:o + pos + take]
            src_tokens[shard_i, doc_src[d]] += take
            fill += take
            pos += take
            if fill == shard_tokens:
                path = sdir / names[shard_i]
                if not path.exists():
                    np.save(str(path) + ".tmp.npy", buf)
                    os.replace(str(path) + ".tmp.npy", path)
                shard_i += 1
                fill = 0
                if shard_i % 50 == 0:
                    print(f"{shard_i}/{len(names)} shards", flush=True)
    share = src_tokens / src_tokens.sum(axis=1, keepdims=True)
    stats = {
        "total_tokens_selected": total,
        "shard_tokens": shard_tokens,
        "val_shards": n_val, "train_shards": n_train,
        "tokens_written": int(len(names) * shard_tokens),
        "per_source": per_source,
        "source_share_mean": {s["name"]: float(share[:, i].mean())
                              for i, s in enumerate(sources)},
        "source_share_min": {s["name"]: float(share[:, i].min())
                             for i, s in enumerate(sources)},
        "source_share_max": {s["name"]: float(share[:, i].max())
                             for i, s in enumerate(sources)},
        "seed": args.seed,
    }
    (sdir / "stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["decon", "tokenize", "mix"])
    p.add_argument("--out", required=True,
                   help="work dir; must contain tokenizer/tokenizer.json")
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--scale", type=float, default=1.0,
                   help="multiply every quota (e.g. 0.001 for a test run)")
    p.add_argument("--only", nargs="*", default=None,
                   help="restrict to these source names")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--max-docs-per-file", type=int, default=0,
                   help="stop reading a file after this many documents "
                        "(tests only; 0 = no limit)")
    p.add_argument("--shard-tokens", type=int, default=20_000_000)
    p.add_argument("--val-tokens", type=int, default=20_000_000)
    args = p.parse_args()
    {"decon": cmd_decon, "tokenize": cmd_tokenize, "mix": cmd_mix}[
        args.stage](args)


if __name__ == "__main__":
    sys.exit(main())
