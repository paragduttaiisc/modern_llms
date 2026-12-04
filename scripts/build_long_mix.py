"""Build the long-document part of the long-context (8k) training mix.

Long-context extension trains on documents that are actually long, so the
model sees real dependencies beyond its old 2,048-token context. This
script collects ~0.95B tokens of documents of at least 4,096 tokens (8,192
for books) and writes them as shards in the usual format (1-D uint16 `.npy`,
exactly `--shard-tokens` tokens, <|endoftext|> after each document, all
sources shuffled together). The short-document part of the mix is the
existing HQ10B shards; `run_long.sh` combines both in one manifest.

Sources (quotas in tokens, after the length filter):
  - pg19: public-domain books (PG-19), >= 8,192 tokens, 0.35B.
  - arxiv: arXiv papers (OLMo mix, from RedPajama), >= 4,096, 0.20B.
  - stack_repos: repository-level Python from the-stack: the files of one
    repo concatenated in path order, in the StarCoder repo format
    (`<|reponame|>name`, then `<|filename|>path` + content per file),
    >= 4,096, 0.25B. Teaches cross-file code context.
  - hq_*: documents >= 4,096 tokens already tokenized by the HQ10B build
    (FineWeb-Edu, Wikipedia, FineMath, StackExchange), 0.15B.

Stages, run in order (each can be rerun; finished work is skipped):

    python scripts/build_long_mix.py decon    --out OUT --decon-from HQ_BUILD
    python scripts/build_long_mix.py stack    --out OUT --stack-dir STACK_PY
    python scripts/build_long_mix.py tokenize --out OUT --workers 16
    python scripts/build_long_mix.py mix      --out OUT

  - decon: copies the HQ build's eval-set n-grams (same decontamination).
  - stack: groups the-stack's Python files by repo (one metadata pass
    over the local parquet files, then one content pass) and writes the
    selected repos to `raw/stack_repos/part_NN.jsonl.gz`.
  - tokenize / mix: the HQ builder's stages (see build_hq_mix.py) with the
    sources above. `OUT/tokenizer/tokenizer.json` must be the project
    tokenizer.
"""
import argparse
import collections
import contextlib
import gzip
import json
import random
import shutil
import sys
from pathlib import Path

import build_hq_mix as hq

HQ_TOK = "/data3/parag/llm_hq/build/tok"


def sources(out: Path) -> list[dict]:
    return [
        {"name": "pg19", "repo": "emozilla/pg19", "prefix": "data/train-",
         "fmt": "parquet", "quota": 0.35e9, "min_tokens": 8192,
         "batch": 64},  # ~1,000 books per file: bound worker memory
        # ~1.1 GB gzipped files: split into line-interleaved chunks so
        # several workers share one file and the quota isn't overshot.
        {"name": "arxiv", "repo": "allenai/olmo-mix-1124",
         "prefix": "data/arxiv/train/", "fmt": "jsonl", "quota": 0.20e9,
         "min_tokens": 4096, "split": 16},
        {"name": "stack_repos", "local": str(out / "raw" / "stack_repos"),
         "fmt": "jsonl", "quota": 0.25e9, "min_tokens": 4096},
        {"name": "hq_fineweb_edu4", "tok_dir": f"{HQ_TOK}/fineweb_edu4",
         "quota": 0.06e9, "min_tokens": 4096},
        {"name": "hq_wiki", "tok_dir": f"{HQ_TOK}/wiki",
         "quota": 0.05e9, "min_tokens": 4096},
        {"name": "hq_finemath4", "tok_dir": f"{HQ_TOK}/finemath4",
         "quota": 0.03e9, "min_tokens": 4096},
        {"name": "hq_stackexchange", "tok_dir": f"{HQ_TOK}/stackexchange",
         "quota": 0.01e9, "min_tokens": 4096},
    ]


def cmd_decon(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name in ("decon_ngrams.npy", "decon_report.json"):
        shutil.copy(Path(args.decon_from) / name, out / name)
    print("copied decontamination n-grams from", args.decon_from)


# Same quality filters as StarCoder's data (drops minified / data files).
def _good_file(avg_line, max_line, alnum) -> bool:
    return avg_line <= 100 and max_line <= 1000 and alnum >= 0.25


def cmd_stack(args):
    """Repo-level documents from the-stack's Python parquet files.

    A repo's files are spread over many of the 206 parquet files, so the
    grouping needs a global pass. Repos with >= 3 kept files and 16 KB to
    1 MB of code are candidates (smaller ones are rarely 4k tokens, larger
    ones are mostly generated SDKs or data). Candidates are taken in a
    seeded random order until ~1.4x the quota in characters (tokenization
    and the 4,096-token filter then trim it).
    """
    import pyarrow.parquet as pq
    out = Path(args.out) / "raw" / "stack_repos"
    if (out / "DONE").exists():
        print("stack_repos already built")
        return
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(Path(args.stack_dir).glob("*.parquet"))
    meta_cols = ["max_stars_repo_name", "size", "avg_line_length",
                 "max_line_length", "alphanum_fraction"]
    n_files = collections.Counter()
    n_chars = collections.Counter()
    for i, f in enumerate(files):
        t = pq.read_table(f, columns=meta_cols).to_pydict()
        for r, s, a, m, al in zip(*(t[col] for col in meta_cols)):
            if _good_file(a, m, al):
                n_files[r] += 1
                n_chars[r] += s
        if i % 20 == 0:
            print(f"metadata {i + 1}/{len(files)}", flush=True)
    cands = sorted(r for r in n_files
                   if n_files[r] >= 3 and 16_000 <= n_chars[r] <= 1_000_000)
    random.Random(args.seed).shuffle(cands)
    quota = next(s["quota"] for s in sources(Path(args.out))
                 if s["name"] == "stack_repos")
    budget = quota * 3.3 * 1.4  # ~3.3 characters per code token
    chosen, total = set(), 0
    for r in cands:
        if total >= budget:
            break
        chosen.add(r)
        total += n_chars[r]
    print(f"{len(cands)} candidate repos; chose {len(chosen)} "
          f"({total / 1e9:.2f}G chars)", flush=True)

    repo_files: dict[str, list] = collections.defaultdict(list)
    cols = ["max_stars_repo_name", "max_stars_repo_path", "content",
            "avg_line_length", "max_line_length", "alphanum_fraction"]
    for i, f in enumerate(files):
        t = pq.read_table(f, columns=cols).to_pydict()
        for r, p, c, a, m, al in zip(*(t[col] for col in cols)):
            if r in chosen and _good_file(a, m, al):
                repo_files[r].append((p, c))
        if i % 20 == 0:
            print(f"content {i + 1}/{len(files)}", flush=True)
    repos = sorted(repo_files)
    random.Random(args.seed + 1).shuffle(repos)
    n_parts = 16
    with contextlib.ExitStack() as stack:
        outs = [stack.enter_context(gzip.open(
            out / f"part_{k:02d}.jsonl.gz.tmp", "wt", encoding="utf-8"))
            for k in range(n_parts)]
        for j, r in enumerate(repos):
            parts = [f"<|reponame|>{r}\n"]
            for p, c in sorted(repo_files[r]):
                parts.append(f"<|filename|>{p}\n{c}\n")
            outs[j % n_parts].write(
                json.dumps({"text": "".join(parts)}) + "\n")
    for k in range(n_parts):
        tmp = out / f"part_{k:02d}.jsonl.gz.tmp"
        tmp.rename(out / f"part_{k:02d}.jsonl.gz")
    (out / "DONE").write_text(json.dumps(
        {"repos": len(repos), "chars": total, "seed": args.seed}))
    print(f"wrote {len(repos)} repos to {out}")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["decon", "stack", "tokenize", "mix"])
    p.add_argument("--out", required=True,
                   help="work dir; must contain tokenizer/tokenizer.json")
    p.add_argument("--decon-from", default="/data3/parag/llm_hq/build",
                   help="build dir whose decon_ngrams.npy is reused")
    p.add_argument("--stack-dir", default=None,
                   help="local directory of the-stack data/python parquet files")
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
    if args.stage == "decon":
        cmd_decon(args)
    elif args.stage == "stack":
        if not args.stack_dir:
            p.error("stack needs --stack-dir")
        cmd_stack(args)
    elif args.stage == "tokenize":
        hq.cmd_tokenize(args, sources(Path(args.out)))
    else:
        hq.cmd_mix(args, sources(Path(args.out)))


if __name__ == "__main__":
    sys.exit(main())
