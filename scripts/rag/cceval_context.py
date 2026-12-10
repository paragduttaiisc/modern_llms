"""Write CrossCodeEval task files with our own cross-file context (Python).

    python scripts/rag/cceval_context.py --data data/cceval/data \\
        --repos data/cceval/repos --out data/cceval/ours [--limit N]

Reads `python/line_completion.jsonl`, retrieves from the repo snapshots made
by `fetch_cceval_repos.py`, and writes one file per setting to
`<out>/python/line_completion_<setting>.jsonl` in the dataset's format, so
`cceval.py --extra-data <out>` can evaluate them next to the dataset's own:
  - ours_bm25: `code_graph.BM25Chunks` (the dataset's rg1_bm25 recipe on our
    snapshots; checks that the snapshots match the benchmark's).
  - graph: import-graph units (`PyRepo.retrieve`), most recently used first.
  - graph_bm25: graph units for at most half the budget, then BM25 chunks.
Tasks whose repo is missing keep an empty context (counted in the summary).
The target file and byte-identical copies of it are excluded from retrieval.
"""
import argparse
import json
import os
import sys
import time
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from code_graph import BM25Chunks, PyRepo, format_context

BUDGET = 6000          # characters; cceval.py keeps the first 512 tokens (~1,800 chars of code)
SETTINGS = ("ours_bm25", "graph", "graph_bm25")


def pack(frags: list[tuple[str, str]], budget: int) -> list[tuple[str, str]]:
    out, used = [], 0
    for path, text in frags:
        if used + len(text) > budget and out:
            break
        out.append((path, text))
        used += len(text) + len(path) + 40
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/cceval/data")
    p.add_argument("--repos", default="data/cceval/repos")
    p.add_argument("--out", default="data/cceval/ours")
    p.add_argument("--limit", type=int, default=0)
    a = p.parse_args()

    with open(os.path.join(a.data, "python", "line_completion.jsonl")) as f:
        rows = [json.loads(x) for x in f]
    if a.limit:
        rows = rows[: a.limit]
    by_repo = defaultdict(list)
    for i, r in enumerate(rows):
        by_repo[r["metadata"]["repository"]].append(i)

    ctx = {s: [""] * len(rows) for s in SETTINGS}
    stats = defaultdict(int)
    t0 = time.time()
    for n_repo, (repo, idx) in enumerate(sorted(by_repo.items())):
        root = os.path.join(a.repos, repo)
        if not os.path.isdir(root):
            stats["missing_repo_tasks"] += len(idx)
            continue
        graph = PyRepo(root)
        bm25 = BM25Chunks(root)
        for i in idx:
            r = rows[i]
            path = r["metadata"]["file"]
            target = graph.modules.get(path)
            if target is None:
                stats["missing_file"] += 1
            elif not target.source.startswith(r["prompt"]):
                stats["prefix_mismatch"] += 1
            exclude = {path}
            if target is not None:
                exclude |= {q for q, m in graph.modules.items() if m.source == target.source}
            stats["dup_files"] += len(exclude) - 1

            units = graph.retrieve(path, r["prompt"], exclude=exclude)
            stats["tasks_with_units"] += bool(units)
            stats["units"] += len(units)
            g = [(u.path, u.text) for u in units]
            query = "\n".join(r["prompt"].split("\n")[-10:])
            hits = bm25.search(query, k=20, exclude=exclude)
            b = [(h[1], h[3]) for h in hits]

            ctx["ours_bm25"][i] = format_context(pack(b, BUDGET))
            ctx["graph"][i] = format_context(pack(g, BUDGET)) if g else ""
            gg = pack(g, BUDGET // 2)
            used = sum(len(t) for _, t in gg)
            ctx["graph_bm25"][i] = format_context(gg + pack(b, BUDGET - used))
        if (n_repo + 1) % 50 == 0:
            print(f"{n_repo + 1}/{len(by_repo)} repos, {time.time() - t0:.0f}s", flush=True)

    os.makedirs(os.path.join(a.out, "python"), exist_ok=True)
    for s in SETTINGS:
        with open(os.path.join(a.out, "python", f"line_completion_{s}.jsonl"), "w") as f:
            for r, c in zip(rows, ctx[s]):
                f.write(json.dumps({**r, "crossfile_context": {"text": c}}) + "\n")
    stats["tasks"] = len(rows)
    print(json.dumps(stats, indent=1))
    with open(os.path.join(a.out, "python", "context_stats.json"), "w") as f:
        json.dump(stats, f, indent=1)


if __name__ == "__main__":
    main()
