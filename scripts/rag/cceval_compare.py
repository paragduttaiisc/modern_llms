"""Compare CrossCodeEval settings on the tasks whose repo snapshot exists.

    python scripts/rag/cceval_compare.py models/RAG/cceval/{long8k,grpo,qwen3_1.7b}.preds.jsonl \\
        [--repos data/cceval/repos] [--lang python]

Our own settings leave the context empty when `fetch_cceval_repos.py` could
not get the repo, so every setting is scored here on the same task subset.
"""
import argparse
import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cceval import edit_sim

ORDER = ["none", "rg1_bm25", "rg1_unixcoder_cosine_sim", "ours_bm25", "graph", "graph_bm25",
         "oracle_bm25", "oracle_unixcoder_cosine_sim"]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("preds", nargs="+")
    p.add_argument("--repos", default="data/cceval/repos")
    p.add_argument("--lang", default="python")
    a = p.parse_args()
    have = {d for d in os.listdir(a.repos) if os.path.isdir(os.path.join(a.repos, d))}
    with open(os.path.join("data/cceval/data", a.lang, "line_completion.jsonl")) as f:
        repo_of = {(r := json.loads(x))["metadata"]["task_id"]: r["metadata"]["repository"] for x in f}

    print(f"{'model':<14}" + "".join(f"{s[:14]:>16}" for s in ORDER))
    for path in a.preds:
        scores = defaultdict(lambda: [0, 0.0, 0])
        with open(path) as f:
            for line in f:
                r = json.loads(line)
                lang, setting = r["key"].split("/")
                if lang != a.lang or repo_of.get(r["task_id"]) not in have:
                    continue
                s = scores[setting]
                s[0] += r["pred"] == r["ref"]
                s[1] += edit_sim(r["pred"], r["ref"])
                s[2] += 1
        name = os.path.basename(path).split(".preds")[0]
        cells = []
        for k in ORDER:
            em, es, n = scores.get(k, (0, 0, 0))
            cells.append(f"{100 * em / n:6.2f} / {es / n:5.1f}" if n else f"{'-':>15}")
        n = max((v[2] for v in scores.values()), default=0)
        print(f"{name:<14}" + "".join(f"{c:>16}" for c in cells) + f"   (n={n})")
    print("cells: exact match / edit similarity")


if __name__ == "__main__":
    main()
