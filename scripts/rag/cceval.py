"""CrossCodeEval (Ding et al., NeurIPS 2023) line completion with vLLM.

    python scripts/rag/cceval.py --model <vLLM folder or HF model> \\
        --data data/cceval/data --output cceval_ours.json \\
        [--langs python,java,typescript,csharp] [--settings none,rg1_bm25,oracle_bm25]

Runs in the vLLM env. Every task's next line needs a definition from another
file of the same repository. Settings (the dataset's files):
  - none: the in-file prefix only (`line_completion.jsonl`).
  - rg1_<retriever>: plus cross-file chunks retrieved with the prefix's last
    lines as the query (a realistic retriever).
  - oracle_<retriever>: plus chunks retrieved with the prefix and the
    reference line as the query (an upper bound for that retriever).
Retrievers in the data: bm25, unixcoder_cosine_sim, openai_cosine_sim.
Our own settings (ours_bm25, graph, graph_bm25; Python) come from
`cceval_context.py` and are read from --extra-data.

Protocol (the paper's): raw completion (no chat template), greedy, 50 new
tokens, at most 2,048 prompt + generated tokens. The cross-file context
(`crossfile_context.text`, chunks as comments) keeps its first 512 tokens;
the in-file prefix keeps its last 2048 - 512 - 50 = 1,486 tokens in every
setting, so the settings differ only in the retrieved context. The
prediction is the first non-empty line of the output.

Metrics: exact match (stripped line) and edit similarity (indel ratio, as
fuzzywuzzy's `fuzz.ratio` in the paper), per language and setting.
"""
import argparse
import json
import os
import time

MAX_LEN = 2048
CFC_LEN = 512
GEN_LEN = 50


def first_line(text: str) -> str:
    for line in text.split("\n"):
        if line.strip():
            return line.strip()
    return ""


def edit_sim(a: str, b: str) -> float:
    """2·LCS / (|a| + |b|) (the indel similarity), 0-100."""
    if not a and not b:
        return 100.0
    prev = [0] * (len(b) + 1)
    for ca in a:
        cur = [0]
        for j, cb in enumerate(b):
            cur.append(prev[j] + 1 if ca == cb else max(prev[j + 1], cur[j]))
        prev = cur
    return 200.0 * prev[-1] / (len(a) + len(b))


def build_prompt(tok, row: dict, with_cfc: bool) -> list[int]:
    ids = tok.encode(row["prompt"], add_special_tokens=False)
    ids = ids[-(MAX_LEN - CFC_LEN - GEN_LEN):]
    if with_cfc:
        cfc = tok.encode(row["crossfile_context"]["text"], add_special_tokens=False)[:CFC_LEN]
        # Re-decode the cut prefix so the joined text tokenizes at a line start.
        cfc_text = tok.decode(cfc)
        if not cfc_text.endswith("\n"):
            cfc_text = cfc_text[: cfc_text.rfind("\n") + 1]
        ids = tok.encode(cfc_text, add_special_tokens=False) + ids
    bos = tok.bos_token_id
    return ([bos] if bos is not None and getattr(tok, "add_bos_token", False) else []) + ids


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--data", default="data/cceval/data")
    p.add_argument("--extra-data", default="data/cceval/ours",
                   help="Settings missing from --data are read from here (cceval_context.py).")
    p.add_argument("--output", required=True)
    p.add_argument("--langs", default="python,java,typescript,csharp")
    p.add_argument("--settings", default="none,rg1_bm25,rg1_unixcoder_cosine_sim,"
                   "oracle_bm25,oracle_unixcoder_cosine_sim")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--gpu-mem", type=float, default=0.85)
    a = p.parse_args()

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    tok = AutoTokenizer.from_pretrained(a.model)
    llm = LLM(model=a.model, dtype="bfloat16", max_model_len=MAX_LEN,
              gpu_memory_utilization=a.gpu_mem, seed=0)
    sp = SamplingParams(temperature=0.0, max_tokens=GEN_LEN)

    results = {}
    if os.path.exists(a.output):
        with open(a.output) as f:
            results = json.load(f)
    preds_path = os.path.splitext(a.output)[0] + ".preds.jsonl"
    for lang in a.langs.split(","):
        for setting in a.settings.split(","):
            key = f"{lang}/{setting}"
            if key in results:
                continue
            name = "line_completion" + ("" if setting == "none" else "_" + setting) + ".jsonl"
            fn = os.path.join(a.data, lang, name)
            if not os.path.exists(fn):
                fn = os.path.join(a.extra_data, lang, name)
            with open(fn) as f:
                rows = [json.loads(line) for line in f]
            if a.limit:
                rows = rows[: a.limit]
            prompts = [build_prompt(tok, r, setting != "none") for r in rows]
            t0 = time.time()
            outs = llm.generate([{"prompt_token_ids": x} for x in prompts], sp, use_tqdm=False)
            preds = [first_line(o.outputs[0].text) for o in outs]
            refs = [r["groundtruth"].strip() for r in rows]
            em = 100 * sum(pp == rr for pp, rr in zip(preds, refs)) / len(rows)
            es = sum(edit_sim(pp, rr) for pp, rr in zip(preds, refs)) / len(rows)
            results[key] = {"n": len(rows), "em": round(em, 2), "es": round(es, 2),
                            "prompt_tokens": round(sum(map(len, prompts)) / len(rows)),
                            "seconds": round(time.time() - t0, 1)}
            print(key, results[key], flush=True)
            with open(preds_path, "a") as f:
                f.writelines(json.dumps({"key": key, "task_id": r["metadata"]["task_id"],
                                         "pred": pp, "ref": r["groundtruth"].strip()}) + "\n"
                             for r, pp in zip(rows, preds))
            with open(a.output, "w") as f:
                json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
