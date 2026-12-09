"""Greedy eval of a model on a LoRA task's test set (text tasks), with vLLM.

    python scripts/lora/eval_tasks.py --model <vLLM folder (vllm_plugin/convert.py)> \\
        --task spider --task-dir data/LoRA/spider --output results.json

Runs in the vLLM env. Prompts are the test rows rendered with the chat
template (no-think, generation prompt). Writes the metrics and every
prediction (`--output`, and predictions next to it as .preds.jsonl).

Scoring:
  - spider: execution accuracy. The prediction (code fences and anything
    after the first ";" removed) and the gold query run on the database (5 s
    limit each); right if the results are equal, as row multisets, or as
    ordered lists when the gold query has ORDER BY. A gold query that fails
    is skipped (none do on the dev set).
  - medmcqa: the answer's letter (`letter`: a leading A-D, else the last
    standalone one, up to 256 tokens) equals the key.
  - apibench: the API is right if the reference call's identifying string
    (`api_key`: the model id for HuggingFace, the URL for TF Hub, the model
    name for TorchHub) appears as a quoted string in the predicted
    <<<api_call>>> (or anywhere in the answer, when it has no such field:
    the base model doesn't know Gorilla's format). `call_format` = share of
    answers with an <<<api_call>>> field.
  - embspatial: the answer's letter equals the key (only with --external;
    our VLM is scored by scripts/vlm/eval_vlm.py --tasks embspatial, which
    uses the same prompt and letter rule). Also by scene source.

--external: a Hugging Face model (e.g. Qwen3-1.7B, Qwen3-VL-2B-Instruct) for
comparison. The same user turns go through vLLM's `chat()` with the model's
own chat template (thinking off where the template has the switch; images as
data URLs), the model's own stop tokens, same scorers.
"""
import argparse
import collections
import json
import os
import re
import sqlite3
import sys
import time
import types
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
MAX_TOKENS = {"spider": 256, "medmcqa": 256, "apibench": 512, "embspatial": 64}
SQL_DB = "data/lora_raw/HAL-9001__spider-databases/spider_data/database"


def _chat():
    """utils.chat without utils/__init__ (which imports the trainer)."""
    if "utils" not in sys.modules:
        m = types.ModuleType("utils")
        m.__path__ = [os.path.join(ROOT, "utils")]
        sys.modules["utils"] = m
    from utils.chat import render_text
    return render_text


# ------------------------------------------------------------------ scoring
def clean_sql(text: str) -> str:
    t = text.strip()
    m = re.search(r"```(?:sql|sqlite)?\s*(.*?)```", t, re.DOTALL | re.IGNORECASE)
    if m:
        t = m.group(1)
    t = t.split(";")[0].strip()
    return t


def run_sql(db: str, sql: str, timeout: float = 5.0):
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    con.text_factory = lambda b: b.decode(errors="replace")
    t0 = time.time()
    con.set_progress_handler(lambda: int(time.time() - t0 > timeout), 10000)
    try:
        return con.execute(sql).fetchall()
    finally:
        con.close()


def spider_score(job: tuple[str, str, str]) -> dict:
    db_id, gold, pred = job
    db = os.path.join(ROOT, SQL_DB, db_id, f"{db_id}.sqlite")
    try:
        g = run_sql(db, gold)
    except (sqlite3.Error, ValueError, OverflowError):
        return {"skip": 1.0}
    try:
        p = run_sql(db, clean_sql(pred))
    except (sqlite3.Error, ValueError, OverflowError):
        return {"acc": 0.0, "error": 1.0}
    if "order by" in gold.lower():
        ok = p == g
    else:
        ok = collections.Counter(map(repr, p)) == collections.Counter(map(repr, g))
    return {"acc": float(ok), "error": 0.0}


def letter(text: str) -> str | None:
    """The answer letter: a leading A-D, else the last standalone A-D (the
    base model sometimes reasons first despite the instruction)."""
    m = re.match(r"\s*\(?([A-D])\b", text)
    if m:
        return m.group(1)
    found = re.findall(r"\b([A-D])\b", text)
    return found[-1] if found else None


QUOTED = re.compile(r"""['"]([^'"]+)['"]""")


def api_key(hub: str, api_call: str) -> str | None:
    """The string that identifies the API of a reference call."""
    q = QUOTED.findall(api_call)
    if not q:
        return None
    if hub == "torchhub":  # torch.hub.load(repo, model, ...): the model name
        m = re.search(r"model\s*=\s*['\"]([^'\"]+)", api_call)
        return m.group(1) if m else (q[1] if len(q) > 1 else q[0])
    if hub == "tensorflow":
        urls = [s for s in q if "tfhub.dev" in s or "kaggle.com" in s]
        return urls[0] if urls else max(q, key=len)
    m = re.search(r"model\s*=\s*['\"]([^'\"]+)", api_call)  # pipeline(task, model=...)
    if m:
        return m.group(1)
    m = re.search(r"from_pretrained\(\s*['\"]([^'\"]+)", api_call)
    return m.group(1) if m else max(q, key=len)


def api_score(ref: dict, pred: str) -> dict:
    key = api_key(ref["hub"], ref["api_call"])
    m = re.search(r"<<<api_call>>>:\s*(.*?)(?:,?\s*<<<|$)", pred, re.DOTALL)
    call = m.group(1) if m else pred
    got = set(QUOTED.findall(call))
    norm = (lambda s: s.rstrip("/").lower()) if ref["hub"] == "tensorflow" else (lambda s: s)
    ok = key is not None and norm(key) in {norm(s) for s in got}
    return {"acc": float(ok), "call_format": float(m is not None)}


def openai_messages(row: dict) -> list[dict]:
    """A test row's user turn for LLM.chat (images as JPEG data URLs)."""
    out = []
    for m in row["messages"]:
        c = m["content"]
        if isinstance(c, list):
            c = [{"type": "image_url",
                  "image_url": {"url": "data:image/jpeg;base64," + row["images"][p["index"]]}}
                 if p["type"] == "image" else p for p in c]
        out.append({"role": m["role"], "content": c})
    return out


# ------------------------------------------------------------------- main
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--task", required=True, choices=sorted(MAX_TOKENS))
    p.add_argument("--task-dir", default=None)
    p.add_argument("--output", required=True)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--gpu-mem", type=float, default=0.85)
    p.add_argument("--max-model-len", type=int, default=8192)
    p.add_argument("--external", action="store_true",
                   help="a Hugging Face model: its own chat template via LLM.chat")
    a = p.parse_args()
    task_dir = a.task_dir or os.path.join(ROOT, "data", "LoRA", a.task)
    with open(os.path.join(task_dir, "test.jsonl")) as f:
        rows = [json.loads(line) for line in f][:a.limit]

    from vllm import LLM, SamplingParams
    llm = LLM(model=a.model, dtype="bfloat16", max_model_len=a.max_model_len,
              gpu_memory_utilization=a.gpu_mem, seed=0,
              limit_mm_per_prompt={"image": 1} if a.task == "embspatial" else None)
    t0 = time.time()
    if a.external:
        sp = SamplingParams(temperature=0.0, max_tokens=MAX_TOKENS[a.task])
        outs = llm.chat([openai_messages(r) for r in rows], sp, use_tqdm=False,
                        chat_template_kwargs={"enable_thinking": False})
    else:
        from transformers import AutoTokenizer
        render_text = _chat()
        tok = AutoTokenizer.from_pretrained(a.model)
        prompts = [tok(render_text(r["messages"], add_generation_prompt=True)[0],
                       add_special_tokens=False)["input_ids"] for r in rows]
        stop = [tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")]
        sp = SamplingParams(temperature=0.0, max_tokens=MAX_TOKENS[a.task], stop_token_ids=stop)
        outs = llm.generate([{"prompt_token_ids": ids} for ids in prompts], sp, use_tqdm=False)
    gen_time = time.time() - t0
    preds = [o.outputs[0].text.strip() for o in outs]

    if a.task == "spider":
        with ProcessPoolExecutor(16) as ex:
            scores = list(ex.map(spider_score, [(r["ref"]["db_id"], r["ref"]["query"], pr)
                                                for r, pr in zip(rows, preds, strict=True)],
                                 chunksize=8))
    elif a.task in ("medmcqa", "embspatial"):
        scores = [{"acc": float(letter(pr) == r["ref"]["answer"]),
                   "format": float(letter(pr) is not None)} for r, pr in zip(rows, preds, strict=True)]
    else:
        scores = [api_score(r["ref"], pr) for r, pr in zip(rows, preds, strict=True)]

    used = [(r, s) for r, s in zip(rows, scores, strict=True) if "skip" not in s]
    res: dict = {"task": a.task, "model": a.model, "n": len(used),
                 "skipped": len(rows) - len(used), "gen_time": gen_time}
    for k in sorted({k for _, s in used for k in s}):
        res[k] = sum(s.get(k, 0.0) for _, s in used) / len(used)
    group = {"apibench": "hub", "medmcqa": "subject", "embspatial": "source"}.get(a.task)
    if group:
        by = collections.defaultdict(list)
        for r, s in used:
            by[r["ref"][group]].append(s["acc"])
        res["by_" + group] = {g: (sum(v) / len(v), len(v)) for g, v in sorted(by.items())}
    print(json.dumps({k: v for k, v in res.items() if not k.startswith("by_")}), flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.output)), exist_ok=True)
    with open(a.output, "w") as f:
        json.dump(res, f, indent=1)
    with open(a.output.replace(".json", "") + ".preds.jsonl", "w") as f:
        f.writelines(json.dumps({"id": r["id"], "pred": pr, **s}) + "\n"
                     for r, pr, s in zip(rows, preds, scores, strict=True))


if __name__ == "__main__":
    main()
