"""BFCL (Berkeley Function Calling Leaderboard) single-turn eval in our chat
format: tools go in the system turn as `# Tools`, and calls come back as
`<|tool_start|>{"name": ..., "arguments": {...}}<|tool_end|>` (utils/chat.py).

The questions, possible answers and AST checker come from the `bfcl-eval`
package (Apache 2.0). Only its data and `ast_checker` are used, so it is
read from an unpacked wheel (`--bfcl-dir`, the directory holding the
`bfcl_eval` package) instead of being installed: installing it pins numpy,
tree-sitter and a dozen API SDKs. Its `model_config` module, which imports
every API handler, is replaced by a stub (it only decides whether "." in
function names was rewritten to "_", which our format doesn't do).

    pip download bfcl-eval --no-deps -d /tmp/bfcl && cd /tmp/bfcl && \
        python -m zipfile -e bfcl_eval-*.whl pkg
    python scripts/eval_bfcl.py --save-dir=<llm dir> --bfcl-dir=/tmp/bfcl/pkg \
        --gpus=0,1,2,3,4,5,6,7 --output=<dir>/bfcl.json

Categories: the AST ones (simple_python, multiple, parallel,
parallel_multiple, and their live_* counterparts) are scored with BFCL's
checker; irrelevance / live_irrelevance pass when the model makes no
parseable call, live_relevance when it makes at least one. Java and
JavaScript (their answers are source-code strings), executable, multi-turn,
memory and web-search categories are left out, so the summary is not the
leaderboard's overall score. It reports:
  - non_live_ast: mean of the 4 non-live AST categories
  - live_ast: accuracy over all live AST examples (BFCL weights by count)
  - irrelevance / live_irrelevance / live_relevance
  - overall: mean of non_live_ast, live_ast and the three relevance scores

Generation is greedy, no-think by default (`--think` for reasoning mode).
`--gpus` with several ids runs one shard per GPU and merges; `--merge-only`
rescores saved predictions.
"""
import argparse
import importlib
import json
import os
import subprocess
import sys
import types
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

AST_CATS = ["simple_python", "multiple", "parallel", "parallel_multiple",
            "live_simple", "live_multiple", "live_parallel",
            "live_parallel_multiple"]
REL_CATS = ["irrelevance", "live_irrelevance", "live_relevance"]
CATEGORIES = AST_CATS + REL_CATS
VERSION = "BFCL_v4"


def load_checker(bfcl_dir: str):
    """bfcl_eval's ast_checker and Language, without its API handlers."""
    sys.path.insert(0, bfcl_dir)
    stub = types.ModuleType("bfcl_eval.constants.model_config")

    class _Cfg:
        underscore_to_dot = False

    stub.MODEL_CONFIG_MAPPING = defaultdict(_Cfg)  # type: ignore[attr-defined]
    sys.modules["bfcl_eval.constants.model_config"] = stub
    imp = importlib.import_module
    return (imp("bfcl_eval.eval_checker.ast_eval.ast_checker").ast_checker,
            imp("bfcl_eval.constants.enums").Language,
            imp("bfcl_eval.constants.type_mappings").GORILLA_TO_OPENAPI)


def read_jsonl(path: str) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def load_category(bfcl_dir: str, cat: str) -> list[dict]:
    data = os.path.join(bfcl_dir, "bfcl_eval", "data")
    rows = read_jsonl(os.path.join(data, f"{VERSION}_{cat}.json"))
    ans_path = os.path.join(data, "possible_answer", f"{VERSION}_{cat}.json")
    if os.path.exists(ans_path):
        answers = {a["id"]: a["ground_truth"] for a in read_jsonl(ans_path)}
        for r in rows:
            r["ground_truth"] = answers[r["id"]]
    for r in rows:
        r["category"] = cat
    return rows


def to_openapi(schema, mapping):
    """BFCL's Gorilla types (dict, float, tuple, any) -> JSON-schema types,
    recursively, as BFCL's own function-calling handlers do."""
    if isinstance(schema, dict):
        out = {}
        for k, v in schema.items():
            if k == "type" and isinstance(v, str):
                out[k] = mapping.get(v, v)
            elif k in ("properties",) and isinstance(v, dict):
                out[k] = {p: to_openapi(s, mapping) for p, s in v.items()}
            else:
                out[k] = to_openapi(v, mapping)
        return out
    if isinstance(schema, list):
        return [to_openapi(s, mapping) for s in schema]
    return schema


def prompts(rows: list[dict], mapping, enable_thinking: bool) -> list[str]:
    from utils.chat import render_text
    out = []
    for r in rows:
        messages = r["question"][0]  # single-turn: one list of messages
        tools = [to_openapi(f, mapping) for f in r["function"]]
        text, _ = render_text(messages, tools, enable_thinking=enable_thinking,
                              add_generation_prompt=True)
        out.append(text)
    return out


def generate(args, rows: list[dict], mapping) -> list[str]:
    import torch

    from model import Model
    from utils import get_tokenizer
    tok = get_tokenizer()
    tok.padding_side = "left"
    if tok.pad_token is None:  # padded positions are masked out
        tok.pad_token = "<|endoftext|>"
    model = Model.from_pretrained(args.save_dir, dtype=torch.bfloat16)
    model = model.to("cuda").eval()  # pyright: ignore[reportCallIssue, reportArgumentType]
    eos = [tok.convert_tokens_to_ids("<|im_end|>"),
           tok.convert_tokens_to_ids("<|endoftext|>")]
    texts = prompts(rows, mapping, args.think)
    block = model.config.block_size
    # Longest prompts first: batches of similar length waste less padding
    order = sorted(range(len(texts)), key=lambda i: -len(texts[i]))
    outs: list[str] = [""] * len(texts)
    for b in range(0, len(order), args.batch_size):
        idx = order[b:b + args.batch_size]
        enc = tok([texts[i] for i in idx], return_tensors="pt", padding=True,
                  add_special_tokens=False)
        if enc.input_ids.shape[1] > block - args.max_new_tokens:
            keep = block - args.max_new_tokens  # truncate from the left
            enc = {k: v[:, -keep:] for k, v in enc.items()}
        enc = {k: v.to("cuda") for k, v in dict(enc).items()}
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=args.max_new_tokens,  # pyright: ignore[reportAttributeAccessIssue]
                                 do_sample=False, eos_token_id=eos,
                                 pad_token_id=tok.pad_token_id)
        new = gen[:, enc["input_ids"].shape[1]:]
        for i, row in zip(idx, new):
            outs[i] = str(tok.decode(row, skip_special_tokens=False))
        print(f"{min(b + args.batch_size, len(order))}/{len(order)}", flush=True)
    return outs


def parse_calls(text: str) -> list[dict] | None:
    """[{name: {arg: value}}] for BFCL's checker, or None when the output
    has no tool call or one that doesn't parse."""
    from utils.chat import parse_assistant
    calls = parse_assistant(text)["tool_calls"]
    out = []
    for c in calls:
        if "raw" in c or not isinstance(c.get("name"), str):
            return None
        a = c.get("arguments", {})
        if isinstance(a, str):
            try:
                a = json.loads(a)
            except json.JSONDecodeError:
                return None
        if not isinstance(a, dict):
            return None
        out.append({c["name"]: a})
    return out or None


def score(rows: list[dict], preds: dict[str, str], ast_checker, Language
          ) -> tuple[dict, list[dict]]:
    per_cat: dict[str, list[bool]] = defaultdict(list)
    details = []
    for r in rows:
        cat, text = r["category"], preds[r["id"]]
        calls = parse_calls(text)
        if cat in ("irrelevance", "live_irrelevance"):
            ok, err = calls is None, None if calls is None else "called a tool"
        elif cat == "live_relevance":
            ok, err = calls is not None, None if calls else "no call"
        elif calls is None:
            ok, err = False, "no parseable call"
        else:
            try:
                res = ast_checker(r["function"], calls, r["ground_truth"],
                                  Language.PYTHON, cat, "local_model")
                ok, err = bool(res["valid"]), res.get("error")
            except Exception as e:  # noqa: BLE001  (values the checker trips on)
                ok, err = False, f"checker error: {e!r}"
        per_cat[cat].append(ok)
        details.append({"id": r["id"], "category": cat, "valid": ok,
                        "error": err, "output": text})
    acc = {c: sum(v) / len(v) for c, v in per_cat.items()}
    m = {f"{c}_acc": a for c, a in acc.items()}
    non_live = [acc[c] for c in AST_CATS[:4] if c in acc]
    live = [x for c in AST_CATS[4:] for x in per_cat.get(c, [])]
    if non_live:
        m["non_live_ast_acc"] = sum(non_live) / len(non_live)
    if live:
        m["live_ast_acc"] = sum(live) / len(live)
    parts = [m[k] for k in ("non_live_ast_acc", "live_ast_acc")
             if k in m] + [acc[c] for c in REL_CATS if c in acc]
    if parts:
        m["overall_acc"] = sum(parts) / len(parts)
    return m, details


def main():
    p = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    p.add_argument("--save-dir", required=True, help="LLM checkpoint (HF format)")
    p.add_argument("--bfcl-dir", required=True, help="Directory holding the unpacked bfcl_eval package")
    p.add_argument("--categories", default=",".join(CATEGORIES))
    p.add_argument("--limit", type=int, default=None, help="First N examples per category")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--think", action="store_true", help="Reasoning mode")
    p.add_argument("--gpus", default=None, help="Comma-separated GPU ids; several: one shard per GPU")
    p.add_argument("--shard", default=None, metavar="I/N", help="(internal) every N-th example from I")
    p.add_argument("--output", required=True, help="Results JSON")
    p.add_argument("--merge-only", action="store_true", help="Only rescore saved shard predictions")
    args = p.parse_args()

    ast_checker, Language, mapping = load_checker(args.bfcl_dir)
    rows = []
    for cat in args.categories.split(","):
        rows += load_category(args.bfcl_dir, cat)[:args.limit]
    pred_dir = args.output.removesuffix(".json") + "_preds"
    os.makedirs(pred_dir, exist_ok=True)

    if args.shard:  # one shard: generate and save predictions only
        i, n = map(int, args.shard.split("/"))
        mine = rows[i::n]
        outs = generate(args, mine, mapping)
        with open(os.path.join(pred_dir, f"shard{i}of{n}.jsonl"), "w") as f:
            f.writelines(json.dumps({"id": r["id"], "output": o}) + "\n" for r, o in zip(mine, outs))
        return

    gpus = (args.gpus or "0").split(",")
    n = len(gpus)
    paths = [os.path.join(pred_dir, f"shard{i}of{n}.jsonl") for i in range(n)]
    if not args.merge_only:
        argv = [a for a in sys.argv[1:] if not a.startswith("--gpus")]
        procs = []
        for i, gpu in enumerate(gpus):
            if os.path.exists(paths[i]):  # keep finished shards on a rerun
                continue
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu)
            # The child process keeps its own handle to the log file
            with open(paths[i].removesuffix(".jsonl") + ".log", "w") as log:
                procs.append(subprocess.Popen(
                    [sys.executable, os.path.abspath(__file__), *argv,
                     f"--shard={i}/{n}"], env=env, stdout=log,
                    stderr=subprocess.STDOUT))
        if any(pr.wait() for pr in procs):
            sys.exit(f"a shard failed, see the logs in {pred_dir}")
    preds = {}
    for path in paths:
        preds.update({d["id"]: d["output"] for d in read_jsonl(path)})
    missing = [r["id"] for r in rows if r["id"] not in preds]
    if missing:
        sys.exit(f"{len(missing)} predictions missing, e.g. {missing[:3]}")
    metrics, details = score(rows, preds, ast_checker, Language)
    counts = defaultdict(int)
    for r in rows:
        counts[r["category"]] += 1
    with open(args.output, "w") as f:
        json.dump({"bfcl_metrics": metrics, "counts": counts,
                   "save_dir": args.save_dir, "think": args.think}, f, indent=1)
    with open(args.output.removesuffix(".json") + "_details.jsonl", "w") as f:
        f.writelines(json.dumps(d) + "\n" for d in details)
    for k, v in metrics.items():
        print(f"{k:32s} {v:.4f}")


if __name__ == "__main__":
    main()
