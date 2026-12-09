"""pass@k of a chat model on verifiable tasks, sampled with vLLM: how much
reward signal RL with verifiable rewards would have.

    # one process per GPU, then grade:
    python scripts/rl/passk.py sample --model models/s3v3_vllm --out passk/ --gpus 0,1,2,3,4,5,6,7
    python scripts/rl/passk.py grade --out passk/

Tasks: GSM8K test (1,319), MATH-500, MBPP test (500). Modes: no-think and
think (`utils/chat.py`'s template). Per (task, mode): n samples at
--temperature plus one greedy sample. Math answers are graded with
math-verify against the reference (from \\boxed{...} if present, else the
last number); MBPP code runs against the task's three asserts in a
subprocess with a timeout.

Writes <out>/samples_<shard>.jsonl and <out>/passk.json: per task and mode,
greedy accuracy, pass@1 (mean over samples), unbiased pass@k for k in
1, 2, 4, 8, n, the share of prompts with at least one and with every sample
right, the share of answers in the expected format, and mean output length.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "utils"))

MATH_INSTR = "\n\nPlease reason step by step, and put your final answer within \\boxed{}."


def load_tasks() -> dict[str, list[dict]]:
    from datasets import load_dataset
    gsm = load_dataset("openai/gsm8k", "main", split="test")
    math500 = load_dataset("HuggingFaceH4/MATH-500", split="test")
    mbpp = load_dataset("google-research-datasets/mbpp", "full", split="test")
    tasks = {
        "gsm8k": [{"id": f"gsm8k/{i}", "prompt": r["question"] + MATH_INSTR,
                   "answer": r["answer"].split("####")[-1].strip().replace(",", "")}
                  for i, r in enumerate(gsm)],
        "math500": [{"id": r["unique_id"], "prompt": r["problem"] + MATH_INSTR,
                     "answer": r["answer"], "level": r["level"]} for r in math500],
        "mbpp": [{"id": f"mbpp/{r['task_id']}",
                  "prompt": (f"{r['text']}\nYour code should pass this test:\n"
                             f"{r['test_list'][0]}\n\nWrite the Python function in a "
                             "```python code block."),
                  "tests": r["test_list"], "setup": r["test_setup_code"]} for r in mbpp],
    }
    return tasks


def sample(a) -> None:
    """Spawns one worker per GPU (each handles every N-th prompt)."""
    os.makedirs(a.out, exist_ok=True)
    gpus = a.gpus.split(",")
    procs = []
    for i, g in enumerate(gpus):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=g)
        cmd = [sys.executable, __file__, "worker", "--model", a.model, "--out", a.out,
               "--shard", f"{i}/{len(gpus)}", "--n", str(a.n),
               "--temperature", str(a.temperature), "--top-p", str(a.top_p),
               "--max-tokens", str(a.max_tokens), "--max-tokens-think", str(a.max_tokens_think),
               "--tasks", a.tasks, "--modes", a.modes]
        with open(os.path.join(a.out, f"worker_{i}.log"), "w") as log:
            procs.append(subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT))
    codes = [p.wait() for p in procs]
    if any(codes):
        raise SystemExit(f"worker exit codes {codes}; see {a.out}/worker_*.log")


def worker(a) -> None:
    from chat import render_text
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    idx, nshard = map(int, a.shard.split("/"))
    tok = AutoTokenizer.from_pretrained(a.model)
    stop = [tok.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>")]
    llm = LLM(model=a.model, dtype="bfloat16", max_model_len=8192,
              gpu_memory_utilization=0.85, seed=idx)
    tasks = load_tasks()
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, f"samples_{idx}.jsonl")
    done = set()
    if os.path.exists(path):
        with open(path) as f:
            done = {(r["id"], r["mode"]) for r in map(json.loads, f)}
    with open(path, "a") as f:
        for name in a.tasks.split(","):
            items = tasks[name][idx::nshard]
            for mode in a.modes.split(","):
                todo = [it for it in items if (it["id"], mode) not in done]
                if not todo:
                    continue
                think = mode == "think"
                mt = a.max_tokens_think if think else a.max_tokens
                prompts = [render_text([{"role": "user", "content": it["prompt"]}],
                                       enable_thinking=think, add_generation_prompt=True)[0]
                           for it in todo]
                greedy = SamplingParams(temperature=0.0, max_tokens=mt, stop_token_ids=stop,
                                        skip_special_tokens=False)
                samp = SamplingParams(n=a.n, temperature=a.temperature, top_p=a.top_p,
                                      max_tokens=mt, stop_token_ids=stop, seed=idx,
                                      skip_special_tokens=False)
                g_out = llm.generate(prompts, greedy)
                s_out = llm.generate(prompts, samp)
                for it, g, s in zip(todo, g_out, s_out, strict=True):
                    rec = {k: v for k, v in it.items() if k != "prompt"}
                    rec.update(task=name, mode=mode,
                               greedy=g.outputs[0].text, greedy_len=len(g.outputs[0].token_ids),
                               samples=[o.text for o in s.outputs],
                               lens=[len(o.token_ids) for o in s.outputs],
                               truncated=[o.finish_reason == "length" for o in s.outputs])
                    f.write(json.dumps(rec) + "\n")
                f.flush()
                print(f"[{idx}] {name} {mode}: {len(todo)} prompts", flush=True)


# ---- grading -------------------------------------------------------------

def strip_think(text: str) -> str:
    text = re.sub(r"<\|[a-z_]+\|>", "", text)
    return text.split("</think>")[-1].strip()


def extract_boxed(text: str) -> str | None:
    i = text.rfind("\\boxed{")
    if i < 0:
        return None
    j, depth = i + 7, 1
    while j < len(text) and depth:
        depth += {"{": 1, "}": -1}.get(text[j], 0)
        j += 1
    return text[i + 7:j - 1] if depth == 0 else None


def grade_math(text: str, answer: str) -> tuple[bool, bool]:
    """(correct, boxed)."""
    from math_verify import parse, verify
    body = strip_think(text)
    boxed = extract_boxed(body)
    if boxed is None:
        nums = re.findall(r"-?\d[\d,]*\.?\d*", body)
        if not nums:
            return False, False
        pred = nums[-1].replace(",", "").rstrip(".")
    else:
        pred = boxed
    try:
        ok = verify(parse(f"${answer}$"), parse(f"${pred}$"))
    except Exception:  # noqa: BLE001 (math-verify raises on unparsable answers)
        ok = False
    return bool(ok), boxed is not None


def extract_code(text: str) -> tuple[str, bool]:
    body = strip_think(text)
    blocks = re.findall(r"```(?:python)?\n(.*?)```", body, re.DOTALL)
    return (blocks[-1], True) if blocks else (body, False)


def run_tests(code: str, setup: str, tests: list[str], timeout: float = 10) -> bool:
    prog = "\n".join([setup or "", code, *tests])
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(prog)
    try:
        r = subprocess.run([sys.executable, "-I", f.name], capture_output=True, check=False,
                           timeout=timeout, cwd=tempfile.gettempdir())
        return r.returncode == 0
    except subprocess.TimeoutExpired:
        return False
    finally:
        os.unlink(f.name)


def pass_at_k(n: int, c: int, k: int) -> float:
    if n - c < k:
        return 1.0
    p = 1.0
    for i in range(n - c + 1, n + 1):
        p *= 1 - k / i
    return 1 - p


def _judge(rec: dict) -> list[tuple[bool, bool]]:
    """(correct, in the expected format) for the greedy answer, then each sample."""
    texts = [rec["greedy"], *rec["samples"]]
    if rec["task"] == "mbpp":
        res = []
        for t in texts:
            code, fmt = extract_code(t)
            res.append((run_tests(code, rec["setup"], rec["tests"]), fmt))
        return res
    return [grade_math(t, rec["answer"]) for t in texts]


def grade(a) -> None:
    recs = []
    for fn in sorted(os.listdir(a.out)):
        if fn.startswith("samples_"):
            with open(os.path.join(a.out, fn)) as f:
                recs += [json.loads(line) for line in f]

    # Processes, not threads: math-verify's timeouts use signal.alarm,
    # which only works in a main thread (in threads it raises, and every
    # answer was graded wrong).
    with ProcessPoolExecutor(32) as ex:
        judged = list(zip(recs, ex.map(_judge, recs, chunksize=8), strict=True))
    out: dict = {}
    for rec, res in judged:
        key = f"{rec['task']}/{rec['mode']}"
        o = out.setdefault(key, {"prompts": 0, "greedy": 0, "fmt": 0, "c": [], "n": 0,
                                 "len": 0, "trunc": 0})
        g, s = res[0], res[1:]
        o["prompts"] += 1
        o["greedy"] += g[0]
        o["fmt"] += sum(f for _, f in s) / len(s)
        o["c"].append(sum(ok for ok, _ in s))
        o["n"] = len(s)
        o["len"] += sum(rec["lens"]) / len(rec["lens"])
        o["trunc"] += sum(rec["truncated"]) / len(rec["truncated"])
        if rec["task"] == "math500":
            lv = out.setdefault(f"math500_L{rec['level']}/{rec['mode']}", {"c": [], "n": len(s)})
            lv["c"].append(sum(ok for ok, _ in s))
    summary = {}
    for key, o in sorted(out.items()):
        n, cs = o["n"], o["c"]
        ks = [k for k in (1, 2, 4, 8, 16, 32, 64) if k <= n]
        row = {f"pass@{k}": round(sum(pass_at_k(n, c, k) for c in cs) / len(cs), 4) for k in ks}
        row["any_right"] = round(sum(c > 0 for c in cs) / len(cs), 4)
        row["all_right"] = round(sum(c == n for c in cs) / len(cs), 4)
        row["mixed"] = round(sum(0 < c < n for c in cs) / len(cs), 4)
        if "prompts" in o:
            p = o["prompts"]
            row.update(greedy=round(o["greedy"] / p, 4), format=round(o["fmt"] / p, 4),
                       mean_len=round(o["len"] / p), truncated=round(o["trunc"] / p, 4),
                       prompts=p)
        summary[key] = row
        print(key, json.dumps(row))
    with open(os.path.join(a.out, "passk.json"), "w") as f:
        json.dump(summary, f, indent=1)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["sample", "worker", "grade"])
    p.add_argument("--model")
    p.add_argument("--out", required=True)
    p.add_argument("--gpus", default="0")
    p.add_argument("--shard", default="0/1")
    p.add_argument("--n", type=int, default=16)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--max-tokens", type=int, default=1024)
    p.add_argument("--max-tokens-think", type=int, default=4096)
    p.add_argument("--tasks", default="gsm8k,math500,mbpp")
    p.add_argument("--modes", default="nothink,think")
    a = p.parse_args()
    {"sample": sample, "worker": worker, "grade": grade}[a.cmd](a)


if __name__ == "__main__":
    main()
