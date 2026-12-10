"""Search over pi_proxy harness configs, scored by agent_eval.py on the train split.

    python scripts/agent/harness_search.py --out runs/harness/grid1 [--proposer grid|claude|api] [--rounds 6]
                                           [--per-round 3] [--parallel 2] [--final-test]

Each candidate is an override (deep-merged over harness.json, like a workspace's
`.pi/harness.json`) and is scored by running every train task through pi.
Candidates of one round run `--parallel` at a time (each with `--workers`
pi processes; vLLM serves 16 sequences). The best override so far is kept,
and a candidate replaces it only if its score (1 per passed task plus partial
credit for failed ones, see agent_tasks.partial_score) is at least `--min-gain`
higher (one sampled run per task is noisy).

Proposers:
  - grid: one-knob changes of the current best, from SPACE, not tried yet.
  - claude: `claude -p` gets the current best override, the history of scores
    and transcripts of failed tasks, and answers with a new override (JSON).
    This uses the Claude Code CLI and its account.
  - api: the same prompt to an OpenAI-compatible server (--api-url, model --claude-model), e.g. a local
    Qwen served with SGLang.

With --final-test, the best override and the default config are both run on
the held-out split at the end.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from pi_proxy import deep_merge  # noqa: E402

# One-knob changes for the grid proposer: (path, values). Paths are dotted keys into the config.
SPACE: list[tuple[str, list]] = [
    ("workspace.retrieval", ["bm25", "graph", "graph_bm25"]),
    ("sampling.temperature", [0.0, 0.5]),
    ("workspace.chars", [4000, 9000]),
    ("context.newest_result_chars", [3000, 9000]),
    ("forcing.plan_prefill", [False]),
    ("forcing.first_step", [False]),
    ("forcing.reasons.unverified_change", [""]),
    ("forcing.reasons.announce", [""]),
    ("workspace.keyword_hits", [0, 25]),
    ("workspace.local_imports", [False]),
    ("sampling.max_attempts", [2, 6]),
    ("forcing.hard_stop_steps", [20, 60]),
    ("memory.enabled", [False]),
    ("workspace.show_tree", [False]),
    ("system_prompt", [
        # shorter, imperative
        ("You are a coding agent in {cwd} (Linux; use python3). Use the tools to do the user's task. Find the code "
        "with bash (grep -rn), change it with edit (old_text copied exactly from the file), run the tests with "
        "bash, and fix what fails. Don't repeat a call. When the tests pass, reply with a one-line summary."),
        # test-first loop
        ("You are a coding agent working in {cwd} on Linux (python3). Work in a loop: 1) run the tests or the "
        "program with bash to see what fails, 2) read the code the error points to, 3) fix it with edit "
        "(old_text must be copied exactly from the file), 4) run the tests again. Repeat until they pass, then "
        "reply with a short summary and no tool call. The files named in the task are shown below with their "
        "current content."),
    ]),
]


def get_path(cfg: dict, path: str):
    for k in path.split("."):
        cfg = cfg.get(k, {}) if isinstance(cfg, dict) else {}
    return cfg


def set_path(path: str, value) -> dict:
    out: dict = {}
    cur = out
    keys = path.split(".")
    for k in keys[:-1]:
        cur[k] = {}
        cur = cur[k]
    cur[keys[-1]] = value
    return out


def per_run(res: dict, repeats: int) -> dict:
    """Divide pass counts, scores and calls by the number of repeats (the file keeps the raw totals)."""
    if repeats > 1:
        for g in res["summary"].values():
            for k in ("pass", "n", "score"):
                if k in g:
                    g[k] = round(g[k] / repeats, 2)
        res["proxy"]["calls"] = round(res["proxy"]["calls"] / repeats)
    return res


def evaluate(override: dict, name: str, out_dir: str, split: str, workers: int, timeout: int,
             repeats: int = 1) -> dict:
    cand_path = os.path.join(out_dir, f"{name}.harness.json")
    res_path = os.path.join(out_dir, f"{name}.{split}.json")
    if os.path.exists(res_path):               # resume
        with open(res_path) as f:
            return per_run(json.load(f), repeats)
    with open(cand_path, "w") as f:
        json.dump({**override, "name": name}, f, indent=1)
    subprocess.run([sys.executable, os.path.join(HERE, "agent_eval.py"), "--split", split, "--harness", cand_path,
                    "--workers", str(workers), "--timeout", str(timeout), "--name", name,
                    "--work-dir", os.path.join("/tmp/agent_eval", os.path.basename(out_dir)), "--out", res_path,
                    "--repeats", str(repeats)],
                   check=True, stdout=subprocess.DEVNULL)
    with open(res_path) as f:
        return per_run(json.load(f), repeats)


def score(res: dict) -> tuple[float, int]:
    """(total score: 1 per passed task plus partial credit, -model calls)."""
    return res["summary"]["all"].get("score", res["summary"]["all"]["pass"]), -res["proxy"]["calls"]


def grid_proposals(best: dict, base: dict, tried: set[str], k: int) -> list[tuple[str, dict]]:
    out = []
    current = deep_merge(base, best)
    for path, values in SPACE:
        for v in values:
            if get_path(current, path) == v:
                continue
            ov = deep_merge(best, set_path(path, v))
            key = json.dumps(ov, sort_keys=True)
            if key in tried:
                continue
            label = f"{path}={v if not isinstance(v, str) or len(v) < 20 else 'prompt' + str(values.index(v))}"
            out.append((label, ov))
            break                   # one value per knob per round
        if len(out) >= k:
            break
    return out


def _model_call(c: dict) -> str:
    """A logged call as the model wrote it (the proxy log holds pi's format, e.g. edit's `edits` list)."""
    from pi_proxy import load_args, to_model_args
    name = c["function"]["name"]
    args = json.dumps(to_model_args(name, load_args(c["function"]["arguments"])), ensure_ascii=False)
    return f"{name}({args[:140]})"


def failure_digest(res: dict, log_path: str, max_tasks: int = 6) -> str:
    """Short transcripts (proxy view) of failed tasks for the proposer."""
    failed = [r for r in res["results"] if not r["pass"]][:max_tasks]
    if not failed or not os.path.exists(log_path):
        return ""
    want = {os.path.realpath(r["dir"]): r for r in failed}
    steps: dict[str, list[str]] = {d: [] for d in want}
    with open(log_path) as f:
        for line in f:
            try:
                e = json.loads(line)
            except json.JSONDecodeError:
                continue
            cwd = os.path.realpath(e["info"].get("cwd") or "")
            if cwd in steps and len(steps[cwd]) < 14:
                r = e["reply"]
                calls = "; ".join(_model_call(c) for c in r.get("tool_calls") or [])
                last = (e["info"].get("last_result") or "")[:160].replace("\n", " | ")
                steps[cwd].append(f"  result before: {last}\n  reply: {(r.get('content') or '')[:160]!r} "
                                  f"calls: {calls} problem: {e['info'].get('problem')}")
    out = []
    for d, r in want.items():
        out.append(f"TASK {r['id']} ({r['kind']}), check output tail: {r['check_tail'][-200:]!r}\n"
                   + "\n".join(steps[d]))
    return "\n\n".join(out)


CLAUDE_PROMPT = """You are optimizing the harness (a request/response proxy) that lets a small 8k-context coding
model (0.85B active params, MoE) act as an agent in the pi coding agent. The harness is configured by a JSON
config; you propose an OVERRIDE that is deep-merged over the default config below. The score is the number of
auto-checked coding tasks passed (bug fixes from failing tests, renames, small features) on a train split.

Default config:
{base}

History (override -> passed/total, score = passes + partial credit for edits of the right file/line and the
fraction of tests passing, model calls):
{history}

Current best override:
{best}

Already proposed this round (still being scored; propose something different):
{pending}

Transcripts of some failed tasks under the current best (proxy's view, newest steps truncated):
{failures}

How the harness works: for each pi request it builds a system prompt (system_prompt + workspace context +
memory + a log of dropped steps), keeps the newest steps that fit 8k tokens, and asks the model. workspace:
file tree, files named in the task (current content), recently touched files and their local imports, grep hits
for task words, retrieval (bm25/graph code), and with auto_tests the proxy runs pytest before every turn and shows
the failure plus the source of the package functions the failing test calls (traceback_code). forcing: when the
model stops while the task isn't done, the proxy re-asks with the assistant turn prefilled with a tool-call tag;
`reasons` are the notes shown to the model ("" disables a rule). repairs: fix tool names/args, fuzzy edit
matching, refuse bad writes, reject duplicate or no-op edits.

Propose ONE new override that you expect to pass more tasks. You may change any key, including the system
prompt, tool descriptions, forcing notes and budgets; keep the same key structure. Valid workspace.retrieval
values: none, bm25, graph, graph_bm25. Answer with a short rationale (2-3 sentences) and then the override as a
single ```json block."""


def llm_proposal(base: dict, best: dict, history: list[dict], best_res: dict, log_path: str,
                 model: str, pending: list[dict], api_url: str = "") -> tuple[str, dict]:
    """Ask a stronger model for a new override: `claude -p` (default) or an OpenAI-compatible server (api_url)."""
    hist = "\n".join(f"- {h['name']}: {json.dumps(h['override'])[:600]} -> {h['pass']}/{h['n']} passed, "
                     f"score {h['score']}, {h['calls']} calls" for h in history)
    prompt = CLAUDE_PROMPT.format(base=json.dumps(base, indent=1), history=hist, best=json.dumps(best, indent=1),
                                  pending="\n".join(json.dumps(x)[:600] for x in pending) or "(none)",
                                  failures=failure_digest(best_res, log_path))
    if api_url:
        # No thinking: at ~12 tok/s a long reasoning trace costs minutes and can use up max_tokens.
        body = {"model": model, "messages": [{"role": "user", "content": prompt}], "temperature": 0.7,
                "max_tokens": 6000, "chat_template_kwargs": {"enable_thinking": False}}
        text = err = ""
        for _ in range(3):
            req = urllib.request.Request(api_url.rstrip("/") + "/chat/completions", json.dumps(body).encode(),
                                         {"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=1800) as resp:
                msg = json.load(resp)["choices"][0]["message"]
            text = re.sub(r"<think>.*?</think>", "", msg.get("content") or "", flags=re.DOTALL)
            if "```json" not in text:              # the override may have ended up in the reasoning
                text = text + "\n" + (msg.get("reasoning_content") or "")
            if re.search(r"```json\s*\{", text):
                break
            err = f"attempt without JSON (finish chars {len(text)})"
    else:
        cmd = ["claude", "-p", "--output-format", "text"] + (["--model", model] if model else [])
        with tempfile.TemporaryDirectory() as empty:      # no project files / CLAUDE.md in the proposer's context
            r = subprocess.run(cmd, input=prompt, capture_output=True, text=True, timeout=900, check=False, cwd=empty)
        text, err = r.stdout, r.stderr
    m = re.findall(r"```json\s*(\{.*?\})\s*```", text, re.DOTALL)
    if not m:
        raise RuntimeError(f"no JSON override in the proposer's answer:\n{text[-2000:]}\n{err[-1000:]}")
    rationale = text[: text.find("```")].strip()[:500]
    return rationale, json.loads(m[-1])


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True, help="directory for candidates, results and history")
    p.add_argument("--proposer", default="grid", choices=["grid", "claude", "api"])
    p.add_argument("--claude-model", default="haiku", help="model for --proposer claude or api")
    p.add_argument("--api-url", default="", help="OpenAI-compatible base URL for --proposer api (e.g. SGLang)")
    p.add_argument("--start", default="", help="override to start from (JSON file)")
    p.add_argument("--rounds", type=int, default=6)
    p.add_argument("--per-round", type=int, default=3)
    p.add_argument("--parallel", type=int, default=2)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--timeout", type=int, default=300)
    p.add_argument("--min-gain", type=float, default=1.5, help="per-run score gain a candidate needs")
    p.add_argument("--repeats", type=int, default=1,
                   help="runs per task per candidate; scores are per-run means (one run varies by ~3 points)")
    p.add_argument("--final-test", action="store_true")
    p.add_argument("--log", default=os.path.expanduser("~/.pi/proxy_log.jsonl"))
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(HERE, "harness.json")) as f:
        base = json.load(f)

    best: dict = {}
    if a.start:
        with open(a.start) as f:
            best = json.load(f)
    hist_path = os.path.join(a.out, "history.jsonl")
    history: list[dict] = []

    def record(name: str, ov: dict, res: dict, note: str = "") -> None:
        h = {"name": name, "override": ov, "pass": res["summary"]["all"]["pass"], "n": res["summary"]["all"]["n"],
             "score": res["summary"]["all"].get("score"),
             "calls": res["proxy"]["calls"], "by_kind": res["summary"], "note": note}
        history.append(h)
        with open(hist_path, "a") as f:
            f.write(json.dumps(h) + "\n")
        print(f"{name:<12} {h['pass']}/{h['n']}  score {h['score']}  calls {h['calls']}  {note[:80]}", flush=True)

    best_res = evaluate(best, "r00-start", a.out, "train", a.workers, a.timeout, a.repeats)
    record("r00-start", best, best_res)
    tried = {json.dumps(best, sort_keys=True)}
    for rnd in range(1, a.rounds + 1):
        if a.proposer == "grid":
            props = grid_proposals(best, base, tried, a.per_round)
            props = [(label, ov, "") for label, ov in props]
        else:
            props = []
            for _ in range(a.per_round):
                rationale, ov = llm_proposal(base, best, history, best_res, a.log, a.claude_model,
                                             [x[1] for x in props], a.api_url if a.proposer == "api" else "")
                props.append(("claude", ov, rationale))
        if not props:
            print("search space exhausted")
            break
        for _, ov, _ in props:
            tried.add(json.dumps(ov, sort_keys=True))
        names = [f"r{rnd:02d}-{i}" for i in range(len(props))]
        with ThreadPoolExecutor(a.parallel) as ex:
            results = list(ex.map(lambda x: evaluate(x[1][1], x[0], a.out, "train", a.workers, a.timeout, a.repeats),
                                  zip(names, props)))
        round_best = None
        for name, (label, ov, why), res in zip(names, props, results):
            record(name, ov, res, label if label != "claude" else why)
            if round_best is None or score(res) > score(round_best[2]):
                round_best = (name, ov, res)
        assert round_best is not None
        if score(round_best[2])[0] >= score(best_res)[0] + a.min_gain:
            best, best_res = round_best[1], round_best[2]
            print(f"  new best: {round_best[0]} ({score(best_res)[0]} passed)", flush=True)
        with open(os.path.join(a.out, "best.json"), "w") as f:
            json.dump(best, f, indent=1)

    if a.final_test:
        for name, ov in (("final-default", {}), ("final-best", best)):
            res = evaluate(ov, name, a.out, "test", a.workers, a.timeout, a.repeats)
            s = res["summary"]["all"]
            print(f"held-out {name}: {s['pass']}/{s['n']}  score {s.get('score')}  calls {res['proxy']['calls']}",
                  flush=True)


if __name__ == "__main__":
    main()
