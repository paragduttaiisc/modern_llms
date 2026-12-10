"""Run pi (through pi_proxy.py) on the auto-checked tasks of agent_tasks.json, in parallel.

    python scripts/agent/agent_eval.py [--split train|test|all] [--harness my.json] [--workers 8]
                                       [--kinds bug,rename] [--ids a,b] [--repeats 1] [--out res.json]

Each task runs in a fresh directory under --work-dir. With --harness, that file
is copied to `<task>/.pi/harness.json`, which the proxy deep-merges over its
default config, so several configs can be scored at once through one proxy.
The proxy log entries are matched to tasks by working directory to count
model calls, tokens, forced steps and repairs.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from agent_tasks import check, materialize, partial_score

HERE = os.path.dirname(os.path.abspath(__file__))


def run_one(task: dict, root: str, harness: dict | None, timeout: int, pi: str) -> dict:
    shutil.rmtree(root, ignore_errors=True)
    materialize(task, root)
    if harness is not None:
        os.makedirs(os.path.join(root, ".pi"), exist_ok=True)
        with open(os.path.join(root, ".pi", "harness.json"), "w") as f:
            json.dump(harness, f)
    t0 = time.time()
    timed_out = False
    with open(root + ".pi_output.txt", "w") as out:      # outside the workspace, so grep -r can't see it
        proc = subprocess.Popen([pi, "-p", "--no-session", task["prompt"]], cwd=root, stdin=subprocess.DEVNULL,
                                stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
    seconds = time.time() - t0
    ok, log = check(task, root)
    score = 1.0 if ok else round(partial_score(task, root), 3)
    return {"id": task["id"], "kind": task["kind"], "split": task["split"], "pass": ok, "score": score,
            "timeout": timed_out, "seconds": round(seconds, 1), "check_tail": "" if ok else log[-300:]}


def proxy_stats(log_path: str, start_line: int) -> dict[str, dict]:
    """Per working directory: model turns, upstream calls, prompt/completion tokens, forced, gave up."""
    out: dict[str, dict] = {}
    if not os.path.exists(log_path):
        return out
    with open(log_path) as f:
        lines = f.readlines()[start_line:]
    for line in lines:
        try:
            info = json.loads(line)["info"]
        except (json.JSONDecodeError, KeyError):
            continue
        cwd = info.get("cwd")
        if not cwd:
            continue
        s = out.setdefault(os.path.realpath(cwd), {"turns": 0, "calls": 0, "prompt_tokens": 0,
                                                   "completion_tokens": 0, "forced": 0, "gave_up": 0, "problems": 0})
        s["turns"] += 1
        for c in info.get("calls", []):
            s["calls"] += 1
            s["prompt_tokens"] += c[0] or 0
            s["completion_tokens"] += c[1] or 0
        s["forced"] += sum(1 for a in info.get("attempts", []) if a.get("forced"))
        s["problems"] += sum(1 for a in info.get("attempts", []) if a.get("problem"))
        s["gave_up"] += bool(info.get("gave_up"))
    return out


def summarize(results: list[dict]) -> dict:
    by: dict[str, list[dict]] = {}
    for r in results:
        by.setdefault(r["kind"], []).append(r)
        by.setdefault("all", []).append(r)
    return {k: {"pass": sum(r["pass"] for r in v), "n": len(v), "rate": round(sum(r["pass"] for r in v) / len(v), 3),
                "score": round(sum(r["score"] for r in v), 2)} for k, v in by.items()}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--tasks-file", default=os.path.join(HERE, "agent_tasks.json"))
    p.add_argument("--split", default="train", choices=["train", "test", "all"])
    p.add_argument("--kinds", default="")
    p.add_argument("--ids", default="")
    p.add_argument("--harness", default="", help="JSON merged over the proxy's default config for these runs")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--timeout", type=int, default=300)
    p.add_argument("--work-dir", default="/tmp/agent_eval")
    p.add_argument("--name", default="", help="run name (subdirectory of --work-dir)")
    p.add_argument("--log", default=os.path.expanduser("~/.pi/proxy_log.jsonl"))
    p.add_argument("--pi", default=shutil.which("pi") or os.path.expanduser("~/.local/bin/pi"))
    p.add_argument("--out", default="")
    a = p.parse_args()

    with open(a.tasks_file) as f:
        tasks = json.load(f)
    if a.split != "all":
        tasks = [t for t in tasks if t["split"] == a.split]
    if a.kinds:
        tasks = [t for t in tasks if t["kind"] in a.kinds.split(",")]
    if a.ids:
        tasks = [t for t in tasks if t["id"] in a.ids.split(",")]
    harness = None
    if a.harness:
        with open(a.harness) as f:
            harness = json.load(f)
    name = a.name or (os.path.splitext(os.path.basename(a.harness))[0] if a.harness else "default")
    base = os.path.join(a.work_dir, name)
    jobs = [(t, os.path.join(base, f"{t['id']}-r{r}")) for r in range(a.repeats) for t in tasks]
    start_line = 0
    if os.path.exists(a.log):
        with open(a.log) as f:
            start_line = sum(1 for _ in f)

    t0 = time.time()
    results = []
    with ThreadPoolExecutor(a.workers) as ex:
        futs = [ex.submit(run_one, t, root, harness, a.timeout, a.pi) for t, root in jobs]
        for fut, (_, root) in zip(futs, jobs):
            r = fut.result()
            r["dir"] = root
            results.append(r)
            print(f"{'PASS' if r['pass'] else 'fail'} {r['id']:<24} {r['score']:5.2f} {r['seconds']:6.1f}s"
                  + (" (timeout)" if r["timeout"] else ""), flush=True)
    stats = proxy_stats(a.log, start_line)
    for r in results:
        r["proxy"] = stats.get(os.path.realpath(r["dir"]), {})
    summary = summarize(results)
    wall = round(time.time() - t0, 1)
    tot = {k: sum(r["proxy"].get(k, 0) for r in results) for k in ("turns", "calls", "prompt_tokens",
                                                                    "completion_tokens", "forced", "gave_up")}
    print(json.dumps({"name": name, "split": a.split, "summary": summary, "wall_seconds": wall, "proxy": tot}))
    if a.out:
        with open(a.out, "w") as f:
            json.dump({"name": name, "split": a.split, "harness": harness, "summary": summary,
                       "wall_seconds": wall, "proxy": tot, "results": results}, f, indent=1)


if __name__ == "__main__":
    main()
