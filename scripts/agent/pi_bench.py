"""Small coding-agent tasks for pi + our model, checked by running code.

    python scripts/agent/pi_bench.py [--tasks a,b] [--repeats 3] [--timeout 300] [--keep]

Each task is a few files in a fresh temp directory and one instruction. pi runs
non-interactively (`pi -p --no-session`) with whatever provider/model
`~/.pi/agent/settings.json` selects (the proxy, for our model), then a shell
check decides pass/fail. The proxy log (`~/.pi/proxy_log.jsonl`) gives the
number of model calls and repairs per task.
"""
import argparse
import json
import os
import shutil
import subprocess
import tempfile
import time

TASKS = {
    "fix_bug": {
        "files": {"calc.py": "def add(a, b):\n    return a - b\n\n\ndef mul(a, b):\n    return a * b\n"},
        "prompt": "There is a bug in calc.py: add() is wrong. Fix it.",
        "check": "python3 -c 'from calc import add, mul; assert add(2, 3) == 5 and mul(2, 3) == 6'",
    },
    "cross_file": {
        "files": {
            "textutils.py": "def word_count(text):\n    return len(text.split())\n",
            "main.py": "from textutils import count_words\n\nprint(count_words('a b c'))\n",
        },
        "prompt": "Running main.py fails. Find out why and fix main.py.",
        "check": "test \"$(python3 main.py)\" = 3",
    },
    "new_file": {
        "files": {},
        "prompt": "Create fizzbuzz.py that prints the numbers 1 to 15, one per line, but Fizz for multiples "
                  "of 3, Buzz for multiples of 5 and FizzBuzz for multiples of both. Then run it.",
        "check": "test \"$(python3 fizzbuzz.py | tr '\\n' ' ')\" = "
                 "'1 2 Fizz 4 Buzz Fizz 7 8 Fizz Buzz 11 Fizz 13 14 FizzBuzz '",
    },
    "make_test_pass": {
        "files": {
            "stats.py": "def mean(xs):\n    return sum(xs) / len(xs)\n\n\ndef median(xs):\n"
                        "    xs = sorted(xs)\n    return xs[len(xs) // 2]\n",
            "test_stats.py": "from stats import mean, median\n\nassert mean([1, 2, 3]) == 2\n"
                             "assert median([3, 1, 2]) == 2\nassert median([4, 1, 3, 2]) == 2.5\nprint('ok')\n",
        },
        "prompt": "python3 test_stats.py fails. Fix stats.py so the tests pass (don't change the tests).",
        "check": "python3 test_stats.py && grep -q 'median(\\[4, 1, 3, 2\\]) == 2.5' test_stats.py",
    },
    "find_constant": {
        "files": {
            "app/__init__.py": "",
            "app/net/__init__.py": "",
            "app/net/client.py": "import time\n\nMAX_RETRIES = 3\nTIMEOUT = 10\n\n\ndef fetch(url):\n"
                                 "    for _ in range(MAX_RETRIES):\n        time.sleep(0)\n    return url\n",
            "app/main.py": "from app.net.client import fetch\n\nprint(fetch('x'))\n",
            "README.md": "# app\nA tiny app.\n",
        },
        "prompt": "Find where the number of retries is configured in this project and change it to 5.",
        "check": "python3 -c 'from app.net.client import MAX_RETRIES, TIMEOUT; assert MAX_RETRIES == 5 and TIMEOUT == 10'",
    },
    "rename": {
        "files": {
            "shapes.py": "import math\n\n\ndef area_circle(r):\n    return math.pi * r * r\n",
            "report.py": "from shapes import area_circle\n\nprint(round(area_circle(1), 2))\n",
        },
        "prompt": "Rename the function area_circle to circle_area everywhere in this project.",
        "check": "test \"$(python3 report.py)\" = 3.14 && ! grep -rq area_circle --include=*.py .",
    },
}


def proxy_log_len(path: str) -> int:
    if not os.path.exists(path):
        return 0
    with open(path) as f:
        return sum(1 for _ in f)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--tasks", default=",".join(TASKS))
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--timeout", type=int, default=300)
    p.add_argument("--log", default=os.path.expanduser("~/.pi/proxy_log.jsonl"))
    p.add_argument("--keep", action="store_true", help="keep the task directories")
    p.add_argument("--out", default="")
    a = p.parse_args()

    results = []
    for name in a.tasks.split(","):
        t = TASKS[name]
        for rep in range(a.repeats):
            d = tempfile.mkdtemp(prefix=f"pibench_{name}_")
            for rel, text in t["files"].items():
                os.makedirs(os.path.dirname(os.path.join(d, rel)) or d, exist_ok=True)
                with open(os.path.join(d, rel), "w") as f:
                    f.write(text)
            n0 = proxy_log_len(a.log)
            t0 = time.time()
            try:
                r = subprocess.run(["pi", "-p", "--no-session", t["prompt"]], cwd=d, stdin=subprocess.DEVNULL,
                                   capture_output=True, text=True, timeout=a.timeout, check=False)
                final = r.stdout.strip()
                timed_out = False
            except subprocess.TimeoutExpired:
                final, timed_out = "", True
            dt = time.time() - t0
            ok = subprocess.run(t["check"], shell=True, cwd=d, capture_output=True, check=False).returncode == 0
            calls, repairs = 0, 0
            if os.path.exists(a.log):
                with open(a.log) as f:
                    entries = [json.loads(x) for x in list(f)[n0:]]
                calls = len(entries)
                repairs = sum(1 for e in entries if e["info"].get("attempt", 0) > 0 or e["info"].get("fence_call"))
            results.append({"task": name, "rep": rep, "pass": ok, "seconds": round(dt, 1), "model_calls": calls,
                            "resampled_or_repaired": repairs, "timeout": timed_out, "final": final[-300:], "dir": d})
            print(f"{name:<16} rep {rep}: {'PASS' if ok else 'fail'}  {dt:5.1f}s  {calls:2d} model calls"
                  f"  {repairs} repaired{'  TIMEOUT' if timed_out else ''}", flush=True)
            if not a.keep:
                shutil.rmtree(d, ignore_errors=True)
    n = len(results)
    print(f"passed {sum(r['pass'] for r in results)}/{n}")
    if a.out:
        with open(a.out, "w") as f:
            json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
