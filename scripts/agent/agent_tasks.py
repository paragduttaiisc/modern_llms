"""Auto-checked coding-agent tasks built from the seed projects in `task_repos/`.

    python scripts/agent/agent_tasks.py [--per-repo 10] [--out scripts/agent/agent_tasks.json]

Each seed project is a small multi-file Python package whose pytest suite
passes. Three kinds of tasks are made from it:

  - **bug**: one AST mutation of the package code (operator swap, comparison
    flip, off-by-one constant, `and`/`or`, dropped `not`), kept only if the
    suite then fails. The prompt gives either the failing test command and its
    error, or only "the tests fail".
  - **rename**: rename a function used in several files (tests included).
  - **feature**: add a small function or option; hidden tests check it.

A task is checked by copying the original tests (plus hidden ones, renamed
for rename tasks) over whatever the agent left in `tests/` and running pytest,
so editing the tests doesn't help. Projects `bank` and `scheduler` are the
held-out split: the harness optimizer never sees them.
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPOS = os.path.join(HERE, "task_repos")
SPLIT = {"inventory": "train", "textkit": "train", "geometry": "train", "bank": "test", "scheduler": "test"}

SWAP_BIN = {ast.Add: "-", ast.Sub: "+", ast.Mult: "/", ast.Div: "*", ast.FloorDiv: "%", ast.Mod: "//"}
SWAP_CMP = {ast.Lt: "<=", ast.LtE: "<", ast.Gt: ">=", ast.GtE: ">", ast.Eq: "!=", ast.NotEq: "=="}
OP_TEXT = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/", ast.FloorDiv: "//", ast.Mod: "%",
           ast.Lt: "<", ast.LtE: "<=", ast.Gt: ">", ast.GtE: ">=", ast.Eq: "==", ast.NotEq: "!="}

RENAMES = {
    "inventory": [("bulk_price", "price_for_quantity"), ("format_money", "money_str")],
    "textkit": [("count_syllables", "syllable_count"), ("words", "tokenize_words")],
    "geometry": [("distance", "dist"), ("polygon_area", "shoelace_area")],
    "bank": [("fee_for", "transfer_fee"), ("compound", "compound_interest")],
    "scheduler": [("merge", "merge_intervals"), ("parse_hhmm", "parse_time")],
}

FEATURES = {
    "inventory": [
        {"prompt": ('Add a method `remove(sku)` to `Inventory` in inventory/models.py that deletes an item and '
                   'returns it; it should raise KeyError for an unknown sku.'),
         "test": ('import pytest\nfrom inventory.models import Inventory, Item\n\n\ndef test_remove():\n'
                  "    inv = Inventory()\n    inv.add(Item('A1', 'apple', 1.0, 2))\n"
                  "    item = inv.remove('A1')\n    assert item.name == 'apple' and inv.items == {}\n"
                  "    with pytest.raises(KeyError):\n        inv.remove('A1')\n")},
        {"prompt": ('Add a function `price_summary(inv)` to inventory/report.py that returns a dict with keys '
                   "'min', 'max' and 'mean' of the unit prices of the items (all 0.0 for an empty inventory)."),
         "test": ('from inventory.models import Inventory, Item\n'
                  'from inventory.report import price_summary\n\n\ndef test_summary():\n'
                  '    inv = Inventory()\n'
                  "    assert price_summary(inv) == {'min': 0.0, 'max': 0.0, 'mean': 0.0}\n"
                  "    inv.add(Item('A', 'a', 1.0))\n    inv.add(Item('B', 'b', 3.0))\n"
                  "    assert price_summary(inv) == {'min': 1.0, 'max': 3.0, 'mean': 2.0}\n")},
    ],
    "textkit": [
        {"prompt": ('Add a function `char_frequencies(text)` to textkit/stats.py that returns a dict mapping '
                   "each lowercase letter in the text to its count (ignore everything that isn't a letter)."),
         "test": ('from textkit.stats import char_frequencies\n\n\ndef test_chars():\n'
                  "    assert char_frequencies('Aa b!') == {'a': 2, 'b': 1}\n"
                  "    assert char_frequencies('123') == {}\n")},
        {"prompt": ('Add an optional `max_length` argument to `slugify` in textkit/transform.py: when given, '
                   'the slug is cut to at most that many characters, and a separator left at the end is '
                   'removed.'),
         "test": ('from textkit.transform import slugify\n\n\ndef test_max_length():\n'
                  "    assert slugify('Hello World Again', max_length=11) == 'hello-world'\n"
                  "    assert slugify('Hello World', max_length=6) == 'hello'\n"
                  "    assert slugify('ab cd') == 'ab-cd'\n")},
    ],
    "geometry": [
        {"prompt": ('Add a method `perimeter()` to both `Circle` and `Rect` in geometry/shapes.py.'),
         "test": ('import math\nfrom geometry.shapes import Circle, Rect\nfrom geometry.vector import Vec\n'
                  '\n\ndef test_perimeter():\n'
                  '    assert math.isclose(Circle(Vec(0, 0), 1).perimeter(), 2 * math.pi)\n'
                  '    assert Rect(0, 0, 2, 3).perimeter() == 10\n')},
        {"prompt": ('Add a function `centroid(points)` to geometry/vector.py that returns the mean point (a '
                   'Vec) of a non-empty list of Vec, and raises ValueError for an empty list.'),
         "test": ('import pytest\nfrom geometry.vector import Vec, centroid\n\n\ndef test_centroid():\n'
                  '    assert centroid([Vec(0, 0), Vec(2, 4)]) == Vec(1, 2)\n'
                  '    with pytest.raises(ValueError):\n        centroid([])\n')},
    ],
    "bank": [
        {"prompt": ('Add a method `statement()` to `Account` in bank/account.py that returns the history as '
                   "lines like 'deposit 500' and 'withdraw 200', followed by a last line 'balance 300'."),
         "test": ("from bank.account import Account\n\n\ndef test_statement():\n    a = Account('ann')\n"
                  '    a.deposit(500)\n    a.withdraw(200)\n'
                  "    assert a.statement() == ['deposit 500', 'withdraw 200', 'balance 300']\n")},
        {"prompt": ('Add a method `close(owner)` to `Ledger` in bank/ledger.py: it removes the account and '
                   'returns its balance, and raises ValueError if the balance is negative.'),
         "test": ('import pytest\nfrom bank.ledger import Ledger\n\n\ndef test_close():\n'
                  "    led = Ledger()\n    led.open('ann', 300)\n"
                  "    led.open('bob', 0, overdraft_limit=100)\n    led.accounts['bob'].withdraw(50)\n"
                  "    assert led.close('ann') == 300\n    assert 'ann' not in led.accounts\n"
                  "    with pytest.raises(ValueError):\n        led.close('bob')\n")},
    ],
    "scheduler": [
        {"prompt": ('Add a function `split_long(intervals, max_length)` to scheduler/intervals.py that splits '
                   'every interval longer than max_length into consecutive pieces of at most max_length '
                   'minutes.'),
         "test": ('from scheduler.intervals import split_long\n\n\ndef test_split():\n'
                  '    assert split_long([(0, 25), (30, 35)], 10) == [(0, 10), (10, 20), (20, 25), (30, 35)]\n')},
        {"prompt": ('Add a method `peek()` to `JobQueue` in scheduler/queue.py that returns the next job '
                   'without removing it (IndexError if empty), and a method `total_minutes()` with the sum of '
                   'all queued jobs.'),
         "test": ('import pytest\nfrom scheduler.queue import JobQueue\n\n\ndef test_peek_total():\n'
                  '    q = JobQueue()\n    with pytest.raises(IndexError):\n        q.peek()\n'
                  "    q.push('a', 2, 20)\n    q.push('b', 1, 15)\n"
                  "    assert q.peek().name == 'b' and len(q) == 2\n    assert q.total_minutes() == 35\n")},
    ],
}


# ---- mutations --------------------------------------------------------------------------------
def line_offsets(src: str) -> list[int]:
    offs, n = [0], 0
    for line in src.split("\n"):
        n += len(line) + 1
        offs.append(n)
    return offs


def mutation_sites(src: str) -> list[tuple[int, int, str, str]]:
    """(start, end, replacement, kind) character spans in `src`."""
    tree = ast.parse(src)
    offs = line_offsets(src)
    pos = lambda line, col: offs[line - 1] + col   # noqa: E731
    sites = []
    for fn in ast.walk(tree):
        if not isinstance(fn, ast.FunctionDef) or ast.get_docstring(fn) == src:
            continue
        for node in ast.walk(fn):
            if isinstance(node, ast.BinOp) and type(node.op) in SWAP_BIN:
                a, b = pos(node.left.end_lineno, node.left.end_col_offset), pos(node.right.lineno, node.right.col_offset)
                op = OP_TEXT[type(node.op)]
                i = src.find(op, a, b)
                if i >= 0 and src[a:b].count(op) == 1 and (op != "/" or "//" not in src[a:b]):
                    sites.append((i, i + len(op), SWAP_BIN[type(node.op)], "operator"))
            elif isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in SWAP_CMP:
                a, b = pos(node.left.end_lineno, node.left.end_col_offset), pos(node.comparators[0].lineno,
                                                                                node.comparators[0].col_offset)
                op = OP_TEXT[type(node.ops[0])]
                seg = src[a:b]
                m = re.search(r"(?<![<>=!])" + re.escape(op) + r"(?![<>=])", seg)
                if m:
                    sites.append((a + m.start(), a + m.end(), SWAP_CMP[type(node.ops[0])], "comparison"))
            elif isinstance(node, ast.Constant) and type(node.value) is int and node.value in (0, 1, 2, 3, 5, 10, 60, 100):
                s, e = pos(node.lineno, node.col_offset), pos(node.end_lineno, node.end_col_offset)
                if src[s:e] == str(node.value):
                    sites.append((s, e, str(node.value + 1), "constant"))
            elif isinstance(node, ast.BoolOp) and len(node.values) == 2:
                a = pos(node.values[0].end_lineno, node.values[0].end_col_offset)
                b = pos(node.values[1].lineno, node.values[1].col_offset)
                word = "and" if isinstance(node.op, ast.And) else "or"
                i = src.find(f" {word} ", a, b)
                if i >= 0:
                    sites.append((i + 1, i + 1 + len(word), "or" if word == "and" else "and", "boolean"))
            elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
                s = pos(node.lineno, node.col_offset)
                if src.startswith("not ", s):
                    sites.append((s, s + 4, "", "negation"))
    return sorted(set(sites))


def run_tests(root: str, tests: str = "tests") -> tuple[bool, str]:
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", tests],
                       cwd=root, capture_output=True, text=True, timeout=120, check=False,
                       env={**os.environ, "COLUMNS": "300", "PYTHONDONTWRITEBYTECODE": "1"})
    return r.returncode == 0, r.stdout + r.stderr


def failure_summary(out: str) -> tuple[str, str]:
    """(failing test id, one-line error) from pytest -q output."""
    m = re.search(r"^FAILED (\S+)(?: - (.*))?$", out, re.MULTILINE)
    if m:
        return m.group(1), (m.group(2) or "").strip()[:200]
    m = re.search(r"^ERROR (\S+)", out, re.MULTILINE)
    return (m.group(1) if m else "tests"), "error while collecting tests"


def package_files(repo_dir: str) -> list[str]:
    out = []
    for dp, _, fns in os.walk(repo_dir):
        for fn in fns:
            rel = os.path.relpath(os.path.join(dp, fn), repo_dir)
            if fn.endswith(".py") and not rel.startswith("tests") and fn != "__init__.py":
                out.append(rel)
    return sorted(out)


def bug_tasks(repo: str, per_repo: int, rng: random.Random) -> list[dict]:
    repo_dir = os.path.join(REPOS, repo)
    cands = []
    for rel in package_files(repo_dir):
        with open(os.path.join(repo_dir, rel)) as f:
            src = f.read()
        for s, e, rep, kind in mutation_sites(src):
            ls, le = src.rfind("\n", 0, s) + 1, src.find("\n", e)
            old_line = src[ls:le]
            new_line = src[ls:s] + rep + src[e:le]
            if src.count(old_line + "\n") == 1:
                cands.append((rel, old_line, new_line, kind))
    rng.shuffle(cands)
    out, per_file, kinds = [], {}, {}
    with tempfile.TemporaryDirectory() as tmp:
        for rel, old_line, new_line, kind in cands:
            if len(out) >= per_repo:
                break
            if per_file.get(rel, 0) >= max(2, per_repo // 3) or kinds.get(kind, 0) >= max(3, per_repo // 2):
                continue
            work = os.path.join(tmp, "w")
            shutil.rmtree(work, ignore_errors=True)
            shutil.copytree(repo_dir, work)
            apply_patch(work, [{"file": rel, "old": old_line, "new": new_line}])
            ok, log = run_tests(work)
            if ok:
                continue         # equivalent mutant or untested line
            test_id, err = failure_summary(log)
            per_file[rel] = per_file.get(rel, 0) + 1
            kinds[kind] = kinds.get(kind, 0) + 1
            if rng.random() < 0.5:
                prompt = (f"`python3 -m pytest {test_id}` fails"
                          + (f" with: {err}" if err else "") + ". Fix the bug in the package code "
                          "(don't change the tests).")
                style = "test_id"
            else:
                prompt = "The test suite (`python3 -m pytest`) fails. Find the bug in the package code and fix it " \
                         "(don't change the tests)."
                style = "vague"
            out.append({"id": f"{repo}-bug-{len(out):02d}", "repo": repo, "split": SPLIT[repo], "kind": "bug",
                        "detail": {"kind": kind, "file": rel, "style": style, "failing": test_id},
                        "prompt": prompt, "patch": [{"file": rel, "old": old_line, "new": new_line}]})
    return out


def apply_patch(root: str, patch: list[dict]) -> None:
    for p in patch:
        path = os.path.join(root, p["file"])
        with open(path) as f:
            src = f.read()
        assert src.count(p["old"] + "\n") == 1, (p["file"], p["old"])
        with open(path, "w") as f:
            f.write(src.replace(p["old"] + "\n", p["new"] + "\n"))


def rename_tasks(repo: str) -> list[dict]:
    out = []
    for i, (old, new) in enumerate(RENAMES[repo]):
        out.append({"id": f"{repo}-rename-{i:02d}", "repo": repo, "split": SPLIT[repo], "kind": "rename",
                    "detail": {"old": old, "new": new},
                    "prompt": f"Rename the function `{old}` to `{new}` everywhere in this project, "
                              "including the tests, and make sure the tests still pass.",
                    "patch": []})
    return out


def feature_tasks(repo: str) -> list[dict]:
    return [{"id": f"{repo}-feature-{i:02d}", "repo": repo, "split": SPLIT[repo], "kind": "feature",
             "detail": {}, "prompt": f["prompt"], "patch": [], "hidden_test": f["test"]}
            for i, f in enumerate(FEATURES[repo])]


# ---- materialize and check (used by agent_eval.py) ----------------------------------------------
def test_fraction(root: str, tests: str = "tests") -> float:
    """Fraction of tests that pass (whole suite, no -x); 0 if collection fails."""
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", tests],
                       cwd=root, capture_output=True, text=True, timeout=120, check=False,
                       env={**os.environ, "COLUMNS": "300", "PYTHONDONTWRITEBYTECODE": "1"})
    out = r.stdout + r.stderr
    passed = sum(int(x) for x in re.findall(r"(\d+) passed", out))
    failed = sum(int(x) for x in re.findall(r"(\d+) (?:failed|error)", out))
    return passed / (passed + failed) if passed + failed else 0.0


def _read(path: str) -> str:
    if not os.path.exists(path):
        return ""
    with open(path, encoding="utf-8", errors="replace") as f:
        return f.read()


_start_fraction: dict[str, float] = {}


def start_fraction(task: dict) -> float:
    """Test pass fraction of the untouched task (bug tasks: with the mutation in place)."""
    if task["id"] not in _start_fraction:
        with tempfile.TemporaryDirectory() as tmp:
            d = os.path.join(tmp, "w")
            materialize(task, d)
            check(task, d)
            _start_fraction[task["id"]] = test_fraction(d)
    return _start_fraction[task["id"]]


def partial_score(task: dict, root: str) -> float:
    """Dense credit for a failed task, in [-0.5, 1) (call after check(), which restored the tests).

    bug: 0.25 for editing the mutated file, 0.25 for changing the mutated line, plus 0.5 x the share of
    the initially failing tests that now pass (negative when tests that passed now fail).
    rename: 0.5 x share of old-name uses removed from the package + 0.5 x test pass fraction.
    feature: 0.3 if the new name is defined in the package + 0.7 x hidden test pass fraction."""
    if task["kind"] == "bug":
        p = task["patch"][0]
        src = _read(os.path.join(root, p["file"]))
        mutated = _read(os.path.join(REPOS, task["repo"], p["file"])).replace(p["old"] + "\n", p["new"] + "\n")
        f0 = start_fraction(task)
        gain = (test_fraction(root) - f0) / (1 - f0) if f0 < 1 else 0.0
        return 0.25 * (src != mutated) + 0.25 * (p["new"] + "\n" not in src) + 0.5 * max(-1.0, min(1.0, gain))
    if task["kind"] == "rename":
        old = task["detail"]["old"]

        def count(top: str) -> int:
            n = 0
            for dp, dns, fns in os.walk(top):
                dns[:] = [x for x in dns if x != "tests" and not x.startswith(".")]
                n += sum(len(re.findall(rf"\b{re.escape(old)}\b", _read(os.path.join(dp, fn))))
                         for fn in fns if fn.endswith(".py"))
            return n
        before = count(os.path.join(REPOS, task["repo"]))
        return 0.5 * (max(0.0, 1 - count(root) / before) if before else 0) + 0.5 * test_fraction(root)
    name = re.search(r"`(\w+)", task["prompt"])
    defined = bool(name) and subprocess.run(
        ["grep", "-rqE", rf"def {name.group(1)}\b|{name.group(1)}\s*[:=]", "--include=*.py", "--exclude-dir=tests", "."],
        cwd=root, check=False).returncode == 0
    return 0.3 * defined + 0.7 * test_fraction(root, "tests/test_hidden.py")


def materialize(task: dict, dest: str) -> None:
    shutil.copytree(os.path.join(REPOS, task["repo"]), dest,
                    ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache"))
    apply_patch(dest, task["patch"])


def check(task: dict, root: str) -> tuple[bool, str]:
    """Restore the original (renamed / hidden) tests next to the agent's code and run them."""
    src_tests = os.path.join(REPOS, task["repo"], "tests")
    tests = os.path.join(root, "tests")
    shutil.rmtree(tests, ignore_errors=True)
    shutil.copytree(src_tests, tests, ignore=shutil.ignore_patterns("__pycache__"))
    if task["kind"] == "rename":
        old, new = task["detail"]["old"], task["detail"]["new"]
        for fn in os.listdir(tests):
            p = os.path.join(tests, fn)
            with open(p) as f:
                s = f.read()
            with open(p, "w") as f:
                f.write(re.sub(rf"\b{re.escape(old)}\b", new, s))
        r = subprocess.run(["grep", "-rwl", "--include=*.py", old, "."], cwd=root, capture_output=True, text=True, check=False)
        left = [x for x in r.stdout.split() if not x.startswith("./tests/")]
        if left:
            return False, f"{old} still in {left}"
    if task.get("hidden_test"):
        with open(os.path.join(tests, "test_hidden.py"), "w") as f:
            f.write(task["hidden_test"])
    return run_tests(root)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--per-repo", type=int, default=10, help="bug tasks per project")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=os.path.join(HERE, "agent_tasks.json"))
    a = p.parse_args()
    rng = random.Random(a.seed)
    tasks = []
    for repo in SPLIT:
        ok, log = run_tests(os.path.join(REPOS, repo))
        assert ok, f"{repo}'s own tests fail:\n{log}"
        tasks += bug_tasks(repo, a.per_repo, rng) + rename_tasks(repo) + feature_tasks(repo)

    # Self-check: the unmodified project passes every check except bug tasks (and features, which need code).
    with tempfile.TemporaryDirectory() as tmp:
        for t in tasks:
            d = os.path.join(tmp, t["id"])
            shutil.copytree(os.path.join(REPOS, t["repo"]), d)
            if t["kind"] == "bug":
                ok, _ = check(t, d)
                assert ok, t["id"]
                apply_patch(d, t["patch"])
                ok, _ = check(t, d)
                assert not ok, t["id"]
            elif t["kind"] == "rename":       # a plain word-boundary rename everywhere must pass
                old, new = t["detail"]["old"], t["detail"]["new"]
                for dp, _, fns in os.walk(d):
                    for fn in fns:
                        if fn.endswith(".py"):
                            q = os.path.join(dp, fn)
                            with open(q) as f:
                                s = f.read()
                            with open(q, "w") as f:
                                f.write(re.sub(rf"\b{re.escape(old)}\b", new, s))
                ok, log = check(t, d)
                assert ok, (t["id"], log[-500:])
    with open(a.out, "w") as f:
        json.dump(tasks, f, indent=1)
    by = {}
    for t in tasks:
        by[(t["split"], t["kind"])] = by.get((t["split"], t["kind"]), 0) + 1
    print(f"{len(tasks)} tasks -> {a.out}: " + ", ".join(f"{s}/{k} {n}" for (s, k), n in sorted(by.items())))


if __name__ == "__main__":
    main()
