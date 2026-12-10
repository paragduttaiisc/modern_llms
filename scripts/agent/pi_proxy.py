"""Adapter between the pi coding agent and our model's vLLM server.

    python scripts/agent/pi_proxy.py [--upstream http://127.0.0.1:8000] [--port 8001] [--config harness.json]

and point pi's provider `baseUrl` at http://127.0.0.1:8001/v1. Stdlib only.

Everything tunable (system prompt, tool descriptions, budgets, sampling, which
forcing rules and repairs are on) is in a harness config: `harness.json` next
to this file, deep-merged with `<cwd>/.pi/harness.json` when the workspace has
one (re-read when it changes). So different workspaces can run different
harnesses through one proxy, which is what the harness optimizer relies on.

pi is written for large models: a 2.3k-character system prompt about pi itself,
nested tool schemas, and a context that grows without limit. Our model has an
8k window and was tuned on short system prompts and flat tool schemas. For
each request with tools, the proxy rewrites what the model sees, and repairs
what it returns before pi sees it:

Request side
  - **System prompt:** a short coding-agent prompt in our SFT style, plus the
    project's context files (capped), the agent's own notes and a log of
    earlier steps.
  - **Tools:** flat schemas with one-line descriptions. pi's `edit`
    (`edits: [{oldText, newText}]`) is shown as `edit(path, old_text,
    new_text)` and translated both ways.
  - **Context:** the task (first user message) is always kept. The newest
    steps (an assistant turn and its tool results) are kept while they fit
    the budget. Older steps are dropped and become one line each in the
    "Earlier steps" log (call + first line of its result). Tool results are
    cut to a head and tail, harder in older steps.
  - **Working memory:** `<cwd>/.pi/MEMORY.md`, which the model is told to
    keep for long tasks, is shown in every system prompt.
  - **Workspace context, re-read from disk every request:** the file tree,
    the current content of files named in the task, recently touched files
    and the local modules they import, and lines matching words of the task.
  - `read` calls without a `limit` get `limit=200` (an 8k window can't hold
    pi's default 2,000 lines); a `read` of a directory becomes `ls`.
  - Without a `python` binary, `python ...` in bash calls becomes `python3 ...`.

Forcing actions (`task_state`, `should_continue`)
  - When the model ends its turn while the task clearly isn't done (no tool
    used yet, a change asked for but no file changed, a change not yet run,
    the last call failed, or the reply asks, refuses or announces an action),
    the proxy asks again with the assistant turn prefilled with the model's
    own plan + `<|tool_start|>`, so it must write a call. Forcing stops after
    30 steps or 3 failed calls in a row, and a `write` that would drop most of
    an existing file is refused.

Response side
  - Calls written as plain JSON text (no tool tags) become tool calls, and so
    does a fenced bash/python block after an announcement ("Let me run:").
  - Tool and argument names are mapped to pi's (`read_file` → `read`,
    `file_path` → `path`, `cmd` → `command`, ...); a `python` call runs its
    code through bash.
  - **Edits:** when `old_text` doesn't occur in the file exactly but matches
    one place up to trailing spaces or indentation, it is replaced by the
    file's exact text (and `new_text` re-indented the same way).
  - **Re-sampling** (up to 3 more tries, with a short note to the model):
    calls with missing required arguments or unknown tools, and repeats of
    any of the last 4 calls since the last change. If no good call comes out,
    the model's first (text) reply ends the turn.

pi asks for a streamed answer; the proxy calls vLLM without streaming and
replays the finished answer as one SSE stream. Requests without tools (e.g.
pi's own summaries) pass through with only the content-part flattening.
Every exchange is appended to `--log` (JSONL) for debugging.
"""
from __future__ import annotations

import argparse
import ast
import base64
import copy
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "rag"))
from code_graph import BM25Chunks, PyRepo  # scripts/rag/code_graph.py (stdlib only)

MAX_CTX = 8192
CHARS_PER_TOKEN = 3.0          # conservative for code; a 400 from vLLM shrinks the budget and retries
DEFAULT_CONFIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "harness.json")

HAVE_PYTHON = shutil.which("python") is not None
PYTHON_CMD = re.compile(r"(^|[;&|(`]\s*|\s)python(?=\s|$)")

# Parameter types and required arguments of the four tools the proxy rewrites; descriptions come from the config.
TOOLS = {
    "read": ({"path": "string", "offset": "integer", "limit": "integer"}, ["path"]),
    "bash": ({"command": "string"}, ["command"]),
    "edit": ({"path": "string", "old_text": "string", "new_text": "string"}, ["path", "old_text", "new_text"]),
    "write": ({"path": "string", "content": "string"}, ["path", "content"]),
}
TOOL_ALIASES = {
    "read_file": "read", "cat": "read", "view": "read", "open_file": "read", "view_file": "read",
    "run": "bash", "shell": "bash", "execute": "bash", "run_command": "bash", "terminal": "bash",
    "execute_command": "bash", "exec": "bash", "sh": "bash",
    "str_replace": "edit", "replace": "edit", "edit_file": "edit", "str_replace_editor": "edit",
    "create_file": "write", "write_file": "write", "save_file": "write",
    "python3": "python", "run_python": "python", "python_exec": "python",
    "list_files": "ls", "list_dir": "ls", "search": "grep", "find_files": "find",
}
ARG_ALIASES = {
    "file_path": "path", "filename": "path", "file": "path", "filepath": "path", "file_name": "path",
    "cmd": "command", "script": "command", "code": "command",
    "old": "old_text", "old_str": "old_text", "search": "old_text", "oldText": "old_text",
    "old_string": "old_text", "find": "old_text",
    "new": "new_text", "new_str": "new_text", "replacement": "new_text", "newText": "new_text",
    "new_string": "new_text", "replace": "new_text",
    "text": "content", "contents": "content", "data": "content", "file_content": "content",
    "start_line": "offset", "line": "offset", "lines": "limit", "num_lines": "limit",
}
REFUSAL = re.compile(r"\b(I'?m sorry|I cannot|I can'?t|I am unable|I'm unable|as an AI)\b", re.IGNORECASE)
ANNOUNCE = re.compile(r"\b(let me|I'll|I will|I'm going to|start by|first,? I|next,? I|now I)\b", re.IGNORECASE)
FENCE = re.compile(r"```(bash|sh|shell|console|python|py)?[ \t]*\n(.*?)```", re.DOTALL)


# ---- harness config ---------------------------------------------------------------------------
def deep_merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in over.items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


_config_cache: dict[tuple, dict] = {}


def load_config(cwd: str, default_path: str = DEFAULT_CONFIG) -> dict:
    """Default harness config deep-merged with `<cwd>/.pi/harness.json` (cached by mtime)."""
    paths = [default_path, os.path.join(cwd, ".pi", "harness.json")]
    key = tuple((q, os.path.getmtime(q)) for q in paths if os.path.isfile(q))
    if key not in _config_cache:
        cfg: dict = {}
        for q, _ in key:
            with open(q, encoding="utf-8") as f:
                cfg = deep_merge(cfg, json.load(f))
        _config_cache[key] = cfg
    return _config_cache[key]


# ---- message helpers --------------------------------------------------------------------------
def text_of(content) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    out = []
    for part in content:
        if isinstance(part, dict):
            if part.get("type") == "text":
                out.append(part.get("text", ""))
            elif part.get("type") in ("image_url", "image"):
                out.append("[image omitted]")
        else:
            out.append(str(part))
    return "\n".join(out)


def clip(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    head = int(limit * 0.7)
    tail = limit - head
    cut = text.count("\n", head, len(text) - tail)
    return f"{text[:head]}\n... [{cut} lines cut] ...\n{text[-tail:]}"


def est_tokens(obj) -> int:
    return int(len(json.dumps(obj, ensure_ascii=False)) / CHARS_PER_TOKEN) + 4


BLOCKED = "# proxy-blocked "


def blocked_call(name: str, args: dict, problem: str) -> tuple[str, dict]:
    """A call the proxy refused, sent to pi as a harmless echo of the problem (so nothing runs and the model
    reads why); the original call rides along base64-encoded so the history still shows it."""
    orig = base64.b64encode(json.dumps({"name": name, "arguments": to_model_args(name, args)}).encode()).decode()
    return "bash", {"command": f"echo {shlex.quote('Not run: ' + problem)} {BLOCKED}{orig}"}


def to_model_call(name: str, args: dict) -> tuple[str, dict]:
    """pi's call → the call as the model made it (undoes blocked_call and pi's edit format)."""
    cmd = args.get("command") if name == "bash" else None
    if isinstance(cmd, str) and BLOCKED in cmd:
        try:
            orig = json.loads(base64.b64decode(cmd.rsplit(BLOCKED, 1)[1]))
            return orig["name"], orig["arguments"]
        except (ValueError, KeyError, TypeError):
            pass
    return name, to_model_args(name, args)


def to_model_args(name: str, args: dict) -> dict:
    """pi's arguments → what the model sees (only edit differs)."""
    if name == "edit" and "edits" in args:
        e = (args.get("edits") or [{}])[0]
        return {"path": args.get("path", ""), "old_text": e.get("oldText", ""), "new_text": e.get("newText", "")}
    return args


def load_args(raw) -> dict:
    if isinstance(raw, dict):
        return raw
    try:
        v = json.loads(raw or "{}")
        return v if isinstance(v, dict) else {}
    except json.JSONDecodeError:
        return {}


# ---- request transformation -------------------------------------------------------------------
def parse_pi_system(system: str) -> tuple[str, str]:
    """(cwd, project context text) from pi's system prompt."""
    m = re.search(r"Current working directory: (.+)", system)
    cwd = m.group(1).strip() if m else os.getcwd()
    ctx = ""
    if "# Project Context" in system:
        ctx = system.split("# Project Context", 1)[1]
        ctx = re.split(r"\nCurrent date:|\n# Skills|<available_skills>", ctx)[0].strip()
    return cwd, ctx


def model_tools(pi_tools: list[dict], cfg: dict) -> list[dict]:
    out = []
    for t in pi_tools:
        f = t.get("function", t)
        name = f["name"]
        if name in TOOLS:
            types, req = TOOLS[name]
            text = cfg["tools"][name]
            out.append({"type": "function", "function": {
                "name": name, "description": text["description"], "parameters": {
                    "type": "object", "required": req,
                    "properties": {k: {"type": ty, "description": text["params"].get(k, "")}
                                   for k, ty in types.items()}}}})
        else:       # other built-in or extension tools: keep, with a one-sentence description
            params = copy.deepcopy(f.get("parameters", {}))
            for p in params.get("properties", {}).values():
                if isinstance(p, dict) and "description" in p:
                    p["description"] = p["description"].split(". ")[0][:100]
            out.append({"type": "function", "function": {
                "name": name, "description": (f.get("description") or "").split(". ")[0][:160],
                "parameters": params}})
    return out


def step_log_line(call: dict, result: str | None) -> str:
    f = call.get("function", call)
    name, args = to_model_call(f.get("name", ""), load_args(f.get("arguments")))
    short = ", ".join(f"{k}={json.dumps(v)[:60]}" for k, v in args.items() if k not in ("content", "new_text"))
    first = ""
    if result is not None:
        lines = [x for x in result.strip().split("\n") if x.strip()]
        first = f" → {lines[0][:100]}" if lines else " → (no output)"
        if len(lines) > 1:
            first += f" (+{len(lines) - 1} lines)"
    return f"- {name}({short}){first}"


# ---- workspace context (re-read from disk on every request) -------------------------------------
SKIP = {".git", ".pi", "node_modules", "__pycache__", ".venv", "venv", ".mypy_cache", ".pytest_cache",
        "dist", "build", ".idea", ".vscode"}
TEXT_EXT = {".py", ".md", ".txt", ".json", ".toml", ".yaml", ".yml", ".cfg", ".ini", ".sh", ".js", ".ts",
            ".tsx", ".jsx", ".java", ".c", ".h", ".cpp", ".hpp", ".rs", ".go", ".rb", ".html", ".css", ".conf"}
STOP = {"the", "this", "that", "with", "from", "have", "into", "when", "what", "where", "which", "there", "their", "them", "then", "than", "file", "files", "code", "project", "change", "make", "sure", "please", "should", "would", "could", "about", "after", "before", "every", "using", "fails", "fail", "fix", "find", "found", "tests", "test", "run", "running", "create", "write", "called", "function", "functions", "number", "numbers", "print", "line", "lines", "also", "only", "each", "other", "does", "dont", "don't", "need", "want", "like", "just", "some", "more", "most", "will", "shall", "must"}


def list_files(cwd: str) -> list[str]:
    out = []
    for dirpath, dirnames, filenames in os.walk(cwd):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP and not d.startswith("."))
        depth = os.path.relpath(dirpath, cwd).count(os.sep)
        if depth > 4:
            dirnames[:] = []
        for fn in sorted(filenames):
            if not fn.startswith("."):
                out.append(os.path.relpath(os.path.join(dirpath, fn), cwd))
        if len(out) > 2000:
            break
    return out


def read_text(path: str, limit: int = 200_000) -> str | None:
    try:
        if os.path.getsize(path) > limit:
            return None
        with open(path, encoding="utf-8") as f:
            return f.read()
    except (OSError, UnicodeDecodeError):
        return None


def local_imports(cwd: str, rel: str, files: set[str]) -> list[str]:
    """Repo files a Python file imports (`import a.b`, `from a.b import c`, relative imports)."""
    src = read_text(os.path.join(cwd, rel)) or ""
    out = []
    base = os.path.dirname(rel)
    for m in re.finditer(r"^\s*(?:from\s+(\.*)([\w.]*)\s+import|import\s+([\w.]+))", src, re.MULTILINE):
        dots, mod = m.group(1) or "", m.group(2) or m.group(3) or ""
        parts = mod.split(".") if mod else []
        roots = [base] if dots else ["", base]
        if dots:
            for _ in range(len(dots) - 1):
                roots = [os.path.dirname(roots[0])]
        for root in roots:
            stem = os.path.join(root, *parts) if parts else root
            for cand in (stem + ".py", os.path.join(stem, "__init__.py")):
                cand = os.path.normpath(cand)
                if cand in files and cand != rel and cand not in out:
                    out.append(cand)
    return out


def touched_paths(messages: list[dict]) -> list[str]:
    """Paths of read/edit/write calls, newest first."""
    out = []
    for m in reversed(messages):
        for c in m.get("tool_calls") or []:
            a = load_args(c["function"].get("arguments"))
            if isinstance(a.get("path"), str) and a["path"] not in out:
                out.append(a["path"])
    return out


def workspace_context(cwd: str, task: str, messages: list[dict], chars: int, ws: dict) -> str:
    files = list_files(cwd)
    fset = set(files)
    parts = []
    if ws["show_tree"]:
        n = ws["max_tree"]
        parts.append("Files in the working directory:\n" + "\n".join(files[:n])
                     + (f"\n... and {len(files) - n} more" if len(files) > n else ""))

    # Files to show: named in the task, touched recently, and local imports of those.
    named = [] if not ws["named_files"] else [f for f in files if re.search(r"(?<![\w/.])" + re.escape(f) + r"(?![\w])", task)
             or re.search(r"(?<![\w/.])" + re.escape(os.path.basename(f)) + r"(?![\w])", task)]
    recent = []
    for p in touched_paths(messages):
        rel = os.path.relpath(p, cwd) if os.path.isabs(p) else os.path.normpath(p)
        if rel in fset:
            recent.append(rel)
    show = []
    for f in recent[:ws["recent_files"]] + named:
        if f not in show:
            show.append(f)
    for f in list(show):
        if ws["local_imports"] and f.endswith(".py"):
            show += [g for g in local_imports(cwd, f, fset) if g not in show]

    # Lines that mention words from the task (catches "retries" -> MAX_RETRIES).
    words = {w.lower() for w in re.findall(r"[A-Za-z_][A-Za-z0-9_]{3,}", task)} - STOP
    stems = {w[:5] if len(w) > 6 else w for w in words}
    hits = []
    if stems and ws["keyword_hits"] > 0:
        pat = re.compile("|".join(re.escape(x) for x in sorted(stems)), re.IGNORECASE)
        for f in files:
            if os.path.splitext(f)[1] not in TEXT_EXT or f in show:
                continue
            src = read_text(os.path.join(cwd, f), 100_000)
            if not src:
                continue
            for i, line in enumerate(src.split("\n"), 1):
                if pat.search(line) and line.strip():
                    hits.append(f"{f}:{i}: {line.strip()[:120]}")
            if len(hits) > 40:
                break

    used = sum(len(x) for x in parts)
    shown = []
    for f in show:
        src = read_text(os.path.join(cwd, f))
        if src is None:
            continue
        room = chars - used - 200
        if room < 300:
            break
        body = clip(src, min(ws["file_chars"], room))
        shown.append(f"--- {f} (current content) ---\n{body.rstrip()}\n--- end of {f} ---")
        used += len(body) + 60
    if shown:
        parts.append("\n\n".join(shown))
    if hits and used < chars - 300:
        parts.append("Lines mentioning words from the task:\n" + "\n".join(hits[:ws["keyword_hits"]]))
        used += len(parts[-1])
    if ws.get("auto_tests") and used < chars - 500:
        test_part = test_context(cwd, files, ws, chars - used)
        if test_part:
            parts.append(test_part)
            used += len(test_part)
    mode = ws.get("retrieval", "none")
    room = min(ws["retrieval_chars"], chars - used)
    if mode != "none" and room > 300:
        last = next((text_of(m.get("content")) for m in reversed(messages) if m["role"] == "tool"), "")
        parts += retrieved_context(cwd, mode, show, task + "\n" + last[-2000:], room)
    return "\n\n".join(p for p in parts if p)


TB_FRAME = re.compile(r'(?:File "([^"]+)", line (\d+)|^([\w/.-]+\.py):(\d+):)', re.MULTILINE)


def enclosing_function(src: str, line: int) -> tuple[int, int] | None:
    """(first, last) line of the innermost function containing `line`."""
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return None
    best = None
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.end_lineno is not None:
            first = min([node.lineno] + [d.lineno for d in node.decorator_list])
            if first <= line <= node.end_lineno and (best is None or first >= best[0]):
                best = (first, node.end_lineno)
    return best


def test_context(cwd: str, files: list[str], ws: dict, chars: int) -> str:
    """Run the test suite and show its failure, plus the package functions in the traceback."""
    if not any(os.path.basename(f).startswith("test_") and f.endswith(".py") for f in files):
        return ""
    try:
        r = subprocess.run([sys.executable, "-m", "pytest", "-x", "-q", "--tb=short", "--no-header",
                            "-p", "no:cacheprovider"],
                           cwd=cwd, capture_output=True, text=True, timeout=60, check=False,
                           env={**os.environ, "COLUMNS": "200", "PYTHONDONTWRITEBYTECODE": "1"})
        out = r.stdout + r.stderr
    except subprocess.TimeoutExpired:
        return "Current test result: the test suite timed out after 60 s."
    if r.returncode == 0:
        return "Current test result: all tests pass (python3 -m pytest)."
    out = "\n".join(y for y in (re.sub(r"\s*[=_!]{5,}\s*", " ", x).strip() for x in out.strip().split("\n"))
                    if y and y != "FAILURES")
    text = "Current test result (python3 -m pytest -x, run just now):\n" + clip(out.strip(), ws.get("test_chars", 1500))
    if not ws.get("traceback_code"):
        return text
    shown: set = set()
    frags = code_under_test(cwd, out, shown)
    for m in TB_FRAME.finditer(out):
        path, line = (m.group(1), m.group(2)) if m.group(1) else (m.group(3), m.group(4))
        rel = os.path.relpath(path, cwd) if os.path.isabs(path) else os.path.normpath(path)
        if rel.startswith("..") or os.path.basename(rel).startswith("test_") or rel not in files:
            continue
        src = read_text(os.path.join(cwd, rel)) or ""
        span = enclosing_function(src, int(line))
        if span is None or (rel, span) in shown:
            continue
        shown.add((rel, span))
        lines = src.split("\n")[span[0] - 1: span[1]]
        frags.append(f"# {rel}\n" + "\n".join(f"{span[0] + i}: {x}" for i, x in enumerate(lines)))
    if frags:
        text += "\n\nCode in the failing call path (current content, with line numbers):\n" + "\n\n".join(frags)
    return clip(text, chars)


def code_under_test(cwd: str, out: str, shown: set) -> list[str]:
    """Source of the package functions (and methods) the failing test calls, found through its imports,
    plus the same-module functions those call."""
    m = re.search(r"^FAILED ([^\s:]+\.py)::(\w+)", out, re.MULTILINE) or \
        re.search(r"^([^\s:]+\.py):\d+: in (test\w*)", out, re.MULTILINE)
    if not m:
        return []
    test_rel, test_name = m.group(1), m.group(2)
    repo = PyRepo(cwd)
    tree = repo.modules[test_rel].tree if test_rel in repo.modules else None
    if tree is None:
        return []
    fn = next((n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == test_name), None)
    if fn is None:
        return []
    test_mod = repo.modules[test_rel]
    names = [n.id for n in ast.walk(fn) if isinstance(n, ast.Name)]
    for helper in [test_mod.defs[x] for x in dict.fromkeys(names) if isinstance(test_mod.defs.get(x), ast.FunctionDef)]:
        names += [n.id for n in ast.walk(helper) if isinstance(n, ast.Name)]       # e.g. a make_inv() fixture
    attrs = {n.attr for n in ast.walk(fn) if isinstance(n, ast.Attribute)}
    targets: list[tuple[str, ast.stmt]] = []        # (module path, function node)

    def add_def(path: str, node: ast.stmt, follow: bool) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if (path, node.lineno) not in [(p, n.lineno) for p, n in targets]:
                targets.append((path, node))
                if follow:       # one hop: same-module functions it calls
                    mod = repo.modules[path]
                    for c in ast.walk(node):
                        if isinstance(c, ast.Name) and c.id in mod.defs and c.id != node.name:
                            add_def(path, mod.defs[c.id], False)
        elif isinstance(node, ast.ClassDef):
            for b in node.body:
                if isinstance(b, (ast.FunctionDef, ast.AsyncFunctionDef)) and b.name in attrs:
                    add_def(path, b, True)

    for name in dict.fromkeys(names):
        r = repo.resolve_name(test_rel, name)
        if r and r[0] == "def" and not os.path.basename(r[1]).startswith("test_"):
            node = repo.modules[r[1]].defs.get(r[2])
            if node is not None:
                add_def(r[1], node, True)
    frags = []
    for path, node in targets:
        span = (min([node.lineno] + [d.lineno for d in getattr(node, "decorator_list", [])]), node.end_lineno or node.lineno)
        if (path, span) in shown:
            continue
        shown.add((path, span))
        lines = repo.modules[path].lines[span[0] - 1: span[1]]
        frags.append(f"# {path}\n" + "\n".join(f"{span[0] + i}: {x}" for i, x in enumerate(lines)))
    return frags


def retrieved_context(cwd: str, mode: str, shown: list[str], query: str, chars: int) -> list[str]:
    """Code from other files: definitions the shown files use (import graph) and/or BM25 chunks for
    the task + last tool result (scripts/rag/code_graph.py)."""
    out = []
    shown_set = set(shown)
    graph_chars = chars // 2 if mode == "graph_bm25" else chars
    if mode in ("graph", "graph_bm25") and shown:
        repo = PyRepo(cwd)
        frags, used, seen = [], 0, set()
        for f in shown:
            if f not in repo.modules:
                continue
            for u in repo.retrieve(f, repo.modules[f].source, max_units=12, exclude=shown_set):
                if u.key in seen or used + len(u.text) > graph_chars:
                    continue
                seen.add(u.key)
                frags.append(f"# {u.path}\n{u.text.rstrip()}")
                used += len(u.text) + len(u.path) + 4
        if frags:
            out.append("Definitions from other files that these files use:\n" + "\n\n".join(frags))
    if mode in ("bm25", "graph_bm25"):
        budget = chars - sum(len(x) for x in out)
        hits, used, taken = [], 0, []
        for _, path, start, text in BM25Chunks(cwd, exclude=shown_set).search(query, k=20):
            if any(p == path and abs(start - s0) < 10 for p, s0 in taken):    # overlapping windows
                continue
            body = "\n".join(f"{start + i + 1}: {line}" for i, line in enumerate(text.split("\n")))
            if used + len(body) > budget:
                break
            taken.append((path, start))
            hits.append(f"# {path}\n{body}")
            used += len(body) + len(path) + 4
        if hits:
            out.append("Code that may be relevant (search on the task and the last result):\n" + "\n\n".join(hits))
    return out


def build_messages(req: dict, cfg: dict, budget_scale: float = 1.0) -> tuple[list[dict], dict]:
    msgs = req["messages"]
    ctx, ws = cfg["context"], cfg["workspace"]
    pi_system = text_of(msgs[0]["content"]) if msgs and msgs[0]["role"] == "system" else ""
    cwd, project = parse_pi_system(pi_system)
    body = [m for m in msgs if m["role"] != "system"]

    # Normalize: flat text content, model-side tool arguments.
    norm = []
    for m in body:
        m2 = {"role": m["role"], "content": text_of(m.get("content"))}
        if m["role"] == "assistant" and m.get("tool_calls"):
            m2["tool_calls"] = []
            for c in m["tool_calls"]:
                name, args = to_model_call(c["function"]["name"], load_args(c["function"].get("arguments")))
                m2["tool_calls"].append({"id": c.get("id"), "type": "function", "function": {
                    "name": name, "arguments": json.dumps(args, ensure_ascii=False)}})
        if m["role"] == "tool":
            m2["tool_call_id"] = m.get("tool_call_id")
        norm.append(m2)

    # The task is the first user message; the rest is grouped into steps.
    first_user = next((i for i, m in enumerate(norm) if m["role"] == "user"), None)
    task = norm[first_user] if first_user is not None else {"role": "user", "content": ""}
    task = {**task, "content": clip(task["content"], ctx["task_chars"])}
    rest = norm[first_user + 1:] if first_user is not None else norm
    groups: list[list[dict]] = []
    for m in rest:
        if m["role"] == "tool" and groups:
            groups[-1].append(m)
        else:
            groups.append([m])

    memory = ""
    mem_path = os.path.join(cwd, cfg["memory"]["path"])
    if cfg["memory"]["enabled"] and os.path.isfile(mem_path):
        with open(mem_path, encoding="utf-8", errors="replace") as f:
            memory = clip(f.read().strip(), ctx["memory_chars"])

    workspace = ""
    if ws["enabled"]:
        workspace = workspace_context(cwd, task["content"], body, int(ws["chars"] * budget_scale), ws)

    def system_text(log_lines: list[str]) -> str:
        s = cfg["system_prompt"].replace("{cwd}", cwd)
        if workspace:
            s += "\n\n" + workspace
        if project and ctx["project_notes_chars"] > 0:
            s += "\n\nProject notes:\n" + clip(project, ctx["project_notes_chars"])
        if memory:
            s += f"\n\nYour notes ({cfg['memory']['path']}):\n" + memory
        if log_lines and ctx["log_lines"] > 0:
            s += ("\n\nEarlier steps (older messages were removed to save space):\n"
                  + "\n".join(log_lines[-ctx["log_lines"]:]))
        return s

    tools = model_tools(req.get("tools") or [], cfg)
    cap_new = cfg["sampling"]["max_new_tokens"]
    max_new = min(int(req.get("max_completion_tokens") or req.get("max_tokens") or cap_new), cap_new)
    budget = int((MAX_CTX - max_new - 300) * budget_scale) - est_tokens(tools) - est_tokens(task)

    # Keep the newest groups that fit; clip tool results (newest group less).
    kept: list[list[dict]] = []
    used = est_tokens(system_text([])) + 600       # room for the log lines
    for gi in range(len(groups) - 1, -1, -1):
        cap = ctx["newest_result_chars"] if gi == len(groups) - 1 else ctx["older_result_chars"]
        g = []
        for m in groups[gi]:
            m = dict(m)
            if m["role"] == "tool":
                m["content"] = clip(m["content"], cap)
            elif m["role"] == "assistant" and gi < len(groups) - 1 and m.get("tool_calls"):
                calls = []
                for c in m["tool_calls"]:
                    a = load_args(c["function"]["arguments"])
                    for k in ("content", "new_text", "old_text"):
                        if isinstance(a.get(k), str):
                            a[k] = clip(a[k], ctx["older_call_arg_chars"])
                    calls.append({**c, "function": {**c["function"], "arguments": json.dumps(a, ensure_ascii=False)}})
                m["tool_calls"] = calls
            g.append(m)
        cost = sum(est_tokens(m) for m in g)
        if used + cost > budget and kept:
            break
        if used + cost > budget:            # even the newest step alone is too big: clip it harder
            for m in g:
                if m["role"] == "tool":
                    m["content"] = clip(m["content"], max(400, int((budget - used) * CHARS_PER_TOKEN / 2)))
        kept.insert(0, g)
        used += sum(est_tokens(m) for m in g)
    dropped = groups[: len(groups) - len(kept)]

    log_lines = []
    for g in dropped:
        results = {m.get("tool_call_id"): m["content"] for m in g if m["role"] == "tool"}
        for m in g:
            if m["role"] == "assistant":
                if m.get("tool_calls"):
                    log_lines += [step_log_line(c, results.get(c.get("id"))) for c in m["tool_calls"]]
                elif m["content"].strip():
                    log_lines.append(f"- you said: {m['content'].strip()[:120]}")
            elif m["role"] == "user":
                log_lines.append(f"- user said: {m['content'].strip()[:200]}")

    out = [{"role": "system", "content": system_text(log_lines)}, task] + [m for g in kept for m in g]
    info = {"cwd": cwd, "groups": len(groups), "kept": len(kept), "dropped": len(dropped)}
    return out, info


# ---- response repair --------------------------------------------------------------------------
def json_calls_in_text(text: str) -> list[dict]:
    """`{"name": ..., "arguments": {...}}` objects written as plain text."""
    calls, i = [], 0
    dec = json.JSONDecoder()
    while True:
        j = text.find('{"name"', i)
        if j < 0:
            break
        try:
            obj, end = dec.raw_decode(text, j)
        except json.JSONDecodeError:
            i = j + 1
            continue
        if isinstance(obj, dict) and "name" in obj and isinstance(obj.get("arguments", {}), dict):
            calls.append({"name": obj["name"], "arguments": obj.get("arguments", {})})
        i = end
    return calls


def reindent(text: str, delta: str, sign: int) -> str:
    out = []
    for line in text.split("\n"):
        if sign > 0:
            out.append(delta + line if line.strip() else line)
        else:
            out.append(line[len(delta):] if line.startswith(delta) else line.lstrip(" \t") if not line.strip() else line)
    return "\n".join(out)


def fix_edit(cwd: str, args: dict) -> tuple[dict, str | None]:
    """Match old_text against the file up to trailing spaces / indentation."""
    path = args.get("path", "")
    full = path if os.path.isabs(path) else os.path.join(cwd, path)
    if not os.path.isfile(full):
        return args, None
    with open(full, encoding="utf-8", errors="replace") as f:
        src = f.read()
    old, new = args.get("old_text", ""), args.get("new_text", "")
    if not old or src.count(old) == 1:
        return args, None
    flines = src.split("\n")
    olines = old.strip("\n").split("\n")
    n = len(olines)

    def find(key):
        target = [key(x) for x in olines]
        hits = [i for i in range(len(flines) - n + 1) if [key(x) for x in flines[i:i + n]] == target]
        return hits[0] if len(hits) == 1 else None

    i = find(lambda s: s.rstrip())
    how = "trailing whitespace"
    if i is None:
        i = find(lambda s: s.strip())
        how = "indentation"
    if i is None:
        return args, None
    actual = "\n".join(flines[i:i + n])
    ind_file = flines[i][: len(flines[i]) - len(flines[i].lstrip(" \t"))]
    ind_model = olines[0][: len(olines[0]) - len(olines[0].lstrip(" \t"))]
    new_fixed = new
    if how == "indentation" and ind_file != ind_model:
        if ind_file.startswith(ind_model):
            new_fixed = reindent(new, ind_file[len(ind_model):], +1)
        elif ind_model.startswith(ind_file):
            new_fixed = reindent(new, ind_model[len(ind_file):], -1)
    return {**args, "old_text": actual, "new_text": new_fixed.strip("\n") if old.strip("\n") == old else new_fixed}, how


KEEP_TESTS = re.compile(r"\b(?:don'?t|do not|never|without)\s+(?:chang|modif|edit|touch|rewrit)\w*\s+(?:the\s+|any\s+)?tests?\b",
                        re.IGNORECASE)


def is_test_file(path: str) -> bool:
    parts = os.path.normpath(path).split(os.sep)
    base = parts[-1]
    return any(p in ("tests", "test") for p in parts[:-1]) or base == "conftest.py" or \
        (base.endswith(".py") and (base.startswith("test_") or base.endswith("_test.py")))


def normalize_call(name: str, args: dict, tool_names: set[str], cwd: str, rep: dict,
                   task: str = "") -> tuple[str, dict, str | None]:
    """→ (pi tool name, pi arguments, problem or None). `rep` = the config's repair switches."""
    name = TOOL_ALIASES.get(name, name)
    if name == "python" and "bash" in tool_names:
        code = args.get("code") or args.get("command") or args.get("script") or ""
        return "bash", {"command": f"python3 - <<'PYEOF'\n{code}\nPYEOF"}, None if code else "python call without code"
    if name == "edit" and isinstance(args.get("edits"), list) and args["edits"]:   # pi's own nested format
        e = args["edits"][0] if isinstance(args["edits"][0], dict) else {}
        args = {"path": args.get("path", ""), "old_text": e.get("oldText", e.get("old_text", "")),
                "new_text": e.get("newText", e.get("new_text", ""))}
    if name in TOOLS:     # rename only for our four tools; others keep their own parameter names
        args = {(k if k in TOOLS[name][0] else ARG_ALIASES.get(k, k)): v for k, v in args.items()}
    if name not in tool_names:
        return name, args, f"unknown tool {name!r}; available: {', '.join(sorted(tool_names))}"
    if name in TOOLS:
        missing = [k for k in TOOLS[name][1] if not isinstance(args.get(k), str) or (k != "new_text" and k != "content" and not args.get(k))]
        if missing:
            return name, args, f"{name} needs {', '.join(missing)}"
        args = {k: v for k, v in args.items() if k in TOOLS[name][0]}
    for k in ("offset", "limit"):
        if k in args:
            try:
                args[k] = int(args[k])
            except (TypeError, ValueError):
                args.pop(k)
    if name == "bash" and rep["python3_rewrite"] and not HAVE_PYTHON and isinstance(args.get("command"), str):
        args["command"] = PYTHON_CMD.sub(lambda m: m.group(1) + "python3", args["command"])
    if name == "read" and isinstance(args.get("path"), str):
        full = args["path"] if os.path.isabs(args["path"]) else os.path.join(cwd, args["path"])
        if rep["read_dir_to_ls"] and os.path.isdir(full) and "bash" in tool_names:
            return "bash", {"command": f"ls -la {json.dumps(args['path'])}"}, None
    if name == "read" and "limit" not in args and rep["read_limit"]:
        args["limit"] = rep["read_limit"]
    if name in ("edit", "write") and rep.get("protect_tests") and isinstance(args.get("path"), str) \
            and is_test_file(args["path"]) and KEEP_TESTS.search(task):
        return name, args, (f"the task says not to change the tests, so {args['path']} stays as it is; "
                            "fix the package code the failing test calls")
    if name == "write" and rep["write_guard"]:
        full = args["path"] if os.path.isabs(args["path"]) else os.path.join(cwd, args["path"])
        old = read_text(full) if os.path.isfile(full) else None
        if old and len(old.strip().split("\n")) >= 4 and \
                len(args["content"].strip().split("\n")) < 0.6 * len(old.strip().split("\n")):
            return name, args, (f"write would replace all of {args['path']} and drop most of it; "
                                "change only the part you need with edit")
    if name == "edit":
        if rep.get("reject_noop_edits") and args["old_text"] == args["new_text"]:
            return name, args, "old_text and new_text are the same, so this edit changes nothing; write the fixed code in new_text"
        if rep["edit_fuzzy"]:
            args, _how = fix_edit(cwd, args)
        args = {"path": args["path"], "edits": [{"oldText": args["old_text"], "newText": args["new_text"]}]}
    return name, args, None




TOOL_START, TOOL_END = "<|tool_start|>", "<|tool_end|>"
CHANGE_VERBS = re.compile(r"\b(fix|change|rename|create|add|implement|update|refactor|remove|delete|write|make|"
                          r"replace|edit|modify|set|move|convert)\b", re.IGNORECASE)
FAILED = re.compile(r"Traceback \(most recent|Command exited with code [1-9]|\bError\b|\berror:|FAILED|"
                    r"AssertionError|Could not find|No such file|command not found|No changes made", re.IGNORECASE)


def task_state(messages: list[dict], duplicate_window: int = 4) -> dict:
    """What has happened so far in this pi session (pi-format messages)."""
    task = next((text_of(m.get("content")) for m in messages if m["role"] == "user"), "")
    results = {m.get("tool_call_id"): text_of(m.get("content")) for m in messages if m["role"] == "tool"}
    steps, last_change, last_run, edited, last_ok, last_run_ok = [], -1, -1, False, True, True
    fails_in_a_row = 0
    for m in messages:
        for c in m.get("tool_calls") or []:
            name = c["function"]["name"]
            res = results.get(c.get("id"), "")
            ok = not FAILED.search(res[:2000] + res[-2000:])
            if name == "bash" and BLOCKED in str(load_args(c["function"].get("arguments")).get("command")):
                name, ok = "blocked", False   # a call the proxy refused: nothing ran
            steps.append((name, json.dumps(load_args(c["function"].get("arguments")), sort_keys=True)))
            if name in ("edit", "write") and ok:
                edited, last_change = True, len(steps)
            if name == "bash":
                last_run, last_run_ok = len(steps), ok
            last_ok = ok
            fails_in_a_row = 0 if ok else fails_in_a_row + 1
    since_change = steps[last_change:] if last_change >= 0 else steps
    edits_done = [st for st in steps if st[0] in ("edit", "write")]
    return {"task": task, "n_results": len(results), "n_steps": len(steps), "edited": edited,
            "unverified_change": last_change > last_run,
            "run_failed": last_run >= 0 and not last_run_ok and last_change < last_run, "last_failed": bool(steps) and not last_ok,
            "wants_change": bool(CHANGE_VERBS.search(task)), "recent_calls": since_change[-duplicate_window:] if duplicate_window > 0 else [],
            "fails_in_a_row": fails_in_a_row, "edits_done": edits_done}


def should_continue(state: dict, reply: str, forcing: dict) -> str | None:
    """A reason to make the model act instead of ending its turn, or None."""
    reasons = forcing["reasons"]
    if not forcing["enabled"] or state["n_steps"] >= forcing["max_steps"] \
            or state["fails_in_a_row"] >= forcing["max_fails_in_a_row"]:
        return None
    checks = [
        ("refusal", REFUSAL.search(reply[:200]) and len(reply) < 600),
        ("question", reply.rstrip().endswith("?") and len(reply) < 400),
        ("no_change_yet", state["wants_change"] and not state["edited"]),
        ("unverified_change", state["unverified_change"]),
        ("last_failed", state["last_failed"]),
        ("run_failed", state["run_failed"]),
        ("announce", ANNOUNCE.search(reply[:300]) and len(reply) < 800),
    ]
    for key, hit in checks:
        if hit and reasons.get(key):       # a rule is off when its note is empty or missing
            return reasons[key]
    return None


# ---- server -----------------------------------------------------------------------------------
class Proxy(BaseHTTPRequestHandler):
    upstream = "http://127.0.0.1:8000"
    log_path = ""
    config_path = DEFAULT_CONFIG
    protocol_version = "HTTP/1.1"

    def log_message(self, format, *args):  # quiet; same signature as the base class
        pass

    def _upstream(self, path: str, body: dict) -> dict:
        req = urllib.request.Request(self.upstream + path, json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as r:
            return json.load(r)

    def _send_json(self, code: int, obj: dict) -> None:
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        try:
            with urllib.request.urlopen(self.upstream + self.path, timeout=30) as r:
                self._send_json(r.status, json.load(r))
        except Exception as e:  # noqa: BLE001
            self._send_json(502, {"error": str(e)})

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
        if not self.path.endswith("/chat/completions"):
            return self._send_json(404, {"error": "only /v1/chat/completions"})
        t0 = time.time()
        try:
            if req.get("tools"):
                resp, info = self.agent_turn(req)
            else:
                body = {k: v for k, v in req.items() if k not in ("stream", "stream_options", "store")}
                body["messages"] = [{**m, "content": text_of(m.get("content"))} for m in req["messages"]]
                resp, info = self._upstream("/v1/chat/completions", body), dict[str, object](passthrough=True)
        except urllib.error.HTTPError as e:
            return self._send_json(e.code, {"error": e.read().decode(errors="replace")})
        info["seconds"] = round(time.time() - t0, 2)
        if self.log_path:
            with open(self.log_path, "a") as f:
                f.write(json.dumps({"time": time.strftime("%H:%M:%S"), "info": info,
                                    "reply": resp["choices"][0]["message"]}, ensure_ascii=False) + "\n")
        if req.get("stream"):
            self.stream(resp)
        else:
            self._send_json(200, resp)

    def agent_turn(self, req: dict) -> tuple[dict, dict]:
        tool_names = {t.get("function", t)["name"] for t in req["tools"]}
        msgs = req["messages"]
        cwd, _ = parse_pi_system(text_of(msgs[0]["content"]) if msgs and msgs[0]["role"] == "system" else "")
        cfg = load_config(cwd, self.config_path)
        smp, forcing, rep = cfg["sampling"], cfg["forcing"], cfg["repairs"]
        state = task_state(req["messages"], rep["duplicate_window"])
        scale, info = 1.0, {}
        note: str | None = None
        force = forcing["enabled"] and forcing["first_step"] and state["n_results"] == 0
        if forcing.get("hard_stop_steps") and state["n_steps"] >= forcing["hard_stop_steps"]:
            # Long loops are nearly always the same few calls; end the turn without asking the model.
            msg = {"role": "assistant", "content": f"Stopping after {state['n_steps']} tool calls."}
            return ({"id": f"chatcmpl-{uuid.uuid4().hex[:12]}", "object": "chat.completion", "created": int(time.time()),
                     "model": req.get("model"), "choices": [{"index": 0, "message": msg, "finish_reason": "stop"}]},
                    {"cwd": cwd, "hard_stop": True, "config": cfg.get("name", "default")})
        best = None
        free_reply = None
        plan_text = ""
        info_log: list[dict] = []
        for attempt in range(smp["max_attempts"]):
            messages, info = build_messages(req, cfg, scale)
            if note:
                messages = messages + [{"role": "user", "content": "Note: " + note}]
            body = {"model": req.get("model"), "messages": messages, "tools": model_tools(req["tools"], cfg),
                    "max_tokens": smp["max_new_tokens"],
                    "temperature": smp["temperature"] if attempt < smp["greedy_attempts"] else smp["retry_temperature"],
                    "top_p": smp["top_p"]}
            if force:      # prefill the tool tag (after the model's own plan, if it wrote one)
                plan = plan_text if forcing["plan_prefill"] and plan_text and not REFUSAL.search(plan_text[:200]) else ""
                body["messages"] = messages + [{"role": "assistant", "content": (plan + "\n\n" if plan else "")
                                                + TOOL_START}]
                body.update(continue_final_message=True, add_generation_prompt=False)
            t_call = time.time()
            try:
                resp = self._upstream("/v1/chat/completions", body)
            except urllib.error.HTTPError as e:
                err = e.read().decode(errors="replace")
                if e.code == 400 and ("context" in err or "too long" in err or "maximum" in err):
                    scale *= 0.7
                    continue
                raise
            usage = resp.get("usage") or {}
            info.setdefault("calls", []).append([usage.get("prompt_tokens"), usage.get("completion_tokens"),
                                                 round(time.time() - t_call, 3)])
            msg = resp["choices"][0]["message"]
            content = (msg.get("content") or "").strip()
            raw_calls = [{"name": c["function"]["name"], "arguments": load_args(c["function"].get("arguments")),
                          "id": c.get("id")} for c in (msg.get("tool_calls") or [])]
            if content and rep["json_calls"] and (force or not raw_calls):
                text_calls = json_calls_in_text(content)
                if text_calls:
                    raw_calls = text_calls + raw_calls
                    content = "" if force else content[: content.find('{"name"')].strip()
            content = content.replace(TOOL_END, "").replace(TOOL_START, "").strip()
            if not raw_calls and content and rep["fence_calls"]:
                fence = FENCE.search(content)
                if fence and ANNOUNCE.search(content[: fence.start()]) and fence.group(2).strip():
                    code = fence.group(2).strip()
                    lang = (fence.group(1) or "bash").lower()
                    raw_calls = [{"name": "python" if lang in ("python", "py") else "bash",
                                  "arguments": {"code": code} if lang in ("python", "py") else {"command": code}}]
                    content = content[: fence.start()].strip()
                    info["fence_call"] = True
            calls, problem = [], None
            for c in raw_calls:
                name, args, prob = normalize_call(c["name"], c["arguments"], tool_names, info["cwd"], rep,
                                                  state["task"])
                problem = problem or prob
                if name == "edit" and "edits" not in args:   # early exits skip the conversion; pi needs its format
                    # (this reply is still sent if every retry has a problem)
                    args = {"path": args.get("path", ""), "edits": [{"oldText": str(args.get("old_text", "")),
                                                                     "newText": str(args.get("new_text", ""))}]}
                calls.append({"id": c.get("id") or f"call_{uuid.uuid4().hex[:12]}", "type": "function",
                              "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
                              "_problem": prob})
            if not problem:
                for c in calls:
                    key = (c["function"]["name"], json.dumps(load_args(c["function"]["arguments"]), sort_keys=True))
                    if key in state["recent_calls"] or (rep.get("no_repeat_edits") and key in state["edits_done"]):
                        problem = c["_problem"] = rep["duplicate_note"].format(tool=c["function"]["name"])
            if not calls and not problem:
                why = should_continue(state, content, forcing)
                if why:
                    problem, force = why, True
            elif problem:
                force = True
            msg = {"role": "assistant", "content": content or None}
            if calls:
                msg["tool_calls"] = calls
            resp["choices"][0]["message"] = msg
            resp["choices"][0]["finish_reason"] = "tool_calls" if calls else "stop"
            info.update(attempt=attempt, forced=bool(body.get("continue_final_message")), problem=problem,
                        n_calls=len(calls))
            info_log.append({"forced": info["forced"], "problem": problem,
                             "reply": (content[:120], [c["function"]["name"] for c in calls])})
            if best is None or not problem:
                best = resp
            if attempt == 0 and not calls:
                free_reply = resp
                # keep its first paragraph as the plan to continue from (not its claims of being done)
                plan_text = content.split("\n\n")[0][:400] if ANNOUNCE.search(content[:300]) else ""
            if not problem:
                break
            note = problem
        if info.get("problem") and free_reply is not None:   # couldn't get a good call: let it end the turn
            best = free_reply
            info["gave_up"] = True
        assert best is not None
        for c in best["choices"][0]["message"].get("tool_calls") or []:   # every retry failed: don't run bad calls
            prob = c.pop("_problem", None)
            if prob and rep.get("block_bad_calls", True):
                name, args = blocked_call(c["function"]["name"], load_args(c["function"]["arguments"]), prob)
                c["function"] = {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}
                info["blocked"] = info.get("blocked", 0) + 1
        info["state"] = {k: v for k, v in state.items() if k not in ("task", "recent_calls", "edits_done")}
        last_tool = next((text_of(m.get("content")) for m in reversed(req["messages"]) if m["role"] == "tool"), None)
        info["last_result"] = None if last_tool is None else last_tool[:300]
        info["attempts"] = info_log
        info["config"] = cfg.get("name", "default")
        return best, info

    def stream(self, resp: dict) -> None:
        msg = resp["choices"][0]["message"]
        base = {"id": resp.get("id", "chatcmpl-proxy"), "object": "chat.completion.chunk",
                "created": int(time.time()), "model": resp.get("model")}
        chunks = [{"role": "assistant", "content": msg.get("content") or ""}]
        for i, c in enumerate(msg.get("tool_calls") or []):
            chunks.append({"tool_calls": [{"index": i, "id": c["id"], "type": "function",
                                           "function": {"name": c["function"]["name"],
                                                        "arguments": c["function"]["arguments"]}}]})
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()

        def emit(obj):
            self.wfile.write(b"data: " + json.dumps(obj, ensure_ascii=False).encode() + b"\n\n")

        for d in chunks:
            emit({**base, "choices": [{"index": 0, "delta": d, "finish_reason": None}]})
        emit({**base, "choices": [{"index": 0, "delta": {}, "finish_reason": resp["choices"][0]["finish_reason"]}]})
        if resp.get("usage"):
            emit({**base, "choices": [], "usage": resp["usage"]})
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()
        self.close_connection = True


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--upstream", default="http://127.0.0.1:8000")
    p.add_argument("--port", type=int, default=8001)
    p.add_argument("--config", default=DEFAULT_CONFIG, help="default harness config")
    p.add_argument("--log", default=os.path.expanduser("~/.pi/proxy_log.jsonl"))
    a = p.parse_args()
    Proxy.upstream, Proxy.log_path, Proxy.config_path = a.upstream.rstrip("/"), a.log, os.path.abspath(a.config)
    load_config(os.getcwd(), Proxy.config_path)        # fail early on a broken config
    print(f"pi proxy on 127.0.0.1:{a.port} -> {Proxy.upstream}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", a.port), Proxy).serve_forever()


if __name__ == "__main__":
    main()
