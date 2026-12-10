"""Cross-file context for Python code completion from a repo's import graph.

`PyRepo(root)` parses every `.py` file of a repository snapshot with `ast`:
its top-level definitions (classes, functions, assignments) and its imports.
`PyRepo.retrieve(path, prefix)` then answers "what from other files does
the code being written at the end of `prefix` probably need?":

1. Parse the prefix's import statements (the prefix ends mid-line, so the
   imports are parsed one statement at a time, not the whole file).
2. Resolve each import through the repo: absolute imports by dotted-suffix
   match against the repo's files (so `src/` layouts and script-directory
   imports both work), relative imports from the file's package, and names
   re-exported by `__init__.py` files (followed up to 3 hops). Star imports
   bring in the module's public names.
3. Find which imported names the prefix uses and how recently: direct uses
   (`Name(...)`, `mod.func`), and variables bound to an imported class
   (`x = Cls(...)`, `x: Cls`, `self.x = Cls(...)`, `def f(x: Cls)`), whose
   attribute uses count for the class.
4. Turn each used definition into a compact unit: a class becomes a
   skeleton (header, docstring line, class attributes, `__init__` body,
   other method signatures, base classes from the repo appended); a
   function is its source if short, else its signature and docstring line.
   Units are ordered by the line of their last use (most recent first), so
   a consumer that truncates the context keeps the most relevant ones.

`bm25_chunks` is a lexical baseline in the CrossCodeEval style (10-line
windows, stride 5, query = the prefix's last 10 lines), used on its own and
to fill what the graph leaves of the budget.
"""
from __future__ import annotations

import ast
import math
import os
import re
import warnings
from collections import Counter
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, field

SKIP_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv", "site-packages", "build", "dist"}
MAX_FILE_BYTES = 1_000_000
IDENT = re.compile(r"[A-Za-z_]\w*")
IMPORT_START = re.compile(r"^\s*(from\s+[\w.]+\s+import\b|import\s+\w)")


@dataclass
class Module:
    path: str                                   # repo-relative
    source: str
    lines: list[str]
    tree: ast.Module | None
    defs: dict[str, ast.stmt] = field(default_factory=dict)       # top-level name -> node
    imports: dict[str, tuple] = field(default_factory=dict)      # local name -> import spec
    star: list[tuple] = field(default_factory=list)              # star-import specs


@dataclass
class Unit:
    key: tuple                                  # (path, name) for de-duplication
    path: str
    text: str
    last_use: int                               # line index of the last use in the prefix (-1 = unused)
    uses: int


def _import_specs(node: ast.AST) -> list[tuple[str, tuple]]:
    """(local name, spec) pairs. Specs: ("mod", dotted, level) binds a module;
    ("name", dotted, level, name) binds a name from a module; ("star", dotted, level)."""
    out = []
    if isinstance(node, ast.Import):
        for a in node.names:
            if a.asname:
                out.append((a.asname, ("mod", a.name, 0)))
            else:   # `import a.b` binds `a`; record the full chain under its dotted name
                out.append((a.name, ("mod", a.name, 0)))
    elif isinstance(node, ast.ImportFrom):
        for a in node.names:
            if a.name == "*":
                out.append(("*", ("star", node.module or "", node.level)))
            else:
                out.append((a.asname or a.name, ("name", node.module or "", node.level, a.name)))
    return out


def parse_prefix_imports(prefix: str) -> list[tuple[str, tuple]]:
    """Import statements of a (possibly truncated) file prefix, parsed one by one."""
    lines = prefix.split("\n")[:-1]     # the last line is the one being completed
    out, i = [], 0
    while i < len(lines):
        if IMPORT_START.match(lines[i]):
            stmt, j = lines[i], i
            while (stmt.count("(") > stmt.count(")") or stmt.rstrip().endswith("\\")) and j + 1 < len(lines):
                j += 1
                stmt += "\n" + lines[j]
            try:
                for node in ast.parse(stmt.strip()).body:
                    out += _import_specs(node)
            except SyntaxError:
                pass
            i = j + 1
        else:
            i += 1
    return out


def _first_doc_line(node: ast.AST) -> str | None:
    doc = ast.get_docstring(node) if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) else None
    if doc:
        line = doc.strip().split("\n")[0].strip()
        return line[:160]
    return None


class PyRepo:
    def __init__(self, root: str, exclude: AbstractSet[str] = frozenset()):
        self.root = root
        self.modules: dict[str, Module] = {}
        self.by_suffix: dict[str, list[str]] = {}
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS and not d.startswith("."))
            for fn in sorted(filenames):
                if not fn.endswith(".py"):
                    continue
                full = os.path.join(dirpath, fn)
                rel = os.path.relpath(full, root)
                if rel in exclude or not os.path.isfile(full) or os.path.getsize(full) > MAX_FILE_BYTES:
                    continue
                try:
                    with open(full, encoding="utf-8", errors="replace") as f:
                        src = f.read()
                except OSError:
                    continue
                self._add(rel, src)

    # ---- indexing ---------------------------------------------------------------------------
    def _add(self, rel: str, src: str) -> None:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")      # invalid escapes etc. in repo code
                tree = ast.parse(src)
        except (SyntaxError, ValueError):
            tree = None
        m = Module(rel, src, src.split("\n"), tree)
        if tree is not None:
            for node in tree.body:
                if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                    m.defs[node.name] = node
                elif isinstance(node, (ast.Assign, ast.AnnAssign)):
                    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                    for t in targets:
                        if isinstance(t, ast.Name):
                            m.defs[t.id] = node
                elif isinstance(node, (ast.Import, ast.ImportFrom)):
                    for local, spec in _import_specs(node):
                        if spec[0] == "star":
                            m.star.append(spec)
                        else:
                            m.imports[local] = spec
        self.modules[rel] = m
        parts = rel[:-3].split(os.sep)
        if parts[-1] == "__init__":
            parts = parts[:-1]
        for k in range(len(parts)):
            self.by_suffix.setdefault(".".join(parts[k:]), []).append(rel)

    # ---- resolution -------------------------------------------------------------------------
    def find_module(self, dotted: str, level: int, from_path: str) -> str | None:
        if level:
            base = os.path.dirname(from_path).split(os.sep) if os.path.dirname(from_path) else []
            if level > 1:
                base = base[: len(base) - (level - 1)] if level - 1 <= len(base) else []
            parts = base + (dotted.split(".") if dotted else [])
            stem = os.path.join(*parts) if parts else ""
            for cand in (stem + ".py", os.path.join(stem, "__init__.py")):
                cand = os.path.normpath(cand)
                if cand in self.modules:
                    return cand
            return None
        cands = self.by_suffix.get(dotted)
        if not cands:
            return None
        here = os.path.dirname(from_path).split(os.sep)

        def closeness(c: str) -> tuple[int, int]:
            d = os.path.dirname(c).split(os.sep)
            common = 0
            for x, y in zip(here, d):
                if x != y:
                    break
                common += 1
            return (-common, len(c))
        return min(cands, key=closeness)

    def resolve(self, spec: tuple, from_path: str, depth: int = 0) -> tuple[str, ...] | None:
        """-> ("def", path, name) | ("mod", path) | None."""
        if depth > 3:
            return None
        if spec[0] == "mod":
            p = self.find_module(spec[1], spec[2], from_path)
            return ("mod", p) if p else None
        _, dotted, level, name = spec
        p = self.find_module(dotted, level, from_path)
        if p is None:
            return None
        return self.resolve_name(p, name, depth)

    def resolve_name(self, path: str, name: str, depth: int = 0) -> tuple[str, ...] | None:
        m = self.modules[path]
        if name in m.defs:
            return ("def", path, name)
        if name in m.imports:
            return self.resolve(m.imports[name], path, depth + 1)
        if path.endswith("__init__.py"):   # a submodule of the package
            sub = self.find_module(name, 1, path)
            if sub:
                return ("mod", sub)
        for spec in m.star:
            r = self.resolve(("name", spec[1], spec[2], name), path, depth + 1)
            if r:
                return r
        return None

    # ---- rendering --------------------------------------------------------------------------
    def _seg(self, m: Module, a: int, b: int) -> str:
        """Lines a..b (1-based, inclusive)."""
        return "\n".join(m.lines[a - 1:b])

    def _signature(self, m: Module, fn: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
        start = fn.decorator_list[0].lineno if fn.decorator_list else fn.lineno
        end = fn.body[0].lineno - 1
        if isinstance(fn.body[0], ast.Expr) and isinstance(getattr(fn.body[0], "value", None), ast.Constant):
            end = fn.body[0].lineno - 1
        sig = self._seg(m, start, max(end, fn.lineno)).rstrip()
        if not sig.endswith(":"):     # one-line def with body on the same line
            sig = self._seg(m, start, fn.lineno)
        return sig

    def render_function(self, m: Module, fn, max_lines: int = 12) -> str:
        n = (fn.end_lineno or fn.lineno) - fn.lineno + 1
        start = fn.decorator_list[0].lineno if fn.decorator_list else fn.lineno
        if n <= max_lines:
            return self._seg(m, start, fn.end_lineno or fn.lineno)
        sig = self._signature(m, fn)
        indent = " " * (fn.col_offset + 4)
        doc = _first_doc_line(fn)
        return sig + (f'\n{indent}"""{doc}"""' if doc else "") + f"\n{indent}..."

    def render_class(self, m: Module, cls: ast.ClassDef, focus: AbstractSet[str] = frozenset(),
                     init_lines: int = 15) -> str:
        start = cls.decorator_list[0].lineno if cls.decorator_list else cls.lineno
        out = [self._seg(m, start, cls.lineno).rstrip()]
        indent = " " * (cls.col_offset + 4)
        doc = _first_doc_line(cls)
        if doc:
            out.append(f'{indent}"""{doc}"""')
        for node in cls.body:
            if isinstance(node, (ast.Assign, ast.AnnAssign)):
                out.append(self._seg(m, node.lineno, min(node.end_lineno or node.lineno, node.lineno + 2)))
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if node.name == "__init__":
                    sig = self._signature(m, node)
                    body = [s for s in node.body if isinstance(s, (ast.Assign, ast.AnnAssign, ast.AugAssign))
                            and "self." in self._seg(m, s.lineno, s.lineno)]
                    lines = [self._seg(m, s.lineno, s.lineno) for s in body][:init_lines]
                    out.append(sig + ("\n" + "\n".join(lines) if lines else "") + f"\n{indent}    ...")
                elif node.name in focus:
                    out.append(self.render_function(m, node))
                elif not node.name.startswith("__") or node.name in ("__call__", "__getitem__"):
                    out.append(self._signature(m, node) + " ...")
            elif isinstance(node, ast.ClassDef):
                out.append(self._seg(m, node.lineno, node.lineno).rstrip() + " ...")
        return "\n".join(out)

    def render_def(self, path: str, name: str, focus: AbstractSet[str] = frozenset()) -> str:
        m = self.modules[path]
        node = m.defs[name]
        if isinstance(node, ast.ClassDef):
            return self.render_class(m, node, focus)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return self.render_function(m, node)
        return self._seg(m, node.lineno, min(node.end_lineno or node.lineno, node.lineno + 5))

    def class_bases(self, path: str, name: str) -> list[tuple[str, str]]:
        node = self.modules[path].defs.get(name)
        out = []
        if isinstance(node, ast.ClassDef):
            for b in node.bases:
                if isinstance(b, ast.Name):
                    r = self.resolve_name(path, b.id)
                    if r and r[0] == "def":
                        out.append((r[1], r[2]))
        return out

    # ---- retrieval --------------------------------------------------------------------------
    def retrieve(self, path: str, prefix: str, max_units: int = 12,
                 exclude: set[str] | None = None) -> list[Unit]:
        """Units for the code at the end of `prefix` (the file `path`), skipping `exclude`
        (default: `path` itself)."""
        exclude = {path} if exclude is None else exclude
        lines = prefix.split("\n")
        # local name -> resolution
        bound: dict[str, tuple[str, ...]] = {}
        star_mods: list[str] = []
        for local, spec in parse_prefix_imports(prefix):
            if spec[0] == "star":
                p = self.find_module(spec[1], spec[2], path)
                if p:
                    star_mods.append(p)
                continue
            r = self.resolve(spec, path)
            if r:
                bound[local] = r
        for p in star_mods:
            for name in self.modules[p].defs:
                if not name.startswith("_") and name not in bound:
                    bound[name] = ("def", p, name)
        if not bound:
            return []

        # Variables bound to imported classes: x = Cls(...), x: Cls, self.x = Cls(...)
        class_names = {k for k, r in bound.items() if r[0] == "def"
                       and isinstance(self.modules[r[1]].defs.get(r[2]), ast.ClassDef)}
        var_type: dict[str, str] = {}
        if class_names:
            alt = "|".join(sorted(map(re.escape, class_names), key=len, reverse=True))
            pat = re.compile(r"((?:self\.)?[A-Za-z_]\w*)\s*(?::\s*(?:Optional\[|list\[|List\[)?(" + alt +
                             r")\b|=\s*(" + alt + r")(?:\.\w+)?\s*\()")
            for line in lines:
                for mt in pat.finditer(line):
                    var_type[mt.group(1)] = mt.group(2) or mt.group(3)

        # Uses: last line index and count per (target key), plus attributes used per class.
        last: dict[tuple, int] = {}
        count: Counter = Counter()
        focus: dict[tuple, set[str]] = {}
        chain = re.compile(r"(?:self\.)?[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*")
        import_lines = {i for i, line in enumerate(lines) if IMPORT_START.match(line)}

        def hit(key, i, attr=None):
            last[key] = max(last.get(key, -1), i)
            count[key] += 1
            if attr:
                focus.setdefault(key, set()).add(attr)

        for i, line in enumerate(lines):
            if i in import_lines:
                continue
            code = line.split("#", 1)[0]
            for mt in chain.finditer(code):
                parts = mt.group(0).split(".")
                head = parts[0]
                if head == "self" and len(parts) > 1:
                    v = "self." + parts[1]
                    if v in var_type:
                        r = bound[var_type[v]]
                        hit((r[1], r[2]), i, parts[2] if len(parts) > 2 else None)
                    continue
                if head in var_type:
                    r = bound[var_type[head]]
                    hit((r[1], r[2]), i, parts[1] if len(parts) > 1 else None)
                    continue
                r = bound.get(head)
                if r is None:
                    # `import a.b` is bound under "a.b"
                    for k in range(len(parts), 1, -1):
                        r = bound.get(".".join(parts[:k]))
                        if r:
                            parts = [".".join(parts[:k])] + parts[k:]
                            break
                    if r is None:
                        continue
                if r[0] == "def":
                    hit((r[1], r[2]), i, parts[1] if len(parts) > 1 else None)
                elif len(parts) > 1:     # module.attr
                    rr = self.resolve_name(r[1], parts[1])
                    if rr and rr[0] == "def":
                        hit((rr[1], rr[2]), i, parts[2] if len(parts) > 2 else None)
                    elif rr and rr[0] == "mod" and len(parts) > 2:
                        r3 = self.resolve_name(rr[1], parts[2])
                        if r3 and r3[0] == "def":
                            hit((r3[1], r3[2]), i)

        # Imported but unused definitions still count, after every used one.
        for local, r in bound.items():
            if r[0] == "def" and (r[1], r[2]) not in last:
                last[(r[1], r[2])] = -1

        keys = sorted(last, key=lambda k: (-last[k], -count[k]))[:max_units]
        units: list[Unit] = []
        seen = set()
        for key in keys:
            if key[0] in exclude or key in seen:
                continue
            seen.add(key)
            units.append(Unit(key, key[0], self.render_def(key[0], key[1], focus.get(key, set())),
                              last[key], count[key]))
            for b in self.class_bases(*key):      # inherited members, right after the class
                if b not in seen and b[0] not in exclude:
                    seen.add(b)
                    units.append(Unit(b, b[0], self.render_def(*b), last[key], 0))
        return units


# ---- BM25 baseline ------------------------------------------------------------------------------
def _toks(text: str) -> list[str]:
    return IDENT.findall(text)


class BM25Chunks:
    """CrossCodeEval-style windows over every source file of a repo (one language)."""

    def __init__(self, root: str, ext: str = ".py", window: int = 10, stride: int = 5,
                 exclude: AbstractSet[str] = frozenset()):
        self.chunks: list[tuple[str, int, str]] = []
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS and not d.startswith("."))
            for fn in sorted(filenames):
                if not fn.endswith(ext):
                    continue
                full = os.path.join(dirpath, fn)
                rel = os.path.relpath(full, root)
                if rel in exclude or not os.path.isfile(full) or os.path.getsize(full) > MAX_FILE_BYTES:
                    continue
                with open(full, encoding="utf-8", errors="replace") as f:
                    lines = f.read().split("\n")
                for s in range(0, max(1, len(lines) - window + stride), stride):
                    text = "\n".join(lines[s:s + window])
                    if text.strip():
                        self.chunks.append((rel, s, text))
        self.tf = [Counter(_toks(c[2])) for c in self.chunks]
        self.len = [sum(t.values()) for t in self.tf]
        self.avg = sum(self.len) / max(1, len(self.len))
        df: Counter = Counter()
        for t in self.tf:
            df.update(t.keys())
        n = len(self.chunks)
        self.idf = {w: math.log(1 + (n - d + 0.5) / (d + 0.5)) for w, d in df.items()}

    def search(self, query: str, k: int = 10, files: set[str] | None = None,
               exclude: AbstractSet[str] = frozenset(), k1: float = 1.5, b: float = 0.75) -> list[tuple[float, str, int, str]]:
        q = Counter(_toks(query))
        scored = []
        for i, tf in enumerate(self.tf):
            if (files is not None and self.chunks[i][0] not in files) or self.chunks[i][0] in exclude:
                continue
            s = 0.0
            for w in q:
                f = tf.get(w)
                if f:
                    s += self.idf[w] * f * (k1 + 1) / (f + k1 * (1 - b + b * self.len[i] / self.avg))
            if s > 0:
                scored.append((s, *self.chunks[i]))
        scored.sort(key=lambda x: -x[0])
        return scored[:k]


def format_context(fragments: list[tuple[str, str]], comment: str = "#") -> str:
    """CrossCodeEval's layout: every fragment as comment lines under its file path."""
    out = [f"{comment} Here are some relevant code fragments from other files of the repo:\n"]
    for path, text in fragments:
        out.append(f"{comment} the below code fragment can be found in:\n{comment} {path}")
        out += [f"{comment} {line}" if line else comment for line in text.rstrip("\n").split("\n")]
        out.append("")
    return "\n".join(out) + "\n"
