"""Clone the CrossCodeEval repositories at their benchmark commits.

    python scripts/rag/fetch_cceval_repos.py --data data/cceval/data \\
        --out data/cceval/repos --langs python [--jobs 8]

The benchmark ships only prompts and pre-retrieved chunks, not the repos.
Each task names its repo as `<owner>-<name>-<sha7>`; the owner/name split
comes from `LICENSES/project_license_map.txt` ("owner/name {licenses}").
Every repo is cloned without blobs, checked out at the commit with only
the languages' source files (sparse checkout), and its `.git` is removed, leaving `<out>/<repository>/` as a plain snapshot.
Repos that are gone or whose commit can't be found are listed in
`<out>/missing.txt`; rerunning skips repos that are already there.
"""
import argparse
import json
import os
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor


def run(cmd: list[str], cwd: str | None = None) -> bool:
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0")
    r = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, timeout=1800, check=False)
    return r.returncode == 0


EXTS = {"python": ["*.py", "*.pyi"], "java": ["*.java"], "typescript": ["*.ts", "*.tsx"],
        "csharp": ["*.cs"]}


def fetch(full: str, sha: str, dest: str, patterns: list[str]) -> str | None:
    """Returns None on success, else a reason."""
    tmp = dest + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    url = f"https://github.com/{full}.git"
    if not run(["git", "clone", "-q", "--filter=blob:none", "--no-checkout", url, tmp]):
        shutil.rmtree(tmp, ignore_errors=True)
        return "clone failed"
    # Only source files: some repos carry hundreds of MB of data or weights, and a
    # blobless clone fetches every checked-out blob one batch at a time.
    run(["git", "sparse-checkout", "set", "--no-cone", *patterns], cwd=tmp)
    if not run(["git", "-c", "advice.detachedHead=false", "checkout", "-q", sha], cwd=tmp):
        shutil.rmtree(tmp, ignore_errors=True)
        return "commit not found"
    shutil.rmtree(os.path.join(tmp, ".git"))
    os.rename(tmp, dest)
    return None


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/cceval/data")
    p.add_argument("--out", default="data/cceval/repos")
    p.add_argument("--langs", default="python")
    p.add_argument("--jobs", type=int, default=8)
    a = p.parse_args()

    names = {}
    with open(os.path.join(a.data, "LICENSES", "project_license_map.txt")) as f:
        for line in f:
            full = line.split(" ", 1)[0]
            names[full.replace("/", "-")] = full
    repos = set()
    for lang in a.langs.split(","):
        with open(os.path.join(a.data, lang, "line_completion.jsonl")) as f:
            repos |= {json.loads(x)["metadata"]["repository"] for x in f}

    patterns = [x for lang in a.langs.split(",") for x in EXTS[lang]]
    os.makedirs(a.out, exist_ok=True)
    todo, missing = [], {}
    for repo in sorted(repos):
        key, sha = repo.rsplit("-", 1)
        if os.path.isdir(os.path.join(a.out, repo)):
            continue
        if key not in names:
            missing[repo] = "not in license map"
            continue
        todo.append((repo, names[key], sha))
    print(f"{len(repos)} repos, {len(todo)} to fetch", flush=True)

    def job(t):
        repo, full, sha = t
        return repo, fetch(full, sha, os.path.join(a.out, repo), patterns)

    with ThreadPoolExecutor(a.jobs) as ex:
        for i, (repo, err) in enumerate(ex.map(job, todo)):
            if err:
                missing[repo] = err
            print(f"[{i + 1}/{len(todo)}] {repo}: {err or 'ok'}", flush=True)
    with open(os.path.join(a.out, "missing.txt"), "w") as f:
        f.writelines(f"{r}\t{why}\n" for r, why in sorted(missing.items()))
    print(f"missing {len(missing)}")


if __name__ == "__main__":
    main()
