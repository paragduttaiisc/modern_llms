"""Train/test files for the LoRA adaptation tasks.

    python scripts/lora/prepare_tasks.py [--raw data/lora_raw] [--out data/LoRA]

Writes data/LoRA/<task>/{train,test}.jsonl. Every row is a chat conversation
in the project format ({"id", "messages", "ref"}; "images": base64 JPEGs for
VLM tasks). Train rows end with the assistant answer; test rows have the user
turn only, and `ref` holds what the scorer (eval_tasks.py) needs. Train rows
are shuffled once with a fixed seed, so a run on fraction f takes the first
f * N rows and the smaller fractions are subsets of the larger ones.

Tasks (raw data downloaded from the HF Hub into --raw, one folder per repo
with "/" replaced by "__"):
  - spider: xlangai/spider (train 7,000 / validation 1,034) with the SQLite
    databases from HAL-9001/spider-databases (spider_data.zip, unzipped). The
    prompt holds the database's CREATE TABLE statements (from sqlite_master)
    and the question; the answer is the gold SQL. Scored by execution.
  - medmcqa: openlifescienceai/medmcqa (train 182,822 / validation 4,183),
    4-option medical entrance-exam questions; answer = the option letter.
  - apibench: gorilla-llm/APIBench, HuggingFace + TorchHub + TensorFlow Hub
    (train 15,218 / eval 1,785): an instruction -> Gorilla's answer
    (<<<domain>>>, <<<api_call>>>, <<<api_provider>>>, explanation, code);
    the question ends with "Use an API from <hub>.".
    Scored on the API called (eval_tasks.api_key).
  - embspatial: train = EmbSpatial-SFT (25,477 MP3D questions, from
    Phineas476/EmbSpatial-Bench's embspatial_sft.json), test = EmbSpatial-Bench
    (3,640: MP3D, ScanNet, AI2-THOR). No image is in both. The SFT set's
    nearest/farthest questions list their options in the question; its
    pairwise relations have a free-text answer ("The mirror is above the
    sink."). Both are turned into the benchmark's 4-option form (the
    pairwise ones with three distractor relations, as the benchmark does) and
    answered with a letter, using eval_vlm's multiple-choice prompt.
"""
import argparse
import ast
import base64
import glob
import json
import os
import random
import sqlite3

import pandas as pd

MC_SUFFIX = "Answer with the option's letter from the given choices directly."
LETTERS = "ABCD"


def mc_text(question: str, options: list[str]) -> str:
    """eval_vlm._mc_text's format."""
    return question + "\n" + "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(options)) \
        + "\n" + MC_SUFFIX


def conv(user: str, answer: str | None = None, images: int = 0) -> list[dict]:
    content: str | list = user
    if images:
        content = [{"type": "image", "index": i} for i in range(images)] \
            + [{"type": "text", "text": user}]
    msgs = [{"role": "user", "content": content}]
    if answer is not None:
        msgs.append({"role": "assistant", "content": answer})
    return msgs


def write(path: str, rows: list[dict]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    print(f"{path}: {len(rows)} rows")


# ------------------------------------------------------------------ spider
def spider_schema(db: str) -> str:
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    sql = [r[0].strip() for r in con.execute(
        "SELECT sql FROM sqlite_master WHERE type='table' AND sql IS NOT NULL")]
    con.close()
    return "\n\n".join(s if s.endswith(";") else s + ";" for s in sql)


def spider_prompt(schema: str, question: str) -> str:
    return (f"SQLite database schema:\n\n{schema}\n\n"
            f"Write a SQLite query that answers the question: {question}\n"
            "Answer with the SQL query only.")


def spider(raw: str) -> tuple[list, list]:
    db_dir = glob.glob(f"{raw}/HAL-9001__spider-databases/spider_data/database")[0]
    schemas: dict[str, str] = {}

    def rows(split: str, train: bool) -> list[dict]:
        df = pd.read_parquet(f"{raw}/xlangai__spider/spider/{split}-00000-of-00001.parquet")
        out = []
        for i, r in enumerate(df.itertuples()):
            db = r.db_id
            if db not in schemas:
                schemas[db] = spider_schema(f"{db_dir}/{db}/{db}.sqlite")
            p = spider_prompt(schemas[db], r.question)
            out.append({"id": f"spider_{split}_{i}", "messages": conv(p, r.query if train else None),
                        "ref": {"db_id": db, "query": r.query}})
        return out
    return rows("train", True), rows("validation", False)


# ----------------------------------------------------------------- medmcqa
def medmcqa(raw: str) -> tuple[list, list]:
    def rows(split: str, train: bool) -> list[dict]:
        df = pd.read_parquet(f"{raw}/openlifescienceai__medmcqa/data/{split}-00000-of-00001.parquet")
        out = []
        for r in df.itertuples():
            opts = [r.opa, r.opb, r.opc, r.opd]
            ans = LETTERS[int(r.cop)]
            out.append({"id": f"medmcqa_{r.id}",
                        "messages": conv(mc_text(r.question, opts), ans if train else None),
                        "ref": {"answer": ans, "subject": r.subject_name}})
        return out
    return rows("train", True), rows("validation", False)


# ---------------------------------------------------------------- apibench
# Gorilla trains one model per hub; with one model for all three, the
# question has to say which hub to use (otherwise a Hugging Face question is
# often answered with a TF Hub model)
HUB_NAMES = {"huggingface": "Hugging Face", "torchhub": "PyTorch Hub",
             "tensorflow": "TensorFlow Hub"}
TORCHHUB_KEYS = ("domain", "api_call", "api_provider", "explanation", "code")


def torchhub_item(code: str) -> tuple[str, str] | None:
    """TorchHub rows are a Python-dict-like string ("{'Instruction': ...,
    'Output': {'domain': ..., 'api_call': ..., ...}}", values not reliably
    quoted): cut it at the known keys and rebuild Gorilla's HF/TF answer form."""
    head, sep, body = code.partition(", 'Output':")
    if not sep:
        return None
    instr = head.replace("{'Instruction':", "").strip()
    pos = [(body.find(f"'{k}':"), k) for k in TORCHHUB_KEYS]
    if any(p < 0 for p, _ in pos):
        return None
    pos.sort()
    vals = {}
    for j, (p, k) in enumerate(pos):
        end = pos[j + 1][0] if j + 1 < len(pos) else len(body)
        v = body[p + len(k) + 3:end].strip().rstrip("}").rstrip().rstrip(",").strip()
        if len(v) >= 2 and v[0] == v[-1] and v[0] in "'\"":
            v = v[1:-1]
        vals[k] = v.replace("\\n", "\n")
    out = (f"<<<domain>>>: {vals['domain']}, <<<api_call>>>: {vals['api_call']}, "
           f"<<<api_provider>>>: {vals['api_provider']}, <<<explanation>>>: "
           f"{vals['explanation']}, <<<code>>>: {vals['code']}")
    return instr, out


def apibench(raw: str) -> tuple[list, list]:
    def rows(split: str, train: bool) -> list[dict]:
        out = []
        for hub in ("huggingface", "torchhub", "tensorflow"):
            with open(f"{raw}/gorilla-llm__APIBench/{hub}_{split}.json") as f:
                txt = f.read()
            items = json.loads(txt) if txt.lstrip().startswith("[") else \
                [json.loads(line) for line in txt.splitlines() if line.strip()]
            for i, it in enumerate(items):
                code = it["code"]
                if code.lstrip().startswith("{'Instruction'"):  # TorchHub's format
                    parsed = torchhub_item(code)
                    if parsed is None:
                        continue
                    instr, output = parsed
                else:
                    instr, _, output = code.partition("###Output:")
                    instr = instr.replace("###Instruction:", "").strip()
                if train and "<<<api_call>>>" not in output:
                    continue  # ~250 HF/TF rows without an API call (refusals, notes)
                q = f"{instr}\nUse an API from {HUB_NAMES[hub]}."
                out.append({"id": f"apibench_{hub}_{split}_{i}",
                            "messages": conv(q, output.strip() if train else None),
                            "ref": {"hub": hub, "api_call": it["api_call"],
                                    "provider": it["provider"]}})
        return out
    return rows("train", True), rows("eval", False)


# -------------------------------------------------------------- embspatial
PHRASES = {  # relation of A to B -> ways to say it (benchmark wording)
    "left": ["is left of", "is at the left side of", "is on the left side of"],
    "right": ["is right of", "is at the right side of", "is on the right side of"],
    "above": ["is above"],
    "under": ["is below", "is under"],
}
DISTRACTORS = ["is touching", "is inside", "is blocking", "is connected to"]


def _pair(sentence: str, objs: list[dict]) -> tuple[str, str] | None:
    """(A, B) of a pairwise SFT answer ("The A is ... the B.")."""
    names = [o["name"] for o in objs]
    if len(names) != 2:
        return None
    a, b = names
    s = sentence.lower()
    if s.startswith(f"the {a.lower()} "):
        return a, b
    if s.startswith(f"the {b.lower()} "):
        return b, a
    return None


def embspatial(raw: str, rng: random.Random) -> tuple[list, list]:
    d = f"{raw}/Phineas476__EmbSpatial-Bench"
    with open(f"{d}/embspatial_sft.json") as f:
        sft = json.load(f)
    train, skipped = [], 0
    for e in sft:
        qs = e["questions"]
        qs = ast.literal_eval(qs) if isinstance(qs, str) else qs
        q = rng.choice(qs)
        objs = e["objects"]
        objs = ast.literal_eval(objs) if isinstance(objs, str) else objs
        rel = e["relation"]
        if rel in ("close", "far"):
            if "Options:" not in q:
                skipped += 1
                continue
            q, _, opts_s = q.partition("Options:")
            opts = [o.strip().rstrip(".") for o in opts_s.split(";") if o.strip()]
            if len(opts) != 4 or e["answer"].strip() not in opts:
                skipped += 1
                continue
            ans = LETTERS[opts.index(e["answer"].strip())]
            text = mc_text(q.strip(), opts)
        else:
            ab = _pair(e["answer"], objs)
            if ab is None:
                skipped += 1
                continue
            a, b = ab
            right = f"The {a} {rng.choice(PHRASES[rel])} the {b}."
            # three distractors: the opposite direction on the same axis, a
            # direction on the other axis, and a non-directional relation
            opp = {"left": "right", "right": "left", "above": "under", "under": "above"}[rel]
            other = rng.choice(["above", "under"] if rel in ("left", "right") else ["left", "right"])
            wrong = [f"The {a} {rng.choice(PHRASES[opp])} the {b}.",
                     f"The {a} {rng.choice(PHRASES[other])} the {b}.",
                     f"The {a} {rng.choice(DISTRACTORS)} the {b}."]
            opts = wrong + [right]
            rng.shuffle(opts)
            ans = LETTERS[opts.index(right)]
            text = mc_text(q, opts)
        train.append({"id": e["question_id"], "messages": conv(text, ans, images=1),
                      "images": [e["image"]], "ref": {"answer": ans, "relation": rel}})
    print(f"embspatial: skipped {skipped} of {len(sft)} SFT rows")
    with open(f"{d}/embspatial_bench.json") as f:
        bench = json.load(f)
    test = []
    for e in bench:
        opts = e["answer_options"]
        opts = ast.literal_eval(opts) if isinstance(opts, str) else opts
        ans = LETTERS[int(e["answer"])]
        test.append({"id": e["question_id"], "messages": conv(mc_text(e["question"], opts), images=1),
                     "images": [e["image"]],
                     "ref": {"answer": ans, "relation": e["relation"], "source": e["data_source"]}})
    return train, test


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--raw", default="data/lora_raw")
    p.add_argument("--out", default="data/LoRA")
    p.add_argument("--tasks", default="spider,medmcqa,apibench,embspatial")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    for task in a.tasks.split(","):
        rng = random.Random(a.seed)
        if task == "embspatial":
            train, test = embspatial(a.raw, rng)
        else:
            train, test = {"spider": spider, "medmcqa": medmcqa, "apibench": apibench}[task](a.raw)
        rng.shuffle(train)
        write(f"{a.out}/{task}/train.jsonl", train)
        write(f"{a.out}/{task}/test.jsonl", test)
    # sanity: images decode
    if "embspatial" in a.tasks:
        with open(f"{a.out}/embspatial/train.jsonl") as f:
            r = json.loads(f.readline())
        assert base64.b64decode(r["images"][0])[:2] == b"\xff\xd8"


if __name__ == "__main__":
    main()
