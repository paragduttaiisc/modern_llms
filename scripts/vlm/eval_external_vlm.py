"""Our VLM benchmark suite (eval_vlm.py's loaders and scorers) on a Hugging
Face VLM, e.g. Qwen3-VL-2B-Instruct, with vLLM. Runs in the vLLM env.

    python scripts/vlm/eval_external_vlm.py --model models/ext/Qwen3-VL-2B-Instruct \\
        --output results.json [--tasks mmbench,pope] [--limit N]

Each example's images (as data URLs, at the model's own resolution) and text
go through `LLM.chat` with the model's chat template, greedy, eval_vlm's
token limit per task. The output JSON has eval_vlm's layout (`vlm_metrics`,
`counts`), so the numbers sit next to eval_vlm.py's for our models.

Box and point tasks ask in the model's native output form instead of our
tags: the question plus "Report the bbox_2d / point_2d coordinates in JSON
format." Qwen3-VL answers with coordinates on a 0-1000 grid, which is ours,
so `to_tags` rewrites its JSON as <box ...> / <points ...> before eval_vlm's
scorer runs. Multiple choice gets up to 1,024 tokens, and an answer that
doesn't start with a letter is scored by `final_letter` (Qwen3-VL often
reasons before answering despite the instruction). The held-out sets made from our own training sources
(robovqa_val, sharerobot_planning_val, erqa_val, robot_tools_val) are left
out: they score text overlap with, or tool calls in, our answer format.
"""
import argparse
import base64
import json
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "scripts", "rl"))

SKIP = {"robovqa_val", "sharerobot_planning_val", "erqa_val", "robot_tools_val"}
NATIVE = {"box": " Report the bbox_2d coordinates in JSON format.",
          "points": " Report the point_2d coordinates in JSON format."}
NUM = r"-?\d+(?:\.\d+)?"


def to_tags(kind: str, pred: str) -> str:
    """Qwen-style JSON boxes / points (0-1000 grid) -> our tags."""
    if kind == "box":
        m = re.search(rf"bbox_2d\"?\s*:\s*\[\s*({NUM})\s*,\s*({NUM})\s*,\s*({NUM})\s*,\s*({NUM})", pred)
        if not m:
            m = re.search(rf"\[\s*({NUM})\s*,\s*({NUM})\s*,\s*({NUM})\s*,\s*({NUM})\s*\]", pred)
        if not m:
            return pred
        x1, y1, x2, y2 = (round(float(v)) for v in m.groups())
        return f'<box x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}"></box>'
    pts = re.findall(rf"point_2d\"?\s*:\s*\[\s*({NUM})\s*,\s*({NUM})\s*\]", pred)
    if not pts:
        pts = re.findall(rf"\[\s*({NUM})\s*,\s*({NUM})\s*\]", pred)
    if not pts:
        return pred
    attrs = " ".join(f'x{i + 1}="{round(float(x))}" y{i + 1}="{round(float(y))}"'
                     for i, (x, y) in enumerate(pts))
    return f"<points {attrs}></points>"


def final_letter(pred: str, n_options: int) -> str:
    """A multiple-choice answer that reasons first: the stated final answer
    ("answer is (C)", "**C**"), else the last standalone option letter."""
    valid = "ABCDEFGHIJ"[:max(n_options, 1)]
    m = re.findall(rf"answer\s*(?:is|:)?\s*\**\s*\(?([{valid}])\b", pred, re.IGNORECASE)
    if m:
        return m[-1].upper()
    m = re.findall(rf"\*\*\(?([{valid}])\)?[.:*]", pred)
    if m:
        return m[-1]
    m = re.findall(rf"\b([{valid}])\b", pred)
    return m[-1] if m else pred


def data_url(b: bytes) -> str:
    mime = "image/png" if b[:8] == b"\x89PNG\r\n\x1a\n" else "image/jpeg"
    return f"data:{mime};base64," + base64.b64encode(b).decode()


def user_text(ex: dict) -> str:
    """The question: `text`, or the text parts of the stored user turn (the
    held-out sets keep the training-format message instead)."""
    if "text" in ex:
        return ex["text"]
    c = ex["messages"][0]["content"]
    if isinstance(c, str):
        return re.sub(r"<\|vision_start\|>.*?<\|vision_end\|>\n?", "", c, flags=re.DOTALL)
    return "".join(q["text"] for q in c if q["type"] == "text")


def messages(ex: dict) -> list[dict]:
    text = user_text(ex) + NATIVE.get(ex["kind"], "")
    content = [{"type": "image_url", "image_url": {"url": data_url(b)}} for b in ex["images"]]
    return [{"role": "user", "content": [*content, {"type": "text", "text": text}]}]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--tasks", default=None, help="default: every eval_vlm task but SKIP")
    p.add_argument("--bench-dir", default=None)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--max-model-len", type=int, default=16384)
    p.add_argument("--max-pixels", type=int, default=1280 * 1280)
    p.add_argument("--gpu-mem", type=float, default=0.85)
    a = p.parse_args()

    import vlm_rollout  # registers `vlm`/`utils` without their trainer imports
    vlm_rollout._namespaces()
    import eval_vlm as ev
    from vllm import LLM, SamplingParams

    bench = a.bench_dir or os.path.join(ROOT, ev.BENCH)
    tasks = a.tasks.split(",") if a.tasks else [t for t in ev.TASKS if t not in SKIP]
    llm = LLM(model=a.model, dtype="bfloat16", max_model_len=a.max_model_len,
              gpu_memory_utilization=a.gpu_mem, seed=0, limit_mm_per_prompt={"image": 16},
              mm_processor_kwargs={"max_pixels": a.max_pixels})
    # Saved after every task; a rerun skips the tasks already in --output
    metrics: dict[str, float] = {}
    counts: dict[str, int] = {}
    preds_path = a.output.replace(".json", "") + ".preds.jsonl"
    if os.path.exists(a.output):
        with open(a.output) as f:
            prev = json.load(f)
        metrics, counts = prev["vlm_metrics"], prev["counts"]
    os.makedirs(os.path.dirname(os.path.abspath(a.output)), exist_ok=True)
    for task in tasks:
        if task in counts:
            continue
        loader, max_new = ev.TASKS[task]
        exs = [ex for _, ex in zip(range(a.limit or 10**9), loader(bench), strict=False)]
        if not exs:
            print(f"{task}: no examples", flush=True)
            continue
        # JSON coordinates need more tokens than our tags; multiple choice:
        # room to reason (Qwen often does despite the instruction)
        kind = exs[0]["kind"]
        limit = max(max_new, 256) if kind in NATIVE else max(max_new, 1024) if kind == "mc" \
            else max_new
        sp = SamplingParams(temperature=0.0, max_tokens=limit)
        t0 = time.time()
        outs = llm.chat([messages(ex) for ex in exs], sp, use_tqdm=False,
                        chat_template_kwargs={"enable_thinking": False})
        recs = []
        for ex, o in zip(exs, outs, strict=True):
            raw = o.outputs[0].text.strip()
            pred = to_tags(ex["kind"], raw) if ex["kind"] in NATIVE else raw
            if ex["kind"] == "mc" and not re.match(r"^\(?[A-Z](?:[\).:\s]|$)", raw):
                pred = final_letter(raw, len(ex.get("options", [])))
            r = {"task": task, "id": ex["id"], "group": ex.get("group", ""),
                 "subset": ex.get("subset", ""), "pred": raw, **ev.score(ex, pred)}
            recs.append(r)
        m = ev.aggregate(task, recs)
        metrics.update(m)
        counts[task] = len(recs)
        with open(preds_path, "a") as f:
            f.writelines(json.dumps(r) + "\n" for r in recs)
        with open(a.output, "w") as f:
            json.dump({"vlm_metrics": metrics, "counts": counts, "ckpt": a.model}, f, indent=1)
        main_k = next((k for k in m if k.startswith(task)), None)
        print(f"{task}: n={len(recs)} {main_k}={m.get(main_k)} ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
