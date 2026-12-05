"""Evaluate a checkpoint on standard benchmarks with lm-evaluation-harness.

Loads a `Model` checkpoint (only `config.json` and `model.safetensors` are
needed) and runs lm-eval tasks through its HuggingFace wrapper, which takes
the model object directly, since our model class isn't registered with
`AutoModel`. Everything is scored by log-likelihood, so it needs only
forward passes. In eval mode `Model` uses next-token head 0, so MTP
checkpoints work too.

    python scripts/eval_harness.py --save-dir=models/<Run>/checkpoint-<step>
    python scripts/eval_harness.py --save-dir=... --tasks=mmlu_continuation \\
        --num-fewshot=0 --limit=20

Default tasks:
  - `mmlu`: 5-shot, the standard multiple-choice format. The model must put
    the most probability on the letter (A-D) of the right answer. Small
    models usually stay near chance (25%) here.
  - `mmlu_continuation`: 5-shot cloze. Scores the text of each answer as a
    continuation of the question, so it is informative for small models.
SFT (chat) checkpoints: `--apply-chat-template` renders every request in
the chat format (utils/chat.py; few-shot examples as earlier turns with
`--fewshot-as-multiturn`), generation stops at `<|im_end|>`, and `--think`
turns on reasoning mode (the `<think>` block is removed before scoring):

    HF_ALLOW_CODE_EVAL=1 python scripts/eval_harness.py --save-dir=... \
        --apply-chat-template --tasks=ifeval,gsm8k_cot_zeroshot,humaneval_instruct \
        --num-fewshot=0 --gen-kwargs=max_gen_toks=1024 --think

Results are printed as a table and saved as JSON next to the checkpoint
(`--output` to change). With `--wandb-run-name`, the group accuracies are
also logged to that WandB run (resumed if it exists, created otherwise) as
`eval/<group>_acc` at `train/global_step` = `--wandb-step`, next to the
training run's own eval metrics. The context is capped at the training block size;
longer prompts are truncated from the left.
"""
import argparse
import json
import os
import sys
import time
from typing import Any, cast

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import lm_eval
from lm_eval.models.huggingface import HFLM
from lm_eval.utils import make_table

from model import Model
from utils import get_tokenizer


def main(args: argparse.Namespace) -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # bf16: the MoE grouped_mm path requires it
    model = Model.from_pretrained(args.save_dir, dtype=torch.bfloat16)
    model = model.to(device).eval()  # pyright: ignore[reportCallIssue, reportArgumentType]
    tokenizer = get_tokenizer()
    if args.apply_chat_template:
        # Generation stops at the end of the assistant turn: lm-eval adds
        # the tokenizer's EOS to every task's stop sequences
        tokenizer.eos_token = "<|im_end|>"
    max_length = args.max_length or model.config.block_size
    print(f"Loaded {args.save_dir}: "
          f"{sum(p.numel() for p in model.parameters()) / 1e9:.2f}B params, "
          f"context {max_length}")

    # cast: pyright misreads the signatures behind lm-eval's decorators
    lm = cast(Any, HFLM)(pretrained=model, tokenizer=tokenizer, backend="causal",
              batch_size=args.batch_size, max_length=max_length,
              device=device,
              enable_thinking=args.think if args.apply_chat_template else None,
              think_end_token="</think>" if args.think else None)
    start = time.time()
    results: Any = cast(Any, lm_eval.simple_evaluate)(
        model=lm,
        tasks=args.tasks.split(","),
        num_fewshot=args.num_fewshot,
        limit=args.limit,
        random_seed=args.seed,
        numpy_random_seed=args.seed,
        torch_random_seed=args.seed,
        fewshot_random_seed=args.seed,
        apply_chat_template=args.apply_chat_template,
        fewshot_as_multiturn=args.fewshot_as_multiturn,
        system_instruction=args.system_instruction,
        gen_kwargs=args.gen_kwargs,
        confirm_run_unsafe_code=args.confirm_run_unsafe_code,
    )
    if results is None:  # non-zero ranks only; we run on one process
        return
    print(make_table(results))
    if "groups" in results:
        print(make_table(results, "groups"))
    print(f"Took {(time.time() - start) / 60:.1f} min")

    output = args.output or os.path.join(
        args.save_dir, f"lm_eval_{args.tasks.replace(',', '+')}"
        f"_{args.num_fewshot}shot{'_chat' if args.apply_chat_template else ''}"
        f"{'_think' if args.think else ''}{'_limit' if args.limit else ''}.json")
    saved = {k: results[k] for k in ("results", "groups", "group_subtasks",
                                     "n-shot", "config") if k in results}
    saved["eval_args"] = {"apply_chat_template": args.apply_chat_template,
                          "think": args.think}
    with open(output, "w") as f:
        json.dump(saved, f, indent=2, default=str)
    print("Saved", output)

    if args.wandb_run_name:
        log_metrics_to_wandb(result_metrics(saved), args.wandb_run_name,
                             args.wandb_step, args.wandb_project,
                             args.wandb_entity)


def result_metrics(results: dict) -> dict[str, float]:
    """WandB metrics of one saved result: `eval/<group or task>_<metric>`,
    with a `_chat` / `_think` suffix for chat-format runs. Also accepts the
    JSON of scripts/long_context_eval.py."""
    if "loss_by_position" in results:
        out = {f"eval/long_loss_{k}": v
               for k, v in results["loss_by_position"].items()}
        out.update({f"eval/passkey_{k}": v
                    for k, v in results["passkey"].items()})
        return out
    metrics: dict[str, float] = {}
    ea = results.get("eval_args", {})
    suffix = ("_chat" if ea.get("apply_chat_template") else "") \
        + ("_think" if ea.get("think") else "")
    # Groups (e.g. mmlu), and tasks outside any group (e.g. gsm8k, ifeval)
    in_group = {t for g in results.get("group_subtasks", {}).values()
                for t in g}
    rows = dict(results.get("groups", {}))
    rows.update({k: v for k, v in results.get("results", {}).items()
                 if k not in in_group and k not in rows})
    for name, group in rows.items():
        key = name.replace("::", "_").replace(" ", "_")
        for m, value in group.items():
            metric, _, filt = m.partition(",")
            if metric.endswith("_stderr") or not isinstance(value, float):
                continue
            filt = "" if filt in ("none", "") else f"_{filt}"
            metrics[f"eval/{key}_{metric}{filt}{suffix}"] = value
    return metrics


def log_metrics_to_wandb(metrics: dict[str, float], run_name: str,
                         step: int, project: str, entity: str) -> None:
    """Logs `metrics` to the WandB run named `run_name` at `step`.

    Resumes the existing run with that name (e.g. the training run, after
    it finished) so the numbers appear on its charts, or creates one. All
    metrics go in one row of one session: resuming a run twice in quick
    succession can reuse the same internal step, and the second row then
    overwrites the first.
    """
    import wandb

    path = f"{entity}/{project}"
    # Newest first: a run restarted after a crash gets a new run with the
    # same name, and the latest one holds the end of training
    runs = wandb.Api().runs(path, filters={"display_name": run_name},
                            order="-created_at")
    run_id = runs[0].id if len(runs) else None
    run = wandb.init(entity=entity, project=project, name=run_name,
                     id=run_id, resume="allow")
    run.define_metric("*", step_metric="train/global_step", step_sync=True)
    run.log({"train/global_step": step, **metrics})
    run.finish()
    print(f"Logged {len(metrics)} metrics to {path} run {run_name!r} "
          f"({'resumed' if run_id else 'new'}) at step {step}")


def log_results(args: argparse.Namespace) -> None:
    """--log-results: log saved result JSONs to WandB in one session (one
    row), so evals run in parallel don't overwrite each other's rows."""
    metrics: dict[str, float] = {}
    for path in args.log_results:
        with open(path) as f:
            m = result_metrics(json.load(f))
        print(f"{path}: {len(m)} metrics")
        metrics.update(m)
    for k, v in sorted(metrics.items()):
        print(f"  {k} = {v:.4f}")
    log_metrics_to_wandb(metrics, args.wandb_run_name, args.wandb_step,
                         args.wandb_project, args.wandb_entity)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--save-dir", help="Checkpoint directory")
    parser.add_argument("--log-results", nargs="+", default=None, metavar="JSON", help="Instead of evaluating: log these saved results (this script's or long_context_eval.py's JSONs) to --wandb-run-name at --wandb-step, in one row")
    parser.add_argument("--tasks", default="mmlu,mmlu_continuation", help="Comma-separated lm-eval tasks")
    parser.add_argument("--num-fewshot", type=int, default=5)
    parser.add_argument("--limit", type=float, default=None, help="Examples per task (or fraction if < 1), for quick tests")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=None, help="Context cap (default: the model's block size)")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--output", default=None, help="JSON results path (default: in --save-dir)")
    parser.add_argument("--apply-chat-template", action="store_true", help="SFT checkpoints: render requests in the chat format and stop at <|im_end|>")
    parser.add_argument("--fewshot-as-multiturn", action="store_true", help="With --apply-chat-template: few-shot examples as earlier chat turns")
    parser.add_argument("--think", action="store_true", help="With --apply-chat-template: reasoning mode; the <think> block is stripped before scoring")
    parser.add_argument("--system-instruction", default=None, help="System prompt for every request")
    parser.add_argument("--gen-kwargs", default=None, help="Generation kwargs for generative tasks, e.g. max_gen_toks=1024")
    parser.add_argument("--confirm-run-unsafe-code", action="store_true", help="Allow tasks that execute model-written code (humaneval, mbpp); also set HF_ALLOW_CODE_EVAL=1")
    parser.add_argument("--wandb-run-name", default=None, help="Also log group accuracies to this WandB run (resumed if it exists)")
    parser.add_argument("--wandb-step", type=int, default=0, help="train/global_step to log them at (e.g. the checkpoint's step)")
    parser.add_argument("--wandb-project", default="improved-transformer")
    parser.add_argument("--wandb-entity", default="statsml-csa-iisc")
    cli = parser.parse_args()
    if cli.log_results:
        if not cli.wandb_run_name:
            parser.error("--log-results needs --wandb-run-name")
        log_results(cli)
    elif not cli.save_dir:
        parser.error("--save-dir is required")
    else:
        main(cli)
