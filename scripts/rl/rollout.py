"""vLLM rollout server for GRPO (`grpo.py`): one per GPU, run in the vLLM env.

    CUDA_VISIBLE_DEVICES=6 python scripts/rl/rollout.py --model models/s3v3_vllm \\
        --port 29600 --server 0/2

`grpo.py` starts these itself. The server listens on 127.0.0.1:<port>
(multiprocessing.connection, pickled plain Python objects) and handles:

  ("rollout", {"n_prompts", "group_size", "temperature", "top_p", "max_tokens"})
      draws n_prompts training prompts from the task mix, samples group_size
      answers to each and grades them. Returns a list of groups:
      {"task", "id", "prompt_ids", "responses": [{"ids", "logprobs", "reward",
      "truncated", "format"}]}. `logprobs` are vLLM's processed log-probs of
      the sampled tokens (after temperature), i.e. log softmax(z / T).
  ("eval", {"max_tokens"})
      greedy answers on this server's share of the eval sets (GSM8K test,
      MATH-500, MBPP test); returns {task: {"n", "correct", "format", "len",
      "truncated"}} sums.
  ("reload", path)
      loads new weights in place from <path>/model.safetensors (training
      parameter names) and clears the prefix cache.
  ("stop", None)

Rewards: 1 if right, else 0. Math must be in \\boxed{} (no last-number
fallback, unlike passk.py's grading) and graded with math-verify against the
reference; MBPP code (last ```python block) must pass the task's asserts.
A truncated answer gets 0. Prompts are no-think chat prompts (`utils/chat.py`).

Training data: GSM8K train (7,473), MATH train (7,500; disjoint from
MATH-500, which is drawn from MATH test) and MBPP train + validation + prompt
(474), drawn by --mix weights; each task is reshuffled every epoch.

Top-level imports stay stdlib-only: the grading pool's spawned processes
import this module.
"""
import argparse
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "utils"))

from passk import (  # noqa: E402
    MATH_INSTR,
    extract_boxed,
    extract_code,
    grade_math,
    run_tests,
)

MBPP_TMPL = ("{text}\nYour code should pass this test:\n{test0}\n\n"
             "Write the Python function in a ```python code block.")


def load_train_tasks() -> dict[str, list[dict]]:
    from datasets import concatenate_datasets, load_dataset
    gsm = load_dataset("openai/gsm8k", "main", split="train")
    math = load_dataset("DigitalLearningGmbH/MATH-lighteval", split="train")
    mbpp = concatenate_datasets([
        load_dataset("google-research-datasets/mbpp", "full", split=s)
        for s in ("train", "validation", "prompt")])
    tasks = {
        "gsm8k": [{"id": f"gsm8k_train/{i}", "prompt": r["question"] + MATH_INSTR,
                   "answer": r["answer"].split("####")[-1].strip().replace(",", "")}
                  for i, r in enumerate(gsm)],
        "math": [],
        "mbpp": [{"id": f"mbpp/{r['task_id']}",
                  "prompt": MBPP_TMPL.format(text=r["text"], test0=r["test_list"][0]),
                  "tests": r["test_list"], "setup": r["test_setup_code"]} for r in mbpp],
    }
    for i, r in enumerate(math):
        ans = extract_boxed(r["solution"])
        if ans is not None:
            tasks["math"].append({"id": f"math_train/{i}", "prompt": r["problem"] + MATH_INSTR,
                                  "answer": ans, "level": r["level"]})
    return tasks


def load_eval_tasks() -> dict[str, list[dict]]:
    from passk import load_tasks
    return load_tasks()


def score(job: tuple[str, dict, str, bool]) -> tuple[float, bool]:
    """(reward, in the expected format) for one answer. Runs in a pool process."""
    task, item, text, truncated = job
    if task == "mbpp":
        code, fmt = extract_code(text)
        ok = (not truncated) and fmt and run_tests(code, item["setup"], item["tests"])
        return float(ok), fmt
    ok, boxed = grade_math(text, item["answer"])
    return float(ok and boxed and not truncated), boxed


class Sampler:
    """Draws prompts from the task mix; each task is reshuffled per epoch."""

    def __init__(self, tasks: dict[str, list[dict]], mix: dict[str, float], seed: int):
        self.tasks, self.mix = tasks, mix
        self.rng = random.Random(seed)
        self.order: dict[str, list[int]] = {}
        self.pos: dict[str, int] = {}

    def _next(self, task: str) -> dict:
        if self.pos.get(task, len(self.tasks[task])) >= len(self.tasks[task]):
            self.order[task] = list(range(len(self.tasks[task])))
            self.rng.shuffle(self.order[task])
            self.pos[task] = 0
        i = self.order[task][self.pos[task]]
        self.pos[task] += 1
        return self.tasks[task][i]

    def draw(self, n: int) -> list[tuple[str, dict]]:
        names = list(self.mix)
        picks = self.rng.choices(names, weights=[self.mix[t] for t in names], k=n)
        return [(t, self._next(t)) for t in picks]


class Server:
    def __init__(self, a):
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor

        # Spawned before vLLM touches CUDA; spawn, not fork, so the workers
        # don't inherit vLLM's threads.
        self.pool = ProcessPoolExecutor(a.grade_procs, mp_context=mp.get_context("spawn"))
        from chat import render_text
        from transformers import AutoTokenizer
        from vllm import LLM

        self.render = render_text
        self.idx, self.nserv = map(int, a.server.split("/"))
        self.tok = AutoTokenizer.from_pretrained(a.model)
        self.stop = [self.tok.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>")]
        self.llm = LLM(model=a.model, dtype="bfloat16", max_model_len=a.max_model_len,
                       gpu_memory_utilization=a.gpu_mem, seed=a.seed + self.idx,
                       logprobs_mode="processed_logprobs")
        mix = {k: float(v) for k, v in (kv.split("=") for kv in a.mix.split(","))}
        self.sampler = Sampler(load_train_tasks(), mix, a.seed * 1000 + self.idx)
        self.eval_tasks = {t: items[self.idx::self.nserv]
                           for t, items in load_eval_tasks().items()}

    def prompt_ids(self, prompt: str) -> list[int]:
        text = self.render([{"role": "user", "content": prompt}],
                           enable_thinking=False, add_generation_prompt=True)[0]
        return self.tok(text, add_special_tokens=False).input_ids

    def rollout(self, cfg: dict) -> list[dict]:
        from vllm import SamplingParams
        draws = self.sampler.draw(cfg["n_prompts"])
        pids = [self.prompt_ids(item["prompt"]) for _, item in draws]
        sp = SamplingParams(n=cfg["group_size"], temperature=cfg["temperature"],
                            top_p=cfg["top_p"], max_tokens=cfg["max_tokens"],
                            stop_token_ids=self.stop, skip_special_tokens=False, logprobs=0)
        outs = self.llm.generate([{"prompt_token_ids": p} for p in pids], sp, use_tqdm=False)
        groups, jobs = [], []
        for (task, item), p, out in zip(draws, pids, outs, strict=True):
            resp = []
            for o in out.outputs:
                ids = list(o.token_ids)
                lps = [d[t].logprob for d, t in zip(o.logprobs, ids, strict=True)]
                trunc = o.finish_reason == "length"
                resp.append({"ids": ids, "logprobs": lps, "truncated": trunc})
                jobs.append((task, item, o.text, trunc))
            groups.append({"task": task, "id": item["id"], "prompt_ids": p, "responses": resp})
        scores = iter(self.pool.map(score, jobs, chunksize=4))
        for g in groups:
            for r in g["responses"]:
                r["reward"], r["format"] = next(scores)
        return groups

    def evaluate(self, cfg: dict) -> dict:
        from vllm import SamplingParams
        sp = SamplingParams(temperature=0.0, max_tokens=cfg["max_tokens"],
                            stop_token_ids=self.stop, skip_special_tokens=False)
        res = {}
        for task, items in self.eval_tasks.items():
            pids = [self.prompt_ids(it["prompt"]) for it in items]
            outs = self.llm.generate([{"prompt_token_ids": p} for p in pids], sp, use_tqdm=False)
            jobs = [("mbpp" if task == "mbpp" else "math", it, o.outputs[0].text,
                     o.outputs[0].finish_reason == "length") for it, o in zip(items, outs, strict=True)]
            sc = list(self.pool.map(score, jobs, chunksize=4))
            res[task] = {"n": len(items), "correct": sum(r for r, _ in sc),
                         "format": sum(f for _, f in sc),
                         "len": sum(len(o.outputs[0].token_ids) for o in outs),
                         "truncated": sum(j[3] for j in jobs)}
        return res

    def reload(self, path: str) -> None:
        self.llm.collective_rpc("reload_weights", kwargs={"weights_path": path})
        self.llm.reset_prefix_cache()


def serve(server, port: int) -> None:
    """Answer grpo.py's commands (see the module doc) on 127.0.0.1:<port>."""
    from multiprocessing.connection import Listener
    with Listener(("127.0.0.1", port), authkey=b"grpo") as lst, lst.accept() as conn:
        conn.send(("ready", None))
        while True:
            cmd, arg = conn.recv()
            t0 = time.time()
            if cmd == "stop":
                break
            if cmd == "rollout":
                out = server.rollout(arg)
            elif cmd == "eval":
                out = server.evaluate(arg)
            elif cmd == "reload":
                server.reload(arg)
                out = None
            else:
                raise ValueError(cmd)
            conn.send((out, time.time() - t0))
    server.pool.shutdown()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="vLLM model folder (vllm_plugin/convert.py)")
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--server", default="0/1", help="index/count, for the eval-set shard")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--mix", default="gsm8k=0.35,math=0.45,mbpp=0.2")
    p.add_argument("--gpu-mem", type=float, default=0.85)
    p.add_argument("--max-model-len", type=int, default=4096)
    p.add_argument("--grade-procs", type=int, default=16)
    a = p.parse_args()
    serve(Server(a), a.port)


if __name__ == "__main__":
    main()
