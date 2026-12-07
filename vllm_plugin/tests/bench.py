"""Generation throughput: vLLM plugin vs model.Model + HF generate.

    python vllm_plugin/tests/bench.py --ckpt <training ckpt> --vllm-dir <convert.py out>

Rollout-style workload: chat prompts sampled at temperature 1 with a fixed
output length (ignore_eos), so every engine generates the same token count.
"""
import argparse
import json
import os
import sys
import time

import torch

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")

TASKS = [
    "Write a Python function that returns the n-th Fibonacci number.",
    "Implement binary search over a sorted list in Python and explain it.",
    "A robot must stack three blocks. Describe a plan step by step.",
    "Explain the difference between a list and a tuple in Python.",
    "Write a function that parses a CSV line with quoted fields.",
    "How would you find the shortest path in a grid with obstacles?",
    "Write a SQL query that returns the top 5 customers by revenue.",
    "Describe how a PID controller works for a robot arm joint.",
]


def chat_ids(tok, text):
    s = tok.apply_chat_template([{"role": "user", "content": text}],
                                add_generation_prompt=True, tokenize=False)
    return tok(s, add_special_tokens=False)["input_ids"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--vllm-dir", required=True)
    p.add_argument("--out-len", type=int, default=512)
    p.add_argument("--skip-hf", action="store_true")
    p.add_argument("--gpu-mem", type=float, default=0.85)
    p.add_argument("--max-num-seqs", type=int, default=256)
    p.add_argument("--ns", default="1,16,64,256,512", help="batch sizes to time")
    p.add_argument("--skip-grpo", action="store_true")
    args = p.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.vllm_dir)
    base = [chat_ids(tok, t) for t in TASKS]
    results = {}

    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    llm = LLM(model=args.vllm_dir, dtype="bfloat16", max_model_len=8192,
              gpu_memory_utilization=args.gpu_mem, enable_prefix_caching=True,
              max_num_seqs=args.max_num_seqs)
    sp = SamplingParams(temperature=1.0, max_tokens=args.out_len, ignore_eos=True, seed=0)
    llm.generate([TokensPrompt(prompt_token_ids=base[0])], sp)  # warm-up
    for n in map(int, args.ns.split(",")):
        prompts = [TokensPrompt(prompt_token_ids=base[i % len(base)]) for i in range(n)]
        torch.cuda.synchronize()
        t0 = time.time()
        outs = llm.generate(prompts, sp, use_tqdm=False)
        dt = time.time() - t0
        ntok = sum(len(o.outputs[0].token_ids) for o in outs)
        results[f"vllm_n{n}"] = {"out_tok_per_s": round(ntok / dt), "seconds": round(dt, 2)}
        print(json.dumps({f"vllm n={n}": results[f"vllm_n{n}"]}), flush=True)
    # GRPO-style: 64 prompts x 8 samples each (shared prompt prefix cache)
    if args.skip_grpo:
        print(json.dumps(results))
        return
    sp8 = SamplingParams(n=8, temperature=1.0, max_tokens=args.out_len, ignore_eos=True,
                         seed=0)
    prompts = [TokensPrompt(prompt_token_ids=base[i % len(base)]) for i in range(64)]
    t0 = time.time()
    outs = llm.generate(prompts, sp8, use_tqdm=False)
    dt = time.time() - t0
    ntok = sum(len(c.token_ids) for o in outs for c in o.outputs)
    results["vllm_64x8"] = {"out_tok_per_s": round(ntok / dt), "seconds": round(dt, 2)}
    print(json.dumps({"vllm 64 prompts x 8": results["vllm_64x8"]}), flush=True)
    del llm
    torch.cuda.empty_cache()

    if not args.skip_hf:
        sys.path.insert(0, REPO)
        from model import Model
        ref = Model.from_pretrained(args.ckpt, dtype=torch.bfloat16).cuda().eval()
        for n in (1, 16, 64):
            batch = [base[i % len(base)] for i in range(n)]
            L = max(len(b) for b in batch)
            ids = torch.tensor([[0] * (L - len(b)) + b for b in batch], device="cuda")
            mask = torch.tensor([[0] * (L - len(b)) + [1] * len(b) for b in batch],
                                device="cuda")
            with torch.no_grad():
                ref.generate(ids[:1, -8:], max_new_tokens=8, do_sample=False)
                torch.cuda.synchronize()
                t0 = time.time()
                g = ref.generate(ids, attention_mask=mask, max_new_tokens=args.out_len,
                                 min_new_tokens=args.out_len, do_sample=True,
                                 temperature=1.0, use_cache=True, pad_token_id=0)
                torch.cuda.synchronize()
            dt = time.time() - t0
            ntok = (g.shape[1] - L) * n
            results[f"hf_n{n}"] = {"out_tok_per_s": round(ntok / dt), "seconds": round(dt, 2)}
            print(json.dumps({f"HF generate n={n}": results[f"hf_n{n}"]}), flush=True)
    print(json.dumps(results))


if __name__ == "__main__":
    main()
