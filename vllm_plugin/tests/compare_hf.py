"""Correctness of the vLLM plugin against the training code's model.

1. Decode kernel alone: mla_decode_kscale on a random paged cache vs a
   plain fp32 torch computation of the same absorbed attention.
2. Whole model: greedy generations and prompt-token log-probs from vLLM vs
   model.Model (HF generate with our latent cache), same prompts.

    python vllm_plugin/tests/compare_hf.py --ckpt <training ckpt> --vllm-dir <convert.py out>
"""
import argparse
import json
import os
import sys
import time

import torch

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")


def test_kernel() -> None:
    from modern_vllm.mla_kernel import mla_decode_kscale
    torch.manual_seed(0)
    dev, dt = "cuda", torch.bfloat16
    H, L, R = 16, 384, 32
    Lv = L + 2 * H
    Lk = Lv + R
    page, n_pages = 16, 256
    seq_lens = torch.tensor([1, 17, 300, 777], dtype=torch.int32, device=dev)
    B = seq_lens.numel()
    cache = torch.randn(n_pages, page, Lk, device=dev, dtype=dt)
    inv_s = torch.rand(n_pages, page, H, device=dev) * 2 + 0.2
    hi = inv_s.to(dt)
    lo = (inv_s - hi.float()).to(dt)
    cache[..., L:Lv] = torch.stack([hi, lo], -1).view(n_pages, page, 2 * H)
    perm = torch.randperm(n_pages, device=dev).to(torch.int32)
    max_blocks = 49  # 777 tokens / 16 per page
    block_table = perm[:B * max_blocks].view(B, max_blocks).contiguous()
    q = torch.randn(B, H, Lk, device=dev, dtype=dt)
    q[..., L:Lv] = 0  # absorbed query has zeros at the scale slots
    scale = 96 ** -0.5
    for splits in (1, 4):
        o = torch.zeros(B, H, Lv, device=dev, dtype=dt)
        lse = torch.zeros(B, H, device=dev, dtype=dt)
        logits = torch.empty(B, H, splits, Lv + 1, device=dev, dtype=torch.float32)
        mla_decode_kscale(q, cache.unsqueeze(2), o, lse, block_table, seq_lens,
                          logits, splits, scale, page, Lv, scale_off=L)
        errs = []
        for b in range(B):
            n = int(seq_lens[b])
            pages = block_table[b, :(n + page - 1) // page].long()
            kv = cache[pages].reshape(-1, Lk)[:n].float()  # [n, Lk]
            s = kv[:, L:Lv].view(n, H, 2).sum(-1)  # [n, H]
            sc = (q[b].float() @ kv.T) * s.T * scale  # [H, n]
            ref = sc.softmax(-1) @ kv[:, :Lv]
            errs.append(((o[b, :, :L].float() - ref[:, :L]).abs().max()
                         / ref[:, :L].abs().max()).item())
        print(f"kernel splits={splits}: max rel err per seq {[f'{e:.1e}' for e in errs]}")
        assert max(errs) < 2e-2, errs


PROMPTS = [
    [{"role": "user", "content": "Write a Python function that checks whether a string is a palindrome."}],
    [{"role": "user", "content": "What is the capital of France? Answer in one sentence."}],
    [{"role": "system", "content": "You are a helpful robot assistant."},
     {"role": "user", "content": "List the steps to pick up a cup from a table."}],
    [{"role": "user", "content": "Explain what a mixture-of-experts layer is."}],
]


def chat_ids(tok, msgs) -> list[int]:
    text = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    return tok(text, add_special_tokens=False)["input_ids"]


def long_prompt(tok) -> list[int]:
    """~3k-token prompt: exercises prefill over many KV blocks."""
    with open(os.path.join(REPO, "model", "attention.py")) as f:
        text = f.read()
    msgs = [{"role": "user", "content": "Summarize what this code does:\n\n" + text}]
    return chat_ids(tok, msgs)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--vllm-dir", required=True)
    p.add_argument("--max-new-tokens", type=int, default=96)
    p.add_argument("--skip-kernel", action="store_true")
    args = p.parse_args()

    if not args.skip_kernel:
        test_kernel()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.vllm_dir)
    stop_ids = [tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")]
    prompts = [chat_ids(tok, m) for m in PROMPTS]
    prompts.append(long_prompt(tok))
    print("prompt lengths:", [len(x) for x in prompts])

    # --- vLLM ---
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    llm = LLM(model=args.vllm_dir, dtype="bfloat16", max_model_len=8192,
              gpu_memory_utilization=0.45, enable_prefix_caching=False)
    sp = SamplingParams(temperature=0.0, max_tokens=args.max_new_tokens,
                        stop_token_ids=stop_ids)
    t0 = time.time()
    outs = llm.generate([TokensPrompt(prompt_token_ids=x) for x in prompts], sp)
    print(f"vLLM: {time.time() - t0:.1f}s")
    v_tokens = [list(o.outputs[0].token_ids) for o in outs]
    # Score prompt + vLLM's own continuation (teacher forcing): log-prob of
    # each actual token and of vLLM's top-1 token at every position.
    seqs = [x + v for x, v in zip(prompts, v_tokens, strict=True)]
    sc = llm.generate([TokensPrompt(prompt_token_ids=s_) for s_ in seqs],
                      SamplingParams(max_tokens=1, prompt_logprobs=1))
    v_lp, v_top = [], []
    for s_, o in zip(seqs, sc, strict=True):
        d = o.prompt_logprobs[1:]
        v_lp.append(torch.tensor([d[t][s_[t + 1]].logprob for t in range(len(d))]))
        v_top.append(torch.tensor([min(d[t].items(), key=lambda kv: kv[1].rank)[0]
                                   for t in range(len(d))]))
    del llm
    torch.cuda.empty_cache()

    # --- reference: training code, bf16 and fp32 (fp32 = ground truth) ---
    sys.path.insert(0, REPO)
    from model import Model
    from model.feed_forward import MoE

    def run_ref(dtype):
        ref = Model.from_pretrained(args.ckpt, dtype=dtype).cuda().eval()
        ref.generation_config.eos_token_id = stop_ids
        res = []
        for x, s_ in zip(prompts, seqs, strict=True):
            ids = torch.tensor([s_], device="cuda")
            with torch.no_grad():
                lsm = ref(ids).logits.float().log_softmax(-1)[0, :-1]
                g = ref.generate(ids[:, :len(x)], max_new_tokens=args.max_new_tokens,
                                 do_sample=False, use_cache=True,
                                 pad_token_id=stop_ids[1])
            gen = g[0, len(x):].tolist()
            while gen and gen[-1] == stop_ids[1]:
                gen.pop()
            res.append((lsm.gather(-1, ids[0, 1:, None])[:, 0].cpu(),
                        lsm.argmax(-1).cpu(), gen))
        del ref
        torch.cuda.empty_cache()
        return res

    bf16 = run_ref(torch.bfloat16)

    def grouped_mm_fp32(x, weight, offsets):  # per-expert loop in fp32
        out = torch.empty(x.shape[0], weight.shape[-1], device=x.device, dtype=x.dtype)
        start = 0
        for e in range(weight.shape[0]):
            end = int(offsets[e])
            out[start:end] = x[start:end] @ weight[e]
            start = end
        return out

    MoE._grouped_mm = staticmethod(grouped_mm_fp32)  # type: ignore[method-assign]
    fp32 = run_ref(torch.float32)

    def first_div(a, b):
        n = min(len(a), len(b))
        j = next((k for k in range(n) if a[k] != b[k]), None)
        return j if j is not None else (None if len(a) == len(b) else n)

    for i, x in enumerate(prompts):
        lp32, top32, g32 = fp32[i]
        lpb, topb, gb = bf16[i]
        r = {
            "prompt_len": len(x), "scored": len(lp32),
            "|lp - fp32| mean: HF bf16": round((lpb - lp32).abs().mean().item(), 4),
            "vLLM": round((v_lp[i] - lp32).abs().mean().item(), 4),
            "max: HF bf16": round((lpb - lp32).abs().max().item(), 3),
            "max vLLM": round((v_lp[i] - lp32).abs().max().item(), 3),
            "top1 agree w/ fp32: HF bf16": round((topb == top32).float().mean().item(), 4),
            "top1 vLLM": round((v_top[i] == top32).float().mean().item(), 4),
            "greedy 1st divergence from fp32: HF bf16": first_div(gb, g32),
            "greedy vLLM": first_div(v_tokens[i], g32),
        }
        print(json.dumps(r))
    print("vLLM sample:", repr(tok.decode(v_tokens[0])[:400]))


if __name__ == "__main__":
    main()
