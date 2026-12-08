"""vLLM running an NVFP4 folder (quantize_nvfp4.py) vs the training model
with the same NVFP4 tensors simulated (QuantHooks.load_export) and vs bf16.

    python vllm_plugin/tests/compare_nvfp4.py vllm --vllm-dir <nvfp4 dir> --out r.json
    python vllm_plugin/tests/compare_nvfp4.py ref --ckpt <bf16 ckpt> --vllm-dir <nvfp4 dir> --out r.json

Phase `vllm` generates greedily from the compare_hf.py prompts and scores
prompt + continuation (teacher forcing); phase `ref`, in a fresh process,
scores the same sequences with the training model in bf16 and in the
simulated NVFP4 mode (W4A4 if the folder quantizes activations, else W4A16).
vLLM vs simulation should differ only by kernel rounding (bf16 noise, like
compare_hf.py's vLLM vs training code); simulation vs bf16 is the
quantization error itself.

Folders with `kv_cache_fp8` (modern_vllm/fp8_cache.py) are simulated with
sim_accuracy.FakeQuantCache("tile"), and a folder without a
quantization_config is compared as bf16 weights. Two extra checks read the
FP8 cache back: the log-prob of each greedily generated token at its
decode step ("decode |dlp|"), and scoring with chunked prefill
(--max-batched-tokens, so later chunks gather the earlier ones from the
cache).
"""
import argparse
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", ".."), os.path.join(HERE, ".."), HERE]

from compare_hf import PROMPTS, chat_ids, long_prompt  # noqa: E402


def run_vllm(args) -> None:
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    tok = AutoTokenizer.from_pretrained(args.vllm_dir)
    stop = [tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")]
    prompts = [chat_ids(tok, m) for m in PROMPTS] + [long_prompt(tok)]
    llm = LLM(model=args.vllm_dir, dtype="bfloat16", max_model_len=8192,
              gpu_memory_utilization=args.gpu_mem, enable_prefix_caching=False,
              max_num_batched_tokens=args.max_batched_tokens,
              **({"max_num_seqs": args.max_num_seqs} if args.max_num_seqs else {}))
    outs = llm.generate([TokensPrompt(prompt_token_ids=x) for x in prompts],
                        SamplingParams(temperature=0.0, max_tokens=args.max_new_tokens,
                                       stop_token_ids=stop, logprobs=0))
    gens = [list(o.outputs[0].token_ids) for o in outs]
    # log-prob of each generated token at its decode step (reads the cache)
    gen_lps = [[lp[t].logprob for lp, t in zip(o.outputs[0].logprobs or [], g, strict=True)]
               for o, g in zip(outs, gens, strict=True)]
    seqs = [x + g for x, g in zip(prompts, gens, strict=True)]
    sc = llm.generate([TokensPrompt(prompt_token_ids=s) for s in seqs],
                      SamplingParams(max_tokens=1, prompt_logprobs=1))
    res = []
    for x, s, o, glp in zip(prompts, seqs, sc, gen_lps, strict=True):
        d = o.prompt_logprobs[1:]
        res.append({
            "prompt_len": len(x), "seq": s, "gen_lp": glp,
            "lp": [d[t][s[t + 1]].logprob for t in range(len(d))],
            "top": [min(d[t].items(), key=lambda kv: kv[1].rank)[0] for t in range(len(d))],
        })
    with open(args.out, "w") as f:
        json.dump(res, f)
    print("vLLM sample:", repr(tok.decode(seqs[0][len(prompts[0]):])[:400]))


@torch.no_grad()
def run_ref(args) -> None:
    from quantize_nvfp4 import QuantHooks
    from sim_accuracy import FakeQuantCache

    from model import Model
    with open(args.out) as f:
        res = json.load(f)
    with open(os.path.join(args.vllm_dir, "config.json")) as f:
        cfg = json.load(f)
    fp8_kv = cfg.get("kv_cache_fp8", False)
    model = Model.from_pretrained(args.ckpt, dtype=torch.bfloat16).cuda().eval()  # pyright: ignore[reportCallIssue]
    hooks = QuantHooks(model)
    if "quantization_config" in cfg:
        qc = cfg["quantization_config"]["config_groups"]["group_0"]
        mode = "w4a4" if "input_activations" in qc else "w4a16"
        hooks.load_export(os.path.join(args.vllm_dir, "model.safetensors"))
    else:
        mode = "off"
    label = mode + ("+fp8kv" if fp8_kv else "")
    for r in res:
        ids = torch.tensor([r["seq"]], device="cuda")
        out = {}
        for m, kv in (("off", False), ("sim", fp8_kv)):
            hooks.mode = mode if m == "sim" else "off"
            kw = {"past_key_values": FakeQuantCache(args.kv_kind), "use_cache": True} if kv else {}
            logits = model(ids, **kw).logits[0, :-1]
            lps, tops = [], []
            for i in range(0, logits.shape[0], 1024):  # fp32 in pieces (8 GB GPUs)
                lsm = logits[i:i + 1024].float().log_softmax(-1)
                lps.append(lsm.gather(-1, ids[0, 1 + i:1 + i + 1024, None])[:, 0].cpu())
                tops.append(lsm.argmax(-1).cpu())
            del logits
            out[m] = (torch.cat(lps), torch.cat(tops))
        hooks.mode = "off"
        v_lp, v_top = torch.tensor(r["lp"]), torch.tensor(r["top"])
        (b_lp, b_top), (q_lp, q_top) = out["off"], out["sim"]
        n_gen = len(r.get("gen_lp", []))
        gen = {}
        if n_gen:  # generated token t sits at sequence position prompt_len + t
            g = torch.tensor(r["gen_lp"])
            q_g = q_lp[r["prompt_len"] - 1:r["prompt_len"] - 1 + n_gen]
            gen = {"decode |dlp| vLLM-sim": round((g - q_g).abs().mean().item(), 4),
                   "decode |dlp| vLLM-prefill": round(
                       (g - v_lp[r["prompt_len"] - 1:][:n_gen]).abs().mean().item(), 4)}
        print(json.dumps({
            "prompt_len": r["prompt_len"], "scored": len(v_lp), "sim": label, **gen,
            "|dlp| vLLM-sim": round((v_lp - q_lp).abs().mean().item(), 4),
            "|dlp| sim-bf16": round((q_lp - b_lp).abs().mean().item(), 4),
            "|dlp| vLLM-bf16": round((v_lp - b_lp).abs().mean().item(), 4),
            "top1 vLLM-sim": round((v_top == q_top).float().mean().item(), 4),
            "top1 sim-bf16": round((q_top == b_top).float().mean().item(), 4),
            "top1 vLLM-bf16": round((v_top == b_top).float().mean().item(), 4),
        }))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=["vllm", "ref"])
    p.add_argument("--vllm-dir", required=True)
    p.add_argument("--ckpt")
    p.add_argument("--out", required=True)
    p.add_argument("--max-new-tokens", type=int, default=96)
    p.add_argument("--gpu-mem", type=float, default=0.5)
    p.add_argument("--max-batched-tokens", type=int, default=None,
                   help="vLLM max_num_batched_tokens (small = chunked prefill)")
    p.add_argument("--max-num-seqs", type=int, default=None)
    p.add_argument("--kv-kind", default="tile", choices=["tile", "mxfp8"],
                   help="ref: FP8 cache format to simulate (mxfp8 = the MLX port's)")
    args = p.parse_args()
    run_vllm(args) if args.phase == "vllm" else run_ref(args)


if __name__ == "__main__":
    main()
