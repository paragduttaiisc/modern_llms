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
              gpu_memory_utilization=args.gpu_mem, enable_prefix_caching=False)
    outs = llm.generate([TokensPrompt(prompt_token_ids=x) for x in prompts],
                        SamplingParams(temperature=0.0, max_tokens=args.max_new_tokens,
                                       stop_token_ids=stop))
    gens = [list(o.outputs[0].token_ids) for o in outs]
    seqs = [x + g for x, g in zip(prompts, gens, strict=True)]
    sc = llm.generate([TokensPrompt(prompt_token_ids=s) for s in seqs],
                      SamplingParams(max_tokens=1, prompt_logprobs=1))
    res = []
    for x, s, o in zip(prompts, seqs, sc, strict=True):
        d = o.prompt_logprobs[1:]
        res.append({
            "prompt_len": len(x), "seq": s,
            "lp": [d[t][s[t + 1]].logprob for t in range(len(d))],
            "top": [min(d[t].items(), key=lambda kv: kv[1].rank)[0] for t in range(len(d))],
        })
    with open(args.out, "w") as f:
        json.dump(res, f)
    print("vLLM sample:", repr(tok.decode(seqs[0][len(prompts[0]):])[:400]))


@torch.no_grad()
def run_ref(args) -> None:
    from quantize_nvfp4 import QuantHooks

    from model import Model
    with open(args.out) as f:
        res = json.load(f)
    with open(os.path.join(args.vllm_dir, "config.json")) as f:
        qc = json.load(f)["quantization_config"]["config_groups"]["group_0"]
    mode = "w4a4" if "input_activations" in qc else "w4a16"
    model = Model.from_pretrained(args.ckpt, dtype=torch.bfloat16).cuda().eval()  # pyright: ignore[reportCallIssue]
    hooks = QuantHooks(model)
    hooks.load_export(os.path.join(args.vllm_dir, "model.safetensors"))
    for r in res:
        ids = torch.tensor([r["seq"]], device="cuda")
        out = {}
        for m in ("off", mode):
            hooks.mode = m
            lsm = model(ids).logits[0, :-1].float().log_softmax(-1)
            out[m] = (lsm.gather(-1, ids[0, 1:, None])[:, 0].cpu(), lsm.argmax(-1).cpu())
        hooks.mode = "off"
        v_lp, v_top = torch.tensor(r["lp"]), torch.tensor(r["top"])
        (b_lp, b_top), (q_lp, q_top) = out["off"], out[mode]
        print(json.dumps({
            "prompt_len": r["prompt_len"], "scored": len(v_lp), "sim": mode,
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
    args = p.parse_args()
    run_vllm(args) if args.phase == "vllm" else run_ref(args)


if __name__ == "__main__":
    main()
