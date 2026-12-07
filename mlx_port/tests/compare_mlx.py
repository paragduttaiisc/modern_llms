"""MLX model folder vs the training model, using compare_nvfp4.py's ref
phase (training code in bf16 and with the same quantized tensors
simulated). Same prompts as vllm_plugin/tests/compare_hf.py.

    # 1. anywhere with transformers: the prompt token ids
    python mlx_port/tests/compare_mlx.py prompts --out prompts.json
    # 2. on the Mac: greedy generation + teacher-forced scoring
    python mlx_port/tests/compare_mlx.py mlx --model <mlx folder> --prompts prompts.json --out r.json
    # 3. on a CUDA machine, against the matching vLLM / export folder
    python vllm_plugin/tests/compare_nvfp4.py ref --ckpt <bf16 ckpt> --vllm-dir <folder> --out r.json

Step 2 writes compare_nvfp4.py's format: per sequence, the log-prob of
each next token when scoring the whole sequence in one forward ("lp",
the prefill path), its top-1 ("top"), and the log-prob of each greedily
generated token at its decode step ("gen_lp", the absorbed one-token
path reading the cache; the long prompt is prefilled in mlx-lm's
2048-token chunks).
"""
import argparse
import json
import os

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
PROMPTS = [
    [{"role": "user", "content": "Write a Python function that checks whether a string is a palindrome."}],
    [{"role": "user", "content": "What is the capital of France? Answer in one sentence."}],
    [{"role": "system", "content": "You are a helpful robot assistant."},
     {"role": "user", "content": "List the steps to pick up a cup from a table."}],
    [{"role": "user", "content": "Explain what a mixture-of-experts layer is."}],
]  # = compare_hf.PROMPTS (which imports torch)


def make_prompts(out: str) -> None:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(os.path.join(REPO, "tokenizer"))

    def ids(msgs):
        text = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        return tok(text, add_special_tokens=False)["input_ids"]

    with open(os.path.join(REPO, "model", "attention.py")) as f:
        code = f.read()
    long = [{"role": "user", "content": "Summarize what this code does:\n\n" + code}]
    prompts = [ids(m) for m in PROMPTS] + [ids(long)]
    stop = [tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")]
    with open(out, "w") as f:
        json.dump({"prompts": prompts, "stop": stop}, f)
    print("prompt lengths", [len(p) for p in prompts])


def run_mlx(model_dir: str, prompts_file: str, out: str, max_new: int) -> None:
    import mlx.core as mx
    from mlx_lm import load
    from mlx_lm.generate import generate_step
    model, _ = load(model_dir, trust_remote_code=True)
    with open(prompts_file) as f:
        d = json.load(f)
    res = []
    for x in d["prompts"]:
        gen, glp = [], []
        for tok, lps in generate_step(mx.array(x), model, max_tokens=max_new):
            t = int(tok)
            if t in d["stop"]:
                break
            gen.append(t)
            glp.append(float(lps[t]))
        seq = x + gen
        logits = model(mx.array([seq]))[0, :-1].astype(mx.float32)
        lsm = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        tgt = mx.array(seq[1:])
        lp = mx.take_along_axis(lsm, tgt[:, None], axis=-1)[:, 0]
        res.append({"prompt_len": len(x), "seq": seq, "gen_lp": glp,
                    "lp": lp.tolist(), "top": mx.argmax(lsm, axis=-1).tolist()})
        print(len(x), "prompt tokens,", len(gen), "generated")
    with open(out, "w") as f:
        json.dump(res, f)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=["prompts", "mlx"])
    p.add_argument("--model")
    p.add_argument("--prompts")
    p.add_argument("--out", required=True)
    p.add_argument("--max-new-tokens", type=int, default=96)
    a = p.parse_args()
    if a.phase == "prompts":
        make_prompts(a.out)
    else:
        run_mlx(a.model, a.prompts, a.out, a.max_new_tokens)
