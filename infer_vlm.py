"""Generate with the VLM: images + a prompt -> reply (greedy or sampled).

    python infer_vlm.py --ckpt models/VLM-Stage1/checkpoint-3700 \\
        --image cat.jpg --prompt "Describe this image in detail."
    python infer_vlm.py --ckpt ... --val-shard data/VLM/val/recap558k/x.tar --n 5

Generation is batch 1: `Model` doesn't handle left padding in generation yet.

`--ckpt` holds `vlm_trainable.safetensors` and `vlm_config.json` (the LLM and
encoder paths); frozen parts are loaded from those paths. With `--val-shard`,
the first `--n` samples' images and prompts are used and the reference reply
is printed next to the generated one.
"""
import argparse
import json
import os

import torch
from safetensors.torch import load_file
from transformers import DynamicCache

from model import Model
from utils import get_tokenizer
from utils.chat import IM_END, render_text
from vlm import VLM, VisionTower
from vlm.data import iter_tar, load_crop, to_chat


def load_vlm(ckpt: str, llm_path: str | None = None) -> tuple[VLM, object]:
    with open(os.path.join(ckpt, "vlm_config.json")) as f:
        cfg = json.load(f)
    tok = get_tokenizer()
    llm = Model.from_pretrained(llm_path or cfg["llm"], torch_dtype=torch.bfloat16)
    vision = VisionTower(cfg["siglip"], cfg["dino"])
    vlm = VLM(llm, vision, tok.convert_tokens_to_ids("<|image_pad|>"),
              tok.convert_tokens_to_ids("<|vision_start|>"),
              tok.convert_tokens_to_ids("<|vision_end|>"))
    _, unexpected = vlm.load_state_dict(
        load_file(os.path.join(ckpt, "vlm_trainable.safetensors")), strict=False)
    assert not unexpected, unexpected
    return vlm.cuda().eval(), tok


@torch.no_grad()
def generate(vlm: VLM, tok, messages: list[dict], jpgs: list[bytes], n_tokens: int = 144,
             max_new: int = 256, temperature: float = 0.0, think: bool = False) -> str:
    text, _ = render_text(to_chat(messages, n_tokens), enable_thinking=think,
                          add_generation_prompt=True)
    # End the prompt at "</think>" (main's chat.py convention): what follows
    # it in training depends on the reply ("\n" "\n" before text, one "\n\n"
    # before a tool call), so only a prompt ending at "</think>" is an exact
    # token prefix of training. Older chat.py renders end in "</think>\n\n".
    if text.endswith("</think>\n\n"):
        text = text[:-2]
    prompt = tok(text, add_special_tokens=False)["input_ids"]
    ids = torch.tensor([prompt], device="cuda")
    pix = torch.stack([load_crop(j) for j in jpgs]).cuda() if jpgs else None
    cnt = torch.tensor([n_tokens] * len(jpgs), device="cuda") if jpgs else None
    cache = DynamicCache()
    stop = {tok.convert_tokens_to_ids(IM_END), tok.eos_token_id}
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = vlm(input_ids=ids, pixel_values=pix, image_tokens=cnt,
                     past_key_values=cache, use_cache=True).logits[:, -1]
        out = []
        for _ in range(max_new):
            if temperature > 0:
                nxt = torch.multinomial(torch.softmax(logits.float() / temperature, -1), 1)
            else:
                nxt = logits.argmax(-1, keepdim=True)
            if nxt.item() in stop:
                break
            out.append(nxt.item())
            logits = vlm(input_ids=nxt, past_key_values=cache, use_cache=True).logits[:, -1]
    return tok.decode(out).lstrip("\n")  # the model's own "\n\n" after </think>


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--llm", default=None, help="Override the LLM path in vlm_config.json")
    p.add_argument("--image", action="append", default=[])
    p.add_argument("--prompt", default="Describe this image in detail.")
    p.add_argument("--val-shard", default=None)
    p.add_argument("--n", type=int, default=4)
    p.add_argument("--tokens", type=int, default=144, choices=[144, 64])
    p.add_argument("--max-new-tokens", type=int, default=200)
    p.add_argument("--temperature", type=float, default=0.0)
    a = p.parse_args()
    vlm, tok = load_vlm(a.ckpt, a.llm)
    if a.val_shard:
        for k, (meta, jpgs) in enumerate(iter_tar(a.val_shard)):
            if k >= a.n:
                break
            msgs = meta["messages"]
            first_bot = next(i for i, m in enumerate(msgs) if m["role"] == "assistant")
            reply = generate(vlm, tok, msgs[:first_bot], jpgs, a.tokens,
                             a.max_new_tokens, a.temperature)
            print(f"===== {meta['id']}\n--- generated:\n{reply}\n--- reference:\n"
                  f"{msgs[first_bot]['content'][:600]}\n", flush=True)
    else:
        jpgs = []
        for path in a.image:
            with open(path, "rb") as f:
                jpgs.append(f.read())
        content = [{"type": "image", "index": i} for i in range(len(jpgs))] + \
            [{"type": "text", "text": a.prompt}]
        print(generate(vlm, tok, [{"role": "user", "content": content}], jpgs, a.tokens,
                       a.max_new_tokens, a.temperature))


if __name__ == "__main__":
    main()
