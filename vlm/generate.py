"""Loading a trained VLM checkpoint and batched greedy generation.

- `load_vlm(ckpt)`: the LLM from `vlm_config.json`'s `llm` path, the
  encoders from its `siglip`/`dino` paths, then the checkpoint's
  `vlm_trainable.safetensors` over them (stage 2: every weight; stage 1:
  projector and markers). The tied `lm_head.weight` may be absent; any other
  missing trained key is an error only when the checkpoint is stage 2.
- `generate(vlm, tok, items)`: each item is `(messages, images)` or
  `(messages, images, tools)` (tools offered in the system prompt) in the
  shard format (user content may be a list of `{"type": "image"}` /
  `{"type": "text", "text": ...}` parts; `images` are encoded image bytes in
  the order of the image parts). Images are squashed to 384x384 crops like in
  training and use 144 tokens each (64 when a sample has more than 2). The
  prompt is the no-think chat prompt (`utils/chat.py`). Rows are left-padded;
  `Model._padded_batch` gives them per-row RoPE positions and masks.
  Generation stops per row at `<|im_end|>` or `<|endoftext|>`.
"""
import json
import os

import torch
from safetensors.torch import load_file
from transformers.cache_utils import DynamicCache

from model import Model
from utils import get_tokenizer
from utils.chat import render_text

from .data import load_crop, to_chat
from .model import VLM, VisionTower


def load_vlm(ckpt: str, device: str = "cuda", root: str = "."):
    """-> (VLM in eval mode, bf16, on `device`; tokenizer)."""
    with open(os.path.join(ckpt, "vlm_config.json")) as f:
        cfg = json.load(f)

    def path(p: str) -> str:
        return p if os.path.isabs(p) else os.path.join(root, p)

    tok = get_tokenizer()
    llm = Model.from_pretrained(path(cfg["llm"]), torch_dtype=torch.bfloat16)
    vision = VisionTower(path(cfg["siglip"]), path(cfg["dino"]))
    ids = [tok.convert_tokens_to_ids(t)
           for t in ("<|image_pad|>", "<|vision_start|>", "<|vision_end|>")]
    vlm = VLM(llm, vision, *ids)
    sd = load_file(os.path.join(ckpt, "vlm_trainable.safetensors"))
    missing, unexpected = vlm.load_state_dict(sd, strict=False)
    if unexpected:
        raise ValueError(f"unexpected keys in checkpoint: {unexpected[:5]}")
    if cfg.get("stage") == 2:
        missing = [k for k in missing if k != "llm.lm_head.weight"]
        if missing:
            raise ValueError(f"stage 2 checkpoint lacks keys: {missing[:5]}")
    vlm.to(device=device, dtype=torch.bfloat16).eval()
    return vlm, tok


def encode_prompt(tok, messages: list[dict], n_images: int,
                  tools: list | None = None) -> tuple[list[int], int]:
    n_tok = 64 if n_images > 2 else 144
    text, _ = render_text(to_chat(messages, n_tok), tools, add_generation_prompt=True)
    return tok(text, add_special_tokens=False)["input_ids"], n_tok


@torch.no_grad()
def generate(vlm: VLM, tok, items: list[tuple],
             max_new_tokens: int = 32) -> list[str]:
    dev = vlm.marker_emb_delta.device
    stop = {tok.convert_tokens_to_ids("<|im_end|>"),
            tok.convert_tokens_to_ids("<|endoftext|>")}
    pad = tok.convert_tokens_to_ids("<|endoftext|>")
    seqs, crops, counts = [], [], []
    for messages, images, *rest in items:
        ids, n_tok = encode_prompt(tok, messages, len(images), rest[0] if rest else None)
        if ids.count(vlm.image_pad_id) != n_tok * len(images):
            raise ValueError("image parts and images don't match")
        seqs.append(ids)
        crops += [load_crop(b) for b in images]
        counts += [n_tok] * len(images)
    T = max(map(len, seqs))
    ids = torch.full((len(seqs), T), pad, dtype=torch.long)
    mask = torch.zeros((len(seqs), T), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, T - len(s):] = torch.tensor(s)
        mask[i, T - len(s):] = 1
    ids, mask = ids.to(dev), mask.to(dev)
    pixels = torch.stack(crops).to(dev) if crops else None
    image_tokens = torch.tensor(counts, device=dev) if crops else None

    cache = DynamicCache()
    emb = vlm.embed(ids, pixels, image_tokens)
    out = vlm.llm(input_ids=ids, inputs_embeds=emb, attention_mask=mask,
                  past_key_values=cache, use_cache=True)
    done = torch.zeros(len(seqs), dtype=torch.bool, device=dev)
    gen: list[list[int]] = [[] for _ in seqs]
    for _ in range(max_new_tokens):
        nxt = out.logits[:, -1].argmax(-1)
        for i, t in enumerate(nxt.tolist()):
            if not done[i]:
                if t in stop:
                    done[i] = True
                else:
                    gen[i].append(t)
        if bool(done.all()):
            break
        nxt = nxt.masked_fill(done, pad).unsqueeze(1)
        mask = torch.cat([mask, torch.ones_like(nxt)], 1)
        out = vlm.llm(input_ids=nxt, inputs_embeds=vlm.embed(nxt, None, None),
                      attention_mask=mask, past_key_values=out.past_key_values,
                      use_cache=True)
    return [tok.decode(g, skip_special_tokens=False).strip() for g in gen]
