"""Local smoke tests of the VLM code (tiny random LLM + the real encoders).

Run from the repo root:  python scripts/vlm/test_vlm_local.py <data dir>
where <data dir> holds encoders/{siglip2-so400m-patch16-384,
dinov2-with-registers-large} and a few converted shards in recap558k/ and
refcoco/.
"""
import os
import sys
import time

import torch

sys.path.insert(0, os.getcwd())
from model import Model, ModelConfig
from utils import get_tokenizer
from vlm import VLM, VisionTower, VLMDataset, collate
from vlm.model import GRID, Projector

root = sys.argv[1]
dev = "cuda"
tok = get_tokenizer()
ids = {t: tok.convert_tokens_to_ids(t) for t in ("<|image_pad|>", "<|vision_start|>", "<|vision_end|>")}
print("token ids", ids)

# 1. Pixel shuffle keeps neighbouring patches together
x = torch.arange(GRID * GRID).float().view(1, GRID * GRID, 1)
ps = Projector.pixel_shuffle(x, 2)
assert ps.shape == (1, 144, 4) and ps[0, 0].tolist() == [0, 1, 24, 25], ps[0, 0]
assert Projector.pixel_shuffle(x, 3)[0, 1].tolist() == [3, 4, 5, 27, 28, 29, 51, 52, 53]
print("1. pixel shuffle ok")

# 2. Dataset: rendering, packing, image counts
ds = VLMDataset([(f"{root}/recap558k/*.tar", 1.0), (f"{root}/refcoco/*.tar", 1.0)], tok,
                block_size=2048, train=True, p64=0.3, shuffle_buffer=50, max_images=8)
it = iter(ds)
t = time.time()
wins = [next(it) for _ in range(3)]
print(f"2. 3 windows in {time.time() - t:.1f}s")
for w in wins:
    n_pad = int((w["input_ids"] == ids["<|image_pad|>"]).sum())
    assert n_pad == int(w["image_tokens"].sum()), (n_pad, w["image_tokens"])
    segs = w["segment_ids"]
    print(f"   window: {len(set(segs.tolist()) - {255})} samples, "
          f"{len(w['image_tokens'])} images ({sorted(set(w['image_tokens'].tolist()))}), "
          f"{int((w['labels'] != -100).sum())} target tokens, {int((segs == 255).sum())} pad")
# Labels never point at image pads or user text: show one decoded sample
w = wins[0]
first = w["segment_ids"] == 0
txt = tok.decode(w["input_ids"][first])
print("   sample 0:", txt.replace("<|image_pad|>", "")[:400].replace("\n", "\\n"))
lab = w["labels"][first]
print("   sample 0 targets:", tok.decode(lab[lab != -100])[:200].replace("\n", "\\n"))
assert ids["<|image_pad|>"] not in lab.tolist()

# 3. Model: tiny LLM, real encoders
cfg = ModelConfig(vocab_size=49216, block_size=2048, embedding_size=256, sa_head_size=64,
                  num_attention_heads=4, kv_latent_size=64, rope_size=16, ff_hidden_size=1024,
                  num_hidden_layers=2, experts=4, active_experts=2, num_residual_streams=1,
                  non_linearity="SwiGLU", dropout=0.0, rope_fp32_positions=True,
                  rope_theta=100000.0, qk_norm=True)
llm = Model(cfg)
llm.apply(llm.weight_init)
llm = llm.to(torch.bfloat16)
vision = VisionTower(f"{root}/encoders/siglip2-so400m-patch16-384",
                     f"{root}/encoders/dinov2-with-registers-large")
vlm = VLM(llm, vision, ids["<|image_pad|>"], ids["<|vision_start|>"], ids["<|vision_end|>"]).to(dev)
vlm.freeze_llm()
vlm.freeze_vision()
print("3. trainable:", [n for n, p in vlm.named_parameters() if p.requires_grad])

# 4. Text-only path is bit-identical with inputs_embeds
vlm.eval()
x = wins[0]["input_ids"][:200].unsqueeze(0).to(dev)
with torch.no_grad():
    a = llm(input_ids=x).logits
    b = llm(input_ids=x, inputs_embeds=llm.tok_emb_table(x)).logits
assert torch.equal(a, b)
print("4. inputs_embeds == input_ids path: bit-identical")

# 5. Train step (packed window, projector only)
vlm.train()
batch = collate(wins[:1])
batch = {k: v.to(dev) for k, v in batch.items()}
torch.cuda.reset_peak_memory_stats()
with torch.autocast("cuda", dtype=torch.bfloat16):
    out = vlm(**batch)
out.loss.backward()
g = {n: p.grad.norm().item() for n, p in vlm.named_parameters() if p.grad is not None}
print(f"5. loss {out.loss.item():.3f}, grads: { {k: round(v, 4) for k, v in g.items()} }")
assert all(p.grad is None for p in vlm.llm.parameters())
assert all(p.grad is None for p in vlm.vision.parameters())
print(f"   peak memory {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")

# 6. Prefill with an image, then cached decoding == full forward
vlm.eval()
seg0 = wins[0]["segment_ids"] == 0
sample_ids = wins[0]["input_ids"][seg0].unsqueeze(0).to(dev)
n_img = 1
pix = batch["pixel_values"][:n_img]
cnt = batch["image_tokens"][:n_img]
assert int((sample_ids == ids["<|image_pad|>"]).sum()) == int(cnt.sum())
L = sample_ids.shape[1]
P = L - 8
from transformers import DynamicCache  # noqa: E402

with torch.no_grad():
    full = vlm(input_ids=sample_ids, pixel_values=pix, image_tokens=cnt, use_cache=False).logits
    cache = DynamicCache()
    out = vlm(input_ids=sample_ids[:, :P], pixel_values=pix, image_tokens=cnt,
              past_key_values=cache, use_cache=True)
    steps = [out.logits[:, -1]]
    for t in range(P, L - 1):
        o = vlm(input_ids=sample_ids[:, t:t + 1], past_key_values=cache, use_cache=True)
        steps.append(o.logits[:, -1])
inc = torch.stack(steps, 1).float()
ref = full[:, P - 1:L - 1].float()
err = (inc - ref).abs().max().item() / ref.abs().max().item()
print(f"6. cached decode vs full forward: max rel err {err:.2e}")
assert err < 2e-2
print("all ok")
