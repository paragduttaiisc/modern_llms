"""Local tests of the stage 2 code paths (fits an 8 GB GPU).

Run from the repo root:  python scripts/vlm/test_vlm_stage2_local.py <data dir> <asset dir>

- <data dir>: as for test_vlm_local.py (a few converted shards in recap558k/
  and refcoco/).
- <asset dir>: created if missing, with tiny random SigLIP/DINOv2 encoders
  (same 24x24 patch grid, 2 layers, width 128) and a small fake text SFT
  build (`sft/manifest.json`), so full fine-tuning fits on the local GPU.
  train_vlm.py end-to-end runs (plain and FSDP) use the same assets.

Checks: encoder params go to their own AdamW groups (none to Muon); a
text-only micro-batch still gives every trainable vision/projector param a
gradient (zero), as FSDP2 needs; text replay yields about `text_frac` text
windows; save/load of the full trainable state round-trips, without the tied
lm_head.
"""
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.getcwd())
from model import Model, ModelConfig
from utils import get_tokenizer
from utils.chat import render_text
from vlm import VLM, TextWindows, VisionTower, VLMDataset, collate

data, assets = sys.argv[1], sys.argv[2]
dev = "cuda"
tok = get_tokenizer()
BLOCK = 2048


def make_assets():
    from transformers import (
        Dinov2WithRegistersConfig,
        Dinov2WithRegistersModel,
        SiglipVisionConfig,
        SiglipVisionModel,
    )
    torch.manual_seed(0)
    SiglipVisionModel(SiglipVisionConfig(
        hidden_size=128, intermediate_size=256, num_hidden_layers=2,
        num_attention_heads=2, image_size=384, patch_size=16)).save_pretrained(
        f"{assets}/siglip_tiny")
    Dinov2WithRegistersModel(Dinov2WithRegistersConfig(
        hidden_size=128, mlp_ratio=2, num_hidden_layers=2, num_attention_heads=2,
        image_size=336, patch_size=14, num_register_tokens=4)).save_pretrained(
        f"{assets}/dino_tiny")
    # Fake text SFT build: real chat renders packed into windows
    os.makedirs(f"{assets}/sft", exist_ok=True)
    rng = np.random.default_rng(0)
    W = BLOCK + 1
    manifest = {"window": W, "pad_seg": 255, "train": [], "val_chat": []}
    for split, n in (("train", 40), ("val_chat", 6)):
        toks = np.zeros((n, W), np.uint16)
        mask = np.zeros((n, W), np.uint8)
        seg = np.full((n, W), 255, np.uint8)
        for r in range(n):
            pos, s = 0, 0
            while True:
                words = " ".join(rng.choice(["robot", "cup", "table", "red", "move", "the"],
                                            size=rng.integers(20, 200)))
                text, spans = render_text([{"role": "user", "content": "Say: " + words[:40]},
                                           {"role": "assistant", "content": words}])
                enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
                ids = enc["input_ids"]
                if pos + len(ids) > W:
                    break
                m = [int(any(a <= o[0] < b for a, b in spans)) for o in enc["offset_mapping"]]
                toks[r, pos:pos + len(ids)] = ids
                mask[r, pos:pos + len(ids)] = m
                seg[r, pos:pos + len(ids)] = s
                pos, s = pos + len(ids), s + 1
        pre = f"{split}_000"
        for k, a in (("tokens", toks), ("mask", mask), ("seg", seg)):
            np.save(f"{assets}/sft/{pre}.{k}.npy", a)
        manifest[split].append(pre)
    with open(f"{assets}/sft/manifest.json", "w") as f:
        json.dump(manifest, f)


if not os.path.exists(f"{assets}/sft/manifest.json"):
    make_assets()
    print("made test assets in", assets)

ids = {t: tok.convert_tokens_to_ids(t) for t in ("<|image_pad|>", "<|vision_start|>",
                                                 "<|vision_end|>")}
cfg = ModelConfig(vocab_size=49216, block_size=BLOCK, embedding_size=256, sa_head_size=64,
                  num_attention_heads=4, kv_latent_size=64, rope_size=16, ff_hidden_size=1024,
                  num_hidden_layers=2, experts=4, active_experts=2, num_residual_streams=1,
                  non_linearity="SwiGLU", dropout=0.0, rope_fp32_positions=True,
                  rope_theta=100000.0, qk_norm=True)
llm = Model(cfg)
llm.apply(llm.weight_init)
vision = VisionTower(f"{assets}/siglip_tiny", f"{assets}/dino_tiny")
vision.gradient_checkpointing(True)
vlm = VLM(llm, vision, ids["<|image_pad|>"], ids["<|vision_start|>"],
          ids["<|vision_end|>"]).to(torch.bfloat16).to(dev)

# 1. Optimizer routing
from transformers import TrainingArguments  # noqa: E402

from vlm import VLMTrainer  # noqa: E402

targs = TrainingArguments(output_dir=f"{assets}/out", report_to="none", max_steps=1,
                          learning_rate=1e-4, weight_decay=0.0)
tr = VLMTrainer(model=vlm, args=targs, block_size=BLOCK, warmup_iters=1, last_decay_iter=10,
                muon_lr=2e-3, muon_weight_decay=0.0, encoder_lr=2e-5)
opt = tr.create_optimizer()
vis_ids = {id(p) for p in vlm.vision.parameters()}
for g in opt.param_groups:
    has_vis = any(id(p) in vis_ids for p in g["params"])
    if has_vis:
        assert g["algorithm"] == "adamw" and g["lr"] == 2e-5, g.keys()
        assert all(id(p) in vis_ids for p in g["params"])
n_routed = sum(len(g["params"]) for g in opt.param_groups)
n_train = sum(1 for p in vlm.parameters() if p.requires_grad)
assert n_routed == n_train, (n_routed, n_train)
print(f"1. optimizer: {n_train} trainable tensors routed; encoders in AdamW at 2e-5 only")

# 2. Text-only micro-batch: every trainable param still gets a gradient
text = TextWindows(f"{assets}/sft/manifest.json", "val_chat", BLOCK)
batch = {k: v.to(dev) for k, v in collate([next(iter(text))]).items()}
assert batch["pixel_values"].shape[0] == 0
vlm.train()
out = vlm(**batch)
out.loss.backward()
no_grad = [n for n, p in vlm.named_parameters() if p.requires_grad and p.grad is None]
assert not no_grad, no_grad[:5]
vg = max(p.grad.abs().max().item() for p in vlm.vision.parameters())
assert vg == 0.0, vg
print(f"2. text-only batch: loss {out.loss.item():.3f}, all params have grads "
      f"(vision/projector grads exactly 0)")
vlm.zero_grad(set_to_none=True)

# 3. Mixed stream: share of text windows
ds = VLMDataset([(f"{data}/recap558k/*.tar", 1.0), (f"{data}/refcoco/*.tar", 1.0)], tok,
                block_size=BLOCK, train=True, shuffle_buffer=20, max_images=8,
                text_manifest=f"{assets}/sft/manifest.json", text_frac=0.3)
it = iter(ds)
wins = [next(it) for _ in range(60)]
n_text = sum(w["pixel_values"].shape[0] == 0 for w in wins)
print(f"3. text replay: {n_text}/60 windows text-only (expected ~18)")
assert 6 <= n_text <= 32
img_win = next(w for w in wins if w["pixel_values"].shape[0] > 0)

# 4. Image batch, train step: vision grads now non-zero
batch = {k: v.to(dev) for k, v in collate([img_win]).items()}
torch.cuda.reset_peak_memory_stats()
out = vlm(**batch)
out.loss.backward()
vg = max(p.grad.abs().max().item() for p in vlm.vision.parameters() if p.grad is not None)
assert vg > 0
print(f"4. image batch ({batch['pixel_values'].shape[0]} images): loss {out.loss.item():.3f}, "
      f"vision grad max {vg:.2e}, peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")

# 5. Save/load round trip of the full trainable state
tr._save(f"{assets}/out/ckpt")
from safetensors.torch import load_file  # noqa: E402

sd = load_file(f"{assets}/out/ckpt/vlm_trainable.safetensors")
assert "llm.lm_head.weight" not in sd and "llm.tok_emb_table.weight" in sd
assert any(k.startswith("vision.siglip.") for k in sd)
llm2 = Model(cfg)
vlm2 = VLM(llm2, VisionTower(f"{assets}/siglip_tiny", f"{assets}/dino_tiny"),
           ids["<|image_pad|>"], ids["<|vision_start|>"], ids["<|vision_end|>"]).to(torch.bfloat16)
missing, unexpected = vlm2.load_state_dict(sd, strict=False)
# rotary freqs: a non-trained parameter rebuilt from the config
assert not unexpected and set(missing) <= {"llm.lm_head.weight", "llm.rotary_emb.freqs"}, missing
assert vlm2.llm.lm_head.weight is vlm2.llm.tok_emb_table.weight
assert torch.equal(vlm2.llm.lm_head.weight, vlm.llm.tok_emb_table.weight.cpu())
print(f"5. save/load: {len(sd)} tensors, lm_head re-tied, weights equal")
print("all ok")
