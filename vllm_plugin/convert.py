"""Make a vLLM model folder from a training checkpoint (model.Model).

    python vllm_plugin/convert.py <checkpoint dir> <out dir> [--tokenizer tokenizer/]

Writes config.json (model type `modern_mla_moe`), generation_config.json
and the tokenizer files, and symlinks model.safetensors: the plugin's
load_weights reads the training names directly.
"""
import argparse
import json
import os
import shutil

p = argparse.ArgumentParser()
p.add_argument("ckpt")
p.add_argument("out")
p.add_argument("--tokenizer", default=os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "tokenizer"))
args = p.parse_args()

with open(os.path.join(args.ckpt, "config.json")) as f:
    src = json.load(f)
unsupported = {
    "n_future_tokens": 1, "num_residual_streams": 1, "matryoshka_fracs": [1.0],
    "qk_norm": True, "rope_fp32_positions": True, "non_linearity": "SwiGLU",
}
for k, v in unsupported.items():
    if src.get(k, v) != v:
        raise SystemExit(f"{k}={src.get(k)} is not supported (needs {v})")
if src["experts"] <= 1:
    raise SystemExit("dense FFN checkpoints are not supported yet")

ff = src["ff_hidden_size"]
if not src.get("ff_hidden_exact", False):  # SwiGLU 2/3 rule, rounded up to 256
    ff = (2 * ff // 3 + 255) // 256 * 256

cfg = {
    "architectures": ["ModernForCausalLM"],
    "model_type": "modern_mla_moe",
    "vocab_size": src["vocab_size"],
    "hidden_size": src["embedding_size"],
    "num_hidden_layers": src["num_hidden_layers"],
    "num_attention_heads": src["num_attention_heads"],
    "head_dim": src["sa_head_size"],
    "qk_rope_head_dim": src["rope_size"],
    "latent_dim": src["kv_latent_size"],
    "n_routed_experts": src["experts"],
    "num_experts_per_tok": src["active_experts"],
    "moe_intermediate_size": ff,
    "max_position_embeddings": src["block_size"],
    "rope_theta": src.get("rope_theta", 10000.0),
    "tie_word_embeddings": True,
    "torch_dtype": "bfloat16",
    "bos_token_id": None,
    "eos_token_id": src.get("eos_token_id", 0),
}
os.makedirs(args.out, exist_ok=True)
with open(os.path.join(args.out, "config.json"), "w") as f:
    json.dump(cfg, f, indent=2)
gen = os.path.join(args.ckpt, "generation_config.json")
if os.path.exists(gen):
    shutil.copy(gen, args.out)
for f in os.listdir(args.tokenizer):
    shutil.copy(os.path.join(args.tokenizer, f), args.out)
dst = os.path.join(args.out, "model.safetensors")
if not os.path.exists(dst):
    os.symlink(os.path.abspath(os.path.join(args.ckpt, "model.safetensors")), dst)
print(json.dumps(cfg, indent=2))
