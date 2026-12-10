"""Make a vLLM model folder from a training checkpoint (model.Model).

    python vllm_plugin/convert.py <checkpoint dir> <out dir> [--tokenizer tokenizer/] [--fp8-kv]

Writes config.json (model type `modern_mla_moe`), generation_config.json
and the tokenizer files, and symlinks model.safetensors (--fp8-kv: FP8 KV
cache, modern_vllm/fp8_cache.py): the plugin's
load_weights reads the training names directly. quantize_nvfp4.py uses
the same functions but writes its own (quantized) model.safetensors.
"""
import argparse
import json
import os
import shutil

DEFAULT_TOKENIZER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                                 "tokenizer")


def build_config(ckpt: str) -> dict:
    """config.json for the plugin, from the training checkpoint's config.
    Raises SystemExit for architectures the plugin doesn't implement."""
    with open(os.path.join(ckpt, "config.json")) as f:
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

    return {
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


def write_folder(ckpt: str, out: str, cfg: dict, tokenizer: str = DEFAULT_TOKENIZER,
                 link_weights: bool = True) -> None:
    """config.json, generation_config.json and tokenizer files in `out`;
    with link_weights, also a symlink to the checkpoint's safetensors."""
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)
    for f in os.listdir(tokenizer):
        shutil.copy(os.path.join(tokenizer, f), out)
    # Chat turns end with <|im_end|>; checkpoints only list <|endoftext|> as EOS, so
    # without this a chat request runs to max_tokens (vLLM stops on generation_config's
    # eos_token_id list).
    gen_cfg = {}
    gen = os.path.join(ckpt, "generation_config.json")
    if os.path.exists(gen):
        with open(gen) as f:
            gen_cfg = json.load(f)
    with open(os.path.join(tokenizer, "tokenizer.json")) as f:
        ids = {t["content"]: t["id"] for t in json.load(f)["added_tokens"]}
    eos = gen_cfg.get("eos_token_id", cfg.get("eos_token_id", 0))
    eos = eos if isinstance(eos, list) else [eos]
    gen_cfg["eos_token_id"] = [ids[t] for t in ("<|im_end|>", "<|endoftext|>") if t in ids] + \
        [e for e in eos if e not in ids.values()]
    with open(os.path.join(out, "generation_config.json"), "w") as f:
        json.dump(gen_cfg, f, indent=2)
    dst = os.path.join(out, "model.safetensors")
    if link_weights and not os.path.exists(dst):
        os.symlink(os.path.abspath(os.path.join(ckpt, "model.safetensors")), dst)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("ckpt")
    p.add_argument("out")
    p.add_argument("--tokenizer", default=DEFAULT_TOKENIZER)
    p.add_argument("--fp8-kv", action="store_true", help="FP8 KV cache")
    args = p.parse_args()
    cfg = build_config(args.ckpt)
    if args.fp8_kv:
        cfg["kv_cache_fp8"] = True
    write_folder(args.ckpt, args.out, cfg, args.tokenizer)
    print(json.dumps(cfg, indent=2))
