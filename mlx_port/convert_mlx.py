"""Make an MLX (mlx-lm) model folder from a training checkpoint or from a
quantize_nvfp4.py export. Runs with MLX only (no torch):

    python mlx_port/convert_mlx.py <training ckpt> <out>                  # bf16
    python mlx_port/convert_mlx.py <training ckpt> <out> --mode mxfp4     # MXFP4 via mx.quantize
    python mlx_port/convert_mlx.py <mxfp4 export> <out>                   # MXFP4 from quantize_mxfp4.py
    python mlx_port/convert_mlx.py <NVFP4 W4A16 export> <out>             # NVFP4, same codes and scales

Writes config.json (`model_file: modern_mlx.py`, so mlx-lm needs
--trust-remote-code), model.safetensors, the tokenizer files and a copy
of modern_mlx.py.

NVFP4: the export's packed codes (uint8, element 2j in the low nibble)
are MLX's uint32 layout as they are (8 codes per word, lowest bits first),
the FP8 block scales are reinterpreted as uint8, and the compressed-tensors
global scale (448 * 6 / amax) becomes MLX's amax form.
"""
import argparse
import json
import os
import shutil
import sys

import mlx.core as mx

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "vllm_plugin"))
sys.path.insert(0, HERE)
from convert import DEFAULT_TOKENIZER, build_config  # noqa: E402

FP4_FP8_MAX = 448.0 * 6.0


def _u8(a: mx.array) -> mx.array:
    """FP8 scales as raw bytes (mx.load may give uint8 or a float8 type)."""
    return a if a.dtype == mx.uint8 else a.view(mx.uint8)


def convert(src: str, out: str, mode: str | None, tokenizer: str) -> dict:
    with open(os.path.join(src, "config.json")) as f:
        src_cfg = json.load(f)
    if src_cfg.get("model_type") == "modern_mla_moe":  # an NVFP4 / MXFP4 export
        cfg = {k: v for k, v in src_cfg.items() if k != "quantization_config"}
        qc = src_cfg.get("quantization_config")
        src_mode = None
        if qc is not None:
            fmt = qc.get("format", "")
            src_mode = {"nvfp4-pack-quantized": "nvfp4",
                        "mxfp4-pack-quantized": "mxfp4"}.get(fmt)
            if src_mode is None:
                raise SystemExit(f"unsupported export format {fmt!r}")
            groups = qc.get("config_groups", {})
            if any(g.get("input_activations") for g in groups.values()):
                print("note: W4A4 export; MLX runs it with bf16 activations (W4A16)")
        if mode is not None and mode != src_mode:
            raise SystemExit(f"--mode {mode} doesn't match the export ({src_mode})")
        mode = src_mode
    else:
        cfg = build_config(src)
        src_mode = None
    cfg.pop("kv_cache_fp8", None)
    cfg["architectures"] = ["Model"]
    cfg["model_file"] = "modern_mlx.py"
    cfg["modern_quant"] = mode

    w = mx.load(os.path.join(src, "model.safetensors"))
    H, D, R = cfg["num_attention_heads"], cfg["head_dim"], cfg["qk_rope_head_dim"]
    N, Lat, F = D - R, cfg["latent_dim"], cfg["moe_intermediate_size"]
    o: dict[str, mx.array] = {}

    def fp4(dst: str, base: str, split: tuple[int, int] | None = None) -> None:
        """Quantized matrix `base` (training name without .weight) -> MLX
        QLinear / QuantizedSwitchLinear parts at `dst` (or two at dst[0],
        dst[1], splitting the output rows at `split[0]`)."""
        if src_mode is not None:  # already quantized by our exporter
            packed = w[base + "_packed" if base.endswith("_weight") else base + ".weight_packed"]
            sname = base + "_scale" if base.endswith("_weight") else base + ".weight_scale"
            gname = (base + "_global_scale" if base.endswith("_weight")
                     else base + ".weight_global_scale")
            q = packed.view(mx.uint32)
            s = _u8(w[sname])
            g = None
            if mode == "nvfp4":  # [1] for a matrix, [E] for an expert stack
                g = FP4_FP8_MAX / w[gname].astype(mx.float32)
                if packed.ndim == 2:
                    g = g.reshape(())
        else:
            full = w[base if base.endswith("_weight") else base + ".weight"]
            if mode == "nvfp4":
                raise SystemExit("NVFP4 needs quantize_nvfp4.py --a16 (MSE block scales); "
                                 "convert that export")
            q, s = mx.quantize(full, group_size=32, bits=4, mode=mode)
            g = None
        parts = [(dst, slice(None))] if split is None else \
            [(dst[0], slice(0, split[0])), (dst[1], slice(split[0], None))]
        for name, rows in parts:
            o[f"{name}.weight"] = q[..., rows, :]
            o[f"{name}.scales"] = s[..., rows, :]
            if g is not None:
                o[f"{name}.global_scale"] = g

    def dense(dst: str, base: str, split=None) -> None:
        full = w[base if base.endswith("_weight") else base + ".weight"]
        if split is None:
            o[f"{dst}.weight"] = full
        else:
            o[f"{dst[0]}.weight"] = full[..., :split[0], :]
            o[f"{dst[1]}.weight"] = full[..., split[0]:, :]

    put = dense if mode is None else fp4
    o["model.embed_tokens.weight"] = w["tok_emb_table.weight"]
    o["model.norm.weight"] = w["rms_norm_f.weight"]
    o["model.rope_freqs"] = w["rotary_emb.freqs"].astype(mx.float32)
    o["lm_head_bias"] = w["lm_head.bias"]
    for i in range(cfg["num_hidden_layers"]):
        s, d = f"layers.{i}.", f"model.layers.{i}."
        o[d + "input_layernorm.weight"] = w[s + "rms_norm1.weight"]
        o[d + "post_attention_layernorm.weight"] = w[s + "rms_norm2.weight"]
        o[d + "self_attn.q_norm"] = w[s + "sa_heads.q_norm.weight"]
        o[d + "self_attn.k_norm"] = w[s + "sa_heads.k_norm.weight"]
        o[d + "self_attn.k_up"] = w[s + "sa_heads.k_up.weight"].reshape(H, N, Lat)
        o[d + "self_attn.v_up"] = w[s + "sa_heads.v_up.weight"].reshape(H, D, Lat)
        o[d + "mlp.gate.weight"] = w[s + "ffn.router.weight"]
        put(d + "self_attn.q_proj", s + "sa_heads.q_proj")
        put(d + "self_attn.kv_a_proj", s + "sa_heads.kv_down")
        put(d + "self_attn.o_proj", s + "sa_heads.proj")
        put((d + "mlp.switch_mlp.gate_proj", d + "mlp.switch_mlp.up_proj"),
            s + "ffn.gate_up_weight", split=(F, F))
        put(d + "mlp.switch_mlp.down_proj", s + "ffn.down_weight")

    os.makedirs(out, exist_ok=True)
    mx.save_safetensors(os.path.join(out, "model.safetensors"), o,
                        metadata={"format": "mlx"})
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)
    shutil.copy(os.path.join(HERE, "modern_mlx.py"), out)
    gen = os.path.join(src, "generation_config.json")
    if os.path.exists(gen):
        shutil.copy(gen, out)
    tok_src = tokenizer if os.path.isdir(tokenizer) else src
    for f in os.listdir(tok_src):
        if f.startswith("tokenizer") or f in ("special_tokens_map.json", "vocab.json",
                                              "merges.txt"):
            shutil.copy(os.path.join(tok_src, f), out)
    return cfg


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("src")
    p.add_argument("out")
    p.add_argument("--mode", choices=["mxfp4"], default=None,
                   help="quantize a bf16 training checkpoint with mx.quantize")
    p.add_argument("--tokenizer", default=DEFAULT_TOKENIZER)
    a = p.parse_args()
    print(json.dumps(convert(a.src, a.out, a.mode, a.tokenizer), indent=2))
