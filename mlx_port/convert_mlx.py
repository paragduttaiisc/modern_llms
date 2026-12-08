"""Make an MLX (mlx-lm) model folder from a training checkpoint and/or a
quantize_nvfp4.py export. Runs with MLX only (no torch):

    python mlx_port/convert_mlx.py <training ckpt> <out>                      # bf16
    python mlx_port/convert_mlx.py <NVFP4 / MXFP4 export> <out>               # that format, codes reused
    python mlx_port/convert_mlx.py <training ckpt> <out> --attn affine:8:64 \\
        --experts nvfp4 --export <NVFP4 export> --embed affine:8:64           # mixed

Per component (`--attn`: q_proj / kv_down / output projection; `--experts`:
every expert matrix; `--embed`: the tied embedding / unembedding), a format
`MODE[:BITS[:GROUP]]`:
  * bf16 (no quantization);
  * affine:B:G (MLX's integer format: B bits, a bf16 scale and bias per G
    weights; B in 2..8), mxfp8, mxfp4: quantized here with mx.quantize
    (round to nearest);
  * nvfp4, mxfp4-export: taken from `--export` (quantize_nvfp4.py, with its
    error-minimizing block scales; NVFP4 can't come from mx.quantize here,
    which has no MSE scales and a different global-scale rule).
The embedding takes affine or mxfp8 only. A source that is itself an export
defaults to its format for attention and experts (and W4A4 exports keep
their activation scales). `--fp8-kv`: FP8 (mxfp8) latent cache.

NVFP4 / MXFP4 exports: the packed codes (uint8, element 2j in the low
nibble) are MLX's uint32 layout as they are, the FP8 / E8M0 block scales are
reinterpreted as uint8, and the compressed-tensors global scale
(448 * 6 / amax) becomes MLX's amax form, as do a W4A4 export's calibrated
input scales.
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
EXPORT_FORMATS = {"nvfp4-pack-quantized": "nvfp4", "mxfp4-pack-quantized": "mxfp4"}


def parse_spec(s: str | None) -> dict | None:
    """'bf16' -> None; 'affine:4:64' / 'mxfp8' / 'nvfp4' / 'mxfp4-export'
    -> {"mode", "bits", "group_size", "from_export"}."""
    if s is None or s == "bf16":
        return None
    parts = s.split(":")
    mode = parts[0]
    from_export = mode in ("nvfp4", "mxfp4-export")
    mode = mode.removesuffix("-export")
    defaults = {"affine": (4, 64), "mxfp8": (8, 32), "mxfp4": (4, 32), "nvfp4": (4, 16)}
    if mode not in defaults:
        raise SystemExit(f"unknown format {s!r}")
    bits = int(parts[1]) if len(parts) > 1 else defaults[mode][0]
    group = int(parts[2]) if len(parts) > 2 else defaults[mode][1]
    return {"mode": mode, "bits": bits, "group_size": group, "from_export": from_export}


def _u8(a: mx.array) -> mx.array:
    """FP8 / E8M0 scales as raw bytes (mx.load may give uint8 or a float8 type)."""
    return a if a.dtype == mx.uint8 else a.view(mx.uint8)


def _export_info(path: str) -> tuple[str, bool]:
    """(format, has activation scales) of a quantize_nvfp4.py export."""
    with open(os.path.join(path, "config.json")) as f:
        cfg = json.load(f)
    qc = cfg.get("quantization_config") or {}
    fmt = EXPORT_FORMATS.get(qc.get("format", ""))
    if fmt is None:
        raise SystemExit(f"{path}: not an NVFP4 / MXFP4 export")
    groups = qc.get("config_groups", {}).values()
    return fmt, any(g.get("input_activations") for g in groups)


def convert(src: str, out: str, attn: str | None, experts: str | None,
            embed: str | None, export: str | None, tokenizer: str,
            fp8_kv: bool = False) -> dict:
    with open(os.path.join(src, "config.json")) as f:
        src_cfg = json.load(f)
    act_quant = False
    if src_cfg.get("model_type") == "modern_mla_moe":  # an export: its format by default
        export = export or src
        fmt, act_quant = _export_info(src)
        default = "nvfp4" if fmt == "nvfp4" else "mxfp4-export"
        attn, experts = attn or default, experts or default
        cfg = {k: v for k, v in src_cfg.items() if k != "quantization_config"}
    else:
        cfg = build_config(src)
    specs = {"attn": parse_spec(attn), "experts": parse_spec(experts),
             "embed": parse_spec(embed)}
    if specs["embed"] is not None and specs["embed"]["mode"] not in ("affine", "mxfp8"):
        raise SystemExit("--embed takes affine or mxfp8")
    if any(s and s["from_export"] for s in specs.values()):
        if export is None:
            raise SystemExit("nvfp4 / mxfp4-export need --export <quantize_nvfp4.py folder>")
        exp_fmt, exp_act = _export_info(export)
        for k, s in specs.items():
            if s and s["from_export"] and s["mode"] != exp_fmt:
                raise SystemExit(f"--{k} {s['mode']} but {export} is {exp_fmt}")
        act_quant = act_quant and exp_act
    if act_quant and not all(s and s["from_export"] for s in (specs["attn"], specs["experts"])):
        act_quant = False  # W4A4 only when both come from the W4A4 export
    w = mx.load(os.path.join(src, "model.safetensors"))
    we = mx.load(os.path.join(export, "model.safetensors")) if export else {}

    # vLLM's FP8 layout isn't MLX's; the MLX cache uses mxfp8 (modern_mlx.py)
    cfg["kv_cache_fp8"] = fp8_kv or bool(cfg.get("kv_cache_fp8", False))
    cfg["modern_act_quant"] = act_quant
    cfg["modern_quant"] = {k: None if s is None else
                           {kk: s[kk] for kk in ("mode", "bits", "group_size")}
                           for k, s in specs.items()}
    cfg["architectures"] = ["Model"]
    cfg["model_file"] = "modern_mlx.py"

    H, D, R = cfg["num_attention_heads"], cfg["head_dim"], cfg["qk_rope_head_dim"]
    N, Lat, F = D - R, cfg["latent_dim"], cfg["moe_intermediate_size"]
    o: dict[str, mx.array] = {}

    def full_weight(base: str) -> mx.array:
        name = base if base.endswith("_weight") else base + ".weight"
        if name not in w:
            raise SystemExit(f"{src} has no bf16 {name}: give the training checkpoint "
                             "as the source and the export as --export")
        return w[name]

    def put(spec: dict | None, dst, base: str, split: int | None = None) -> None:
        """Matrix `base` (training name without .weight) -> MLX params at
        `dst` (or dst[0] / dst[1], splitting output rows at `split`)."""
        parts = [(dst, slice(None))] if split is None else \
            [(dst[0], slice(0, split)), (dst[1], slice(split, None))]
        if spec is None:
            full = full_weight(base)
            for name, rows in parts:
                o[f"{name}.weight"] = full[..., rows, :]
            return
        b = g = gx = None
        if spec["from_export"]:
            sfx = "_" if base.endswith("_weight") else ".weight_"
            q = we[base + sfx + "packed"].view(mx.uint32)
            s = _u8(we[base + sfx + "scale"])
            if spec["mode"] == "nvfp4":  # [1] for a matrix, [E] for an expert stack
                g = FP4_FP8_MAX / we[base + sfx + "global_scale"].astype(mx.float32)
                if q.ndim == 2:
                    g = g.reshape(())
            if act_quant:  # W4A4: calibrated input scale, one per tensor / layer
                xname = (base.removesuffix("_weight") + "_input_global_scale"
                         if base.endswith("_weight") else base + ".input_global_scale")
                gx = (FP4_FP8_MAX / we[xname].astype(mx.float32)).reshape(-1)[0]
        else:
            qs = mx.quantize(full_weight(base), group_size=spec["group_size"],
                             bits=spec["bits"], mode=spec["mode"])
            q, s = qs[0], qs[1]
            b = qs[2] if len(qs) > 2 else None
        for name, rows in parts:
            o[f"{name}.weight"] = q[..., rows, :]
            o[f"{name}.scales"] = s[..., rows, :]
            if b is not None:
                o[f"{name}.biases"] = b[..., rows, :]
            if g is not None:
                o[f"{name}.global_scale"] = g
            if gx is not None:
                o[f"{name}.input_global_scale"] = gx

    def src_tensor(name: str) -> mx.array:
        return w[name] if name in w else we[name]

    emb = src_tensor("tok_emb_table.weight")
    if specs["embed"] is None:
        o["model.embed_tokens.weight"] = emb
    else:
        e = specs["embed"]
        qs = mx.quantize(emb, group_size=e["group_size"], bits=e["bits"], mode=e["mode"])
        o["model.embed_tokens.weight"], o["model.embed_tokens.scales"] = qs[0], qs[1]
        if len(qs) > 2:
            o["model.embed_tokens.biases"] = qs[2]
    o["model.norm.weight"] = src_tensor("rms_norm_f.weight")
    o["model.rope_freqs"] = src_tensor("rotary_emb.freqs").astype(mx.float32)
    o["lm_head_bias"] = src_tensor("lm_head.bias")
    for i in range(cfg["num_hidden_layers"]):
        s, d = f"layers.{i}.", f"model.layers.{i}."
        o[d + "input_layernorm.weight"] = src_tensor(s + "rms_norm1.weight")
        o[d + "post_attention_layernorm.weight"] = src_tensor(s + "rms_norm2.weight")
        o[d + "self_attn.q_norm"] = src_tensor(s + "sa_heads.q_norm.weight")
        o[d + "self_attn.k_norm"] = src_tensor(s + "sa_heads.k_norm.weight")
        o[d + "self_attn.k_up"] = src_tensor(s + "sa_heads.k_up.weight").reshape(H, N, Lat)
        o[d + "self_attn.v_up"] = src_tensor(s + "sa_heads.v_up.weight").reshape(H, D, Lat)
        o[d + "mlp.gate.weight"] = src_tensor(s + "ffn.router.weight")
        put(specs["attn"], d + "self_attn.q_proj", s + "sa_heads.q_proj")
        put(specs["attn"], d + "self_attn.kv_a_proj", s + "sa_heads.kv_down")
        put(specs["attn"], d + "self_attn.o_proj", s + "sa_heads.proj")
        put(specs["experts"], (d + "mlp.switch_mlp.gate_proj", d + "mlp.switch_mlp.up_proj"),
            s + "ffn.gate_up_weight", split=F)
        put(specs["experts"], d + "mlp.switch_mlp.down_proj", s + "ffn.down_weight")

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
    p.add_argument("src", help="training checkpoint, or a quantize_nvfp4.py export")
    p.add_argument("out")
    p.add_argument("--attn", help="format of the attention projections (default bf16)")
    p.add_argument("--experts", help="format of the expert matrices (default bf16)")
    p.add_argument("--embed", help="format of the tied embedding (default bf16)")
    p.add_argument("--export", help="quantize_nvfp4.py folder for nvfp4 / mxfp4-export")
    p.add_argument("--tokenizer", default=DEFAULT_TOKENIZER)
    p.add_argument("--fp8-kv", action="store_true", help="FP8 (mxfp8) latent cache")
    a = p.parse_args()
    print(json.dumps(convert(a.src, a.out, a.attn, a.experts, a.embed, a.export,
                             a.tokenizer, a.fp8_kv), indent=2))
