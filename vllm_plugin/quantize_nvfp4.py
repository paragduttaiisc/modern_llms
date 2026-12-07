"""Quantize a training checkpoint (model.Model) to NVFP4 for the vLLM plugin.

    python vllm_plugin/quantize_nvfp4.py <ckpt> <out dir> --calib <shard prefix> [--a16]
    python vllm_plugin/quantize_nvfp4.py <ckpt> <out dir> --mxfp4      # MXFP4 for MLX

What is quantized (about 96% of the parameters): the attention q_proj,
kv_down and output projection, and every expert's gate/up and down
matrices. What stays bf16: the tied embedding / unembedding and its bias,
the routers, the norms, k_up / v_up (vLLM's kv_b_proj, which the MLA
absorption reads directly), and the RoPE frequencies.

Weights: one fp32 global scale per matrix (per expert for the MoE; gate
and up share one, as vLLM's fused w13 requires), FP8 scales per 16 inputs,
round-to-nearest-even. Each block's FP8 scale is chosen by squared error
among shrunk versions of the max-based one (`--no-mse`: max-based only);
on the stage 2 model that cut the W4A16 loss increase by 20-40% and the
W4A4 one by 10-25%. `--norms` applies norm_tweak.py's tuned gains before
calibrating. Activations (W4A4, the default): one global scale per
quantization point, from the max |x| over the calibration conversations:
the attention input (shared by q_proj and kv_down), the attention output,
the MoE input and the SwiGLU output (shared by all experts of a layer).
`--a16` writes weight-only NVFP4 (bf16 activations) instead.

Output: a vLLM model folder (convert.py's config + tokenizer) whose
model.safetensors holds the quantized tensors under the training names
with compressed-tensors suffixes (`weight_packed`, `weight_scale`,
`weight_global_scale`, `input_global_scale`), and a compressed-tensors
`quantization_config` in config.json.

`--mxfp4` writes MXFP4 weights instead (modern_vllm/mxfp4.py: E8M0 scale
per 32 inputs, no global scale, MSE-chosen exponents unless --no-mse),
the same tensors under the same names without `weight_global_scale`, for
mlx_port/convert_mlx.py (vLLM doesn't load it).

QuantHooks is also the accuracy simulation (tests/sim_accuracy.py): it
runs the training model with the quantized weights dequantized on the fly
and, for W4A4, the activations quantized-dequantized at the same points.
"""
import argparse
import functools
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(HERE, "..")
sys.path[:0] = [REPO, HERE]

from convert import DEFAULT_TOKENIZER, build_config, write_folder  # noqa: E402
from modern_vllm import nvfp4  # noqa: E402

ATTN_WEIGHTS = {"q_proj": "attn_in", "kv_down": "attn_in", "proj": "attn_out"}
MOE_WEIGHTS = {"gate_up_weight": "moe_in", "down_weight": "moe_mid"}


def conversations(prefix: str, n: int, max_len: int = 2048, min_len: int = 16,
                  seed: int = 0):
    """Up to n single conversations from a packed SFT shard
    (`<prefix>.{tokens,mask,seg}.npy`), in a seeded random window order.
    Yields (tokens int64 [T], loss mask bool [T]); mask[t] says whether
    token t is a training target (predicted from position t - 1)."""
    tok = np.load(prefix + ".tokens.npy", mmap_mode="r")
    seg = np.load(prefix + ".seg.npy", mmap_mode="r")
    msk = np.load(prefix + ".mask.npy", mmap_mode="r")
    pad = 255
    out = 0
    for w in np.random.default_rng(seed).permutation(len(tok)):
        s = np.asarray(seg[w])
        starts = np.flatnonzero(np.r_[True, s[1:] != s[:-1]])
        ends = np.r_[starts[1:], len(s)]
        for a, b in zip(starts, ends, strict=True):
            if s[a] == pad or b - a < min_len:
                continue
            b = min(b, a + max_len)
            m = np.asarray(msk[w, a:b]).astype(bool)
            if not m[1:].any():
                continue
            yield (torch.from_numpy(np.asarray(tok[w, a:b]).astype(np.int64)),
                   torch.from_numpy(m))
            out += 1
            if out >= n:
                return


class _FShim:
    """Stands in for torch.nn.functional inside model.attention, so the
    projections' F.linear calls (on weight slices, not module calls) can be
    observed and replaced."""

    def __init__(self, hooks: "QuantHooks"):
        self._hooks = hooks

    def __getattr__(self, name):
        return getattr(F, name)

    def linear(self, x, w, b=None):
        return self._hooks.linear(x, w, b)


class QuantHooks:
    """Attach to a model.Model. mode: "off" (plain bf16), "calib" (record
    activation max |x| per quantization point), "w4a16" / "w4a4" (run with
    the NVFP4 weights in self.qw and, for w4a4, fake-quantized activations)."""

    def __init__(self, model):
        import model.attention as attention_module
        from model.feed_forward import MoE
        self.model = model
        self.mode = "off"
        self.amax: dict[str, torch.Tensor] = {}
        self.act_gs: dict[str, torch.Tensor] = {}
        self.qw: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        # Other weight formats for comparison (already dequantized, bf16);
        # `use_alt` selects one in place of the NVFP4 weights
        self.alt: dict[str, dict[str, torch.Tensor]] = {}
        self.use_alt: str | None = None
        self._MoE = MoE
        self._lin: dict[tuple[int, tuple[int, ...]], tuple[str, str]] = {}
        for i, blk in enumerate(model.layers):
            for name, point in ATTN_WEIGHTS.items():
                w = getattr(blk.sa_heads, name).weight
                self._lin[(w.data_ptr(), tuple(w.shape))] = (
                    f"layers.{i}.sa_heads.{name}", f"layers.{i}.{point}")
            assert isinstance(blk.ffn, MoE), "dense FFN layers are not supported"
            blk.ffn._grouped_mm = functools.partial(self._grouped_mm, i, blk.ffn)
        attention_module.F = _FShim(self)  # pyright: ignore[reportAttributeAccessIssue]

    def _observe(self, point: str, x: torch.Tensor) -> None:
        m = x.detach().abs().amax().float()
        self.amax[point] = torch.maximum(self.amax[point], m) if point in self.amax else m

    def _act(self, point: str, x: torch.Tensor) -> torch.Tensor:
        if self.mode == "calib":
            self._observe(point, x)
        elif self.mode == "w4a4":
            q = nvfp4.fake_quant(x, self.act_gs[point])
            # straight-through gradient when training (norm_tweak.py)
            x = x + (q - x).detach() if torch.is_grad_enabled() else q
        return x

    def _weight(self, key: str, dtype: torch.dtype) -> torch.Tensor:
        if self.use_alt is not None:
            return self.alt[self.use_alt][key].to(dtype)
        packed, scale, gs = self.qw[key]
        return nvfp4.dequantize(packed, scale, gs.view(*gs.shape, 1, 1)
                                if gs.dim() else gs, dtype)

    def linear(self, x, w, b=None):
        hit = self._lin.get((w.data_ptr(), tuple(w.shape)))
        if hit is None or self.mode == "off":
            return F.linear(x, w, b)
        key, point = hit
        x = self._act(point, x)
        if self.mode != "calib":
            w = self._weight(key, x.dtype)
        return F.linear(x, w, b)

    def _grouped_mm(self, i, moe, x, weight, offsets):
        if self.mode == "off":
            return self._MoE._grouped_mm(x, weight, offsets)
        name = "gate_up_weight" if weight.shape[-2] == moe.n_embed else "down_weight"
        x = self._act(f"layers.{i}.{MOE_WEIGHTS[name]}", x)
        if self.mode != "calib":
            weight = self._weight(f"layers.{i}.ffn.{name}", torch.bfloat16).transpose(-1, -2)
        return self._MoE._grouped_mm(x, weight, offsets)

    def quantize_weights(self, store: str | None = None, mse: bool = False) -> None:
        """NVFP4 copies of every quantized weight (originals untouched),
        kept on `store` (default: the weight's device). One expert at a
        time, so the fp32 temporaries stay small."""
        def put(t: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
                ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            a, b, c = (x.to(store) if store else x for x in t)
            return a, b, c
        for i, blk in enumerate(self.model.layers):
            for name in ATTN_WEIGHTS:
                w = getattr(blk.sa_heads, name).weight.detach()
                self.qw[f"layers.{i}.sa_heads.{name}"] = put(nvfp4.quantize(w, mse=mse))
            for name in MOE_WEIGHTS:
                w = getattr(blk.ffn, name).detach()  # [E, out, in]
                parts = [put(nvfp4.quantize(w[e], mse=mse)) for e in range(w.shape[0])]
                self.qw[f"layers.{i}.ffn.{name}"] = (
                    torch.stack([p[0] for p in parts]), torch.stack([p[1] for p in parts]),
                    torch.stack([p[2] for p in parts]))

    def quantize_int4(self, name: str, sym: bool, mse: bool, group: int = 128) -> None:
        """INT4 (groups of `group`) quantize-dequantized copies of the same
        weights, as alternative set `name` (see modern_vllm/int4.py)."""
        from modern_vllm import int4
        out: dict[str, torch.Tensor] = {}
        for i, blk in enumerate(self.model.layers):
            for w_name in ATTN_WEIGHTS:
                w = getattr(blk.sa_heads, w_name).weight.detach()
                out[f"layers.{i}.sa_heads.{w_name}"] = int4.qdq(w, group, sym, mse)
            for w_name in MOE_WEIGHTS:
                w = getattr(blk.ffn, w_name).detach()
                out[f"layers.{i}.ffn.{w_name}"] = torch.stack(
                    [int4.qdq(w[e], group, sym, mse) for e in range(w.shape[0])])
        self.alt[name] = out

    def quantize_mxfp4(self, name: str, mse: bool) -> None:
        """MXFP4 (MLX's format, modern_vllm/mxfp4.py) quantize-dequantized
        copies of the same weights, as alternative set `name`."""
        from modern_vllm import mxfp4
        out: dict[str, torch.Tensor] = {}
        for i, blk in enumerate(self.model.layers):
            for w_name in ATTN_WEIGHTS:
                w = getattr(blk.sa_heads, w_name).weight.detach()
                out[f"layers.{i}.sa_heads.{w_name}"] = mxfp4.qdq(w, mse)
            for w_name in MOE_WEIGHTS:
                w = getattr(blk.ffn, w_name).detach()
                out[f"layers.{i}.ffn.{w_name}"] = torch.stack(
                    [mxfp4.qdq(w[e], mse) for e in range(w.shape[0])])
        self.alt[name] = out

    def set_activation_scales(self) -> None:
        self.act_gs = {k: nvfp4.global_scale_from_amax(v) for k, v in self.amax.items()}

    def load_export(self, path: str) -> None:
        """Use the NVFP4 tensors and activation scales of an exported
        model.safetensors instead of quantizing (to simulate exactly what
        vLLM loads)."""
        from safetensors.torch import load_file
        dev = next(self.model.parameters()).device
        t = load_file(path, device=str(dev))
        for i in range(len(self.model.layers)):
            for name, point in ATTN_WEIGHTS.items():
                base = f"layers.{i}.sa_heads.{name}"
                self.qw[base] = (t[base + ".weight_packed"], t[base + ".weight_scale"],
                                 t[base + ".weight_global_scale"][0])
                if base + ".input_global_scale" in t:
                    self.act_gs[f"layers.{i}.{point}"] = t[base + ".input_global_scale"][0]
            for name, point in MOE_WEIGHTS.items():
                stem = f"layers.{i}.ffn.{name.removesuffix('_weight')}"
                self.qw[f"layers.{i}.ffn.{name}"] = (
                    t[stem + "_weight_packed"], t[stem + "_weight_scale"],
                    t[stem + "_weight_global_scale"])
                if stem + "_input_global_scale" in t:
                    self.act_gs[f"layers.{i}.{point}"] = t[stem + "_input_global_scale"][0]


@torch.no_grad()
def calibrate(hooks: QuantHooks, convs) -> int:
    hooks.mode = "calib"
    dev = next(hooks.model.parameters()).device
    n_tok = 0
    for ids, _ in convs:
        hooks.model(ids[None].to(dev))
        n_tok += len(ids)
    hooks.mode = "off"
    hooks.set_activation_scales()
    return n_tok


@torch.no_grad()
def load_norms(model, path: str) -> dict[str, torch.Tensor]:
    """Overwrite parameters with norm_tweak.py's tuned tensors; returns the
    original values."""
    from safetensors.torch import load_file
    params = dict(model.named_parameters())
    orig = {}
    for n, v in load_file(path).items():
        orig[n] = params[n].detach().clone()
        params[n].copy_(v)
    return orig


def quantization_config(a16: bool) -> dict:
    nvfp4_args = {"num_bits": 4, "type": "float", "strategy": "tensor_group",
                  "group_size": 16, "symmetric": True, "dynamic": False,
                  "observer": "minmax"}
    group = {"targets": ["Linear"], "weights": nvfp4_args,
             "format": "nvfp4-pack-quantized"}
    if not a16:
        group["input_activations"] = {**nvfp4_args, "dynamic": "local"}
    return {
        "quant_method": "compressed-tensors",
        "format": "nvfp4-pack-quantized",
        "quantization_status": "compressed",
        "config_groups": {"group_0": group},
        # Built unquantized by the plugin anyway; listed for readers
        "ignore": ["lm_head", "re:.*kv_b_proj$", "re:.*mlp\\.gate$"],
        "kv_cache_scheme": None,
    }


def export_mxfp4(model, mse: bool) -> dict[str, torch.Tensor]:
    """Checkpoint tensors with the attention projections and experts in
    MXFP4 (`weight_packed` codes and E8M0 `weight_scale` bytes, the NVFP4
    export's names without a global scale), for mlx_port/convert_mlx.py."""
    from modern_vllm import mxfp4
    out: dict[str, torch.Tensor] = {}
    for name, t in model.state_dict().items():
        if name == "lm_head.weight":
            continue
        parts = name.split(".")
        if (len(parts) == 5 and parts[2] == "sa_heads" and parts[3] in ATTN_WEIGHTS
                and parts[4] == "weight"):
            base = name.removesuffix(".weight")
            out[base + ".weight_packed"], out[base + ".weight_scale"] = mxfp4.quantize(t, mse)
        elif len(parts) == 4 and parts[2] == "ffn" and parts[3] in MOE_WEIGHTS:
            q = [mxfp4.quantize(t[e], mse) for e in range(t.shape[0])]
            out[name + "_packed"] = torch.stack([a for a, _ in q])
            out[name + "_scale"] = torch.stack([b for _, b in q])
        else:
            out[name] = t
    return {k: v.detach().contiguous().cpu() for k, v in out.items()}


def mxfp4_quantization_config() -> dict:
    return {"quant_method": "compressed-tensors", "format": "mxfp4-pack-quantized",
            "quantization_status": "compressed",
            "config_groups": {"group_0": {
                "targets": ["Linear"], "format": "mxfp4-pack-quantized",
                "weights": {"num_bits": 4, "type": "float", "strategy": "group",
                            "group_size": 32, "symmetric": True, "dynamic": False}}},
            "ignore": ["lm_head", "re:.*kv_b_proj$", "re:.*mlp\\.gate$"]}


def export_tensors(hooks: QuantHooks, state: dict[str, torch.Tensor], a16: bool
                   ) -> dict[str, torch.Tensor]:
    """Checkpoint tensors: quantized ones replaced by their NVFP4 parts."""
    out: dict[str, torch.Tensor] = {}
    for name, t in state.items():
        base = name.removesuffix(".weight")
        if name == "lm_head.weight":
            continue  # tied to tok_emb_table
        if base in hooks.qw and name.endswith(".weight"):  # attention
            packed, scale, gs = hooks.qw[base]
            i = base.split(".")[1]
            point = f"layers.{i}.{ATTN_WEIGHTS[base.rsplit('.', 1)[1]]}"
            out[base + ".weight_packed"] = packed
            out[base + ".weight_scale"] = scale
            out[base + ".weight_global_scale"] = gs.view(1)
            if not a16:
                out[base + ".input_global_scale"] = hooks.act_gs[point].view(1)
        elif name in hooks.qw:  # MoE layers.i.ffn.{gate_up,down}_weight
            packed, scale, gs = hooks.qw[name]
            i = name.split(".")[1]
            point = f"layers.{i}.{MOE_WEIGHTS[name.rsplit('.', 1)[1]]}"
            stem = name.removesuffix("_weight")
            out[stem + "_weight_packed"] = packed
            out[stem + "_weight_scale"] = scale
            out[stem + "_weight_global_scale"] = gs
            if not a16:
                out[stem + "_input_global_scale"] = hooks.act_gs[point].expand(
                    len(gs)).contiguous()
        else:
            out[name] = t
    return {k: v.detach().contiguous().cpu() for k, v in out.items()}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("ckpt")
    p.add_argument("out")
    p.add_argument("--calib", required=False,
                   help="packed SFT shard prefix, e.g. data/SFT/train_000")
    p.add_argument("--n-calib", type=int, default=512)
    p.add_argument("--a16", action="store_true", help="weight-only NVFP4")
    p.add_argument("--norms", help="tuned norm gains from norm_tweak.py")
    p.add_argument("--mse", action=argparse.BooleanOptionalAction, default=True,
                   help="weight block scales by squared error (default) or block max")
    p.add_argument("--tokenizer", default=DEFAULT_TOKENIZER)
    p.add_argument("--fp8-kv", action="store_true",
                   help="FP8 KV cache (modern_vllm/fp8_cache.py)")
    p.add_argument("--mxfp4", action="store_true",
                   help="MXFP4 weights for MLX (mlx_port/convert_mlx.py) instead of NVFP4")
    args = p.parse_args()
    if not args.a16 and not args.calib and not args.mxfp4:
        raise SystemExit("W4A4 needs --calib for the activation scales")

    from safetensors.torch import save_file

    from model import Model
    cfg = build_config(args.ckpt)
    model = Model.from_pretrained(args.ckpt, dtype=torch.bfloat16).cuda().eval()  # pyright: ignore[reportCallIssue]
    if args.norms:
        load_norms(model, args.norms)
    if args.mxfp4:  # weight-only, no calibration; MLX export only
        tensors = export_mxfp4(model, args.mse)
        cfg["quantization_config"] = mxfp4_quantization_config()
        write_folder(args.ckpt, args.out, cfg, args.tokenizer, link_weights=False)
        save_file(tensors, os.path.join(args.out, "model.safetensors"),
                  metadata={"format": "pt"})
        size = os.path.getsize(os.path.join(args.out, "model.safetensors"))
        print(f"wrote {args.out}: {len(tensors)} tensors, {size / 2**30:.2f} GiB")
        return
    hooks = QuantHooks(model)
    t0 = time.time()
    if not args.a16:
        n_tok = calibrate(hooks, conversations(args.calib, args.n_calib))
        print(f"calibrated on {args.n_calib} conversations, {n_tok} tokens, "
              f"{time.time() - t0:.0f}s", flush=True)
    hooks.quantize_weights(store="cpu", mse=args.mse)
    tensors = export_tensors(hooks, model.state_dict(), args.a16)
    cfg["quantization_config"] = quantization_config(args.a16)
    if args.fp8_kv:
        cfg["kv_cache_fp8"] = True
    write_folder(args.ckpt, args.out, cfg, args.tokenizer, link_weights=False)
    save_file(tensors, os.path.join(args.out, "model.safetensors"),
              metadata={"format": "pt"})
    if not args.a16:
        with open(os.path.join(args.out, "activation_amax.json"), "w") as f:
            json.dump({k: v.item() for k, v in hooks.amax.items()}, f, indent=1)
    size = os.path.getsize(os.path.join(args.out, "model.safetensors"))
    print(f"wrote {args.out}: {len(tensors)} tensors, {size / 2**30:.2f} GiB")


if __name__ == "__main__":
    main()
