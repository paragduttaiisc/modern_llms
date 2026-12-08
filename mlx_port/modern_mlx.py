"""MLX implementation of model.Model (MLA + top-k MoE, QK-norm, tied
unembedding with a bias) for Apple GPUs, loadable by mlx-lm:

    mlx_lm.generate --model <folder> --trust-remote-code --prompt "..."

convert_mlx.py writes the folder (config.json names this file as
`model_file`). Weights are bf16, NVFP4 (FP8 E4M3 scale per 16 weights and
an fp32 scale per matrix) or MXFP4 (power-of-two scale per 32 weights),
for the attention projections and the experts; the embedding, router,
norms and MLA up-projections stay bf16, as in the vLLM plugin. With
`modern_act_quant` (an NVFP4 W4A4 export) the inputs of those matrices are
quantized to NVFP4 too, with the export's calibrated per-tensor scales
(mx.qqmm / mx.gather_qqmm).

Attention keeps MLA's latent cache. QK-norm normalizes each head's full
key, so as in vllm_plugin/modern_vllm/model.py the k_norm gain is folded
into the query and each key's 1/RMS (one scalar per token and head) is
computed when the token is written and cached next to its RoPE key:

    cache keys   [B, 1, T, latent]                  the latent c
    cache values [B, 1, T, rope + 2 * heads]        [k_pe | inv_s (hi, lo)]

inv_s is kept as a pair of bf16 values (hi + lo, ~16 mantissa bits).
Decode (one new token) attends in the absorbed latent space; prefill
re-materializes per-head keys and values from the cache and uses MLX's
fused attention.

`kv_cache_fp8` stores the latent in MLX's mxfp8 format (E4M3 with a
power-of-two scale per 32 values; 1 + 1/32 bytes per value instead of 2):
LatentFP8Cache. The model rounds each new latent to that format before
computing its key scales, so every path sees the same latent, and decode
reads the cache with mx.quantized_matmul directly. Not with mlx-lm's
batched generation (BatchKVCache), which only handles plain caches.
"""
from dataclasses import dataclass
from typing import Any

import mlx.core as mx
from mlx import nn
from mlx_lm.models.base import BaseModelArgs, create_attention_mask
from mlx_lm.models.cache import KVCache
from mlx_lm.models.switch_layers import QuantizedSwitchLinear, SwitchGLU, SwitchLinear

FP4_FP8_MAX = 448.0 * 6.0  # NVFP4: global scale = this / amax
FP8 = {"group_size": 32, "bits": 8, "mode": "mxfp8"}  # the FP8 latent cache


@dataclass
class ModelArgs(BaseModelArgs):
    model_type: str = "modern_mla_moe"
    vocab_size: int = 49216
    hidden_size: int = 1536
    num_hidden_layers: int = 24
    num_attention_heads: int = 16
    head_dim: int = 96
    qk_rope_head_dim: int = 32
    latent_dim: int = 384
    n_routed_experts: int = 8
    num_experts_per_tok: int = 2
    moe_intermediate_size: int = 2816
    rms_norm_eps: float = 1e-6
    qk_norm_eps: float = 1e-6
    max_position_embeddings: int = 8192
    rope_theta: float = 100000.0
    # Weight formats: None (bf16 everywhere); "nvfp4" / "mxfp4" (attention
    # projections and experts); or a dict {"attn", "experts", "embed"} of
    # None or {"mode", "bits", "group_size"} (MLX's affine / mxfp8 / mxfp4 /
    # nvfp4; "embed" is the tied embedding / unembedding, affine or mxfp8)
    modern_quant: str | dict | None = None
    # NVFP4 activations too (W4A4), with calibrated per-tensor scales
    modern_act_quant: bool = False
    # FP8 (mxfp8) latent cache
    kv_cache_fp8: bool = False


FP_MODES = {"nvfp4": (16, 4), "mxfp4": (32, 4), "mxfp8": (32, 8)}  # group, bits


def quant_specs(q: str | dict | None) -> dict:
    """modern_quant -> {"attn", "experts", "embed"}: None or full specs."""
    if q is None or isinstance(q, str):
        spec = None if q is None else {"mode": q}
        q = {"attn": spec, "experts": spec, "embed": None}
    out = {}
    for k in ("attn", "experts", "embed"):
        v = q.get(k)
        if v is not None:
            v = dict(v)
            if v["mode"] in FP_MODES:
                v.setdefault("group_size", FP_MODES[v["mode"]][0])
                v.setdefault("bits", FP_MODES[v["mode"]][1])
            else:
                v.setdefault("group_size", 64)
                v.setdefault("bits", 4)
        out[k] = v
    return out


class QLinear(nn.Module):
    """Bias-free quantized linear in any MLX mode (affine with scales and
    biases, mxfp4 / mxfp8, nvfp4). NVFP4 layers also hold the per-matrix
    scale (`global_scale` = amax of the matrix, MLX's convention):
    mx.quantized_matmul ignores it, so the output is multiplied by
    amax / (448 * 6) here. `act_quant` (NVFP4 only): the input is quantized
    too (mx.qqmm, which applies both global scales itself), with the
    calibrated `input_global_scale` (amax of the activation)."""

    def __init__(self, input_dims: int, output_dims: int, spec: dict,
                 act_quant: bool = False):
        super().__init__()
        mode = spec["mode"]
        self.mode, self.group_size, self.bits = mode, spec["group_size"], spec["bits"]
        self.act_quant = act_quant
        self.weight = mx.zeros((output_dims, input_dims * self.bits // 32), dtype=mx.uint32)
        n_groups = input_dims // self.group_size
        if mode == "affine":
            self.scales = mx.zeros((output_dims, n_groups), dtype=mx.bfloat16)
            self.biases = mx.zeros((output_dims, n_groups), dtype=mx.bfloat16)
        else:
            self.scales = mx.zeros((output_dims, n_groups), dtype=mx.uint8)
        if mode == "nvfp4":
            self.global_scale = mx.ones((), dtype=mx.float32)
        if act_quant:
            assert mode == "nvfp4", mode
            self.input_global_scale = mx.ones((), dtype=mx.float32)
        self.freeze()

    def __call__(self, x: mx.array) -> mx.array:
        if self.act_quant:
            return mx.qqmm(x, self["weight"], self["scales"], group_size=16, bits=4,
                           mode="nvfp4", global_scale_x=self["input_global_scale"],
                           global_scale_w=self["global_scale"])
        y = mx.quantized_matmul(x, self["weight"], self["scales"], self.get("biases"),
                                transpose=True, group_size=self.group_size,
                                bits=self.bits, mode=self.mode)
        if self.mode == "nvfp4":
            y = y * (self["global_scale"] / FP4_FP8_MAX).astype(y.dtype)
        return y


class QQSwitchLinear(QuantizedSwitchLinear):
    """NVFP4 experts with NVFP4 inputs (W4A4): one calibrated input scale
    shared by the layer's experts, a weight scale per expert."""

    def __init__(self, input_dims: int, output_dims: int, num_experts: int):
        super().__init__(input_dims, output_dims, num_experts, bias=False, group_size=16,
                         bits=4, mode="nvfp4", global_scale=True)
        self.input_global_scale = mx.ones((), dtype=mx.float32)
        self.freeze()

    def __call__(self, x, indices, sorted_indices=False):
        return mx.gather_qqmm(x, self["weight"], self["scales"], rhs_indices=indices,
                              group_size=16, bits=4, mode="nvfp4",
                              global_scale_x=self["input_global_scale"],
                              global_scale_w=self["global_scale"],
                              sorted_indices=sorted_indices)


def _linear(i: int, o: int, args: ModelArgs) -> nn.Module:
    spec = quant_specs(args.modern_quant)["attn"]
    if spec is None:
        return nn.Linear(i, o, bias=False)
    return QLinear(i, o, spec, args.modern_act_quant)


def _switch_linear(i: int, o: int, e: int, args: ModelArgs) -> nn.Module:
    spec = quant_specs(args.modern_quant)["experts"]
    if spec is None:
        return SwitchLinear(i, o, e, bias=False)
    if args.modern_act_quant:
        return QQSwitchLinear(i, o, e)
    return QuantizedSwitchLinear(i, o, e, bias=False, group_size=spec["group_size"],
                                 bits=spec["bits"], mode=spec["mode"],
                                 global_scale=spec["mode"] == "nvfp4")


def _rms(x: mx.array, eps: float) -> mx.array:
    """x * rsqrt(mean(x^2) + eps) in fp32."""
    xf = x.astype(mx.float32)
    return xf * mx.rsqrt(mx.mean(xf * xf, axis=-1, keepdims=True) + eps)


def fp8_round(c: mx.array) -> mx.array:
    """The latent as LatentFP8Cache stores it (mxfp8 quantize-dequantize)."""
    return mx.dequantize(*mx.quantize(c, **FP8), **FP8, dtype=c.dtype)


class LatentFP8Cache(KVCache):
    """KVCache with the keys (the latent) in mxfp8: `keys` is the tuple
    (packed codes uint32 [B, 1, T, L/4], scales uint8 [B, 1, T, L/32]);
    `values` ([k_pe | inv_s]) stay bf16. update_and_fetch returns the
    quantized keys; the caller dequantizes or uses quantized_matmul."""

    step = 256

    def __init__(self):
        self.keys = None
        self.values = None
        self.offset = 0

    def update_and_fetch(self, keys, values):
        prev = self.offset
        n = keys.shape[2]
        q = mx.quantize(keys, **FP8)  # (codes, scales)
        if self.keys is None or prev + n > self.keys[0].shape[2]:
            B, H, _, _ = keys.shape
            grow = ((self.step + n - 1) // self.step) * self.step

            def new(a):
                return mx.zeros((B, H, grow, a.shape[-1]), a.dtype)

            if self.keys is None:
                self.keys = tuple(new(a) for a in q)
                self.values = new(values)
            else:
                cut = slice(None) if prev % self.step == 0 else slice(None, prev)
                self.keys = tuple(mx.concatenate([a[..., cut, :], new(a)], axis=2)
                                  for a in self.keys)
                self.values = mx.concatenate([self.values[..., cut, :], new(values)], axis=2)
        self.offset += n
        for a, b in zip(self.keys, q, strict=True):
            a[..., prev:self.offset, :] = b
        self.values[..., prev:self.offset, :] = values
        # The keys go out padded to a multiple of 32 tokens: mx.quantized_matmul
        # with transpose=False (P @ C) gives NaN when the inner dimension isn't
        # (MLX 0.32.5). The padding rows are finite; their weights are zero.
        tp = min(-(-self.offset // 32) * 32, self.keys[0].shape[2])
        return (tuple(a[..., :tp, :] for a in self.keys),
                self.values[..., :self.offset, :])

    def size(self):
        return self.offset

    @property
    def state(self):
        if self.keys is None:
            return self.keys, self.values
        return (*(a[..., :self.offset, :] for a in self.keys),
                self.values[..., :self.offset, :])

    @state.setter
    def state(self, v):
        *k, self.values = v
        self.keys = tuple(k) if k and k[0] is not None else None
        self.offset = 0 if self.values is None else self.values.shape[2]

    def is_trimmable(self):
        return True

    def trim(self, n):
        n = min(self.offset, n)
        self.offset -= n
        return n

    def empty(self):
        return self.keys is None

    @property
    def nbytes(self):
        if self.keys is None:
            return 0
        return sum(a.nbytes for a in self.keys) + self.values.nbytes


class Attention(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        H, D, R = args.num_attention_heads, args.head_dim, args.qk_rope_head_dim
        self.H, self.D, self.R, self.N = H, D, R, D - R
        self.Lat = args.latent_dim
        self.eps = args.qk_norm_eps
        self.scale = D ** -0.5
        self.fp8 = args.kv_cache_fp8
        C = args.hidden_size
        self.q_proj = _linear(C, H * D, args)
        self.kv_a_proj = _linear(C, self.Lat + R, args)
        self.o_proj = _linear(H * D, C, args)
        self.q_norm = mx.ones((D,))
        self.k_norm = mx.ones((D,))
        self.k_up = mx.zeros((H, self.N, self.Lat))  # W_uk per head
        self.v_up = mx.zeros((H, D, self.Lat))  # W_uv per head

    def __call__(self, x: mx.array, rope_periods: mx.array,
                 mask: Any | None = None, cache: Any | None = None) -> mx.array:
        B, L, _ = x.shape
        H, D, R, N, Lat = self.H, self.D, self.R, self.N, self.Lat
        dt = x.dtype
        offset = cache.offset if cache is not None else 0

        q = self.q_proj(x).reshape(B, L, H, D).transpose(0, 2, 1, 3)  # [B,H,L,D]
        c, k_pe = mx.split(self.kv_a_proj(x), [Lat], axis=-1)
        if self.fp8:  # what the cache will hold; key scales use it too
            c = fp8_round(c)
        k_pe = k_pe.reshape(B, L, 1, R).transpose(0, 2, 1, 3)  # [B,1,L,R]

        def rope(t):  # adjacent pairs, fp32 angles from the trained freqs
            return mx.fast.rope(t.astype(mx.float32), R, traditional=True, base=None,
                                scale=1.0, offset=offset, freqs=rope_periods).astype(dt)

        q = mx.concatenate([q[..., :N], rope(q[..., N:])], axis=-1)
        k_pe = rope(k_pe)

        # Query: q_norm, then the k_norm gain folded in
        g = self.q_norm.astype(mx.float32) * self.k_norm.astype(mx.float32)
        q = (_rms(q, self.eps) * g).astype(dt)

        # Key scale of each new token and head, from k = [W_uk c ; k_pe]
        k_nope = mx.einsum("bld,hnd->blhn", c, self.k_up).astype(mx.float32)
        ms = (mx.sum(k_nope * k_nope, axis=-1)
              + mx.sum(mx.square(k_pe[:, 0].astype(mx.float32)), axis=-1, keepdims=True)
              ) / D
        inv_s = mx.rsqrt(ms + self.eps)  # [B, L, H]
        hi = inv_s.astype(dt)
        lo = (inv_s - hi.astype(mx.float32)).astype(dt)
        vals = mx.concatenate(
            [k_pe, mx.stack([hi, lo], -1).reshape(B, 1, L, 2 * H)], axis=-1)
        keys = mx.expand_dims(c, 1)  # [B, 1, L, Lat]
        if cache is not None:
            keys, vals = cache.update_and_fetch(keys, vals)
        elif self.fp8:
            keys = mx.quantize(keys, **FP8)
        T = vals.shape[2]
        kpe_all = vals[:, :, :, :R]  # [B, 1, T, R]
        s_all = vals[:, 0, :, R:].reshape(B, T, H, 2).astype(mx.float32).sum(-1)  # [B,T,H]

        if L == 1:
            out = self._absorbed(q, keys, kpe_all, s_all, mask)
        else:
            c_all = (mx.dequantize(*keys, **FP8, dtype=dt)[:, :, :T] if self.fp8
                     else keys)[:, 0]
            # Per-head keys (divided by their RMS) and values from the cache
            kn = mx.einsum("btd,hnd->bhtn", c_all, self.k_up)
            k = mx.concatenate(
                [kn, mx.broadcast_to(kpe_all, (B, H, T, R))], axis=-1)
            k = (k.astype(mx.float32)
                 * s_all.transpose(0, 2, 1)[..., None]).astype(dt)
            v = mx.einsum("btd,hnd->bhtn", c_all, self.v_up)
            out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale,
                                                       mask=mask)
        return self.o_proj(out.transpose(0, 2, 1, 3).reshape(B, L, H * D))

    def _absorbed(self, q, keys, kpe_all, s_all, mask):
        """One query per sequence: attention over the latent, W_uk folded
        into the query and W_uv applied to the attended latent. `keys`:
        [B, 1, T, L] bf16, or (codes, scales) of the FP8 cache, read by
        quantized_matmul without dequantizing it."""
        N = self.N
        dt = q.dtype
        q_lat = mx.einsum("bhln,hnd->bhld", q[..., :N], self.k_up)  # [B,H,1,Lat]
        T = kpe_all.shape[2]
        if self.fp8:  # keys may be padded past T (LatentFP8Cache)
            s_lat = mx.quantized_matmul(q_lat, *keys, transpose=True, **FP8)[..., :T]
        else:
            s_lat = q_lat @ keys.swapaxes(-1, -2)
        scores = (s_lat + q[..., N:] @ kpe_all.swapaxes(-1, -2)).astype(mx.float32)
        scores = scores * (s_all.transpose(0, 2, 1)[:, :, None, :] * self.scale)
        if isinstance(mask, mx.array):
            scores = mx.where(mask, scores, -mx.inf) if mask.dtype == mx.bool_ \
                else scores + mask
        p = mx.softmax(scores, axis=-1).astype(dt)
        if self.fp8:
            tp = keys[0].shape[2]
            if tp % 32 == 0:
                p = mx.pad(p, [(0, 0), (0, 0), (0, 0), (0, tp - T)])
                o_lat = mx.quantized_matmul(p, *keys, transpose=False, **FP8)  # [B,H,1,Lat]
            else:  # no cache (a single token): dequantize instead
                o_lat = p @ mx.dequantize(*keys, **FP8, dtype=dt)
        else:
            o_lat = p @ keys
        return mx.einsum("bhld,hnd->bhln", o_lat, self.v_up)


class MoE(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.k = args.num_experts_per_tok
        C, F, E = args.hidden_size, args.moe_intermediate_size, args.n_routed_experts
        self.gate = nn.Linear(C, E, bias=False)
        self.switch_mlp = SwitchGLU(C, F, E)
        if quant_specs(args.modern_quant)["experts"] is not None:
            self.switch_mlp.gate_proj = _switch_linear(C, F, E, args)
            self.switch_mlp.up_proj = _switch_linear(C, F, E, args)
            self.switch_mlp.down_proj = _switch_linear(F, C, E, args)

    def __call__(self, x: mx.array) -> mx.array:
        # softmax -> top-k -> renormalize, as trained
        probs = mx.softmax(self.gate(x).astype(mx.float32), axis=-1)
        idx = mx.stop_gradient(mx.argpartition(-probs, kth=self.k - 1, axis=-1)[..., :self.k])
        w = mx.take_along_axis(probs, idx, axis=-1)
        w = w / mx.sum(w, axis=-1, keepdims=True)
        y = self.switch_mlp(x, idx)  # [..., k, C]
        return (y * w[..., None].astype(y.dtype)).sum(axis=-2)


class Block(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.input_layernorm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.self_attn = Attention(args)
        self.post_attention_layernorm = nn.RMSNorm(args.hidden_size,
                                                   eps=args.rms_norm_eps)
        self.mlp = MoE(args)

    def __call__(self, x, rope_periods, mask=None, cache=None):
        x = x + self.self_attn(self.input_layernorm(x), rope_periods, mask, cache)
        return x + self.mlp(self.post_attention_layernorm(x))


class ModernModel(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        spec = quant_specs(args.modern_quant)["embed"]
        if spec is None:
            self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        else:  # tied: as_linear is the unembedding, read every decode step
            assert spec["mode"] in ("affine", "mxfp8"), spec
            self.embed_tokens = nn.QuantizedEmbedding(
                args.vocab_size, args.hidden_size, group_size=spec["group_size"],
                bits=spec["bits"], mode=spec["mode"])
        self.layers = [Block(args) for _ in range(args.num_hidden_layers)]
        self.norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        # Trained RoPE inverse frequencies (bf16-rounded, from the checkpoint)
        self.rope_freqs = mx.zeros((args.qk_rope_head_dim // 2,))

    def __call__(self, inputs, cache=None, input_embeddings=None):
        h = input_embeddings if input_embeddings is not None else self.embed_tokens(inputs)
        mask = create_attention_mask(h, cache[0] if cache else None)
        if cache is None:
            cache = [None] * len(self.layers)
        periods = 1.0 / self.rope_freqs.astype(mx.float32)  # mx.fast.rope wants periods
        for layer, c in zip(self.layers, cache, strict=True):
            h = layer(h, periods, mask, c)
        return self.norm(h)


class Model(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.model_type = args.model_type
        self.model = ModernModel(args)
        self.lm_head_bias = mx.zeros((args.vocab_size,))

    def __call__(self, inputs, cache=None, input_embeddings=None):
        h = self.model(inputs, cache, input_embeddings)
        return self.model.embed_tokens.as_linear(h) + self.lm_head_bias.astype(h.dtype)

    def make_cache(self):
        cls = LatentFP8Cache if self.args.kv_cache_fp8 else KVCache
        return [cls() for _ in self.layers]

    @property
    def layers(self):
        return self.model.layers

    def quant_predicate(self, path, module):
        return False  # quantization is done by convert_mlx.py, not mlx-lm
