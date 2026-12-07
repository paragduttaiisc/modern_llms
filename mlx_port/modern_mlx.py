"""MLX implementation of model.Model (MLA + top-k MoE, QK-norm, tied
unembedding with a bias) for Apple GPUs, loadable by mlx-lm:

    mlx_lm.generate --model <folder> --trust-remote-code --prompt "..."

convert_mlx.py writes the folder (config.json names this file as
`model_file`). Weights are bf16, NVFP4 (FP8 E4M3 scale per 16 weights and
an fp32 scale per matrix) or MXFP4 (power-of-two scale per 32 weights),
for the attention projections and the experts; the embedding, router,
norms and MLA up-projections stay bf16, as in the vLLM plugin.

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
"""
from dataclasses import dataclass
from typing import Any

import mlx.core as mx
from mlx import nn
from mlx_lm.models.base import BaseModelArgs, create_attention_mask
from mlx_lm.models.switch_layers import QuantizedSwitchLinear, SwitchGLU

FP4_FP8_MAX = 448.0 * 6.0  # NVFP4: global scale = this / amax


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
    # None (bf16), "nvfp4" or "mxfp4": attention projections and experts
    modern_quant: str | None = None


_GROUP = {"nvfp4": 16, "mxfp4": 32}


class QLinear(nn.Module):
    """Bias-free FP4 linear. NVFP4 layers also hold the per-matrix scale
    (`global_scale` = amax of the matrix, MLX's convention):
    mx.quantized_matmul ignores it, so the output is multiplied by
    amax / (448 * 6) here."""

    def __init__(self, input_dims: int, output_dims: int, mode: str):
        super().__init__()
        self.mode = mode
        self.group_size = _GROUP[mode]
        self.weight = mx.zeros((output_dims, input_dims // 8), dtype=mx.uint32)
        self.scales = mx.zeros((output_dims, input_dims // self.group_size),
                               dtype=mx.uint8)
        if mode == "nvfp4":
            self.global_scale = mx.ones((), dtype=mx.float32)
        self.freeze()

    def __call__(self, x: mx.array) -> mx.array:
        y = mx.quantized_matmul(x, self["weight"], self["scales"], transpose=True,
                                group_size=self.group_size, bits=4, mode=self.mode)
        if self.mode == "nvfp4":
            y = y * (self["global_scale"] / FP4_FP8_MAX).astype(y.dtype)
        return y


def _linear(i: int, o: int, mode: str | None) -> nn.Module:
    return nn.Linear(i, o, bias=False) if mode is None else QLinear(i, o, mode)


def _switch_linear(i: int, o: int, e: int, mode: str | None) -> nn.Module:
    if mode is None:
        from mlx_lm.models.switch_layers import SwitchLinear
        return SwitchLinear(i, o, e, bias=False)
    q = QuantizedSwitchLinear(i, o, e, bias=False, group_size=_GROUP[mode], bits=4,
                              mode=mode, global_scale=mode == "nvfp4")
    return q


def _rms(x: mx.array, eps: float) -> mx.array:
    """x * rsqrt(mean(x^2) + eps) in fp32."""
    xf = x.astype(mx.float32)
    return xf * mx.rsqrt(mx.mean(xf * xf, axis=-1, keepdims=True) + eps)


class Attention(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        H, D, R = args.num_attention_heads, args.head_dim, args.qk_rope_head_dim
        self.H, self.D, self.R, self.N = H, D, R, D - R
        self.Lat = args.latent_dim
        self.eps = args.qk_norm_eps
        self.scale = D ** -0.5
        C, mode = args.hidden_size, args.modern_quant
        self.q_proj = _linear(C, H * D, mode)
        self.kv_a_proj = _linear(C, self.Lat + R, mode)
        self.o_proj = _linear(H * D, C, mode)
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
        T = keys.shape[2]
        c_all = keys[:, 0]  # [B, T, Lat]
        kpe_all = vals[:, :, :, :R]  # [B, 1, T, R]
        s_all = vals[:, 0, :, R:].reshape(B, T, H, 2).astype(mx.float32).sum(-1)  # [B,T,H]

        if L == 1:
            out = self._absorbed(q, c_all, kpe_all, s_all, mask)
        else:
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

    def _absorbed(self, q, c_all, kpe_all, s_all, mask):
        """One query per sequence: attention over the latent, W_uk folded
        into the query and W_uv applied to the attended latent."""
        N = self.N
        q_lat = mx.einsum("bhln,hnd->bhld", q[..., :N], self.k_up)  # [B,H,1,Lat]
        scores = (q_lat @ mx.expand_dims(c_all, 1).swapaxes(-1, -2)
                  + q[..., N:] @ kpe_all.swapaxes(-1, -2)).astype(mx.float32)
        scores = scores * (s_all.transpose(0, 2, 1)[:, :, None, :] * self.scale)
        if isinstance(mask, mx.array):
            scores = mx.where(mask, scores, -mx.inf) if mask.dtype == mx.bool_ \
                else scores + mask
        p = mx.softmax(scores, axis=-1).astype(c_all.dtype)
        o_lat = p @ mx.expand_dims(c_all, 1)  # [B,H,1,Lat]
        return mx.einsum("bhld,hnd->bhln", o_lat, self.v_up)


class MoE(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.k = args.num_experts_per_tok
        C, F, E, mode = (args.hidden_size, args.moe_intermediate_size,
                         args.n_routed_experts, args.modern_quant)
        self.gate = nn.Linear(C, E, bias=False)
        self.switch_mlp = SwitchGLU(C, F, E)
        if mode is not None:
            self.switch_mlp.gate_proj = _switch_linear(C, F, E, mode)
            self.switch_mlp.up_proj = _switch_linear(C, F, E, mode)
            self.switch_mlp.down_proj = _switch_linear(F, C, E, mode)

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
        self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        self.layers = [Block(args) for _ in range(args.num_hidden_layers)]
        self.norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        # Trained RoPE inverse frequencies (bf16-rounded, from the checkpoint)
        self.rope_freqs = mx.zeros((args.qk_rope_head_dim // 2,))

    def __call__(self, inputs, cache=None, input_embeddings=None):
        h = input_embeddings if input_embeddings is not None else self.embed_tokens(inputs)
        if cache is None:
            cache = [None] * len(self.layers)
        mask = create_attention_mask(h, cache[0])
        periods = 1.0 / self.rope_freqs.astype(mx.float32)  # mx.fast.rope wants periods
        for layer, c in zip(self.layers, cache):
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

    @property
    def layers(self):
        return self.model.layers

    def quant_predicate(self, path, module):
        return False  # quantization is done by convert_mlx.py, not mlx-lm
