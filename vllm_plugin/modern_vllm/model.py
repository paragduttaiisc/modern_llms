"""vLLM implementation of model.Model (MLA + top-k MoE, QK-norm, tied
unembedding with a bias), for checkpoints written by convert.py.

Attention is vLLM's MLA (latent KV cache, absorbed decode) with our QK-norm
made absorbable:
  * the query is RMS-normalized with its own gain (q_norm) and also
    multiplied by the key gain (k_norm's), since (g*q).k == q.(g*k);
  * each key is only divided by its RMS, a scalar per token and head. That
    scalar is computed when the token is written (k_nope = W_uk c is cheap
    for new tokens) and cached next to the latent: the cached "latent" is
    [c | inv_s as (hi, lo) bf16 pairs per head]; see mla_kernel.py.
kv_b_proj (vLLM's [k_nope | v] up-projection) has zero columns for the
inv_s slots, so every other vLLM path sees exactly W_uk c and W_uv c.

With `kv_cache_fp8` the latent is rounded to FP8 (a scale per 128 values)
before anything uses it, and the cache stores packed FP8 rows
(fp8_cache.py).

Single GPU only for now (no tensor parallelism).
"""
import dataclasses
from collections.abc import Iterable

import torch
from torch import nn
from vllm.compilation.decorators import support_torch_compile
from vllm.config import CacheConfig, VllmConfig
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.model_executor.layers.attention import MLAAttention
from vllm.model_executor.layers.attention.mla_attention import MLACommonBackend
from vllm.model_executor.layers.fused_moe import FusedMoEFactory, GateLinear
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    ReplicatedLinear,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.sequence import IntermediateTensors

from . import fp8_cache
from .backend import FlashAttnPrefill, KScaleMLABackend, KScaleMLAImpl
from .config import ModernMLAConfig
from .mla_kernel import patch_context_gather


def rope_interleaved(x: torch.Tensor, positions: torch.Tensor,
                     freqs: torch.Tensor) -> torch.Tensor:
    """RoPE on adjacent pairs (rotary_embedding_torch's layout), angles in
    fp32 from the checkpoint's own (bf16-rounded) frequencies, like
    model.attention.rope_fp32. x: [T, ..., rope_dim]; positions: [T]."""
    ang = positions.float()[:, None] * freqs.float()[None, :]  # [T, rope/2]
    while ang.dim() < x.dim():
        ang = ang.unsqueeze(1)
    cos, sin = ang.cos(), ang.sin()
    xf = x.float()
    xe, xo = xf[..., 0::2], xf[..., 1::2]
    out = torch.stack([xe * cos - xo * sin, xo * cos + xe * sin], dim=-1)
    return out.flatten(-2).to(x.dtype)


def allow_mla_row_width(width: int) -> None:
    """vLLM's MLA metadata checks the cache row width against a whitelist
    of DeepSeek/GLM sizes (MLACommonBackend.get_supported_head_sizes); the
    cache write and the kernels used here are generic in it."""
    sizes = MLACommonBackend.get_supported_head_sizes()
    if width not in sizes:
        MLACommonBackend.get_supported_head_sizes = classmethod(  # type: ignore[method-assign]
            lambda cls, _s=(*sizes, width): list(_s))


class PackedRowMLAAttention(MLAAttention):
    """MLAAttention whose cache rows are `row_elems` wide (FP8 packed rows)
    instead of kv_lora_rank + rope; everything else is unchanged."""

    row_elems: int = 0

    def get_kv_cache_spec(self, vllm_config: VllmConfig):
        spec = super().get_kv_cache_spec(vllm_config)
        return dataclasses.replace(spec, head_size=self.row_elems)  # pyright: ignore[reportArgumentType]


class ModernMLA(nn.Module):
    def __init__(self, config: ModernMLAConfig, cache_config: CacheConfig | None,
                 quant_config: QuantizationConfig | None, prefix: str):
        super().__init__()
        H, D, R = config.num_attention_heads, config.head_dim, config.qk_rope_head_dim
        self.H, self.D, self.R, self.N = H, D, R, D - R
        self.L = config.latent_dim
        self.eps = config.qk_norm_eps
        C = config.hidden_size
        self.q_proj = ReplicatedLinear(C, H * D, bias=False, quant_config=quant_config,
                                       prefix=f"{prefix}.q_proj")
        self.kv_a_proj = ReplicatedLinear(C, self.L + R, bias=False,
                                          quant_config=quant_config,
                                          prefix=f"{prefix}.kv_a_proj")
        # [H * (nope + v), latent + 2H]: per head [k_nope rows | v rows],
        # zero columns for the inv_s slots. Kept unquantized (small).
        self.kv_b_proj = ColumnParallelLinear(
            config.kv_lora_rank, H * (self.N + D), bias=False, quant_config=None,
            prefix=f"{prefix}.kv_b_proj")
        self.o_proj = ReplicatedLinear(H * D, C, bias=False, quant_config=quant_config,
                                       prefix=f"{prefix}.o_proj")
        self.q_norm = nn.Parameter(torch.ones(D), requires_grad=False)
        self.k_norm = nn.Parameter(torch.ones(D), requires_grad=False)
        self.fp8 = fp8_cache.FP8_LAYOUT is not None
        attn_cls = PackedRowMLAAttention if self.fp8 else MLAAttention
        self.mla_attn = attn_cls(
            num_heads=H,
            scale=D ** -0.5,
            qk_nope_head_dim=self.N,
            qk_rope_head_dim=R,
            v_head_dim=D,
            q_lora_rank=None,
            kv_lora_rank=config.kv_lora_rank,
            kv_b_proj=self.kv_b_proj,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=f"{prefix}.attn",
            attn_backend=KScaleMLABackend,
            prefill_backend_cls=FlashAttnPrefill,
        )
        if self.fp8:
            assert fp8_cache.FP8_LAYOUT is not None
            self.mla_attn.row_elems = fp8_cache.FP8_LAYOUT.row_elems  # pyright: ignore[reportAttributeAccessIssue]

    def forward(self, positions: torch.Tensor, x: torch.Tensor,
                freqs: torch.Tensor) -> torch.Tensor:
        T = x.shape[0]
        H, D, R, N, L = self.H, self.D, self.R, self.N, self.L
        q = self.q_proj(x)[0].view(T, H, D)
        c, k_pe = self.kv_a_proj(x)[0].split([L, R], dim=-1)
        if self.fp8:  # what the cache will hold; key scales and prefill use it too
            c = fp8_cache.fp8_tile_qdq(c)
        q = torch.cat([q[..., :N], rope_interleaved(q[..., N:], positions, freqs)], -1)
        k_pe = rope_interleaved(k_pe, positions, freqs)  # [T, R]

        # Query: q_norm, then the k_norm gain folded in (fp32, one rounding)
        qf = q.float()
        qf = qf * torch.rsqrt(qf.square().mean(-1, keepdim=True) + self.eps)
        q = (qf * (self.q_norm.float() * self.k_norm.float())).to(x.dtype)

        # Key scale per new token and head, from k = [W_uk c ; k_pe]
        w_uk = self.kv_b_proj.weight.view(H, N + D, -1)[:, :N, :L]
        k_nope = torch.einsum("tl,hnl->thn", c, w_uk)
        ms = (k_nope.float().square().sum(-1)
              + k_pe.float().square().sum(-1, keepdim=True)) / D
        inv_s = torch.rsqrt(ms + self.eps)  # [T, H]
        hi = inv_s.to(x.dtype)
        lo = (inv_s - hi.float()).to(x.dtype)
        kv_c = torch.cat([c, torch.stack([hi, lo], -1).view(T, 2 * H)], -1)

        out = self.mla_attn(q, kv_c, k_pe.unsqueeze(1), output_shape=(T, H * D))
        return self.o_proj(out)[0]


class ModernMoE(nn.Module):
    def __init__(self, config: ModernMLAConfig,
                 quant_config: QuantizationConfig | None, prefix: str):
        super().__init__()
        self.gate = GateLinear(config.hidden_size, config.n_routed_experts,
                               prefix=f"{prefix}.gate")
        self.experts = FusedMoEFactory(
            num_experts=config.n_routed_experts,
            top_k=config.num_experts_per_tok,
            hidden_size=config.hidden_size,
            intermediate_size=config.moe_intermediate_size,
            renormalize=True,  # softmax -> top-k -> renormalize, as trained
            quant_config=quant_config,
            prefix=f"{prefix}.experts",
            ckpt_names=("w1", "w2", "w3"),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        router_logits, _ = self.gate(x)
        return self.experts(x, router_logits)


class ModernBlock(nn.Module):
    def __init__(self, config: ModernMLAConfig, cache_config, quant_config,
                 prefix: str):
        super().__init__()
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = ModernMLA(config, cache_config, quant_config,
                                   f"{prefix}.self_attn")
        self.post_attention_layernorm = RMSNorm(config.hidden_size,
                                                eps=config.rms_norm_eps)
        self.mlp = ModernMoE(config, quant_config, f"{prefix}.mlp")

    def forward(self, positions, x, residual, freqs):
        if residual is None:
            residual = x
            x = self.input_layernorm(x)
        else:
            x, residual = self.input_layernorm(x, residual)
        x = self.self_attn(positions, x, freqs)
        x, residual = self.post_attention_layernorm(x, residual)
        return self.mlp(x), residual


@support_torch_compile
class ModernModel(nn.Module):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        config = vllm_config.model_config.hf_config
        self.config = config
        self.embed_tokens = VocabParallelEmbedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([
            ModernBlock(config, vllm_config.cache_config, vllm_config.quant_config,
                        f"{prefix}.layers.{i}")
            for i in range(config.num_hidden_layers)])
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        # The trained RoPE frequencies (bf16-rounded), loaded from the checkpoint
        self.register_buffer(
            "rope_freqs", torch.zeros(config.qk_rope_head_dim // 2), persistent=False)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = inputs_embeds if inputs_embeds is not None else self.embed_tokens(input_ids)
        residual = None
        for layer in self.layers:
            x, residual = layer(positions, x, residual, self.rope_freqs)
        x, _ = self.norm(x, residual)
        return x


class ModernForCausalLM(nn.Module):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        assert get_tensor_model_parallel_world_size() == 1, "TP > 1 not supported"
        config = vllm_config.model_config.hf_config
        self.config = config
        KScaleMLAImpl.latent_dim = config.latent_dim
        KScaleMLAImpl.qk_norm_eps = config.qk_norm_eps
        allow_mla_row_width(config.kv_lora_rank + config.qk_rope_head_dim)
        fp8_cache.FP8_LAYOUT = fp8_cache.Fp8RowLayout(
            config.latent_dim, config.num_attention_heads, config.qk_rope_head_dim,
        ) if getattr(config, "kv_cache_fp8", False) else None
        if fp8_cache.FP8_LAYOUT is not None:
            allow_mla_row_width(fp8_cache.FP8_LAYOUT.row_elems)
        patch_context_gather()
        self.model = ModernModel(vllm_config=vllm_config, prefix="model")
        self.lm_head = ParallelLMHead(config.vocab_size, config.hidden_size,
                                      bias=True, prefix="lm_head")
        self.lm_head = self.lm_head.tie_weights(self.model.embed_tokens)
        self.logits_processor = LogitsProcessor(config.vocab_size)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        return self.model(input_ids, positions, intermediate_tensors, inputs_embeds)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.logits_processor(self.lm_head, hidden_states, self.lm_head.bias)

    @torch.no_grad()
    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """Loads the training checkpoint's names directly (convert.py only
        writes config/tokenizer files next to the original safetensors)."""
        cfg = self.config
        H, D, N, L = (cfg.num_attention_heads, cfg.head_dim, cfg.qk_nope_head_dim,
                      cfg.latent_dim)
        params = dict(self.named_parameters())
        loaded: set[str] = set()

        def put(name: str, tensor: torch.Tensor) -> None:
            p = params[name]
            getattr(p, "weight_loader", default_weight_loader)(p, tensor)
            loaded.add(name)

        def experts_param(i: int, suffix: str) -> tuple[str, nn.Parameter]:
            pre = f"model.layers.{i}.mlp.experts."
            (hit,) = [(n, p) for n, p in params.items()
                      if n.startswith(pre) and n.endswith("." + suffix)]
            return hit

        k_up: dict[int, torch.Tensor] = {}
        v_up: dict[int, torch.Tensor] = {}
        simple = {
            "rms_norm1.weight": "input_layernorm.weight",
            "rms_norm2.weight": "post_attention_layernorm.weight",
            "sa_heads.q_norm.weight": "self_attn.q_norm",
            "sa_heads.k_norm.weight": "self_attn.k_norm",
            "ffn.router.weight": "mlp.gate.weight",
        }
        # Attention projections: bf16 `.weight`, or the NVFP4 parts written
        # by quantize_nvfp4.py (compressed-tensors names)
        for src, dst in (("q_proj", "q_proj"), ("kv_down", "kv_a_proj"),
                         ("proj", "o_proj")):
            for suffix in ("weight", "weight_packed", "weight_scale",
                           "weight_global_scale", "input_global_scale"):
                simple[f"sa_heads.{src}.{suffix}"] = f"self_attn.{dst}.{suffix}"
        # MoE experts: training [E, out, in] stacks are vLLM's w13 / w2 as
        # they are (w13 rows = [gate | up]); NVFP4 parts keep that layout.
        # Per-expert global scales [E] go to vLLM's [E, 2] (gate, up) for w13.
        moe_prefix = {"ffn.gate_up_": "w13_", "ffn.down_": "w2_"}
        for name, w in weights:
            if name == "tok_emb_table.weight":
                put("model.embed_tokens.weight", w)
                # vLLM's in-place reload (`reload_weights`) rebuilds every
                # layer on its own, so the tied lm_head then has a weight of
                # its own. Left unloaded, it is copied (uninitialized) into
                # the shared embedding storage, which zeroed the embedding.
                if "lm_head.weight" in params:
                    put("lm_head.weight", w)
            elif name == "lm_head.weight":
                continue  # tied to the embedding
            elif name == "lm_head.bias":
                put("lm_head.bias", w)
            elif name == "rms_norm_f.weight":
                put("model.norm.weight", w)
            elif name == "rotary_emb.freqs":
                self.model.rope_freqs.copy_(w.to(self.model.rope_freqs.device))
            elif name.startswith("layers."):
                _, i_str, rest = name.split(".", 2)
                i = int(i_str)
                if rest in simple:
                    put(f"model.layers.{i}.{simple[rest]}", w)
                elif rest == "sa_heads.k_up.weight":
                    k_up[i] = w
                elif rest == "sa_heads.v_up.weight":
                    v_up[i] = w
                elif any(rest.startswith(m) for m in moe_prefix):
                    src = next(m for m in moe_prefix if rest.startswith(m))
                    suffix = rest[len(src):]
                    n, p = experts_param(i, moe_prefix[src] + suffix)
                    if suffix == "weight" and hasattr(p, "weight_loader"):
                        # bf16 experts go through FusedMoE's per-expert
                        # loader: vLLM's in-place reload only sees weights
                        # loaded by a weight_loader, and a direct copy left
                        # the experts at their old values.
                        assert w.shape == p.shape, (name, tuple(w.shape), tuple(p.shape))
                        h = w.shape[1] // 2
                        for e in range(w.shape[0]):
                            if src == "ffn.gate_up_":
                                p.weight_loader(p, w[e, :h], n, shard_id="w1", expert_id=e)
                                p.weight_loader(p, w[e, h:], n, shard_id="w3", expert_id=e)
                            else:
                                p.weight_loader(p, w[e], n, shard_id="w2", expert_id=e)
                        loaded.add(n)
                        continue
                    if w.dim() == 1 and p.dim() == 2:  # [E] -> [E, shards]
                        w = w[:, None].expand(p.shape)
                    assert w.shape == p.shape, (name, tuple(w.shape), tuple(p.shape))
                    p.data.copy_(w)
                    loaded.add(n)
                else:
                    raise KeyError(f"unexpected checkpoint key {name}")
            else:
                raise KeyError(f"unexpected checkpoint key {name}")

        for i in range(cfg.num_hidden_layers):
            ku = k_up[i].view(H, N, L)
            vu = v_up[i].view(H, D, L)
            kv_b = torch.zeros(H, N + D, cfg.kv_lora_rank, dtype=ku.dtype)
            kv_b[:, :N, :L] = ku
            kv_b[:, N:, :L] = vu
            put(f"model.layers.{i}.self_attn.kv_b_proj.weight",
                kv_b.view(H * (N + D), cfg.kv_lora_rank))
        return loaded
