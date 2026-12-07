"""vLLM's Triton MLA backend, adapted to our QK-norm (see mla_kernel.py).

Prefill (dense MHA over up-projected keys, vLLM's `forward_mha`): the
model already passes the normalized query with the k_norm gain folded in,
so each up-projected key [k_nope | k_pe] only needs dividing by its own
RMS. `_concat_k_nope_k_pe` is where vLLM assembles those keys, for the new
tokens and for chunked-prefill context read back from the cache alike.

Decode (MQA over the latent cache, `forward_mqa`): vLLM's Triton path with
`mla_kernel.mla_decode_kscale`, which reads each cached token's per-head
key scale.

With the FP8 KV cache (`fp8_layout` set, fp8_cache.py) rows are packed:
the cache write, decode kernel and context gather use that file's versions.
"""
from typing import ClassVar

import torch
from vllm import envs
from vllm.v1.attention.backends.mla.prefill.flash_attn import (
    FlashAttnPrefillBackend,
)
from vllm.v1.attention.backends.mla.prefill.selector import MLADimensions
from vllm.v1.attention.backends.mla.triton_mla import (
    TritonMLABackend,
    TritonMLAImpl,
    _compute_num_kv_splits,
)
from vllm.v1.worker.workspace import (
    current_workspace_manager,
    is_workspace_manager_initialized,
)

from . import fp8_cache
from .mla_kernel import mla_decode_kscale


class KScaleMLAImpl(TritonMLAImpl):
    # Set by the model (config): latent width without the scale slots, and
    # the k_norm epsilon.
    latent_dim: ClassVar[int] = 0
    qk_norm_eps: ClassVar[float] = 1e-6

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        assert self.kv_cache_dtype in ("auto", "bfloat16", "float16"), (
            "the key-scale MLA backend needs a 16-bit KV cache")
        assert self.dcp_world_size == 1, "decode context parallelism"
        assert self.decode_sliding_window is None
        assert self.latent_dim + 2 * self.num_heads == self.kv_lora_rank

    def do_kv_cache_update(self, kv_c_normed, k_pe, kv_cache, slot_mapping,
                           kv_cache_dtype, k_scale, skip_scale=False) -> None:
        layout = fp8_cache.FP8_LAYOUT
        if layout is None:
            return super().do_kv_cache_update(  # type: ignore[misc]
                kv_c_normed, k_pe, kv_cache, slot_mapping, kv_cache_dtype, k_scale,
                skip_scale)
        fp8_cache.pack_fp8_rows(kv_c_normed, k_pe.squeeze(1), kv_cache, slot_mapping,
                                layout)

    def _concat_k_nope_k_pe(
            self, k_nope: torch.Tensor, k_pe: torch.Tensor) -> torch.Tensor:
        k = super()._concat_k_nope_k_pe(k_nope, k_pe)  # a new tensor
        # 1/RMS per key in fp32 without fp32 copies of k (chunked-prefill
        # context can be hundreds of MiB of keys); the in-place multiply
        # computes in fp32 and rounds once
        ms = torch.linalg.vector_norm(k, dim=-1, keepdim=True, dtype=torch.float32)
        inv = torch.rsqrt(ms.square_().div_(k.shape[-1]).add_(self.qk_norm_eps))
        return k.mul_(inv)

    def forward_mqa(self, q, kv_c_and_k_pe_cache, attn_metadata, layer):
        assert kv_c_and_k_pe_cache.numel() > 0
        assert attn_metadata.decode is not None
        if type(q) is tuple:
            q = torch.cat(q, dim=-1)
        assert isinstance(q, torch.Tensor)
        B, H = q.shape[0], q.shape[1]
        o = torch.zeros(B, H, self.kv_lora_rank, dtype=q.dtype, device=q.device)
        lse = torch.zeros(B, H, dtype=q.dtype, device=q.device)
        num_kv_splits = 1 if envs.VLLM_BATCH_INVARIANT else \
            _compute_num_kv_splits(attn_metadata.max_seq_len, self._sm_count)
        logits_shape = (B, H, num_kv_splits, self.kv_lora_rank + 1)
        if is_workspace_manager_initialized():
            (attn_logits,) = current_workspace_manager().get_simultaneous(
                (logits_shape, torch.float32))
        else:
            attn_logits = torch.empty(
                logits_shape, dtype=torch.float32, device=q.device)

        kv_cache = kv_c_and_k_pe_cache.unsqueeze(2)  # [pages, page, 1, Lk]
        block_table = attn_metadata.decode.block_table
        seq_lens = attn_metadata.decode.seq_lens
        num_decodes = seq_lens.shape[0]
        query_len, rem = divmod(B, num_decodes) if num_decodes else (1, 0)
        assert rem == 0
        if query_len > 1:  # uniform multi-token decode (spec decoding)
            block_table = block_table.repeat_interleave(query_len, dim=0)
            if attn_metadata.causal:
                offsets = torch.arange(
                    1 - query_len, 1, device=seq_lens.device,
                    dtype=seq_lens.dtype)
                seq_lens = (seq_lens.unsqueeze(1) + offsets).flatten()\
                    .clamp(min=0)
            else:
                seq_lens = seq_lens.repeat_interleave(query_len)

        if fp8_cache.FP8_LAYOUT is not None:
            fp8_cache.mla_decode_fp8(
                q, kv_c_and_k_pe_cache, o, lse, block_table, seq_lens, attn_logits,
                num_kv_splits, self.scale, self.kv_lora_rank, fp8_cache.FP8_LAYOUT)
            return o, lse
        mla_decode_kscale(
            q, kv_cache, o, lse, block_table, seq_lens, attn_logits,
            num_kv_splits, self.scale, kv_cache.size(1), self.kv_lora_rank,
            scale_off=self.latent_dim)
        return o, lse


class FlashAttnPrefill(FlashAttnPrefillBackend):
    """vLLM's FlashAttention MLA prefill. vLLM whitelists DeepSeek/GLM head
    dims; FA2 itself supports our 96 (= 64 nope + 32 rope, and v 96)."""

    @classmethod
    def supports_mla_dimensions(cls, mla_dimensions: MLADimensions) -> bool:
        return True


class KScaleMLABackend(TritonMLABackend):
    @staticmethod
    def get_impl_cls() -> type[KScaleMLAImpl]:
        return KScaleMLAImpl
