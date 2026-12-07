"""Paged MLA decode with a per-(token, head) key scale: our QK-norm in the
absorbed (latent-space) form.

Our attention RMS-normalizes each head's full key k_h = [W_uk,h c ; r]
(nope part from the latent c, rope part r shared by all heads) before
q.k. The norm's gain is folded into the query by the model, which leaves
one scalar per key token and head:

    score[h, t] = (q_lat,h . c_t + q_pe,h . r_t) * inv_s[t, h] * sm_scale
    inv_s[t, h] = 1 / sqrt(mean(k_h(t)^2) + eps)

so the cache still holds only the latent, plus inv_s. A cache row is
`[c (latent) | inv_s (2 bf16 per head: hi, lo) | r (rope)]`; vLLM treats
`[c | inv_s]` as a `kv_lora_rank`-wide latent. The query's and W_UV's
entries for the inv_s slots are zero, so those slots only enter here.

Stage 1 is vLLM's grouped MLA kernel (`_fwd_grouped_kernel_stage1` in
vllm/v1/attention/ops/triton_decode_attention.py) with the inv_s multiply
added; stage 2 (merging the KV splits) is vLLM's own. Triton, so the same
code runs on A100 (sm_80) and consumer Blackwell (sm_120).
"""
import torch
from vllm.triton_utils import tl, triton
from vllm.v1.attention.ops.triton_decode_attention import (
    _decode_softmax_reducev_fwd,
    _page_stride,
)


@triton.jit
def _fwd_kernel_stage1_kscale(
    Q,
    K_Buffer,
    sm_scale,
    Req_to_tokens,
    B_Seqlen,
    Att_Out,
    stride_req_to_tokens_b,
    stride_qbs,
    stride_qh,
    stride_buf_kpbs,
    stride_buf_kbs,
    stride_mid_ob,
    stride_mid_oh,
    stride_mid_os,
    q_head_num: tl.constexpr,
    SCALE_OFF: tl.constexpr,  # column of head 0's inv_s hi slot
    BLOCK_DMODEL: tl.constexpr,
    BLOCK_DV: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_H: tl.constexpr,
    NUM_KV_SPLITS: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    Lk: tl.constexpr,
    Lv: tl.constexpr,
):
    cur_batch = tl.program_id(0)
    cur_head_id = tl.program_id(1)
    split_kv_id = tl.program_id(2)

    cur_head = cur_head_id * BLOCK_H + tl.arange(0, BLOCK_H)
    mask_h = cur_head < q_head_num

    offs_d = tl.arange(0, BLOCK_DMODEL)
    offs_dv = tl.arange(0, BLOCK_DV)
    mask_d = offs_d < Lk
    mask_dv = offs_dv < Lv
    cur_batch_seq_len = tl.load(B_Seqlen + cur_batch)

    offs_q = cur_batch * stride_qbs + cur_head[:, None] * stride_qh + offs_d[None, :]
    q = tl.load(Q + offs_q, mask=mask_h[:, None] & mask_d[None, :], other=0.0)

    kv_len_per_split = tl.cdiv(cur_batch_seq_len, NUM_KV_SPLITS)
    split_kv_start = kv_len_per_split * split_kv_id
    split_kv_end = tl.minimum(split_kv_start + kv_len_per_split, cur_batch_seq_len)

    e_max = tl.zeros([BLOCK_H], dtype=tl.float32) - float("inf")
    e_sum = tl.zeros([BLOCK_H], dtype=tl.float32)
    acc = tl.zeros([BLOCK_H, BLOCK_DV], dtype=tl.float32)

    if split_kv_end > split_kv_start:
        for start_n in tl.range(split_kv_start, split_kv_end, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            mask_n = offs_n < split_kv_end
            kv_page_number = tl.load(
                Req_to_tokens + stride_req_to_tokens_b * cur_batch + offs_n // PAGE_SIZE,
                mask=mask_n,
                other=0,
            ).to(tl.int64)
            kv_off = kv_page_number * stride_buf_kpbs + (offs_n % PAGE_SIZE) * stride_buf_kbs

            k = tl.load(
                K_Buffer + kv_off[None, :] + offs_d[:, None],
                mask=mask_n[None, :] & mask_d[:, None],
                other=0.0,
                cache_modifier=".cg",
            )
            qk = tl.dot(q, k.to(q.dtype))  # [BLOCK_H, BLOCK_N], fp32

            # Each head's key scale for these tokens: hi + lo (two bf16 slots
            # that together keep ~16 bits of mantissa)
            offs_s = kv_off[None, :] + (SCALE_OFF + 2 * cur_head)[:, None]
            mask_s = mask_h[:, None] & mask_n[None, :]
            s_hi = tl.load(K_Buffer + offs_s, mask=mask_s, other=0.0).to(tl.float32)
            s_lo = tl.load(K_Buffer + offs_s + 1, mask=mask_s, other=0.0).to(tl.float32)
            qk = qk * (s_hi + s_lo) * sm_scale
            qk = tl.where(mask_s, qk, float("-inf"))

            # MLA: the values are the latent itself (W_UV is applied later)
            v = tl.trans(k)
            n_e_max = tl.maximum(tl.max(qk, 1), e_max)
            re_scale = tl.exp(e_max - n_e_max)
            p = tl.exp(qk - n_e_max[:, None])
            acc *= re_scale[:, None]
            acc += tl.dot(p.to(v.dtype), v)
            e_sum = e_sum * re_scale + tl.sum(p, 1)
            e_max = n_e_max

        offs_mid_o = (
            cur_batch.to(tl.int64) * stride_mid_ob
            + cur_head[:, None] * stride_mid_oh
            + split_kv_id * stride_mid_os
            + offs_dv[None, :]
        )
        tl.store(
            Att_Out + offs_mid_o,
            acc / e_sum[:, None],
            mask=mask_h[:, None] & mask_dv[None, :],
        )
        offs_mid_lse = (
            cur_batch.to(tl.int64) * stride_mid_ob
            + cur_head * stride_mid_oh
            + split_kv_id * stride_mid_os
            + Lv
        )
        tl.store(Att_Out + offs_mid_lse, e_max + tl.log(e_sum), mask=mask_h)


def mla_decode_kscale(
    q: torch.Tensor,  # [B, H, Lk] = [absorbed nope (kv_lora_rank) | q_pe]
    kv_cache: torch.Tensor,  # [pages, PAGE_SIZE, 1, Lk]
    o: torch.Tensor,  # [B, H, kv_lora_rank]
    lse: torch.Tensor,  # [B, H]
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    attn_logits: torch.Tensor,  # [B, H, num_kv_splits, kv_lora_rank + 1] fp32
    num_kv_splits: int,
    sm_scale: float,
    page_size: int,
    kv_lora_rank: int,
    scale_off: int,
) -> None:
    Lk = kv_cache.shape[-1]
    Lv = kv_lora_rank
    B, H = q.shape[0], q.shape[1]
    BLOCK_H = 16
    # The latent tile covers [c | inv_s | r] in one dot (pow2 >= Lk)
    BLOCK_DMODEL = triton.next_power_of_2(Lk)
    BLOCK_DV = triton.next_power_of_2(Lv)
    grid = (B, triton.cdiv(H, BLOCK_H), num_kv_splits)
    _fwd_kernel_stage1_kscale[grid](
        q,
        kv_cache,
        sm_scale,
        block_table,
        seq_lens,
        attn_logits,
        block_table.stride(0),
        q.stride(0),
        q.stride(1),
        _page_stride(kv_cache, page_size),
        kv_cache.stride(-3),
        attn_logits.stride(0),
        attn_logits.stride(1),
        attn_logits.stride(2),
        q_head_num=H,
        SCALE_OFF=scale_off,
        BLOCK_DMODEL=BLOCK_DMODEL,
        BLOCK_DV=BLOCK_DV,
        BLOCK_N=32,
        BLOCK_H=BLOCK_H,
        NUM_KV_SPLITS=num_kv_splits,
        PAGE_SIZE=page_size,
        Lk=Lk,
        Lv=Lv,
        num_warps=4,
        num_stages=1 if BLOCK_DMODEL >= 1024 else 2,
    )
    v_buffer = kv_cache[..., :kv_lora_rank]
    _decode_softmax_reducev_fwd(
        attn_logits, q, o, lse, v_buffer, seq_lens, num_kv_splits, 0
    )


_NATIVE_GATHER_WIDTHS = (320, 512, 576)


def gather_cache_torch(
    src_cache: torch.Tensor,  # [blocks, block_size, width]
    dst: torch.Tensor,  # [>= num_tokens, width]
    block_table: torch.Tensor,  # [seqs, max_blocks]
    cu_seq_lens: torch.Tensor,  # [seqs + 1] start of each seq in dst
    token_to_seq: torch.Tensor,  # [>= num_tokens]
    num_tokens: int,
    seq_starts: torch.Tensor | None,  # [seqs] first cached position to read
    unpack=None,  # fp8_cache.Fp8RowLayout: src rows are packed FP8 rows
    chunk: int = 4096,
) -> None:
    """Same result as vLLM's `gather_and_maybe_dequant_cache` for a 16-bit
    cache: dst[i] = the cached row of token i, i.e. position
    (i - cu_seq_lens[s]) + seq_starts[s] of sequence s = token_to_seq[i].
    The CUDA op only supports row widths 320/512/576. With `unpack`, rows
    are FP8-packed and written to dst as 16-bit rows, `chunk` tokens at a
    time (bounded temporaries: vLLM's gather workspace can be large)."""
    bs = src_cache.shape[1]
    for t0 in range(0, num_tokens, chunk):
        t1 = min(t0 + chunk, num_tokens)
        seq = token_to_seq[t0:t1].long()
        pos = torch.arange(t0, t1, device=dst.device) - cu_seq_lens[seq].long()
        if seq_starts is not None:
            pos = pos + seq_starts[seq].long()
        blk = block_table[seq, pos // bs].long()
        rows = src_cache[blk, pos % bs]
        if unpack is not None:
            from .fp8_cache import unpack_rows
            rows = unpack_rows(rows, unpack)
        dst[t0:t1] = rows


def patch_context_gather() -> None:
    """Route vLLM's chunked-prefill context gather to `gather_cache_torch`
    for row widths its CUDA kernel doesn't support (ours is latent + 2 *
    heads + rope)."""
    from vllm import _custom_ops as ops
    if getattr(ops.gather_and_maybe_dequant_cache, "_modern_vllm", False):
        return
    native = ops.gather_and_maybe_dequant_cache

    def gather(src_cache, dst, block_table, cu_seq_lens, token_to_seq,
               num_tokens, kv_cache_dtype, scale, seq_starts=None):
        from . import fp8_cache
        layout = fp8_cache.FP8_LAYOUT
        if layout is not None:  # packed FP8 rows -> 16-bit rows
            assert src_cache.shape[-1] == layout.row_elems, src_cache.shape
            gather_cache_torch(src_cache, dst, block_table, cu_seq_lens, token_to_seq,
                               num_tokens, seq_starts, unpack=layout)
            return None
        if src_cache.shape[-1] in _NATIVE_GATHER_WIDTHS:
            return native(src_cache, dst, block_table, cu_seq_lens, token_to_seq,
                          num_tokens, kv_cache_dtype, scale, seq_starts)
        assert kv_cache_dtype in ("auto", "bfloat16", "float16"), kv_cache_dtype
        return gather_cache_torch(src_cache, dst, block_table, cu_seq_lens,
                                  token_to_seq, num_tokens, seq_starts)

    gather._modern_vllm = True  # type: ignore[attr-defined]
    ops.gather_and_maybe_dequant_cache = gather
