"""FP8 MLA KV cache (config `kv_cache_fp8`): the latent is stored as FP8
E4M3 with one fp32 scale per 128 values, the rest stays 16-bit.

A cache row per token and layer (bytes, for latent 384, 16 heads, rope 32):

    [0, L)                 latent c as FP8 E4M3            384
    [L, L + 4 NT)          fp32 scale per 128-value tile    12  (NT = L / 128)
    [.., + 4 H)            key scales inv_s, (hi, lo) bf16  64  (see mla_kernel.py)
    [.., + 2 R)            rotated RoPE key, bf16           64
                                                           ---
                                                           524 (vs 896 in bf16)

vLLM still sees a bf16 cache (`kv_cache_dtype="auto"`), just with narrower
rows (`row_elems` bf16 values); everything that touches a row goes through
this file:
  * the model rounds the latent to FP8 itself (`fp8_tile_qdq`) before
    computing the key scales and running attention, so prefill, decode and
    the accuracy simulation (tests/sim_accuracy.py --fp8-kv, "fp8kv_tile")
    all see the same rounded latent;
  * `pack_fp8_rows` writes rows (replaces concat_and_cache_mla);
  * `mla_decode_fp8` is mla_kernel's decode kernel reading packed rows;
  * `unpack_rows` gathers rows back to [c | inv_s | k_pe] in bf16 for
    chunked-prefill context.
Scale per tile = max|x| / 448, values rounded to nearest even, as in the
simulation; re-quantizing an already rounded latent reproduces its codes.

GPUs before sm_89 (A100) have no FP8 type in Triton. There the write
rounds in torch (whose FP8 conversion works everywhere) and the kernel only
stores the bytes, and decode turns each E4M3 byte into fp16 with integer
ops: moving the sign, exponent and mantissa bits into fp16's positions
gives exactly value / 256 (the exponent biases differ by 8; E4M3
subnormals land on fp16 subnormals), and the 256 goes into the tile scale.
"""
import os
from dataclasses import dataclass

import torch
from vllm.triton_utils import tl, triton
from vllm.v1.attention.ops.triton_decode_attention import (
    _decode_softmax_reducev_fwd,
    _page_stride,
)


def _strides_bytes(kv_cache: torch.Tensor) -> tuple[int, int]:
    """(page stride, token stride) in bytes of a [pages, page_size, row]
    cache (the page stride is read, not assumed: views can have gaps)."""
    kc4 = kv_cache.unsqueeze(2) if kv_cache.dim() == 3 else kv_cache
    esz = kv_cache.element_size()
    return _page_stride(kc4, kc4.shape[1]) * esz, kc4.stride(1) * esz

FP8_MAX = 448.0
TILE = 128


def native_fp8(device: torch.device | None = None) -> bool:
    """Triton has the E4M3 type (float8e4nv) from sm_89 (Ada, Hopper, Blackwell).
    MODERN_VLLM_NO_NATIVE_FP8=1 forces the sm_80 path (for testing it on newer GPUs)."""
    if os.environ.get("MODERN_VLLM_NO_NATIVE_FP8") == "1":
        return False
    return torch.cuda.get_device_capability(device) >= (8, 9)


@dataclass(frozen=True)
class Fp8RowLayout:
    latent: int  # L
    heads: int  # H (2 bf16 key-scale slots each)
    rope: int  # R

    @property
    def tiles(self) -> int:
        assert self.latent % TILE == 0, self.latent
        return self.latent // TILE

    @property
    def scale_off(self) -> int:  # byte offsets
        return self.latent

    @property
    def inv_off(self) -> int:
        return self.scale_off + 4 * self.tiles

    @property
    def rope_off(self) -> int:
        return self.inv_off + 4 * self.heads

    @property
    def row_bytes(self) -> int:
        return self.rope_off + 2 * self.rope

    @property
    def row_elems(self) -> int:
        """Row width in bf16 elements (what vLLM allocates)."""
        assert self.row_bytes % 4 == 0  # keeps every row's fp32 scales aligned
        return self.row_bytes // 2


# Set by the model (config.kv_cache_fp8) before the attention layers exist;
# one layout per process, like KScaleMLAImpl's class variables.
FP8_LAYOUT: "Fp8RowLayout | None" = None


def fp8_tile_qdq(c: torch.Tensor) -> torch.Tensor:
    """Round the latent [T, L] to FP8 E4M3 with a scale per 128 values."""
    T, L = c.shape
    x = c.float().view(T, L // TILE, TILE)
    scale = (x.abs().amax(-1, keepdim=True) / FP8_MAX).clamp_min(1e-12)
    q = (x / scale).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    return (q.float() * scale).view(T, L).to(c.dtype)


@triton.jit
def _pack_kernel(
    C,  # [T, >= L + 2H] bf16: [c | inv_s pairs]
    stride_c,
    Q8,  # [T, L] uint8 FP8 codes and
    S8,  # [T, NT] fp32 tile scales, computed in torch (PRE; else unused)
    KPE,  # [T, R] bf16
    stride_kpe,
    SLOT,  # [T] int64, < 0 = padding
    CACHE,  # uint8 view of the cache
    page_stride,  # bytes
    tok_stride,  # bytes
    PAGE_SIZE: tl.constexpr,
    L: tl.constexpr,
    NT: tl.constexpr,
    NT_P2: tl.constexpr,
    TILE_: tl.constexpr,
    NS: tl.constexpr,  # 2 H
    R: tl.constexpr,
    INV_OFF: tl.constexpr,
    ROPE_OFF: tl.constexpr,
    PRE: tl.constexpr,  # no Triton FP8 type (sm < 89): codes come from torch
):
    t = tl.program_id(0)
    slot = tl.load(SLOT + t).to(tl.int64)
    if slot < 0:
        return
    base = CACHE + (slot // PAGE_SIZE) * page_stride + (slot % PAGE_SIZE) * tok_stride

    tiles = tl.arange(0, NT_P2)
    offs = tiles[:, None] * TILE_ + tl.arange(0, TILE_)[None, :]
    mask = (tiles < NT)[:, None]
    if PRE:
        q = tl.load(Q8 + t * L + offs, mask=mask, other=0)
        scale = tl.load(S8 + t * NT + tiles, mask=tiles < NT, other=0.0)
    else:
        x = tl.load(C + t * stride_c + offs, mask=mask, other=0.0).to(tl.float32)
        scale = tl.maximum(tl.max(tl.abs(x), 1) / 448.0, 1e-12)
        y = tl.minimum(tl.maximum(x / scale[:, None], -448.0), 448.0)
        q = y.to(tl.float8e4nv).to(tl.uint8, bitcast=True)
    tl.store(base + offs, q, mask=mask)
    tl.store((base + L).to(tl.pointer_type(tl.float32)) + tiles, scale, mask=tiles < NT)

    s = tl.arange(0, NS)
    inv = tl.load(C + t * stride_c + L + s)
    tl.store((base + INV_OFF).to(tl.pointer_type(tl.bfloat16)) + s, inv)
    r = tl.arange(0, R)
    kpe = tl.load(KPE + t * stride_kpe + r)
    tl.store((base + ROPE_OFF).to(tl.pointer_type(tl.bfloat16)) + r, kpe)


def pack_fp8_rows(kv_c: torch.Tensor, k_pe: torch.Tensor, kv_cache: torch.Tensor,
                  slot_mapping: torch.Tensor, layout: Fp8RowLayout) -> None:
    """kv_c: [T, L + 2H] bf16 ([c | inv_s pairs]); k_pe: [T, R];
    kv_cache: [pages, page_size, row_elems] bf16."""
    T = slot_mapping.numel()
    if T == 0 or kv_cache.numel() == 0:
        return
    assert kv_cache.shape[-1] == layout.row_elems, kv_cache.shape
    assert kv_c.stride(-1) == 1 and k_pe.stride(-1) == 1
    page_size = kv_cache.shape[1]
    page_stride, tok_stride = _strides_bytes(kv_cache)
    pre = not native_fp8(kv_cache.device)
    q8 = s8 = kv_c  # placeholders, unused by the native path
    if pre:  # same rounding as the kernel's (and fp8_tile_qdq's), in torch
        L = layout.latent
        x = kv_c[:T, :L].float().view(T, layout.tiles, TILE)
        s8 = (x.abs().amax(-1, keepdim=True) / FP8_MAX).clamp_min(1e-12)
        q8 = (x / s8).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn).view(torch.uint8)
        q8, s8 = q8.reshape(T, L).contiguous(), s8.reshape(T, layout.tiles).contiguous()
    _pack_kernel[(T,)](
        kv_c, kv_c.stride(0), q8, s8, k_pe, k_pe.stride(0), slot_mapping.flatten(),
        kv_cache.view(torch.uint8), page_stride, tok_stride,
        PAGE_SIZE=page_size, L=layout.latent, NT=layout.tiles,
        NT_P2=triton.next_power_of_2(layout.tiles), TILE_=TILE,
        NS=2 * layout.heads, R=layout.rope,
        INV_OFF=layout.inv_off, ROPE_OFF=layout.rope_off, PRE=pre,
    )


def unpack_rows(rows: torch.Tensor, layout: Fp8RowLayout,
                dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    """rows: [N, row_elems] bf16 (packed) -> [N, L + 2H + R], the row as a
    16-bit cache would hold it (dtype=float32: the exact dequantized latent)."""
    N = rows.shape[0]
    b = rows.contiguous().view(torch.uint8).view(N, layout.row_bytes)
    L = layout.latent
    q = b[:, :L].view(torch.float8_e4m3fn).float().view(N, layout.tiles, TILE)
    scale = b[:, L:layout.inv_off].contiguous().view(torch.float32).view(N, layout.tiles, 1)
    c = (q * scale).view(N, L).to(dtype)
    inv = b[:, layout.inv_off:layout.rope_off].contiguous().view(torch.bfloat16)
    kpe = b[:, layout.rope_off:].contiguous().view(torch.bfloat16)
    return torch.cat([c, inv.to(dtype), kpe.to(dtype)], dim=-1)


@triton.jit
def _tile_scores(q_ptr, row, t: tl.constexpr, offs_c, mask_hq, mask_n, TILE_: tl.constexpr,
                 L: tl.constexpr, BLOCK_N: tl.constexpr, NATIVE: tl.constexpr):
    """Tile t of the latent: fp16 query tile, FP8 keys as fp16 (exact), the
    tile's scale applied to the [H, N] product instead of to every key."""
    qt = tl.load(q_ptr + t * TILE_ + offs_c[None, :], mask=mask_hq, other=0.0).to(tl.float16)
    k8 = tl.load(row[None, :] + t * TILE_ + offs_c[:, None], mask=mask_n[None, :], other=0,
                 cache_modifier=".cg")
    st = tl.load((row + L).to(tl.pointer_type(tl.float32)) + t, mask=mask_n, other=0.0)
    if NATIVE:
        kt = k8.to(tl.float8e4nv, bitcast=True).to(tl.float16)  # [TILE, N]
    else:  # E4M3 bits moved into fp16's places = value / 256, exactly
        b = k8.to(tl.uint16)
        kt = (((b & 0x7F) << 7) | ((b & 0x80) << 8)).to(tl.float16, bitcast=True)
        st = st * 256.0
    return tl.dot(qt, kt) * st[None, :], kt, st


@triton.jit
def _fwd_kernel_stage1_fp8(
    Q,  # [B, H, kv_lora_rank + R]: [absorbed latent query | zeros | q_pe]
    CACHE,  # uint8 view
    sm_scale,
    Req_to_tokens,
    B_Seqlen,
    Att_Out,
    stride_req_to_tokens_b,
    stride_qbs,
    stride_qh,
    page_stride,  # bytes
    tok_stride,  # bytes
    stride_mid_ob,
    stride_mid_oh,
    stride_mid_os,
    q_head_num: tl.constexpr,
    L: tl.constexpr,
    TILE_: tl.constexpr,
    NT: tl.constexpr,  # 1..4 latent tiles
    KV_RANK: tl.constexpr,  # columns of the latent part of Q / the output
    R: tl.constexpr,
    INV_OFF: tl.constexpr,
    ROPE_OFF: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_H: tl.constexpr,
    NUM_KV_SPLITS: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    NATIVE: tl.constexpr,  # Triton FP8 type available (sm >= 89)
):
    """vLLM's grouped MLA decode (as mla_kernel.py) over packed FP8 rows.
    The latent is handled per 128-value tile, each with its own [H, TILE]
    output accumulator, so the scales multiply [H, N] tiles only."""
    cur_batch = tl.program_id(0)
    cur_head_id = tl.program_id(1)
    split_kv_id = tl.program_id(2)

    cur_head = cur_head_id * BLOCK_H + tl.arange(0, BLOCK_H)
    mask_h = cur_head < q_head_num
    offs_c = tl.arange(0, TILE_)
    offs_r = tl.arange(0, R)
    cur_batch_seq_len = tl.load(B_Seqlen + cur_batch)

    q_ptr = Q + cur_batch * stride_qbs + cur_head[:, None] * stride_qh
    mask_hq = mask_h[:, None]
    q_pe = tl.load(q_ptr + KV_RANK + offs_r[None, :], mask=mask_hq, other=0.0)

    kv_len_per_split = tl.cdiv(cur_batch_seq_len, NUM_KV_SPLITS)
    split_kv_start = kv_len_per_split * split_kv_id
    split_kv_end = tl.minimum(split_kv_start + kv_len_per_split, cur_batch_seq_len)

    e_max = tl.zeros([BLOCK_H], dtype=tl.float32) - float("inf")
    e_sum = tl.zeros([BLOCK_H], dtype=tl.float32)
    acc0 = tl.zeros([BLOCK_H, TILE_], dtype=tl.float32)
    acc1 = tl.zeros([BLOCK_H, TILE_], dtype=tl.float32)
    acc2 = tl.zeros([BLOCK_H, TILE_], dtype=tl.float32)
    acc3 = tl.zeros([BLOCK_H, TILE_], dtype=tl.float32)

    if split_kv_end > split_kv_start:
        for start_n in tl.range(split_kv_start, split_kv_end, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            mask_n = offs_n < split_kv_end
            kv_page_number = tl.load(
                Req_to_tokens + stride_req_to_tokens_b * cur_batch + offs_n // PAGE_SIZE,
                mask=mask_n,
                other=0,
            ).to(tl.int64)
            row = CACHE + kv_page_number * page_stride + (offs_n % PAGE_SIZE) * tok_stride

            kr = tl.load((row + ROPE_OFF).to(tl.pointer_type(tl.bfloat16))[None, :]
                         + offs_r[:, None], mask=mask_n[None, :], other=0.0)
            qk = tl.dot(q_pe, kr.to(q_pe.dtype))  # [BLOCK_H, BLOCK_N], fp32
            s0, k0, sc0 = _tile_scores(q_ptr, row, 0, offs_c, mask_hq, mask_n, TILE_, L, BLOCK_N,
                                       NATIVE)
            qk += s0
            if NT > 1:
                s1, k1, sc1 = _tile_scores(q_ptr, row, 1, offs_c, mask_hq, mask_n, TILE_, L,
                                           BLOCK_N, NATIVE)
                qk += s1
            if NT > 2:
                s2, k2, sc2 = _tile_scores(q_ptr, row, 2, offs_c, mask_hq, mask_n, TILE_, L,
                                           BLOCK_N, NATIVE)
                qk += s2
            if NT > 3:
                s3, k3, sc3 = _tile_scores(q_ptr, row, 3, offs_c, mask_hq, mask_n, TILE_, L,
                                           BLOCK_N, NATIVE)
                qk += s3

            inv_row = (row + INV_OFF).to(tl.pointer_type(tl.bfloat16))
            offs_s = inv_row[None, :] + (2 * cur_head)[:, None]
            mask_s = mask_h[:, None] & mask_n[None, :]
            s_hi = tl.load(offs_s, mask=mask_s, other=0.0).to(tl.float32)
            s_lo = tl.load(offs_s + 1, mask=mask_s, other=0.0).to(tl.float32)
            qk = qk * (s_hi + s_lo) * sm_scale
            qk = tl.where(mask_s, qk, float("-inf"))

            n_e_max = tl.maximum(tl.max(qk, 1), e_max)
            re_scale = tl.exp(e_max - n_e_max)
            p = tl.exp(qk - n_e_max[:, None])
            e_sum = e_sum * re_scale + tl.sum(p, 1)
            e_max = n_e_max
            # values = the dequantized latent: per tile, fold its scale into p
            acc0 = acc0 * re_scale[:, None] + tl.dot(
                (p * sc0[None, :]).to(tl.float16), tl.trans(k0))
            if NT > 1:
                acc1 = acc1 * re_scale[:, None] + tl.dot(
                    (p * sc1[None, :]).to(tl.float16), tl.trans(k1))
            if NT > 2:
                acc2 = acc2 * re_scale[:, None] + tl.dot(
                    (p * sc2[None, :]).to(tl.float16), tl.trans(k2))
            if NT > 3:
                acc3 = acc3 * re_scale[:, None] + tl.dot(
                    (p * sc3[None, :]).to(tl.float16), tl.trans(k3))

        out_base = (
            cur_batch.to(tl.int64) * stride_mid_ob
            + cur_head[:, None] * stride_mid_oh
            + split_kv_id * stride_mid_os
        )
        inv_sum = 1.0 / e_sum[:, None]
        tl.store(Att_Out + out_base + offs_c[None, :], acc0 * inv_sum, mask=mask_hq)
        if NT > 1:
            tl.store(Att_Out + out_base + TILE_ + offs_c[None, :], acc1 * inv_sum, mask=mask_hq)
        if NT > 2:
            tl.store(Att_Out + out_base + 2 * TILE_ + offs_c[None, :], acc2 * inv_sum,
                     mask=mask_hq)
        if NT > 3:
            tl.store(Att_Out + out_base + 3 * TILE_ + offs_c[None, :], acc3 * inv_sum,
                     mask=mask_hq)
        # Columns L..KV_RANK (the key-scale slots) are 0
        offs_z = tl.arange(0, KV_RANK - L)
        tl.store(Att_Out + out_base + L + offs_z[None, :],
                 tl.zeros([BLOCK_H, KV_RANK - L], dtype=tl.float32), mask=mask_hq)
        offs_mid_lse = (
            cur_batch.to(tl.int64) * stride_mid_ob
            + cur_head * stride_mid_oh
            + split_kv_id * stride_mid_os
            + KV_RANK
        )
        tl.store(Att_Out + offs_mid_lse, e_max + tl.log(e_sum), mask=mask_h)


def mla_decode_fp8(
    q: torch.Tensor,  # [B, H, kv_lora_rank + R]
    kv_cache: torch.Tensor,  # [pages, PAGE_SIZE, (1,) row_elems] bf16 (packed rows)
    o: torch.Tensor,  # [B, H, kv_lora_rank]
    lse: torch.Tensor,  # [B, H]
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    attn_logits: torch.Tensor,  # [B, H, num_kv_splits, kv_lora_rank + 1] fp32
    num_kv_splits: int,
    sm_scale: float,
    kv_lora_rank: int,
    layout: Fp8RowLayout,
) -> None:
    B, H = q.shape[0], q.shape[1]
    assert q.shape[-1] == kv_lora_rank + layout.rope
    assert kv_cache.shape[-1] == layout.row_elems, kv_cache.shape
    page_size = kv_cache.shape[1]
    page_stride, tok_stride = _strides_bytes(kv_cache)
    assert 1 <= layout.tiles <= 4, layout
    # zero-fill width (the key-scale slots) must be a power of 2 for tl.arange
    assert triton.next_power_of_2(kv_lora_rank - layout.latent) == kv_lora_rank - layout.latent
    BLOCK_H = 16
    grid = (B, triton.cdiv(H, BLOCK_H), num_kv_splits)
    _fwd_kernel_stage1_fp8[grid](
        q, kv_cache.view(torch.uint8), sm_scale, block_table, seq_lens, attn_logits,
        block_table.stride(0), q.stride(0), q.stride(1), page_stride, tok_stride,
        attn_logits.stride(0), attn_logits.stride(1), attn_logits.stride(2),
        q_head_num=H, L=layout.latent, TILE_=TILE, NT=layout.tiles, KV_RANK=kv_lora_rank,
        R=layout.rope, INV_OFF=layout.inv_off, ROPE_OFF=layout.rope_off,
        BLOCK_N=32, BLOCK_H=BLOCK_H,
        NUM_KV_SPLITS=num_kv_splits, PAGE_SIZE=page_size,
        NATIVE=native_fp8(kv_cache.device), num_warps=4, num_stages=2,
    )
    # Stage 2 (merge the KV splits) only reads the width of its v_buffer
    _decode_softmax_reducev_fwd(
        attn_logits, q, o, lse, o[:1, :1], seq_lens, num_kv_splits, 0)
