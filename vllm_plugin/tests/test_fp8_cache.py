"""Checks of the FP8 KV cache kernels (modern_vllm/fp8_cache.py) on a GPU
with vLLM installed:

    python vllm_plugin/tests/test_fp8_cache.py

1. pack -> context gather (unpack) returns [fp8-rounded c | inv_s | k_pe],
   the rounding matching the torch reference `fp8_tile_qdq`;
2. the FP8 decode kernel on packed rows matches the bf16 key-scale kernel
   (mla_kernel.mla_decode_kscale) run on the same rows unpacked to a bf16
   cache, and an fp32 torch reference.

On sm_89+ it also checks that the sm_80 write path (no Triton FP8 type)
writes the same bytes; MODERN_VLLM_NO_NATIVE_FP8=1 runs everything on that
path.
"""
import os

import torch
from modern_vllm import fp8_cache
from modern_vllm.mla_kernel import (
    mla_decode_kscale,
    patch_context_gather,
)

torch.manual_seed(0)
dev = "cuda"
L, H, R = 384, 16, 32
KV_RANK = L + 2 * H
layout = fp8_cache.Fp8RowLayout(L, H, R)
assert layout.row_elems == 262 and layout.row_bytes == 524, layout
PAGES, PS = 96, 16
B = 6
seq_lens = torch.tensor([1, 17, 64, 200, 333, 512], device=dev, dtype=torch.int32)
max_blocks = (int(seq_lens.max()) + PS - 1) // PS

# Each sequence gets distinct random pages; token positions -> slots
perm = torch.randperm(PAGES, device=dev)
block_table = torch.zeros(B, max_blocks, dtype=torch.int32, device=dev)
used = 0
for b in range(B):
    nb = (int(seq_lens[b]) + PS - 1) // PS
    block_table[b, :nb] = perm[used:used + nb]
    used += nb
assert used <= PAGES

T = int(seq_lens.sum())
c = torch.randn(T, L, device=dev) * torch.rand(T, 1, device=dev) * 4  # varied magnitudes
c = c.bfloat16()
inv = torch.rand(T, H, device=dev, dtype=torch.float32) + 0.5
hi = inv.bfloat16()
lo = (inv - hi.float()).bfloat16()
inv_pairs = torch.stack([hi, lo], -1).view(T, 2 * H)
k_pe = torch.randn(T, R, device=dev).bfloat16()
kv_c = torch.cat([c, inv_pairs], -1)

seq_of = torch.repeat_interleave(torch.arange(B, device=dev), seq_lens.long())
pos = torch.cat([torch.arange(int(n), device=dev) for n in seq_lens])
slots = block_table[seq_of, pos // PS].long() * PS + pos % PS
# padding entries must be skipped
slots_pad = torch.cat([slots, torch.full((5,), -1, device=dev, dtype=torch.long)])
kv_c_pad = torch.cat([kv_c, torch.randn(5, KV_RANK, device=dev).bfloat16()])
k_pe_pad = torch.cat([k_pe, torch.randn(5, R, device=dev).bfloat16()])

cache = torch.zeros(PAGES, PS, layout.row_elems, dtype=torch.bfloat16, device=dev)
fp8_cache.pack_fp8_rows(kv_c_pad, k_pe_pad, cache, slots_pad, layout)
native = fp8_cache.native_fp8()
print(f"native Triton FP8: {native} (sm_{''.join(map(str, torch.cuda.get_device_capability()))})")
if native:  # the sm < 89 write path (rounding in torch) must give the same bytes
    os.environ["MODERN_VLLM_NO_NATIVE_FP8"] = "1"
    cache_e = torch.zeros_like(cache)
    fp8_cache.pack_fp8_rows(kv_c_pad, k_pe_pad, cache_e, slots_pad, layout)
    del os.environ["MODERN_VLLM_NO_NATIVE_FP8"]
    assert torch.equal(cache.view(torch.uint8), cache_e.view(torch.uint8)), "emulated pack"
    print("sm_80 write path: identical bytes")

# --- 1. unpack through the patched context gather
fp8_cache.FP8_LAYOUT = layout
patch_context_gather()
from vllm import _custom_ops as ops  # noqa: E402

cu = torch.zeros(B + 1, dtype=torch.int32, device=dev)
cu[1:] = seq_lens.cumsum(0)
dst = torch.empty(T + 3, KV_RANK + R, dtype=torch.bfloat16, device=dev)
ops.gather_and_maybe_dequant_cache(cache, dst, block_table, cu, seq_of.int(), T, "auto",
                                   torch.ones(1, device=dev), None)
ref_c = fp8_cache.fp8_tile_qdq(c)
got_c = dst[:T, :L]
mism = (got_c != ref_c).float().mean().item()
rel = ((got_c.float() - ref_c.float()).abs().max() / ref_c.float().abs().max()).item()
print(f"unpack: latent mismatches vs torch rounding {mism:.2e} of values, max rel {rel:.2e}")
assert mism < 1e-3 and rel < 0.07, (mism, rel)
assert torch.equal(dst[:T, L:KV_RANK], inv_pairs), "key scales"
assert torch.equal(dst[:T, KV_RANK:], k_pe), "rope key"
# re-packing the rounded latent reproduces it (what the model does)
cache2 = torch.zeros_like(cache)
fp8_cache.pack_fp8_rows(torch.cat([ref_c, inv_pairs], -1), k_pe, cache2, slots, layout)
dst2 = torch.empty_like(dst)
ops.gather_and_maybe_dequant_cache(cache2, dst2, block_table, cu, seq_of.int(), T, "auto",
                                   torch.ones(1, device=dev), None)
re_rel = ((dst2[:T, :L].float() - ref_c.float()).abs().max()
          / ref_c.float().abs().max()).item()
print(f"re-pack of rounded latent: max rel change {re_rel:.2e}")
assert re_rel < 1e-2

# --- 2. decode: FP8 kernel vs bf16 kernel on the unpacked rows vs torch
bf16_cache = torch.zeros(PAGES, PS, KV_RANK + R, dtype=torch.bfloat16, device=dev)
bf16_cache.view(-1, KV_RANK + R)[slots] = dst[:T]
q = torch.randn(B, H, KV_RANK + R, device=dev).bfloat16()
q[:, :, L:KV_RANK] = 0  # the absorbed query is zero on the key-scale slots
scale = 96 ** -0.5
for splits in (1, 4):
    outs = {}
    for name in ("fp8", "bf16"):
        o = torch.zeros(B, H, KV_RANK, dtype=torch.bfloat16, device=dev)
        lse = torch.zeros(B, H, dtype=torch.bfloat16, device=dev)
        logits = torch.full((B, H, splits, KV_RANK + 1), float("nan"), device=dev)
        if name == "fp8":
            fp8_cache.mla_decode_fp8(q, cache, o, lse, block_table, seq_lens, logits,
                                     splits, scale, KV_RANK, layout)
        else:
            mla_decode_kscale(q, bf16_cache.unsqueeze(2), o, lse, block_table, seq_lens,
                              logits, splits, scale, PS, KV_RANK, scale_off=L)
        outs[name] = (o.float(), lse.float())

    # fp32 torch reference on the rows, latent dequantized exactly (the
    # FP8 kernel never rounds it to bf16; the bf16 kernel reads it rounded)
    exact = fp8_cache.unpack_rows(cache.view(-1, layout.row_elems)[slots], layout,
                                  torch.float32)
    ref_o = torch.zeros(B, H, KV_RANK, device=dev)
    for b in range(B):
        rows = exact[seq_of == b]
        cb, sb, rb = rows[:, :L], rows[:, L:KV_RANK].view(-1, H, 2).sum(-1), rows[:, KV_RANK:]
        s = (q[b, :, :L].float() @ cb.T + q[b, :, KV_RANK:].float() @ rb.T) * sb.T * scale
        ref_o[b, :, :L] = s.softmax(-1) @ cb
    for name, (o, lse) in outs.items():
        # Only the latent columns: the bf16 kernel also averages the key-scale
        # slots into o[..., L:], which W_UV's zero columns then drop
        err = ((o[..., :L] - ref_o[..., :L]).abs().max() / ref_o.abs().max()).item()
        print(f"splits={splits} {name}: max |o - ref| / max |ref| {err:.2e}, "
              f"finite {torch.isfinite(o).all().item()}")
        tol = 1e-2 if name == "fp8" else 2e-2  # bf16 output (and bf16 latent) rounding
        assert torch.isfinite(o).all() and err < tol, err
        if name == "fp8":
            assert (o[:, :, L:] == 0).all(), "key-scale columns of the output"
    d = (outs["fp8"][0][..., :L] - outs["bf16"][0][..., :L]).abs().max().item()
    dl = (outs["fp8"][1] - outs["bf16"][1]).abs().max().item()
    print(f"splits={splits} fp8 kernel vs bf16 kernel: max |do| {d:.2e}, |dlse| {dl:.2e}")
print("OK")
