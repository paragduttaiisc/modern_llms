"""Engram: hashed n-gram lookup memory added to the residual stream.

Each position t looks up its suffix bigram (t-1, t) and trigram (t-2, t-1, t)
in `n_tables` hashed embedding tables (every table is read once per n-gram
order, with its own primes), and the concatenated vectors are mixed and
added to the residual stream after chosen layers. Static n-gram knowledge
(names, phrases, code idioms) can then come from a lookup instead of
attention + FFN compute.

Two mixing variants (`gate`):
  - "none" (the first version, Oct 2026 `gpts-10B-engram` run): causal
    Conv1d (kernel 3) over the concatenated table vectors, then a linear
    projection to d_model, added as is.
  - "rms" (default; the context-aware gating of DeepSeek's Engram): the
    lookups e are projected to a key k = W_k e and a value v = W_v e. A
    scalar gate per token, alpha = sigmoid(<RMSNorm(h), RMSNorm(k)> /
    sqrt(d)), lets the hidden state h decide how much of the memory to take;
    then y = alpha v + SiLU(conv(RMSNorm(alpha v))), with a causal
    depthwise conv (kernel 4) initialized to zero. The gate keeps early
    training stable: in the "none" run, grad norm rose from 0.2 to ~4 over
    the first 2,000 steps and the loss lagged the vanilla run until late.

Hashes (`hash`), per table k and order n, with large primes p:
  - "add": ((x_{t-1} + p1) XOR (x_t + p2)) mod size (trigram: three terms).
  - "mul": ((x_{t-1} * p1) XOR (x_t * p2)) mod size (the first version).
Positions without a full n-gram (t < n - 1) get a zero vector.

Not supported (the module raises): a KV cache (decoding would need the
previous tokens and conv state), packed windows, Matryoshka sizes and mHC.
"""
import math

import torch
import torch.nn.functional as F
from torch import nn

# Fixed large primes > 2^31, distinct per (table, order); hard-coded so every
# rank and every checkpoint hashes the same way. 2 per table for bigrams,
# 3 per table for trigrams (up to 8 tables).
HASH_PRIMES_2GRAM: tuple[int, ...] = (
    2147491573, 2147491597, 2147491603, 2147491609,
    2147491699, 2147491831, 2147491837, 2147491897,
    2147491903, 2147492023, 2147492029, 2147492161,
    2147492239, 2147492299, 2147492317, 2147492329,
)
HASH_PRIMES_3GRAM: tuple[int, ...] = (
    2147492353, 2147492371, 2147492491, 2147492521,
    2147492527, 2147492533, 2147492539, 2147492551,
    2147492653, 2147492671, 2147492701, 2147492923,
    2147492929, 2147492959, 2147493001, 2147493037,
    2147493043, 2147493079, 2147493109, 2147493169,
    2147493241, 2147493277, 2147493289, 2147493301,
)
MAX_TABLES = len(HASH_PRIMES_2GRAM) // 2


def engram_table_size(ffn_params: int, frac: float, n_modules: int,
                      n_tables: int, dim: int) -> int:
    """Rows per table so that all modules' tables together hold about
    `frac` x `ffn_params` parameters (rounded up to a multiple of 1,000).

    frac = 1/3 makes the tables a quarter of FFN + tables (25% engram, 75%
    FFN/MoE); the first version used 0.25 per module (0.5 for two).
    """
    target = frac * ffn_params / (n_modules * n_tables * dim)
    return max(1000, math.ceil(target / 1000) * 1000)


class Engram(nn.Module):
    """One engram memory, inserted after one layer (see module docstring).

    Args:
        embedding_size: residual width d.
        n_tables: hashed tables per n-gram order (at most 8).
        dim: width of each table row.
        table_size: rows per table.
        gate: "rms" (gated, default) or "none" (first version).
        hash_mode: "add" or "mul".
    """
    # Declared for the type checker (registered as buffers in __init__).
    primes_2gram: torch.Tensor
    primes_3gram: torch.Tensor

    def __init__(self, embedding_size: int, n_tables: int = 8, dim: int = 64,
                 table_size: int = 30000, gate: str = "rms",
                 hash_mode: str = "add") -> None:
        super().__init__()
        if not 1 <= n_tables <= MAX_TABLES:
            raise ValueError(f"engram n_tables must be 1..{MAX_TABLES}")
        if gate not in ("rms", "none") or hash_mode not in ("add", "mul"):
            raise ValueError(f"unknown engram gate {gate!r} or hash {hash_mode!r}")
        self.n_tables, self.dim, self.table_size = n_tables, dim, table_size
        self.gate, self.hash_mode = gate, hash_mode
        self.tables = nn.ModuleList(
            [nn.Embedding(table_size, dim) for _ in range(n_tables)])
        n_features = 2 * n_tables * dim  # bigram + trigram per table
        if gate == "none":
            # Full causal conv over the table features, then a projection.
            self.conv = nn.Conv1d(n_features, n_features, kernel_size=3,
                                  padding=2, bias=False)
            self.proj = nn.Linear(n_features, embedding_size, bias=False)
        else:
            self.key_proj = nn.Linear(n_features, embedding_size, bias=False)
            self.value_proj = nn.Linear(n_features, embedding_size, bias=False)
            self.hidden_norm = nn.RMSNorm(embedding_size, eps=1e-6)
            self.key_norm = nn.RMSNorm(embedding_size, eps=1e-6)
            self.conv_norm = nn.RMSNorm(embedding_size, eps=1e-6)
            # Depthwise causal conv; zero init so y = alpha * v at the start.
            self.conv = nn.Conv1d(embedding_size, embedding_size, kernel_size=4,
                                  padding=3, groups=embedding_size, bias=False)
            self.conv.is_engram_zero_init = True  # pyright: ignore[reportAttributeAccessIssue, reportArgumentType]
            nn.init.zeros_(self.conv.weight)
        self.register_buffer(
            "primes_2gram",
            torch.tensor(HASH_PRIMES_2GRAM[:2 * n_tables]).view(n_tables, 2),
            persistent=False)
        self.register_buffer(
            "primes_3gram",
            torch.tensor(HASH_PRIMES_3GRAM[:3 * n_tables]).view(n_tables, 3),
            persistent=False)
        # Share of table rows hit by the last training batch (logged).
        self.last_table_utilization: float | None = None

    def hash_indices(self, input_ids: torch.Tensor
                     ) -> tuple[torch.Tensor, torch.Tensor]:
        """[B, T] ids -> bigram and trigram row indices, each [B, T, n_tables].
        int64 arithmetic: ids < 2^16 and primes < 2^32, so sums and products
        stay far from overflow."""
        ids = input_ids.long()
        prev1 = F.pad(ids, (1, 0))[:, :-1]
        prev2 = F.pad(ids, (2, 0))[:, :-2]
        p2 = self.primes_2gram
        p3 = self.primes_3gram
        x0, x1, x2 = ids[..., None], prev1[..., None], prev2[..., None]
        if self.hash_mode == "add":
            h2 = (x1 + p2[:, 0]) ^ (x0 + p2[:, 1])
            h3 = (x2 + p3[:, 0]) ^ (x1 + p3[:, 1]) ^ (x0 + p3[:, 2])
        else:
            h2 = (x1 * p2[:, 0]) ^ (x0 * p2[:, 1])
            h3 = (x2 * p3[:, 0]) ^ (x1 * p3[:, 1]) ^ (x0 * p3[:, 2])
        return h2 % self.table_size, h3 % self.table_size

    def lookup(self, input_ids: torch.Tensor) -> torch.Tensor:
        """[B, T] ids -> concatenated table vectors [B, T, 2 * n_tables * dim]
        (zero where the n-gram would reach before the sequence start)."""
        B, T = input_ids.shape
        idx2, idx3 = self.hash_indices(input_ids)
        if self.training:
            with torch.no_grad():
                hits = torch.unique(torch.cat([idx2.flatten(), idx3.flatten()]))
                self.last_table_utilization = hits.numel() / self.table_size
        t = torch.arange(T, device=input_ids.device).view(1, T, 1, 1)
        out2 = torch.stack([tab(idx2[..., k]) for k, tab in enumerate(self.tables)], -2)
        out3 = torch.stack([tab(idx3[..., k]) for k, tab in enumerate(self.tables)], -2)
        out = torch.cat([out2 * (t >= 1), out3 * (t >= 2)], dim=-2)
        return out.reshape(B, T, -1)

    def forward(self, input_ids: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        """Engram output to add to the residual stream h [B, T, d]."""
        T = input_ids.shape[1]
        e = self.lookup(input_ids).to(h.dtype)
        if self.gate == "none":
            e = self.conv(e.transpose(1, 2))[..., :T].transpose(1, 2)
            return self.proj(e)
        k = self.key_norm(self.key_proj(e))
        alpha = torch.sigmoid(
            (self.hidden_norm(h) * k).sum(-1, keepdim=True).float()
            / math.sqrt(h.shape[-1])).to(h.dtype)
        v = alpha * self.value_proj(e)
        c = self.conv(self.conv_norm(v).transpose(1, 2))[..., :T].transpose(1, 2)
        return v + F.silu(c)
