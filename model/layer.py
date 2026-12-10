
import torch
from rotary_embedding_torch import RotaryEmbedding
from torch import nn
from torch.nn.attention.flex_attention import BlockMask
from transformers.cache_utils import Cache

from .attention import MultiHeadedLatentAttention as Attention
from .feed_forward import FeedForward as MLP
from .feed_forward import MoE


class Block(nn.Module):
    """One pre-norm transformer block:
        x = x + MLA(RMSNorm(x))
        x = x + FFN_or_MoE(RMSNorm(x))
    Pre-norm (normalizing the sub-layer input, not the residual) keeps an
    un-normalized path from the embeddings to the output, which makes deep
    stacks train stably. RMSNorm rescales by the root mean square only (no
    mean subtraction, no bias), which is cheaper than LayerNorm and works
    as well. `n_experts == 1` selects the dense FFN, otherwise an MoE layer.
    """
    def __init__(
            self,
            embedding_size: int,
            sa_head_size: int,
            ff_hidden_size: int,
            n_experts: int,
            n_active_experts: int,
            rope_size: int,
            kv_latent_size: int,
            num_attn_heads: int,
            block_size: int,
            activation: str,
            dropout: float,
            exact_ffn_hidden: bool = False,
            qk_norm: bool = False,
    ) -> None:
        super().__init__()

        self.sa_heads = Attention(
            num_heads=num_attn_heads,
            embed_dim=embedding_size,
            head_dim=sa_head_size,
            rope_dim=rope_size,
            kv_latent_dim=kv_latent_size,
            block_size=block_size,
            dropout=dropout,
            qk_norm=qk_norm,
        )

        if n_experts == 1:
            self.ffn = MLP(
                n_embed=embedding_size,
                hidden_size=ff_hidden_size,
                activation=activation,
                dropout=dropout,
                exact_hidden=exact_ffn_hidden,
            )
            self.is_moe = False
        else:
            self.ffn = MoE(
                n_embed=embedding_size,
                hidden_size=ff_hidden_size,
                n_experts=n_experts,
                top_k=n_active_experts,
                activation=activation,
                dropout=dropout,
                exact_hidden=exact_ffn_hidden,
            )
            self.is_moe = True

        self.rms_norm1 = nn.RMSNorm(embedding_size, eps=1e-6)
        self.rms_norm2 = nn.RMSNorm(embedding_size, eps=1e-6)

    def forward(
            self,
            x: torch.Tensor,
            rotary_emb: RotaryEmbedding,
            past_key_values: Cache | None = None,
            past_length: int | None = 0,
            layer_idx: int | None = None,
            position_ids: torch.Tensor | None = None,
            attn_mask: BlockMask | torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Run the block on x [B, T, C].

        Returns `(x, aux_loss)`: the new hidden state, same shape as the
        input, and the MoE's unscaled load-balancing loss (None for a dense
        FFN). The cache arguments are passed through to the attention (see
        `MultiHeadedLatentAttention.forward`).

        `position_ids` / `attn_mask`: packed training windows, passed to
        the attention (see `MultiHeadedLatentAttention.forward`)."""
        x = x + self.sa_heads(
            self.rms_norm1(x),
            rotary_emb,
            past_key_values,
            past_length,
            layer_idx,
            position_ids,
            attn_mask,
        )
        ffn_output = self.ffn(self.rms_norm2(x))
        x = x + ffn_output.value
        return x, ffn_output.loss if self.is_moe else None
