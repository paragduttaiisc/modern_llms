from transformers import PreTrainedConfig


class ModelConfig(PreTrainedConfig):
    """Architecture hyperparameters of `Model`.

    A HuggingFace config, so it is saved as `config.json` next to every
    checkpoint and `Model.from_pretrained` rebuilds the same architecture.
    `train.py` builds it from CLI flags; the flag names differ from the
    attribute names in places (given in brackets below). The defaults here
    are small (nanoGPT Shakespeare-sized); `train.py`'s CLI defaults are the
    ones used for real runs.

    Args:
        vocab_size: number of token ids [--vocab-size]. Must match the
            tokenizer (49216 for the repo's `tokenizer/`).
        block_size: maximum context length in tokens [--block-size].
        embedding_size: residual stream width d_model [--embed-size].
        sa_head_size: dimension of each attention head, including its RoPE
            part [--attn-head-size].
        ff_hidden_size: nominal FFN hidden width [--mlp-hidden-size]. With
            SwiGLU the actual width is 2/3 of this, rounded up to a multiple
            of 256 (see `feed_forward.ffn_hidden_size`). For MoE it is the
            width of each expert.
        experts: number of FFN experts per block [--n-experts]; 1 selects
            the dense FFN instead of MoE.
        active_experts: experts each token is routed to, top-k
            [--n-active-experts].
        router_loss_coef: weight of the MoE load-balancing loss added to the
            LM loss [--router-loss-weight].
        rope_size: per-head dimension that gets rotary position embeddings
            [--rope-size]; the remaining `sa_head_size - rope_size` dims of
            each head carry no position information.
        kv_latent_size: width of the MLA latent `c` that keys and values are
            up-projected from, and that the KV cache stores
            [--kv-latent-size].
        num_hidden_layers: number of transformer blocks [--n-layers]. With
            multi-token prediction (n > 1 heads), the trunk has L - 1 blocks
            and the n heads are one block each, so head 0 plays the role of
            the last layer.
        num_attention_heads: attention heads per block [--n-heads].
        num_residual_streams: number of mHC residual streams
            [--n-res-streams]; 1 is a plain residual connection.
        non_linearity: FFN activation, "GELU", "SwiGLU" or "SqReLU" (squared
            ReLU) [--non-linearity].
        dropout: dropout probability for embeddings, attention weights and
            FFN outputs [--dropout].
        n_future_tokens, mtp_loss_weight, mtp_checkpoint, block_checkpoint,
        draft_vocab_size, mtp_position_frac, matryoshka_fracs,
        mtp_nested_only, kd_weight, kd_position_frac, rope_fp32_positions, rope_theta,
        qk_norm, ff_hidden_exact, engram_*: see the comments in `__init__`. CLI flags:
            --n-future-tokens, --mtp-loss-weight, --no-mtp-checkpoint
            (inverted), --activation-checkpointing, --draft-vocab-size,
            --mtp-position-frac, --matryoshka-fracs (comma-separated),
            --mtp-nested-only, --matryoshka-kd-weight,
            --matryoshka-kd-position-frac, --legacy-rope-positions, --rope-theta
            (inverted), --no-qk-norm (inverted); `ff_hidden_exact` has no flag.
    """
    model_type = "modern_transformer"

    def __init__(
            self,
            vocab_size: int = 65,
            block_size: int = 256,
            embedding_size: int = 384,
            sa_head_size: int = 64,
            ff_hidden_size: int = 1536,
            experts: int = 8,
            active_experts: int = 2,
            router_loss_coef: float = 0.01,
            rope_size: int = 16,
            kv_latent_size: int = 96,
            num_hidden_layers: int = 6,
            num_attention_heads: int = 4,
            num_residual_streams: int = 4,
            non_linearity: str = "GELU",
            dropout: float = 0.2,
            n_future_tokens: int = 1,
            mtp_loss_weight: float = 1.0,
            mtp_checkpoint: bool = True,
            block_checkpoint: bool = False,
            draft_vocab_size: int = 0,
            mtp_position_frac: float = 1.0,
            matryoshka_fracs: list[float] | None = None,
            mtp_nested_only: bool = False,
            kd_weight: float = 0.0,
            kd_position_frac: float = 0.25,
            rope_fp32_positions: bool = False,
            rope_theta: float = 10000.0,
            qk_norm: bool = False,
            ff_hidden_exact: bool = False,
            engram_layers: list[int] | None = None,
            engram_tables: int = 8,
            engram_dim: int = 64,
            engram_frac: float = 1 / 3,
            engram_table_size: int = 0,
            engram_gate: str = "rms",
            engram_hash: str = "add",
            **kwargs
    ) -> None:
        super().__init__(**kwargs)
        # Matryoshka (nested-width) sizes trained jointly; 1.0 = full model.
        # A size f uses the first f of d_model, attention heads, KV latent
        # and FFN width of every block (head / RoPE dims are not nested).
        self.matryoshka_fracs: list[float] = sorted(
            {1.0, *(matryoshka_fracs or [])}, reverse=True)
        # Train the extra MTP heads only at the nested (smaller) widths: the
        # full model learns next-token prediction alone, and a nested model
        # with MTP heads serves as the draft model for speculative decoding.
        self.mtp_nested_only = mtp_nested_only
        # Distill every nested width toward the full model on the same batch:
        # nested head i at position t is pulled (KL) toward the full model's
        # next-token distribution at position t + i, i.e. what the full model
        # would verify that draft against. Weight 0 disables it. The KL runs
        # on a random `kd_position_frac` of the positions.
        self.kd_weight = kd_weight
        self.kd_position_frac = kd_position_frac
        # Compute RoPE positions and angles in fp32. The rotary library uses
        # the activations' dtype, which rounds positions above 256 in bf16.
        # Defaults to False so checkpoints saved before this option existed
        # (whose config has no such key) keep the rotation they were trained
        # with; train.py turns it on for new runs.
        self.rope_fp32_positions = rope_fp32_positions
        # RoPE base: pair i rotates at theta^(-2i / rope_size) per position.
        # Raising it (ABF, "adjusted base frequency") slows every rotation,
        # which is how the context is extended past the trained length.
        # 10,000 is the rotary library's default, which every checkpoint
        # before this option used.
        self.rope_theta = rope_theta
        # RMSNorm each attention head's query and key (whole head, nope and
        # rope parts together, after RoPE) right before attention. Bounds
        # the attention logits, which otherwise grow until every head
        # attends to one token (seen at d1536/L24 with Muon). Defaults to
        # False so older checkpoints load unchanged; train.py turns it on.
        self.qk_norm = qk_norm
        # Use ff_hidden_size as the exact FFN width (no SwiGLU 2/3 + round);
        # set by Matryoshka extraction.
        self.ff_hidden_exact = ff_hidden_exact
        # Engram n-gram memories (model/engram.py), added to the residual
        # stream after each listed trunk layer (-1 = right after the
        # embedding); empty = off. Tables per n-gram order and their row
        # width; all tables together hold `engram_frac` x the FFN/expert
        # parameters unless `engram_table_size` (rows per table) is given.
        # `engram_gate`: "rms" (gated) or "none"; `engram_hash`: "add"/"mul".
        self.engram_layers: list[int] = list(engram_layers or [])
        self.engram_tables = engram_tables
        self.engram_dim = engram_dim
        self.engram_frac = engram_frac
        self.engram_table_size = engram_table_size
        self.engram_gate = engram_gate
        self.engram_hash = engram_hash
        # Cheaper extra MTP heads (heads 1..n-1; head 0 is never changed):
        # predict over only the `draft_vocab_size` most frequent tokens
        # (0 = full vocab), and compute their training loss on a random
        # `mtp_position_frac` of the positions.
        self.draft_vocab_size = draft_vocab_size
        self.mtp_position_frac = mtp_position_frac
        # Multi-token prediction: number of parallel heads (1 = standard LM),
        # weight of the mean extra-head loss, and whether each head runs
        # under activation checkpointing (keeps one head's logits in memory).
        self.n_future_tokens = n_future_tokens
        self.mtp_loss_weight = mtp_loss_weight
        self.mtp_checkpoint = mtp_checkpoint
        # Recompute each trunk block in backward (activation checkpointing)
        self.block_checkpoint = block_checkpoint
        self.vocab_size = vocab_size
        self.block_size = block_size
        self.dropout = dropout
        self.non_linearity = non_linearity
        self.num_hidden_layers = num_hidden_layers
        self.embedding_size = embedding_size
        self.sa_head_size = sa_head_size
        self.ff_hidden_size = ff_hidden_size
        self.experts = experts
        self.active_experts = active_experts
        self.router_loss_coef = router_loss_coef
        self.rope_size = rope_size
        self.kv_latent_size = kv_latent_size
        self.num_attention_heads = num_attention_heads
        self.num_residual_streams = num_residual_streams

    def matryoshka_dims(self, frac: float) -> dict[str, int]:
        """Nested sizes at width `frac`; raises if any is not a whole number.

        Returns a dict with the Matryoshka sub-model's `embedding_size`,
        `num_attention_heads`, `kv_latent_size` and `ffn_hidden` (the actual
        FFN width after the SwiGLU rule), each `round(full * frac)`. A size
        whose product is fractional (e.g. 0.3 of 12 heads) is rejected
        rather than silently rounded, so every nested slice is exact.
        """
        from .feed_forward import ffn_hidden_size
        full = {
            "embedding_size": self.embedding_size,
            "num_attention_heads": self.num_attention_heads,
            "kv_latent_size": self.kv_latent_size,
            "ffn_hidden": ffn_hidden_size(
                self.ff_hidden_size, self.non_linearity, self.ff_hidden_exact),
        }
        dims = {}
        for name, size in full.items():
            nested = size * frac
            if not 0 < frac <= 1 or abs(nested - round(nested)) > 1e-6\
                    or round(nested) < 1:
                raise ValueError(
                    f"Matryoshka size {frac} gives {name}={nested:g} "
                    f"(full {size}); it must be a positive whole number")
            dims[name] = round(nested)
        return dims
