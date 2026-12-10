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
        num_hidden_layers: number of transformer blocks [--n-layers].
        num_attention_heads: attention heads per block [--n-heads].
        non_linearity: FFN activation, "GELU", "SwiGLU" or "SqReLU" (squared
            ReLU) [--non-linearity].
        dropout: dropout probability for embeddings, attention weights and
            FFN outputs [--dropout].
        block_checkpoint, rope_fp32_positions, rope_theta, qk_norm,
        ff_hidden_exact: see the comments in `__init__`. CLI flags:
            --activation-checkpointing, --legacy-rope-positions (inverted),
            --rope-theta, --no-qk-norm (inverted); `ff_hidden_exact` has no
            flag.

    Configs saved by older code may also hold `n_future_tokens`,
    `num_residual_streams`, `matryoshka_fracs` and other keys of features
    that are now on the `dev` branch; HF keeps them as plain attributes, and
    `Model` refuses any value other than the plain-model default.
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
            non_linearity: str = "GELU",
            dropout: float = 0.2,
            block_checkpoint: bool = False,
            rope_fp32_positions: bool = False,
            rope_theta: float = 10000.0,
            qk_norm: bool = False,
            ff_hidden_exact: bool = False,
            **kwargs
    ) -> None:
        super().__init__(**kwargs)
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
        # set by Matryoshka extraction (dev branch).
        self.ff_hidden_exact = ff_hidden_exact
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
