"""HF config for the vLLM version of model.Model (written by convert.py).

The names vLLM's MLA code reads are DeepSeek's: `kv_lora_rank`,
`qk_nope_head_dim`, `qk_rope_head_dim`, `v_head_dim`. `kv_lora_rank` is
the *cached* latent width, which is our latent (`latent_dim`) plus two bf16
slots per head holding that head's key scale (see model.py), so vLLM sizes
the cache rows as latent + scales + rope without knowing about them.

`kv_cache_fp8` stores the latent in FP8 with a scale per 128 values
(fp8_cache.py): 524 instead of 896 bytes per token and layer.
"""
from transformers import PretrainedConfig

MODEL_TYPE = "modern_mla_moe"


class ModernMLAConfig(PretrainedConfig):
    model_type = MODEL_TYPE

    def __init__(
        self,
        vocab_size: int = 49216,
        hidden_size: int = 1536,
        num_hidden_layers: int = 24,
        num_attention_heads: int = 16,
        head_dim: int = 96,
        qk_rope_head_dim: int = 32,
        latent_dim: int = 384,
        n_routed_experts: int = 8,
        num_experts_per_tok: int = 2,
        moe_intermediate_size: int = 2816,
        rms_norm_eps: float = 1e-6,
        qk_norm_eps: float = 1e-6,
        max_position_embeddings: int = 8192,
        rope_theta: float = 100000.0,
        tie_word_embeddings: bool = True,
        kv_cache_fp8: bool = False,
        **kwargs,
    ):
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = 1  # MLA decodes as MQA over the latent
        self.head_dim = head_dim
        self.qk_rope_head_dim = qk_rope_head_dim
        self.qk_nope_head_dim = head_dim - qk_rope_head_dim
        self.v_head_dim = head_dim
        self.latent_dim = latent_dim
        self.kv_lora_rank = latent_dim + 2 * num_attention_heads
        self.q_lora_rank = None
        self.n_routed_experts = n_routed_experts
        self.num_experts_per_tok = num_experts_per_tok
        self.moe_intermediate_size = moe_intermediate_size
        self.rms_norm_eps = rms_norm_eps
        self.qk_norm_eps = qk_norm_eps
        self.max_position_embeddings = max_position_embeddings
        self.rope_theta = rope_theta
        self.kv_cache_fp8 = kv_cache_fp8
        super().__init__(tie_word_embeddings=tie_word_embeddings, **kwargs)
