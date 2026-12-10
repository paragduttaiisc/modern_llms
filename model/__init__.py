"""The model package: a nanoGPT-style decoder-only transformer built on
HuggingFace `PreTrainedModel`, extended with modern components.

- `config.py`: `ModelConfig`, every architecture hyperparameter.
- `model.py`: `Model`, embeddings + stack of `Block`s + tied LM head.
- `layer.py`: `Block` (pre-norm RMSNorm -> attention -> RMSNorm -> FFN/MoE).
- `attention.py`: Multi-Headed Latent Attention (MLA) with RoPE and a
  compressed (latent) KV cache.
- `feed_forward.py`: dense FFN (GELU / SqReLU / SwiGLU) and Mixture of
  Experts.

Experiments that didn't make it into the final model (multi-token
prediction, Matryoshka nesting, hyper-connections, engram memories,
CUDA-graph decoding) are on the `dev` branch.
"""
from .config import ModelConfig
from .model import Model

__all__ = [
    "Model",
    "ModelConfig"
]
