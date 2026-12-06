"""Vision-language model on top of `model.Model` (see vlm/model.py).

- `model`: `VisionTower` (SigLIP2 + DINOv2), `Projector`, `VLM`.
- `data`: `VLMDataset`, packed multimodal windows from WebDataset shards.
- `trainer`: `VLMTrainer`, the `LLMTrainer` subclass used by train_vlm.py.
"""
from .data import TextWindows, VLMDataset, collate
from .model import VLM, Projector, VisionTower
from .trainer import VLMTrainer

__all__ = ["VLM", "Projector", "TextWindows", "VLMDataset", "VLMTrainer", "VisionTower", "collate"]
