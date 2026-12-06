"""Vision-language model: SigLIP2 + DINOv2 features -> projector -> `Model`.

- **Encoders:** every image is a 384x384 crop. SigLIP2 so400m/16 sees it at
  384 px and DINOv2-L/14 (with registers) at 336 px; both give a 24x24 patch
  grid, so their features are concatenated per patch (1152 + 1024 = 2176).
- **Projector:** LayerNorm over the fused features, then a pixel shuffle that
  merges s x s neighbouring patches (s = 2: 144 tokens per image, s = 3: 64
  tokens), then Linear -> GELU -> Linear into the LLM width. Each token count
  ("mode") has its own first Linear; the second is shared.
- **Sequence:** an image is `<|vision_start|>` + N x `<|image_pad|>` +
  `<|vision_end|>` in the token ids. `VLM.forward` embeds the ids, writes the
  projector outputs over the `<|image_pad|>` positions in order, adds a
  trainable delta to the two marker rows (never trained in the LLM), and calls
  `Model.forward(inputs_embeds=...)`.
- **Frozen parts:** `freeze_llm` / `freeze_vision` set `requires_grad`; frozen
  encoders also run under `no_grad` in eval mode.
"""
import math

import torch
import torch.nn.functional as F
from torch import nn

SIGLIP_MEAN, SIGLIP_STD = (0.5, 0.5, 0.5), (0.5, 0.5, 0.5)
DINO_MEAN, DINO_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
CROP = 384           # input crop size (SigLIP resolution)
DINO_SIZE = 336      # DINOv2 resolution (24 x 14)
GRID = 24            # patches per side for both encoders
MODES = {144: 2, 64: 3}  # tokens per image -> pixel-shuffle factor


class VisionTower(nn.Module):
    """SigLIP2 + DINOv2 patch features for a batch of crops.

    Input: uint8 [N, 3, 384, 384]. Output: [N, 576, 2176] (SigLIP features
    first), in the encoders' dtype.
    """

    def __init__(self, siglip_path: str, dino_path: str,
                 dtype: torch.dtype = torch.bfloat16) -> None:
        super().__init__()
        from transformers import Dinov2WithRegistersModel, SiglipVisionModel
        self.siglip = SiglipVisionModel.from_pretrained(
            siglip_path, torch_dtype=dtype)
        self.dino = Dinov2WithRegistersModel.from_pretrained(
            dino_path, torch_dtype=dtype)
        # The attention-pooling head is unused (patch features are taken):
        # drop it, so it neither runs nor sits in the optimizer without grads
        for m in self.siglip.modules():
            if getattr(m, "use_head", False) and hasattr(m, "head"):
                m.use_head = False
                del m.head
        # Likewise DINOv2's mask token (masked-image pretraining only)
        if hasattr(self.dino.embeddings, "mask_token"):
            del self.dino.embeddings.mask_token
        self.n_dino_prefix = 1 + self.dino.config.num_register_tokens
        self.out_dim = self.siglip.config.hidden_size + self.dino.config.hidden_size
        for name, mean, std in (("siglip", SIGLIP_MEAN, SIGLIP_STD),
                                ("dino", DINO_MEAN, DINO_STD)):
            self.register_buffer(f"{name}_mean", torch.tensor(mean).view(1, 3, 1, 1),
                                 persistent=False)
            self.register_buffer(f"{name}_std", torch.tensor(std).view(1, 3, 1, 1),
                                 persistent=False)

    def gradient_checkpointing(self, on: bool = True) -> None:
        """Recompute each encoder layer in backward (needed when the encoders
        train: ~0.7 GB of activations per crop otherwise)."""
        for m in (self.siglip, self.dino):
            if on:
                m.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False})
            else:
                m.gradient_checkpointing_disable()

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        dtype = self.siglip.dtype
        x = pixels.float() / 255.0
        xs = ((x - self.siglip_mean) / self.siglip_std).to(dtype)
        xd = F.interpolate(x, size=(DINO_SIZE, DINO_SIZE), mode="bicubic",
                           align_corners=False, antialias=True)
        xd = ((xd - self.dino_mean) / self.dino_std).to(dtype)
        fs = self.siglip(pixel_values=xs).last_hidden_state          # [N, 576, 1152]
        fd = self.dino(pixel_values=xd).last_hidden_state[:, self.n_dino_prefix:]  # [N, 576, 1024]
        return torch.cat([fs, fd], dim=-1)


class Projector(nn.Module):
    """Fused patch features [N, 576, F] -> image tokens [N, n_tokens, d]."""

    def __init__(self, feat_dim: int, d_model: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(feat_dim)
        self.fc1 = nn.ModuleDict({
            str(n): nn.Linear(feat_dim * s * s, d_model) for n, s in MODES.items()})
        self.fc2 = nn.Linear(d_model, d_model)

    @staticmethod
    def pixel_shuffle(x: torch.Tensor, s: int) -> torch.Tensor:
        """[N, G*G, F] -> [N, (G/s)^2, s*s*F], merging s x s patch blocks."""
        n, _, f = x.shape
        g = GRID // s
        x = x.view(n, g, s, g, s, f).permute(0, 1, 3, 2, 4, 5)
        return x.reshape(n, g * g, s * s * f)

    def forward(self, feats: torch.Tensor, n_tokens: int) -> torch.Tensor:
        x = self.pixel_shuffle(self.norm(feats), MODES[n_tokens])
        return self.fc2(F.gelu(self.fc1[str(n_tokens)](x)))


class VLM(nn.Module):
    """Vision tower + projector around a text `Model` (see the module doc).

    Args:
        llm: the language model (`model.Model`), e.g. the SFT checkpoint.
        vision: a `VisionTower`.
        image_pad_id / vision_start_id / vision_end_id: token ids, looked up
            from the tokenizer by the caller.
    """

    def __init__(self, llm: nn.Module, vision: VisionTower, image_pad_id: int,
                 vision_start_id: int, vision_end_id: int) -> None:
        super().__init__()
        self.llm = llm
        self.vision = vision
        d = llm.config.embedding_size
        self.mm_projector = Projector(vision.out_dim, d)
        # Added to the embeddings of <|vision_start|> and <|vision_end|>; zero
        # at init, so the LLM's rows (untrained reserved tokens) are the start.
        self.marker_emb_delta = nn.Parameter(torch.zeros(2, d))
        self.image_pad_id = image_pad_id
        self.marker_ids = (vision_start_id, vision_end_id)
        # HF Trainer reads model.config in places (logging, generation)
        self.config = llm.config
        self.init_projector()

    def init_projector(self) -> None:
        for lin in [*self.mm_projector.fc1.values(), self.mm_projector.fc2]:
            nn.init.normal_(lin.weight, std=1.0 / math.sqrt(lin.in_features))
            nn.init.zeros_(lin.bias)

    def freeze_llm(self, frozen: bool = True) -> None:
        self.llm.requires_grad_(not frozen)

    def freeze_vision(self, frozen: bool = True) -> None:
        self.vision.requires_grad_(not frozen)

    def image_features(self, pixel_values: torch.Tensor,
                       image_tokens: torch.Tensor) -> torch.Tensor:
        """[N, 3, 384, 384] uint8 + per-image token counts [N] -> [sum, d]."""
        frozen = not any(p.requires_grad for p in self.vision.parameters())
        if frozen:
            self.vision.eval()
            with torch.no_grad():
                feats = self.vision(pixel_values)
        else:
            feats = self.vision(pixel_values)
        feats = feats.to(self.mm_projector.fc2.weight.dtype)
        outs: list[torch.Tensor | None] = [None] * len(feats)
        counts = image_tokens.tolist()
        for n in MODES:
            sel = [i for i, c in enumerate(counts) if c == n]
            if sel:
                proj = self.mm_projector(feats[sel], n)   # [k, n, d]
                for j, i in enumerate(sel):
                    outs[i] = proj[j]
        if any(o is None for o in outs):
            raise ValueError(f"unknown image token counts {set(counts)}")
        return torch.cat(outs)  # pyright: ignore[reportArgumentType]

    def embed(self, input_ids: torch.Tensor, pixel_values: torch.Tensor | None,
              image_tokens: torch.Tensor | None) -> torch.Tensor:
        emb = self.llm.tok_emb_table(input_ids)
        delta = self.marker_emb_delta.to(emb.dtype)
        for k, tid in enumerate(self.marker_ids):
            emb = emb + (input_ids == tid).unsqueeze(-1).to(emb.dtype) * delta[k]
        has_images = pixel_values is not None and len(pixel_values) > 0
        if has_images:
            feats = self.image_features(pixel_values, image_tokens).to(emb.dtype)
            mask = (input_ids == self.image_pad_id).unsqueeze(-1)
            if int(mask.sum()) != feats.shape[0]:
                raise ValueError(f"{int(mask.sum())} <|image_pad|> tokens but "
                                 f"{feats.shape[0]} image features")
            emb = emb.masked_scatter(mask, feats)
        if self.training:
            emb = emb + self._unused_param_anchor(has_images).to(emb.dtype)
        return emb

    def _unused_param_anchor(self, has_images: bool) -> torch.Tensor:
        """0 x (every trainable vision-side param), added to the embeddings.

        A micro-batch may lack images (text replay) or one token mode, which
        would leave those params without a gradient on this rank only. DDP
        then needs find_unused_parameters, and FSDP2 hangs, because its
        gradient reduce-scatters no longer match across ranks. A zero-weighted
        term keeps them all in the graph. Trainable encoders without images
        run on one blank crop.
        """
        dev = self.marker_emb_delta.device
        zero = torch.zeros((), device=dev)
        terms = [p.sum() for p in self.mm_projector.parameters() if p.requires_grad]
        if not has_images and any(p.requires_grad for p in self.vision.parameters()):
            blank = torch.zeros(1, 3, CROP, CROP, dtype=torch.uint8, device=dev)
            terms.append(self.vision(blank).float().sum())
        return zero + 0.0 * sum(t.float() for t in terms) if terms else zero

    def forward(self, input_ids: torch.Tensor, labels: torch.Tensor | None = None,
                attention_mask: torch.Tensor | None = None,
                position_ids: torch.Tensor | None = None,
                segment_ids: torch.Tensor | None = None,
                pixel_values: torch.Tensor | None = None,
                image_tokens: torch.Tensor | None = None,
                num_items_in_batch: int | None = None,
                past_key_values=None, use_cache: bool | None = None,
                **kwargs):
        emb = self.embed(input_ids, pixel_values, image_tokens)
        # kwargs: e.g. return_per_sample_loss (HellaSwag scoring)
        return self.llm(input_ids=input_ids, inputs_embeds=emb, labels=labels,
                        attention_mask=attention_mask, position_ids=position_ids,
                        segment_ids=segment_ids,
                        num_items_in_batch=num_items_in_batch,
                        past_key_values=past_key_values, use_cache=use_cache, **kwargs)

    def trainable_names(self) -> set[str]:
        """State-dict keys of trained params (stage 1: projector + markers;
        stage 2: everything). The tied `llm.lm_head.weight` is left out: it is
        the embedding table, restored with it."""
        names = {n for n, p in self.named_parameters() if p.requires_grad}
        if self.llm.lm_head.weight is self.llm.tok_emb_table.weight:
            names.discard("llm.lm_head.weight")
        return names

    def trainable_state_dict(self) -> dict[str, torch.Tensor]:
        names = self.trainable_names()
        return {k: v for k, v in self.state_dict().items() if k in names}
