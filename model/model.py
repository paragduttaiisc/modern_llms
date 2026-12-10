import math
from typing import NamedTuple

import torch
import torch.nn.functional as F
from rotary_embedding_torch import RotaryEmbedding
from torch import nn
from torch.nn.attention.flex_attention import BlockMask
from torch.utils.checkpoint import checkpoint
from transformers import GenerationMixin, PreTrainedModel
from transformers.cache_utils import Cache
from transformers.modeling_outputs import CausalLMOutputWithPast

from .attention import packed_attention_mask
from .config import ModelConfig
from .layer import Block

# Config values of features that were removed from this branch (they live
# on the `dev` branch): checkpoints that need anything else can't be built.
REMOVED_FEATURES = {
    "n_future_tokens": 1,  # multi-token prediction heads
    "num_residual_streams": 1,  # hyper-connections (mHC)
    "matryoshka_fracs": [1.0],  # Matryoshka nested widths
    "draft_vocab_size": 0,  # MTP draft vocabulary
}


class PackedWindow(NamedTuple):
    """Several conversations packed into one training window (SFT).

    position_ids: [B, T] RoPE positions; each conversation restarts at 0.
    segment_ids: [B, T] conversation index within the window, or None (one
        sequence per row, only the positions are given).
    attn_mask: causal-and-same-segment mask built once from `segment_ids`
        (`attention.packed_attention_mask`) and shared by every layer, or
        None for a plain causal mask.
    """
    position_ids: torch.Tensor
    segment_ids: torch.Tensor | None
    attn_mask: BlockMask | torch.Tensor | None


class Model(PreTrainedModel, GenerationMixin):
    """Decoder-only LM: token ids [B, T] -> embedding [B, T, C] -> blocks
    (MLA attention + dense FFN or MoE, see `layer.Block`) -> final RMSNorm
    -> tied unembedding [B, T, V].

    The input embedding and `lm_head` share one weight matrix, and a single
    `RotaryEmbedding` is shared by every attention layer. With MoE, each
    block returns an unscaled load-balancing aux loss; the mean over blocks
    is added to the LM loss, scaled by `router_loss_coef`.

    Side effects for logging: forwards with labels stash detached loss
    values in `last_lm_loss` and `last_router_loss`, which `LLMTrainer`
    reads to log loss components.

    Multi-token prediction, Matryoshka nesting, hyper-connections and
    engram memories were experiments that didn't make it into the final
    model; they are on the `dev` branch.
    """
    config_class = ModelConfig
    base_model_prefix = "modern_transformer"
    # Declared for the type checker: nn.Module.__getattr__ would otherwise
    # type `config` as a generic Tensor | Module.
    config: ModelConfig

    _tied_weights_keys = {"lm_head.weight": "tok_emb_table.weight"}  # noqa: RUF012

    def __init__(
            self,
            config: ModelConfig,
    ) -> None:
        """Build the embedding, the blocks, the final norm and the head.
        Raises on configs that use a feature removed from this branch."""
        super().__init__(config)
        for key, plain in REMOVED_FEATURES.items():
            value = getattr(config, key, plain)
            if value != plain and not (key == "matryoshka_fracs" and value in ([], None)):
                raise ValueError(
                    f"{key}={value} needs a feature that was removed from this "
                    "branch (multi-token prediction, mHC or Matryoshka); use "
                    "the `dev` branch")

        self.tok_emb_table = nn.Embedding(
            config.vocab_size, config.embedding_size)
        self.emb_drop = nn.Dropout(config.dropout)
        self.rotary_emb = RotaryEmbedding(
            dim=config.rope_size, theta=getattr(config, "rope_theta", 10000.0))  # pyright: ignore[reportArgumentType]
        # Read by every attention layer (see attention.rope_fp32)
        self.rotary_emb.fp32_positions = getattr(  # pyright: ignore[reportAttributeAccessIssue, reportArgumentType]
            config, "rope_fp32_positions", False)

        self.layers = nn.ModuleList([
            Block(
                embedding_size=config.embedding_size,
                sa_head_size=config.sa_head_size,
                ff_hidden_size=config.ff_hidden_size,
                n_experts=config.experts,
                n_active_experts=config.active_experts,
                rope_size=config.rope_size,
                kv_latent_size=config.kv_latent_size,
                num_attn_heads=config.num_attention_heads,
                block_size=config.block_size,
                activation=config.non_linearity,
                dropout=config.dropout,
                exact_ffn_hidden=config.ff_hidden_exact,
                qk_norm=getattr(config, "qk_norm", False),
            )
            for _ in range(config.num_hidden_layers)])
        self.rms_norm_f = nn.RMSNorm(config.embedding_size, eps=1e-6)
        # Unembedding. Its weight is tied to tok_emb_table (see
        # _tied_weights_keys); the bias is its own parameter.
        self.lm_head = nn.Linear(config.embedding_size, config.vocab_size)
        self.block_size = config.block_size

        self.config.tie_word_embeddings = True
        self.post_init()  # HF hook: default init + lm_head weight tying

        # Detached loss values of the last forward, read by the trainer for
        # logging (they never take part in backprop).
        self.last_lm_loss = None
        self.last_router_loss = None

    def weight_init(self, module):
        """Initialize one submodule; applied via `model.apply(...)` in train.py.

        Linear layers get Xavier-normal weights and zero bias, embeddings
        std 1/sqrt(C), RMSNorm gains 1. Modules not matched here (e.g. 3-D
        MoE expert weights) keep the init they set themselves.
        """
        if isinstance(module, nn.Linear):
            nn.init.xavier_normal_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(
                mean=0.0, std=1.0 / math.sqrt(module.embedding_dim))
        elif isinstance(module, nn.RMSNorm):
            nn.init.ones_(module.weight)

    def get_input_embeddings(self) -> nn.Embedding:
        return self.tok_emb_table

    def set_input_embeddings(  # pyright: ignore[reportIncompatibleMethodOverride]
            self, value: nn.Embedding) -> None:
        self.tok_emb_table = value

    def get_output_embeddings(self) -> nn.Linear:
        return self.lm_head

    def set_output_embeddings(  # pyright: ignore[reportIncompatibleMethodOverride]
            self, value: nn.Linear) -> None:
        self.lm_head = value

    # HF's signature has more optional parameters; `generate` passes them all
    # by keyword, and they land in **kwargs here.
    def prepare_inputs_for_generation(  # pyright: ignore[reportIncompatibleMethodOverride]
        self,
        input_ids: torch.Tensor,
        past_key_values: Cache | None = None,
        **kwargs
    ):
        """HF `generate` hook: pick the model inputs for the next step.

        Once the KV cache holds earlier tokens only the newest token has to
        be fed in (its K/V for past positions are already cached). On the
        first step the prompt is cropped to the last `block_size` tokens,
        the longest context the model was trained on.
        """
        past_length = 0

        if past_key_values is not None:
            past_length = past_key_values.get_seq_length()

        if past_length > 0:
            input_ids = input_ids[:, -1:]
        else:
            input_ids = input_ids[:, -self.block_size:]

        return {
            "input_ids": input_ids,
            "past_key_values": past_key_values,
            "use_cache": kwargs.get("use_cache", True),
            # Left padding of batched prompts (see `_padded_batch`)
            "attention_mask": kwargs.get("attention_mask"),
        }

    # ------------------------------------------------------------------ #
    # Forward pass
    # ------------------------------------------------------------------ #

    def _embed(self, input_ids: torch.Tensor,
               inputs_embeds: torch.Tensor | None = None) -> torch.Tensor:
        """Token ids [B, T] -> residual stream [B, T, C].

        No positional embedding is added here: position enters only through
        RoPE inside attention. `inputs_embeds` [B, T, C] (e.g. text
        embeddings with image features scattered in, from the VLM) replaces
        the embedding lookup.
        """
        x = self.tok_emb_table(input_ids) if inputs_embeds is None\
            else inputs_embeds
        x = self.emb_drop(x)
        # Match the parameter dtype (e.g. bf16) when running without autocast.
        return x.to(next(self.parameters()).dtype)

    def _run_trunk(
        self,
        x: torch.Tensor,
        past_key_values: Cache | None,
        past_length: int,
        packed: PackedWindow | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Run the blocks in order.

        Returns the output (same shape as `x`) and the list of MoE aux
        losses of the blocks that produced one (empty for a dense model).
        Block `i` uses KV-cache layer `i`; `past_length` is the number of
        cached tokens, used as the RoPE position offset.

        With `block_checkpoint`, each block is recomputed in backward instead
        of storing its activations (less memory, about one extra forward).
        This is only done in training with grad enabled and no KV cache.
        `config.block_checkpoint_layers = n` (if set) checkpoints only the
        first n blocks, trading the spare memory for less recompute.

        `packed` gives every block the RoPE positions and attention mask of
        a packed window (or of a left-padded generation batch).
        """
        aux_losses = []
        position_ids, attn_mask = (packed.position_ids, packed.attn_mask)\
            if packed is not None else (None, None)
        recompute = getattr(self.config, "block_checkpoint", False)\
            and self.training and torch.is_grad_enabled()\
            and past_key_values is None
        n_recompute = getattr(self.config, "block_checkpoint_layers", None)
        if n_recompute is None:
            n_recompute = len(self.layers)
        for i, layer in enumerate(self.layers):
            if recompute and i < n_recompute:
                x, router_loss = checkpoint(
                    layer, x, self.rotary_emb, past_key_values=None,
                    past_length=past_length, layer_idx=i,
                    position_ids=position_ids, attn_mask=attn_mask,
                    use_reentrant=False)
            else:
                x, router_loss = layer(
                    x,
                    self.rotary_emb,
                    past_key_values=past_key_values,
                    past_length=past_length,
                    layer_idx=i,
                    position_ids=position_ids,
                    attn_mask=attn_mask,
                )
            if router_loss is not None:
                aux_losses.append(router_loss)
        return x, aux_losses

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        num_items_in_batch: int | None = None,
        past_key_values: Cache | None = None,
        use_cache: bool | None = None,
        return_per_sample_loss: bool = False,
        position_ids: torch.Tensor | None = None,
        segment_ids: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs,
    ) -> CausalLMOutputWithPast:
        """Standard HF forward: logits [B, T, V], the loss (if labels are
        given) and the cache. Sets `last_lm_loss` / `last_router_loss` when
        labels are given.

        Args:
            input_ids: [B, T] token ids.
            attention_mask: [B, T], 0 marks padding; those labels are ignored.
                With a KV cache ([B, past + T] from `generate`), left padding
                is handled: padded keys are hidden and RoPE positions skip
                the padding (`_padded_batch`).
            labels: [B, T] targets already shifted by one (labels[:, t] is
                token t+1), -100 = ignore. The shift is done by the dataset,
                not here.
            num_items_in_batch: number of target tokens over all gradient
                accumulation micro-batches (passed by HF Trainer). When
                given, the summed CE is divided by it, so the accumulated
                gradient is a true per-token mean.
            past_key_values / use_cache: HF KV cache (stores MLA latents).
            return_per_sample_loss: return a [B] loss (mean over each
                sequence's tokens) instead of a scalar; used by HellaSwag to
                score candidate endings.
            position_ids: [B, T] RoPE positions of a packed SFT window
                (each conversation restarts at 0). Training/eval only: not
                allowed with a KV cache. Needs `rope_fp32_positions`.
            segment_ids: [B, T] int conversation index within the window
                (padding gets an id of its own); needs `position_ids`.
                Attention is then causal AND within the same segment, so
                packed conversations don't see each other. The mask is
                built once per forward: a flex-attention `BlockMask`, or a
                dense boolean SDPA mask when training with dropout > 0
                (flex has no dropout).
            inputs_embeds: [B, T, C] input embeddings used instead of looking
                up `input_ids` (which still give the shape and labels); the
                VLM passes text embeddings with image features scattered in.
        """
        packed = self._packed_window(
            position_ids, segment_ids, past_key_values)
        if packed is None:
            packed = self._padded_batch(
                attention_mask, past_key_values, input_ids.shape[1])
        use_cache = use_cache if use_cache is not None\
            else getattr(self.config, "use_cache", True)
        cache = past_key_values if use_cache else None

        if labels is not None and attention_mask is not None:
            labels = labels.masked_fill(attention_mask == 0, -100)

        x = self._embed(input_ids, inputs_embeds)
        # Number of already-cached tokens = position of the first new token.
        past_length = past_key_values.get_seq_length()\
            if past_key_values is not None else 0
        x, aux_losses = self._run_trunk(x, cache, past_length, packed)
        h = self.rms_norm_f(x)
        # Mean (not sum) over MoE blocks, so router_loss_coef does not depend
        # on depth. MoE returns each block's aux loss unscaled.
        aux_loss = torch.stack(aux_losses).mean() if aux_losses else None
        logits = self.lm_head(h)

        if labels is None:
            loss = None
        else:
            B, T, C = logits.shape  # C here is the vocab size V

            # Upcast to fp32: softmax over ~49k classes in bf16 is lossy.
            lm_loss = per_token = F.cross_entropy(
                logits.view(-1, C).float(),
                labels.view(-1),
                ignore_index=-100,
                reduction="none",
            )

            if return_per_sample_loss:
                lm_loss = lm_loss.view(B, T)
                loss = lm_loss.sum(dim=1) / (labels != -100).sum(dim=1).clamp_min(1)
            elif num_items_in_batch is not None:
                # Divide by the token count of the whole accumulated batch
                # (not this micro-batch) so micro-batches with more padding
                # are not over-weighted.
                loss = lm_loss = lm_loss.sum() / num_items_in_batch
                if aux_loss is not None:
                    loss = lm_loss + self.config.router_loss_coef * aux_loss
            else:
                loss = lm_loss = lm_loss.mean()
                if aux_loss is not None:
                    loss = lm_loss + self.config.router_loss_coef * aux_loss

            # Per-token mean of this micro-batch (not scaled by grad accum)
            self.last_lm_loss = per_token.detach().sum()\
                / (labels != -100).sum().clamp_min(1)
            self.last_router_loss = aux_loss.detach()\
                if aux_loss is not None else None

        return CausalLMOutputWithPast(
            logits=logits,  # pyright: ignore[reportArgumentType]
            loss=loss,  # pyright: ignore[reportArgumentType]
            past_key_values=past_key_values if use_cache else None, # type: ignore
        )

    def _packed_window(
        self,
        position_ids: torch.Tensor | None,
        segment_ids: torch.Tensor | None,
        past_key_values: Cache | None,
    ) -> PackedWindow | None:
        """Validate the packed-window arguments of `forward` and build the
        attention mask once (shared by every layer).
        None when neither is given (the ordinary path, unchanged)."""
        if position_ids is None and segment_ids is None:
            return None
        if position_ids is None:
            raise ValueError("segment_ids needs position_ids")
        if past_key_values is not None:
            raise ValueError(
                "position_ids / segment_ids are for packed training windows "
                "and can't be used with a KV cache")
        if not getattr(self.config, "rope_fp32_positions", False):
            raise ValueError("position_ids need rope_fp32_positions=True")
        attn_mask = None
        if segment_ids is not None:
            flex = not (self.training and self.config.dropout > 0)
            attn_mask = packed_attention_mask(segment_ids, flex)
        return PackedWindow(position_ids, segment_ids, attn_mask)

    def _padded_batch(
        self,
        attention_mask: torch.Tensor | None,
        past_key_values: Cache | None,
        T: int,
    ) -> PackedWindow | None:
        """Cached forward of a padded batch (batched generation with left
        padding): per-row RoPE positions that skip the padding, and an
        attention mask that hides padded keys. None when nothing is padded,
        which keeps the ordinary path (and its numerics) unchanged.

        `attention_mask` covers the cached tokens and the T new ones, as HF
        `generate` passes it ([B, past + T]); a [B, T] mask is taken to mean
        that the cache holds no padding. A padded query still attends to its
        own key, so no attention row is empty (that would give NaN, which
        would reach the real tokens through the zero-weight padded values).
        """
        if past_key_values is None or attention_mask is None:
            return None
        past = past_key_values.get_seq_length()
        m = attention_mask.bool()
        if m.shape[1] == T and past > 0:
            m = torch.cat([m.new_ones(m.shape[0], past), m], dim=1)
        m = m[:, -(past + T):]  # generate keeps the uncropped prompt's mask
        if m.shape[1] != past + T:
            raise ValueError(f"attention_mask covers {m.shape[1]} tokens, "
                             f"the cache and input {past + T}")
        if bool(m.all()):
            return None
        if not getattr(self.config, "rope_fp32_positions", False):
            raise ValueError("padded batches need rope_fp32_positions=True")
        positions = (m.long().cumsum(-1) - 1).clamp(min=0)[:, -T:]
        q_pos = past + torch.arange(T, device=m.device)
        k_pos = torch.arange(past + T, device=m.device)
        causal = k_pos[None, :] <= q_pos[:, None]  # [T, past + T]
        own = k_pos[None, :] == q_pos[:, None]
        attn_mask = (causal[None] & m[:, None, :]) | own[None]
        return PackedWindow(positions, None, attn_mask[:, None])
