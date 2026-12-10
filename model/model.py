import copy
import math
from typing import NamedTuple, cast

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
from .engram import Engram, engram_table_size
from .layer import Block, prefix_rms_norm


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
    """Decoder-only LM with optional multi-token prediction (MTP).

    With `n_future_tokens == 1` this is a standard next-token model with
    `num_hidden_layers` blocks. With `n_future_tokens = n > 1` it follows
    Gloeckle et al. (2024): a shared trunk of `num_hidden_layers - 1` blocks
    feeds `n` parallel single-block heads, where head `i` predicts token
    `t + 1 + i`. All heads share the tied unembedding. Head 0 is the
    next-token head, so the next-token path is still `num_hidden_layers`
    blocks deep.

    Data flow: token ids [B, T] -> embedding [B, T, C] -> trunk blocks
    (MLA attention + dense FFN or MoE, see `layer.Block`) -> final RMSNorm
    (or per-head block + RMSNorm with MTP) -> tied unembedding [B, T, V].
    The input embedding and `lm_head` share one weight matrix, and a single
    `RotaryEmbedding` is shared by every attention layer.

    Optional features layered on top:
    - MoE: each MoE block returns an unscaled load-balancing aux loss; the
      mean over all MoE blocks that ran is added to the LM loss, scaled by
      `router_loss_coef`.
    - Draft vocab (`draft_vocab_size > 0`, MTP only): extra heads 1..n-1
      predict over a reduced set of frequent tokens, which makes their
      unembedding cheaper. Head 0 always uses the full vocab.
    - Matryoshka nesting (`matryoshka_fracs`): smaller models are prefix
      slices of this one's weights and can be run by passing a width
      `frac` < 1, or extracted with `extract_matryoshka`.

    Side effects for logging: training/eval forwards stash detached loss
    values in `last_lm_loss`, `last_router_loss`, `last_mtp_losses` and
    `last_losses_by_frac`, which `LLMTrainer` reads to log loss components.
    """
    config_class = ModelConfig
    base_model_prefix = "modern_transformer"
    # Declared for the type checker: nn.Module.__getattr__ would otherwise
    # type buffers and `config` as a generic Tensor | Module.
    config: ModelConfig
    # (Only registered when draft_vocab_size > 0.)
    draft_vocab: torch.Tensor  # pyright: ignore[reportUninitializedInstanceVariable]
    vocab_to_draft: torch.Tensor  # pyright: ignore[reportUninitializedInstanceVariable]

    _tied_weights_keys = {"lm_head.weight": "tok_emb_table.weight"}  # noqa: RUF012

    def __init__(
            self,
            config: ModelConfig,
    ) -> None:
        """Build the embedding, trunk, output head(s) and buffers.

        With `n_future_tokens == 1` the layout is `layers` (L blocks) +
        `rms_norm_f`, matching pre-MTP checkpoints. Otherwise it is
        `layers` (L - 1 blocks) + `mtp_heads` (n blocks) + `mtp_norms`.
        Raises on configurations the model cannot represent.
        """
        super().__init__(config)
        self.n_future_tokens = config.n_future_tokens
        if self.n_future_tokens < 1:
            raise ValueError("n_future_tokens must be >= 1")
        if self.n_future_tokens > 1 and config.num_hidden_layers < 2:
            raise ValueError("MTP needs num_hidden_layers >= 2 (trunk + head)")
        for frac in config.matryoshka_fracs:
            config.matryoshka_dims(frac)  # validates every nested size
        nested = len(config.matryoshka_fracs) > 1
        if getattr(config, "mtp_nested_only", False) and not (
                nested and config.n_future_tokens > 1):
            raise ValueError("mtp_nested_only needs n_future_tokens > 1 and "
                             "more than one Matryoshka size")
        if getattr(config, "kd_weight", 0.0) > 0 and not nested:
            raise ValueError("kd_weight > 0 needs more than one Matryoshka size")
        if len(config.matryoshka_fracs) > 1 and config.num_residual_streams > 1:
            raise NotImplementedError("Matryoshka nesting with mHC streams")
        # Matryoshka width used by forward() when no `matryoshka_frac` is
        # passed (the trainer sets it per micro-batch and per eval pass).
        self.active_frac = 1.0
        # Matryoshka widths trained together on every training batch: the
        # training loss is the sum of each width's loss on the same tokens.
        # Empty = train only `active_frac` (set by the trainer).
        self.train_fracs: list[float] = []
        # Knowledge distillation between widths (see config.kd_weight): the
        # full model's head-0 hidden states [B*T, C], detached, captured
        # during the full-width forward of an all-sizes step and read by the
        # nested widths' forwards on the same batch.
        self._capture_teacher = False
        self._kd_teacher: torch.Tensor | None = None

        self.tok_emb_table = nn.Embedding(
            config.vocab_size, config.embedding_size)
        self.emb_drop = nn.Dropout(config.dropout)
        self.rotary_emb = RotaryEmbedding(
            dim=config.rope_size, theta=getattr(config, "rope_theta", 10000.0))  # pyright: ignore[reportArgumentType]
        # Read by every attention layer (see attention.rope_fp32)
        self.rotary_emb.fp32_positions = getattr(  # pyright: ignore[reportAttributeAccessIssue, reportArgumentType]
            config, "rope_fp32_positions", False)

        n_trunk = config.num_hidden_layers if self.n_future_tokens == 1\
            else config.num_hidden_layers - 1
        self.layers = nn.ModuleList(
            [self._make_block(config) for _ in range(n_trunk)])
        if self.n_future_tokens == 1:
            self.rms_norm_f = nn.RMSNorm(config.embedding_size, eps=1e-6)
        else:
            self.mtp_heads = nn.ModuleList([
                self._make_block(config)
                for _ in range(self.n_future_tokens)])
            self.mtp_norms = nn.ModuleList([
                nn.RMSNorm(config.embedding_size, eps=1e-6)
                for _ in range(self.n_future_tokens)])
            if config.draft_vocab_size > 0:
                if config.draft_vocab_size > config.vocab_size:
                    raise ValueError("draft_vocab_size > vocab_size")
                # Persistent so checkpoints carry their draft vocabulary.
                # Placeholder until set_draft_vocab() is called (train.py).
                # draft_vocab: [K] sorted token ids (draft index -> token id).
                # vocab_to_draft: [V] token id -> draft index, or -100 (the
                # cross-entropy ignore index) for tokens outside the draft.
                self.register_buffer(
                    "draft_vocab", torch.arange(config.draft_vocab_size))
                self.register_buffer(
                    "vocab_to_draft", torch.full((config.vocab_size,), -100))
                self.vocab_to_draft[:config.draft_vocab_size] =\
                    torch.arange(config.draft_vocab_size)
        self.engrams = self._make_engrams(config, n_trunk)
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
        self.last_mtp_losses = None
        self.last_kd_loss = None  # mean KL to the full model (nested widths)
        # With train_fracs: {frac: (lm loss, MTP head losses | None)} of the
        # last training forward, for the trainer's per-size logging.
        self.last_losses_by_frac: dict[float, tuple[
            torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]] = {}

    def _make_engrams(self, config: ModelConfig, n_trunk: int) -> nn.ModuleDict | None:
        """Engram memories keyed by the trunk layer they follow ("-1" = the
        embedding), or None. Table rows are sized from the FFN parameters
        (3-D expert weights for MoE) unless `engram_table_size` is set."""
        layers = sorted(set(getattr(config, "engram_layers", None) or []))
        if not layers:
            return None
        if any(not -1 <= i < n_trunk for i in layers):
            raise ValueError(f"engram_layers must be in -1..{n_trunk - 1}")
        if config.num_residual_streams > 1 or len(config.matryoshka_fracs) > 1:
            raise NotImplementedError("engrams with mHC or Matryoshka")
        ffn = sum(p.numel() for layer in self.layers
                  for p in cast(nn.Module, layer.ffn).parameters()
                  if config.experts == 1 or p.ndim == 3)
        rows = config.engram_table_size or engram_table_size(
            ffn, config.engram_frac, len(layers), config.engram_tables,
            config.engram_dim)
        engrams = nn.ModuleDict({str(i): Engram(
            config.embedding_size, config.engram_tables, config.engram_dim,
            rows, config.engram_gate, config.engram_hash) for i in layers})
        tables = sum(p.numel() for e in engrams.values()
                     for p in e.tables.parameters())  # pyright: ignore[reportAttributeAccessIssue]
        print(f"engram: {len(layers)} modules after layers {layers}, "
              f"{config.engram_tables} tables x 2 orders, {rows} rows x "
              f"{config.engram_dim}; tables {tables:,} params = "
              f"{tables / ffn:.1%} of FFN ({ffn:,})")
        return engrams

    def _add_engram(self, key: int, x: torch.Tensor,
                    input_ids: torch.Tensor | None) -> torch.Tensor:
        """x + the engram after trunk layer `key` (-1 = embedding), if any."""
        if self.engrams is None or str(key) not in self.engrams:
            return x
        if input_ids is None:
            raise ValueError("engrams need input_ids")
        return x + self.engrams[str(key)](input_ids, x)

    @torch.no_grad()
    def set_draft_vocab(self, token_ids: torch.Tensor) -> None:
        """Set the reduced vocabulary of the extra MTP heads (any order).

        `token_ids` must hold exactly `draft_vocab_size` distinct ids. They
        are stored sorted in `draft_vocab`, and `vocab_to_draft` is rebuilt
        as the inverse map (-100 for tokens not in the draft vocab). train.py
        calls this with the most frequent tokens of a counts file. Both are
        buffers, so the result is saved with the checkpoint.
        """
        token_ids = torch.as_tensor(token_ids).long().unique()  # sorted
        if token_ids.numel() != self.config.draft_vocab_size:
            raise ValueError(
                f"expected {self.config.draft_vocab_size} unique ids, "
                f"got {token_ids.numel()}")
        if token_ids.min() < 0 or token_ids.max() >= self.config.vocab_size:
            raise ValueError("draft token id out of range")
        token_ids = token_ids.to(self.draft_vocab.device)
        self.draft_vocab.copy_(token_ids)
        self.vocab_to_draft.fill_(-100)
        self.vocab_to_draft[token_ids] = torch.arange(
            token_ids.numel(), device=token_ids.device)

    def _uses_draft_vocab(self, head_idx: int) -> bool:
        """True if head `head_idx` predicts over the draft vocab (only extra
        MTP heads, and only when a draft vocab is configured)."""
        return head_idx > 0 and self.config.draft_vocab_size > 0

    def _head_logits(self, head_idx: int, h: torch.Tensor) -> torch.Tensor:
        """Unembed one head. Extra heads with a draft vocab return logits
        over `draft_vocab` (indices into it, not token ids). A Matryoshka
        sub-width hidden state (d' = h.shape[-1]) uses the first d' columns
        of the tied unembedding.

        `h` is [..., d']; the result is [..., V] (head 0, or no draft vocab)
        or [..., K] (extra head with a draft vocab of size K).
        """
        d = h.shape[-1]
        if not self._uses_draft_vocab(head_idx):
            if d == self.config.embedding_size:
                return self.lm_head(h)
            return F.linear(h, self.lm_head.weight[:, :d], self.lm_head.bias)
        # Gathering K rows of the [V, C] unembedding makes the projection
        # K/V as expensive; gradients still flow into the shared weight.
        return F.linear(
            h,
            self.lm_head.weight[self.draft_vocab, :d],
            self.lm_head.bias[self.draft_vocab],
        )

    @staticmethod
    def _make_block(config: ModelConfig) -> Block:
        """One transformer block (used for both trunk layers and MTP heads),
        translating `ModelConfig` field names to `Block` arguments."""
        return Block(
            embedding_size=config.embedding_size,
            sa_head_size=config.sa_head_size,
            ff_hidden_size=config.ff_hidden_size,
            n_experts=config.experts,
            n_active_experts=config.active_experts,
            rope_size=config.rope_size,
            kv_latent_size=config.kv_latent_size,
            num_attn_heads=config.num_attention_heads,
            num_residual_streams=config.num_residual_streams,
            block_size=config.block_size,
            activation=config.non_linearity,
            dropout=config.dropout,
            exact_ffn_hidden=config.ff_hidden_exact,
            qk_norm=getattr(config, "qk_norm", False),
        )

    def weight_init(self, module):
        """Initialize one submodule; applied via `model.apply(...)` in train.py.

        Linear layers get Xavier-normal weights and zero bias, except mHC
        projections, which start near zero so stream mixing begins close to
        a fixed pattern (the residual mixing bias starts at 0.1 * identity).
        Embeddings use std 1/sqrt(C) and RMSNorm gains start at 1. Modules
        not matched here (e.g. 3-D MoE expert weights) keep the init they
        set themselves.
        """
        if isinstance(module, nn.Conv1d):
            if getattr(module, "is_engram_zero_init", False):
                nn.init.zeros_(module.weight)
            else:
                nn.init.xavier_normal_(module.weight)
        elif isinstance(module, nn.Linear):
            # mHC projections are tagged by MHCRouter. (This used to match any
            # Linear with 4 or 16 outputs, which also caught 4/16-expert
            # routers.)
            if getattr(module, "is_mhc_projection", False):
                nn.init.normal_(module.weight, mean=0.0, std=0.001)
                if module.bias is not None:
                    if getattr(module, "is_mhc_residual", False):
                        n = math.isqrt(module.out_features)
                        with torch.no_grad():
                            module.bias.copy_(torch.eye(n).view(-1) * 0.1)
                    else:
                        nn.init.zeros_(module.bias)
            else:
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
    # Building blocks of the forward pass
    # ------------------------------------------------------------------ #

    def _embed(self, input_ids: torch.Tensor, frac: float,
               inputs_embeds: torch.Tensor | None = None) -> torch.Tensor:
        """Token ids [B, T] -> residual stream [B, T, C'] (C' = frac * C).

        No positional embedding is added here: position enters only through
        RoPE inside attention. With mHC the stream is copied into
        `num_residual_streams` parallel streams, giving [B, T, S, C].
        `inputs_embeds` [B, T, C] (e.g. text embeddings with image features
        scattered in, from the VLM) replaces the embedding lookup.
        """
        x = self.tok_emb_table(input_ids) if inputs_embeds is None\
            else inputs_embeds
        if frac < 1.0:  # Matryoshka: residual stream = first d' dims
            x = x[..., :round(self.config.embedding_size * frac)]
        x = self.emb_drop(x)
        # Match the parameter dtype (e.g. bf16) when running without autocast.
        x = x.to(next(self.parameters()).dtype)
        if self.config.num_residual_streams > 1:
            x = x.unsqueeze(2).repeat(
                1, 1, self.config.num_residual_streams, 1)
        return x

    def _collapse_streams(self, x: torch.Tensor) -> torch.Tensor:
        """mHC: average the S residual streams, [B, T, S, C] -> [B, T, C].
        A no-op with a single stream."""
        return x.mean(dim=2) if self.config.num_residual_streams > 1 else x

    def _run_trunk(
        self,
        x: torch.Tensor,
        past_key_values: Cache | None,
        past_length: int,
        frac: float,
        packed: PackedWindow | None = None,
        input_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Run the trunk blocks in order.

        Returns the trunk output (same shape as `x`) and the list of MoE aux
        losses of the blocks that produced one (empty for a dense model).
        Block `i` uses KV-cache layer `i`; `past_length` is the number of
        cached tokens, used as the RoPE position offset.

        With `block_checkpoint`, each block is recomputed in backward instead
        of storing its activations (less memory, about one extra forward).
        This is only done in training with grad enabled and no KV cache.
        `config.block_checkpoint_layers = n` (if set) checkpoints only the
        first n blocks, trading the spare memory for less recompute.

        `packed` (training only, no cache) gives every block the RoPE
        positions and attention mask of a packed window.

        `input_ids` [B, T] feed the engram memories (`engram_layers`), which
        are added to the stream before the first block (-1) and after the
        listed blocks.
        """
        aux_losses = []
        if self.engrams is not None:
            if past_key_values is not None or packed is not None:
                raise NotImplementedError(
                    "engrams don't support a KV cache or packed windows "
                    "(use generate(..., use_cache=False))")
            x = self._add_engram(-1, x, input_ids)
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
                    past_length=past_length, layer_idx=i, frac=frac,
                    position_ids=position_ids, attn_mask=attn_mask,
                    use_reentrant=False)
            else:
                x, router_loss = layer(
                    x,
                    self.rotary_emb,
                    past_key_values=past_key_values,
                    past_length=past_length,
                    layer_idx=i,
                    frac=frac,
                    position_ids=position_ids,
                    attn_mask=attn_mask,
                )
            if router_loss is not None:
                aux_losses.append(router_loss)
            x = self._add_engram(i, x, input_ids)
        return x, aux_losses

    def _run_head(
        self,
        head_idx: int,
        x: torch.Tensor,
        past_key_values: Cache | None,
        past_length: int,
        frac: float,
        packed: PackedWindow | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Trunk output -> normalized hidden state [B, T, C] for one head.

        Without MTP this is just the final RMSNorm. With MTP, head
        `head_idx` is its own block followed by its own RMSNorm; it uses
        KV-cache layer `len(layers) + head_idx`, after the trunk's layers.
        Also returns the head block's MoE aux loss (None if dense or no MTP).
        """
        if self.n_future_tokens == 1:
            return prefix_rms_norm(
                self.rms_norm_f, self._collapse_streams(x)), None
        y, router_loss = self.mtp_heads[head_idx](
            x,
            self.rotary_emb,
            past_key_values=past_key_values,
            past_length=past_length,
            layer_idx=len(self.layers) + head_idx,
            frac=frac,
            position_ids=packed.position_ids if packed is not None else None,
            attn_mask=packed.attn_mask if packed is not None else None,
        )
        norm = cast(nn.RMSNorm, self.mtp_norms[head_idx])
        return prefix_rms_norm(norm, self._collapse_streams(y)), router_loss

    def _head_loss(
        self,
        head_idx: int,
        x: torch.Tensor,
        targets: torch.Tensor,
        positions: torch.Tensor | None,
        frac: float,
        kd_positions: torch.Tensor | None = None,
        teacher: torch.Tensor | None = None,
        packed: PackedWindow | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
               torch.Tensor, torch.Tensor | None]:
        """Summed CE of one head, its MoE aux loss (0 if dense), the number
        of targets that counted, the summed KL to the teacher and its count
        (both 0 without a teacher), and, while capturing the teacher, this
        head's hidden states [B*T, C] (else None).

        The head block always runs on every position (attention needs
        them); only the unembedding + CE is restricted to `positions`
        (flattened B*T indices) and, for extra heads, to the draft vocab.
        Targets outside the draft vocab are ignored. Runs under activation
        checkpointing when `mtp_checkpoint` is set.

        `targets` is [B, T] token ids for this head (already shifted by the
        caller), with -100 where there is nothing to predict. The CE is
        summed, not averaged, so the caller can choose the normalization.

        With `teacher` (the full model's head-0 hidden states [B*T, C]) and
        `kd_positions`, the KL term of `_kd_sum` is computed here as well,
        so it shares the checkpointed recompute.

        `packed`: packed training window (see `PackedWindow`); targets that
        cross into another conversation must already be -100.
        """
        h, router_loss = self._run_head(head_idx, x, None, 0, frac, packed)
        h = h.reshape(-1, h.shape[-1])
        T = targets.shape[-1]
        targets = targets.reshape(-1)
        captured = h if self._capture_teacher and head_idx == 0 else None
        if teacher is not None and kd_positions is not None:
            kd_sum, kd_count = self._kd_sum(
                head_idx, h, teacher, kd_positions, T,
                packed.segment_ids if packed is not None else None)
        else:
            kd_sum = kd_count = torch.zeros((), device=h.device)
        if positions is not None:
            h, targets = h[positions], targets[positions]
        if self._uses_draft_vocab(head_idx):
            # Token ids -> draft indices. clamp_min(0) only makes the -100
            # padding a valid index for the lookup; those entries are put
            # back to -100 below. Out-of-draft tokens map to -100 as well.
            mapped = self.vocab_to_draft[targets.clamp_min(0)]
            targets = torch.where(targets == -100, -100, mapped)
        ce = F.cross_entropy(  # fp32 loss even without autocast
            self._head_logits(head_idx, h).float(),
            targets,
            ignore_index=-100,
            reduction="sum",
        )
        if router_loss is None:
            # A tensor, not None, so the return value can pass through
            # torch.utils.checkpoint.
            router_loss = torch.zeros((), device=ce.device, dtype=ce.dtype)
        return (ce, router_loss, (targets != -100).sum(), kd_sum, kd_count,
                captured)

    def _kd_sum(
        self,
        head_idx: int,
        h: torch.Tensor,
        teacher: torch.Tensor,
        kd_positions: torch.Tensor,
        T: int,
        segment_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Summed KL(teacher || student) of head `head_idx`, and its count.

        `h` [B*T, C'] are this (nested) head's hidden states and `teacher`
        [B*T, C] the full model's head-0 hidden states on the same batch.
        Head i at position t drafts token t+1+i, which the full model
        verifies with its next-token distribution at position t + i, so that
        distribution is the target. Heads with a draft vocab are compared
        over the draft vocab only (both distributions renormalized over it).
        `kd_positions` are flattened B*T indices; those whose target
        position t + i falls past the window are not counted, nor (with
        `segment_ids` [B, T] of a packed window) those whose t + i lies in
        another conversation.
        """
        valid = (kd_positions % T) + head_idx < T
        target_pos = torch.where(valid, kd_positions + head_idx, kd_positions)
        if segment_ids is not None:
            seg = segment_ids.reshape(-1)
            valid = valid & (seg[kd_positions] == seg[target_pos])
        student = self._head_logits(head_idx, h[kd_positions]).float()
        with torch.no_grad():
            target = self._head_logits(head_idx, teacher[target_pos]).float()
        kl = F.kl_div(
            student.log_softmax(-1), target.log_softmax(-1),
            log_target=True, reduction="none").sum(-1)
        return (kl * valid).sum(), valid.sum()

    def _mtp_training_loss(
        self,
        x: torch.Tensor,
        labels: torch.Tensor,
        aux_losses: list[torch.Tensor],
        num_items_in_batch: int | None,
        frac: float,
        packed: PackedWindow | None = None,
    ) -> torch.Tensor:
        """Training loss with every MTP head, from trunk output `x`.

        loss = lm_loss + mtp_loss_weight * mean(extra head losses)
               + router_loss_coef * mean(MoE aux losses of trunk and heads).

        Each head's loss runs under activation checkpointing when
        `mtp_checkpoint` is set, so the backward pass recomputes that head
        and only one head's [B, T, V] logits are alive at a time. Logits
        are never returned (the trainer only needs the loss).

        Side effects: sets `last_mtp_losses` ([n] per-head per-token means),
        `last_lm_loss` (head 0's) and `last_router_loss` for logging.

        With a packed window, head i's target at t is dropped when position
        t + i belongs to another conversation than t.
        """
        B, T = labels.shape
        seg = packed.segment_ids if packed is not None else None
        n_valid_0 = (labels != -100).sum().clamp_min(1)
        pos_frac = self.config.mtp_position_frac
        n_sampled = max(1, round(pos_frac * B * T))
        head_losses, logged_losses, kd_means = [], [], []
        # With mtp_nested_only, the full width trains head 0 alone.
        n_heads = 1 if frac == 1.0 and getattr(
            self.config, "mtp_nested_only", False) else self.n_future_tokens
        teacher = self._kd_teacher if frac < 1.0 else None
        kd_positions = None
        if teacher is not None:  # same draw rules as `positions` below
            n_kd = max(1, round(self.config.kd_position_frac * B * T))
            kd_positions = torch.randperm(
                B * T, device=labels.device)[:n_kd]
        for i in range(n_heads):
            # labels[:, t] is token t+1; head i predicts token t+1+i, so its
            # targets are labels shifted left by i, padded with -100 at the
            # end where the target lies past this window.
            targets = labels if i == 0 else torch.cat(
                [labels[:, i:], labels.new_full((B, i), -100)], dim=1)
            if i > 0 and seg is not None:
                # labels[:, t + i] is only a target for t's conversation if
                # t + i is in it (the dataset already masks the last token
                # of each conversation, whose label is the next one's).
                same = torch.cat([seg[:, i:] == seg[:, :-i],
                                  seg.new_zeros((B, i), dtype=torch.bool)], 1)
                targets = targets.masked_fill(~same, -100)
            # Extra heads: fixed-size random subset of positions (fixed size
            # keeps shapes static for torch.compile). Drawn outside the
            # checkpointed function so the recompute sees the same subset.
            positions = torch.randperm(B * T, device=labels.device)[:n_sampled]\
                if i > 0 and pos_frac < 1.0 else None
            if self.config.mtp_checkpoint:
                ce, router_loss, n_valid, kd_sum, kd_count, captured =\
                    checkpoint(
                        self._head_loss, i, x, targets, positions, frac,
                        kd_positions, teacher, packed, use_reentrant=False)
            else:
                ce, router_loss, n_valid, kd_sum, kd_count, captured =\
                    self._head_loss(i, x, targets, positions, frac,
                                    kd_positions, teacher, packed)
            if captured is not None:
                self._kd_teacher = captured.detach()
            if teacher is not None:
                kd_means.append(kd_sum / kd_count.clamp_min(1))
            # Extra heads see fewer targets (shifted ends, sampled positions,
            # out-of-draft-vocab targets); scale the trainer's token count
            # (num_items_in_batch, over all accumulation steps) accordingly
            # so every head is a per-counted-target mean.
            n_valid = n_valid.clamp_min(1)
            denom = n_valid if num_items_in_batch is None\
                else num_items_in_batch * n_valid / n_valid_0
            head_losses.append(ce / denom)
            logged_losses.append(ce.detach() / n_valid)
            if self.config.experts > 1:
                aux_losses.append(router_loss)

        head_losses = torch.stack(head_losses)
        # Head 0 is the ordinary next-token loss and keeps weight 1; the
        # extra heads act as an auxiliary objective.
        lm_loss = head_losses[0]
        loss = lm_loss
        if n_heads > 1:
            loss = loss + self.config.mtp_loss_weight * head_losses[1:].mean()
        aux_loss = torch.stack(aux_losses).mean() if aux_losses else None
        if aux_loss is not None:
            loss = loss + self.config.router_loss_coef * aux_loss
        self.last_kd_loss = None
        if kd_means:
            loss = loss + self._kd_term(
                torch.stack(kd_means).mean(), n_valid_0, num_items_in_batch)

        # Logged values are per-token means of this micro-batch, independent
        # of gradient-accumulation scaling.
        self.last_mtp_losses = torch.stack(logged_losses)
        self.last_lm_loss = self.last_mtp_losses[0]
        self.last_router_loss = aux_loss.detach()\
            if aux_loss is not None else None
        return loss

    # ------------------------------------------------------------------ #
    # Public forward passes
    # ------------------------------------------------------------------ #

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        num_items_in_batch: int | None = None,
        past_key_values: Cache | None = None,
        use_cache: bool | None = None,
        return_per_sample_loss: bool = False,
        matryoshka_frac: float | None = None,
        position_ids: torch.Tensor | None = None,
        segment_ids: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs,
    ) -> CausalLMOutputWithPast:
        """Standard HF forward.

        Logits and eval losses come from head 0 (next token) only, so eval
        perplexity and HellaSwag stay comparable to non-MTP models. The extra
        heads are only run for the MTP training loss and by
        `forward_all_heads` (speculative decoding).

        `matryoshka_frac` (default: `self.active_frac`) selects the nested
        width; a KV cache is only valid for the width it was built with.
        With `train_fracs` set, a training forward with labels runs every
        width in it on the same batch and returns the sum of their losses.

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
                Not supported with Matryoshka all-sizes training.
        """
        packed = self._packed_window(
            position_ids, segment_ids, past_key_values)
        if packed is None:
            packed = self._padded_batch(
                attention_mask, past_key_values, input_ids.shape[1])
        if (
            len(self.train_fracs) > 0
            and matryoshka_frac is None
            and self.training
            and labels is not None
            and not return_per_sample_loss
        ):
            if inputs_embeds is not None:
                raise ValueError("inputs_embeds isn't supported with train_fracs")
            return self._all_sizes_training_forward(
                input_ids, attention_mask, labels, num_items_in_batch, packed)
        frac = self.active_frac if matryoshka_frac is None else matryoshka_frac
        return self._forward(input_ids, attention_mask, labels,
                             num_items_in_batch, past_key_values, use_cache,
                             return_per_sample_loss, frac, packed,
                             inputs_embeds)

    def _packed_window(
        self,
        position_ids: torch.Tensor | None,
        segment_ids: torch.Tensor | None,
        past_key_values: Cache | None,
    ) -> PackedWindow | None:
        """Validate the packed-window arguments of `forward` and build the
        attention mask once (shared by every layer and Matryoshka size).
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

    def _forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None,
        labels: torch.Tensor | None,
        num_items_in_batch: int | None,
        past_key_values: Cache | None,
        use_cache: bool | None,
        return_per_sample_loss: bool,
        frac: float,
        packed: PackedWindow | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> CausalLMOutputWithPast:
        """forward() at width `frac`. Not `self.forward`: Accelerate wraps
        that in autocast, and re-entering the wrapper per size inside one
        compiled graph breaks dynamo.

        A training forward with labels and MTP goes to `_mtp_training_loss`
        and returns only a loss. Otherwise head 0 alone is run and the
        result carries logits [B, T, V], the loss (if labels are given) and
        the cache. Sets `last_lm_loss` / `last_router_loss` when labels are
        given.
        """
        use_cache = use_cache if use_cache is not None\
            else getattr(self.config, "use_cache", True)
        cache = past_key_values if use_cache else None

        if labels is not None and attention_mask is not None:
            # Out of place: with train_fracs the same labels tensor is
            # reused by every size, and autograd has saved it already.
            labels = labels.masked_fill(attention_mask == 0, -100)

        x = self._embed(input_ids, frac, inputs_embeds)
        # Number of already-cached tokens = position of the first new token.
        past_length = past_key_values.get_seq_length()\
            if past_key_values is not None else 0
        x, aux_losses = self._run_trunk(
            x, cache, past_length, frac, packed, input_ids)

        if (
            labels is not None
            and self.training
            and self.n_future_tokens > 1
            and not return_per_sample_loss
        ):
            loss = self._mtp_training_loss(
                x, labels, aux_losses, num_items_in_batch, frac, packed)
            return CausalLMOutputWithPast(loss=loss)  # pyright: ignore[reportArgumentType]

        h, router_loss = self._run_head(
            0, x, cache, past_length, frac, packed)
        if router_loss is not None:
            aux_losses.append(router_loss)
        # Mean (not sum) over MoE blocks, so router_loss_coef does not depend
        # on depth. MoE returns each block's aux loss unscaled.
        aux_loss = torch.stack(aux_losses).mean() if aux_losses else None
        logits = self._head_logits(0, h)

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

            # Distillation between widths (plain next-token models; the MTP
            # path handles it in _mtp_training_loss).
            self.last_kd_loss = None
            if self.training and not return_per_sample_loss:
                h_flat = h.reshape(-1, h.shape[-1])
                if self._capture_teacher:
                    self._kd_teacher = h_flat.detach()
                teacher = self._kd_teacher if frac < 1.0 else None
                if teacher is not None:
                    n_kd = max(1, round(self.config.kd_position_frac * B * T))
                    kd_positions = torch.randperm(
                        B * T, device=labels.device)[:n_kd]
                    kd_sum, kd_count = checkpoint(
                        self._kd_sum, 0, h_flat, teacher, kd_positions, T,
                        packed.segment_ids if packed is not None else None,
                        use_reentrant=False)
                    loss = loss + self._kd_term(
                        kd_sum / kd_count.clamp_min(1),
                        (labels != -100).sum().clamp_min(1),
                        num_items_in_batch)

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

    def _kd_term(
        self,
        kd_mean: torch.Tensor,
        n_valid: torch.Tensor,
        num_items_in_batch: int | None,
    ) -> torch.Tensor:
        """Weighted KL loss to add to a micro-batch's loss.

        `kd_mean` is a per-position mean. With `num_items_in_batch`, the
        CE terms are divided by the token count of the whole accumulated
        batch, so the KL is scaled by this micro-batch's share of it to get
        the same weighting. Stashes the unscaled mean in `last_kd_loss`.
        """
        self.last_kd_loss = kd_mean.detach()
        scale = 1.0 if num_items_in_batch is None\
            else n_valid / num_items_in_batch
        return self.config.kd_weight * kd_mean * scale

    def _all_sizes_training_forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None,
        labels: torch.Tensor,
        num_items_in_batch: int | None,
        packed: PackedWindow | None = None,
    ) -> CausalLMOutputWithPast:
        """Sum of every `train_fracs` width's training loss on one batch.

        Each width keeps weight 1, so the full model's gradient is the same
        as in a run without Matryoshka, plus the smaller widths' gradients.
        The logged `last_*` values are the full model's afterwards.

        With `kd_weight > 0`, the full width runs first and its head-0
        hidden states are captured as the teacher for the nested widths'
        KL terms (see `_kd_sum`); they are dropped when the step ends.

        Side effect: `last_losses_by_frac` maps each width to its
        (lm loss, MTP head losses | None, KL to the full model | None) for
        per-size logging. No cache is used, and no logits are returned.
        """
        fracs = sorted(self.train_fracs, reverse=True)  # full width first
        distill = getattr(self.config, "kd_weight", 0.0) > 0\
            and fracs[0] == 1.0 and len(fracs) > 1
        total, by_frac, full = None, {}, None
        try:
            for frac in fracs:
                self._capture_teacher = distill and frac == 1.0
                # Each _forward overwrites the last_* attributes, so they
                # are copied out after every width.
                # Always set: a training forward with labels returns a loss.
                loss = cast(torch.Tensor, self._forward(
                    input_ids, attention_mask, labels, num_items_in_batch,
                    None, False, False, frac, packed).loss)
                self._capture_teacher = False
                total = loss if total is None else total + loss
                mtp = self.last_mtp_losses if self.n_future_tokens > 1\
                    else None
                by_frac[frac] = (self.last_lm_loss, mtp, self.last_kd_loss)
                if frac == 1.0:
                    full = (self.last_lm_loss, self.last_mtp_losses,
                            self.last_router_loss)
        finally:
            self._capture_teacher = False
            self._kd_teacher = None
        if full is not None:
            self.last_lm_loss, self.last_mtp_losses, self.last_router_loss =\
                full
        self.last_losses_by_frac = by_frac
        return CausalLMOutputWithPast(loss=total)  # pyright: ignore[reportArgumentType]

    @torch.no_grad()
    def forward_all_heads(
        self,
        input_ids: torch.Tensor,
        past_key_values: Cache | None = None,
    ) -> list[torch.Tensor]:
        """Logits of every head, each [B, T, V_i].

        `logits[i][:, t]` predicts token t+1+i. Head 0 is over the full
        vocab; extra heads are over `draft_vocab` when one is set (see
        `predict_all_heads` for token ids). Every head writes its own
        KV-cache layer, so all heads must be run on every position for the
        cache to stay consistent (used by speculative decoding).

        Runs at width `self.active_frac`. Heads 1..n-1 propose draft tokens
        that head 0 later verifies (see `utils/spec_decode.py`).
        """
        frac = self.active_frac
        x = self._embed(input_ids, frac)
        past_length = past_key_values.get_seq_length()\
            if past_key_values is not None else 0
        x, _ = self._run_trunk(
            x, past_key_values, past_length, frac, input_ids=input_ids)
        return [
            self._head_logits(
                i, self._run_head(i, x, past_key_values, past_length, frac)[0])
            for i in range(self.n_future_tokens)
        ]

    @torch.no_grad()
    def predict_all_heads(
        self,
        input_ids: torch.Tensor,
        past_key_values: Cache | None = None,
    ) -> torch.Tensor:
        """Greedy token ids of every head, shape [n_future_tokens, B, T].

        Like `forward_all_heads` (and with the same cache side effects), but
        maps draft-vocab indices back to token ids, so every row is
        comparable. `preds[i][:, t]` is the guess for token t+1+i.
        """
        preds = []
        for i, logits in enumerate(
                self.forward_all_heads(input_ids, past_key_values)):
            ids = logits.argmax(-1)
            # draft_vocab is the draft index -> token id table.
            preds.append(self.draft_vocab[ids]
                         if self._uses_draft_vocab(i) else ids)
        return torch.stack(preds)

    @torch.no_grad()
    def extract_matryoshka(self, frac: float) -> "Model":
        """Standalone model equal to this one run at width `frac`.

        Every nested weight is sliced to its prefix (two-part weights,
        kv_down = [latent | rope] and MoE gate_up = [gate | up], are sliced
        per part and re-concatenated). Raises on any parameter it does not
        know how to slice, so new modules can't be silently mis-extracted.

        The returned model has a plain config at the smaller sizes, with
        `ff_hidden_exact=True` (the sliced FFN width is used as is, without
        the SwiGLU 2/3-and-round rule) and `matryoshka_fracs = [1.0]`. It
        lives on this model's device and dtype and copies its generation
        config, so it can be saved and loaded like any other checkpoint.
        """
        if frac not in self.config.matryoshka_fracs:
            raise ValueError(f"{frac} is not one of the trained sizes "
                             f"{self.config.matryoshka_fracs}")
        dims = self.config.matryoshka_dims(frac)
        d, n_heads = dims["embedding_size"], dims["num_attention_heads"]
        latent, hidden = dims["kv_latent_size"], dims["ffn_hidden"]
        full = self.config.matryoshka_dims(1.0)
        latent_full, hidden_full = full["kv_latent_size"], full["ffn_hidden"]
        head_dim = self.config.sa_head_size
        nope_dim = head_dim - self.config.rope_size

        config = copy.deepcopy(self.config)
        config.embedding_size = d
        config.num_attention_heads = n_heads
        config.kv_latent_size = latent
        config.ff_hidden_size = hidden
        config.ff_hidden_exact = True
        config.matryoshka_fracs = [1.0]
        # Training-only options of a nested model; the extracted model has
        # a single width.
        config.mtp_nested_only = False
        config.kd_weight = 0.0

        def slice_param(name: str, w: torch.Tensor) -> torch.Tensor:
            """Prefix slice of state-dict entry `name` for width `frac`.

            Linear weights are [out, in], so rows are output features and
            columns input features. Attention projections are head-major,
            so keeping the first `n_heads * head_dim` rows keeps whole
            heads. 3-D MoE weights are [E, out, in]; all experts are kept.
            """
            last = name.split(".")[-2:]
            if name in ("tok_emb_table.weight", "lm_head.weight") or\
                    name.endswith("router.weight"):
                return w[:, :d]
            # Not nested: vocab-sized, RoPE-sized (head dim is fixed), or
            # buffers that do not depend on width.
            if name in ("lm_head.bias", "rotary_emb.freqs",
                        "draft_vocab", "vocab_to_draft") or last[-1] == "mask":
                return w
            if last == ["q_proj", "weight"]:
                return w[:n_heads * head_dim, :d]
            if last == ["kv_down", "weight"]:
                # Rows are [latent | rope]: keep the first `latent` latent
                # rows and all rope rows.
                return torch.cat([w[:latent], w[latent_full:]])[:, :d]
            if last == ["k_up", "weight"]:
                # k_up makes only the non-RoPE part of each head's key.
                return w[:n_heads * nope_dim, :latent]
            if last == ["v_up", "weight"]:
                return w[:n_heads * head_dim, :latent]
            if last == ["proj", "weight"]:
                return w[:d, :n_heads * head_dim]
            if last in (["gate_proj", "weight"], ["up_proj", "weight"]):
                return w[:hidden, :d]
            if last == ["down_proj", "weight"]:
                return w[:d, :hidden]
            if last[-1] == "gate_up_weight":
                # [E, gate H | up H, C]: take the first `hidden` of each half.
                return torch.cat(
                    [w[:, :hidden], w[:, hidden_full:hidden_full + hidden]],
                    dim=1)[..., :d]
            if last[-1] == "up_weight":
                return w[:, :hidden, :d]
            if last[-1] == "down_weight":
                return w[:, :d, :hidden]
            if w.ndim == 1 and ("rms_norm" in name or "mtp_norms" in name):
                return w[:d]
            if last in (["q_norm", "weight"], ["k_norm", "weight"]):
                return w  # head dim is never nested
            raise NotImplementedError(f"don't know how to slice {name}")

        param = next(self.parameters())
        # strict=True: the sliced state dict must match the smaller model's
        # parameter and buffer names and shapes exactly.
        # (HF wraps `to` with functools.wraps, which hides its signature from
        # the type checker.)
        small = Model(config).to(  # pyright: ignore[reportCallIssue]
            device=param.device, dtype=param.dtype)
        small.generation_config = copy.deepcopy(self.generation_config)
        state = {name: slice_param(name, w).clone()
                 for name, w in self.state_dict().items()}
        small.load_state_dict(state, strict=True)
        return small
