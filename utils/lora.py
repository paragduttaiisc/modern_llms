"""LoRA adapters as weight parametrizations.

The model reads its weights as `module.weight[...]` slices (Matryoshka) and
passes 3-D MoE expert weights straight to `grouped_mm`, so LoRA is applied to
the weight itself rather than to a module's output: `torch.nn.utils.parametrize`
makes `weight` evaluate to

    W + (alpha / r) * B @ A          2-D [out, in]:   A [r, in],    B [out, r]
    W + (alpha / r) * B @ A          3-D [E, out, in]: A [E, r, in], B [E, out, r]

(one adapter per expert for 3-D weights). Nothing in the model changes, and
every code path (packed windows, KV cache, Matryoshka slices) sees the adapted
weight. The cost is materializing W + delta once per forward per adapted
weight, which is small next to activations at training batch sizes.

The forward pass sees bf16(W + delta) when W is bf16: delta entries below
half a bf16 step of W are rounded away in the forward (gradients still reach
A and B, the cast passes them through). That is also exactly what a merged
bf16 checkpoint computes, so training and the merged model agree.

B starts at zero, so an adapted model is exactly the base model at step 0.
`merge_lora` folds the adapters into the weights and removes the
parametrizations, leaving a plain model whose state dict has the original
keys: save it like any checkpoint and every eval path (vLLM, lm-eval, BFCL,
eval_vlm) uses it unchanged. `lora_state_dict` returns only the adapter
tensors (the small artifact to keep per task).

Targets are parameter names relative to their module, matched by suffix:
`attn` = q_proj, kv_down, k_up, v_up, proj (every attention matrix);
`experts` = the MoE expert weights (gate_up_weight / up_weight, down_weight);
`dense_ffn` = gate_proj, up_proj, down_proj. The router, norms, embedding and
lm_head are never adapted.
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn.utils import parametrize

TARGETS = {
    "attn": {"q_proj.weight", "kv_down.weight", "k_up.weight", "v_up.weight", "proj.weight"},
    "experts": {"gate_up_weight", "up_weight", "down_weight"},
    "dense_ffn": {"gate_proj.weight", "up_proj.weight", "down_proj.weight"},
}


class LoRA(nn.Module):
    """Parametrization W -> W + scale * B @ A for a 2-D or 3-D (per-expert) weight."""

    def __init__(self, weight: torch.Tensor, rank: int, alpha: float) -> None:
        super().__init__()
        *lead, out_f, in_f = weight.shape
        self.scale = alpha / rank
        self.lora_A = nn.Parameter(torch.empty(*lead, rank, in_f, dtype=torch.float32,
                                               device=weight.device))
        self.lora_B = nn.Parameter(torch.zeros(*lead, out_f, rank, dtype=torch.float32,
                                               device=weight.device))
        # As nn.Linear's default init (kaiming uniform, a = sqrt(5)) on A
        bound = 1.0 / math.sqrt(in_f)
        nn.init.uniform_(self.lora_A, -bound, bound)

    def delta(self) -> torch.Tensor:
        return (self.lora_B @ self.lora_A) * self.scale

    def forward(self, w: torch.Tensor) -> torch.Tensor:
        return w + self.delta().to(w.dtype)


def _targets(names: str | list[str]) -> set[str]:
    keys = names.split(",") if isinstance(names, str) else names
    out: set[str] = set()
    for k in keys:
        if k not in TARGETS:
            raise ValueError(f"unknown LoRA target {k!r} (choose from {sorted(TARGETS)})")
        out |= TARGETS[k]
    return out


def add_lora(model: nn.Module, rank: int = 16, alpha: float | None = None,
             targets: str | list[str] = "attn", exclude: tuple[str, ...] = ()) -> list[str]:
    """Freeze `model` and add LoRA to every matching weight. Returns the adapted
    parameter names. `exclude`: name prefixes to skip (e.g. the vision tower
    of a VLM, which has its own q_proj/k_proj names)."""
    alpha = float(2 * rank if alpha is None else alpha)
    want = _targets(targets)
    model.requires_grad_(False)
    done = []
    for name, p in list(model.named_parameters()):
        if name.startswith(exclude) or p.ndim not in (2, 3):
            continue
        if not any(name == t or name.endswith("." + t) for t in want):
            continue
        mod_name, _, pname = name.rpartition(".")
        mod = model.get_submodule(mod_name)
        parametrize.register_parametrization(mod, pname, LoRA(p.detach(), rank, alpha))
        done.append(name)
    if not done:
        raise ValueError(f"no parameters matched LoRA targets {targets!r}")
    return done


def lora_parameters(model: nn.Module) -> list[nn.Parameter]:
    return [p for n, p in model.named_parameters() if ".lora_A" in n or ".lora_B" in n]


def lora_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """Adapter tensors only, keyed like `layers.0.attn.parametrizations.q_proj.weight.0.lora_A`."""
    return {n: p.detach().cpu() for n, p in model.named_parameters()
            if ".lora_A" in n or ".lora_B" in n}


def load_lora_state_dict(model: nn.Module, sd: dict[str, torch.Tensor]) -> None:
    params = dict(model.named_parameters())
    missing = [n for n in params if (".lora_A" in n or ".lora_B" in n) and n not in sd]
    unexpected = [n for n in sd if n not in params]
    if missing or unexpected:
        raise ValueError(f"LoRA state: missing {missing[:3]}, unexpected {unexpected[:3]}")
    with torch.no_grad():
        for n, t in sd.items():
            params[n].copy_(t)


@torch.no_grad()
def merge_lora(model: nn.Module) -> None:
    """Fold every adapter into its weight (in the weight's dtype) and remove
    the parametrizations; the model is then a plain model again."""
    for mod in list(model.modules()):
        if not parametrize.is_parametrized(mod):
            continue
        for pname in list(mod.parametrizations.keys()):  # pyright: ignore[reportAttributeAccessIssue]
            plist = mod.parametrizations[pname]  # pyright: ignore[reportIndexIssue]
            lora = plist[0]
            w = plist.original
            w.add_(lora.delta().to(w.dtype))
            parametrize.remove_parametrizations(mod, pname, leave_parametrized=False)


def count(model: nn.Module) -> tuple[int, int]:
    """(LoRA parameters, all other parameters)."""
    lp = sum(p.numel() for p in lora_parameters(model))
    total = sum(p.numel() for p in model.parameters())
    return lp, total - lp
