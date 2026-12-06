"""`VLMTrainer`: `LLMTrainer` adapted to the `VLM` wrapper.

- **Language-model attributes** (losses for logging, MoE stats, config) come
  from `model.llm`, so `_llm` points there.
- **Optimizer:** built from all of the VLM's trainable parameters with the
  LLM trainer's name rules: projector matrices go to Muon, its biases and
  LayerNorm and the marker embedding delta (name contains "emb") to AdamW.
- **Data:** the datasets shard themselves per rank and worker and batches
  hold a variable number of images, so the DataLoaders are built here
  without Accelerate's dispatching/sharding.
- **Encoders** (`vision.*`, when trained): taken out of the name rules (their
  `q_proj` would otherwise get the LLM's head-wise Muon) into AdamW groups at
  `encoder_lr`, with weight decay for >= 2-D params.
- **Checkpoints:** only trainable parameters are saved (`vlm_trainable.safetensors`
  plus `vlm_config.json`); the frozen LLM and encoders come from their own
  checkpoints. With everything trained (stage 2) that is the whole VLM. Under
  FSDP, HF passes the gathered full state dict here and also writes its own
  sharded model/optimizer files, which a resume uses.
"""
import json
import os

import torch
from safetensors.torch import load_file, save_file
from torch.utils.data import DataLoader

from utils import LLMTrainer

from .data import collate


class EvenBatches:
    """Eval loader wrapper: every rank stops after the same number of batches.

    The eval sets shard themselves per (rank, worker) and pack windows per
    stream, so ranks get different window counts (64 text windows over 8
    ranks x 6 workers: 12 on rank 0, 6 on rank 7). Under FSDP every forward
    is a collective, so uneven counts desync the ranks and end in an NCCL
    timeout. Each step all-reduces "I have a batch" (MIN) and all ranks stop
    as soon as one is out; the few windows past that are skipped.
    """

    def __init__(self, loader: DataLoader) -> None:
        self.loader, self.dataset = loader, loader.dataset

    def __iter__(self):
        dist = torch.distributed.is_available() and torch.distributed.is_initialized()
        dev = torch.device("cuda", torch.cuda.current_device()) \
            if torch.cuda.is_available() else torch.device("cpu")
        it = iter(self.loader)
        while True:
            batch = next(it, None)
            if dist:
                ok = torch.tensor([int(batch is not None)], device=dev)
                torch.distributed.all_reduce(ok, op=torch.distributed.ReduceOp.MIN)
                if not ok.item():
                    return
            elif batch is None:
                return
            yield batch

TRAINABLE_FILE = "vlm_trainable.safetensors"


class VLMTrainer(LLMTrainer):
    def __init__(self, *args, vlm_config: dict | None = None,
                 skip_hellaswag: bool = False, num_workers: int = 4,
                 encoder_lr: float = 2e-5, encoder_weight_decay: float = 0.0, **kwargs):
        self.vlm_config = vlm_config or {}
        self.encoder_lr = encoder_lr
        self.encoder_weight_decay = encoder_weight_decay
        self.skip_hellaswag = skip_hellaswag
        self.num_workers = num_workers
        super().__init__(*args, **kwargs)

    @property
    def _llm(self):
        # While scoring HellaSwag: the whole VLM, whose forward runs FSDP's
        # root hooks (calling the inner LLM directly would see sharded
        # embeddings); text-only batches pass straight through it.
        if getattr(self, "_scoring", False):
            return self.model
        return self.model.llm  # pyright: ignore[reportOptionalMemberAccess]

    def create_optimizer(self, model=None):
        return super().create_optimizer(model if model is not None else self.model)

    def _extra_param_groups(self, model) -> tuple[set[int], list[dict]]:
        decay, no_decay = [], []
        for name, p in model.named_parameters():
            if p.requires_grad and (name.startswith("vision.") or ".vision." in name):
                (decay if p.ndim >= 2 else no_decay).append(p)
        if not decay and not no_decay:
            return set(), []
        if int(os.environ.get("LOCAL_RANK", "0")) == 0:
            n = sum(p.numel() for p in decay + no_decay)
            print(f"AdamW (encoders): {len(decay) + len(no_decay)} tensors, "
                  f"{n / 1e6:.0f}M params, lr {self.encoder_lr}")
        groups = [{"params": decay, "algorithm": "adamw", "lr": self.encoder_lr,
                   "wd": self.encoder_weight_decay},
                  {"params": no_decay, "algorithm": "adamw", "lr": self.encoder_lr, "wd": 0.0}]
        return {id(p) for p in decay + no_decay}, [g for g in groups if g["params"]]

    def _loader(self, dataset, batch_size: int) -> DataLoader:
        return DataLoader(dataset, batch_size=batch_size, collate_fn=collate,
                          num_workers=self.num_workers, pin_memory=True,
                          persistent_workers=False,
                          prefetch_factor=4 if self.num_workers else None)

    def get_train_dataloader(self) -> DataLoader:
        return self._loader(self.train_dataset, self.args.per_device_train_batch_size)

    def get_eval_dataloader(self, eval_dataset=None):
        ds = eval_dataset if eval_dataset is not None else self.eval_dataset
        return EvenBatches(self._loader(ds, self.args.per_device_eval_batch_size))

    def log(self, logs: dict, *args, **kwargs) -> None:
        # Peak GPU memory since the start (max over ranks), to size batches.
        # HF calls log() with "loss" on every rank, so the all-reduce is safe.
        if "loss" in logs and torch.cuda.is_available():
            peak = torch.tensor([torch.cuda.max_memory_allocated(),
                                 torch.cuda.max_memory_reserved()], device="cuda",
                                dtype=torch.float64)
            if torch.distributed.is_initialized():
                torch.distributed.all_reduce(peak, op=torch.distributed.ReduceOp.MAX)
            logs["mem_peak_alloc_gb"] = round(peak[0].item() / 2**30, 2)
            logs["mem_peak_reserved_gb"] = round(peak[1].item() / 2**30, 2)
        super().log(logs, *args, **kwargs)

    def evaluate_hellaswag(self) -> float:
        if self.skip_hellaswag:
            return float("nan")
        self._scoring = True
        try:
            return super().evaluate_hellaswag()
        finally:
            self._scoring = False

    def _save(self, output_dir: str | None = None, state_dict=None) -> None:
        output_dir = output_dir or self.args.output_dir
        os.makedirs(output_dir, exist_ok=True)
        vlm = self.accelerator.unwrap_model(self.model)
        if state_dict is None:
            state_dict = vlm.trainable_state_dict()
        else:  # FSDP: the gathered full state dict, every key
            names = vlm.trainable_names()
            state_dict = {k: v for k, v in state_dict.items() if k in names}
        sd = {k: v.detach().cpu().contiguous() for k, v in state_dict.items()}
        save_file(sd, os.path.join(output_dir, TRAINABLE_FILE))
        with open(os.path.join(output_dir, "vlm_config.json"), "w") as f:
            json.dump(self.vlm_config, f, indent=1)
        torch.save(self.args, os.path.join(output_dir, "training_args.bin"))

    def _load_from_checkpoint(self, resume_from_checkpoint, model=None) -> None:
        if self.is_fsdp_enabled:  # HF's sharded-model files, written by every save
            return super()._load_from_checkpoint(resume_from_checkpoint, model)
        vlm = self.accelerator.unwrap_model(model if model is not None else self.model)
        sd = load_file(os.path.join(resume_from_checkpoint, TRAINABLE_FILE))
        _, unexpected = vlm.load_state_dict(sd, strict=False)
        if unexpected:
            raise ValueError(f"unexpected keys in checkpoint: {unexpected}")
