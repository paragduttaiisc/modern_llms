"""Train the vision-language model (see vlm/ and the VLM plan).

Stage 1 (alignment): the LLM and both vision encoders are frozen; only the
projector and the two marker-embedding deltas train, on captions.

    accelerate launch --num_processes=8 --mixed_precision=bf16 train_vlm.py \\
        --llm=models/MoE-8x2-100B-QKNorm-SFT/checkpoint-6371 \\
        --train-sources="data/VLM/recap558k/*.tar:1" \\
        --val-sources="data/VLM/val/recap558k/*.tar" \\
        --save-dir=models/VLM-stage1 --wandb-run-name=VLM-stage1

Stage 2 (multimodal SFT): everything trains (the encoders unless
`--freeze-vision`), starting from stage 1's projector (`--init-vlm`), with
text SFT windows mixed in (`--text-manifest`, `--text-frac`) and ZeRO-2
via FSDP2 (`--fsdp`, pure bf16 as in train.py). See run_vlm_stage2.sh.

Smoke test without a checkpoint: `--tiny-llm` builds a small random LLM
(the local test config from CLAUDE.md), with `--dont-log --dont-save`.
"""
import argparse
import math
import os

import torch
from accelerate import PartialState
from transformers import TrainingArguments, set_seed

from model import Model, ModelConfig
from utils import get_tokenizer
from utils import human_readable_numbers as hrn
from vlm import VLM, TextWindows, VisionTower, VLMDataset, VLMTrainer

# FSDP2 units: LLM blocks and both encoders' layers (the rest is the root)
FSDP_WRAP = ["Block", "SiglipEncoderLayer", "Dinov2WithRegistersLayer"]


def parse_sources(spec: str) -> list[tuple[str, float]]:
    """"glob:weight,glob:weight" -> [(glob, weight)] (weight defaults to 1)."""
    out = []
    for part in spec.split(","):
        pattern, weight = part, 1.0
        if ":" in part:
            head, tail = part.rsplit(":", 1)
            try:
                pattern, weight = head, float(tail)
            except ValueError:
                pass
        out.append((pattern, weight))
    return out


def parse_named(spec: str) -> dict[str, str]:
    """"name=glob,name=glob" -> {name: glob}; a bare glob is named "vlm"."""
    out = {}
    for part in spec.split(","):
        name, _, pattern = part.rpartition("=")
        out[name or "vlm"] = pattern
    return out


def build_llm(args) -> Model:
    if args.tiny_llm:
        cfg = ModelConfig(
            vocab_size=49216, block_size=args.block_size, embedding_size=256,
            sa_head_size=64, num_attention_heads=4, kv_latent_size=64, rope_size=16,
            ff_hidden_size=1024, num_hidden_layers=2, experts=4, active_experts=2,
            num_residual_streams=1, non_linearity="SwiGLU", dropout=0.0,
            rope_fp32_positions=True, rope_theta=100000.0, qk_norm=True)
        llm = Model(cfg)
        llm.apply(llm.weight_init)
        return llm.to(torch.bfloat16)  # pyright: ignore[reportCallIssue]
    llm = Model.from_pretrained(args.llm, torch_dtype=torch.bfloat16)
    if llm.config.block_size != args.block_size:
        raise ValueError(f"--block-size {args.block_size} != the LLM's "
                         f"{llm.config.block_size}")
    llm.config.dropout = 0.0  # packed windows use flex attention (no dropout)
    llm.config.block_checkpoint = args.activation_checkpointing
    llm.config.block_checkpoint_layers = args.checkpoint_layers
    return llm


def main(args):
    torch.set_float32_matmul_precision("medium")
    set_seed(args.seed)
    if args.fsdp:
        # Pure bf16 weights and grads (Accelerate's FSDP2 would keep fp32
        # masters under mixed precision); see train.py
        os.environ["ACCELERATE_MIXED_PRECISION"] = "no"
    os.environ["WANDB_PROJECT"] = args.wandb_project
    os.environ["WANDB_ENTITY"] = args.wandb_entity
    state = PartialState()
    world = int(os.environ.get("WORLD_SIZE", "1"))
    tokens_per_step = args.batch_size * world * args.block_size * args.grad_accum_steps

    tokenizer = get_tokenizer()
    ids = {t: tokenizer.convert_tokens_to_ids(t)
           for t in ("<|image_pad|>", "<|vision_start|>", "<|vision_end|>")}
    if any(i is None or i == tokenizer.unk_token_id for i in ids.values()):
        raise ValueError(f"tokenizer lacks a vision token: {ids}")

    llm = build_llm(args)
    vision = VisionTower(args.siglip, args.dino)
    vlm = VLM(llm, vision, ids["<|image_pad|>"], ids["<|vision_start|>"],
              ids["<|vision_end|>"])
    if args.stage == 1:
        vlm.freeze_llm()
        vlm.freeze_vision()
    elif args.freeze_vision:
        vlm.freeze_vision()
    if any(p.requires_grad for p in vlm.vision.parameters()):
        vision.gradient_checkpointing(True)
    if args.init_vlm:  # e.g. stage 2 from stage 1's trainable weights
        from safetensors.torch import load_file
        _, unexpected = vlm.load_state_dict(
            load_file(os.path.join(args.init_vlm, "vlm_trainable.safetensors")),
            strict=False)
        if unexpected:
            raise ValueError(f"unexpected keys: {unexpected}")
    if args.fsdp:
        vlm.to(torch.bfloat16)  # one dtype per FSDP2 unit (the projector was fp32)
    if torch.cuda.is_available():
        vlm.cuda()
    if args.compile:
        vlm.llm.compile()

    resume_iter, ckpt = 0, None
    if args.resume_training and os.path.isdir(args.save_dir):
        steps = [int(d.split("-")[-1]) for d in os.listdir(args.save_dir)
                 if d.startswith("checkpoint-")]
        if steps:
            resume_iter = max(steps)
            ckpt = os.path.join(args.save_dir, f"checkpoint-{resume_iter}")
    trainset = VLMDataset(parse_sources(args.train_sources), tokenizer, args.block_size,
                          train=True, p64=args.p64, max_images=args.max_images,
                          seed=args.seed + resume_iter,
                          text_manifest=args.text_manifest, text_frac=args.text_frac,
                          exclude=args.exclude_samples)
    evalsets = {}
    if args.val_sources:
        for name, pattern in parse_named(args.val_sources).items():
            evalsets[name] = VLMDataset([(pattern, 1.0)], tokenizer, args.block_size,
                                        train=False, p64=args.p64,
                                        max_images=args.max_images)
    for group in filter(None, args.text_val_groups.split(",")):
        evalsets[f"text_{group}"] = TextWindows(args.text_manifest, f"val_{group}",
                                                args.block_size, args.text_val_windows)
    # One VLM set alone keeps stage 1's plain eval_loss keys
    valset = (evalsets.get("vlm") if list(evalsets) == ["vlm"] else evalsets) or None

    if state.is_main_process:
        n_all = sum(p.numel() for p in vlm.parameters())
        n_train = sum(p.numel() for p in vlm.parameters() if p.requires_grad)
        print(f"VLM: {hrn(n_all)} params, {hrn(n_train)} trainable; stage {args.stage}")
        print(f"GPUs {world}, window {args.block_size}, grad accum {args.grad_accum_steps}: "
              f"{hrn(tokens_per_step)} tokens/step, {args.n_iters} steps")

    warm = args.warmup_iters if args.warmup_iters >= 0 else math.ceil(0.03 * args.n_iters)
    training_args = TrainingArguments(
        output_dir=args.save_dir,
        torch_compile=False,  # the LLM alone is compiled (--compile)
        max_steps=args.n_iters,
        ignore_data_skip=True,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        eval_on_start=not args.dont_eval and valset is not None,
        eval_strategy="no" if args.dont_eval or valset is None else "steps",
        eval_steps=None if args.dont_eval else args.eval_interval,
        gradient_accumulation_steps=args.grad_accum_steps,
        save_total_limit=0 if args.dont_save else 5,
        save_strategy="no" if args.dont_save else "steps",
        save_steps=-1 if args.dont_save else args.save_interval,
        learning_rate=args.adamw_lr,
        weight_decay=args.adamw_weight_decay,
        adam_beta1=0.9, adam_beta2=0.95, adam_epsilon=1e-8,
        bf16=torch.cuda.is_available() and not args.fsdp,
        logging_steps=args.log_interval,
        run_name=args.wandb_run_name,
        max_grad_norm=args.max_grad_norm,
        # Stage 1: a micro-batch with images of one mode leaves the other
        # mode's first projector layer unused
        ddp_find_unused_parameters=True,
        remove_unused_columns=False,
        # ZeRO-2: params gathered once per step, grads/optimizer state sharded
        fsdp="shard_grad_op auto_wrap" if args.fsdp else "",
        fsdp_config={"version": 2, "transformer_layer_cls_to_wrap": FSDP_WRAP}
        if args.fsdp else None,
        report_to="wandb" if args.wandb_run_name else "none",
    )
    trainer = VLMTrainer(
        model=vlm,
        args=training_args,
        train_dataset=trainset,
        eval_dataset=valset,
        block_size=args.block_size,
        warmup_iters=warm,
        last_decay_iter=args.n_iters,
        muon_lr=args.muon_lr,
        muon_weight_decay=args.muon_weight_decay,
        # Warmup, then linear decay to 0 at the last step
        anneal_lr_mult=1.0, anneal_shape=args.lr_shape,
        anneal_final_mult=args.final_lr_mult,
        anneal_warmup_iters=warm,
        log_step_offset=args.log_step_offset,
        vlm_config={"stage": args.stage, "llm": args.llm, "siglip": args.siglip,
                    "dino": args.dino, "block_size": args.block_size,
                    "image_tokens": [144, 64], "p64": args.p64,
                    "init_vlm": args.init_vlm, "text_frac": args.text_frac},
        skip_hellaswag=args.stage == 1 or args.skip_hellaswag,
        num_workers=args.num_workers,
        encoder_lr=args.encoder_lr,
        encoder_weight_decay=args.encoder_weight_decay,
    )
    trainer.train(resume_from_checkpoint=ckpt)
    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Train the VLM")
    p.add_argument("--stage", type=int, default=1, choices=[1, 2])
    p.add_argument("--llm", default="models/MoE-8x2-100B-QKNorm-SFT/checkpoint-6371")
    p.add_argument("--tiny-llm", action="store_true", help="Small random LLM for smoke tests")
    p.add_argument("--siglip", default="data/VLM/encoders/siglip2-so400m-patch16-384")
    p.add_argument("--dino", default="data/VLM/encoders/dinov2-with-registers-large")
    p.add_argument("--init-vlm", default=None, help="Checkpoint dir with vlm_trainable.safetensors to start from")
    p.add_argument("--train-sources", required=True, help='"glob:weight,..." of .tar shards')
    p.add_argument("--exclude-samples", default=None,
                   help="JSON {\"ids\": [...]} of training sample ids to skip (the "
                        "benchmark-image blocklist from scripts/vlm/image_overlap.py)")
    p.add_argument("--val-sources", default=None,
                   help='Held-out .tar shards: "glob" or "name=glob,name=glob" (eval_<name>_loss each)')
    p.add_argument("--text-manifest", default="data/SFT/manifest.json",
                   help="Text SFT build for replay windows and text validation")
    p.add_argument("--text-frac", type=float, default=0.0,
                   help="Share of training windows that are text SFT windows")
    p.add_argument("--text-val-groups", default="",
                   help='Text SFT val groups to evaluate, e.g. "chat,code,math,tools"')
    p.add_argument("--text-val-windows", type=int, default=64, help="Windows per text val group")
    p.add_argument("--freeze-vision", action="store_true", help="Stage 2: keep both encoders frozen")
    p.add_argument("--encoder-lr", type=float, default=2e-5, help="AdamW LR of the encoders (stage 2)")
    p.add_argument("--encoder-weight-decay", type=float, default=0.0)
    p.add_argument("--fsdp", action="store_true", help="ZeRO-2 via FSDP2, pure bf16 (stage 2)")
    p.add_argument("--skip-hellaswag", action="store_true")
    p.add_argument("--block-size", type=int, default=8192)
    p.add_argument("--p64", type=float, default=0.3, help="Share of 1-2 image samples at 64 tokens per image (else 144)")
    p.add_argument("--max-images", type=int, default=48, help="Max images per packed window")
    p.add_argument("--batch-size", type=int, default=1, help="Windows per GPU per micro-batch")
    p.add_argument("--grad-accum-steps", type=int, default=1)
    p.add_argument("--n-iters", type=int, default=3000)
    p.add_argument("--warmup-iters", type=int, default=-1, help="-1 = 3%% of --n-iters")
    p.add_argument("--lr-shape", choices=["linear", "1-sqrt"], default="linear")
    p.add_argument("--final-lr-mult", type=float, default=0.0, help="LR multiplier at the last step")
    p.add_argument("--muon-lr", type=float, default=0.02)
    p.add_argument("--muon-weight-decay", type=float, default=0.0)
    p.add_argument("--adamw-lr", type=float, default=1e-3)
    p.add_argument("--adamw-weight-decay", type=float, default=0.0)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--activation-checkpointing", action="store_true")
    p.add_argument("--checkpoint-layers", type=int, default=None,
                   help="With --activation-checkpointing, checkpoint only the first N "
                        "LLM blocks (default: all)")
    p.add_argument("--compile", action="store_true", help="torch.compile the LLM")
    p.add_argument("--num-workers", type=int, default=6)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--save-dir", default="models/VLM-stage1")
    p.add_argument("--resume-training", action="store_true")
    p.add_argument("--log-interval", type=int, default=10)
    p.add_argument("--eval-interval", type=int, default=500)
    p.add_argument("--save-interval", type=int, default=500)
    p.add_argument("--log-step-offset", type=int, default=0)
    p.add_argument("--dont-save", action="store_true")
    p.add_argument("--dont-eval", action="store_true")
    p.add_argument("--wandb-run-name", default=None)
    p.add_argument("--wandb-project", default="improved-transformer")
    p.add_argument("--wandb-entity", default="statsml-csa-iisc")
    main(p.parse_args())
