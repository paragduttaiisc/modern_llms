"""Pretrain a modern decoder-only language model from scratch.

This is the training entry point. It turns the command-line arguments into a
`ModelConfig`, builds a `Model` (MLA attention with RoPE, dense or MoE FFNs,
optional multi-token prediction and Matryoshka nesting), and hands it to
`LLMTrainer`, a HuggingFace `Trainer` subclass that adds the Muon/AdamW
optimizer, a warmup + cosine schedule, HellaSwag eval and extra logging.
Training data is streamed by `TokenDataset` from the pre-tokenized `.npy`
shards listed in `--shard-list-file`.

Launch with Accelerate, one process per GPU:

    # Dense model (one expert = a normal FFN)
    accelerate launch --num_processes=8 --mixed_precision=bf16 train.py \\
        --n-experts=1 --batch-size=16 --wandb-run-name="<RunName>"

    # Mixture of Experts (default: 8 experts, 2 active per token)
    accelerate launch --num_processes=8 --mixed_precision=bf16 train.py \\
        --batch-size=8 --wandb-run-name="<RunName>"

    # Larger models: ZeRO-2 via FSDP2 (no --mixed_precision, see main())
    accelerate launch --num_processes=8 train.py --fsdp ...

Continued pretraining (annealing on a high-quality mix) starts a new run
from the weights and optimizer state of an earlier run's checkpoint, at step
0, with no warmup and an LR decaying from 0.1x to 0:

    accelerate launch --num_processes=8 train.py --fsdp <same model flags> \
        --init-from=models/<Run>/checkpoint-<step> --anneal-lr-mult=0.1 \
        --shard-list-file=data/hq_mix_10B.json \
        --val-shard-list-file=data/llm_mix_100B.json --n-iters=<steps> \
        --save-dir=models/<NewRun> --resume-training

For a quick smoke test, add `--dont-log --dont-save --dont-eval --n-iters=20
--n-layers=2` and use fewer processes.
"""
import argparse
import json
import math
import os

import numpy as np
import torch
from accelerate import PartialState
from safetensors.torch import load_file
from transformers import TrainingArguments, set_seed

from model import Model, ModelConfig
from utils import (
    LLMTrainer,
    SFTDataset,
    TokenDataset,
    get_tokenizer,
)
from utils import human_readable_numbers as hrn


def main(args: argparse.Namespace):
    """Build the data, model and trainer from `args` and run training.

    Steps: global setup (seeds, matmul precision, torch.compile limits),
    gradient accumulation from the token budget per optimizer step, the
    train/val `TokenDataset`s (skipping shards already seen when resuming),
    the `Model` (plus its draft vocab for multi-token prediction), and finally
    `LLMTrainer.train()`.
    """
    # Setup
    # Allow TF32 (or bf16-based) matmuls for any fp32 math; much faster on
    # Ampere+ GPUs at a small precision cost.
    torch.set_float32_matmul_precision('medium')
    set_seed(args.seed)
    matryoshka_fracs = [float(f) for f in args.matryoshka_fracs.split(",")]
    if len(matryoshka_fracs) > 1:
        # torch.compile builds one graph per (size, train/eval); raise the
        # recompile limit so it doesn't silently fall back to eager.
        for name in ("recompile_limit", "cache_size_limit"):
            if hasattr(torch._dynamo.config, name):
                setattr(torch._dynamo.config, name, 64)
        # Keep the width a Python constant in each graph. Otherwise dynamo
        # turns it into a symbolic float after a recompile, which crashes
        # inside the checkpointed MTP heads.
        torch._dynamo.config.specialize_float = True
    os.environ["WANDB_PROJECT"] = args.wandb_project
    os.environ["WANDB_ENTITY"] = args.wandb_entity
    # Gradient accumulation: one optimizer step should see about
    # `--effective-tokens-target` tokens (2**19 = 0.5M by default), whatever
    # the number of GPUs and the per-GPU batch size. Each micro-batch step
    # covers batch_size * world_size * block_size tokens, so accumulate
    # ceil(target / that) micro-batches unless --grad-accum-steps is given.
    effective_tokens_target = args.effective_tokens_target
    effective_batch_size = args.batch_size
    world_size = 1
    if torch.cuda.is_available():
        world_size =\
            int(os.environ.get("WORLD_SIZE", torch.cuda.device_count()))
        effective_batch_size *= world_size
    effective_token_size = effective_batch_size * args.block_size
    grad_accum_steps = args.grad_accum_steps if args.grad_accum_steps != -1\
        else math.ceil(effective_tokens_target / effective_token_size)
    if args.fsdp:
        # Pure bf16: Accelerate's FSDP2 upcasts the weights to fp32 masters
        # whenever mixed precision is on, so turn it off. The model is cast
        # to bf16 below; optimizer moments are fp32 (see MuonFP32State).
        os.environ["ACCELERATE_MIXED_PRECISION"] = "no"
    # Only the process/rank info is needed here (to print on rank 0 only).
    # PartialState sets up the distributed process group without fixing
    # mixed-precision or FSDP settings; the HF Trainer later creates its own
    # Accelerator from the TrainingArguments below, and an Accelerator built
    # here first would conflict with it.
    accelerator = PartialState()
    if accelerator.is_main_process:
        print("Targeted Effective tokens:", hrn(args.effective_tokens_target))
        print("Num of GPUs:", world_size)
        print("Batch size per GPU:", args.batch_size)
        print("Sequence length:", args.block_size)
        print("Total effective token size:", hrn(effective_token_size))
        print("Gradient accumulation steps:", grad_accum_steps)
        if args.fsdp:
            print("FSDP2 ZeRO-2 (shard_grad_op), pure bf16 weights and grads")

    # Prepare data
    tokenizer = get_tokenizer()
    ckpt_path, resume_iter = None, 0
    saved_iters = [
        int(d.split("-")[-1]) for d in os.listdir(args.save_dir)
        if d.startswith("checkpoint-")] if os.path.isdir(args.save_dir) else []
    if args.resume_training and (saved_iters or args.resume_iter > 0):
        # Resume from --resume-iter, or else the latest checkpoint-<step>
        # directory in --save-dir.
        resume_iter = args.resume_iter if args.resume_iter > 0 else max(
            saved_iters)
        ckpt_path = os.path.join(args.save_dir, f"checkpoint-{resume_iter}")
    elif args.resume_training and args.init_from is None:
        raise FileNotFoundError(f"no checkpoint-* in {args.save_dir} to resume")
    # --init-from applies only to the first launch of a continued run; a
    # restart (with --resume-training) resumes the run's own checkpoints.
    init_from = args.init_from if ckpt_path is None else None
    # `batch_size` here is the number of tokens consumed per optimizer step
    # (all GPUs, all micro-batches); with `resume_iter` it is used to skip
    # the shards already seen, since the HF data skipping is turned off
    # (`ignore_data_skip` below).
    if args.sft_manifest:
        # SFT: packed chat windows, loss on assistant output only, one
        # validation set per data group (eval_<group>_loss)
        windows_per_step = effective_token_size * grad_accum_steps \
            // args.block_size
        with open(args.sft_manifest) as f:
            sft_manifest = json.load(f)
        n_windows = sum(np.load(os.path.join(
            os.path.dirname(os.path.abspath(args.sft_manifest)),
            f"{p}.tokens.npy"), mmap_mode="r").shape[0]
            for p in sft_manifest["train"])
        if args.n_epochs is not None:
            # The run length follows from the data
            n_iters = n_windows * args.n_epochs // windows_per_step
            if accelerator.is_main_process:
                print(f"--n-iters {args.n_iters} -> {n_iters} "
                      f"({args.n_epochs} epochs of {n_windows} windows)")
            if args.last_decay_iter == args.n_iters:
                args.last_decay_iter = n_iters
            args.n_iters = n_iters
        # Enough passes over the data for --n-iters steps (e.g. short sweeps)
        n_epochs = args.n_epochs or math.ceil(
            args.n_iters * windows_per_step / n_windows)
        trainset = SFTDataset(
            args.sft_manifest, "train", n_epochs=n_epochs,
            resume_iter=resume_iter, windows_per_step=windows_per_step,
            seed=args.seed)
        if trainset.block_size != args.block_size:
            raise ValueError(f"{args.sft_manifest} has windows of "
                             f"{trainset.window} tokens; pass --block-size="
                             f"{trainset.block_size}")
        valset = {k[4:]: SFTDataset(args.sft_manifest, k)
                  for k in sft_manifest if k.startswith("val_")}
        if accelerator.is_main_process:
            print("Tokenizer vocab size:", hrn(tokenizer.vocab_size))
            print(f"SFT: {n_windows} windows x {n_epochs} epochs, "
                  f"{args.n_iters} steps; val sets:",
                  {k: len(v) for k, v in valset.items()})
    else:
        trainset = TokenDataset(
            args.shard_list_file, block_size=args.block_size,
            subset="train", resume_iter=resume_iter,
            batch_size=effective_token_size * grad_accum_steps,
            interleave_shards=args.interleave_shards, seed=args.seed)
        valset = TokenDataset(
            args.val_shard_list_file or args.shard_list_file,
            block_size=args.block_size, subset="val")
        if accelerator.is_main_process:
            print("Tokenizer vocab size:", hrn(tokenizer.vocab_size))
            # Every shard is assumed to hold 2e7 tokens
            print("Num tokens in trainset:",
                  hrn(int(len(trainset.shard_paths) * 2e7)))
            print("Num tokens in valset:",
                  hrn(int(len(valset.shard_paths) * 2e7)))

    # create model and optimizer
    # CLI names differ from config names (e.g. --embed-size -> embedding_size,
    # --n-experts -> experts); a new hyperparameter needs an argparse entry,
    # a keyword here and a field in model/config.py.
    # Engram layers: "auto" = after the first block and after block L/2
    # (with MTP, L counts the trunk blocks only).
    engram_layers = []
    if args.use_engram:
        n_trunk = args.n_layers - (args.n_future_tokens > 1)
        engram_layers = [0, n_trunk // 2 - 1] if args.engram_layers == "auto"\
            else [int(i) for i in args.engram_layers.split(",")]
    model = Model(ModelConfig(
        vocab_size=args.vocab_size,
        block_size=args.block_size,
        embedding_size=args.embed_size,
        sa_head_size=args.attn_head_size,
        ff_hidden_size=args.mlp_hidden_size,
        rope_size=args.rope_size,
        kv_latent_size=args.kv_latent_size,
        num_hidden_layers=args.n_layers,
        num_attention_heads=args.n_heads,
        num_residual_streams=args.n_res_streams,
        experts=args.n_experts,
        active_experts=args.n_active_experts,
        router_loss_coef=args.router_loss_weight,
        non_linearity=args.non_linearity,
        dropout=args.dropout,
        n_future_tokens=args.n_future_tokens,
        mtp_loss_weight=args.mtp_loss_weight,
        mtp_checkpoint=not args.no_mtp_checkpoint,
        block_checkpoint=args.activation_checkpointing,
        draft_vocab_size=args.draft_vocab_size if args.n_future_tokens > 1 else 0,
        mtp_position_frac=args.mtp_position_frac,
        matryoshka_fracs=matryoshka_fracs,
        mtp_nested_only=args.mtp_nested_only,
        kd_weight=args.matryoshka_kd_weight,
        kd_position_frac=args.matryoshka_kd_position_frac,
        rope_fp32_positions=not args.legacy_rope_positions,
        rope_theta=args.rope_theta,
        qk_norm=not args.no_qk_norm,
        engram_layers=engram_layers,
        engram_tables=args.engram_tables,
        engram_dim=args.engram_dim,
        engram_frac=args.engram_frac,
        engram_table_size=args.engram_table_size,
        engram_gate=args.engram_gate,
        engram_hash=args.engram_hash,
    ))
    if model.config.draft_vocab_size > 0:
        # Draft vocab of the extra MTP heads = most frequent training tokens.
        # Heads 2..n then unembed only these rows of lm_head and ignore other
        # targets, which cuts the cost of their vocab projections; head 1
        # (the normal next-token head) always uses the full vocab. The ids
        # are stored in model buffers, so checkpoints are self-contained.
        counts = np.load(args.draft_vocab_file)
        if len(counts) != args.vocab_size:
            raise ValueError(f"{args.draft_vocab_file} has {len(counts)} "
                             f"counts, expected vocab size {args.vocab_size}")
        top = np.argsort(-counts, kind="stable")[:args.draft_vocab_size]
        model.set_draft_vocab(torch.from_numpy(top))
        if accelerator.is_main_process:
            print(f"Draft vocab: {hrn(args.draft_vocab_size)} tokens covering "
                  f"{counts[top].sum() / counts.sum():.2%} of counted tokens")
    model.config.eos_token_id = tokenizer.eos_token_id
    model.config.pad_token_id = tokenizer.pad_token_id
    model.generation_config.eos_token_id = tokenizer.eos_token_id
    model.generation_config.pad_token_id = tokenizer.pad_token_id

    # Initialize weights explicitly (Xavier-normal Linears, 1/sqrt(d)
    # embeddings, unit RMSNorm scales), then cast to bf16: weights are kept
    # in bf16 on GPU (the MoE grouped_mm path requires it).
    model.apply(model.weight_init)
    if torch.cuda.is_available():
        model = model.to(dtype=torch.bfloat16)  # pyright: ignore[reportCallIssue]

    if init_from is not None:
        # Continued pretraining: start from an earlier run's weights. Every
        # rank loads the full state dict before FSDP shards it. The
        # optimizer state is loaded by LLMTrainer once training begins.
        state = load_file(os.path.join(init_from, "model.safetensors"))
        # The RoPE frequencies are saved with the weights. With a new
        # --rope-theta (context extension), keep the freshly built ones.
        saved_theta = getattr(ModelConfig.from_pretrained(init_from),
                              "rope_theta", 10000.0)
        if saved_theta != model.config.rope_theta:
            state.pop("rotary_emb.freqs", None)
            if accelerator.is_main_process:
                print(f"RoPE theta {saved_theta:g} -> "
                      f"{model.config.rope_theta:g}: not loading the "
                      "checkpoint's rotary frequencies")
        missing, unexpected = model.load_state_dict(state, strict=False)
        # The tied lm_head.weight may be saved (FSDP) or not (HF).
        missing = [k for k in missing
                   if k not in ("lm_head.weight", "rotary_emb.freqs")]
        if missing or unexpected:
            raise ValueError(f"{init_from} does not match the model built "
                             f"from the CLI flags: missing {missing}, "
                             f"unexpected {unexpected}")
        if accelerator.is_main_process:
            saved = ModelConfig.from_pretrained(init_from).to_dict()
            ignored = {"transformers_version", "architectures", "dtype",
                       "torch_dtype", "_name_or_path"}
            diffs = {k: (saved[k], v) for k, v in model.config.to_dict().items()
                     if k in saved and k not in ignored and saved[k] != v}
            print(f"Initialized weights from {init_from}")
            if diffs:
                print("Config differs from the checkpoint's (saved, now):",
                      diffs)

    if accelerator.is_main_process:
        num_params = sum(p.numel() for p in model.parameters())
        print("Number of parameters in model:", hrn(num_params))
        print("Model parameter dtype:", next(model.parameters()).dtype)

    # # train
    # Standard HF Trainer settings. The optimizer and LR schedule are not
    # HF's: LLMTrainer builds Muon + AdamW groups and its own warmup/cosine
    # schedule (learning_rate/weight_decay below are the AdamW values).
    training_args = TrainingArguments(
        output_dir=args.save_dir,
        torch_compile=True,
        use_cache=False,
        max_steps=args.n_iters,
        ignore_data_skip=True, # TODO: Adapt dataloader accordingly
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        eval_on_start=not args.dont_eval,
        eval_strategy="no" if args.dont_eval else "steps",
        eval_steps=None if args.dont_eval else args.eval_interval,
        gradient_accumulation_steps=grad_accum_steps,
        save_total_limit=0 if args.dont_save else 5,
        save_strategy="no" if args.dont_save else "steps",
        save_steps=-1 if args.dont_save else args.save_interval,
        learning_rate=args.adamw_lr,
        weight_decay=args.adamw_weight_decay,
        # Without these, HF's defaults (beta2 = 0.999) would apply.
        adam_beta1=args.betas[0],
        adam_beta2=args.betas[1],
        adam_epsilon=args.optimizer_epsilon,
        # bf16 autocast, except with FSDP, where weights are already bf16
        bf16=not args.fsdp,
        # ZeRO-2: gradients and optimizer state sharded, weights gathered
        # once per step and kept through backward (FSDP2 shard_grad_op).
        fsdp="shard_grad_op auto_wrap" if args.fsdp else "",
        fsdp_config={"version": 2, "transformer_layer_cls_to_wrap": ["Block"]}
            if args.fsdp else None,
        logging_steps=args.log_interval,
        run_name=args.wandb_run_name,
        project=args.wandb_project,
        max_grad_norm=args.max_grad_norm,
        dataloader_num_workers=1,
        # With --mtp-nested-only, the extra MTP heads are unused on
        # micro-batches that train only the full width, which DDP must be
        # told about.
        ddp_find_unused_parameters=args.mtp_nested_only,
        # wandb if a run name is given, else TensorBoard (or nothing)
        report_to="wandb" if args.wandb_run_name else\
            "none" if args.dont_log else "tensorboard",
    )
    trainer = LLMTrainer(
        model=model,
        args=training_args,
        train_dataset=trainset,
        eval_dataset=valset,
        block_size=args.block_size,
        warmup_iters=args.warmup_iters,
        last_decay_iter=args.last_decay_iter,
        muon_lr=args.muon_lr,
        muon_weight_decay=args.muon_weight_decay,
        matryoshka_full_prob=args.matryoshka_full_prob,
        matryoshka_full_per_step=args.matryoshka_full_per_step,
        matryoshka_all_sizes=args.matryoshka_all_sizes,
        matryoshka_small_prob=args.matryoshka_small_prob,
        muon_lr_range=tuple(args.muon_lr_range_test)
            if args.muon_lr_range_test else None,
        anneal_lr_mult=args.anneal_lr_mult,
        anneal_shape=args.anneal_shape,
        anneal_final_mult=args.anneal_final_mult,
        anneal_warmup_iters=args.anneal_warmup_iters,
        init_optimizer_from=init_from,
        log_step_offset=args.log_step_offset,
    )
    if accelerator.is_main_process:
        print("Starting training...")
    trainer.train(resume_from_checkpoint=ckpt_path)
    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a transformer")
    # Data and reproducibility
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--shard-list-file", type=str, default="data/web_small_10B.json")
    parser.add_argument("--val-shard-list-file", type=str, default=None, help="Manifest whose val shards are used for eval (default: --shard-list-file); e.g. keep the pretraining val set while annealing on a new mix")
    parser.add_argument("--sft-manifest", type=str, default=None, help="SFT: manifest.json of packed chat windows from scripts/build_sft_mix.py; replaces --shard-list-file and sets --n-iters from --n-epochs")
    parser.add_argument("--n-epochs", type=int, default=None, help="With --sft-manifest: passes over the training windows; sets --n-iters (default: run --n-iters steps)")
    parser.add_argument("--interleave-shards", type=int, default=16, help="Mix the windows of this many training shards at a time in a seeded random order, so batches mix data sources (1 = read shards in order)")
    parser.add_argument("--save-dir", type=str, default="outputs")
    # Model shape. vocab_size must match the tokenizer (49216).
    parser.add_argument("--vocab-size", type=int, default=49216)
    parser.add_argument("--block-size", type=int, default=2048)
    parser.add_argument("--n-layers", type=int, default=12)
    # Hyper-connection residual streams (1 = plain residual add)
    parser.add_argument("--n-res-streams", type=int, default=1)
    # Attention heads (MLA), RoPE dims per head, model width, FFN width
    parser.add_argument("--n-heads", type=int, default=12)
    parser.add_argument("--attn-head-size", type=int, default=64)
    parser.add_argument("--rope-size", type=int, default=16)
    parser.add_argument("--rope-theta", type=float, default=10000.0, help="RoPE base frequency; raise it with --block-size to extend the context of an --init-from checkpoint (e.g. 100000 for 2048 -> 8192)")
    parser.add_argument("--no-qk-norm", action="store_true", help="Leave out the per-head query/key RMSNorm (QK-norm), as runs before it was added did")
    parser.add_argument("--legacy-rope-positions", action="store_true", help="Compute RoPE positions in the activations' dtype, as runs before the fp32 fix did (bf16 rounds positions above 256)")
    parser.add_argument("--embed-size", type=int, default=768)
    parser.add_argument("--mlp-hidden-size", type=int, default=3072)
    # Mixture of Experts (--n-experts=1 = dense FFN)
    parser.add_argument("--n-experts", type=int, default=8)
    parser.add_argument("--n-active-experts", type=int, default=2)
    # Width of the MLA latent (what the KV cache stores); FFN activation
    parser.add_argument("--kv-latent-size", type=int, default=128)
    parser.add_argument("--non-linearity", type=str, default="SwiGLU", choices=["GELU", "SwiGLU", "SqReLU"])
    # Optimization and regularization. --grad-accum-steps=-1 derives it from
    # --effective-tokens-target.
    # Muon updates the hidden 2-D/3-D weights, AdamW everything else.
    parser.add_argument("--grad-accum-steps", type=int, default=-1)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--adamw-lr", type=float, default=1e-3)
    parser.add_argument("--adamw-weight-decay", type=float, default=0.1)
    parser.add_argument("--muon-lr", type=float, default=2e-2)
    parser.add_argument("--muon-weight-decay", type=float, default=1e-2)
    parser.add_argument("--muon-lr-range-test", type=float, nargs=2, default=None, metavar=("LO", "HI"), help="LR range test: Muon LR rises exponentially from LO to HI over --n-iters steps; AdamW stays at --adamw-lr (no warmup/decay)")
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    # AdamW betas and epsilon (passed on as TrainingArguments adam_beta1,
    # adam_beta2 and adam_epsilon; Muon has its own momentum)
    parser.add_argument("--betas", type=float, nargs=2, default=(0.9, 0.95), help="AdamW betas")
    parser.add_argument("--optimizer-epsilon", type=float, default=1e-8, help="AdamW epsilon")
    # Weight of the MoE load-balancing loss
    parser.add_argument("--router-loss-weight", type=float, default=0.01)
    # Multi-token prediction
    parser.add_argument("--n-future-tokens", type=int, default=1, help="Multi-token prediction heads (1 = standard next-token LM)")
    parser.add_argument("--mtp-loss-weight", type=float, default=1.0, help="Weight of the mean loss of MTP heads 2..n")
    parser.add_argument("--no-mtp-checkpoint", action="store_true", help="Don't checkpoint MTP heads (faster, but keeps every head's logits in memory)")
    parser.add_argument("--draft-vocab-size", type=int, default=0, help="Extra MTP heads predict only the N most frequent tokens (0 = full vocab)")
    parser.add_argument("--draft-vocab-file", type=str, default="data/token_counts_web_small_10B.npy", help="Token counts from scripts/token_frequencies.py")
    parser.add_argument("--mtp-position-frac", type=float, default=1.0, help="Fraction of positions used for the extra MTP heads' loss")
    # Matryoshka (nested widths sharing one set of weights)
    parser.add_argument("--matryoshka-fracs", type=str, default="1", help="Comma-separated nested widths trained jointly, e.g. 1,0.5,0.25 (1 = no nesting)")
    parser.add_argument("--matryoshka-full-prob", type=float, default=0.5, help="Probability a micro-batch trains the full model (else a smaller size, uniformly)")
    parser.add_argument("--matryoshka-full-per-step", action="store_true", help="Make the first micro-batch of every optimizer step full size (recommended: prevents divergence)")
    parser.add_argument("--matryoshka-all-sizes", action="store_true", help="Train every Matryoshka size on every micro-batch (loss = sum over sizes) instead of sampling one")
    parser.add_argument("--matryoshka-small-prob", type=float, default=1.0, help="With --matryoshka-all-sizes: probability that each smaller size joins a micro-batch (the full size always trains)")
    parser.add_argument("--mtp-nested-only", action="store_true", help="Train the extra MTP heads only at the smaller Matryoshka sizes (the full model trains next-token prediction alone)")
    parser.add_argument("--matryoshka-kd-weight", type=float, default=0.0, help="Weight of the KL term distilling each smaller size (all its MTP heads) toward the full model; 0 = off")
    parser.add_argument("--matryoshka-kd-position-frac", type=float, default=0.25, help="Fraction of positions used for the distillation KL")
    # Engram n-gram memories (model/engram.py)
    parser.add_argument("--use-engram", action="store_true", help="Add hashed 2/3-gram memories to the residual stream")
    parser.add_argument("--engram-layers", type=str, default="auto", help="Comma-separated trunk blocks (0-based) after which to add an engram; -1 = after the embedding; auto = 0 and L/2-1")
    parser.add_argument("--engram-tables", type=int, default=8, help="Hashed tables per n-gram order (max 8)")
    parser.add_argument("--engram-dim", type=int, default=64, help="Width of each table row")
    parser.add_argument("--engram-frac", type=float, default=1 / 3, help="All tables together = this fraction of the FFN/expert parameters (1/3: 25%% engram, 75%% FFN)")
    parser.add_argument("--engram-table-size", type=int, default=0, help="Rows per table (overrides --engram-frac; 0 = from the fraction)")
    parser.add_argument("--engram-gate", type=str, default="rms", choices=["rms", "none"], help="rms: hidden-state gate + zero-init causal conv (stable); none: conv + projection (first version)")
    parser.add_argument("--engram-hash", type=str, default="add", choices=["add", "mul"], help="add: (x+p) XOR ...; mul: (x*p) XOR ... (first version)")
    # Scale: memory savings for larger models
    parser.add_argument("--fsdp", action="store_true", help="ZeRO-2 via FSDP2: shard gradients and optimizer state across GPUs (pure bf16 weights)")
    parser.add_argument("--activation-checkpointing", action="store_true", help="Recompute every transformer block in backward to save activation memory")
    # Batch size per GPU, and tokens per optimizer step (all GPUs)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--effective-tokens-target", type=int, default=2**19)
    # Schedule: optimizer steps, linear warmup, cosine decay to 0.1x LR at
    # --last-decay-iter (default: the last step), then constant
    parser.add_argument("--n-iters", type=int, default=19050)
    parser.add_argument("--warmup-iters", type=int, default=200)
    parser.add_argument("--last-decay-iter", type=int, default=None, help="Step where the cosine reaches 0.1x and the LR stays constant after it (default: --n-iters, so it decays until the end)")
    # Continued pretraining: a new run from an earlier run's checkpoint
    parser.add_argument("--init-from", type=str, default=None, help="Checkpoint dir of an earlier run: start a new run (step 0, fresh schedule and data) from its weights and optimizer state")
    parser.add_argument("--anneal-lr-mult", type=float, default=None, help="Continued-pretraining schedule instead of warmup + cosine: no warmup, the LR multiplier starts at this value (0.1 = where the cosine ends) and follows --anneal-shape")
    parser.add_argument("--anneal-shape", choices=["linear", "1-sqrt", "constant"], default="linear", help="--anneal-lr-mult decays to --anneal-final-mult over --n-iters (linear or 1-sqrt) or stays constant")
    parser.add_argument("--anneal-final-mult", type=float, default=0.0, help="LR multiplier that --anneal-shape linear/1-sqrt reaches at the last step (e.g. 0.001)")
    parser.add_argument("--anneal-warmup-iters", type=int, default=0, help="With --anneal-lr-mult: rise linearly from 0 to it over this many steps first (e.g. for SFT)")
    parser.add_argument("--log-step-offset", type=int, default=0, help="Add this to the step logged to WandB (and `iters`), e.g. the earlier run's last step, so curves line up")
    # Logging / checkpoints / resuming
    parser.add_argument("--log-interval", type=int, default=10)
    parser.add_argument("--eval-interval", type=int, default=500)
    parser.add_argument("--save-interval", type=int, default=5000)
    parser.add_argument("--resume-training", action="store_true")
    parser.add_argument("--resume-iter", type=int, default=0)
    parser.add_argument("--dont-log", action="store_true")
    parser.add_argument("--dont-save", action="store_true")
    parser.add_argument("--dont-eval", action="store_true")
    parser.add_argument("--wandb-run-name", type=str, default=None)
    parser.add_argument("--wandb-project", type=str, default="improved-transformer")
    parser.add_argument("--wandb-entity", type=str, default="statsml-csa-iisc")
    args = parser.parse_args()
    if args.last_decay_iter is None:
        args.last_decay_iter = args.n_iters
    main(args)
