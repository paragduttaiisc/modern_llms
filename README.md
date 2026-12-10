<div align="center">

# Modern LLMs

**Train a modern billion-parameter LLM from scratch, the way current frontier models are built.**

[nanoGPT](https://github.com/karpathy/nanoGPT), rebuilt on HuggingFace `PreTrainedModel` / `Trainer` / Accelerate and extended with
Multi-head Latent Attention, Mixture of Experts and the Muon optimizer, then taken through SFT, RL, a vision-language model and edge deployment.

[![License: CC0-1.0](https://img.shields.io/badge/License-CC0--1.0-lightgrey.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776ab.svg?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![PyTorch 2.14](https://img.shields.io/badge/PyTorch-2.14-ee4c2c.svg?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Transformers 5.17](https://img.shields.io/badge/🤗%20Transformers-5.17-ffcc4d.svg)](https://huggingface.co/docs/transformers)
[![Accelerate](https://img.shields.io/badge/Accelerate-DDP%20%7C%20FSDP2-orange.svg)](https://huggingface.co/docs/accelerate)

[Features](#-features) •
[Architecture](#-architecture) •
[Getting started](#-getting-started) •
[Training](#-training) •
[Inference](#-inference) •
[Edge deployment](#-serving-and-edge-deployment) •
[Roadmap](#-roadmap)

</div>

<!-- ---

## 📺 Video Lectures

> A companion video lecture series walking through the architecture, training tricks, and code — from first principles to a modern transformer.

| # | Topic | Status |
|---|-------|--------|
| 1 | Project overview & setup | 🔜 Coming soon |
| 2 | Multi-Headed Latent Attention (MLA) | 🔜 Coming soon |
| 3 | Mixture of Experts (MoE) training | 🔜 Coming soon |
| 4 | Dual optimizer (Muon + AdamW) | 🔜 Coming soon |
| 5 | Training at scale with Accelerate | 🔜 Coming soon |

📎 [Link to playlist](https://youtube.com/playlist?list=YOUR_PLAYLIST_ID) — *placeholder* -->

## ✨ Features

| | Feature | What it does |
|---|---|---|
| 🧠 | **Multi-head Latent Attention (MLA)** | K and V share a low-rank latent; the KV cache stores only the latent and one RoPE key per layer, as in DeepSeek-V2/V3 |
| 🔀 | **Mixture of Experts** | Softmax router with top-k experts, load-balancing loss, and all experts of a layer run as one grouped matmul |
| ⚡ | **Muon + AdamW** | Muon for hidden matrices (head-wise for Q/K/V) and expert weights; AdamW for embeddings, norms and routers |
| 🌀 | **RoPE + SwiGLU + RMSNorm** | Rotary embeddings on a dedicated slice of each head, gated SwiGLU (or GELU / squared ReLU) feed-forward, pre-norm blocks |
| 💬 | **Post-training** | Packed SFT (chat, tool calling, code execution, hybrid `<think>` reasoning), GRPO with verifiable rewards, and a vision-language model |
| 🧩 | **Scales to billions** | DDP, or ZeRO-2 via FSDP2 with pure-bf16 weights and fp32 optimizer state, plus optional activation checkpointing |
| 📦 | **vLLM, MLX + NVFP4** | A vLLM plugin with the compressed MLA cache, 4-bit NVFP4 checkpoints and an optional FP8 KV cache: the 2.7B MoE runs on an 8 GB laptop GPU with a 280k-token KV cache; an MLX port runs it on Apple GPUs (6-bit: near lossless at 1.65× bf16 speed) |
| 🔧 | **LoRA** | Low-rank adapters on attention and on every MoE expert, merged into an ordinary checkpoint afterwards; with 5–20% of a task's data the model learns text-to-SQL, medical QA and robot spatial reasoning (EmbSpatial 34 → 67%) |
| 📈 | **Built-in evaluation** | Validation perplexity and HellaSwag accuracy during training; logs to WandB or TensorBoard |

## 🧱 Architecture

### Model overview

```mermaid
flowchart TB
    tok["Token ids"] --> emb["Token embedding<br/>(tied with the LM head)"]
    emb --> trunk["Transformer blocks × L"]
    trunk --> norm["RMSNorm"]
    norm --> lm["LM head → token t+1"]
```

### Transformer block

Pre-norm, with a residual connection around attention and around the feed-forward layer:

```mermaid
flowchart TB
    x(["x"]) --> n1["RMSNorm"]
    n1 --> attn["Multi-head latent attention"]
    attn --> add1(("⊕"))
    x --> add1
    add1 --> n2["RMSNorm"]
    n2 --> ffn["Feed-forward<br/>(SwiGLU MLP, or Mixture of Experts)"]
    ffn --> add2(("⊕"))
    add1 --> add2
    add2 --> y(["to the next block"])
```

<details>
<summary><b>Multi-head latent attention, in detail</b></summary>
<br/>

```mermaid
flowchart LR
    x(["x"]) --> qp["q_proj"]
    qp --> qn["q_nope"]
    qp --> qr["q_rope"]
    qr --> rq["RoPE"]

    x --> kvd["kv_down"]
    kvd --> c["latent c"]
    kvd --> kr["k_rope<br/>(one head, shared)"]
    kr --> rk["RoPE"]

    c --> kup["k_up"] --> kn["k_nope"]
    c --> vup["v_up"] --> v["V"]

    qn --> qkn["QK-norm<br/>RMSNorm per head<br/>Q = [q_nope | q_rope]<br/>K = [k_nope | k_rope]"]
    rq --> qkn
    kn --> qkn
    rk --> qkn
    qkn --> attn["Scaled dot-product attention"]
    v --> attn
    attn --> proj["proj"] --> out(["output"])

    c -. "cached" .-> cache[("KV cache")]
    rk -. "cached" .-> cache
```

- `kv_down` projects each token to a small latent (`--kv-latent-size`) plus one RoPE key (`--rope-size`). Only these two are cached, not the full per-head K and V. K and V are rebuilt from the cache with `k_up` / `v_up` at every step.
- RoPE is applied only to the `rope` slices. The single `k_rope` head is shared by all query heads.
- **QK-norm:** each head's full query and key are RMS-normalized (with a learnable gain) right before attention. This bounds the attention logits. Without it, a GPT-3 Large-sized MoE trained with Muon diverged after ~1300 steps: logits grew to ~2000 and every head attended to a single token. The cache is unaffected, since K is normalized after it is rebuilt from the latent. `--no-qk-norm` turns it off.
- With a cache and several new tokens, attention uses an explicit bottom-right-aligned causal mask.

</details>

<details>
<summary><b>Mixture of Experts, in detail</b></summary>
<br/>

```mermaid
flowchart LR
    x(["token x"]) --> r["Router<br/>softmax over E experts"]
    r --> k["Top-k experts<br/>weights renormalized"]
    x --> g["Tokens grouped by expert<br/>one grouped matmul for all experts"]
    k --> g
    g --> s["Weighted sum of the<br/>k expert outputs"]
    s --> y(["output"])
    r -. "load-balancing loss" .-> aux["E · Σ load × importance"]
```

- Expert weights are stored as stacked 3-D tensors `[E, out, in]` and run with `grouped_mm` (requires bf16).
- The load-balancing loss equals 1 when routing is perfectly balanced. It is averaged over all MoE layers and added with weight `--router-loss-weight`.
- Per-expert load and importance are logged during training.
- `--n-experts=1` selects a plain dense feed-forward layer.

</details>

<details>
<summary><b>Optimizer and schedule</b></summary>
<br/>

One [muonium](https://pypi.org/project/muonium/) `Muon` optimizer with a different algorithm per parameter group, chosen by parameter name:

| Parameters | Algorithm |
|---|---|
| `q_proj`, `k_up`, `v_up` | Muon, orthogonalized per attention head |
| Other hidden 2-D weights (`kv_down`, `proj`, FFN) | Muon |
| MoE expert weights (3-D) | Muon, per expert |
| Embedding / LM head, routers, norms and other 1-D params | AdamW (weight decay only for ≥ 2-D) |

Muon momentum and AdamW moments are kept in fp32. The AdamW parameters also keep an fp32 master copy: with bf16 weights alone, an AdamW step of ~1e-3 on a norm gain of 1.0 is smaller than half a bf16 step and is rounded away, so the gains never trained. All groups share one learning-rate schedule (linear warmup, then cosine decay to 0.1× at the last step) with separate base learning rates (`--muon-lr`, `--adamw-lr`).

</details>

### Repository layout

```text
train.py                    Training entry point (CLI → ModelConfig → Model → LLMTrainer)
infer.py                    Generation, throughput benchmark, chat
model/
├── config.py               ModelConfig (HF PretrainedConfig)
├── model.py                Model (PreTrainedModel + GenerationMixin), packed windows, padded batches
├── layer.py                Block: pre-norm MLA + FFN/MoE with residual connections
├── attention.py            Multi-head latent attention with a latent KV cache
└── feed_forward.py         Dense FFN (SwiGLU / GELU / squared ReLU) and MoE
utils/
├── train_utils.py          LLMTrainer: optimizer groups, LR schedule, eval, logging
├── data_utils.py           Sharded token dataset, packed SFT dataset, HellaSwag dataset
├── chat.py                 Chat format (render with loss mask, parse tool calls) and its Jinja template
├── lora.py                 LoRA adapters as weight parametrizations (attention and MoE experts)
└── misc_utils.py           Helpers
vlm/                        Vision-language model: vision tower, projector, data, trainer
train_vlm.py                VLM training entry point
scripts/
├── token_frequencies.py    Token counts of a data manifest
├── build_hq_mix.py         High-quality annealing mix (download, decontaminate, tokenize, mix)
├── build_long_mix.py       Long-document mix for context extension
├── build_sft_mix.py        SFT mix: convert, decontaminate, render and pack chat data
├── eval_harness.py         lm-evaluation-harness benchmarks (base and chat format)
├── long_context_eval.py    Loss by position and passkey retrieval
├── vlm/                    VLM data building and benchmarks (ours and external models)
├── rl/                     GRPO trainer, vLLM rollout servers, pass@k
├── lora/                   LoRA task prep, training, evaluation
├── rag/                    Retrieval experiments (CrossCodeEval)
└── agent/                  pi coding-agent proxy for the 8k model, agent tasks and harness search
vllm_plugin/
├── modern_vllm/            vLLM model (MLA with latent cache), NVFP4 / INT4 quantization math
├── convert.py              Training checkpoint → vLLM model folder
├── quantize_nvfp4.py       NVFP4 export (W4A16 / W4A4) and the quantization simulation
├── norm_tweak.py           Optional: tune norm gains to recover quantization loss
└── tests/                  vLLM vs. training code, accuracy simulation, benchmarks
mlx_port/
├── modern_mlx.py           MLX model for mlx-lm (MLA latent cache, per-component INT / FP8 / FP4, FP8 cache)
├── convert_mlx.py          Training checkpoint or FP4 export → MLX model folder
├── eval_mlx.py             Quality (ΔNLL / KL / top-1) of quantized folders vs. bf16
├── sweep_mlx.sh            Convert, evaluate and benchmark a list of formats
├── bench_mlx.py            Speed and memory on Apple GPUs
└── tests/                  MLX vs. training code
tokenizer/                  StarCoderBase tokenizer + 64 special tokens (vocab 49,216)
run.sh                      Example SLURM launch script
```

## 🚀 Getting started

**Requirements:** Python 3.12, one or more CUDA GPUs with bf16 support (developed on A100 and H200; small configs run on consumer GPUs). MoE layers need bf16.

```bash
git clone git@github.com:paragduttaiisc/modern_llms.git
cd modern_llms
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

**Data:** training reads `.npy` token shards listed in a JSON manifest, `{"train": [...], "val": [...]}`, with paths relative to the repository root (default `data/web_small_10B.json`). Each shard holds 20M tokens and comes from a single source. Training mixes the windows of 16 shards at a time in a seeded random order (`--interleave-shards`), so every batch mixes the sources even though shards are read in manifest order; `--interleave-shards=1` reads shards one after another. Resuming (`--resume-training`) continues with exactly the next unseen window. HellaSwag evaluation reads `data/Hellaswag/hellaswag_tokenized.npy`.

## 🎯 Training

> [!TIP]
> For a quick smoke test, add `--dont-log --dont-save --dont-eval --n-iters=20 --n-layers=2` and use fewer processes.

Gradient accumulation is set automatically so each optimizer step covers about 2¹⁹ ≈ 0.5M tokens (`--effective-tokens-target`). Pass `--wandb-run-name` to log to WandB; otherwise logs go to TensorBoard.

### Dense and MoE models

```bash
# Dense GPT-2-base-sized model (~110M) with a SwiGLU MLP
accelerate launch --num_processes=8 --mixed_precision=bf16 train.py \
    --n-experts=1 --batch-size=16 --wandb-run-name="<RunName>"

# Mixture of Experts (default: 8 experts, 2 active per token)
accelerate launch --num_processes=8 --mixed_precision=bf16 train.py \
    --batch-size=8 --wandb-run-name="<RunName>"
```

### Larger models with ZeRO-2

`--fsdp` shards gradients and optimizer state across GPUs (FSDP2 `shard_grad_op`, equivalent to ZeRO-2). Each GPU still holds a full copy of the weights during a step.
- **Precision:** weights and gradients stay bf16. Mixed precision is turned off, so Accelerate doesn't upcast them to fp32; the loss and softmaxes still run in fp32.
- **Memory:** `--activation-checkpointing` recomputes each block in the backward pass to save activation memory.

Example: a GPT-3 Large-shaped MoE (24 layers, d_model 1536, 16 heads of 96) with 8 experts, 2 active per token: **2.72B total / 0.85B active parameters**, trained on 100B tokens with a GPT-3-style schedule (0.5M tokens per step, 375M-token warmup), except that the cosine decays to 10% at the last step rather than at 260/300 of training.

```bash
accelerate launch --num_processes=8 train.py --fsdp \
    --embed-size=1536 --n-layers=24 --n-heads=16 --attn-head-size=96 --rope-size=32 \
    --kv-latent-size=384 --mlp-hidden-size=4096 --n-experts=8 --n-active-experts=2 \
    --batch-size=4 --shard-list-file=data/llm_mix_100B.json \
    --n-iters=190735 --warmup-iters=715 \
    --eval-interval=2000 --save-interval=5000 --wandb-run-name="<RunName>"
```

Measured on 8× A100-40GB (FSDP, compile, batch 4 per GPU, 25 steps):

| Experts / active | `--mlp-hidden-size` | Total params | Peak memory | Tokens/s | 100B tokens |
|---|---|---|---|---|---|
| **8 / 2** | **4096** | 2.72B | 31.7 GB | 116.9k | ≈ 9.9 days |
| 12 / 3 | 3072 | 2.95B | 38.1 GB | 103.9k | ≈ 11.1 days |
| 16 / 4 | 2048 | 2.95B | 35.7 GB | 98.8k | ≈ 11.7 days |

Batch 8 per GPU runs out of memory for 8/2 and 12/3 without `--activation-checkpointing`.

### Continued pretraining (annealing)

The last tokens of pretraining have an outsized effect on the final model, so a run can end with a short annealing phase on a smaller, higher-quality mix. `--init-from` starts a **new** run from an earlier run's checkpoint: weights, Muon momenta, AdamW moments and fp32 master weights all carry over. The step count, LR schedule and data position start fresh. Because the optimizer state carries over, no warmup is needed. `--anneal-lr-mult=0.1` replaces warmup + cosine with a schedule that starts at 0.1×, where the cosine ended. It then decays to 0 (or `--anneal-final-mult`) over `--n-iters` (linear, or `--anneal-shape=1-sqrt`) or stays there (`--anneal-shape=constant`).

```bash
accelerate launch --num_processes=8 train.py --fsdp <the same model flags> \
    --init-from=models/<Run>/checkpoint-<last> --anneal-lr-mult=0.1 \
    --shard-list-file=data/hq_mix_10B.json --val-shard-list-file=data/llm_mix_100B.json \
    --n-iters=20345 --save-dir=models/<Run>-Anneal --resume-training \
    --wandb-run-name="<Run>-Anneal"
```

- **Model flags:** they must match the checkpoint. Mismatched weights raise an error, and any other config difference is printed.
- **Restarts:** with `--resume-training`, a restart resumes the new run's own latest checkpoint and ignores `--init-from`.
- **WandB steps:** `--log-step-offset=<earlier run's last step>` adds that offset to the logged step, so the new run's curves continue where the earlier run's end. Checkpoint names and the schedule keep the new run's own step.
- **Validation set:** `--val-shard-list-file` keeps evaluating on the pretraining validation set, so the loss curve stays comparable with the main run.
- **Example:** `run_hq.sh` continues the 100B-token MoE on a 10B-token mix with the LR decaying from 0.1× to 0.001× (`1-sqrt`), then evaluates MMLU on the result.
- **Building the mix:** `scripts/build_hq_mix.py` downloads high-quality sources, decontaminates them against the benchmarks, tokenizes them, and writes 20M-token shards in which every shard mixes all sources.

### Long-context extension

A model pretrained at 2,048 tokens can be extended to a longer context by continuing training from its checkpoint with a larger `--block-size` and a larger RoPE base (`--rope-theta`, "adjusted base frequency"). A larger base slows every rotation, so positions past the trained length look like the distances the model already knows. `--init-from` then loads every weight except the old rotary frequencies, which are rebuilt for the new base.

- **Data:** long-context training needs documents that are actually long. `scripts/build_long_mix.py` collects ~1B tokens of documents of at least 4,096 tokens: books (PG-19), arXiv papers, repository-level Python (a repo's files concatenated in path order) and the longest documents of the HQ mix. Mixing in ~40% ordinary short-document data protects short-context quality.
- **Example:** `run_long.sh` extends the HQ-annealed MoE from 2,048 to 8,192 tokens with `--rope-theta=100000`, on ~1.5B tokens, with the LR decaying from 0.03× to 0.001×.
- **Evaluation:** `scripts/long_context_eval.py` reports the loss in position buckets over held-out long documents (a model that uses its context keeps improving deeper into a document) and passkey retrieval at 1k–8k tokens.

### Supervised fine-tuning (chat, tools, reasoning)

SFT turns the base model into a chat model that can call tools and reason before answering. It is one mixed stage: separate stages for chat, tools and reasoning tend to forget each other.

- **Chat format** (`utils/chat.py`, also installed as the tokenizer's chat template): ChatML with the tokenizer's tool tokens and `<think>` / `</think>`.
  - **Mode flag:** the system turn always ends with `/think` or `/no_think`.
  - **Assistant turns:** each one starts with a `<think>…</think>` block, which is empty in no-think mode (hybrid reasoning, as in Qwen3).
  - **Tool calls:** `<|tool_start|>{"name": …, "arguments": …}<|tool_end|>`, with results in a `tool` turn. Code execution is a tool named `python`.
- **Data** (`scripts/build_sft_mix.py`): about 1B tokens from open SFT sets, converted to one schema and decontaminated against the eval sets.
  - **Chat and instruction following:** SmolTalk, Tulu 3.
  - **Tool calling:** APIGen, Hermes function calling, ToolACE, APIGen-MT.
  - **Code and execution:** Code-Feedback, NuminaMath-TIR as `python` tool calls.
  - **Math:** OpenMathInstruct-2, NuminaMath-CoT; 70% in think mode.
  - **Agent trajectories:** AgentInstruct.
  - **Safety:** CoCoNot, WildGuardMix, WildJailbreak, plus synthetic prompt injections in tool results.
- **Packing:** conversations are packed into 8,192-token windows. Each window stores segment ids, so packed conversations don't attend to each other and their RoPE positions restart at 0. The loss covers only assistant output.
- **Training:** `train.py --sft-manifest=data/SFT/manifest.json --n-epochs=2` with `--init-from` and `--anneal-lr-mult` plus `--anneal-warmup-iters`. Validation loss is reported for each data group (`eval_<group>_loss`). `run_sft.sh` runs an LR sweep (`sweep`) or the full run (`train <mult>`), then the evals.
- **Using the model:** `python infer.py --chat --prompt "…" [--think] [--tools tools.json] [--interactive]`.
- **Evals:** `scripts/eval_harness.py --apply-chat-template [--think]` runs IFEval, GSM8K, HumanEval, MBPP and MMLU in the chat format.

### Command-line arguments

<details>
<summary><b>Model shape</b></summary>

| Argument | Default | Description |
|---|---|---|
| `--n-layers` | 12 | Transformer blocks |
| `--embed-size` | 768 | Model width (d_model) |
| `--n-heads` | 12 | Attention heads |
| `--attn-head-size` | 64 | Per-head dimension |
| `--rope-size` | 16 | RoPE part of each head |
| `--rope-theta` | 10000 | RoPE base frequency; raise it with `--block-size` to extend an `--init-from` checkpoint's context |
| `--no-qk-norm` | off | Leave out the per-head query/key RMSNorm (as runs before it was added) |
| `--legacy-rope-positions` | off | Compute RoPE positions in the activations' dtype, as runs before the fp32 fix did (in bf16 this rounds positions above 256) |
| `--kv-latent-size` | 128 | MLA latent size |
| `--mlp-hidden-size` | 3072 | FFN width (SwiGLU uses 2/3 of it, rounded up to a multiple of 256) |
| `--non-linearity` | SwiGLU | `SwiGLU`, `GELU` or `SqReLU` |
| `--block-size` | 2048 | Context length |
| `--vocab-size` | 49216 | Must match the tokenizer |
| `--dropout` | 0.1 | Dropout rate |

</details>

<details>
<summary><b>Mixture of Experts</b></summary>

| Argument | Default | Description |
|---|---|---|
| `--n-experts` | 8 | Experts per layer (**1 = dense FFN**) |
| `--n-active-experts` | 2 | Experts per token (top-k) |
| `--router-loss-weight` | 0.01 | Weight of the load-balancing loss |

</details>

<details>
<summary><b>Optimization, scale and logging</b></summary>

| Argument | Default | Description |
|---|---|---|
| `--batch-size` | 16 | Sequences per GPU per micro-batch |
| `--effective-tokens-target` | 2¹⁹ | Tokens per optimizer step (sets gradient accumulation) |
| `--n-iters` | 19050 | Optimizer steps (≈ 10B tokens) |
| `--warmup-iters` / `--last-decay-iter` | 200 / `--n-iters` | End of warmup / end of cosine decay (the LR stays at 0.1× after it) |
| `--init-from` | — | Start a new run from this checkpoint's weights and optimizer state |
| `--anneal-lr-mult` / `--anneal-shape` | — / linear | No warmup; the LR multiplier starts at this value and decays to `--anneal-final-mult` (linear, 1-sqrt) or stays (constant) |
| `--anneal-final-mult` | 0 | LR multiplier the decay reaches at the last step |
| `--anneal-warmup-iters` | 0 | With `--anneal-lr-mult`: rise linearly to it over this many steps first (SFT) |
| `--log-step-offset` | 0 | Added to the step logged to WandB |
| `--muon-lr` / `--adamw-lr` | 0.02 / 1e-3 | Base learning rates |
| `--muon-weight-decay` / `--adamw-weight-decay` | 0.01 / 0.1 | Weight decay |
| `--betas` / `--optimizer-epsilon` | 0.9 0.95 / 1e-8 | AdamW betas and epsilon |
| `--max-grad-norm` | 1.0 | Gradient clipping |
| `--fsdp` | off | ZeRO-2 via FSDP2 (pure-bf16 weights and gradients) |
| `--activation-checkpointing` | off | Recompute each block in backward |
| `--shard-list-file` | `data/web_small_10B.json` | Data manifest |
| `--val-shard-list-file` | `--shard-list-file` | Manifest whose val shards are used for eval |
| `--interleave-shards` | 16 | Mix the windows of this many shards at a time (1 = read shards in order) |
| `--sft-manifest` / `--n-epochs` | — / — | SFT: packed chat windows from `scripts/build_sft_mix.py`; `--n-epochs` sets `--n-iters` |
| `--eval-interval` / `--save-interval` | 500 / 5000 | Steps between evals / checkpoints |
| `--resume-training` | off | Resume from the latest checkpoint in `--save-dir` |
| `--wandb-run-name` | — | Log to WandB under this name |
| `--dont-log` / `--dont-save` / `--dont-eval` | off | Disable logging / checkpoints / evaluation |

</details>

## 🔍 Inference

```bash
# Sample with a KV cache (reports throughput)
python infer.py --save-dir=outputs/checkpoint-xxx --prompt "Hello" --use-cache \
    --max-new-tokens=256 --temperature=0.9 --num-return-sequences=3

# SFT checkpoints: chat (--think for reasoning mode, --tools=tools.json to offer tools,
# --interactive for a multi-turn session where you type in tool results)
python infer.py --save-dir=models/<SFTRun>/checkpoint-xxx --chat --prompt "What is 17 * 23?" --think
```

For fast serving, use the vLLM plugin below.

## 📦 Serving and edge deployment

`vllm_plugin/` registers the model with [vLLM](https://github.com/vllm-project/vllm) (PagedAttention, continuous batching), keeping MLA's compressed KV cache. It also quantizes the model to NVFP4, so the 2.7B-parameter MoE runs on an 8 GB laptop GPU with room for more than a hundred thousand tokens of context.

```bash
pip install -e vllm_plugin

# bf16 model folder for vLLM
python vllm_plugin/convert.py models/<Run>/checkpoint-xxx models/my_llm_vllm

# NVFP4: weights only (W4A16), or weights + activations (W4A4, the default; needs Blackwell)
python vllm_plugin/quantize_nvfp4.py models/<Run>/checkpoint-xxx models/my_llm_nvfp4a16 \
    --calib data/SFT/train_000 --a16

vllm serve models/my_llm_nvfp4a16 --enable-auto-tool-choice --tool-call-parser modern
```

**OpenAI-compatible chat and tools:** the plugin registers a `modern` tool-call parser (`modern_vllm/tool_parser.py`), so `tools=[...]` requests return OpenAI `tool_calls`, streamed or not, and parallel calls come back as separate calls. Any OpenAI client works: agents, chat UIs. `convert.py` also lists `<|im_end|>` as an end-of-sequence token, so chat turns stop where they should. Serve in no-think mode, without a reasoning parser: vLLM's built-in ones either break the tool parsing or misread our no-think prompt, which already ends with `</think>`.

On the RTX 5060 laptop (8 GB), the GRPO model in NVFP4 W4A16 with the FP8 cache, at 8k context and up to 16 requests, has room for 312k cache tokens. It decodes 288 tokens/s for one request and about 1,660 tokens/s in total across 16.

### Coding agent (pi) — experimental

`scripts/agent/pi_proxy.py` sits between the [pi](https://github.com/badlogic/pi-mono) coding agent and the vLLM server, and rewrites every request for an 8k model trained on short prompts and flat tool schemas:
- **Prompt and tools:** a short system prompt and flat tool schemas instead of pi's.
- **Context:** the file tree, the current content of the relevant files, and keyword hits, re-read from disk every turn. Old steps become one-line notes.
- **Working memory:** a `.pi/MEMORY.md` the model keeps itself.
- **Repairs and forcing:** malformed calls are repaired, and `edit` snippets are matched against the file. A tool call is forced (by prefilling the tool tag) while the task clearly isn't done.

`scripts/agent/pi_bench.py` runs small tasks checked by running code. With the proxy, the model reliably fixes a bug in a named file. It is not yet a dependable agent: 3 of 12 runs pass. It edits the wrong file, quotes non-existent text, and claims success. Its tool-calling data was mostly single API calls, not multi-step coding. A typical agent step sends ~5.8k prompt tokens and generates ~100, in 0.7 s median.

**Harness optimization.** Everything the proxy does is set in `scripts/agent/harness.json`, and a workspace can override any of it with `<cwd>/.pi/harness.json`. That way several harness variants can be scored at the same time through one proxy.
- **Tasks:** `agent_tasks.py` builds 64 auto-checked tasks from five small Python packages in `scripts/agent/task_repos/`:
  - injected bugs (AST mutations that make the package's pytest suite fail);
  - renames across files;
  - small features checked by hidden tests.
  
  The original tests are restored before checking, so editing the tests doesn't help. Three packages (38 tasks) are for tuning; `bank` and `scheduler` (26 tasks) are held out.
- **Runner:** `agent_eval.py` runs pi on them in parallel.
- **Search:** `harness_search.py` searches over configs. One proposer changes one knob at a time; the other asks Claude (`claude -p`) for a new config, given the score history and transcripts of failed tasks.
- **Optional context helpers:**
  - *auto_tests:* the proxy runs the test suite before every model turn and shows the failure, together with the source of the package functions the failing test calls (found through the import graph).
  - *retrieval:* BM25 and/or import-graph code from `scripts/rag/code_graph.py`.

The starting point is near zero: 0–1 of 38 tasks. The model makes no-op edits, edits the wrong file, or copies the buggy line back unchanged. That happens even when the failing function is in its context, which it is for 43 of 44 bug tasks with auto_tests.

The numbers below are for the instruction-tuned 2.72B-total / 0.85B-active MoE (24 layers, 16 heads of dimension 96, 8 experts with 2 active), the language model of the VLM's stage 2 checkpoint.

### KV cache: MLA vs. standard attention

The KV cache stores one 384-dim latent and one 32-dim RoPE key per layer and token, instead of every head's key and value. The vLLM plugin adds 16 values per token holding each head's key scale, which makes QK-norm work with the absorbed attention.

| Attention (same 24 × 16 × 96 shape) | KV cache per token | One 8k-token context |
|---|---|---|
| Standard multi-head attention, bf16 | 144 KiB | 1.13 GiB |
| Grouped-query attention, 4 KV heads, bf16 | 36 KiB | 288 MiB |
| **MLA (this model), bf16** | **21 KiB** | **168 MiB** |
| **MLA (this model), FP8 latent** | **12.3 KiB** | **98 MiB** |

The bf16 cache is 6.9× smaller than standard attention's, and 1.7× smaller than 4-KV-head GQA's. The optional FP8 cache (below) shrinks it another 1.7×, to 1/12 of standard attention.

### NVFP4: model size and context on an 8 GB GPU

NVFP4 stores each weight in 4 bits (FP4 E2M1) with an FP8 scale per 16 weights and one fp32 scale per matrix. It quantizes the attention projections and every expert, which is about 96% of the parameters. The embedding, routers, norms and MLA up-projections stay bf16. The weights shrink from 5.07 GiB to 1.6 GiB (3.2× smaller), and the freed memory goes to the KV cache.

**FP8 KV cache** (`--fp8-kv` on `convert.py` / `quantize_nvfp4.py`): the 384-dim latent is stored in FP8 E4M3 with one fp32 scale per 128 values; the RoPE key and the key scales stay bf16. That is 524 bytes per token and layer instead of 896. In simulation it is essentially lossless (ΔNLL < .001, top-1 agreement with the bf16 cache 99.1%), and with NVFP4 W4A16 weights it moves ΔNLL from .0104 to .0105. A Triton decode kernel reads the FP8 tiles directly, at the speed of the bf16 kernel. GPUs without FP8 conversion in Triton (Ampere, e.g. A100) quantize the rows in PyTorch and decode FP8 bytes with an exact bit trick, so the same checkpoint works there with the same results.

Measured with vLLM 0.34 on an RTX 5060 Laptop GPU (8 GB, Blackwell sm_120) at 97% memory utilization:

| | bf16 | NVFP4 W4A16 | W4A16 + FP8 KV | NVFP4 W4A4 | W4A4 + FP8 KV |
|---|---|---|---|---|---|
| Weights | 5.07 GiB | **1.6 GiB** | **1.6 GiB** | **1.6 GiB** | **1.6 GiB** |
| KV cache capacity | 18,688 tokens ¹ | 163,840 tokens | **280,128 tokens** | 145,088 tokens | 248,128 tokens |
| Full 8k contexts held at once | 2 | 20 | **34** | 17 | 30 |
| Decode, 1 request | 158 tok/s | **291 tok/s** | 285 tok/s | 241 tok/s | 234 tok/s |
| Decode, 8 requests | 435 tok/s | **1,165 tok/s** | 1,111 tok/s | 958 tok/s | 957 tok/s |
| Decode, 32 requests | 487 tok/s ¹ | **3,113 tok/s** | 3,097 tok/s | 2,993 tok/s | 3,088 tok/s |
| Decode, 128 requests | 490 tok/s ¹ | 4,320 tok/s | 4,284 tok/s | 5,570 tok/s | **5,627 tok/s** |
| Prefill 256 / 1k / 4k tokens | 34 / 88 / 352 ms | 28 / 81 / 343 ms | 28 / 81 / 344 ms | **19 / 37 / 177 ms** | 20 / 36 / 176 ms |

¹ bf16 weights only start with at most 8 concurrent sequences, so larger batches queue. (With the FP8 cache, bf16 weights do start at 128 sequences: 11,968 tokens, 1,843 tok/s at 128 requests. vLLM reserves more activation memory for 128 sequences, so that capacity isn't comparable with the 8-sequence one.)

- **W4A16** keeps activations in bf16 and is the more accurate choice. At batch size 1, decoding is limited by reading weights, so it is 1.8× faster than bf16.
- **W4A4** also quantizes activations, so the matrix multiplies run on Blackwell's FP4 tensor cores. That halves prefill time and gives the most throughput under heavy batching.
- **The FP8 KV cache** holds 1.71× more tokens at the same speed.

**Why this suits edge deployment:** on the 8 GB GPU, the bf16 weights leave 383 MiB for the cache. A standard-attention model of the same shape could keep only about 2,700 tokens there, not even one 8k conversation. With MLA, NVFP4 weights and the FP8 cache, the same GPU holds 280,128 tokens: 34 full 8k conversations at once, or one context of over 250k tokens.

| KV room on the 8 GB GPU | Standard MHA | GQA (4 KV heads) | **MLA** | **MLA, FP8 cache** |
|---|---|---|---|---|
| bf16 weights (383 MiB left) | ~2.7k tokens | ~10.9k tokens | **18.7k tokens** | |
| NVFP4 W4A16 weights (3.28 GiB left) | ~23.9k tokens | ~95.6k tokens | **163.8k tokens** | **280.1k tokens** |

The model is trained for 8k tokens, so longer single contexts need a further long-context extension; the memory for them is already there. The MHA and GQA columns are computed from per-token cache sizes at the same memory budget.

### Accuracy: NVFP4 vs. INT4

The quality cost is measured in simulation (`vllm_plugin/tests/sim_accuracy.py`). It reports the increase in next-token loss (ΔNLL, nats) on held-out SFT conversations relative to bf16, and the share of positions where the top-1 token matches bf16. The simulation matches the vLLM kernels to within bf16 noise (`tests/compare_nvfp4.py`).

INT4 with groups of 128 is what GPTQ / AWQ checkpoints use on GPUs without FP4 support. The INT4 numbers here use plain rounding without GPTQ's error compensation.

| ΔNLL vs. bf16 | chat | code | tools | math | agent | safety | mean | top-1 agrees |
|---|---|---|---|---|---|---|---|---|
| **NVFP4 W4A16** | **.013** | **.010** | **.009** | **.008** | **.010** | **.014** | **.011** | **96.3%** |
| NVFP4 W4A4 | .026 | .021 | .017 | .016 | .019 | .028 | .021 | 94.9% |
| INT4 g128, asymmetric + MSE clipping | .037 | .028 | .024 | .021 | .020 | .039 | .028 | 94.5% |
| INT4 g128, asymmetric | .042 | .030 | .024 | .023 | .020 | .042 | .030 | |
| INT4 g128, symmetric + MSE clipping | .045 | .037 | .034 | .029 | .031 | .053 | .038 | |
| INT4 g128, symmetric | .055 | .041 | .037 | .033 | .031 | .063 | .043 | 93.6% |
| MXFP4 (MLX), exponents by squared error | .036 | .026 | .023 | .020 | .020 | .036 | .027 | 94.4% |
| MXFP4 (MLX), `mx.quantize` | .038 | .026 | .024 | .021 | .021 | .038 | .028 | 94.3% |

- **NVFP4 weight-only costs about 1% in perplexity**, 2.6× less than the best INT4 variant. Each block of 16 weights gets its own FP8 scale, against one scale per 128 weights for INT4.
- **Even NVFP4 W4A4, which also quantizes activations, beats every INT4 weight-only variant.**
- **Block scales chosen by squared error** (the default; `--no-mse` turns it off) cut NVFP4's loss by a further 7–40% at no runtime cost.
- **MXFP4**, the other FP4 format MLX supports, shares one power-of-two scale among 32 weights. It loses 2.5× more than NVFP4, about as much as the best INT4 variant.

On GPUs without FP4 support (Ampere, e.g. A100), vLLM runs the same NVFP4 W4A16 checkpoint through its Marlin kernels, at about bf16 speed. One checkpoint therefore serves both laptop and datacenter GPUs.

### Apple Silicon (MLX)

`mlx_port/` runs the same model on Apple GPUs with [MLX](https://github.com/ml-explore/mlx) through `mlx-lm`, keeping the MLA latent cache (21 KiB per token). Attention, experts and the embedding can each get their own format: bf16, MLX's affine integer formats (2–8 bits, scale and bias per group), MXFP8, MXFP4 or NVFP4. NVFP4 and NVFP4 W4A4 folders reuse the vLLM export's codes and scales unchanged, and `--fp8-kv` stores the latent cache in FP8 (MXFP8: E4M3 with a power-of-two scale per 32 values; as lossless as the vLLM tile format in simulation).

```bash
pip install mlx mlx-lm

# recommended: 6-bit everywhere (near lossless), or 8-bit attention + 4-bit experts (smallest, fastest)
python mlx_port/convert_mlx.py models/<Run>/checkpoint-xxx models/my_llm_mlx_int6 \
    --attn affine:6:64 --experts affine:6:64 --embed affine:6:64
python mlx_port/convert_mlx.py models/<Run>/checkpoint-xxx models/my_llm_mlx_a8i4 \
    --attn affine:8:64 --experts affine:4:32 --embed affine:8:64

mlx_lm.generate --model models/my_llm_mlx_int6 --trust-remote-code --prompt "Hello"
```

Against the training model, MLX's log-probs differ by 0.02–0.06 on average (top-1 agreement 97–100%), the same bf16-level noise as vLLM (`mlx_port/tests/compare_mlx.py`).

**Which format on a Mac?** `mlx_port/sweep_mlx.sh` converts a list of recipes and measures each one in MLX: quality with `eval_mlx.py` (ΔNLL, KL and top-1 vs. bf16 on 32 held-out SFT conversations per group, the same draw as the GPU simulation), speed with `bench_mlx.py`. Apple M2 (8-core GPU, 16 GB), MLX 0.32; decode speeds are medians of three interleaved runs:

| Weights (attention / experts) | Size | Decode, 1 / 4 seq. | Prefill 1k | ΔNLL | KL | Top-1 |
|---|---|---|---|---|---|---|
| bf16 | 5.07 GiB | 39 / 59 tok/s | **1.3 s** | | | |
| INT8 | 2.71 GiB | 58 / 78 | 1.8 s | **.0001** | .001 | 99.1% |
| **INT6** (6-bit embedding) | **2.09 GiB** | **65 / 78** | 2.0 s | **.0010** | .003 | 98.1% |
| INT5 ¹ | 1.80 GiB | 62 / 75 | 2.2 s | .0034 | .007 | 97.4% |
| **INT8 / INT4 g32** | **1.70 GiB** | **69 / 91** | 2.0 s | **.0085** | .011 | 96.8% |
| INT8 / NVFP4 ¹ | 1.55 GiB | 68 / 84 | 1.9 s | .0078 | .010 | 96.9% |
| INT4 g32 | 1.65 GiB | 72 / 91 | 2.0 s | .0145 | .018 | 95.9% |
| NVFP4 W4A16 | 1.49 GiB | 63 / 80 | 2.0 s | .0147 | .018 | 95.9% |
| INT4 g128 | 1.42 GiB | 66 / 87 | 2.4 s | .0303 | .035 | 94.3% |
| MXFP4 ¹ | 1.42 GiB | 70 / 86 | 2.0 s | .0272 | .034 | 94.4% |
| MXFP8 ¹ | 2.63 GiB | 54 / 61 | 2.4 s | .0030 | .005 | 97.6% |
| INT3 ¹ | 1.19 GiB | 73 / 91 | 1.8 s | .1378 | .141 | 88.5% |

INT here is round-to-nearest affine quantization (`mx.quantize`, group 64 unless noted); the embedding is 8-bit in every quantized row except INT6. ¹ Single run (sweep), so its speed is less certain.

- **INT6 keeps almost everything** (ΔNLL .001, 15× less loss than NVFP4) at 1.65× bf16's decode speed, in 2.1 GiB. It is the default to use on a Mac with room for it.
- **8-bit attention with INT4 g32 experts** is the fastest format that stays accurate: 1.75× bf16, 1.7 GiB, and 40% less loss than NVFP4. Attention is about 6% of the weights but almost half of INT4's error. NVFP4 experts with 8-bit attention do about as well (smaller, slightly more accurate, a little slower).
- **NVFP4 is not the best 4-bit format in MLX.** On NVIDIA GPUs it has hardware support and beats INT4 g128 (above); on the M2 every 4-bit format is dequantized in software, so INT4 with group 32 matches its accuracy and decodes faster. INT4 g32 spends 5 bits per weight on codes plus scale and bias, NVFP4 4.5.
- **Decode isn't bandwidth-bound yet:** going from 8 to 4 bits gains only ~20%, because at one sequence the 2.7B MoE spends much of each step on per-layer overhead, not on reading weights.
- **Prefill is about 1.6× slower quantized than in bf16.** Apple GPUs before the M5 have no low-precision matrix units, so quantized weights are unpacked to 16 bits inside every matrix multiply. For long prompts on a Mac with enough memory, bf16 prefills fastest.
- The M5's Neural Accelerators speed up 16-bit and INT8 matrix multiplies; macOS 27 adds FP4 types (including MXFP4) to Metal, but whether any shipping chip runs them in hardware hasn't been shown.
- MLX also runs NVFP4 W4A4 exports (activations quantized with `mx.qqmm`), with the same accuracy as on the GPU.

## 🔧 LoRA adaptation

A foundation model should pick up a new task from a small amount of data. To test that, the 2.7B MoE (0.85B active parameters), after SFT and RL, was fine-tuned with LoRA on four tasks it was never trained on. Each run used only 5%, 10% or 20% of the task's training set.

```bash
python scripts/lora/prepare_tasks.py                      # chat-format train/test files per task
scripts/lora/run_lora.sh spider 0,1                       # 5 / 10 / 20 % runs + evals on two GPUs
python scripts/lora/eval_tasks.py --model <vLLM folder> --task spider --output spider.json
```

**How it works (`utils/lora.py`):**
- **Adapters on the weights themselves.** The adapters are added as weight parametrizations, `W → W + (α/r)·B·A`. Nothing in the model code changes, and they cover the 3-D MoE expert weights (one adapter per expert) as well as attention.
- **Merged for evaluation.** After training, the adapters are folded back into the weights. The result is an ordinary checkpoint, so vLLM, lm-eval and the VLM benchmarks run on it unchanged.
- **Setup:** rank 16, α = 32, on every attention matrix and every expert. That is 39.8M trainable parameters, 1.5% of the model. AdamW at 2e-4, 3 epochs, 16 conversations per step, packed windows, loss on the answer only, 2 A100s per task.

**The tasks:**
- **Spider:** text to SQL. The prompt holds the database schema; scored by running the SQL and comparing results, on the 1,034 dev questions.
- **MedMCQA:** medical entrance-exam questions with 4 options, scored on the 4,183 validation questions.
- **APIBench (Gorilla):** pick the right HuggingFace, TorchHub or TF Hub model for a request, scored on 1,785 questions.
- **EmbSpatial:** spatial relations in indoor robot scenes, 4 options. It trains on EmbSpatial-SFT (MP3D scenes only) and is tested on EmbSpatial-Bench (MP3D, ScanNet and AI2-THOR), so 2 of the 3 test scene types are never seen in training. This task uses the VLM.

**Accuracy (%) with 0–20% of the training data:**

| Task | Base (0%) | 5% | 10% | 20% | Qwen3, zero-shot |
|---|---|---|---|---|---|
| Spider (execution) | 21.3 | 27.7 | 33.8 | **41.2** | 38.7 (0.6B) |
| MedMCQA | 29.4 | 34.3 | 35.5 | **38.8** | 31.0 (0.6B) |
| APIBench | 0.1 | 24.3 | 27.7 | **29.4** | 0.2 (0.6B) |
| EmbSpatial | 33.9 | 48.8 | 50.0 | **67.3** | 68.9 (VL-2B) |

Training examples and time per 20% run:

| Task | Examples (20%) | Time |
|---|---|---|
| Spider | 1,400 | 4 min |
| MedMCQA | 36,564 | 117 min |
| APIBench | 2,992 | 9 min |
| EmbSpatial | 5,095 | 17 min |

**What the numbers show:**
- **Every task improves with as little as 5% of the data**, and the gains keep growing with more.
- **Spider and MedMCQA overtake Qwen3-0.6B**, a dense model pretrained on about 36T tokens (over 300× our ~110B). The larger Qwen3-1.7B does better still on Spider, at 58.7 zero-shot.
- **EmbSpatial goes from 34 to 67%**, level with Qwen3-VL-2B. The gain is the same on the scene types never seen in training (ScanNet 67.5, AI2-THOR 65.9) as on the trained one (MP3D 68.6), so the model learned the spatial skill, not the scenes.
- **APIBench needs memory, not skill.** The answer has to name an exact model ID.
  - TF Hub has 58 distinct APIs, each with many training examples; LoRA learns them (68% at 20%).
  - HuggingFace has 844 and TorchHub 94. At 20% most appear once or not at all in training: accuracy is 8% / 2% on APIs seen in training, and about 0% on unseen ones.
  - A larger LoRA can't fix a catalogue the model has never read; retrieving the API documentation at question time can, which is Gorilla's own fix and the next step (RAG).

**Comparison models and scoring:**
- **Qwen3-0.6B** (dense) is smaller than both our total and our active parameter count. The smallest Qwen3 vision model is 2B.
- **Each model uses its own chat template, with thinking off,** and is scored the same way.
- **Letter answers:** when a model reasons before giving its letter, the final letter counts, for our base model and Qwen alike.
- **APIBench prompts name the hub** ("Use an API from Hugging Face."), because Gorilla trains one model per hub.

### Our VLM vs. Qwen3-VL-2B

The general vision benchmarks put the low-data results in context. Below is our VLM after grounding RL, next to Qwen3-VL-2B (dense, 2B), both scored by `scripts/vlm/eval_vlm.py`'s scorers. `scripts/vlm/eval_external_vlm.py` runs the suite on any Hugging Face VLM:
- **Native formats for Qwen.** Boxes and points are requested in Qwen's JSON format; its coordinates use the same 0–1000 grid as ours, so they are converted before scoring.
- **Room to reason.** Qwen often reasons before answering multiple-choice questions, so it gets up to 1,024 tokens there and is scored on its final letter.
- **Image resolution:** each model sees images at its own native resolution.

| Benchmark | Ours | Qwen3-VL-2B |
|---|---|---|
| MMMU (val) | 30.4 | 43.0 |
| MMBench (en dev) | 62.6 | 84.2 |
| ScienceQA (img) | 70.5 | 88.9 |
| CV-Bench | 55.5 | 79.7 |
| TextVQA | 49.4 | 80.8 |
| ChartQA | 49.2 | 80.1 |
| DocVQA (ANLS) | 28.3 | 91.1 |
| OCRBench | 47.9 | 76.2 |
| POPE (F1) | 85.3 | 89.0 |
| RefCOCO val / testA / testB | 38.7 / 41.5 / 34.3 | 88.6 / 90.8 / 84.0 |
| Where2Place | 24.1 | 47.0 |
| ERQA | 31.8 | 36.2 |
| RoboSpatial-Home | 44.8 | 54.9 |
| EmbSpatial-Bench (no LoRA) | 33.8 | 68.9 |
| Robo2VLM (test) | **75.7** | 54.3 |
| RoboRefIt testA / testB | 30.8 / 22.3 | 77.4 / 79.5 |

**What this comparison shows:**
- **Qwen3-VL-2B is far ahead on general vision.** That's the expected cost of scale: it is a 2B dense model trained on far more image-text data, while our vision side sees each image as one 384×384 crop and 144 tokens. That limit hurts most on documents and small text (DocVQA, OCRBench) and on fine localization (RefCOCO, RoboRefIt).
- **Robo2VLM is the exception.** It is a held-out split of one of our training sources, and the only row where we lead.
- **Low-data fine-tuning closes the gap on a new skill:** on EmbSpatial, 5k examples and 17 minutes of LoRA bring the model from 33.8 to 67.3, level with Qwen3-VL-2B.
- The internal held-out sets that score our own answer format (RoboVQA, ShareRobot planning, ERQA-val, robot tool calls) are left out of this table.

## 🔎 Code retrieval (CrossCodeEval)

[CrossCodeEval](https://github.com/amazon-science/cceval) completes one line of a repository file, where the line needs a definition from another file. The paper's protocol (`scripts/rag/cceval.py`): raw completion, 512 tokens of cross-file context ahead of 1,486 tokens of the file, greedy, first line scored by exact match and edit similarity.

**Import-graph retriever (`scripts/rag/code_graph.py`, Python):**
- **Parses the repo.** Every file's definitions and imports are parsed with `ast`. Each import in the file being written is resolved to the file that defines it: absolute and relative imports, `src/` layouts, re-exports through `__init__.py`, and star imports.
- **Finds what the code near the cursor uses.** That includes imported names, module attributes, and variables bound to imported classes (`x = Cls(...)`, `x: Cls`, `self.x = ...`), whose attribute uses count for the class.
- **Turns each used definition into a compact unit.** A class becomes a skeleton: fields, `__init__` assignments, method signatures, and base classes from the repo. A function becomes its source, or its signature if long.
- **Orders units by how recently the code used them,** most recent first, so truncating to 512 tokens keeps the most relevant.
- **`graph_bm25`** fills half the budget with graph units and the rest with BM25 chunks (the paper's 10-line windows, queried with the last 10 lines).

The benchmark doesn't ship the repos: `scripts/rag/fetch_cceval_repos.py` clones them at the benchmark commits. 445 of 471 Python repos are still on GitHub, so the table scores every setting on those repos' 2,417 tasks (`scripts/rag/cceval_compare.py`). Cells are exact match / edit similarity:

| Model | None | BM25 (paper) | BM25 (ours) | Graph | Graph + BM25 | Oracle BM25 |
|---|---|---|---|---|---|---|
| Ours, long-context base | 1.8 / 52.3 | 5.8 / 56.9 | 7.2 / 58.4 | 8.4 / 56.0 | **9.9** / 57.7 | 9.2 / 59.9 |
| Ours, after GRPO | 2.0 / 51.6 | 5.6 / 55.7 | 7.0 / 57.1 | 8.2 / 55.7 | 8.9 / 57.2 | 8.4 / 59.0 |
| Qwen3-0.6B | 1.2 / 45.7 | 3.4 / 48.7 | 4.3 / 49.3 | 5.3 / 48.6 | 5.9 / 49.6 | 5.5 / 51.0 |
| Qwen3-1.7B | 1.6 / 45.7 | 4.3 / 47.1 | 5.4 / 48.3 | 7.8 / 49.6 | **9.3** / 50.5 | 6.3 / 49.4 |

- **The import graph beats the paper's oracle on exact match.** The oracle retrieves with the answer line in its query; the graph doesn't see the answer. Graph + BM25 is best for every model: 1.7× the paper's BM25 for our model, 2.2× for Qwen3-1.7B.
- **The graph gets more lines exactly right, BM25 gets closer on the rest** (edit similarity). A skeleton gives exact names (`generator.sequence_actual`). Raw chunks show how those names are used nearby.
- **Our BM25 re-implementation beats the paper's own BM25 contexts (7.2 vs 5.8).** The cause isn't pinned down; the two differ in tokenization and in how chunks are packed. The snapshots do match the benchmark: all 2,417 target files start with the benchmark's prefix.

## 📊 Evaluation and logging

At every eval interval, the trainer reports:

- **Validation loss and perplexity** (one per data group for SFT).
- **HellaSwag accuracy**: the correct ending must have the lowest per-token loss of the 4 candidates.

**Benchmarks after training:** `scripts/eval_harness.py` runs [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) on a checkpoint (`pip install lm-eval`). The default tasks are 5-shot MMLU in two formats: the standard multiple-choice one, where the model picks a letter, and the cloze one, which scores the text of each answer. Small models usually score near chance on the first and show real differences on the second. It needs only forward passes, so the 2.7B MoE fits on an 8 GB GPU (about 45 min there). `--wandb-run-name` / `--wandb-step` also log the accuracies to a run's WandB charts.

```bash
python scripts/eval_harness.py --save-dir=models/<Run>/checkpoint-<step>
# SFT checkpoints, in the chat format (code tasks run model-written code)
HF_ALLOW_CODE_EVAL=1 python scripts/eval_harness.py --save-dir=... --apply-chat-template \
    --tasks=ifeval,gsm8k_cot_zeroshot,humaneval_instruct --num-fewshot=0 --confirm-run-unsafe-code
```

`--gpus=0,1,…` shards every task over several GPUs (each takes every N-th example) and merges the per-example scores with lm-eval's own aggregation, which gives exactly the single-run numbers. Batched generation handles left padding (per-row RoPE positions and a padding mask in the cached attention), and in chat runs each row stops at its own `<|im_end|>`. Greedy outputs of the bf16 MoE still depend slightly on batch composition: IFEval moves by about ±1 point between batch 1 and batch 16.

`--log-results a.json b.json …` logs saved results (of this script or `scripts/long_context_eval.py`) to a WandB run in one row, for evals that ran in parallel.

Training logs the total loss and its parts (`lm_loss`, `router_loss`), perplexity, tokens/sec, learning rate per optimizer, and per-expert load and importance.

## 🧭 Roadmap

<details open>
<summary><b>✅ Done</b></summary>
<br/>

- [x] Character-level bigram model → GPT-2 architecture (nanoGPT)
- [x] HuggingFace model classes (`PreTrainedModel` + `GenerationMixin`) with beam search and repetition penalty
- [x] Accelerate + HuggingFace `Trainer`: multi-GPU DDP, bf16, gradient accumulation
- [x] WandB and TensorBoard logging
- [x] Flash attention (`F.scaled_dot_product_attention`)
- [x] StarCoderBase tokenizer with custom special tokens
- [x] 100B-token dataset (FineWeb-Edu, RedPajama-GitHub, Cosmopedia, OpenWebMath) in sharded `IterableDataset` form
- [x] Muon (hidden matrices) + AdamW (everything else) in one optimizer
- [x] Warmup → cosine decay learning-rate schedule
- [x] Weight initialization, RoPE, KV cache, RMSNorm
- [x] SwiGLU and squared-ReLU feed-forward layers
- [x] HellaSwag evaluation
- [x] Multi-head latent attention (MLA) with DeepSeek-style decoupled RoPE
- [x] Mixture of Experts with top-k routing and load-balancing loss (`--n-experts=1` for dense)
- [x] ZeRO-2 (FSDP2) with pure-bf16 weights, fp32 optimizer state and activation checkpointing
- [x] QK-norm in MLA (stabilizes attention logits at scale)
- [x] Continued pretraining (annealing) on a high-quality mix
- [x] Long-context extension to 8k (RoPE base frequency + long-document mix)
- [x] Packed sequences with per-conversation attention masks (FlexAttention) and RoPE positions
- [x] **Supervised fine-tuning (SFT)**: chat, tool calling, code execution and hybrid `<think>` reasoning in one mixed stage, on packed conversations.
- [x] Benchmarks through lm-eval (MMLU, IFEval, GSM8K, HumanEval, MBPP) and BFCL, sharded over GPUs
- [x] **vLLM serving**: a vLLM plugin with PagedAttention, continuous batching and the MLA latent KV cache (QK-norm folded into the absorbed attention)
- [x] **NVFP4 quantization**: weight-only (W4A16) and weights + activations (W4A4) checkpoints for vLLM on Blackwell GPUs (W4A16 also on Ampere via Marlin), with an accuracy simulation and an INT4 comparison
- [x] **FP8 KV cache** for vLLM: 1.7× more context in the same memory at the same speed
- [x] **MLX port** for Apple GPUs through mlx-lm: per-component INT/FP8/FP4 weights, FP8 cache, measured format sweep
- [x] **GRPO with verifiable rewards**: FSDP2 trainer with vLLM rollout servers, for math and code (text) and for grounding and pointing (VLM)
- [x] **LoRA**: adapters on attention and MoE experts, low-data adaptation to new tasks, compared with Qwen3
- [x] **Code retrieval from the import graph**: cross-file context for code completion, above the paper's oracle retriever on CrossCodeEval (Python)
- [x] **OpenAI-compatible serving with tool calls** on an 8 GB laptop GPU (NVFP4), used by the pi coding agent and Open WebUI

</details>

<details open>
<summary><b>🚧 Planned</b></summary>
<br/>

- [ ] **Harness optimization for the coding agent**: a config-driven proxy, 50–100 auto-checked agent tasks with a held-out split, graph + BM25 retrieval in the agent's context, and a loop in which a stronger model proposes harness changes scored on the tasks.
- [ ] **Coding-agent training**: SFT on multi-step coding-agent trajectories in our tool format, then GRPO on the executable tasks.
- [ ] **RAG for APIs**: API documentation retrieval (APIBench).

</details>

<details open>
<summary><b>🧪 Tried, not in the final model (on the <code>dev</code> branch)</b></summary>
<br/>

These were implemented and trained at GPT-2-small scale (124M, 10B tokens). At that scale they cost more training time than they gained, so the final 2.7B MoE doesn't use them. They live on the [`dev`](../../tree/dev) branch, which keeps everything on `main` plus these features, so they can be revisited at a larger scale.

- **Multi-token prediction** ([Gloeckle et al., 2024](https://arxiv.org/abs/2404.19737)): extra heads predict tokens t+2 … t+n and act as a free draft model for self-speculative decoding (1.6× the speed of greedy decoding, both with CUDA graphs). Training cost 1.66× a plain run (1.21× with a 16k draft vocabulary on half the positions).
- **Matryoshka nesting**: one model that contains smaller models (prefix slices of every weight), extractable as standalone checkpoints, with a distilled nested draft model. Training was unstable at Muon LR 0.02 unless every optimizer step contained a full-size micro-batch. A narrower draft also barely saved time: at this size decoding latency follows depth (kernel count), not width.
- **Hyper-connections (mHC)**: several residual streams mixed by a doubly stochastic (Sinkhorn–Knopp) matrix.
- **Engram memories**: hashed 2- and 3-gram embedding tables (8 per order, each with its own large primes), looked up from the token ids and added to the residual stream. The first version (at the embeddings and after layer 6, mixed by a convolution and a projection, no gate) made the gradient norm climb from 0.2 to about 4 over the first 2,000 steps, while a plain run stayed near 0.4, and its loss was still 0.75 higher at step 2,000. It ended at eval loss 2.94 and HellaSwag 26.9% after 10B tokens. The `dev` branch keeps that version (`--engram-gate=none`) and adds a gated one as the default: after layers 1 and 6, a hidden-state RMSNorm gate and a zero-initialized causal convolution (as in DeepSeek's Engram), with tables about a quarter of FFN + table parameters. The gated version is not yet trained.
- **CUDA-graph decoding**: a static latent cache with captured, `torch.compile`-fused decoding steps (390 → 651 tok/s greedy on an A100 for the 124M model). MoE layers can't be captured where `grouped_mm` syncs with the CPU (A100, RTX 30xx), and vLLM serves the final model instead.

</details>

<!-- ---

## 📚 Paper References

Techniques used in this project, with links to the original papers:

| Technique | Paper |
|-----------|-------|
| **Multi-Headed Latent Attention (MLA)** | [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437) |
| **Mixture of Experts (MoE)** | [Mixtral of Experts](https://arxiv.org/abs/2401.04088) |
| **Muon Optimizer** | [Muon: Momentum Orthogonalized NeuralOptimizer](https://arxiv.org/abs/2411.02884) |
| **Flash Attention** | [FlashAttention: Fast and Memory-Efficient Exact Attention](https://arxiv.org/abs/2205.14135) |
| **Rotary Positional Embeddings (RoPE)** | [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864) |
| **Gated Linear Units (GLU)** | [Language Models are Few-Shot Learners (GPT-3)](https://arxiv.org/abs/2005.14165) |
| **SwiGLU Activation** | [GLU Variants Improve Transformer](https://arxiv.org/abs/2105.09118) |
| **RMSNorm** | [Root Mean Layer Normalization](https://arxiv.org/abs/1910.07467) |
| **nanoGPT** | [nanoGPT — The simplest best tutorial/training codebase for training LLMs](https://github.com/karpathy/nanoGPT) |

--- -->

## 📝 License

Released under [CC0-1.0](LICENSE) (public domain dedication).

<div align="center">
<sub>Built for learning, inspired by <a href="https://github.com/karpathy/nanoGPT">nanoGPT</a>.</sub>
</div>
