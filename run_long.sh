#!/bin/bash
# Long-context extension (2,048 -> 8,192 tokens) of the HQ-annealed MoE
# (run_hq.sh), the first stage before chat/agent SFT and the VLM.
#
# Starts from the HQ run's last checkpoint (weights and optimizer state) and
# raises the RoPE base from 10,000 to 100,000 (ABF; the checkpoint's rotary
# frequencies are replaced, everything else loads). Data: ~60% documents of
# >= 4,096 tokens (data/LongMix8k, built by scripts/build_long_mix.py: books,
# arXiv, repo-level Python, long web/wiki/math) and ~40% ordinary HQ10B
# windows, which protect short-context quality. One pass, ~1.55B tokens at
# 524,288 tokens per step (8 GPUs x 1 x 8,192 x 8 micro-batches).
#
# The LR starts at 0.03x (a small re-warm: the model has to adapt to the new
# rotation speeds) and decays as 1-sqrt to 0.001x at the last step. WandB
# steps continue from 223,652, where the HQ run ended.
#
#   tmux new -s llmlong ./run_long.sh
#
# Restarts resume this run's own latest checkpoint. When training finishes it
# writes $SAVE/DONE, then runs the long-context eval (loss by position,
# passkey) and 5-shot MMLU on the final checkpoint, one after the other (two
# WandB sessions resuming the same run close together can overwrite each
# other's row), and logs both to this run in WandB.
source ~/miniconda3/etc/profile.d/conda.sh && conda activate dl
cd "$(dirname "$0")"
export PYTORCH_ALLOC_CONF=expandable_segments:True
INIT=models/MoE-8x2-100B-QKNorm-HQ10B/checkpoint-20252
INIT_STEP=223652
LONG=data/LongMix8k
DATA=data/long_mix_8k.json
NAME=MoE-8x2-100B-QKNorm-Long8k
SAVE=models/$NAME
mkdir -p "$SAVE" logs
# Manifest: all long-document train shards, plus HQ10B shards for a 60/40
# token split (a seeded sample). Eval loss uses the 100B run's val shards
# like the earlier runs; the long-context eval uses $LONG/val_000000.npy.
if [ ! -e "$DATA" ]; then
  python -c "
import glob, json, random
long = sorted(glob.glob('$LONG/shard_*.npy'))
assert len(long) >= 30, f'only {len(long)} shards in $LONG'
hq = sorted(glob.glob('data/HQ10B/shard_*.npy'))
short = sorted(random.Random(0).sample(hq, round(len(long) * 40 / 60)))
val = json.load(open('data/llm_mix_100B.json'))['val']
json.dump({'train': long + short, 'val': val}, open('$DATA', 'w'), indent=1)
print(f'wrote $DATA: {len(long)} long + {len(short)} HQ10B shards')" || exit 1
fi
# Baseline: the long-context eval of the starting checkpoint (trained at
# 2,048), logged to the HQ run at its last step, for before/after charts.
if [ ! -e "$INIT/long_context_eval.json" ]; then
  echo "=== baseline long-context eval of $INIT $(date)" >> "logs/$NAME.log"
  CUDA_VISIBLE_DEVICES=0 python scripts/long_context_eval.py --save-dir="$INIT" \
      --docs=$LONG/val_000000.npy --wandb-run-name=MoE-8x2-100B-QKNorm-HQ10B \
      --wandb-step=$INIT_STEP > "logs/$NAME.baseline.log" 2>&1
fi
# One pass: 64 windows of 8,193 tokens per step.
N_ITERS=$(python -c "
import json, numpy as np
paths = json.load(open('$DATA'))['train']
print(sum(np.load(p, mmap_mode='r').shape[0] // 8193 for p in paths) // 64)")
echo "=== $NAME: $N_ITERS steps from $INIT $(date)" >> "logs/$NAME.log"
for attempt in 1 2 3 4 5; do
  echo "=== attempt $attempt $(date)" >> "logs/$NAME.log"
  accelerate launch --num_processes=8 train.py --fsdp \
      --embed-size=1536 --n-layers=24 --n-heads=16 --attn-head-size=96 --rope-size=32 \
      --kv-latent-size=384 --mlp-hidden-size=4096 --n-experts=8 --n-active-experts=2 \
      --block-size=8192 --rope-theta=100000 \
      --batch-size=1 --grad-accum-steps=8 --shard-list-file="$DATA" \
      --val-shard-list-file=data/llm_mix_100B.json \
      --init-from="$INIT" --anneal-lr-mult=0.03 --anneal-shape=1-sqrt \
      --anneal-final-mult=0.001 --log-step-offset=$INIT_STEP --n-iters="$N_ITERS" \
      --eval-interval=500 --save-interval=500 --save-dir="$SAVE" \
      --wandb-run-name="$NAME" --resume-training 2>&1 | tee -a "logs/$NAME.log"
  [ "${PIPESTATUS[0]}" -eq 0 ] && { date > "$SAVE/DONE"; break; }
  echo "=== crashed (exit ${PIPESTATUS[0]}), resuming in 60 s $(date)" >> "logs/$NAME.log"
  sleep 60
done

# Evals on the final checkpoint, logged to this run in WandB (step 223,652 + N).
# The MMLU data was cached on this server beforehand, so HF stays offline.
if [ -e "$SAVE/DONE" ]; then
  LAST=$(ls -d "$SAVE"/checkpoint-* | awk -F- '{print $NF, $0}' | sort -n | tail -1)
  STEP=$((INIT_STEP + ${LAST%% *}))
  CKPT=${LAST#* }
  echo "=== evals on $CKPT (WandB step $STEP) $(date)" >> "logs/$NAME.log"
  HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=0 python scripts/long_context_eval.py \
      --save-dir="$CKPT" --docs=$LONG/val_000000.npy \
      --wandb-run-name="$NAME" --wandb-step=$STEP > "logs/$NAME.longeval.log" 2>&1
  HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=0 python scripts/eval_harness.py \
      --save-dir="$CKPT" --batch-size=8 --wandb-run-name="$NAME" --wandb-step=$STEP \
      > "logs/$NAME.mmlu.log" 2>&1
fi
