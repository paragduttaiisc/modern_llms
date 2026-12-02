#!/bin/bash
# Continued pretraining of the 100B-token MoE (run_100b.sh) on ~10B tokens
# of high-quality data (data/hq_mix_10B.json, built by scripts/build_hq_mix.py:
# FineWeb-Edu >= 4, FineMath-4+, Cosmopedia v2, OpenCoder annealing corpus,
# Dolmino math, Wikipedia, StackExchange; every shard mixes all sources).
#
# Starts from the 100B run's last checkpoint with its weights and optimizer
# state, so there is no warmup. The LR starts where the 100B run ended (0.1x)
# and decays to 0.001x as 0.001 + 0.099 * (1 - sqrt(progress)) over the mix
# (a WSD-style cooldown: the 100B run's loss had plateaued at the constant
# 0.1x).
# WandB steps continue from 203,400, where the 100B run ended. Eval uses the
# 100B run's validation set, so the two loss curves are comparable. Same model
# flags and tokens per step (491,520) as run_100b.sh; ~24 h on 8x A100-40GB.
#
#   tmux new -s llmhq ./run_hq.sh
#
# Restarts resume this run's own latest checkpoint (--init-from is then
# ignored). When training finishes it writes $SAVE/DONE, then runs 5-shot MMLU
# (letter and cloze) on the final checkpoint on one GPU and logs the
# accuracies to this run's WandB charts at its last step.
source ~/miniconda3/etc/profile.d/conda.sh && conda activate dl
cd "$(dirname "$0")"
export PYTORCH_ALLOC_CONF=expandable_segments:True
INIT=models/MoE-8x2-100B-QKNorm/checkpoint-203400
INIT_STEP=203400
DATA=data/hq_mix_10B.json
NAME=MoE-8x2-100B-QKNorm-HQ10B
SAVE=models/$NAME
mkdir -p "$SAVE" logs
# Manifest of the shards from build_hq_mix.py (rsynced to data/HQ10B/). The
# mix's own val shard is trained on too; eval uses the 100B run's val shards,
# so both runs are measured on the same data.
if [ ! -e "$DATA" ]; then
  python -c "
import glob, json
train = sorted(glob.glob('data/HQ10B/shard_*.npy')) + ['data/HQ10B/val_000000.npy']
assert len(train) >= 400, f'only {len(train)} shards in data/HQ10B'
val = json.load(open('data/llm_mix_100B.json'))['val']
json.dump({'train': train, 'val': val}, open('$DATA', 'w'), indent=1)
print(f'wrote $DATA with {len(train)} train shards, {len(val)} val shards')" || exit 1
fi
# One pass over the mix: 240 windows of 2,049 tokens per step (5 x 6 x 8).
N_ITERS=$(python -c "
import json, numpy as np
paths = json.load(open('$DATA'))['train']
print(sum(np.load(p, mmap_mode='r').shape[0] // 2049 for p in paths) // 240)")
echo "=== $NAME: $N_ITERS steps from $INIT $(date)" >> "logs/$NAME.log"
for attempt in 1 2 3 4 5; do
  echo "=== attempt $attempt $(date)" >> "logs/$NAME.log"
  accelerate launch --num_processes=8 train.py --fsdp \
      --embed-size=1536 --n-layers=24 --n-heads=16 --attn-head-size=96 --rope-size=32 \
      --kv-latent-size=384 --mlp-hidden-size=4096 --n-experts=8 --n-active-experts=2 \
      --batch-size=5 --grad-accum-steps=6 --shard-list-file="$DATA" \
      --val-shard-list-file=data/llm_mix_100B.json \
      --init-from="$INIT" --anneal-lr-mult=0.1 --anneal-shape=1-sqrt --anneal-final-mult=0.001 \
      --log-step-offset=$INIT_STEP --n-iters="$N_ITERS" \
      --eval-interval=2000 --save-interval=1000 --save-dir="$SAVE" \
      --wandb-run-name="$NAME" --resume-training 2>&1 | tee -a "logs/$NAME.log"
  [ "${PIPESTATUS[0]}" -eq 0 ] && { date > "$SAVE/DONE"; break; }
  echo "=== crashed (exit ${PIPESTATUS[0]}), resuming in 60 s $(date)" >> "logs/$NAME.log"
  sleep 60
done

# MMLU on the final checkpoint, logged to this run in WandB (step 203,400 + N).
# The MMLU data was cached on this server beforehand, so HF stays offline.
if [ -e "$SAVE/DONE" ]; then
  LAST=$(ls -d "$SAVE"/checkpoint-* | awk -F- '{print $NF, $0}' | sort -n | tail -1)
  STEP=$((INIT_STEP + ${LAST%% *}))
  echo "=== MMLU on ${LAST#* } (WandB step $STEP) $(date)" >> "logs/$NAME.log"
  HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=0 python scripts/eval_harness.py \
      --save-dir="${LAST#* }" --batch-size=8 --wandb-run-name="$NAME" --wandb-step=$STEP \
      2>&1 | tee -a "logs/$NAME.mmlu.log"
fi
