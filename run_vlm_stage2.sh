#!/bin/bash
# VLM stage 2 (multimodal SFT): everything trains (LLM, projector, both
# encoders), from the SFT LLM + stage 1's projector, on the converted VLM
# sources plus text SFT replay windows. ZeRO-2 via FSDP2, pure bf16.
#
#   ./run_vlm_stage2.sh smoke          # 30 steps: memory, tokens/s, no save
#   ./run_vlm_stage2.sh train N_ITERS  # the full stage 2
#
# Runs from a separate copy of the vlm branch (not the main checkout), with
# data -> the shared data directory. Sources missing from data/VLM are left
# out (listed at start), so check the printed mix before a full run.
source ~/miniconda3/etc/profile.d/conda.sh && conda activate dl
cd "$(dirname "$0")"
export PYTORCH_ALLOC_CONF=expandable_segments:True
MODE=${1:?usage: run_vlm_stage2.sh smoke | train N_ITERS}
LLM=$HOME/Codes/modern_llms/models/MoE-8x2-100B-QKNorm-SFT/checkpoint-6371
INIT=models/VLM-Stage1/checkpoint-3700
NAME=VLM-Stage2
mkdir -p logs models

# source:weight. Weights are per sample (the loader picks a source, then a
# sample); about each source's sample count (in thousands) so all are seen
# about once per epoch, then scaled: embodied/pointing up, captions down
# (LLaVA-Video: 96k samples, 1.6 epochs). One epoch of OneVision is ~9.9k
# steps (simulated packing, 85% window fill, 15% text windows).
MIX="onevision:2500 m4_instruct:500 llava_video:150 llava_cot:100
     cosmos_robovqa:185 sharerobot_planning:150 sharerobot_afftraj:40 robopoint:300
     pixmo_points:135 refcoco:28 vg:108 sat:172 synthdog:60 recap558k:150"
TRAIN="" ; VAL=""
for kv in $MIX; do
  src=${kv%%:*}; w=${kv##*:}
  if [ -e "data/VLM/$src/stats.json" ]; then
    TRAIN+="${TRAIN:+,}data/VLM/$src/*.tar:$w"
    [ -d "data/VLM/val/$src" ] && VAL+="${VAL:+,}$src=data/VLM/val/$src/*.tar"
  else
    echo "missing source (left out): $src"
  fi
done
echo "train: $TRAIN"
echo "val:   $VAL"
[ -n "$TRAIN" ] || exit 1
[ -e data/SFT/DONE ] || { echo "data/SFT missing"; exit 1; }

COMMON=(--stage=2 --llm=$LLM --init-vlm=$INIT --train-sources="$TRAIN"
        --val-sources="$VAL" --text-manifest=data/SFT/manifest.json --text-frac=0.15
        --text-val-groups=chat,code,math,tools --text-val-windows=64
        # The text SFT fit at 8k without block checkpointing, but the trained
        # encoders add a few GB per GPU (OOM at the logits in backward)
        --fsdp --compile --activation-checkpointing
        --batch-size=1 --grad-accum-steps=4 --max-images=40
        --muon-lr=2e-3 --adamw-lr=1e-4 --encoder-lr=2e-5
        --lr-shape=1-sqrt --final-lr-mult=0.001 --num-workers=6)

if [ "$MODE" = smoke ]; then
  accelerate launch --num_processes=8 train_vlm.py "${COMMON[@]}" \
      --n-iters=30 --warmup-iters=5 --dont-save --dont-eval --log-interval=5 \
      --save-dir=models/$NAME-smoke 2>&1 | tee logs/$NAME-smoke.log
  exit "${PIPESTATUS[0]}"
fi

[ "$MODE" = train ] || exit 1
ITERS=${2:?usage: run_vlm_stage2.sh train N_ITERS}
save=models/$NAME
mkdir -p "$save"
for attempt in 1 2 3; do
  echo "=== $NAME attempt $attempt $(date)" >> "logs/$NAME.log"
  accelerate launch --num_processes=8 train_vlm.py "${COMMON[@]}" \
      --n-iters="$ITERS" --warmup-iters=100 --eval-interval=1000 --save-interval=1000 \
      --save-dir="$save" --wandb-run-name="$NAME" --resume-training \
      2>&1 | grep --line-buffered -v -E "UNEXPECTED|^text_model|^logit_|^Key |^---|Loading weights" \
      >> "logs/$NAME.log"
  [ "${PIPESTATUS[0]}" -eq 0 ] && { date > "$save/DONE"; exit 0; }
  echo "=== crashed (exit ${PIPESTATUS[0]}), resuming in 60 s $(date)" >> "logs/$NAME.log"
  sleep 60
done
exit 1
