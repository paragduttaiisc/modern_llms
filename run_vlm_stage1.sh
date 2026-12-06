#!/bin/bash
# VLM stage 1 (alignment): train the projector on ReCap-558K captions with the
# SFT LLM and both vision encoders frozen.
#
#   ./run_vlm_stage1.sh sweep        # short runs at several projector Muon LRs
#   ./run_vlm_stage1.sh train 0.02   # the full stage 1 at one LR
#   ./run_vlm_stage1.sh all          # sweep, then train at the best LR
#
# Runs from a separate copy of the vlm branch (not the main checkout), with
# data -> the shared data directory.
source ~/miniconda3/etc/profile.d/conda.sh && conda activate dl
cd "$(dirname "$0")"
export PYTORCH_ALLOC_CONF=expandable_segments:True
MODE=${1:?usage: run_vlm_stage1.sh sweep | train MUON_LR | all}
LLM=$HOME/Codes/modern_llms/models/MoE-8x2-100B-QKNorm-SFT/checkpoint-6371
TRAIN="data/VLM/recap558k/*.tar"
VAL="data/VLM/val/recap558k/*.tar"
NAME=VLM-Stage1
mkdir -p logs models
[ -e data/VLM/recap558k/stats.json ] || { echo "data/VLM/recap558k is not synced"; exit 1; }

run() {  # run NAME MUON_LR N_ITERS [extra flags]
  local run=$1 lr=$2 iters=$3; shift 3
  local save=models/$run
  mkdir -p "$save"
  for attempt in 1 2 3; do
    echo "=== $run attempt $attempt $(date)" >> "logs/$run.log"
    accelerate launch --num_processes=8 --mixed_precision=bf16 train_vlm.py \
        --stage=1 --llm=$LLM --train-sources="$TRAIN" --val-sources="$VAL" \
        --muon-lr="$lr" --adamw-lr=1e-3 --n-iters="$iters" --compile \
        --save-dir="$save" --wandb-run-name="$run" --resume-training "$@" \
        2>&1 | grep --line-buffered -v -E "UNEXPECTED|^text_model|^logit_|^Key |^---|Loading weights" \
        >> "logs/$run.log"
    [ "${PIPESTATUS[0]}" -eq 0 ] && { date > "$save/DONE"; return 0; }
    echo "=== crashed (exit ${PIPESTATUS[0]}), resuming in 60 s $(date)" >> "logs/$run.log"
    sleep 60
  done
  return 1
}

if [ "$MODE" = sweep ]; then
  # ~10% of an epoch each, compared on held-out caption loss at the end
  for lr in 0.005 0.02 0.05; do
    [ -e models/$NAME-sweep$lr/DONE ] || run "$NAME-sweep$lr" "$lr" 350 \
        --eval-interval=175 --save-interval=350 || exit 1
  done
elif [ "$MODE" = all ]; then
  # Sweep, then the full stage 1 at the LR with the lowest final eval loss
  "$0" sweep || exit 1
  best=$(for lr in 0.005 0.02 0.05; do
    l=$(grep -ao "'eval_loss': '[0-9.]*'" logs/$NAME-sweep$lr.log | tail -1 | grep -o "[0-9.]*'$" | tr -d "'")
    echo "$l $lr"; done | sort -n | head -1 | cut -d" " -f2)
  echo "sweep: best muon lr $best" | tee -a logs/$NAME.log
  "$0" train "$best"
elif [ "$MODE" = train ]; then
  # One epoch of ReCap-558K: ~558k samples / ~150 per step (8 windows of ~19)
  run "$NAME" "${2:?muon lr}" 3700 --eval-interval=500 --save-interval=500
fi
