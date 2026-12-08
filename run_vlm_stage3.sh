#!/bin/bash
# VLM stage 3 (code, agentic and robotics SFT): everything trains, from
# stage 2's final checkpoint. Text windows (72%) come from the stage 3 text
# build (data/SFT3: code, agentic tool use / SWE / ReAct, and replay of the
# text SFT mix); VLM windows (28%) mix the new robotics sources (Robo2VLM,
# RoboRefIt, ERQA-style QA, robot tool calls) with stage 2's embodied
# sources and some general vision replay. Training samples whose image
# matches a benchmark or held-out image are skipped
# (data/VLM/stage3_blocklist.json). ZeRO-2 via FSDP2, pure bf16.
#
#   ./run_vlm_stage3.sh smoke [flags]          # 30 steps: memory, tokens/s, no save
#   ./run_vlm_stage3.sh train N_ITERS [flags]  # the full stage 3 (5000 steps = 1.31B tokens)
#
# Extra flags override COMMON (argparse keeps the last value). SMOKE_NAME
# sets the smoke log's suffix, to compare several settings; SMOKE_EVAL=1
# evaluates at the start and at step 15 (32 windows per text val group).
#
# NAME and SFT3 override the run name and the text windows' directory.
#
# Runs from a separate copy of the vlm branch (not the main checkout), with
# data -> the shared data directory. Sources missing from data/VLM are left
# out (listed at start), so check the printed mix before a full run.
source ~/miniconda3/etc/profile.d/conda.sh && conda activate dl
cd "$(dirname "$0")"
export PYTORCH_ALLOC_CONF=expandable_segments:True
MODE=${1:?usage: run_vlm_stage3.sh smoke | train N_ITERS}
LLM=$HOME/Codes/modern_llms/models/MoE-8x2-100B-QKNorm-SFT/checkpoint-6371  # config only
INIT=models/VLM-Stage2/checkpoint-10000  # all weights
NAME=${NAME:-VLM-Stage3}
SFT3=${SFT3:-data/SFT3}  # text windows (v2 = rebalanced tool data: data/SFT3_v2)
mkdir -p logs models

# source:weight. Weights are per sample (the loader picks a source, then a
# sample): each source's target tokens over 5000 steps divided by its tokens
# per sample, in thousands. VLM windows (28% of 1.31B, ~370M tokens):
# robotics ~270M (Robo2VLM 40M, RoboRefIt 10M, ERQA-style 4M, robot tool
# calls 60M, then stage 2's RoboVQA 60M, ShareRobot 48M, RoboPoint 30M,
# PixMo 20M, SAT 15M) and general vision replay ~100M (OneVision 50M, ...).
MIX="robo2vlm:133 roborefit:45 erqa:9 robot_tools:71
     cosmos_robovqa:56 sharerobot_planning:72 sharerobot_afftraj:14 robopoint:84
     pixmo_points:26 sat:66
     onevision:173 m4_instruct:30 llava_cot:25 llava_video:12 vg:10 refcoco:12 synthdog:19"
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
# Held-out robotics sets (loss only here; task accuracy: scripts/vlm/eval_vlm.py)
for src in robo2vlm_test roborefit_testA erqa_val robot_tools_val; do
  [ -d "data/VLM/val/$src" ] && VAL+="${VAL:+,}$src=data/VLM/val/$src/*.tar"
done
[ -e data/VLM/STAGE3_DONE ] || { echo "stage 3 data not finished (data/VLM/STAGE3_DONE)"; exit 1; }

# --stage=2 = everything trains; --init-vlm loads all of stage 2's weights
COMMON=(--stage=2 --llm=$LLM --init-vlm=$INIT --train-sources="$TRAIN"
        --val-sources="$VAL" --text-manifest=$SFT3/manifest.json --text-frac=0.72
        --text-val-groups=code,agent,tools,chat --text-val-windows=64
        --exclude-samples=data/VLM/stage3_blocklist.json
        # LLM block checkpointing is needed (OOM at the logits in backward
        # without it). Measured, 262k tokens/step either way (torch peak
        # reserved per GPU, step time): 1 window x accum 4: 23.4 GB, 7.1 s;
        # 2 x 2: 29.1 GB, 6.4 s; 1 x 4 with 12 of 24 blocks checkpointed:
        # 31.0 GB, 6.3 s; 2 x 2 with 18: 35.7 GB, 10.5 s (allocator pressure);
        # 4 x 1: 34.4 GB, 6.0 s (used).
        --fsdp --compile --activation-checkpointing
        --batch-size=4 --grad-accum-steps=1 --max-images=40
        # Half of stage 2's peak LRs (it ended annealed at 0.001x)
        --muon-lr=1e-3 --adamw-lr=5e-5 --encoder-lr=1e-5
        --lr-shape=1-sqrt --final-lr-mult=0.001 --num-workers=6)

if [ "$MODE" = smoke ]; then
  accelerate launch --num_processes=8 train_vlm.py "${COMMON[@]}" \
      --n-iters=30 --warmup-iters=5 --dont-save --log-interval=5 \
      $([ -n "$SMOKE_EVAL" ] && echo --eval-interval=15 --text-val-windows=32 || echo --dont-eval) \
      --save-dir=models/$NAME-smoke "${@:2}" 2>&1 | tee "logs/$NAME-smoke${SMOKE_NAME:+-$SMOKE_NAME}.log"
  exit "${PIPESTATUS[0]}"
fi

[ "$MODE" = train ] || exit 1
ITERS=${2:?usage: run_vlm_stage3.sh train N_ITERS}
save=models/$NAME
mkdir -p "$save"
for attempt in 1 2 3; do
  echo "=== $NAME attempt $attempt $(date)" >> "logs/$NAME.log"
  accelerate launch --num_processes=8 train_vlm.py "${COMMON[@]}" \
      --n-iters="$ITERS" --warmup-iters=100 --eval-interval=1000 --save-interval=1000 \
      --save-dir="$save" --wandb-run-name="$NAME" --resume-training "${@:3}" \
      2>&1 | grep --line-buffered -v -E "UNEXPECTED|^text_model|^logit_|^Key |^---|Loading weights" \
      >> "logs/$NAME.log"
  [ "${PIPESTATUS[0]}" -eq 0 ] && { date > "$save/DONE"; exit 0; }
  echo "=== crashed (exit ${PIPESTATUS[0]}), resuming in 60 s $(date)" >> "logs/$NAME.log"
  sleep 60
done
exit 1
