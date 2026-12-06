#!/bin/bash
# SFT of the 8k long-context MoE (run_long.sh): one mixed stage of chat,
# tool calling, code execution, short <think> reasoning, agent trajectories
# and safety data (scripts/build_sft_mix.py -> data/SFT/), in the chat format
# of utils/chat.py. Packed conversations are isolated (segment ids); the
# loss covers assistant output only.
#
#   ./run_sft.sh sweep           # 300-step runs at peak LR 0.03x and 0.1x
#   ./run_sft.sh train 0.1       # the full run (2 epochs) at the chosen LR
#
# Both start from the Long8k run's last checkpoint (weights and optimizer
# state). The LR warms up over 100 steps (30 for the sweep) to the given
# multiple of the base LRs, then decays as 1-sqrt to 0.001x at the last step.
# WandB steps continue from 226,588, where the Long8k run ended.
#
# Before training, every eval task runs on 2 examples, which checks the eval
# pipeline and caches its datasets. After the full run: chat evals of the
# final checkpoint (IFEval, GSM8K with and without thinking, HumanEval, MBPP,
# MMLU, long context) and base-format evals of the starting checkpoint for
# comparison, each task sharded over the 8 GPUs, logged in
# one WandB session per run.
source ~/miniconda3/etc/profile.d/conda.sh && conda activate dl
cd "$(dirname "$0")"
export PYTORCH_ALLOC_CONF=expandable_segments:True
export HF_ALLOW_CODE_EVAL=1
MODE=${1:?usage: run_sft.sh sweep | train LR_MULT}
INIT=models/MoE-8x2-100B-QKNorm-Long8k/checkpoint-2936
INIT_STEP=226588
DATA=data/SFT/manifest.json
NAME=MoE-8x2-100B-QKNorm-SFT
mkdir -p logs
[ -e data/SFT/DONE ] || { echo "data/SFT is not complete"; exit 1; }

MODEL_FLAGS="--fsdp --embed-size=1536 --n-layers=24 --n-heads=16 \
  --attn-head-size=96 --rope-size=32 --kv-latent-size=384 \
  --mlp-hidden-size=4096 --n-experts=8 --n-active-experts=2 \
  --block-size=8192 --rope-theta=100000 --dropout=0"
# Each task is also sharded over the GPUs (--gpus)
EV="python scripts/eval_harness.py --batch-size=16"
ALL_GPUS=0,1,2,3,4,5,6,7
CHAT_TASKS="ifeval,gsm8k_cot_zeroshot,humaneval_instruct,mbpp_instruct"

# train RUN_NAME LR_MULT WARMUP [extra train.py flags]
train() {
  local run=$1 mult=$2 warm=$3; shift 3
  local save=models/$run
  mkdir -p "$save"
  for attempt in 1 2 3 4 5; do
    echo "=== $run attempt $attempt $(date)" >> "logs/$run.log"
    accelerate launch --num_processes=8 train.py $MODEL_FLAGS \
        --batch-size=1 --grad-accum-steps=4 --sft-manifest=$DATA \
        --init-from=$INIT --anneal-lr-mult="$mult" --anneal-shape=1-sqrt \
        --anneal-final-mult=0.001 --anneal-warmup-iters="$warm" \
        --log-step-offset=$INIT_STEP --save-dir="$save" \
        --wandb-run-name="$run" --resume-training "$@" \
        2>&1 | tee -a "logs/$run.log"
    [ "${PIPESTATUS[0]}" -eq 0 ] && { date > "$save/DONE"; return 0; }
    echo "=== crashed (exit ${PIPESTATUS[0]}), resuming in 60 s $(date)" >> "logs/$run.log"
    sleep 60
  done
  return 1
}

last_ckpt() {  # prints "STEP DIR" of the newest checkpoint in $1
  ls -d "$1"/checkpoint-* | awk -F- '{print $NF, $0}' | sort -n | tail -1
}

# Eval smoke test: every task on 2 examples (chat and base formats)
if [ ! -e logs/$NAME.evalcheck.ok ]; then
  CUDA_VISIBLE_DEVICES=0 $EV --save-dir=$INIT --limit=2 --apply-chat-template \
      --tasks=$CHAT_TASKS --num-fewshot=0 --confirm-run-unsafe-code \
      --output=/tmp/sft_evalcheck_chat.json > logs/$NAME.evalcheck.log 2>&1 &&
  CUDA_VISIBLE_DEVICES=0 $EV --save-dir=$INIT --limit=2 \
      --tasks=ifeval,gsm8k,humaneval,mbpp --num-fewshot=0 --confirm-run-unsafe-code \
      --output=/tmp/sft_evalcheck_base.json >> logs/$NAME.evalcheck.log 2>&1 &&
  touch logs/$NAME.evalcheck.ok || { echo "eval check failed, see logs/$NAME.evalcheck.log"; exit 1; }
fi

if [ "$MODE" = sweep ]; then
  # Short runs (decaying over 300 steps), compared on per-group val loss
  # and IFEval at their last step
  for mult in 0.03 0.1; do
    run=$NAME-sweep$mult
    [ -e models/$run/DONE ] || train "$run" "$mult" 30 --n-iters=300 \
        --eval-interval=100 --save-interval=300 || exit 1
    read -r step ckpt <<< "$(last_ckpt models/$run)"
    # Full IFEval (541 prompts), sharded over the GPUs
    $EV --gpus=$ALL_GPUS --save-dir="$ckpt" --apply-chat-template \
        --tasks=ifeval --num-fewshot=0 \
        --output="$ckpt/ifeval.json" > "logs/$run.ifeval.log" 2>&1
    $EV --log-results "$ckpt/ifeval.json" --wandb-run-name="$run" \
        --wandb-step=$((INIT_STEP + step)) >> "logs/$run.ifeval.log" 2>&1
  done
  exit 0
fi

[ "$MODE" = train ] || { echo "unknown mode $MODE"; exit 1; }
MULT=${2:?usage: run_sft.sh train LR_MULT}
SAVE=models/$NAME
[ -e $SAVE/DONE ] || train $NAME "$MULT" 100 --n-epochs=2 \
    --eval-interval=500 --save-interval=500 || exit 1

# Evals one after another, each task sharded over the 8 GPUs; results are
# logged afterwards, one WandB session per run
read -r STEP CKPT <<< "$(last_ckpt $SAVE)"
echo "=== evals on $CKPT (WandB step $((INIT_STEP + STEP))) $(date)" >> logs/$NAME.log
E=$CKPT/evals; B=$INIT/evals_base; mkdir -p "$E" "$B"
ev() {  # OUT ARGS...: eval_harness on all GPUs, skipped if OUT exists
  local out=$1; shift
  [ -e "$out" ] || $EV --gpus=$ALL_GPUS --confirm-run-unsafe-code "$@" \
      --output="$out" >> logs/$NAME.evals.log 2>&1
}
C="--apply-chat-template --num-fewshot=0"
G="--gen-kwargs=max_gen_toks=1024"
[ -e "$E/long.json" ] || CUDA_VISIBLE_DEVICES=0 python scripts/long_context_eval.py \
    --save-dir="$CKPT" --docs=data/LongMix8k/val_000000.npy \
    --output="$E/long.json" > logs/$NAME.ev_long.log 2>&1
ev "$E/mmlu.json" --save-dir="$CKPT" --apply-chat-template --fewshot-as-multiturn \
    --tasks=mmlu --num-fewshot=5
ev "$E/ifeval.json" --save-dir="$CKPT" $C --tasks=ifeval
ev "$E/gsm8k.json" --save-dir="$CKPT" $C $G --tasks=gsm8k_cot_zeroshot
ev "$E/gsm8k_think.json" --save-dir="$CKPT" $C $G --think --tasks=gsm8k_cot_zeroshot
ev "$E/code.json" --save-dir="$CKPT" $C --tasks=humaneval_instruct,mbpp_instruct
ev "$B/ifeval.json" --save-dir=$INIT --tasks=ifeval --num-fewshot=0
ev "$B/gsm8k.json" --save-dir=$INIT --tasks=gsm8k --num-fewshot=5
ev "$B/humaneval.json" --save-dir=$INIT --tasks=humaneval --num-fewshot=0
ev "$B/mbpp.json" --save-dir=$INIT --tasks=mbpp --num-fewshot=3
$EV --log-results "$E"/*.json --wandb-run-name=$NAME --wandb-step=$((INIT_STEP + STEP)) >> logs/$NAME.log 2>&1
$EV --log-results "$B"/*.json --wandb-run-name=MoE-8x2-100B-QKNorm-Long8k --wandb-step=$INIT_STEP >> logs/$NAME.log 2>&1
echo "=== evals done $(date)" >> logs/$NAME.log
