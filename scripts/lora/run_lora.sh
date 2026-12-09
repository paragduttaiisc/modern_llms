#!/bin/bash
# LoRA low-data sweep for one task on two GPUs: train on 5 / 10 / 20 % of the
# task's train set, then evaluate each merged model on the test set.
#
#   scripts/lora/run_lora.sh spider 0,1
#   FRACS="0.05 0.1 0.2" EPOCHS=3 scripts/lora/run_lora.sh embspatial 6,7
#
# Text tasks start from TEXT_INIT, EmbSpatial from VLM_INIT (LLM) inside
# VLM_CKPT (vision side). Results: models/LoRA/results/<task>-fNN.json; the
# base model (0 %) is evaluated separately (see the README's LoRA section).
set -u
TASK=$1
GPUS=$2
cd "$(dirname "$0")/../.."
FRACS=${FRACS:-"0.05 0.1 0.2"}
EPOCHS=${EPOCHS:-3}
TEXT_INIT=${TEXT_INIT:-models/GRPO-s3v3/step_200}
VLM_INIT=${VLM_INIT:-models/GRPO-VLM-ground-f1/step_200}
VLM_CKPT=${VLM_CKPT:-$HOME/Codes/modern_llms_vlm/models/VLM-Stage3-v3/checkpoint-5000}
DL=${DL:-$HOME/miniconda3/envs/dl/bin}
VLLM=${VLLM:-$HOME/miniconda3/envs/vllm/bin/python}
R=models/LoRA/results
mkdir -p $R logs
export HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
PORT=$((29530 + ${GPUS%%,*}))
G0=${GPUS%%,*}

for F in $FRACS; do
  TAG=$(awk -v f="$F" 'BEGIN { printf "f%02d", f * 100 + 0.5 }')
  OUT=models/LoRA/$TASK-$TAG
  echo "=== $(date) $TASK $TAG train"
  if [ ! -e $OUT/model.safetensors ]; then
    if [ "$TASK" = embspatial ]; then
      INIT="--init $VLM_INIT --vlm-ckpt $VLM_CKPT"
    else
      INIT="--init $TEXT_INIT"
    fi
    CUDA_VISIBLE_DEVICES=$GPUS $DL/torchrun --nproc_per_node=2 --master-port=$PORT \
      scripts/lora/train_lora.py $INIT --task-dir data/LoRA/$TASK --frac "$F" \
      --epochs "$EPOCHS" --out $OUT > logs/lora_train_$TASK-$TAG.log 2>&1 || { echo "train failed"; exit 1; }
  fi
  echo "=== $(date) $TASK $TAG eval"
  if [ "$TASK" = embspatial ]; then
    [ -e $R/$TASK-$TAG.json ] || $DL/python scripts/vlm/eval_vlm.py --ckpt=$OUT/vlm \
      --tasks=embspatial --gpus=$GPUS --output=$R/$TASK-$TAG.json > logs/lora_eval_$TASK-$TAG.log 2>&1
  else
    [ -e ${OUT}_vllm ] || $VLLM vllm_plugin/convert.py $OUT ${OUT}_vllm > /dev/null 2>&1
    [ -e $R/$TASK-$TAG.json ] || CUDA_VISIBLE_DEVICES=$G0 $VLLM scripts/lora/eval_tasks.py \
      --model ${OUT}_vllm --task $TASK --output $R/$TASK-$TAG.json > logs/lora_eval_$TASK-$TAG.log 2>&1
  fi
done
echo "=== $(date) $TASK done"
