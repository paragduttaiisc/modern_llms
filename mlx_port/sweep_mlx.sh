#!/bin/bash
# Weight-format sweep on an Apple GPU: convert each recipe, then measure
# quality (eval_mlx.py vs bf16) and speed (bench_mlx.py).
#
#   bash mlx_port/sweep_mlx.sh <training ckpt> <NVFP4 W4A16 export> <MXFP4 export> <SFT dir> <work dir>
#
# Recipes are "name|convert_mlx.py args" (attention / experts / embedding);
# results go to <work dir>/quality.json and bench.json, one line per model.
set -u
CKPT=$1 NV=$2 MX=$3 DATA=$4 WORK=$5
HERE=$(cd "$(dirname "$0")" && pwd)
PY=${PY:-python}
mkdir -p "$WORK"
RECIPES=(
  "bf16|"
  "int8|--attn affine:8:64 --experts affine:8:64 --embed affine:8:64"
  "mxfp8|--attn mxfp8 --experts mxfp8 --embed mxfp8"
  "int6|--attn affine:6:64 --experts affine:6:64 --embed affine:8:64"
  "int5|--attn affine:5:64 --experts affine:5:64 --embed affine:8:64"
  "int4_g32|--attn affine:4:32 --experts affine:4:32 --embed affine:8:64"
  "int4_g64|--attn affine:4:64 --experts affine:4:64 --embed affine:8:64"
  "int4_g128|--attn affine:4:128 --experts affine:4:128 --embed affine:8:64"
  "nvfp4_embf16|--attn nvfp4 --experts nvfp4 --export $NV"
  "nvfp4|--attn nvfp4 --experts nvfp4 --embed affine:8:64 --export $NV"
  "mxfp4|--attn mxfp4-export --experts mxfp4-export --embed affine:8:64 --export $MX"
  "int3|--attn affine:3:64 --experts affine:3:64 --embed affine:8:64"
  "a8_nvfp4|--attn affine:8:64 --experts nvfp4 --embed affine:8:64 --export $NV"
  "a8_int4|--attn affine:8:64 --experts affine:4:64 --embed affine:8:64"
)
models=()
for r in "${RECIPES[@]}"; do
  name=${r%%|*} args=${r#*|}
  out=$WORK/q_$name
  [ -f "$out/model.safetensors" ] || $PY "$HERE/convert_mlx.py" "$CKPT" "$out" $args > /dev/null || exit 1
  models+=("$out")
done
$PY "$HERE/eval_mlx.py" --data "$DATA" --ref "$WORK/q_bf16" --n 32 \
  --ref-cache "$WORK/ref_n32.npz" --out "$WORK/quality.json" "${models[@]:1}"
$PY "$HERE/bench_mlx.py" --prefill 1024,4096 --batches 1,4,16 --out "$WORK/bench.json" "${models[@]}"
echo SWEEP_DONE
