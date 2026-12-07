"""Save a VLM checkpoint's language model as a plain `Model` checkpoint.

The output directory holds `config.json` + `model.safetensors` (the LLM
config from `vlm_config.json`'s `llm`, weights from the VLM's `llm.*`
keys), so `scripts/eval_harness.py --save-dir=<out>` measures the text
regression of the VLM's LLM. CPU only.

    python scripts/vlm/extract_llm.py models/VLM-Stage2/checkpoint-10000 \\
        models/VLM-Stage2/checkpoint-10000/llm
"""
import json
import os
import sys

import torch
from safetensors.torch import load_file

sys.path.insert(0, os.getcwd())
from model import Model

ckpt, out = sys.argv[1], sys.argv[2]
with open(os.path.join(ckpt, "vlm_config.json")) as f:
    cfg = json.load(f)
llm = Model.from_pretrained(cfg["llm"], torch_dtype=torch.bfloat16)
sd = {k[len("llm."):]: v for k, v in
      load_file(os.path.join(ckpt, "vlm_trainable.safetensors")).items()
      if k.startswith("llm.")}
missing, unexpected = llm.load_state_dict(sd, strict=False)
missing = [k for k in missing if k != "lm_head.weight"]
if missing or unexpected:
    raise ValueError(f"missing {missing[:5]}, unexpected {unexpected[:5]}")
llm.save_pretrained(out)
print(f"saved {len(sd)} LLM tensors to {out}")
