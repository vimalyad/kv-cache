#!/usr/bin/env bash
# Per token dumps for the heavy tail study (docs/findings/tails.md).
set -euo pipefail
MODELS=${MODELS:-"Qwen/Qwen3-8B Qwen/Qwen2.5-7B"}
SAMPLES=${SAMPLES:-64}
CTX=${CTX:-8192}
for model in $MODELS; do
  uv run python scripts/tails.py --model "$model" --context "$CTX" --cont 256 \
    --samples "$SAMPLES" --dataset pg19 --methods \
    int8 kivi4 kivi2 "quant:bits=4,group=32,center=1" "quant:kbits=8,vbits=2,group=32" \
    "kivix:kbits=4,vbits=16" "kivix:kbits=16,vbits=4" "kivix:kbits=2,vbits=16" "kivix:kbits=16,vbits=2" \
    "kivix:bits=4,sinks=32" "kivix:bits=2,sinks=32" \
    "h2o:budget=2048" "streaming:budget=2048,sinks=4" "snapkv:budget=2048,window=32"
done
echo "=== tails done"
