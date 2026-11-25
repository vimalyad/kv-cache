#!/usr/bin/env bash
# Phase 1 sweep: quantization vs eviction on 7-8B models.
# Eviction budgets are set to roughly match the memory of the quant configs
# (25% and 12.5% of the context).
set -euo pipefail

MODELS=${MODELS:-"Qwen/Qwen2.5-7B Qwen/Qwen3-8B"}
SAMPLES=${SAMPLES:-64}

for model in $MODELS; do
  for ctx in 2048 8192; do
    b25=$((ctx / 4)); b12=$((ctx / 8))
    uv run python -m kvlab.eval.kl --model "$model" --context "$ctx" --cont 256 \
      --samples "$SAMPLES" --dataset pg19 --methods \
      identity int8 int4 int2 kivi4 kivi2 \
      quant:kbits=2,vbits=8,group=32 quant:kbits=8,vbits=2,group=32 \
      quant:kbits=4,vbits=2,group=32 quant:kbits=8,vbits=4,group=32 \
      "window:budget=$b25" "streaming:budget=$b25,sinks=4" "streaming:budget=$b12,sinks=4"
  done
done
