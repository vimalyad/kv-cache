#!/usr/bin/env bash
# Phase 1b: score based eviction vs StreamingLLM at the same budgets.
set -euo pipefail
MODELS=${MODELS:-"Qwen/Qwen2.5-7B Qwen/Qwen3-8B"}
SAMPLES=${SAMPLES:-64}
for model in $MODELS; do
  for ctx in 2048 8192; do
    b25=$((ctx / 4)); b12=$((ctx / 8))
    uv run python -m kvlab.eval.kl --model "$model" --context "$ctx" --cont 256 \
      --samples "$SAMPLES" --dataset pg19 --methods identity \
      "streaming:budget=$b25,sinks=4" "snapkv:budget=$b25,window=32" "h2o:budget=$b25" \
      "streaming:budget=$b12,sinks=4" "snapkv:budget=$b12,window=32" "h2o:budget=$b12"
  done
done
