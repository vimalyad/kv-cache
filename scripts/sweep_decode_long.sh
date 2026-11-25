#!/usr/bin/env bash
# Decode time vs prefill only eviction with a longer continuation (1024
# tokens), where a prefill only cache grows much more past its budget.
set -uo pipefail
MODELS=${MODELS:-"Qwen/Qwen3-8B mistralai/Mistral-7B-v0.3"}
ctx=8192; T=1024
for model in $MODELS; do
  rows=()
  for b in $((ctx / 4)) $((ctx / 8)); do
    e=$((b - T / 2))  # equal mean cache size over the continuation
    rows+=("h2o:budget=$b" "snapkv:budget=$b,window=32" "streaming:budget=$b,sinks=4"
           "h2o:budget=$e" "snapkv:budget=$e,window=32" "streaming:budget=$e,sinks=4"
           "h2o:budget=$b,decode=1" "snapkv:budget=$b,window=32,decode=1" "streaming:budget=$b,sinks=4,decode=1")
  done
  echo "=== decode long $model"
  uv run python -m kvlab.eval.decode --model "$model" --context $ctx --cont $T --samples 16 --dataset pg19 \
    --rows "${rows[@]}" || echo "FAILED decode long $model"
done
echo "=== decode long done"
