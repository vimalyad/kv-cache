#!/usr/bin/env bash
# Controls for the tail study: random noise of about the size of the quant
# error, and an fp32 baseline for the first few samples.
set -euo pipefail
MODELS=${MODELS:-"Qwen/Qwen3-8B Qwen/Qwen2.5-7B"}
for model in $MODELS; do
  uv run python scripts/tails.py --model "$model" --context 8192 --cont 256 --samples 64 --dataset pg19 \
    --out results/raw/noise --methods \
    "noise:scale=0.02,target=k,seed=0" "noise:scale=0.05,target=k,seed=0" "noise:scale=0.1,target=k,seed=0" \
    "noise:scale=0.1,target=k,seed=1" "noise:scale=0.1,target=k,seed=2" \
    "noise:scale=0.05,target=v,seed=0" "noise:scale=0.2,target=v,seed=0" \
    "tiered:chain=cpu:kivi4,block=64"
done
uv run python scripts/tails.py --model Qwen/Qwen3-8B --context 8192 --cont 256 --samples 4 --dataset pg19 \
  --dtype float32 --out results/raw/fp32 --methods int8 kivi4 kivi2
echo "=== noise done"
