#!/usr/bin/env bash
# How common are knife edge tokens? Same Qwen3-8B setup on fresh text.
set -euo pipefail
uv run python scripts/tails.py --model Qwen/Qwen3-8B --context 8192 --cont 256 --skip 64 --samples 112 --dataset pg19 \
  --out results/raw/fresh --methods int8 kivi4 kivi2 "kivix:bits=4,sinks=32" \
  "noise:scale=0.05,target=k,seed=0" "noise:scale=0.05,target=k,seed=1" "h2o:budget=2048" "streaming:budget=2048,sinks=4"
echo "=== fresh done"
