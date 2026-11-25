#!/usr/bin/env bash
# Quantize keys (per token, int4) in one layer at a time and measure KL.
set -euo pipefail
MODEL=${MODEL:-Qwen/Qwen2.5-7B}
LAYERS=${LAYERS:-28}
methods="quant:kbits=4,vbits=16,group=32 quant:kbits=4,vbits=16,group=32,skip=0"
for l in $(seq 0 $((LAYERS - 1))); do methods="$methods quant:kbits=4,vbits=16,group=32,only=$l"; done
uv run python -m kvlab.eval.kl --model "$MODEL" --context 2048 --cont 256 --samples 16 \
  --dataset pg19 --methods $methods
