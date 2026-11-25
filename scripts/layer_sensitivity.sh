#!/usr/bin/env bash
# Quantize keys (per token, int4) in one layer at a time and measure KL.
set -euo pipefail
MODEL=${MODEL:-Qwen/Qwen2.5-7B}
SAMPLES=${SAMPLES:-16}
LAYERS=$(uv run python -c "from transformers import AutoConfig; print(AutoConfig.from_pretrained('$MODEL').num_hidden_layers)" 2>/dev/null | tail -1)
methods="quant:kbits=4,vbits=16,group=32 quant:kbits=4,vbits=16,group=32,skip=0+-1"
for l in $(seq 0 $((LAYERS - 1))); do methods="$methods quant:kbits=4,vbits=16,group=32,only=$l"; done
uv run python -m kvlab.eval.kl --model "$MODEL" --context 2048 --cont 256 --samples "$SAMPLES" \
  --dataset pg19 --methods $methods
