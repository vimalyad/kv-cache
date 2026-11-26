#!/usr/bin/env bash
# Follow up on sweep_scale.sh: centering hurts on Qwen2.5-72B (int2 centered
# KL 0.9 vs 0.05 on 32B). Split it into keys / values and centered / not.
set -uo pipefail
export HF_HUB_DISABLE_XET=1
SAMPLES=${SAMPLES:-128}
METHODS="quant:bits=2,group=32 quant:bits=2,group=32,center=k \
  quant:kbits=2,vbits=16,group=32 quant:kbits=2,vbits=16,group=32,center=1 \
  quant:kbits=16,vbits=2,group=32 quant:kbits=16,vbits=2,group=32,center=1 \
  quant:bits=4,group=32,center=k quant:kbits=16,vbits=4,group=32,center=1"
run() {  # model, device map
  echo "=== center $1"
  uv run python -m kvlab.eval.kl --model "$1" --device-map "$2" --context 2048 --cont 256 \
    --samples "$SAMPLES" --spread --dataset pg19 --methods $METHODS || echo "FAILED $1"
}
CUDA_VISIBLE_DEVICES=0,1 run Qwen/Qwen2.5-72B auto
CUDA_VISIBLE_DEVICES=0 run Qwen/Qwen2.5-32B cuda
echo "=== center done"
