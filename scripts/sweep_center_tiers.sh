#!/usr/bin/env bash
# 1) centered quantization on all models, 2) tiered chains (quality),
# 3) tier latency (recompute vs restore).
set -uo pipefail
MODELS=${MODELS:-"Qwen/Qwen2-7B mistralai/Mistral-7B-v0.3 allenai/OLMo-2-1124-7B tiiuae/Falcon3-7B-Base ibm-granite/granite-3.3-8b-base Qwen/Qwen2.5-7B Qwen/Qwen3-8B"}
for model in $MODELS; do
  echo "=== center $model"
  uv run python -m kvlab.eval.kl --model "$model" --context 2048 --cont 256 --samples 64 --dataset pg19 \
    --methods identity int4 quant:bits=4,group=32,center=1 quant:bits=2,group=32,center=1 \
    quant:kbits=4,vbits=2,group=32,center=1 had:bits=4,group=32,center=1 had:bits=2,group=32,center=1 kivi2 \
    || echo "FAILED center $model"
done

for model in Qwen/Qwen2.5-7B Qwen/Qwen3-8B; do
  echo "=== tiers $model"
  uv run python -m kvlab.eval.kl --model "$model" --context 8192 --cont 256 --samples 64 --dataset pg19 \
    --methods identity \
    "tiered:chain=cpu:kivi4,block=64" \
    "tiered:chain=cuda:bf16:0.1>cpu:kivi4:0.4>disk:kivi2,policy=recency,block=64" \
    "tiered:chain=cuda:bf16:0.1>cpu:kivi4:0.4>disk:kivi2,policy=score,block=64" \
    "tiered:chain=cuda:bf16:0.1>cpu:kivi2,policy=recency,block=64" \
    "tiered:chain=cuda:bf16:0.1>cpu:kivi4:0.4>disk:drop,policy=recency,block=64" \
    "tiered:chain=cuda:bf16:0.1>cpu:kivi4:0.4>disk:drop,policy=score,block=64" \
    "tiered:chain=cuda:bf16:0.25>disk:drop,policy=recency,block=64" \
    "tiered:chain=cuda:bf16:0.25>disk:drop,policy=score,block=64" \
    "tiered:chain=cuda:bf16:0.25>cpu:kivi2,policy=score,block=64" \
    || echo "FAILED tiers $model"
done

echo "=== latency"
uv run python scripts/tier_latency.py --model Qwen/Qwen3-8B --contexts 2048 8192 32768 || echo "FAILED latency"
echo "=== done"
