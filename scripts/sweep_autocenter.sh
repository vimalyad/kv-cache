#!/usr/bin/env bash
# center=auto on all 7 models, 3 datasets, 2k context, 128 spread samples.
#   STATS=1 only runs scripts/center_stats.py (to pick the threshold)
set -uo pipefail
export HF_HUB_DISABLE_XET=1
MODELS=${MODELS:-"Qwen/Qwen2-7B Qwen/Qwen2.5-7B Qwen/Qwen3-8B mistralai/Mistral-7B-v0.3 allenai/OLMo-2-1124-7B tiiuae/Falcon3-7B-Base ibm-granite/granite-3.3-8b-base"}
DATASETS=${DATASETS:-"pg19 wikitext code"}
if [ -n "${STATS:-}" ]; then
  for model in $MODELS; do
    echo "=== stats $model"
    uv run python scripts/center_stats.py --model "$model" || echo "FAILED stats $model"
  done
  echo "=== done"
  exit 0
fi
METHODS="identity \
  int4 quant:bits=4,group=32,center=1 quant:bits=4,group=32,center=k \
  quant:bits=4,group=32,center=auto quant:bits=4,group=32,center=auto,cthr=200 quant:bits=4,group=32,center=auto,cgran=layer \
  had4 had:bits=4,group=32,center=1 had:bits=4,group=32,center=auto had:bits=4,group=32,center=auto,cthr=200 had:bits=4,group=32,center=auto,cgran=layer \
  int2 quant:bits=2,group=32,center=1 quant:bits=2,group=32,center=auto \
  had2 had:bits=2,group=32,center=1 had:bits=2,group=32,center=auto"
for ds in $DATASETS; do
  for model in $MODELS; do
    echo "=== $ds $model"
    uv run python -m kvlab.eval.kl --model "$model" --context 2048 --cont 256 --samples 128 --spread \
      --dataset "$ds" --methods $METHODS || echo "FAILED $ds $model"
  done
done
echo "=== done"
