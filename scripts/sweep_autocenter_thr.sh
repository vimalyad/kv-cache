#!/usr/bin/env bash
# Follow up to sweep_autocenter.sh: lower center=auto thresholds and keys-only
# centering, PG-19 spread, all 7 models. At 2 bits centering helped Qwen3 and
# Granite too, whose largest const_stat is only 15-30.
set -uo pipefail
export HF_HUB_DISABLE_XET=1
MODELS=${MODELS:-"Qwen/Qwen2-7B Qwen/Qwen2.5-7B Qwen/Qwen3-8B mistralai/Mistral-7B-v0.3 allenai/OLMo-2-1124-7B tiiuae/Falcon3-7B-Base ibm-granite/granite-3.3-8b-base"}
METHODS="identity"
for q in quant:bits=4 had:bits=4 quant:bits=2 had:bits=2; do
  METHODS="$METHODS $q,group=32,center=k $q,group=32,center=auto,cthr=10 $q,group=32,center=auto,cthr=20"
done
for model in $MODELS; do
  echo "=== pg19 $model"
  uv run python -m kvlab.eval.kl --model "$model" --context 2048 --cont 256 --samples 128 --spread \
    --dataset pg19 --methods $METHODS || echo "FAILED pg19 $model"
done
echo "=== done"
