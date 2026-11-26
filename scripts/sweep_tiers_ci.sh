#!/usr/bin/env bash
# Tier chains from sweep_center_tiers.sh / rerun_scorenorm_latency.sh, every
# policy, 8k context, 128 spread samples, so per sample data exists for CIs.
set -uo pipefail
export HF_HUB_DISABLE_XET=1
MODELS=${MODELS:-"Qwen/Qwen2.5-7B Qwen/Qwen3-8B mistralai/Mistral-7B-v0.3"}
CHAINS="cuda:bf16:0.1>cpu:kivi4:0.4>disk:kivi2 cuda:bf16:0.1>cpu:kivi4:0.4>disk:drop cuda:bf16:0.25>disk:drop cuda:bf16:0.25>cpu:kivi2"
METHODS="identity tiered:chain=cpu:kivi4,block=64 tiered:chain=cuda:bf16:0.1>cpu:kivi2,policy=recency,block=64"
for c in $CHAINS; do
  for p in recency score score_norm; do
    METHODS="$METHODS tiered:chain=$c,policy=$p,block=64"
  done
done
for model in $MODELS; do
  echo "=== tiers $model"
  # METHODS unquoted on purpose (word splitting); no glob characters in it
  uv run python -m kvlab.eval.kl --model "$model" --context 8192 --cont 256 --samples 128 --spread \
    --dataset pg19 --methods $METHODS || echo "FAILED tiers $model"
done
echo "=== done"
