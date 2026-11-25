#!/usr/bin/env bash
# Rerun of the two jobs lost when the first box hit its TTL before results
# were pulled: tier placement with score_norm, and batched tier latency.
set -uo pipefail
for m in Qwen/Qwen2.5-7B Qwen/Qwen3-8B; do
  echo "=== tiers $m"
  uv run python -m kvlab.eval.kl --model "$m" --context 8192 --cont 256 --samples 64 --dataset pg19 \
    --methods identity \
    "tiered:chain=cuda:bf16:0.1>cpu:kivi4:0.4>disk:kivi2,policy=score_norm,block=64" \
    "tiered:chain=cuda:bf16:0.1>cpu:kivi4:0.4>disk:drop,policy=score_norm,block=64" \
    "tiered:chain=cuda:bf16:0.25>disk:drop,policy=score_norm,block=64" \
    "tiered:chain=cuda:bf16:0.25>cpu:kivi2,policy=score_norm,block=64" \
    "tiered:chain=cuda:bf16:0.25>cpu:kivi2,policy=recency,block=64" \
    || echo "FAILED tiers $m"
done
echo "=== latency"
uv run python scripts/tier_latency.py --model Qwen/Qwen3-8B --contexts 2048 8192 32768 || echo "FAILED latency"
echo "=== done"
