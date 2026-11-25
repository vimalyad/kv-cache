#!/usr/bin/env bash
# PyramidKV was worse than uniform budgets on PG-19. Check the other
# direction: beta < 1 gives the upper layers more budget than the lower ones
# (beta=0.667: layer 0 gets half the average, the top layer 1.5x).
set -uo pipefail
MODELS=${MODELS:-"Qwen/Qwen2.5-7B Qwen/Qwen3-8B mistralai/Mistral-7B-v0.3"}
CTXS=${CTXS:-"2048 8192"}
for model in $MODELS; do
  for ctx in $CTXS; do
    b25=$((ctx / 4)); b12=$((ctx / 8))
    m=()
    for b in $b25 $b12; do
      m+=("pyramid:budget=$b,beta=0.667" "pyramid:budget=$b,select=h2o,beta=0.667"
          "pyramid:budget=$b,beta=0.8" "pyramid:budget=$b,select=h2o,beta=0.8")
    done
    echo "=== pyrinv $model $ctx"
    uv run python -m kvlab.eval.kl --model "$model" --context "$ctx" --cont 256 --samples 64 --dataset pg19 \
      --methods identity "${m[@]}" || echo "FAILED pyrinv $model $ctx"
  done
done
echo "=== pyrinv done"
