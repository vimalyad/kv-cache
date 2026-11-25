#!/usr/bin/env bash
# Reruns of the headline tables with per sample data, for bootstrap CIs.
#  A) 7 models x (quant + eviction + centered), PG-19, 2k, 128 samples
#  B) per layer key sensitivity, Qwen2.5-7B and Qwen3-8B, 128 samples
#  C) data sensitivity: PG-19 with samples spread over all 20 books,
#     WikiText-103, Python code
set -uo pipefail
MODELS=${MODELS:-"Qwen/Qwen2.5-7B Qwen/Qwen3-8B Qwen/Qwen2-7B mistralai/Mistral-7B-v0.3 allenai/OLMo-2-1124-7B tiiuae/Falcon3-7B-Base ibm-granite/granite-3.3-8b-base"}
SAMPLES=${SAMPLES:-128}
METHODS="identity int8 int4 quant:bits=4,group=32,skip=0+-1 quant:bits=4,group=32,center=1 \
  had4 had:bits=4,group=32,center=1 kivi4 \
  quant:bits=2,group=32,center=1 had:bits=2,group=32,center=1 kivi2 \
  quant:kbits=4,vbits=2,group=32,center=1 quant:kbits=8,vbits=2,group=32 \
  streaming:budget=512,sinks=4 snapkv:budget=512,window=32 h2o:budget=512"

run() {  # dataset, extra args
  local ds=$1; shift
  for model in $MODELS; do
    echo "=== $ds $model $*"
    uv run python -m kvlab.eval.kl --model "$model" --context 2048 --cont 256 --samples "$SAMPLES" \
      --dataset "$ds" "$@" --methods $METHODS || echo "FAILED $ds $model"
  done
}

if [ -z "${SKIP_A:-}" ]; then
  run pg19
  echo "=== phase A done"
fi
if [ -z "${SKIP_B:-}" ]; then
  for model in Qwen/Qwen2.5-7B Qwen/Qwen3-8B; do
    echo "=== layers $model"
    MODEL="$model" SAMPLES="$SAMPLES" bash scripts/layer_sensitivity.sh || echo "FAILED layers $model"
  done
  echo "=== phase B done"
fi
run pg19 --spread
run wikitext --spread
run code --spread
echo "=== done"
