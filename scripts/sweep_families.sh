#!/usr/bin/env bash
# Baselines + PyramidKV + merging (kl.py, 64 samples), then decode time
# eviction (decode.py, token by token). Low rank runs in sweep_lowrank.sh.
set -uo pipefail
MODELS=${MODELS:-"Qwen/Qwen2.5-7B Qwen/Qwen3-8B mistralai/Mistral-7B-v0.3"}
CTXS=${CTXS:-"2048 8192"}
for model in $MODELS; do
  for ctx in $CTXS; do
    b25=$((ctx / 4)); b12=$((ctx / 8))
    m=()
    for b in $b25 $b12; do
      m+=("streaming:budget=$b,sinks=4" "snapkv:budget=$b,window=32" "h2o:budget=$b"
          "pyramid:budget=$b,beta=20" "pyramid:budget=$b,beta=2"
          "pyramid:budget=$b,select=h2o,beta=20" "pyramid:budget=$b,select=h2o,beta=2"
          "merge:budget=$b,mode=avg,thr=0.8" "merge:budget=$b,mode=bias,thr=0.8" "merge:budget=$b,mode=avg,thr=0")
    done
    echo "=== evict $model $ctx"
    uv run python -m kvlab.eval.kl --model "$model" --context "$ctx" --cont 256 --samples 64 --dataset pg19 \
      --methods identity kivi2 kivi4 quant:bits=4,group=32,center=1 "pyramid:budget=$b25,beta=1" "${m[@]}" \
      || echo "FAILED evict $model $ctx"
  done
done

for model in $MODELS; do
  for ctx in $CTXS; do
    b25=$((ctx / 4)); b12=$((ctx / 8))
    rows=()
    for b in $b25 $b12; do
      e=$((b - 128))  # equal mean cache size over the 256 token continuation
      rows+=("h2o:budget=$b" "snapkv:budget=$b,window=32" "streaming:budget=$b,sinks=4"
             "h2o:budget=$e" "snapkv:budget=$e,window=32" "streaming:budget=$e,sinks=4"
             "h2o:budget=$b,decode=1" "snapkv:budget=$b,window=32,decode=1" "streaming:budget=$b,sinks=4,decode=1")
    done
    echo "=== decode $model $ctx"
    uv run python -m kvlab.eval.decode --model "$model" --context "$ctx" --cont 256 --samples 32 --dataset pg19 \
      --rows "${rows[@]}" || echo "FAILED decode $model $ctx"
  done
done
echo "=== families done"
