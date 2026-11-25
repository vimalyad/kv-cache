#!/usr/bin/env bash
# Same method set across model families, 2k context (OLMo-2 only has 4k).
# For each model: main methods, per layer key sensitivity, key structure.
set -uo pipefail
MODELS=${MODELS:-"Qwen/Qwen2-7B mistralai/Mistral-7B-v0.3 allenai/OLMo-2-1124-7B tiiuae/Falcon3-7B-Base ibm-granite/granite-3.3-8b-base Qwen/Qwen2.5-7B Qwen/Qwen3-8B"}
SAMPLES=${SAMPLES:-64}
for model in $MODELS; do
  echo "=== $model"
  uv run python -m kvlab.eval.kl --model "$model" --context 2048 --cont 256 --samples "$SAMPLES" \
    --dataset pg19 --methods identity int8 int4 quant:bits=4,group=32,skip=0+-1 \
    had4 had2 had:kbits=4,vbits=2,group=32 kivi4 kivi2 quant:kbits=8,vbits=2,group=32 \
    streaming:budget=512,sinks=4 snapkv:budget=512,window=32 h2o:budget=512 \
    || echo "FAILED main $model"
  MODEL="$model" bash scripts/layer_sensitivity.sh || echo "FAILED layers $model"
  uv run python scripts/key_outliers.py --model "$model" --every 4 || echo "FAILED outliers $model"
done
echo "=== done"
