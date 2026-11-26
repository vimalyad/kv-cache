#!/usr/bin/env bash
# Side check for sweep_scale.sh: where along the Qwen2.5 size range does the
# per token int4 collapse appear? Small models, same settings, quant methods
# only, plus the k_proj bias size of every Qwen2.5 checkpoint.
set -uo pipefail
export HF_HUB_DISABLE_XET=1
SAMPLES=${SAMPLES:-128}
METHODS="identity int8 quant:bits=4,group=32 quant:bits=4,group=32,center=1 had:bits=4,group=32 kivi4"
for model in Qwen/Qwen2.5-0.5B Qwen/Qwen2.5-1.5B Qwen/Qwen2.5-3B; do
  echo "=== small $model"
  uv run python -m kvlab.eval.kl --model "$model" --context 2048 --cont 256 --samples "$SAMPLES" \
    --spread --dataset pg19 --methods $METHODS || echo "FAILED $model"
  uv run python scripts/key_outliers.py --model "$model" --every 100 || echo "FAILED outliers $model"
done
uv run python scripts/kbias_stats.py Qwen/Qwen2.5-0.5B Qwen/Qwen2.5-1.5B Qwen/Qwen2.5-3B Qwen/Qwen2-7B \
  Qwen/Qwen2.5-7B Qwen/Qwen2.5-14B Qwen/Qwen2.5-32B Qwen/Qwen2.5-72B
echo "=== small done"
