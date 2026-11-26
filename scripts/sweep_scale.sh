#!/usr/bin/env bash
# Do the 7-8B findings hold on bigger models? Same settings as the spread
# PG-19 runs in sweep_stats.sh (2k context, 256 scored tokens, 128 samples).
#
# Runs on a 2 GPU box: two lanes of single GPU models in parallel, then the
# 72B model split over both GPUs. Weights are prefetched in the background,
# each lane waits until its model is on disk.
#
#   bash scripts/sweep_scale.sh            # everything
#   LANES="a" bash scripts/sweep_scale.sh  # only lane a
set -uo pipefail
export HF_HUB_DISABLE_XET=1
SAMPLES=${SAMPLES:-128}
LANES=${LANES:-"a b c"}
READY=${HF_HOME:-$HOME/.cache/huggingface}/hub/.kvlab_ready

METHODS="identity int8 quant:bits=4,group=32 quant:bits=4,group=32,center=1 quant:bits=4,group=32,skip=0+-1 \
  had:bits=4,group=32 had:bits=4,group=32,center=1 kivi4 kivi2 \
  quant:bits=2,group=32,center=1 had:bits=2,group=32,center=1 \
  streaming:budget=512,sinks=4 snapkv:budget=512,window=32 h2o:budget=512"

wait_for() {  # model
  local f="$READY/${1//\//__}"
  until [ -f "$f" ]; do sleep 30; done
}

kl() {  # model, device map, dataset, methods...
  local model=$1 dm=$2 ds=$3; shift 3
  uv run python -m kvlab.eval.kl --model "$model" --device-map "$dm" --context 2048 --cont 256 \
    --samples "$SAMPLES" --spread --dataset "$ds" --methods "$@"
}

layers() {  # model, device map, layer list ("all" or "0 1 ...")
  local model=$1 dm=$2 sel=$3 n
  n=$(uv run python -c "from transformers import AutoConfig; print(AutoConfig.from_pretrained('$model').num_hidden_layers)" 2>/dev/null | tail -1)
  [ "$sel" = all ] && sel=$(seq 0 $((n - 1)))
  local ms="quant:kbits=4,vbits=16,group=32 quant:kbits=4,vbits=16,group=32,skip=0+-1"
  for l in $sel; do ms="$ms quant:kbits=4,vbits=16,group=32,only=$((l < 0 ? n + l : l))"; done
  kl "$model" "$dm" pg19 $ms
}

model_runs() {  # model, device map, layer list, extra datasets...
  local model=$1 dm=$2 sel=$3; shift 3
  wait_for datasets
  wait_for "$model"
  echo "=== main $model"
  kl "$model" "$dm" pg19 $METHODS || echo "FAILED main $model"
  echo "=== outliers $model"
  uv run python scripts/key_outliers.py --model "$model" --device-map "$dm" --every 4 || echo "FAILED outliers $model"
  echo "=== layers $model"
  layers "$model" "$dm" "$sel" || echo "FAILED layers $model"
  for ds in "$@"; do
    echo "=== $ds $model"
    kl "$model" "$dm" "$ds" $METHODS || echo "FAILED $ds $model"
  done
}

lane_a() {
  export CUDA_VISIBLE_DEVICES=0
  model_runs Qwen/Qwen2.5-14B cuda all
  model_runs Qwen/Qwen2.5-32B cuda all wikitext
  echo "=== lane a done"
}

lane_b() {
  export CUDA_VISIBLE_DEVICES=1
  model_runs mistralai/Mistral-Small-24B-Base-2501 cuda "0 1 2 10 20 30 -2 -1"
  model_runs Qwen/Qwen3-14B cuda "0 1 2 12 24 36 -2 -1"
  echo "=== lane b done"
}

lane_c() {  # needs both GPUs
  export CUDA_VISIBLE_DEVICES=0,1
  model_runs Qwen/Qwen2.5-72B auto "0 1 2 3 20 40 60 -2 -1"
  echo "=== lane c done"
}

pids=()
for l in a b; do
  case " $LANES " in *" $l "*) lane_$l > "logs/scale_lane_$l.log" 2>&1 & pids+=($!) ;; esac
done
for p in "${pids[@]}"; do wait "$p"; done
echo "=== lanes a b done"
case " $LANES " in *" c "*) lane_c ;; esac
echo "=== done"
