#!/usr/bin/env bash
# Follow up to sweep_downstream.sh: MMLU for Qwen2.5-7B-Instruct (first try
# crashed on SnapKV with tiny budgets), and int4 KL against context length to
# see why int4 barely hurts MMLU but breaks retrieval.
set -uo pipefail
WAIT_LOG=${WAIT_LOG:-}
if [ -n "$WAIT_LOG" ]; then
  until grep -q "downstream done" "$WAIT_LOG"; do sleep 60; done
fi
QUANT="int4 quant:bits=4,group=32,center=1 had:bits=4,group=32,center=1 kivi2 kivi4"
EVICT="streaming:budget=0.25 streaming:budget=0.125 snapkv:budget=0.25 snapkv:budget=0.125 h2o:budget=0.25 h2o:budget=0.125"
M=Qwen/Qwen2.5-7B-Instruct
uv run python -m kvlab.eval.mc --model $M --n 500 --methods identity $QUANT $EVICT || echo "FAILED mc $M"
for c in 128 512 2048; do
  uv run python -m kvlab.eval.kl --model $M --dataset pg19 --context $c --cont 128 --samples 32 \
    --methods identity int4 quant:bits=4,group=32,center=1 || echo "FAILED kl $c"
done
echo "=== followup done"
