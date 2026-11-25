#!/usr/bin/env bash
# Downstream tasks (passkey, LongBench QA, MMLU flips) plus teacher forced KL
# on PG-19 for the same instruct models and methods, so the two can be compared.
set -uo pipefail
MODELS=${MODELS:-"Qwen/Qwen2.5-7B-Instruct Qwen/Qwen3-8B mistralai/Mistral-7B-Instruct-v0.3"}
QUANT="int4 quant:bits=4,group=32,center=1 had:bits=4,group=32,center=1 kivi2 kivi4"
EVICT="streaming:budget=0.25 streaming:budget=0.125 snapkv:budget=0.25 snapkv:budget=0.125 h2o:budget=0.25 h2o:budget=0.125"
LENGTHS=${LENGTHS:-"4096 8192 16384 32000"}
QA_N=${QA_N:-100}
MC_N=${MC_N:-500}
for M in $MODELS; do
  echo "=== $M"
  uv run python -m kvlab.eval.mc --model $M --n $MC_N --methods identity $QUANT $EVICT || echo "FAILED mc $M"
  uv run python -m kvlab.eval.needle --model $M --lengths $LENGTHS --trials 6 --methods identity $QUANT $EVICT || echo "FAILED needle $M"
  uv run python -m kvlab.eval.qa --model $M --n $QA_N --tasks hotpotqa qasper narrativeqa --methods identity $QUANT $EVICT || echo "FAILED qa $M"
  uv run python -m kvlab.eval.kl --model $M --dataset pg19 --context 8192 --cont 256 --samples 32 \
    --methods identity $QUANT streaming:budget=2048,sinks=4 streaming:budget=1024,sinks=4 \
    snapkv:budget=2048,window=32 snapkv:budget=1024,window=32 h2o:budget=2048 h2o:budget=1024 || echo "FAILED kl $M"
done
echo "=== downstream done"
