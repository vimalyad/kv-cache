#!/usr/bin/env bash
# Quick check of the downstream evals on one model before the full sweep.
set -uo pipefail
M=${M:-Qwen/Qwen2.5-7B-Instruct}
METHODS="identity int4 quant:bits=4,group=32,center=1 kivi2 snapkv:budget=0.125 h2o:budget=0.125 streaming:budget=0.125"
uv run python -m kvlab.eval.needle --model $M --lengths 4096 16384 --depths 0.1 0.5 0.9 --trials 2 --methods $METHODS --out results/smoke || echo FAILED needle
uv run python -m kvlab.eval.qa --model $M --tasks hotpotqa qasper narrativeqa --n 4 --methods $METHODS --out results/smoke || echo FAILED qa
uv run python -m kvlab.eval.mc --model $M --n 40 --methods $METHODS --out results/smoke || echo FAILED mc
echo "=== smoke done"
