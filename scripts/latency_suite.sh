#!/usr/bin/env bash
# Tier latency, second round: raw disk bandwidth, codec decode cost, resume
# TTFT (serial and pipelined, CPU and disk) for an 8B and two small models,
# and the old script once more at 32k to see if its disk anomaly comes back.
set -uo pipefail
DIR=${DIR:-/home/daytona/kvtier}
CTX=${CTX:-"1024 2048 4096 8192 16384 32768"}
command -v gcc >/dev/null || (apt-get install -y -qq gcc >/dev/null 2>&1 || (apt-get update -qq && apt-get install -y -qq gcc >/dev/null))

echo "=== disk bench"
PY="uv run python" bash scripts/disk_bench.sh "$DIR" 8192

echo "=== decode cost"
uv run python scripts/tier_decode.py --tokens 2048 8192 32768 || echo "FAILED decode"

echo "=== pipeline check"
uv run python scripts/check_pipeline.py --ctx 8192 || echo "FAILED check"

for m in Qwen/Qwen3-8B Qwen/Qwen2.5-1.5B Qwen/Qwen2.5-0.5B; do
  echo "=== ttft $m"
  uv run python scripts/tier_ttft.py --model "$m" --contexts $CTX --suffix 1 512 \
    --disk-dir "$DIR" --buffered-check --compile-decode || echo "FAILED ttft $m"
done

echo "=== old script at 32k"
uv run python scripts/tier_latency.py --model Qwen/Qwen3-8B --contexts 32768 || echo "FAILED old"
echo "=== latency done"
