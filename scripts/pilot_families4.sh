#!/usr/bin/env bash
# Fourth pilot: low rank calibration without the sink tokens (Mistral values
# broke with the centered basis when sinks were part of the calibration).
set -uo pipefail
for M in mistralai/Mistral-7B-v0.3 Qwen/Qwen3-8B; do
echo "=== lowrank pilot4 $M"
uv run python -m kvlab.eval.kl --model $M --context 2048 --cont 256 --samples 16 --dataset pg19 --methods identity \
  lowrank:kr=0.5,vr=0.5,sinks=4 lowrank:kr=0.5,vr=0.5,sinks=4,calib_skip=0 \
  lowrank:kr=0.5,vr=0.5,pc=1,sinks=4 lowrank:kr=0.5,vr=0.5,pc=1,sinks=4,calib_skip=0 \
  lowrank:kr=1,vr=0.5,pc=1,sinks=4 lowrank:kr=1,vr=0.5,sinks=4 \
  lowrank:kr=0.5,vr=0.5,pc=1,sinks=4,alloc=joint lowrank:kr=0.5,vr=0.5,sinks=4,alloc=joint \
  || echo "FAILED lowrank"
done
echo "=== pilot4 done"
