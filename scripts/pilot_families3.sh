#!/usr/bin/env bash
# Third pilot: why centered PCA is worse, and whether exact sinks help low rank.
set -uo pipefail
for M in Qwen/Qwen2.5-7B Qwen/Qwen3-8B; do
echo "=== diag $M"
uv run python scripts/lowrank_diag.py --model $M || echo "FAILED diag"
echo "=== lowrank pilot3 $M"
uv run python -m kvlab.eval.kl --model $M --context 2048 --cont 256 --samples 16 --dataset pg19 --methods identity \
  lowrank:kr=0.5,vr=0.5,sinks=4 lowrank:kr=0.5,vr=0.5,pc=1,sinks=4 lowrank:kr=0.5,vr=0.5,alloc=energy,sinks=4 \
  lowrank:kr=0.5,vr=0.5,alloc=joint,sinks=4 lowrank:kr=0.5,vr=0.5,pc=1,alloc=joint,sinks=4 \
  lowrank:kr=0.5,vr=0.5,rope=post,sinks=4 lowrank:kr=0.25,vr=0.25,sinks=4 \
  || echo "FAILED lowrank"
done
echo "=== pilot3 done"
