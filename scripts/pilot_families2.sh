#!/usr/bin/env bash
# Second pilot: centered PCA for low rank, merge thresholds, milder pyramid.
set -uo pipefail
for M in Qwen/Qwen2.5-7B Qwen/Qwen3-8B; do
echo "=== lowrank pilot2 $M"
uv run python -m kvlab.eval.kl --model $M --context 2048 --cont 256 --samples 16 --dataset pg19 --methods identity \
  lowrank:kr=0.5,vr=0.5 lowrank:kr=0.5,vr=0.5,pc=1 lowrank:kr=0.5,vr=0.5,pc=1,alloc=energy lowrank:kr=0.5,vr=0.5,pc=1,alloc=joint \
  lowrank:kr=0.5,vr=0.5,pc=1,rope=post lowrank:kr=0.25,vr=0.25,pc=1 lowrank:kr=0.25,vr=0.75,pc=1 lowrank:kr=0.5,vr=0.5,pc=1,group=1 \
  lowrank:kr=0.5,vr=0.5,pc=1,bits=4,center=1 lowrank:kr=0.5,vr=0.5,pc=1,bits=4 \
  || echo "FAILED lowrank"
echo "=== merge pilot2 $M"
uv run python -m kvlab.eval.kl --model $M --context 2048 --cont 256 --samples 16 --dataset pg19 --methods identity \
  h2o:budget=512 merge:budget=512,mode=avg,thr=0.5 merge:budget=512,mode=avg,thr=0.8 merge:budget=512,mode=bias,thr=0.5 merge:budget=512,mode=bias,thr=0.8 \
  merge:budget=512,mode=avg,thr=0.9 merge:budget=512,mode=bias,thr=0.9 \
  snapkv:budget=512 pyramid:budget=512,beta=2 pyramid:budget=512,beta=20 pyramid:budget=512,select=h2o,beta=2 \
  || echo "FAILED merge"
done
echo "=== pilot2 done"
