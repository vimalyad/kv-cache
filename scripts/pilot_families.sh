#!/usr/bin/env bash
# Small pilot on one model to pick the low rank / merge variants for the full sweep.
set -uo pipefail
M=${M:-Qwen/Qwen2.5-7B}
echo "=== lowrank pilot"
uv run python -m kvlab.eval.kl --model $M --context 2048 --cont 256 --samples 16 --dataset pg19 --methods identity \
  lowrank:kr=1,vr=1 lowrank:kr=0.5,vr=0.5 lowrank:kr=0.5,vr=0.5,rope=post lowrank:kr=0.5,vr=0.5,group=1 \
  lowrank:kr=0.5,vr=0.5,group=0 lowrank:kr=0.25,vr=0.25 lowrank:kr=0.5,vr=1 lowrank:kr=1,vr=0.5 \
  lowrank:kr=0.5,vr=0.5,alloc=energy lowrank:kr=0.5,vr=0.5,alloc=joint \
  lowrank:kr=0.5,vr=0.5,bits=4 lowrank:kr=0.5,vr=0.5,bits=4,center=1 lowrank:kr=0.5,vr=0.5,bits=4,had=1,center=1 \
  || echo "FAILED lowrank"
echo "=== pyramid merge pilot"
uv run python -m kvlab.eval.kl --model $M --context 2048 --cont 256 --samples 16 --dataset pg19 --methods identity \
  snapkv:budget=512,window=32 pyramid:budget=512,beta=1 pyramid:budget=512 h2o:budget=512 pyramid:budget=512,select=h2o,beta=1 pyramid:budget=512,select=h2o \
  merge:budget=512,mode=avg merge:budget=512,mode=bias merge:budget=512,mode=avg,thr=0.5 merge:budget=512,mode=bias,thr=0.5 \
  || echo "FAILED pyramid"
echo "=== decode pilot"
uv run python -m kvlab.eval.decode --model $M --context 2048 --cont 256 --samples 2 --rows \
  h2o:budget=512 h2o:budget=384 h2o:budget=512,decode=1 streaming:budget=512 streaming:budget=512,decode=1 \
  snapkv:budget=512,window=32 snapkv:budget=512,window=32,decode=1 \
  || echo "FAILED decode"
echo "=== pilot done"
