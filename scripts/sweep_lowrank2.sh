#!/usr/bin/env bash
# Low rank rerun after the calibration fix (sink tokens left out of the fit).
# U = plain (uncentered) PCA, C = centered PCA; both keep 4 sink tokens exact.
set -uo pipefail
MODELS=${MODELS:-"Qwen/Qwen2.5-7B Qwen/Qwen3-8B mistralai/Mistral-7B-v0.3"}
CTXS=${CTXS:-"2048 8192"}
U="sinks=4"; C="pc=1,sinks=4"
for model in $MODELS; do
  for ctx in $CTXS; do
    echo "=== lowrank2 $model $ctx"
    uv run python -m kvlab.eval.kl --model "$model" --context "$ctx" --cont 256 --samples 64 --dataset pg19 \
      --methods identity \
      lowrank:kr=0.5,vr=0.5,$U lowrank:kr=0.5,vr=0.5,$U,rope=post lowrank:kr=0.5,vr=0.5,$U,alloc=energy \
      lowrank:kr=0.5,vr=0.5,$U,alloc=joint lowrank:kr=0.5,vr=0.5,$U,alloc=joint,rope=post \
      lowrank:kr=0.5,vr=0.5,$U,alloc=joint,group=1 \
      lowrank:kr=0.5,vr=0.5,$C lowrank:kr=0.5,vr=0.5,$C,alloc=joint \
      lowrank:kr=0.5,vr=1,$U lowrank:kr=1,vr=0.5,$U lowrank:kr=0.25,vr=1,$U lowrank:kr=1,vr=0.25,$U \
      lowrank:kr=0.25,vr=0.25,$U lowrank:kr=0.25,vr=0.25,$U,alloc=joint lowrank:kr=0.25,vr=0.25,$C,alloc=joint \
      lowrank:kr=0.5,vr=0.5,$U,alloc=joint,bits=4 lowrank:kr=0.5,vr=0.5,$U,alloc=joint,bits=4,had=1 \
      lowrank:kr=0.5,vr=0.5,$C,alloc=joint,bits=4 \
      lowrank:kr=0.25,vr=0.25,$U,alloc=joint,bits=4 lowrank:kr=0.25,vr=0.25,$C,alloc=joint,bits=4 \
      || echo "FAILED lowrank2 $model $ctx"
  done
done
echo "=== lowrank2 done"
