#!/usr/bin/env bash
# Low rank (Palu style) on the main models, 64 samples, 2k and 8k.
set -uo pipefail
MODELS=${MODELS:-"Qwen/Qwen2.5-7B Qwen/Qwen3-8B mistralai/Mistral-7B-v0.3"}
CTXS=${CTXS:-"2048 8192"}
B="pc=1,sinks=4"
for model in $MODELS; do
  for ctx in $CTXS; do
    echo "=== lowrank $model $ctx"
    uv run python -m kvlab.eval.kl --model "$model" --context "$ctx" --cont 256 --samples 64 --dataset pg19 \
      --methods identity \
      lowrank:kr=0.5,vr=0.5 lowrank:kr=0.5,vr=0.5,sinks=4 lowrank:kr=0.5,vr=0.5,rope=post,sinks=4 \
      lowrank:kr=0.5,vr=0.5,$B lowrank:kr=0.5,vr=0.5,$B,alloc=energy lowrank:kr=0.5,vr=0.5,$B,alloc=joint \
      lowrank:kr=0.5,vr=0.5,$B,alloc=joint,rope=post lowrank:kr=0.5,vr=0.5,$B,alloc=joint,group=1 \
      lowrank:kr=0.5,vr=1,$B lowrank:kr=1,vr=0.5,$B lowrank:kr=0.25,vr=1,$B lowrank:kr=1,vr=0.25,$B \
      lowrank:kr=0.25,vr=0.25,$B lowrank:kr=0.25,vr=0.25,$B,alloc=joint \
      lowrank:kr=0.5,vr=0.5,$B,alloc=joint,bits=4 lowrank:kr=0.5,vr=0.5,$B,alloc=joint,bits=4,had=1 \
      lowrank:kr=0.25,vr=0.25,$B,alloc=joint,bits=4 \
      || echo "FAILED lowrank $model $ctx"
  done
done
echo "=== lowrank done"
