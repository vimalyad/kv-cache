#!/usr/bin/env bash
# Low rank with the 16 most attended tokens kept exact as well (Mistral has
# secondary sinks after position 4 that centered PCA reconstructs badly).
set -uo pipefail
MODELS=${MODELS:-"Qwen/Qwen2.5-7B Qwen/Qwen3-8B mistralai/Mistral-7B-v0.3"}
CTXS=${CTXS:-"2048 8192"}
U="sinks=4,exact=16"; C="pc=1,sinks=4,exact=16"
for model in $MODELS; do
  for ctx in $CTXS; do
    echo "=== lowrank3 $model $ctx"
    uv run python -m kvlab.eval.kl --model "$model" --context "$ctx" --cont 256 --samples 64 --dataset pg19 \
      --methods identity \
      lowrank:kr=0.5,vr=0.5,$U lowrank:kr=0.5,vr=0.5,$C \
      lowrank:kr=0.5,vr=0.5,$U,alloc=joint lowrank:kr=0.5,vr=0.5,$C,alloc=joint \
      lowrank:kr=0.5,vr=0.5,$U,alloc=joint,bits=4,had=1 lowrank:kr=0.5,vr=0.5,$C,alloc=joint,bits=4 \
      lowrank:kr=0.25,vr=0.25,$C,alloc=joint lowrank:kr=0.25,vr=0.25,$U \
      || echo "FAILED lowrank3 $model $ctx"
  done
done
echo "=== lowrank3 done"
