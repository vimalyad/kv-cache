# kv-cache

Experiments with different KV cache strategies for open source LLMs, and how
much each one changes the model's output compared to a full precision cache.

KV cache compression never makes a model better. It trades output quality for
memory, context length and speed. So the question here is how much quality
each method costs per byte saved. The main way we measure that is the KL
divergence between the next token distribution of the baseline model (full
fp16/bf16 cache) and the same model running with a modified cache, on exactly
the same tokens.

There are two goals: learn how these methods actually behave, and write it up
as a paper.

## What is covered

1. **Quantization**: per token INT8/INT4, KIVI style (keys per channel, values
   per token, full precision recent window), rotation based (TurboQuant /
   QuaRot style).
2. **Eviction**: sliding window, StreamingLLM (sinks + window), H2O, SnapKV,
   PyramidKV.
3. **Low rank**: Palu style SVD of the K/V projections.
4. **Cache chains / tiers**: a hot / warm / cold hierarchy like the ones real
   serving systems use (GPU HBM, CPU DRAM, disk), plus prefix reuse. We also
   look at what happens when each tier stores data at a different fidelity.
5. **Combinations**, e.g. eviction + quantization.

## Metrics

- KL(baseline || method) per token: mean, p99 and max, and how it grows with
  position
- top-1 agreement and answer "flips" on multiple choice tasks
- perplexity delta
- long context retrieval (needle in a haystack, passkey)
- per layer attention output error
- KV bytes, peak memory, prefill / decode throughput, TTFT for the tiered setups

## Layout

```
docs/literature.md   papers we are building on, with notes
docs/plan.md         experiment plan and research questions
docs/journal.md      running log of what was tried and what came out
src/kvlab/           library code (caches, metrics, eval harness)
scripts/             entry points for runs (local and on Daytona boxes)
results/             raw numbers (json/csv) from runs
```

## Setup

```
uv sync
uv run python -m kvlab.eval.kl --model Qwen/Qwen2.5-0.5B --method int8
```
