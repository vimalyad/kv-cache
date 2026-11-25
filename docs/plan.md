# Plan

## Research questions

- RQ1. At a fixed KV memory budget, which family (quantization, eviction, low
  rank) gives the lowest KL from the baseline? Does the ranking change between
  short and long context?
- RQ2. Is the mean KL telling the whole story, or do some methods have small
  mean KL but bad tails (rare tokens where the distribution changes a lot)?
  Do those tails predict flips and retrieval failures?
- RQ3. Where does the error come from: which layers, keys or values, which
  positions? How does it build up as context grows?
- RQ4. For tiered caches (hot / warm / cold), what fidelity per tier gives
  the best quality vs memory vs latency trade-off? How much KL does demoting a
  block to a lower tier add?
- RQ5. How well do cheap metrics (KL on WikiText) predict expensive ones
  (needle retrieval, LongBench, MMLU flips)?

## How we measure KL

Teacher forced and deterministic:

1. Take a sequence, split it into context (length C) and continuation (length
   T).
2. Prefill the context with the full cache and keep the KV tensors.
3. Baseline: run the continuation on top of the untouched cache and save the
   logits.
4. Method: apply the method to the cache (quantize/dequantize, drop tokens,
   project to low rank...), then run the same continuation and get logits.
5. KL(p_base || p_method) per continuation token, computed in fp32 from
   log-softmax.

When eviction drops tokens, the continuation keeps its original position ids,
so only what is in the cache changes. Some methods (H2O, decode-time SnapKV)
also compress during decoding. For those we score token by token, so the
cache evolves the same way it would at inference time.

Datasets: WikiText-103 and PG-19 for long text, plus a code set. Context
lengths are 512, 2k, 8k and 32k (up to whatever the model supports).

## Models

- Small, for fast iteration: Qwen2.5-0.5B / 1.5B, Llama-3.2-1B
- Main: Llama-3.1-8B-Instruct, Qwen2.5-7B-Instruct, Mistral-7B-v0.3
  (lots of prior numbers to compare with)
- Scale check: one 30B+ model, and one model with an unusual attention design
  (GQA with few KV heads, or sliding window layers)

## Compute

Daytona sandboxes with GPUs for the real runs. Local Mac (MPS) only for
debugging the harness on tiny models.

## Phases

0. Harness: cache adapter, KL / agreement metrics, baseline logit dump,
   result format. Sanity checks: identity method gives KL = 0, and fp16 to bf16
   gives a small non-zero KL.
1. Quantization: int8/int4 per token, KIVI 2/4 bit, separate K and V bits,
   rotation + quant.
2. Eviction: window, StreamingLLM, H2O, SnapKV, PyramidKV. Validate against
   kvpress where possible.
3. Low rank: Palu style SVD per layer, with ranks chosen per layer from
   calibration data.
4. Cache chain: a paged block cache with a prefix tree for reuse and three
   tiers (GPU, CPU pinned, disk), each with its own codec. Measure TTFT,
   throughput and KL under multi-turn and shared-prefix workloads.
5. Downstream: flips on MMLU/ARC, needle / passkey, a LongBench subset.
6. Analysis and write-up.

Every run writes a json under `results/` with the full config, git commit and
hardware, so tables in the paper can be regenerated.
