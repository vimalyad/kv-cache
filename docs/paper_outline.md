# Paper outline (working draft)

Working title: *Where KV cache compression breaks: a divergence based look at
quantization, eviction and tiered caches*

## Story so far

1. Perplexity and accuracy hide a lot. We measure KL to the uncompressed
   model per token (mean and tail) on one harness for quantization, eviction
   and tiered caches.
2. Simple per token low bit keys can fail catastrophically, and only on some
   model families. On Qwen2 / Qwen2.5 one layer (layer 0) causes nearly all
   the damage, and the last layer most of the rest.
3. Mechanism: those layers have a key channel that is close to constant
   across tokens (mean/std around 400), which we think comes from the k_proj
   bias. A constant key offset does not change attention, but per token
   quantization spends its whole range on it. Measured on the token varying
   part of the keys, the int4 error is bigger than the signal (1.9).
4. Consequences:
   - Rotation (Hadamard) does not fix it and makes it worse, because it
     spreads the constant offset over every quantization group.
   - Per channel keys (KIVI) are immune.
   - Centering (subtract the per channel mean, which costs almost nothing) is
     the direct fix. *(results pending)*
   - Keeping the first and last layers in bf16 also works (900x lower KL for
     5% more memory).
5. Eviction: H2O < SnapKV < StreamingLLM on continuation KL, consistent across
   models and context lengths. Every eviction method has a heavy tail (max KL
   10-28).
6. Tiered caches: placement decides quality, not just latency. *(pending)*

## Sections

1. Intro
2. Setup: teacher forced KL, metrics, models (7 families), data
3. Quantization across families (table: model x method)
4. Per layer sensitivity and the constant channel mechanism
5. Fixes: skip layers, per channel, centering, rotation (and why it fails)
6. Eviction under the same lens
7. Tiered KV chains: quality vs memory vs restore latency
8. Do cheap metrics predict downstream ones (flips, needle, LongBench)
9. Related work (docs/literature.md)
10. Limitations: base models only so far, teacher forced continuation, no
    fused kernels (latency of the quantized attention itself not measured)

## Still to do for a full paper

- Instruct models and downstream tasks (flips on MMLU, needle, LongBench
  subset)
- Llama-3.1-8B once the HF license is accepted
- Decode time eviction and PyramidKV
- Low rank (Palu style)
- Proper statistics: confidence intervals over samples (bootstrap) for every
  table
