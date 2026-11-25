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
     the direct fix: Qwen2.5-7B int4 4.84 -> 0.0034 at the same memory, and
     Hadamard + centering 0.0022. But centering hurts models without the
     bias (1.1-3.5x), so the recipe is: center where a constant channel
     exists (cheap to detect), Hadamard elsewhere.
   - Keeping the first and last layers in bf16 also works (900x lower KL for
     5% more memory).
5. Eviction: H2O <= SnapKV < StreamingLLM on continuation KL (H2O
   significantly ahead on 6 of 7 models, tied on Granite). Every eviction method has a heavy tail (max KL
   10-28).
6. Tiered caches: placement decides quality, not just latency.
   - Uniform 4 bit beats bf16/4/2 bit precision chains at the same memory
     (5-7x lower KL). Hierarchies only pay off below that budget, and there
     quantizing cold blocks beats dropping them.
   - Attention based placement needs per query normalization. Raw
     accumulated attention drops recent blocks and is 4-10x worse than
     recency. Normalized, it beats recency by 10-25%.
   - Restoring from pinned CPU is ~18x faster than recomputing at 32k on an
     H100. Compressed disk restores beat recomputing at 8k+ (disk numbers
     still preliminary).
7. Downstream (instruct models): the int4 collapse is a real failure (0/120
   passkeys, -27 F1 on QA for Qwen2.5) and centering removes it, but MMLU
   barely notices (-1.6 points). SnapKV beats H2O on retrieval and QA when
   the question is at the end, reversing the plain-text KL ranking. KL
   ranks QA damage well (Spearman ~0.85) and retrieval poorly (~0.6), so
   KL plus flips plus one retrieval task is the minimum honest report.
8. Low rank: keys are low rank, values are not. With sinks kept exact and
   pre-RoPE centered PCA, low rank + 4 bit latents is the best point near
   0.2 memory (about 2x lower KL than KIVI-2). The same k_proj bias that
   breaks int4 also breaks low rank 4 bit latents. PyramidKV loses to
   uniform budgets on continuation; merging and decode-time eviction give
   at most 15%.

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
Every claim in the paper should cite a bootstrap CI by book
(scripts/tables.py sig). Perplexity deltas are not significant for 4 bit
methods, which is itself a point for the intro.

10. Limitations: 7-8B models only, one prompt format per task, teacher forced continuation, no
    fused kernels (latency of the quantized attention itself not measured)

## Still to do for a full paper

- Llama-3.1-8B once the HF license is accepted
- PyramidKV and low rank on QA / needle (only continuation so far)
- CIs for the tier table and a paired test for score_norm vs recency
- A detector for the constant key channel, so centering is switched on
  only where it helps
