# Where KV cache compression breaks: a divergence based look at quantization, eviction, low rank and tiered caches

*Working notes behind the paper. The LaTeX version, with figures, is
docs/paper/main.tex (built PDF: docs/paper/main.pdf). Numbers come from
`results/` through `scripts/tables.py`, `scripts/tables_methods.py`,
`scripts/downstream_tables.py`, `scripts/latency_tables.py` and
`scripts/figures.py`. Brackets are 95% bootstrap CIs over samples
(resampled by book where noted).*

## Abstract

KV cache compression is usually judged by perplexity or by accuracy on a
benchmark. Both average away most of what changes. We put four families of
methods (quantization, eviction, low rank projection and tiered GPU / CPU /
disk chains) on one teacher forced harness that measures, per token, the KL
divergence between the compressed and the uncompressed model, and we check
the results against retrieval, long document QA and multiple choice on
instruct models. Across seven 7-8B model families, and a size ladder from
0.5B to 72B, we find:

1. Plain per token 4 bit keys are fine on most models and collapse on
   some (Qwen2-7B, Qwen2.5 up to 7B: KL 0.6-5.4, 0 of 120 passkeys found).
   The cause is a key channel that is nearly constant across tokens
   (|mean|/std about 300-400), coming from a large k_proj bias, at the
   first and last layer. Having a k_proj bias is not enough: Qwen2.5-14B,
   32B and 72B have one, but it is small (largest entry 22 or less vs
   90-320), no channel is near constant, and int4 works (KL 0.002-0.003).
   The constant channel predicts the outcome on all 12 models we measured.
   Attention ignores a constant key offset, but per token quantization
   spends its whole range on it. Layer 0 alone carries 98% of the damage.
   Subtracting the per channel mean before quantizing fixes it at no memory
   cost (4.84 -> 0.0033), and rotation (Hadamard) on its own makes it worse.
   Centering the values, or centering models without the bias, hurts, so
   we center keys only and only in heads where the channel is detected
   (|mean|/std > 50). With Hadamard rotation this automatic rule is never
   significantly worse than the best hand picked int4 recipe on 7 models
   and 3 datasets.
2. Multiple choice accuracy hides this broken cache (-1.6 MMLU points), and
   perplexity cannot tell a good 4 bit cache from bf16 at 128 samples (the
   PPL change CI includes 0 for int8 on 6 of 7 models).
3. KL ranks eviction methods differently from retrieval. H2O is ahead of
   SnapKV on continuation KL on 6 of 7 models, but SnapKV finds every
   passkey at 12.5% budget while H2O finds 0-10%.
4. In a tiered cache, placement decides quality, not just latency: uniform
   4 bit beats the best bf16 / 4 / 2 bit chain at the same memory by
   4.3-6.2x, raw accumulated attention is a bad placement score (biased
   toward old tokens, up to 8.7x worse than recency) and needs per query
   normalization, and restoring compressed blocks from pinned CPU is
   18-39x faster than recomputing a 32k prefill.

## 1. Introduction

A KV cache stores, for every past token and every layer, the key and value
vectors that attention reads. At 32k tokens of an 8B model it is 4.6 GB in
bf16, so serving systems compress it (quantization, eviction, low rank) or
move it down a chain of memories (GPU HBM, pinned CPU memory, local disk) and
bring it back when a session resumes.

Papers on each family tend to report the metric their method looks good on,
on the models they picked. That makes it hard to answer simple questions.
Does 4 bit work on any model? Which eviction method should you use? Is a
cache hierarchy with bf16 at the top and 2 bit at the bottom a good idea?

We take one measurement, applied the same way to everything: the
per token KL divergence between the next token distributions of the
compressed and the uncompressed model, on the same text, teacher forced.
KL is zero only if nothing changed, it is sensitive to changes that do not
flip the top token, and it can be split by token, position, layer and
sample. We report its mean with bootstrap CIs, its tails, top-1 agreement,
and we check how well it predicts downstream task changes.

Contributions:

- A harness and code base (`src/kvlab`) that runs quantization, eviction,
  low rank and tiered chains on HF transformers with real packed bytes and
  real restore latencies.
- The constant key channel mechanism behind the per token int4 collapse
  on Qwen2 / Qwen2.5 (up to 7B), checked on a size ladder up to 72B, a per
  layer analysis, and a free fix (automatic key centering).
- Evidence that perplexity and multiple choice accuracy miss failures that
  KL and generation tasks catch, and that KL ranks eviction methods
  differently from retrieval.
- A quality and latency study of tiered KV chains, including why raw
  attention scores misplace blocks.

## 2. Setup

**Models.** Base models in bf16: Qwen2-7B, Qwen2.5-7B, Qwen3-8B (the
released post-trained hybrid checkpoint), Mistral-7B-v0.3, OLMo-2-1124-7B,
Falcon3-7B-Base, Granite-3.3-8B-base. Two of them (Qwen2, Qwen2.5) have a
bias on k_proj; Qwen3 and OLMo-2 have QK-norm. Downstream tasks use
Qwen2.5-7B-Instruct, Qwen3-8B (thinking off) and Mistral-7B-Instruct-v0.3.

**Harness.** For each sample we prefill a context of C tokens (2048 or 8192)
and copy the cache. The method is applied to the cached post-RoPE K/V
tensors. Then we score the next 256 tokens of the real text with both caches,
using explicit positions so that eviction does not shift RoPE. The 256
continuation tokens themselves stay in bf16. We record per token KL(base ||
method), top-1 agreement and NLL.

**Data.** PG-19 test (the main set), WikiText-103 test and Python code
(codeparrot-clean-valid). Samples are spread evenly over all 20 PG-19 books
used (`--spread`). An early version took the first chunks of the text, so
all samples came from 3 books; rerunning with spread samples changed no
verdict, but the CIs below are resampled by book.

**Statistics.** 128 samples per cell unless noted. CIs resample samples (or
books), not tokens, since tokens in one sample are not independent. A vs B
comparisons are paired on the same samples (`kvlab.metrics.stats.paired`).
About 360 comparisons were run, so ratios between 0.9 and 1.1 that come out
"significant" should be read as fragile.

**Memory.** Bytes of the stored cache, including scales, zeros and residual
windows, divided by the bf16 cache.

## 3. Quantization across families

Mean KL [95% CI], 2048 context, PG-19 (`tables.py quant`):

| method | mem | Falcon3 | Mistral | OLMo-2 | Qwen2 | Qwen2.5 | Qwen3 | Granite |
|---|---|---|---|---|---|---|---|---|
| int8 per token | 0.52 | 0.00020 | 0.00032 | 0.00019 | 0.00063 | 0.00090 | 0.00098 | 0.00073 |
| int4 per token | 0.31 | 0.0015 | 0.0020 | 0.0015 | **3.98** [3.89, 4.07] | **4.84** [4.75, 4.94] | 0.011 | 0.0070 |
| int4 centered | 0.31 | 0.0014 | 0.0069 | 0.0018 | 0.0029 | 0.0033 | 0.013 | 0.012 |
| Hadamard int4 | 0.31 | 0.00094 | 0.0014 | 0.0016 | 5.40 | 5.35 | 0.0052 | 0.0039 |
| Hadamard int4 centered | 0.31 | 0.00085 | 0.0027 | 0.0015 | 0.0019 | 0.0021 | 0.0058 | 0.0064 |
| KIVI-4 | 0.36 | 0.00065 | 0.0011 | 0.00071 | 0.0012 | 0.0014 | 0.0019 | 0.0017 |
| KIVI-2 | 0.24 | 0.015 | 0.024 | 0.035 | 0.022 | 0.024 | 0.037 | 0.029 |
| Hadamard int2 centered | 0.19 | 0.023 | 0.081 | 0.063 | 0.067 | 0.074 | 0.15 | 0.17 |

Observations:

- Per token int4 is fine on five families and collapses on exactly the two
  whose 7B models have a large k_proj bias (section 4.1 shows the bias
  alone is not the cause). The collapse is the same on WikiText-103 and code,
  and on the instruct version of Qwen2.5 (5.48).
- Per channel keys (KIVI) never collapse and are the best 4 bit option on
  every model, at a bit more memory (the 128 token bf16 residual window).
- Hadamard rotation helps the models without the bias (1.5-2.2x lower KL
  on Falcon, Mistral, Qwen3, Granite; neutral on OLMo-2) and makes the bias
  models worse.

## 4. The constant key channel

Per layer sensitivity: quantize keys to int4 in one layer only, everything
else bf16 (`tables.py layers`, 128 samples for Qwen2.5 and Qwen3):

| model | all layers | layer 0 only | last layer only | worst other layer |
|---|---|---|---|---|
| Qwen2.5-7B | 4.84 [4.75, 4.94] | 4.75 [4.65, 4.84] | 0.139 | 0.0035 (L1) |
| Qwen2-7B | 4.03 | 4.02 | 0.092 | 0.0019 (L1) |
| Qwen3-8B | 0.011 | 0.0027 | 0.00071 | 0.0033 (L5) |

On Qwen2.5 layer 0 alone is 98% of the all layer KL and 1370x [1250, 1520]
the worst middle layer. On Qwen3 no layer stands out (layer 0 vs layer 5 is
not significant).

Key structure at the extreme layers (`tables.py outliers`). "const" is
|mean| / std across tokens of the most constant channel; "eff err" is the
int4 error measured only on the part of the key that varies across tokens,
relative to its size:

| model | k bias | L0 const | L0 eff err (per token / per channel / Hadamard) | last const |
|---|---|---|---|---|
| Qwen2-7B | yes | 398 | 1.94 / 0.06 / 1.33 | 258 |
| Qwen2.5-7B | yes | 332 | 1.93 / 0.06 / 1.42 | 276 |
| Qwen3-8B | no | 7 | 0.36 / 0.06 / 0.22 | 6 |
| Mistral-7B | no | 0 | 0.14 / 0.05 / 0.12 | 8 |
| others | no | 0-18 | 0.11-0.16 / 0.06 / 0.09-0.12 | 3-18 |

The mechanism. Softmax over q·k is unchanged if every key gets the same
offset c, since q·(k + c) adds the same q·c to every logit. A channel that
is almost constant across tokens is such an offset, so attention does not
depend on it. But a per token quantizer sees it as the largest entry in
each key, so it sets the step size from it, and the token varying part
gets almost no levels. Measured on that varying part, the int4 error is
1.9x the signal on layer 0 of the bias models and 0.11-0.16x elsewhere.
Per channel quantization is immune because the constant channel gets its
own scale. A rotation spreads the offset over every channel of each group,
so every group's range is now set by it, which is why Hadamard alone makes
these models worse.

The fixes follow directly:

- **Centering**: subtract the per channel mean over the cached tokens
  before quantizing, store the mean (one vector per layer and head), add
  it back after. 4.84 -> 0.0033 on Qwen2.5 and 3.98 -> 0.0029 on Qwen2, at
  the same memory, on every dataset (1250-1750x).
- **Hadamard + centering**: 0.0021 on Qwen2.5, better than centering alone
  on all 7 models and 3 datasets (21 of 21 cells).
- **Skip the first and last layer** (keep them bf16): 0.0053 at 0.35
  memory.

Centering is not free on the other models: centering keys and values is
1.1-3.5x worse than plain per token int4 on Mistral, Qwen3 and Granite
(significant on every dataset), and plain Hadamard beats Hadamard +
centering by 1.6-3.6x on Mistral and Granite. Much of that cost comes from
the values: centering keys only beats centering both in 81 of 84 cells and
is never worse. No value channel is close to constant (the largest V
statistic on any model is 19).

**Automatic centering.** Per KV head, compute the largest |mean|/std of
any key channel over the prefill tokens, before any rotation, and center
that head's keys only if it is above 50. On the bias models this picks all
heads of layer 0, a quarter to half of the heads in layers 1 and 3, and a
quarter of the last layer. On the other five models it never fires; their
largest statistic on any dataset is 32, against 270-630 at layer 0 of the
bias models. Compared with the better of plain and centered per model and
dataset (21 cells, paired by book):

| recipe | better / not sig. / worse |
|---|---|
| Hadamard int4 + auto | 5 / 16 / 0 |
| int4 + auto | 1 / 16 / 4 |
| int2 + auto | 0 / 9 / 12 |
| Hadamard int2 + auto | 0 / 12 / 9 |

Hadamard int4 with automatic centering is never significantly worse than
the best int4 recipe we found by hand, and 9-14% better on the bias
models. At 2 bits the rule breaks: centering helps Qwen3 a lot (Hadamard
int2 0.145 vs 1.40) although its statistic is only 18, and it makes
Mistral 2.8x worse at a statistic of 20. So at 2 bits the constant channel
is not the only thing centering fixes, and a threshold on this statistic
cannot decide it. The threshold was chosen on the same 7 models.

### 4.1 Does it hold for bigger models?

Same harness, 128 spread samples, PG-19, 2k context (docs/findings/scale.md;
72B in bf16 over two H100s):

| method | Qwen2.5-7B | 14B | 32B | 72B |
|---|---|---|---|---|
| int4 per token | 4.89 [4.77, 5.01] | 0.0033 [0.0030, 0.0037] | 0.0020 [0.0019, 0.0022] | 0.0018 [0.0016, 0.0020] |
| Hadamard int4 | 5.42 | 0.0021 | 0.0016 | 0.0014 |
| KIVI-4 | 0.0014 | 0.0015 | 0.0011 | 0.0011 |
| layer 0 const (|mean|/std) | 332 | 0-22 | 0-22 | 0-22 |
| largest k_proj bias entry, layer 0 | 90-320 | <= 22 | <= 22 | <= 22 |

All Qwen2.5 checkpoints up to 7B (0.5B, 1.5B, 3B, 7B) have a large key
bias and collapse (KL 0.6-5.4); from 14B up the bias is small and nothing
collapses. So the right statement is not "models with a k_proj bias
collapse" but "models with a near constant key channel collapse", and in
this family a large bias is what produces that channel. With no channel to
remove, the consequences flip as the mechanism predicts: centering now
costs 1.2-2.7x, Hadamard alone now helps (0.65-0.78x), and the per layer
profile is flat (worst layer 1.3-1.7x the median, no layer 0 spike). KIVI
is fine at every size. The automatic rule from section 4 does not fire on
these models, which is the right call.

One new failure: on 72B, centering the values at 2 bits breaks the cache
(values only int2 goes from 0.0026 to 0.52 KL), while centering the keys
still helps (0.135 to 0.051). Together with the 7B results this makes
keys only the default for any centering. We do not know yet why value
centering hurts; attention sinks are our guess.

The scale ladder is one family. Another family with a large key bias at
scale could still collapse.

## 5. Eviction under the same lens

25% budget, 2048 context, mean KL [CI]:

| method | Falcon3 | Mistral | OLMo-2 | Qwen2 | Qwen2.5 | Qwen3 | Granite |
|---|---|---|---|---|---|---|---|
| StreamingLLM | 0.081 | 0.127 | 0.097 | 0.065 | 0.064 | 0.086 | 0.053 |
| SnapKV | 0.038 | 0.037 | 0.043 | 0.048 | 0.046 | 0.060 | 0.032 |
| H2O | 0.028 | 0.023 | 0.033 | 0.029 | 0.030 | 0.034 | 0.029 |

Paired, by book, on spread PG-19: H2O beats SnapKV on 6 of 7 models (ratio
0.65-0.80; tied on Granite), both beat StreamingLLM on all 7. The same
holds on Qwen2.5-14B/32B/72B, Mistral-Small-24B and Qwen3-14B (H2O /
SnapKV 0.67-0.82, SnapKV / StreamingLLM 0.43-0.47), and within Qwen2.5 the
gap to StreamingLLM widens with size (H2O / StreamingLLM 0.40, 0.38, 0.35,
0.29 from 7B to 72B). The same
order holds at 8k in all 8 (model, budget) cells. Eviction CIs are 3-4x
wider than quantization CIs: eviction damage is concentrated in a few
samples.

At similar memory (0.24 vs 0.25), KIVI-2 against H2O is a tie or a win for
KIVI-2 on KL (3 of 7 significant), but top-1 agreement favours H2O on 4-6 of
7 models. Which one "wins" depends on the metric.

Tails. Eviction and quantization fail differently. The worst quantization
tokens (KL 0.1-3.7) are tokens where the baseline was already unsure.
The worst eviction tokens are confident baseline predictions that change,
mostly pieces of rare names first mentioned 2k-7k tokens earlier and
mentioned once; H2O keeps names that recur. The largest single KL values
in the whole study (25-33 on Qwen3-8B) are one unstable token inside a
"* * * * *" section break where the bf16 model itself is wrong; even 5%
Gaussian noise on the keys gives KL 31 there. Max KL is therefore a poor
summary; we report counts of tokens above KL 1 and 5 and a noise control
(docs/findings/tails.md).

## 6. Low rank, PyramidKV, merging, decode time eviction

Qwen2.5-7B, Qwen3-8B, Mistral-7B, 8k context, 64 samples
(docs/findings/methods.md):

| method | mem | Qwen2.5 | Qwen3 | Mistral |
|---|---|---|---|---|
| KIVI-4 | 0.32 | 0.0015 | 0.0036 | 0.0012 |
| KIVI-2 | 0.20 | 0.030 | 0.039 | 0.027 |
| low rank 50%, plain PCA, 4 sinks exact | 0.53 | 0.025 | 0.040 | 0.040 |
| low rank 50%, best recipe | 0.53 | 0.012 | 0.018 | 0.013 |
| low rank 50%, best recipe + 4 bit latents | 0.19 | 0.013 | 0.020 | 0.014 |
| H2O 25% | 0.25 | 0.030 | 0.035 | 0.019 |
| H2O + merge 25% | 0.25 | 0.028 | 0.031 | 0.016 |
| SnapKV 25% | 0.25 | 0.040 | 0.047 | 0.033 |
| PyramidKV 25% | 0.25 | 0.091 | 0.080 | 0.047 |

(Best recipe: pre-RoPE centered PCA per group of 4 KV heads, joint K/V rank
allocation, first 4 tokens and the 16 most attended tokens kept exact.
Memory includes one fp16 copy of the basis.)

- Keys are far more low rank than values, the opposite of quantization,
  where keys are the hard part: K at 50% rank costs KL 0.002-0.009, V at
  50% costs 0.022-0.052.
- Attention sinks decide whether low rank works. Keeping the first 4
  tokens exact cuts KL 2-9x. On Mistral there are secondary sinks (the
  first "." or "," and the first newline); without them centered PCA
  fails on 13 of 64 samples.
- The constant channel shows up here too: on Qwen2.5, 4 bit latents of
  plain PCA collapse (0.59) until centered or rotated.
- Around 0.2 memory, low rank + 4 bit latents is the best point measured,
  about 2x lower KL than KIVI-2. Above 0.3, 4 bit quantization wins.
- PyramidKV (smaller budgets in upper layers) is worse than a uniform
  budget in every cell, by 15-130%, on continuation. It was designed for
  prompts ending in a question, which we have not tested it on.
- Merging near duplicates with a log(n) logit bias beats dropping them in
  all 12 cells (3-16%); evicting during decoding beats prefill-only
  eviction only when the generated text is long relative to the budget.
  Within a family, refinements move KL by at most 15%; the family moves it
  2-100x.

## 7. Tiered KV chains

A tiered store cuts the context into 64 token blocks. Each block lives in
one tier with a device (GPU, pinned CPU, disk) and a codec (bf16, int8,
KIVI-4, KIVI-2, drop). Blocks only move down, and a lossy codec decides the
quality at demotion time. A policy decides which blocks go where: recency
(sinks and newest blocks on top), raw accumulated attention, or attention
normalized by the number of queries that could have attended to the block.

Quality, 8k context (an early 64 sample run; the 128 sample spread reruns
with paired tests are in docs/findings/autocenter_tiers.md and change the
numbers but not the order; Qwen3 all-KIVI-4 drops to 0.0025 [0.0024,
0.0026] once the unstable token from section 5 is no longer in the
samples):

| chain | policy | mem | Qwen2.5 | Qwen3 |
|---|---|---|---|---|
| all CPU KIVI-4 | - | 0.30 | 0.0021 | 0.0046 |
| GPU bf16 10% > CPU KIVI-4 40% > disk KIVI-2 | recency | 0.31 | 0.015 | 0.022 |
| same | score_norm | 0.31 | 0.013 | 0.017 |
| same | raw score | 0.31 | 0.030 | 0.040 |
| GPU bf16 10% > CPU KIVI-4 40% > drop | recency | 0.22 | 0.032 | 0.043 |
| same | score_norm | 0.22 | 0.026 | 0.033 |
| same | raw score | 0.22 | 0.26 | 0.30 |
| GPU bf16 25% > drop | recency | 0.25 | 0.069 | 0.093 |

- At equal memory, uniform KIVI-4 beats the best precision chain by
  4.3-6.2x (Qwen2.5, Qwen3, Mistral, paired, 128 samples).
  Keeping a few blocks in bf16 does not pay for pushing the rest to 2 bit.
  Chains only start to make sense below the budget where uniform 4 bit
  fits, and there quantizing cold blocks beats dropping them.
- Raw accumulated attention is a bad placement score. Old blocks have been
  visible to more queries, so they collect more attention just by being
  old, and recent blocks get pushed down. It is 4.6-8.7x worse than
  recency on chains that drop cold blocks and 1.7-2.4x on chains with a 2
  bit cold tier. Divided by the number of queries that could attend to
  the block, it beats recency in 11 of 12 (model, chain) cells, by 18-23%
  when cold blocks are dropped and 1-13% when they are kept at 2 bit. The same old-token bias explains
  H2O's retrieval failures in section 8.

Latency (Qwen3-8B, H100, O_DIRECT reads with 4 threads, compiled dequant,
1 new token; docs/findings/latency.md):

| | 8k | 32k |
|---|---|---|
| recompute prefill | 287 ms | 1532 ms |
| restore from pinned CPU, KIVI-4 | - | 39x faster than recompute |
| restore from disk, bf16 (4.6 GB at 32k) | - | 1.7x faster |
| restore from disk, KIVI-2 (0.8 GB at 32k) | 4.7x faster | 7.7x faster |

Restores from pinned CPU beat recompute from 1k tokens on the 8B model, and
compressed disk restores from 2k. On smaller models recompute is cheaper,
so break even moves out to 4k (1.5B) and 8k (0.5B). On disk, compression is
what makes the tier useful: compressed restores are 3-5x faster than bf16
ones at 16k-32k. Dequantization must be compiled or fused; the unfused
version costs more than the transfer.

## 8. Do cheap metrics predict downstream ones?

Instruct models, method applied to the prompt cache, greedy decoding
(docs/findings/downstream.md).

Passkey retrieval (4k-32k, 5 depths, n=120, baseline 1.00):

| method | Qwen2.5 | Qwen3 | Mistral |
|---|---|---|---|
| int4 per token | **0.00** | 1.00 | 1.00 |
| int4 centered | 1.00 | 0.99 | 1.00 |
| KIVI-2 | 0.99 | 1.00 | 1.00 |
| StreamingLLM 12.5% | 0.20 | 0.20 | 0.19 |
| SnapKV 12.5% | **1.00** | **1.00** | **1.00** |
| H2O 12.5% | 0.00 | 0.04 | 0.10 |

LongBench QA (hotpotqa, qasper, narrativeqa, 100 each), F1 change vs
baseline: int4 per token on Qwen2.5 -26.6 [-30.6, -22.8], centered -0.1;
SnapKV minus H2O over 900 paired examples +1.7 [+0.6, +2.8] at 25% and
+2.3 [+1.0, +3.6] at 12.5%.

MMLU 5-shot (n=500): int4 per token on Qwen2.5 loses only 1.6 points (4%
of answers flip), even though its KL is 4.3-6.1 at every prompt length we
tried. H2O at 12.5% flips 10-12% of answers.

- The collapse is a real failure on generation tasks and centering
  removes it. Multiple choice nearly hides it: one letter after a 5-shot
  pattern survives, free generation does not.
- SnapKV beats H2O when the question comes at the end of the prompt,
  reversing the continuation KL ranking. H2O keeps the start and the
  recent window and loses the middle, where the needle is.
- Spearman correlation between PG-19 KL and the task drop is 0.81-0.86 for
  QA, 0.54-0.66 for passkey, 0.53-0.74 for MMLU accuracy. KL on the
  answer distribution ranks the MMLU flip rate at 0.91-0.97, and flips catch
  changes that accuracy hides (several methods have no accuracy change but
  3-5% flips).
- Perplexity: at 128 samples the PPL change CI includes 0 for int8 on 6 of
  7 models and for KIVI-4 on 5 of 7, while their KL is clearly above 0.
  At 14B-72B the same: int8 includes 0 on 4 of 4 models, KIVI-4 on 3 of 5.

Our reading: report continuation KL (mean, CI, counts above thresholds),
flip rate, and at least one retrieval task in which the question comes
last. No single one of these is enough.

## 9. Related work

See docs/literature.md. Closest in spirit: *Accuracy is Not All You Need*
(Dutta et al. 2024), which argues for KL and flips over accuracy for
compressed models, and recent KV compression benchmarks (KVDiagnosis,
*Rethinking KV Cache Compression*, *Hold Onto That Thought*). Quantization:
KIVI, KVQuant (per channel pre-RoPE keys, which already avoids our failure
mode), rotation methods (QuaRot-style Hadamard, TurboQuant). Eviction:
StreamingLLM, H2O, SnapKV, PyramidKV, D2O style merging. Low rank: Palu,
MLA conversion (TransMLA). Tiers: CachedAttention, LMCache, SGLang HiCache,
Mooncake, Tutti, *Where Should the KV Cache Live?*.

What we have not seen elsewhere: the constant key channel explanation for
per token key quantization failing on bias models (and its consequence
that rotation hurts there), the quality side of tier placement (precision
chains vs uniform codecs, and the old-token bias of raw attention scores),
and one harness covering all four families with CIs.

## 10. Limitations

- KL on seven 7-8B families plus a size ladder (Qwen2.5 0.5B-72B,
  Mistral-Small-24B, Qwen3-14B) at 2k context; downstream tasks only on
  three 7-8B instruct models. No Llama (license), no MoE, no MLA. The
  scale result rests on one family.
- Teacher forced continuation on books, Wikipedia and code. Methods are
  applied once to the prefill; continuation tokens stay bf16 except in the
  decode time eviction runs.
- Fake quantization (quantize then dequantize) for the KL numbers; real
  packed bytes for the tier store and latency. We do not time attention over
  quantized keys, so the cost of dequantizing inside attention is not
  measured.
- Latency is from one shared cloud box; the disk is a virtio device whose
  backing we cannot see.
- One prompt format per downstream task, 100-500 examples per task, the easy
  passkey variant (single needle, baselines at 100%).
- About 360 statistical comparisons; no multiple testing correction.
