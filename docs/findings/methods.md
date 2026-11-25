# Findings: low rank, PyramidKV, merging, decode time eviction

These are the method families that were missing from the journal so far, run
in the same KL harness as the quantization and eviction results, so all of
them can be compared on one footing.

Setup for everything below unless noted: base models in bf16 (Qwen2.5-7B,
Qwen3-8B, Mistral-7B-v0.3), PG-19 test books, 64 samples x 256 scored
continuation tokens, contexts 2048 and 8192, one H100. Same samples as the
earlier journal runs, so the baseline rows (KIVI, int4 centered, H2O, SnapKV,
StreamingLLM) match the journal numbers. Tables are generated with
`python scripts/tables_methods.py main|lowrank|pyramid|merge|decode|decode_long`
(the newest 64 sample file wins for each model, context and method).

Memory (mem) is KV bytes divided by the bf16 cache of the same context. For
low rank it includes one fp16 copy of the reconstruction basis per layer and
head group, which is really a weight shared by the whole batch and not
per sequence state. Without it the 50% configs are at exactly 0.50; with it
they are at 0.63 (2k) and 0.53 (8k), since the basis is a fixed cost. Both
numbers are in the tables.

## How the methods are implemented

- **Low rank** (`src/kvlab/caches/lowrank.py`). Per layer, KV heads are split
  into groups of 4 (Palu's G-LRD; Qwen2.5-7B has only 4 KV heads so its group
  is the whole layer). The concatenated group vectors are projected onto the
  top r eigenvectors of K^T K (or V^T V) from 16 calibration sequences of 2048
  tokens taken from the end of the PG-19 text, disjoint from the eval
  samples. That is the data version of Palu's whitened SVD of the projection
  weights: both look for the rank r subspace with the smallest
  reconstruction error on real activations. The latent is stored in 16 bit
  (or quantized, see below), reconstructed, and the result goes into the
  normal attention.
- **Keys and RoPE.** The HF cache holds post-RoPE keys. RoPE is an exact
  rotation per position, so we undo it on the cached keys (positions
  0..S-1), project the pre-RoPE key, reconstruct and rotate back. This is
  what Palu does and needs no hook on k_proj, and on Qwen3 it gives the key
  after k_norm, which is the right pre-RoPE quantity. rope=post does the PCA
  on post-RoPE keys instead, for comparison. Full rank round trip gives KL
  8e-5 (bf16 rounding in the extra rotation).
- **Rank allocation.** uniform: the same rank everywhere. energy: greedy
  allocation of rank (16 dims at a time) to the layer and group whose
  relative reconstruction error on the calibration data drops the most, with
  K and V budgets kept separate. joint: the same, but K and V share one
  budget, so the allocator also decides the K/V split.
- **Latent quantization**: per token, groups of 32 latent dims, 4 bit
  asymmetric with fp16 scale and zero, optionally after a Hadamard rotation
  within each group.
- **PyramidKV** (`src/kvlab/caches/pyramid.py`). HF uses one attention mask
  for all layers, so layers cannot simply hold different numbers of tokens.
  Instead every layer keeps its full physical cache, and evicted slots get a
  -inf bias inside the registered "kvlab" attention function
  (`scoring.KEY_BIAS`, passed to SDPA through its `position_bias` argument).
  That is exactly equivalent to dropping them. Memory is counted from the
  kept slots. Budget schedule as in the reference code: with average budget
  B and window w, the selected part goes linearly from (B-w)*2 - (B-w)/beta
  at layer 0 to (B-w)/beta at the top. Selection inside a layer is SnapKV
  (default) or H2O. The schedule's integer steps make the real average 0 to
  5% above B, which is visible in the mem column.
- **Merging** (`src/kvlab/caches/merge.py`). Select like H2O, then fold each
  evicted token into the kept token with the most similar key (cosine of mean
  centered keys, per KV head) if the similarity is at least thr. mode=avg is
  close to D2O: attention weighted average of keys and values. mode=bias
  keeps the kept key, averages the values of the cluster and adds a log(n)
  logit bias for a cluster of n tokens (exact if the merged keys were
  identical to the kept one; there is a unit test for that case).
- **Decode time eviction** (`src/kvlab/eval/decode.py`). The continuation is
  fed one token at a time. All methods of a sample run as rows of one batch
  (row 0 is the full cache), using the same per layer key bias to hide
  evicted slots, and the attention function hands back the probabilities of
  every new query. Prefill only rows choose once and keep every new token, so
  their cache grows from B to B+256. decode=1 rows hold the cache at B per KV
  head at every step: StreamingLLM rolls its window, H2O adds every decode
  query's attention to the prefill scores and evicts the lowest outside its
  recent window, SnapKV keeps a sliding window of the last 32 queries'
  attention (max pooled) and evicts the lowest outside that window. Its
  window starts with the prefill window, approximated by its average because
  the prefill recorder only keeps sums.

Validation: `uv run pytest -q` covers full rank low rank == identity, undo
RoPE == k_proj output, PyramidKV beta=1 == SnapKV and == H2O (with H2O
selection), decode path == batched forward, masked prefill only rows ==
physical eviction in kl.py, and budgets held at every decode step. On the
real models PyramidKV with beta=1 matches SnapKV to the third digit in every
cell (e.g. Qwen2.5-7B 2k 25%: 0.03939 vs 0.03944; the small gap is the
different SDPA kernel with a float mask). The token by token baseline
differs from the batched one by KL 3e-4 to 9e-4 (bf16 kernel differences),
which is the noise floor of the decode tables.

LOWRANK_PLACEHOLDER

## PyramidKV: per layer budgets make things worse here

Window w=32 for SnapKV selection, the H2O recent window (B/2) for H2O
selection. beta=1 must reproduce SnapKV.
Mean KL at 25% of the context

| method | Qwen2.5 2k | Qwen2.5 8k | Qwen3 2k | Qwen3 8k | Mistral 2k | Mistral 8k |
|---|---|---|---|---|---|---|
| SnapKV (uniform) | 0.039 | 0.040 | 0.053 | 0.047 | 0.038 | 0.033 |
| PyramidKV beta=1 | 0.039 | 0.040 | 0.053 | 0.047 | 0.038 | 0.033 |
| PyramidKV beta=2 | 0.047 | 0.053 | 0.057 | 0.055 | 0.039 | 0.035 |
| PyramidKV beta=20 | 0.069 | 0.091 | 0.079 | 0.080 | 0.049 | 0.047 |
| inverted beta=0.8 | 0.037 | 0.037 | 0.052 | 0.046 | 0.038 | 0.032 |
| inverted beta=0.667 | 0.036 | 0.036 | 0.053 | 0.046 | 0.039 | 0.034 |
| H2O (uniform) | 0.031 | 0.030 | 0.033 | 0.035 | 0.025 | 0.019 |
| H2O select, beta=2 | 0.035 | 0.035 | 0.034 | 0.038 | 0.025 | 0.019 |
| H2O select, beta=20 | 0.045 | 0.047 | 0.037 | 0.044 | 0.027 | 0.021 |
| H2O select, inverted 0.8 | 0.030 | 0.029 | 0.033 | 0.033 | 0.025 | 0.019 |
| H2O select, inverted 0.667 | 0.028 | 0.028 | 0.032 | 0.032 | 0.025 | 0.019 |

Mean KL at 12.5% of the context

| method | Qwen2.5 2k | Qwen2.5 8k | Qwen3 2k | Qwen3 8k | Mistral 2k | Mistral 8k |
|---|---|---|---|---|---|---|
| SnapKV (uniform) | 0.073 | 0.076 | 0.100 | 0.093 | 0.068 | 0.061 |
| PyramidKV beta=2 | 0.082 | 0.091 | 0.104 | 0.104 | 0.070 | 0.066 |
| PyramidKV beta=20 | 0.098 | 0.128 | 0.124 | 0.131 | 0.078 | 0.080 |
| inverted beta=0.8 | 0.067 | 0.072 | 0.094 | 0.090 | 0.067 | 0.061 |
| inverted beta=0.667 | 0.067 | 0.070 | 0.096 | 0.090 | 0.066 | 0.061 |
| H2O (uniform) | 0.061 | 0.060 | 0.073 | 0.071 | 0.049 | 0.044 |
| H2O select, beta=2 | 0.064 | 0.065 | 0.073 | 0.074 | 0.050 | 0.045 |
| H2O select, beta=20 | 0.079 | 0.080 | 0.076 | 0.082 | 0.051 | 0.048 |
| H2O select, inverted 0.8 | 0.057 | 0.056 | 0.071 | 0.069 | 0.049 | 0.043 |
| H2O select, inverted 0.667 | 0.056 | 0.055 | 0.070 | 0.069 | 0.047 | 0.044 |

- **The pyramid shape hurts in every cell.** With SnapKV selection, the
  paper's beta=20 raises mean KL by 15 to 130% over uniform budgets (Qwen2.5
  8k 25%: 0.040 -> 0.091). The mild version (beta=2) is in between. With H2O
  selection the damage is smaller (4 to 57%) but still there in all 12
  cells.
- **Turning it around helps a little on Qwen2.5 and not elsewhere.** beta <
  1 gives the upper layers more budget (beta=0.667: layer 0 gets half the
  average, the top layer 1.5x). On Qwen2.5-7B that is 7 to 10% better than
  uniform for both selection rules and both budgets. On Qwen3-8B it is 0 to
  8% better, on Mistral within noise. These configs use 0 to 5% more memory
  than uniform because of the schedule rounding, so the small gains are not
  clean wins.
- So on this task the lower layers do not need the bigger share. The
  PyramidKV paper measures LongBench QA, where the question at the end of the
  prompt focuses the upper layers' attention on a few tokens. In plain book
  continuation there is no such focus, and the upper layers seem to need a
  broad context as much as the lower ones. This is the same caveat as for
  SnapKV in the journal: a continuation KL test is not the setting these
  methods were designed for, and they need to be rerun on QA / retrieval
  before calling them bad. What the result does say is that the pyramid
  shape is not a free improvement that holds everywhere.

## Merging evicted tokens instead of dropping them

H2O selection (recent window B/2) in every row.
Mean KL at 25% of the context (max KL in the second table)

| method | Qwen2.5 2k | Qwen2.5 8k | Qwen3 2k | Qwen3 8k | Mistral 2k | Mistral 8k |
|---|---|---|---|---|---|---|
| H2O, drop | 0.031 | 0.030 | 0.033 | 0.035 | 0.025 | 0.019 |
| merge avg, thr 0 | 0.053 | 0.052 | 0.065 | 0.066 | 0.042 | 0.031 |
| merge avg, thr 0.8 | 0.031 | 0.031 | 0.034 | 0.037 | 0.026 | 0.019 |
| merge log(n) bias, thr 0.8 | 0.030 | 0.028 | 0.031 | 0.031 | 0.024 | 0.016 |

| method | Qwen2.5 2k | Qwen2.5 8k | Qwen3 2k | Qwen3 8k | Mistral 2k | Mistral 8k |
|---|---|---|---|---|---|---|
| H2O, drop (max) | 8.84 | 11.20 | 12.26 | 27.97 | 7.26 | 7.64 |
| merge log(n) bias, thr 0.8 (max) | 8.85 | 11.41 | 13.03 | 19.74 | 7.31 | 8.73 |

| method | Qwen2.5 2k | Qwen2.5 8k | Qwen3 2k | Qwen3 8k | Mistral 2k | Mistral 8k |
|---|---|---|---|---|---|---|
| fraction merged, thr 0.8 | 0.048 | 0.072 | 0.019 | 0.036 | 0.0052 | 0.012 |

Mean KL at 12.5% of the context (max KL in the second table)

| method | Qwen2.5 2k | Qwen2.5 8k | Qwen3 2k | Qwen3 8k | Mistral 2k | Mistral 8k |
|---|---|---|---|---|---|---|
| H2O, drop | 0.061 | 0.060 | 0.073 | 0.071 | 0.049 | 0.044 |
| merge avg, thr 0 | 0.118 | 0.125 | 0.144 | 0.150 | 0.104 | 0.080 |
| merge avg, thr 0.8 | 0.062 | 0.060 | 0.074 | 0.075 | 0.050 | 0.045 |
| merge log(n) bias, thr 0.8 | 0.059 | 0.055 | 0.070 | 0.068 | 0.047 | 0.040 |

| method | Qwen2.5 2k | Qwen2.5 8k | Qwen3 2k | Qwen3 8k | Mistral 2k | Mistral 8k |
|---|---|---|---|---|---|---|
| H2O, drop (max) | 8.84 | 10.16 | 13.84 | 27.35 | 8.54 | 7.31 |
| merge log(n) bias, thr 0.8 (max) | 8.79 | 10.23 | 13.69 | 27.54 | 8.32 | 7.25 |

| method | Qwen2.5 2k | Qwen2.5 8k | Qwen3 2k | Qwen3 8k | Mistral 2k | Mistral 8k |
|---|---|---|---|---|---|---|
| fraction merged, thr 0.8 | 0.033 | 0.036 | 0.0086 | 0.017 | 0.0032 | 0.0059 |

- **Merging everything into the nearest kept token is about 2x worse than
  dropping** (merge avg, thr 0: Qwen3-8B 2k 12.5% 0.144 vs 0.073). Averaging
  a kept token with many dissimilar ones moves its key, and the kept tokens
  are by construction the important ones.
- **Merging only near duplicates helps a little, consistently.** With
  thr=0.8 only 0 to 7% of the evicted tokens get merged. The log(n) bias
  version is better than plain dropping in all 12 cells, by 3 to 16% in mean
  KL (biggest: Mistral 8k 25% 0.019 -> 0.016, Qwen3 8k 25% 0.035 -> 0.031,
  where max KL also drops 28 -> 20). The plain weighted average at thr=0.8
  is within noise of dropping.
- Where the gain comes from: the bias gives the merged slot the attention
  mass of the tokens it absorbed. Without it (avg), the evicted tokens'
  attention mass gets spread over the remaining tokens, just like dropping.
- The effects are small next to the gap between families: at 25% memory
  merging gets H2O from 0.030 to 0.028 on Qwen2.5 8k, while KIVI-2 at 20%
  memory is at 0.030 and low rank + 4 bit at 19% is at LR_Q4_Q25_8K.

## Decode time eviction vs prefill only

32 samples x 256 decoded tokens per cell, one row per method in the same
batch. "prefill only, B" chooses B tokens once after prefill and keeps every
new token, so it ends at B + 256 and uses more memory on average.
"prefill only, B - 128" has the same mean cache size over the continuation
as "decode time, B", which holds B tokens per KV head at every step. So the
fair comparison is the second row against the third.

Mean KL, B = 25% of the context, 256 decoded tokens

| method | Qwen2.5 2k | Qwen2.5 8k | Qwen3 2k | Qwen3 8k | Mistral 2k | Mistral 8k |
|---|---|---|---|---|---|---|
| H2O, prefill only, B | 0.024 | 0.033 | 0.027 | 0.037 | 0.018 | 0.019 |
| H2O, prefill only, B - 128 | 0.034 | 0.036 | 0.042 | 0.039 | 0.026 | 0.020 |
| H2O, decode time, B | 0.031 | 0.034 | 0.037 | 0.039 | 0.023 | 0.021 |
| SnapKV, prefill only, B | 0.029 | 0.034 | 0.044 | 0.040 | 0.027 | 0.033 |
| SnapKV, prefill only, B - 128 | 0.040 | 0.036 | 0.059 | 0.045 | 0.036 | 0.035 |
| SnapKV, decode time, B | 0.037 | 0.036 | 0.051 | 0.042 | 0.033 | 0.035 |
| StreamingLLM, prefill only, B | 0.053 | 0.066 | 0.079 | 0.088 | 0.091 | 0.095 |
| StreamingLLM, prefill only, B - 128 | 0.066 | 0.072 | 0.098 | 0.095 | 0.112 | 0.097 |
| StreamingLLM, decode time, B | 0.065 | 0.072 | 0.094 | 0.094 | 0.107 | 0.096 |

Mean KL, B = 12.5% of the context, 256 decoded tokens

| method | Qwen2.5 2k | Qwen2.5 8k | Qwen3 2k | Qwen3 8k | Mistral 2k | Mistral 8k |
|---|---|---|---|---|---|---|
| H2O, prefill only, B | 0.050 | 0.062 | 0.065 | 0.071 | 0.037 | 0.046 |
| H2O, prefill only, B - 128 | 0.083 | 0.069 | 0.106 | 0.079 | 0.060 | 0.054 |
| H2O, decode time, B | 0.073 | 0.067 | 0.094 | 0.078 | 0.053 | 0.054 |
| SnapKV, prefill only, B | 0.058 | 0.069 | 0.084 | 0.082 | 0.049 | 0.057 |
| SnapKV, prefill only, B - 128 | 0.095 | 0.076 | 0.145 | 0.091 | 0.079 | 0.062 |
| SnapKV, decode time, B | 0.071 | 0.074 | 0.106 | 0.086 | 0.063 | 0.063 |
| StreamingLLM, prefill only, B | 0.086 | 0.097 | 0.128 | 0.125 | 0.129 | 0.118 |
| StreamingLLM, prefill only, B - 128 | 0.131 | 0.102 | 0.185 | 0.133 | 0.164 | 0.123 |
| StreamingLLM, decode time, B | 0.114 | 0.102 | 0.167 | 0.131 | 0.159 | 0.123 |

Longer continuation, 1024 decoded tokens, 8k context, 16 samples (equal mean
memory is now B - 512):

| method | Qwen3 8k, B=25% | Mistral 8k, B=25% | Qwen3 8k, B=12.5% | Mistral 8k, B=12.5% |
|---|---|---|---|---|
| H2O, prefill only, B | 0.024 | 0.022 | 0.049 | 0.041 |
| H2O, prefill only, B - 512 | 0.035 | 0.029 | 0.081 | 0.061 |
| H2O, decode time, B | 0.035 | 0.027 | 0.075 | 0.058 |
| SnapKV, prefill only, B | 0.037 | 0.038 | 0.067 | 0.057 |
| SnapKV, prefill only, B - 512 | 0.048 | 0.046 | 0.098 | 0.076 |
| SnapKV, decode time, B | 0.043 | 0.044 | 0.083 | 0.070 |
| StreamingLLM, prefill only, B | 0.057 | 0.130 | 0.083 | 0.152 |
| StreamingLLM, prefill only, B - 512 | 0.069 | 0.140 | 0.123 | 0.177 |
| StreamingLLM, decode time, B | 0.067 | 0.142 | 0.117 | 0.168 |

- **At equal mean memory, evicting during decoding is better, but only by
  as much as the decoded length matters next to the budget.** At 2k (B =
  512 or 256, 256 decoded tokens) decode time eviction beats prefill only at
  B - 128 in all 18 cells, by 1 to 27%. At 8k (B = 2048 or 1024) the two are
  within about 6% everywhere, in both directions, which is noise at 32
  samples. With 1024 decoded tokens at 8k the gap comes back: decode time is
  better in 10 of 12 cells (by up to 15%), equal in one and 1% worse in one
  (StreamingLLM).
- **SnapKV gains the most from running during decoding** (Qwen3 2k 12.5%:
  0.145 -> 0.106; Qwen3 8k 12.5% with 1024 tokens: 0.098 -> 0.083). Its
  sliding observation window follows what the current tokens attend to.
  H2O gains less: its accumulated score is dominated by the prefill sums, so
  the per step updates rarely change which old tokens survive, and most of
  its gain is from spending the budget evenly over time.
- **Neither catches up with prefill only at the full B**, which holds more
  tokens on average. If the extra memory is there, prefill only plus a
  growing cache is better; decode time eviction is the way to keep a hard
  cap.
- The ranking H2O < SnapKV < StreamingLLM is the same in the decode path.
- Noise floor: the token by token baseline differs from the batched one by
  mean KL 3e-4 (Mistral) to 9e-4 (Qwen3). The 2k gaps above are 10x that or
  more; the 8k gaps with 256 tokens are not.

## Everything on one footing

MAIN_PLACEHOLDER

## Caveats

- One task (PG-19 continuation, teacher forced). Score based eviction,
  SnapKV and PyramidKV in particular, are built for prompts that end with a
  question. Needle / QA runs are still missing.
- Only the prefill cache is compressed in kl.py: the 256 continuation tokens
  stay in bf16 for every method (as in the journal). For low rank that means
  new tokens are not projected; in a real Palu deployment they would be.
- Low rank calibration is 16 x 2048 tokens from PG-19 (the tail of the same
  text pool as the eval samples, but disjoint tokens). A different
  calibration domain would likely do worse.
- Low rank memory with the basis is per sequence at batch 1. In serving the
  basis is a weight and its cost is shared, so the latent only number is the
  relevant one there.
- Decode time runs use 32 samples (16 for the 1024 token runs), so
  differences under about 10% between decode tables are not reliable.
