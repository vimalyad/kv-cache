# Findings: low rank, PyramidKV, merging, decode time eviction

These are the method families that were missing from the journal so far, run
in the same KL harness as the quantization and eviction results, so all of
them can be compared on one footing.

Setup for everything below unless noted: base models in bf16 (Qwen2.5-7B,
Qwen3-8B, Mistral-7B-v0.3), PG-19 test books, 64 samples x 256 scored
continuation tokens, contexts 2048 and 8192, one H100. Same samples as the
earlier journal runs, so the baseline rows (KIVI, int4 centered, H2O, SnapKV,
StreamingLLM) match the journal numbers. Tables are generated with
`python scripts/tables_methods.py <name>`, with main, tails, lowrank_c,
pyramid_c, merge_c, decode_c, decode_long_c for the compact tables here and
lowrank, pyramid, merge, decode for the full per model ones with p99 / max /
top1 (the newest 64 sample file wins for each model, context and method).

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

## Low rank (Palu style)

Mean KL, 64 samples. Unless noted K and V both keep 50% of the dims (mem
0.50 without the basis, 0.63 / 0.53 with it at 2k / 8k). "plain" is PCA of
K^T K, "centered" PCA of the covariance with the calibration mean added back.
All rows after the first keep the first 4 tokens exact and fit the basis
without them. Full per model tables with p99 / max / top1:
`python scripts/tables_methods.py lowrank`.

Sinks and RoPE (50% K and V, uniform rank, plain PCA)

| method | Qwen2.5 2k | Qwen2.5 8k | Qwen3 2k | Qwen3 8k | Mistral 2k | Mistral 8k |
|---|---|---|---|---|---|---|
| no exact sinks | 0.070 | 0.069 | 0.245 | 0.247 | 0.072 | 0.075 |
| 4 exact sinks | 0.024 | 0.025 | 0.028 | 0.040 | 0.036 | 0.040 |
| 4 exact sinks, post-RoPE PCA | 0.036 | 0.154 | 0.051 | 0.181 | 0.044 | 0.143 |

Keys vs values (plain PCA, 4 sinks)

| method | Qwen2.5 2k | Qwen2.5 8k | Qwen3 2k | Qwen3 8k | Mistral 2k | Mistral 8k |
|---|---|---|---|---|---|---|
| K 50%, V full (mem 0.75) | 0.0020 | 0.0025 | 0.0037 | 0.0072 | 0.0064 | 0.0086 |
| K full, V 50% (mem 0.75) | 0.022 | 0.023 | 0.029 | 0.052 | 0.032 | 0.035 |
| K 25%, V full (mem 0.63) | 0.0077 | 0.011 | 0.013 | 0.019 | 0.017 | 0.022 |
| K full, V 25% (mem 0.63) | 0.075 | 0.086 | 0.096 | 0.140 | 0.094 | 0.111 |

Rank allocation and centering (50%, 4 sinks)

| method | Qwen2.5 2k | Qwen2.5 8k | Qwen3 2k | Qwen3 8k | Mistral 2k | Mistral 8k |
|---|---|---|---|---|---|---|
| uniform, plain | 0.024 | 0.025 | 0.028 | 0.040 | 0.036 | 0.040 |
| energy (K, V separate), plain | 0.032 | 0.042 | 0.029 | 0.044 | 0.033 | 0.038 |
| joint, plain | 0.025 | 0.040 | 0.020 | 0.028 | 0.024 | 0.031 |
| uniform, centered | 0.024 | 0.025 | 0.028 | 0.045 | 0.327 | 0.370 |
| joint, centered | 0.011 | 0.013 | 0.015 | 0.023 | 0.198 | 0.202 |
| joint, plain, per head (group=1) | 0.034 | 0.048 | 0.043 | 0.064 | 0.051 | 0.073 |
| joint, plain, post-RoPE | 0.057 | 0.211 | 0.047 | 0.231 | 0.048 | 0.166 |

Plus the 16 most attended tokens exact

| method | Qwen2.5 2k | Qwen2.5 8k | Qwen3 2k | Qwen3 8k | Mistral 2k | Mistral 8k |
|---|---|---|---|---|---|---|
| uniform, plain | 0.021 | 0.023 | 0.020 | 0.028 | 0.021 | 0.027 |
| uniform, centered | 0.021 | 0.023 | 0.020 | 0.027 | 0.021 | 0.027 |
| joint, plain | 0.023 | 0.037 | 0.015 | 0.021 | 0.011 | 0.015 |
| joint, centered | 0.0096 | 0.012 | 0.011 | 0.018 | 0.010 | 0.013 |

4 bit latents (50% rank, joint)

| method | Qwen2.5 2k | Qwen2.5 8k | Qwen3 2k | Qwen3 8k | Mistral 2k | Mistral 8k |
|---|---|---|---|---|---|---|
| plain, no rotation | 0.208 | 0.593 | 0.038 | 0.053 | 0.026 | 0.032 |
| plain, Hadamard | 0.022 | 0.034 | 0.020 | 0.029 | 0.025 | 0.031 |
| centered | 0.011 | 0.013 | 0.016 | 0.025 | 0.193 | 0.196 |
| plain, Hadamard, 16 exact | 0.020 | 0.032 | 0.015 | 0.022 | 0.012 | 0.016 |
| centered, 16 exact | 0.010 | 0.013 | 0.013 | 0.020 | 0.010 | 0.014 |

25% rank

| method | Qwen2.5 2k | Qwen2.5 8k | Qwen3 2k | Qwen3 8k | Mistral 2k | Mistral 8k |
|---|---|---|---|---|---|---|
| uniform, plain | 0.084 | 0.100 | 0.102 | 0.132 | 0.110 | 0.133 |
| joint, plain | 0.101 | 0.133 | 0.091 | 0.120 | 0.108 | 0.141 |
| joint, centered | 0.069 | 0.082 | 0.077 | 0.105 | 0.270 | 0.325 |
| uniform, plain, 16 exact | 0.072 | 0.092 | 0.082 | 0.115 | 0.076 | 0.107 |
| joint, centered, 16 exact | 0.058 | 0.075 | 0.066 | 0.095 | 0.060 | 0.084 |
| joint, centered + 4 bit | 0.068 | 0.081 | 0.077 | 0.104 | 0.254 | 0.309 |

What came out, roughly in order of how much it matters:

- **Attention sinks have to stay exact.** Low rank on every token gives KL
  0.07 (Qwen2.5, Mistral) to 0.25 (Qwen3). Keeping just the first 4 tokens
  exact (0.2% of a 2k cache) cuts that 2x to 9x. The sink tokens' values are
  reconstructed much worse than the rest (relative error 0.50 vs 0.37 on
  both Qwen models, `results/lowrank_diag_*.json`), and every query reads
  them. The same holds for fitting: the basis is now fitted without the
  first 4 tokens of each calibration sequence.
- **Pre-RoPE projection matters, more at long context.** PCA on post-RoPE
  keys is 1.2x to 1.8x worse at 2k and 3.6x to 6x worse at 8k (uniform
  rank; Qwen2.5: 0.025 -> 0.154). RoPE rotates each position by a different
  angle, so the more positions the cache covers, the more dims the post-RoPE
  keys spread over. Undoing RoPE on the cached keys (exact, no k_proj hook needed) is
  what makes low rank keys work at all at 8k.
- **Keys are far more low rank than values.** K at 50% with V untouched costs
  KL 0.002 to 0.009; V at 50% with K untouched costs 0.022 to 0.052, 4x to
  11x more. Even K at 25% (0.008 to 0.022) is better than V at 50%. This is
  the opposite of quantization, where keys are the fragile half (journal).
  It suggests low rank keys + quantized values as a combination.
- **Rank allocation from calibration error is unreliable.** Allocating
  ranks per layer by relative reconstruction error, with K and V budgets
  separate ("energy"), is at best 10% better than uniform and up to 1.7x
  worse (Qwen2.5 8k 0.025 -> 0.042). Letting the allocator also split the
  budget between K and V ("joint") moves rank from keys to values, which is the
  right direction given the point above, and helps on Qwen3 and Mistral
  (about 30% lower KL) but not on Qwen2.5 with plain PCA (8k: 0.025 ->
  0.040). The reason on Qwen2.5 is again the k_proj bias: in plain PCA the
  first component of layer 0 and the last layer is the near constant bias
  channel, so the relative error looks tiny after a few dims, and the
  allocator gave those keys rank 16 of 512. With centered PCA the spectrum
  measures the token varying part and joint allocation gives the best
  Qwen results (Qwen2.5 0.011 / 0.013, Qwen3 0.015 / 0.023). So the
  calibration error is a usable allocation signal only after the constant
  part is taken out.
- **Centering the PCA is model dependent, and breaks Mistral.** Centered PCA
  is neutral or better on both Qwen models but 6x to 10x worse on Mistral
  (uniform 0.036 -> 0.327). The per sample numbers show it is not a slow
  degradation: 13 of 64 Mistral samples go from KL 0.04-0.08 to 1.3-1.9,
  16 are unchanged and the rest are 1.1x to 6x worse (K full / V 50%,
  `results/lowrank_outliers_Mistral-7B-v0.3.json`). In each bad sample the worst reconstructed values are the first "."
  or "," and the first newline, at positions 4 to 18. Those are secondary
  attention sinks with tiny value vectors (norm 0.7 to 0.8 against a median
  of 4.7). Centered PCA reconstructs them as mean + projection, and the mean
  alone is much bigger than their actual value, so their relative error is
  2.2 to 2.8 against 0.7 for plain PCA. Since these tokens get a large share
  of the attention, the error lands in nearly every output. Sinks after
  position 4 show up in only some samples, which is why the 16 sample pilot
  missed it. The fix is to keep the tokens that get the most attention
  exact, not just the first 4: with the 16 most attended tokens
  (by accumulated prefill attention, summed over heads, 0.8% of a 2k cache)
  also stored as is, centered joint low rank on Mistral goes from 0.198 to
  0.010 (2k) and 0.202 to 0.013 (8k). It helps the other configs as well
  (uniform plain: 0.024-0.040 -> 0.020-0.028), and centered + joint + 16
  exact is the best low rank variant on all three models.
- **Head groups help.** Projecting each KV head alone (group=1) is 1.2x to
  2.4x worse than a group of 4 heads at the same latent size. Its basis is
  4x smaller though, which at 2k brings total memory from 0.63 to 0.53.
- **4 bit latents are nearly free, if the latent has no constant
  coordinate.** With plain PCA and per token groups, 4 bit latents collapse
  on Qwen2.5 (0.025 -> 0.21 at 2k, 0.040 -> 0.59 at 8k): the first PCA
  coordinate is the k_proj bias channel again, a large near constant value that takes the
  whole range of its quantization group. This is the same failure as per
  token int4 keys in the journal, one step removed. Either fix from the
  journal works here too: a Hadamard rotation within the group (0.022) or
  centering (centered PCA: 0.011, the same as the 16 bit latent).
- **Against quantization at equal memory.** The best recipe (centered PCA,
  joint allocation, 4 sinks + 16 most attended tokens exact, 4 bit latents)
  is at 0.19 memory at 8k including the basis (0.16 without). There it gets
  KL 0.013 / 0.020 / 0.014 (Qwen2.5 / Qwen3 / Mistral) against KIVI-2's
  0.030 / 0.039 / 0.027 at 0.20, so about 2x lower on every model, with
  lighter tails too (p99 0.10-0.16 vs 0.21-0.32). At 2k the basis is a
  bigger share (0.29 with it, 0.16 without) and KIVI-2 is at 0.24, so the
  comparison depends on whether the basis is counted. Above 0.3 memory
  plain 4 bit quantization is still better: centered int4 at 0.31 gets
  0.0034-0.0063 on Qwen2.5 and Mistral (1.6x to 3x better than the best
  low rank at 0.50-0.53), and on Qwen3 ties at 2k and is 1.5x better at 8k
  (0.012). KIVI-4 is at 0.001-0.004. Low rank on its own at 25% rank
  (0.25-0.32 memory) is far behind: 0.058-0.095.
- Memory note: in the joint 4 bit rows with plain PCA, the allocator gives
  some layers' values the full rank, and full rank groups are stored as
  plain bf16 (no projection, no quantization), so those configs land at 0.19
  to 0.22 instead of 0.16. The mem column in the full tables has the exact
  number for each.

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
- **Turning it around helps a little on Qwen2.5, less on Qwen3, not on
  Mistral.** beta <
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
- Where the gain probably comes from: the bias gives the merged slot the
  attention mass of the tokens it absorbed. Without it (avg), the evicted tokens'
  attention mass gets spread over the remaining tokens, just like dropping.
- The effects are small next to the gap between families: at 25% memory
  merging gets H2O from 0.030 to 0.028 on Qwen2.5 8k, while KIVI-2 at 20%
  memory is at 0.030 and low rank + 4 bit at 19% is at 0.013.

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
  H2O gains less. Probably its accumulated score is dominated by the
  prefill sums, so the per step updates rarely change which old tokens
  survive, and most of its gain is from spending the budget evenly over
  time (not checked directly).
- **Neither catches up with prefill only at the full B**, which holds more
  tokens on average. If the extra memory is there, prefill only plus a
  growing cache is better; decode time eviction is the way to keep a hard
  cap.
- The ranking H2O < SnapKV < StreamingLLM is the same in the decode path.
- Noise floor: the token by token baseline differs from the batched one by
  mean KL 3e-4 (Mistral) to 9e-4 (Qwen3). The 2k gaps above are 10x that or
  more; the 8k gaps with 256 tokens are not.

## Everything on one footing

The main operating points of every family on the same samples. "best
recipe" for low rank = centered PCA, joint K/V rank allocation, 4 sinks +
16 most attended tokens exact.

Mean KL (top-1 agreement), 2048 context. mem = KV bytes / full bf16 cache (low rank includes one copy of the basis; latent only in brackets)

| method | mem | Qwen2.5-7B | Qwen3-8B | Mistral-7B-v0.3 |
|---|---|---|---|---|
| KIVI-4 | 0.36 | 0.0014 (0.98) | 0.0019 (0.98) | 0.0011 (0.98) |
| int4 centered | 0.31 | 0.0034 (0.97) | 0.012 (0.95) | 0.0063 (0.96) |
| KIVI-2 | 0.24 | 0.024 (0.91) | 0.039 (0.90) | 0.023 (0.92) |
| low rank 50%, uniform, plain PCA | 0.63 (0.50) | 0.024 (0.93) | 0.028 (0.92) | 0.036 (0.91) |
| low rank 50%, best recipe | 0.63 (0.50) | 0.0096 (0.95) | 0.011 (0.95) | 0.010 (0.95) |
| low rank 50%, best recipe + 4 bit | 0.29 (0.16) | 0.010 (0.95) | 0.013 (0.94) | 0.010 (0.95) |
| low rank 25%, best recipe | 0.32 (0.26) | 0.058 (0.88) | 0.066 (0.88) | 0.060 (0.89) |
| StreamingLLM 25% | 0.25 | 0.068 (0.89) | 0.091 (0.87) | 0.123 (0.85) |
| SnapKV 25% | 0.25 | 0.039 (0.91) | 0.053 (0.90) | 0.038 (0.92) |
| PyramidKV 25% | 0.25 | 0.069 (0.89) | 0.079 (0.89) | 0.049 (0.91) |
| H2O 25% | 0.25 | 0.031 (0.92) | 0.033 (0.92) | 0.025 (0.93) |
| H2O + merge 25% | 0.25 | 0.030 (0.92) | 0.031 (0.92) | 0.024 (0.93) |
| StreamingLLM 12.5% | 0.12 | 0.111 (0.86) | 0.148 (0.84) | 0.171 (0.82) |
| SnapKV 12.5% | 0.12 | 0.073 (0.87) | 0.100 (0.86) | 0.068 (0.88) |
| PyramidKV 12.5% | 0.13 | 0.098 (0.86) | 0.124 (0.85) | 0.078 (0.88) |
| H2O 12.5% | 0.12 | 0.061 (0.88) | 0.073 (0.88) | 0.049 (0.90) |
| H2O + merge 12.5% | 0.13 | 0.059 (0.89) | 0.070 (0.88) | 0.047 (0.90) |

Mean KL (top-1 agreement), 8192 context. mem = KV bytes / full bf16 cache (low rank includes one copy of the basis; latent only in brackets)

| method | mem | Qwen2.5-7B | Qwen3-8B | Mistral-7B-v0.3 |
|---|---|---|---|---|
| KIVI-4 | 0.32 | 0.0015 (0.98) | 0.0036 (0.98) | 0.0012 (0.98) |
| int4 centered | 0.31 | 0.0039 (0.97) | 0.012 (0.95) | 0.0055 (0.96) |
| KIVI-2 | 0.20 | 0.030 (0.91) | 0.039 (0.91) | 0.027 (0.92) |
| low rank 50%, uniform, plain PCA | 0.53 (0.50) | 0.025 (0.92) | 0.040 (0.91) | 0.040 (0.91) |
| low rank 50%, best recipe | 0.53 (0.50) | 0.012 (0.95) | 0.018 (0.94) | 0.013 (0.95) |
| low rank 50%, best recipe + 4 bit | 0.19 (0.16) | 0.013 (0.94) | 0.020 (0.94) | 0.014 (0.94) |
| low rank 25%, best recipe | 0.27 (0.25) | 0.075 (0.87) | 0.095 (0.87) | 0.084 (0.88) |
| StreamingLLM 25% | 0.25 | 0.068 (0.90) | 0.093 (0.89) | 0.123 (0.87) |
| SnapKV 25% | 0.25 | 0.040 (0.91) | 0.047 (0.92) | 0.033 (0.92) |
| PyramidKV 25% | 0.25 | 0.091 (0.88) | 0.080 (0.90) | 0.047 (0.91) |
| H2O 25% | 0.25 | 0.030 (0.92) | 0.035 (0.92) | 0.019 (0.94) |
| H2O + merge 25% | 0.25 | 0.028 (0.93) | 0.031 (0.93) | 0.016 (0.94) |
| StreamingLLM 12.5% | 0.12 | 0.102 (0.87) | 0.133 (0.86) | 0.149 (0.84) |
| SnapKV 12.5% | 0.12 | 0.076 (0.88) | 0.093 (0.88) | 0.061 (0.90) |
| PyramidKV 12.5% | 0.13 | 0.128 (0.85) | 0.131 (0.87) | 0.080 (0.88) |
| H2O 12.5% | 0.12 | 0.060 (0.89) | 0.071 (0.89) | 0.044 (0.91) |
| H2O + merge 12.5% | 0.13 | 0.055 (0.89) | 0.068 (0.89) | 0.040 (0.91) |

Tails for a few of them (p99 and max of per token KL, 16k tokens per cell):

kl_p99

| method | Qwen2.5 2k | Qwen2.5 8k | Qwen3 2k | Qwen3 8k | Mistral 2k | Mistral 8k |
|---|---|---|---|---|---|---|
| KIVI-4 | 0.0069 | 0.0077 | 0.012 | 0.012 | 0.0071 | 0.0086 |
| KIVI-2 | 0.159 | 0.219 | 0.310 | 0.319 | 0.178 | 0.214 |
| low rank 50%, best recipe | 0.086 | 0.095 | 0.102 | 0.149 | 0.092 | 0.115 |
| low rank 50%, best recipe + 4 bit | 0.089 | 0.100 | 0.119 | 0.164 | 0.095 | 0.123 |
| H2O 25% | 0.245 | 0.284 | 0.297 | 0.318 | 0.219 | 0.168 |
| H2O + merge 25% | 0.233 | 0.278 | 0.293 | 0.307 | 0.208 | 0.135 |
| SnapKV 25% | 0.406 | 0.490 | 0.516 | 0.549 | 0.428 | 0.348 |

kl_max

| method | Qwen2.5 2k | Qwen2.5 8k | Qwen3 2k | Qwen3 8k | Mistral 2k | Mistral 8k |
|---|---|---|---|---|---|---|
| KIVI-4 | 0.048 | 0.090 | 0.154 | 26.52 | 0.091 | 0.177 |
| KIVI-2 | 1.54 | 2.61 | 11.35 | 26.92 | 3.52 | 7.11 |
| low rank 50%, best recipe | 0.566 | 3.17 | 1.14 | 23.90 | 0.872 | 1.36 |
| low rank 50%, best recipe + 4 bit | 0.592 | 2.77 | 2.13 | 24.19 | 0.687 | 1.45 |
| H2O 25% | 8.84 | 11.20 | 12.26 | 27.97 | 7.26 | 7.64 |
| H2O + merge 25% | 8.85 | 11.41 | 13.03 | 19.74 | 7.31 | 8.73 |
| SnapKV 25% | 7.11 | 8.30 | 11.51 | 17.13 | 6.98 | 6.71 |

- **Above about 0.3 memory, 4 bit quantization wins clearly.** KIVI-4
  (0.32-0.36) is 5x to 100x below every other method at that memory or
  less. Centered int4 (0.31) is also ahead everywhere except Qwen3 at 2k,
  where the best low rank + 4 bit ties it (0.013 vs 0.012) at 0.29.
- **Around 0.2 memory, the best low rank recipe with 4 bit latents is the
  best point we have**: 0.013 to 0.020 at 0.19 (8k), against 0.027 to 0.039
  for KIVI-2 at 0.20 and 0.016 to 0.035 for H2O (with or without merging)
  at 0.25. Plain Palu style low rank (uniform rank, plain PCA) is not there;
  it needs the sink handling, centering and joint allocation found above.
- **H2O is the strongest eviction method on all three models**, and
  everything we tried on top of it is a small correction: merging near
  duplicates with a log(n) bias 3 to 16%, inverted per layer budgets 0 to
  10%, decode time updates only when the decoded length is large next to
  the budget. PyramidKV's per layer budgets make it worse. The choice of
  family moves KL by 2x to 100x; the refinements within a family by 15% at
  most.
- **Tails separate the families.** Quantization and low rank spread a small
  error over all tokens; eviction loses particular tokens completely. At
  similar mean KL (Mistral 2k: KIVI-2 0.023, H2O 25% 0.025) the max is 3.5
  against 7.3, and the best low rank at 0.010 mean has max 0.9 (p99 0.09
  against 0.18 and 0.22). Qwen3-8B at
  8k is the exception where every method, KIVI-4 included, has a max above
  17; that is the open heavy tail question from the journal and not
  something these families fix.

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
