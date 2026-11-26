# Automatic centering, and error bars for the tier chains

Two things here. First, `center=auto`: center the keys only where a near
constant channel exists, so one recipe works on models with and without a
k_proj bias. Second, the tiered chain table from the journal rerun with per
sample data, so its claims can get paired tests.

All runs on one H100. Mean KL with 95% bootstrap CIs over samples (4k
resamples), paired tests as in `docs/findings/stats.md`.

## Part 1: center=auto

### The rule

`const_stat(x)` = for each KV head, the max over channels of |mean| / std
across the prefill tokens (`src/kvlab/caches/methods.py`). `center=auto`
centers a head's keys (subtracts the per channel mean, adds it back after
dequant, as `center=1` does) only when its stat is above `cthr`, default 50.
`cgran=layer` centers the whole layer when any head is above. It works for
`quant` and `had`; for `had` the stat is computed before the rotation,
because the rotation spreads a constant channel over all channels and hides
it (centering itself commutes with the rotation).

Other modes added along the way: `center=k` (always center keys, never
values) and `center=autok` (auto for keys, values never centered).

### Picking the threshold

`scripts/center_stats.py`, 16 spread samples x 2k tokens per dataset, all 7
models (`results/center_stats_*.json`). Largest K stat per layer (max over
heads, median over samples), PG-19:

| model | k_proj bias | layer 0 | last layer | next highest layers | largest anywhere (any dataset, any sample) |
|---|---|---|---|---|---|
| Qwen2-7B | yes | 545 | 296 | L1 90, L3 78, L19 31 | 632 |
| Qwen2.5-7B | yes | 343 | 291 | L1 120, L3 84, L19 34 | 391 |
| Falcon3-7B | no | 16 | 19 | L1 26 | 30 |
| Granite-3.3-8B | no | 14 | 13 | L1 25, L2 25 | 30 (32 without the first 4 tokens) |
| Mistral-7B-v0.3 | no | 13 | 9 | L1 20 | 21 (25 without the first 4 tokens) |
| Qwen3-8B | no | 11 | 10 | L5 17 | 18 |
| OLMo-2-7B | no | 4 | 4 | L9 5 | 7 |

The bias layers sit at 270-630 and no layer of a model without the bias
ever went above 32. Layers 1 and 3 of the bias models sit in between
(58-122). I picked 50: above everything on the five models without the bias
(about 1.6x margin), below layers 0, 1, 3 and the last on both bias models.
Dropping the first 4 tokens (attention sinks) changes the stat very little.

The values have no such channel. The largest V stat on any model is 19
(Qwen2.5, which has a v_proj bias too), below any sensible threshold. So
`center=auto` never centers V, and it behaves the same as `center=autok`.
The next section shows that centering V is also harmful on its own, so keys
only is the right choice anyway.

Layers centered at cthr=50 (share of KV heads, averaged over samples, same
on all three datasets up to a few %):

- Qwen2-7B: L0 all heads, L1 0.27-0.50, L3 0.25, L27 0.25
- Qwen2.5-7B: L0 all heads, L1 0.30-0.42, L3 0.25, L27 0.25
- the other five models: nothing (one Granite head in a single code sample)

### Centering values always hurts

`center=k` (keys only) against `center=1` (keys and values), ratio of mean
KL, 128 spread samples. Significant / ns / worse over the 7 models:

| | PG-19 | WikiText | code |
|---|---|---|---|
| int4 | 7 / 0 / 0 (0.80-0.90) | 6 / 1 / 0 (0.74-0.95) | 7 / 0 / 0 (0.80-0.91) |
| Hadamard int4 | 7 / 0 / 0 (0.79-0.92) | 6 / 1 / 0 | 6 / 1 / 0 |
| int2 | 7 / 0 / 0 (0.55-0.86) | 7 / 0 / 0 (0.52-0.82) | 7 / 0 / 0 |
| Hadamard int2 | 7 / 0 / 0 (0.69-0.91) | 7 / 0 / 0 | 7 / 0 / 0 |

Keys-only centering is better than centering both in 81 of 84 cells and
never worse. So part of "centering hurts models without the bias" was the
value centering. One guess at why (not checked): sink tokens have near zero
values, which per token quantization stores almost exactly, but after
centering they become -mean and pick up a full quantization error on the
token that gets most of the attention.

### Results, PG-19 (spread, 128 samples, 2k context)

`python scripts/tables.py auto --spread`

| method | Falcon3-7B | Mistral-7B | OLMo-2-7B | Qwen2-7B | Qwen2.5-7B | Qwen3-8B | Granite-3.3-8B |
|---|---|---|---|---|---|---|---|
| int4 | 0.0015 [0.0014, 0.00161] | 0.00207 [0.00183, 0.00233] | 0.00131 [0.00109, 0.00156] | 3.93 [3.83, 4.03] | 4.89 [4.77, 5.01] | 0.0111 [0.01, 0.0123] | 0.0071 [0.00638, 0.00784] |
| int4 centered | 0.00136 [0.0013, 0.00142] | 0.00596 [0.00561, 0.00631] | 0.00159 [0.0014, 0.00181] | 0.00286 [0.00275, 0.00297] | 0.00317 [0.00303, 0.00332] | 0.0126 [0.0117, 0.0137] | 0.0123 [0.0116, 0.0131] |
| int4 center=k | 0.00121 [0.00115, 0.00127] | 0.00474 [0.00446, 0.00504] | 0.00135 [0.00115, 0.00157] | 0.00232 [0.00223, 0.00243] | 0.00258 [0.00248, 0.00269] | 0.0114 [0.0106, 0.0124] | 0.0103 [0.00964, 0.0111] |
| int4 auto | 0.0015 [0.0014, 0.00161] | 0.00207 [0.00183, 0.00233] | 0.00131 [0.00109, 0.00156] | 0.00313 [0.00302, 0.00325] | 0.00303 [0.00288, 0.00321] | 0.0111 [0.01, 0.0123] | 0.0071 [0.00638, 0.00784] |
| Hadamard int4 | 0.00086 [0.0008, 0.000927] | 0.00136 [0.00111, 0.00169] | 0.00141 [0.00114, 0.0017] | 5.47 [5.39, 5.55] | 5.42 [5.35, 5.49] | 0.00582 [0.00497, 0.00689] | 0.00411 [0.00347, 0.00477] |
| Hadamard int4 centered | 0.000833 [0.000791, 0.00088] | 0.00255 [0.00243, 0.00267] | 0.0013 [0.00115, 0.00148] | 0.00191 [0.00184, 0.00198] | 0.00211 [0.00204, 0.00219] | 0.00535 [0.00505, 0.00568] | 0.00642 [0.00607, 0.00681] |
| Hadamard int4 auto | 0.00086 [0.0008, 0.000927] | 0.00136 [0.00111, 0.00169] | 0.00141 [0.00114, 0.0017] | 0.00174 [0.00165, 0.00183] | 0.00199 [0.00184, 0.0022] | 0.00582 [0.00497, 0.00689] | 0.00411 [0.00347, 0.00477] |
| int2 | 0.045 [0.0431, 0.0471] | 0.0733 [0.0692, 0.0775] | 0.0339 [0.0316, 0.0364] | 5.93 [5.83, 6.03] | 6.65 [6.55, 6.75] | 0.875 [0.839, 0.912] | 0.384 [0.368, 0.401] |
| int2 centered | 0.044 [0.042, 0.046] | 0.203 [0.193, 0.216] | 0.0599 [0.0564, 0.0637] | 0.128 [0.118, 0.139] | 0.108 [0.102, 0.114] | 0.465 [0.434, 0.5] | 0.342 [0.327, 0.359] |
| int2 auto | 0.045 [0.0431, 0.0471] | 0.0733 [0.0692, 0.0775] | 0.0339 [0.0316, 0.0364] | 0.182 [0.169, 0.195] | 0.156 [0.149, 0.163] | 0.875 [0.839, 0.912] | 0.384 [0.368, 0.401] |
| Hadamard int2 | 0.0226 [0.0213, 0.0238] | 0.0364 [0.034, 0.0391] | 0.0313 [0.0288, 0.0341] | 6.54 [6.42, 6.66] | 6.2 [6.09, 6.3] | 1.4 [1.34, 1.45] | 0.145 [0.139, 0.152] |
| Hadamard int2 centered | 0.0217 [0.0207, 0.0227] | 0.0778 [0.074, 0.0819] | 0.0633 [0.0596, 0.0671] | 0.0642 [0.0612, 0.0676] | 0.074 [0.0666, 0.085] | 0.145 [0.138, 0.152] | 0.166 [0.159, 0.172] |
| Hadamard int2 auto | 0.0226 [0.0213, 0.0238] | 0.0364 [0.034, 0.0391] | 0.0313 [0.0288, 0.0341] | 0.0949 [0.0905, 0.0996] | 0.0926 [0.0877, 0.0977] | 1.4 [1.34, 1.45] | 0.145 [0.139, 0.152] |

On the five models without the bias, auto is bit for bit the plain method
(nothing gets centered). The question is only whether centering would have
helped there, and whether auto centers enough on the bias models.

### Is auto ever significantly worse than the better of {plain, centered}?

Paired test of auto against whichever of plain / `center=1` has the lower
mean on the same data (so the comparison is slightly tilted against auto).
Auto significantly better / ns / significantly worse, over 7 models:

| | PG-19 | WikiText | code | total (21 cells) |
|---|---|---|---|---|
| int4 | 0 / 5 / 2 | 1 / 5 / 1 | 0 / 6 / 1 | 1 / 16 / **4** |
| Hadamard int4 | 1 / 6 / 0 | 2 / 5 / 0 | 2 / 5 / 0 | 5 / 16 / **0** |
| int2 | 0 / 3 / 4 | 0 / 3 / 4 | 0 / 3 / 4 | 0 / 9 / **12** |
| Hadamard int2 | 0 / 4 / 3 | 0 / 4 / 3 | 0 / 4 / 3 | 0 / 12 / **9** |

- **Hadamard + center=auto at 4 bits is never significantly worse** than
  the better of Hadamard and Hadamard + centering, on any model or dataset,
  and it is 9-14% better on the bias models in 5 of 6 cells (Qwen2 0.91
  [0.87, 0.96] on PG-19, Qwen2.5 0.87 [0.82, 0.91] on WikiText, 0.86
  [0.81, 0.92] on code). It is also never significantly worse than the best
  of all four per token int4 recipes (plain, centered, Hadamard, Hadamard
  centered); on the five models without the bias the best of those is plain
  Hadamard or Hadamard centered within noise, and auto equals plain
  Hadamard.
  This is the "auto recipe" to use for per token 4 bit.
- **Plain int4 + auto loses in 4 of 21 cells**: Falcon PG-19 1.11 [1.04,
  1.18] and Qwen3 code 1.62 [1.36, 1.90] (centering helps there although
  there is no constant channel), Qwen2 PG-19 1.10 and WikiText 1.09
  (`center=1` centers every layer, auto only 4, and the other layers still
  gain a little).
- **At 2 bits auto is not enough.** Centering helps much more at 2 bits, and
  on models where no channel is anywhere near constant: Qwen3 int2 centered
  0.465 vs plain 0.875, Hadamard int2 centered 0.145 vs 1.40 (9.6x). The
  stat on Qwen3 is at most 18, below Mistral's 20, and on Mistral centering
  makes int2 2.8x worse. So no threshold on this stat can tell those two
  apart. Whatever Qwen3's keys have (a spread out mean over many channels,
  maybe) is not what `const_stat` measures. On the bias models auto also
  centers too few layers at 2 bits (Qwen2.5 int2 auto 0.156 vs centered
  0.108).
- Per head vs per layer (`cgran=layer`): no practical difference. Only the
  bias models are affected, and per layer is 0-3% better (significant in 2
  of 6 cells).

### A lower threshold?

`scripts/sweep_autocenter_thr.sh` also ran cthr=20 and 10 (PG-19) and then
cthr=20 on WikiText and code as a check on data it was not picked on.
cthr=20 vs the better of {plain, centered}, better / ns / worse:

| | PG-19 | WikiText | code |
|---|---|---|---|
| int4 | 4 / 2 / 1 | 2 / 4 / 1 | 2 / 4 / 1 |
| Hadamard int4 | 3 / 4 / 0 | 2 / 4 / 1 | 2 / 5 / 0 |

On the bias models cthr=20 centers more layers (L1, L2, L3, L6, L13, L19,
L27 heads) and that helps everywhere: Qwen2 / Qwen2.5 int4 0.69-0.78 of the
best of {plain, centered}, Hadamard 0.79-0.85. On Granite it looked like a
large gain on PG-19 (0.70 for int4, 0.69 for Hadamard) and then did not hold
on WikiText (1.07 worse) or code (tie). Mistral int4 is 1.09 worse on
PG-19. cthr=20 sits right inside the range of stats of the models without
the bias, so it is basically a coin flip per head there. I kept 50 as the
default. What the data suggest instead, for a later version: decide per
model (any head above 50 anywhere means the model has the bias), then on
such models center the keys of every layer (`center=k` is 0.79-0.83 of
`center=1` on Qwen2 / Qwen2.5 at int4, and about as good as cthr=20).

### What this changes in the journal

- "Centering is 1.1-3.5x worse on Mistral, Qwen3 and Granite. Only use it
  where the constant channel exists." Holds, with two additions: a good part
  of the damage was centering V (keys only is better than keys + values in
  81 of 84 cells), and at 2 bits centering helps Qwen3 (1.9x) and Granite
  (1.1x) even though they have no constant channel.
- "Hadamard + centering is not the best int4 everywhere: plain Hadamard is
  1.6-3.6x better on Mistral and Granite." Holds. Hadamard + center=auto
  fixes it: it is never significantly worse than the best per token int4
  recipe on any of 21 (model, dataset) cells.

## Part 2: tier chains with CIs

Qwen2.5-7B, Qwen3-8B and Mistral-7B-v0.3, 8k context, 256 scored tokens,
128 samples spread over the 20 PG-19 books (`scripts/sweep_tiers_ci.sh`).
All chains from `sweep_center_tiers.sh` and `rerun_scorenorm_latency.sh`,
each with recency, score and score_norm placement.
`python scripts/tables.py tiers --spread` (`--books` gives the same verdicts,
see below).

| chain | mem | policy | Mistral-7B | Qwen2.5-7B | Qwen3-8B |
|---|---|---|---|---|---|
| all kivi4 | 0.297 | - | 0.00162 [0.00154, 0.00171] | 0.00198 [0.00185, 0.00218] | 0.00253 [0.00243, 0.00264] |
| bf16 10% > kivi2 | 0.256 | recency | 0.0127 [0.0118, 0.0135] | 0.0245 [0.0227, 0.0263] | 0.0287 [0.0269, 0.0304] |
| bf16 10% > kivi4 40% > kivi2 | 0.306 | recency | 0.00726 [0.00661, 0.00797] | 0.0136 [0.0122, 0.0151] | 0.0182 [0.0167, 0.0198] |
| | | score | 0.0174 [0.0164, 0.0184] | 0.0277 [0.0261, 0.0295] | 0.0365 [0.0342, 0.0389] |
| | | score_norm | 0.00701 [0.0063, 0.00782] | 0.0123 [0.0111, 0.0136] | 0.0141 [0.0126, 0.0157] |
| bf16 25% > kivi2 | 0.379 | recency | 0.0103 [0.00954, 0.0111] | 0.019 [0.0174, 0.0206] | 0.0235 [0.0219, 0.0251] |
| | | score | 0.0191 [0.0181, 0.0202] | 0.0316 [0.0298, 0.0335] | 0.0396 [0.0371, 0.0421] |
| | | score_norm | 0.0102 [0.0094, 0.011] | 0.0188 [0.0173, 0.0204] | 0.0205 [0.0188, 0.0222] |
| bf16 10% > kivi4 40% > drop | 0.220 | recency | 0.0255 [0.0212, 0.0305] | 0.027 [0.0219, 0.0328] | 0.0362 [0.0291, 0.0445] |
| | | score | 0.201 [0.19, 0.212] | 0.233 [0.21, 0.267] | 0.279 [0.253, 0.313] |
| | | score_norm | 0.0201 [0.0166, 0.0243] | 0.022 [0.0177, 0.0271] | 0.028 [0.0221, 0.0348] |
| bf16 25% > drop | 0.250 | recency | 0.0516 [0.0455, 0.0582] | 0.0566 [0.048, 0.0665] | 0.074 [0.0629, 0.0865] |
| | | score | 0.255 [0.241, 0.269] | 0.285 [0.261, 0.32] | 0.338 [0.311, 0.374] |
| | | score_norm | 0.0488 [0.0431, 0.0549] | 0.0535 [0.0453, 0.0631] | 0.0679 [0.0573, 0.0799] |

### score_norm vs recency (ratio of mean KL, paired)

| chain | Mistral-7B | Qwen2.5-7B | Qwen3-8B |
|---|---|---|---|
| bf16 10% > kivi4 40% > kivi2 | 0.966 [0.925, 1.04] ns | **0.904 [0.884, 0.923]** | **0.772 [0.743, 0.801]** |
| bf16 25% > kivi2 | **0.986 [0.972, 1.00]** | **0.990 [0.983, 0.998]** | **0.872 [0.848, 0.898]** |
| bf16 10% > kivi4 40% > drop | **0.788 [0.742, 0.832]** | **0.818 [0.762, 0.889]** | **0.774 [0.690, 0.868]** |
| bf16 25% > drop | **0.946 [0.909, 0.980]** | **0.945 [0.914, 0.973]** | **0.917 [0.877, 0.956]** |

Raw score vs recency: 1.7-2.4x worse on the two chains that end in kivi2,
4.6-8.7x worse on the two that drop. Significant in every cell.

### Uniform kivi4 vs the chains

Chain / all-kivi4, paired:

| chain (mem) | policy | Mistral-7B | Qwen2.5-7B | Qwen3-8B |
|---|---|---|---|---|
| bf16 10% > kivi4 40% > kivi2 (0.306) | recency | 4.48 [4.06, 4.93] | 6.89 [6.08, 7.73] | 7.21 [6.61, 7.83] |
| | score_norm | 4.33 [3.95, 4.75] | 6.23 [5.48, 6.99] | 5.57 [5.00, 6.19] |
| bf16 10% > kivi2 (0.256) | recency | 7.81 [7.26, 8.37] | 12.4 [11.1, 13.5] | 11.3 [10.7, 12.0] |
| bf16 25% > kivi2 (0.379) | score_norm | 6.28 [5.75, 6.80] | 9.51 [8.45, 10.5] | 8.10 [7.45, 8.78] |
| bf16 10% > kivi4 40% > drop (0.220) | score_norm | 12.4 [10.2, 15.0] | 11.1 [8.96, 13.9] | 11.1 [8.73, 13.8] |
| bf16 25% > drop (0.250) | score_norm | 30.1 [26.4, 34.1] | 27.1 [23.1, 31.7] | 26.8 [22.7, 31.5] |

All significant; all-kivi4 is lower on 97-100% of samples in every row.

The only chain at about the same memory as all-kivi4 (0.297) is bf16 10% >
kivi4 40% > kivi2 at 0.306, and it uses 3% more. Against it, uniform kivi4
is 4.3-6.2x better (best placement) or 4.5-7.2x (recency). The chains that
use less memory (0.22-0.26) cost 8-32x the KL.

`--books` (resampling whole books, with a book map made for 8k chunks,
`results/sample_docs_pg19_c8192.json`) widens the intervals a little and
gives the same verdict in every cell.

### Which journal claims hold

- "With per query normalization, attention based placement beats recency by
  10 to 25% on both models." **Needs rewording.** score_norm is
  significantly better than recency in 11 of 12 cells (the exception is
  Mistral on bf16 10% > kivi4 40% > kivi2, 0.97, ns), but the size ranges
  from 1% to 23%: 18-23% on the 3 tier chain that drops, 5-8% on the bf16
  25% > drop chain, 1% on bf16 25% > kivi2 for Qwen2.5 and Mistral (13% on
  Qwen3), and 3-23% on the 3 tier kivi2 chain. Qwen3 gains the most
  everywhere. Fair summary: "score_norm is never worse than recency and
  helps most when cold blocks are dropped (about 20%); when the cold tier
  is kivi2 the gain is 1-23% and depends on the model."
- "Raw accumulated attention was 4 to 10x worse than recency." **Only for
  the chains that drop** (4.6-8.7x). With a kivi2 cold tier it is 1.7-2.4x
  worse.
- "Uniform 4 bit is still best by a wide margin at about 0.30 memory (5 to
  7x lower KL than the best chain)." **Holds, slightly wider range**: 4.3x
  (Mistral) to 6.2x (Qwen2.5) against the best chain at that memory, and
  uniform kivi4 uses 3% less memory.
- "Below that, quantizing cold blocks (kivi2) beats dropping them at every
  budget we tried." Still true where it was tested (e.g. bf16 10% > kivi2 at
  0.256 vs bf16 25% > drop at 0.25: 0.0127-0.0287 vs 0.049-0.074).
- The 64 sample Qwen3 all-kivi4 value 0.0046 is 0.00253 [0.00243, 0.00264]
  now. The old samples were the first chunks and included the unstable
  "* * *" token from `docs/findings/tails.md`; the spread samples probably do
  not hit it as often (not checked token by token). Qwen2.5 barely moved (0.0021 -> 0.00198).

## Code changes

- `src/kvlab/caches/methods.py`: `const_stat`, `CENTER_THR`, the center
  modes (`0`, `1`, `k`, `auto`, `autok`, `cthr`, `cgran`), `report()` with
  per layer centered shares and stats (saved in the result rows as
  `centered_k`, `centered_v`, `cstat_k`, `cstat_v`).
- `src/kvlab/tiers/store.py`: `simulate_layer`, a batched version of
  `TieredLayer` + `materialize` for the KL harness. Same output bit for bit
  (tested), but one codec call per tier instead of one per block, and no
  round trip through CPU memory. The first 8k run with the old loop did not
  finish one model in 2 hours; with this the three models took 20 minutes.
  The latency scripts do not use it.
- `scripts/tables.py`: `tiers` (CI table and paired tests, default context
  8192) and `auto` (with `--cthr`). `--books` now picks the book map that
  matches the chunk length. Before this it used the 2k map for any context;
  for the 8k spread set that put 4-5 of 128 samples in the wrong book,
  which is too few to change the earlier 8k verdicts in `stats.md`.
- `scripts/center_stats.py`, `scripts/sweep_autocenter.sh`,
  `scripts/sweep_autocenter_thr.sh`, `scripts/sweep_tiers_ci.sh`.

## Caveats

- The threshold was picked from the stats of these 7 models. Models from
  other families could have a constant channel at, say, 40, or a
  non-bias channel above 50. The margin is about 1.6x on the low side.
- "Better of plain / centered" is chosen on the same data it is tested on,
  which favours the comparator. Cells where that pick is close to a tie are
  where auto shows up as "worse" by 9-11%.
- 2k context for Part 1, 8k and PG-19 only for Part 2. The center stat is
  taken over the prefill; during decoding the same mean would have to be
  subtracted from new keys (as noted in `_centered`), which is not
  simulated here.
- About 150 paired tests in this note. A few of the bold cells near 1
  (0.97-1.03) are expected false positives.
