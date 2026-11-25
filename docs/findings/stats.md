# Error bars for the main results

Until now every table was a point estimate (64 samples x 256 tokens, 16 for
the per layer runs), and the result files only kept summaries, so there was
no way to say which differences are real. This note adds confidence
intervals, reruns the headline tables with them, and goes through the
journal claims one by one.

## What changed

- `kvlab.eval.kl` now stores per sample summaries in every result row
  (`per_sample`: mean KL, max KL, top-1 agreement, mean NLL base / test).
  Old files still load; they just have no CIs.
- `kvlab.metrics.stats`: percentile bootstrap over samples (10k resamples,
  4k in the tables). The sample is the unit, never the token: the 256
  tokens of one continuation share a text and a cache, so treating them as
  independent would make the intervals far too narrow. `paired(a, b)`
  compares two methods on the same samples with one shared resample, so
  "this text is hard" cancels out of the difference. It reports the ratio
  of means with a CI, the CI of the difference, and the share of samples
  where A is lower. Optional cluster bootstrap (resample whole books).
- `--spread` picks samples evenly over the whole dataset text instead of
  the first N chunks. `--dataset code` is Python from
  `codeparrot/codeparrot-clean-valid`.
- `scripts/tables.py quant|sig|layers` print `mean [lo, hi]` and the paired
  comparison table. Options: `--dataset`, `--spread`, `--books`,
  `--metric kl_mean|top1|ppl_delta`.

Runs (one H100, all at 2k context, 256 scored tokens, 128 samples):
`scripts/sweep_stats.sh`. The files are `results/kl_*_c2048_17956{42,43,44,45}*.json`
plus `results/sample_docs_pg19.json` (book of each sample).

## A problem with the old sample set

The harness joins the first 20 PG-19 test books and takes the *first* N
chunks. With 2305 token chunks the old 64 samples all came from **books 0
to 2**, and 128 samples still only reach books 0 to 3 (OLMo: 0 to 4). So the
whole PG-19 table so far was measured on three books. The sample level CIs
say nothing about how well three books represent PG-19.

To check this, every model was also run with `--spread` (128 samples evenly
over all 20 books, 19 to 20 books hit depending on the tokenizer), and the
spread runs were also bootstrapped by book (`--books`, 20 clusters). With
the default set the book bootstrap only has 4 clusters, which is too few to
mean anything, so I do not use it there.

Sanity check on determinism: the first 64 of the new 128 samples are the
old 64 samples, and their mean KL matches the old files to within 5e-7
relative, for all 105 (model, method) pairs. So nothing moved because of
code changes, and the old numbers were simply the first half of the new
ones.

## Main table, PG-19, 2k, 128 samples (first chunks)

Mean KL [95% CI over samples]. `python scripts/tables.py quant`

| method | mem | Falcon3-7B | Mistral-7B | OLMo-2-7B | Qwen2-7B | Qwen2.5-7B | Qwen3-8B | Granite-3.3-8B |
|---|---|---|---|---|---|---|---|---|
| int8 | 0.52 | 0.000199 [0.000193, 0.000205] | 0.000319 [0.000312, 0.000326] | 0.000192 [0.000175, 0.000211] | 0.000626 [0.00061, 0.000642] | 0.000899 [0.000868, 0.000931] | 0.000981 [0.000954, 0.00101] | 0.000725 [0.000698, 0.000756] |
| int4 | 0.31 | 0.00146 [0.00138, 0.00154] | 0.00198 [0.00181, 0.0022] | 0.00148 [0.00121, 0.0018] | 3.98 [3.89, 4.07] | 4.84 [4.75, 4.94] | 0.0112 [0.0104, 0.012] | 0.00703 [0.00637, 0.00779] |
| int4 centered | 0.31 | 0.00143 [0.00137, 0.00149] | 0.00686 [0.00642, 0.0073] | 0.00179 [0.00154, 0.00211] | 0.00288 [0.00278, 0.003] | 0.0033 [0.00312, 0.00352] | 0.0132 [0.0123, 0.0142] | 0.0121 [0.0115, 0.0128] |
| int4 skip first/last | 0.35 | 0.00132 [0.00125, 0.0014] | 0.0019 [0.00173, 0.0021] | 0.0015 [0.00121, 0.00186] | 0.00395 [0.0037, 0.00423] | 0.00525 [0.00494, 0.00559] | 0.00947 [0.00878, 0.0102] | 0.00678 [0.00615, 0.00751] |
| Hadamard int4 | 0.31 | 0.000942 [0.000882, 0.00101] | 0.00135 [0.00119, 0.00151] | 0.00161 [0.0013, 0.00199] | 5.4 [5.33, 5.48] | 5.35 [5.26, 5.44] | 0.00519 [0.00468, 0.00576] | 0.00385 [0.00325, 0.00454] |
| Hadamard int4 centered | 0.31 | 0.000851 [0.000819, 0.000885] | 0.00268 [0.00252, 0.00284] | 0.00151 [0.00132, 0.00172] | 0.0019 [0.00184, 0.00197] | 0.00211 [0.00204, 0.0022] | 0.00575 [0.00527, 0.0063] | 0.0064 [0.0061, 0.00672] |
| KIVI-4 | 0.36 | 0.000654 [0.00063, 0.000677] | 0.00107 [0.00104, 0.0011] | 0.000707 [0.000674, 0.00074] | 0.00116 [0.00113, 0.00119] | 0.00137 [0.00134, 0.00141] | 0.00191 [0.00185, 0.00197] | 0.00167 [0.00162, 0.00172] |
| int2 centered | 0.19 | 0.0457 [0.044, 0.0473] | 0.238 [0.224, 0.252] | 0.0556 [0.0525, 0.059] | 0.119 [0.113, 0.126] | 0.111 [0.106, 0.116] | 0.509 [0.471, 0.547] | 0.369 [0.352, 0.385] |
| Hadamard int2 centered | 0.19 | 0.0231 [0.0222, 0.024] | 0.0806 [0.0768, 0.0845] | 0.0629 [0.0597, 0.0664] | 0.0674 [0.0641, 0.071] | 0.0742 [0.0673, 0.0849] | 0.152 [0.147, 0.158] | 0.17 [0.164, 0.177] |
| KIVI-2 | 0.24 | 0.0151 [0.0145, 0.0157] | 0.024 [0.023, 0.025] | 0.0353 [0.0329, 0.0376] | 0.0219 [0.021, 0.0229] | 0.0237 [0.0227, 0.0248] | 0.037 [0.0354, 0.0387] | 0.0293 [0.0281, 0.0304] |
| K4/V2 centered | 0.25 | 0.0105 [0.0102, 0.0109] | 0.067 [0.0625, 0.072] | 0.0305 [0.0281, 0.0333] | 0.03 [0.0288, 0.0312] | 0.0319 [0.0307, 0.033] | 0.0592 [0.0572, 0.0612] | 0.0863 [0.0822, 0.0901] |
| K8/V2 | 0.38 | 0.00415 [0.004, 0.00431] | 0.00452 [0.00432, 0.00474] | 0.00667 [0.00603, 0.00746] | 0.00403 [0.00389, 0.00418] | 0.00459 [0.00445, 0.00474] | 0.00777 [0.00752, 0.00801] | 0.00609 [0.00585, 0.00635] |
| StreamingLLM 25% | 0.25 | 0.081 [0.0724, 0.0903] | 0.127 [0.103, 0.152] | 0.0973 [0.0875, 0.108] | 0.0652 [0.0558, 0.0763] | 0.0643 [0.055, 0.0751] | 0.0858 [0.0749, 0.0981] | 0.0533 [0.0459, 0.0614] |
| SnapKV 25% | 0.25 | 0.038 [0.0333, 0.043] | 0.0369 [0.0318, 0.0424] | 0.0433 [0.038, 0.0492] | 0.0481 [0.0345, 0.0674] | 0.046 [0.0346, 0.0619] | 0.0601 [0.046, 0.0793] | 0.0315 [0.027, 0.0364] |
| H2O 25% | 0.25 | 0.0284 [0.0252, 0.0319] | 0.0233 [0.0202, 0.0266] | 0.0328 [0.0291, 0.0371] | 0.0288 [0.0246, 0.0339] | 0.0301 [0.0256, 0.0353] | 0.0339 [0.0293, 0.0396] | 0.0292 [0.0241, 0.0368] |

How wide the intervals are depends a lot on the family:

- Quantization CIs are tight, typically +-3 to 5% of the mean. Every sample
  is hurt by about the same amount.
- Eviction CIs are 3 to 4x wider (+-10 to 15%, SnapKV on Qwen2 is -28% /
  +40%).
  How much eviction hurts depends on the text: whether the continuation
  refers back to something that got dropped. That variation is real and it
  is why eviction rankings need paired tests.
- Moving from 64 to 128 samples moved some eviction means by 10 to 25%
  (Qwen2-7B SnapKV 0.039 -> 0.048, OLMo StreamingLLM 0.112 -> 0.097). The old
  values are inside the CI of their own 64 samples, so nothing is wrong,
  the old point estimates were just noisier than the 3 significant digits
  suggested.

## Paired comparisons

`python scripts/tables.py sig --spread --books`: PG-19, samples spread over
20 books, CI from resampling whole books. Cell: ratio of mean KL, A / B
[95% CI]. Bold = CI of the difference excludes 0. Last column: models where
A is significantly better / not significant / B significantly better.

| A vs B | Falcon3 | Mistral | OLMo-2 | Qwen2 | Qwen2.5 | Qwen3 | Granite | A / ns / B |
|---|---|---|---|---|---|---|---|---|
| H2O vs SnapKV | **0.69 [0.64, 0.74]** | **0.70 [0.56, 0.87]** | **0.80 [0.74, 0.88]** | **0.69 [0.64, 0.74]** | **0.71 [0.65, 0.77]** | **0.65 [0.59, 0.72]** | 1.05 [0.89, 1.31] | 6 / 1 / 0 |
| SnapKV vs StreamingLLM | **0.48 [0.45, 0.51]** | **0.30 [0.24, 0.39]** | **0.42 [0.39, 0.48]** | **0.57 [0.52, 0.63]** | **0.57 [0.52, 0.62]** | **0.58 [0.53, 0.64]** | **0.53 [0.49, 0.58]** | 7 / 0 / 0 |
| H2O vs StreamingLLM | **0.33 [0.32, 0.35]** | **0.21 [0.15, 0.29]** | **0.34 [0.30, 0.39]** | **0.39 [0.34, 0.45]** | **0.40 [0.35, 0.45]** | **0.38 [0.32, 0.44]** | **0.56 [0.49, 0.66]** | 7 / 0 / 0 |
| KIVI-2 vs H2O | **0.52 [0.48, 0.58]** | 0.92 [0.76, 1.13] | 1.04 [0.85, 1.24] | **0.72 [0.63, 0.83]** | **0.75 [0.65, 0.88]** | 0.93 [0.79, 1.12] | 0.91 [0.71, 1.10] | 3 / 4 / 0 |
| int4 centered vs int4 | **0.90 [0.85, 0.96]** | **2.88 [2.50, 3.33]** | 1.22 [0.98, 1.44] | **0.0007** | **0.0006** | **1.14 [1.05, 1.27]** | **1.74 [1.58, 1.93]** | 3 / 1 / 3 |
| Hadamard int4 vs int4 | **0.57 [0.55, 0.60]** | **0.66 [0.54, 0.83]** | 1.08 [0.86, 1.36] | **1.39 [1.35, 1.44]** | **1.11 [1.08, 1.14]** | **0.53 [0.45, 0.59]** | **0.58 [0.51, 0.67]** | 4 / 1 / 2 |
| Had+center vs center (int4) | **0.61 [0.59, 0.64]** | **0.43 [0.40, 0.46]** | **0.82 [0.70, 0.96]** | **0.67 [0.64, 0.69]** | **0.67 [0.64, 0.69]** | **0.42 [0.39, 0.45]** | **0.52 [0.48, 0.56]** | 7 / 0 / 0 |
| Had+center vs Hadamard (int4) | 0.97 [0.92, 1.02] | **1.87 [1.51, 2.30]** | 0.93 [0.80, 1.12] | **0.0003** | **0.0004** | 0.92 [0.80, 1.08] | **1.56 [1.35, 1.79]** | 2 / 3 / 2 |
| Had+center vs skip first/last | **0.60 [0.57, 0.64]** | **1.29 [1.13, 1.46]** | 0.98 [0.78, 1.24] | **0.51 [0.47, 0.54]** | **0.41 [0.38, 0.43]** | **0.55 [0.50, 0.61]** | 0.93 [0.84, 1.03] | 4 / 2 / 1 |
| Had+center int4 vs KIVI-4 | **1.35** | **2.48** | **1.88** | **1.61** | **1.53** | **2.78** | **3.81** | 0 / 0 / 7 |
| Had+center vs center (int2) | **0.49 [0.48, 0.51]** | **0.38 [0.36, 0.40]** | 1.06 [1.00, 1.13] | **0.50 [0.44, 0.57]** | **0.68 [0.61, 0.78]** | **0.31 [0.29, 0.33]** | **0.48 [0.47, 0.51]** | 6 / 1 / 0 |
| KIVI-2 vs Had+center int2 | **0.70** | **0.29** | **0.54** | **0.35** | **0.33** | **0.26** | **0.18** | 7 / 0 / 0 |

Sample level and book level bootstraps on the spread set gave almost the
same intervals (book level a bit wider for eviction), and the same verdict in
every cell but one (OLMo int4 centered vs int4: significant over samples,
not over books). So the sample order inside a book is not hiding much
extra variance, at least at 20 books.

## Does it hold beyond PG-19?

Same 16 methods on WikiText-103 test (128 samples, that is nearly all of
it: the test set only has 129 chunks of 2305 tokens) and on Python code
(128 samples spread over about 6 MB of codeparrot-clean-valid). Tally of
"A significantly better / ns / B significantly better" over the 7 models:

| A vs B | PG-19 first chunks | PG-19 spread (books) | WikiText-103 | code |
|---|---|---|---|---|
| H2O vs SnapKV | 6 / 1 / 0 | 6 / 1 / 0 | 7 / 0 / 0 | 6 / 1 / 0 |
| SnapKV vs StreamingLLM | 6 / 1 / 0 | 7 / 0 / 0 | 7 / 0 / 0 | 5 / 2 / 0 |
| H2O vs StreamingLLM | 7 / 0 / 0 | 7 / 0 / 0 | 7 / 0 / 0 | 7 / 0 / 0 |
| KIVI-2 vs H2O | 3 / 4 / 0 | 3 / 4 / 0 | 5 / 1 / 1 | 7 / 0 / 0 |
| int4 centered vs int4 | 2 / 2 / 3 | 3 / 1 / 3 | 2 / 1 / 4 | 3 / 1 / 3 |
| Hadamard int4 vs int4 | 4 / 1 / 2 | 4 / 1 / 2 | 5 / 0 / 2 | 5 / 0 / 2 |
| Had+center vs center (int4) | 6 / 1 / 0 | 7 / 0 / 0 | 7 / 0 / 0 | 7 / 0 / 0 |
| Had+center vs Hadamard (int4) | 3 / 2 / 2 | 2 / 3 / 2 | 2 / 2 / 3 | 2 / 2 / 3 |
| Had+center vs skip first/last | 4 / 2 / 1 | 4 / 2 / 1 | 4 / 0 / 3 | 4 / 2 / 1 |
| Had+center int4 vs KIVI-4 | 0 / 0 / 7 | 0 / 0 / 7 | 0 / 0 / 7 | 0 / 0 / 7 |
| KIVI-2 vs Had+center int2 | 7 / 0 / 0 | 7 / 0 / 0 | 7 / 0 / 0 | 7 / 0 / 0 |

(The first column uses sample level CIs; the others too except the second.)

- The eviction ranking is the most stable result we have. Counting the
  three independent data settings (spread PG-19, WikiText, code), H2O beats
  StreamingLLM in 21 of 21 (model, dataset) cells, by 1.5 to 8x, and beats
  SnapKV in 19 of 21. The two exceptions: Granite on PG-19 (tied on both
  PG-19 sample sets) and Qwen2.5 on code.
- **KIVI-2 vs H2O depends on the data.** On PG-19 it is a tie on 4 of 7
  models. On code KIVI-2 wins on every model by 2 to 4x: code repeats
  identifiers from far back, and eviction drops them. (1.7 to 4.2x.) On WikiText KIVI-2
  wins on 5 and H2O wins on Granite.
- The bias collapse and its centering fix show up on every dataset: per
  token int4 on Qwen2 / Qwen2.5 is KL 3 to 6 everywhere, centering cuts it
  1250 to 1750x everywhere.
- Hadamard + centering beats centering alone in 21 of 21 cells (and 6 of 7
  on the first-chunk PG-19 set, OLMo not significant). Its
  comparison with plain Hadamard is the opposite of stable: it depends on
  the model (needed on bias models, a 1.5 to 3.6x loss on Mistral and
  Granite).

## Per layer sensitivity, 128 samples

`python scripts/tables.py layers` (per token int4 keys in one layer only)

| model | all layers | skip first+last | layer 0 | last layer | median other | worst other | L0 / worst other |
|---|---|---|---|---|---|---|---|
| Qwen2.5-7B | 4.84 [4.75, 4.94] | 0.00497 [0.00467, 0.0053] | 4.75 [4.65, 4.84] | 0.139 [0.124, 0.155] | 0.000686 [0.000672, 0.0007] (L8) | 0.00346 [0.00312, 0.00381] (L1) | 1370 [1250, 1520] |
| Qwen3-8B | 0.0109 [0.0101, 0.0117] | 0.0092 [0.00853, 0.00994] | 0.00273 [0.00243, 0.00315] | 0.000711 [0.000697, 0.000725] | 0.000911 [0.00089, 0.000932] (L15) | 0.00333 [0.00268, 0.00407] (L5) | 0.82 [0.64, 1.08] ns |

- Qwen2.5-7B: confirmed with tight intervals. Layer 0 alone is 98% of the
  all-layer KL, and about 1400x the worst other layer. The last layer is
  the clear second (0.14, 40x the next one). The 16 sample run had the last
  layer at 0.112, which is just outside the new interval; the qualitative
  picture is unchanged.
- Qwen3-8B: the journal said layer 0 is "still the most sensitive single
  layer". With 128 samples layer 5 is at least as bad (0.0033 vs 0.0027,
  not significantly different), and layers 0 and 5 are both about 3x the
  median. So on Qwen3 there is no special first layer, only a couple of
  layers that are somewhat worse than the rest.

## PPL delta

`python scripts/tables.py quant --metric ppl_delta --spread`. Because PPL is
exp of the mean NLL, its CI comes from resampling the per sample NLLs of
base and test together. On the spread PG-19 set the PPL delta CI includes 0
for int8 on 6 of 7 models, and for KIVI-4 on 5 of 7, while the KL CIs of
the same rows are tight and far from 0. That is the Dutta et al. point again,
now with error bars: at 2k and 128 samples, PPL cannot see a 4 bit cache at
all, and KL can.

Top-1 agreement (`--metric top1`) gives the same verdicts as KL for the
eviction ranking, but **not for KIVI-2 vs H2O**. On PG-19, top-1 says H2O is
significantly better on 6 of 7 models (first chunks) or 4 of 7 (spread),
including Qwen2 and Qwen2.5 on the first-chunk set, where KIVI-2 has the
significantly lower KL. On code, where KIVI-2 has 2 to 4x lower KL, top-1
only favours it on 4 models, by 1 to 3%. My reading: KIVI-2 shifts every
distribution a little (more argmax flips between near ties), H2O leaves
most tokens alone and breaks a few badly. Which one is "better" depends on
the metric, so the paper should report both and not name a winner from one
of them.

## 8k context, eviction (Qwen2.5-7B, Qwen3-8B)

128 samples, PG-19, first chunks and spread (8448 token chunks, so the
first-chunk set again covers only a few books). Mean KL, spread set:

| method | mem | Qwen2.5-7B | Qwen3-8B |
|---|---|---|---|
| KIVI-4 | 0.32 | 0.00144 [0.0014, 0.00148] | 0.00185 [0.00178, 0.00194] |
| KIVI-2 | 0.20 | 0.0265 [0.0253, 0.0277] | 0.0342 [0.0326, 0.0358] |
| StreamingLLM 25% | 0.25 | 0.0562 [0.0478, 0.0661] | 0.0749 [0.0636, 0.0876] |
| SnapKV 25% | 0.25 | 0.037 [0.0306, 0.0442] | 0.044 [0.0361, 0.0536] |
| H2O 25% | 0.25 | 0.025 [0.0217, 0.0287] | 0.0285 [0.0243, 0.0334] |
| StreamingLLM 12.5% | 0.125 | 0.0899 [0.079, 0.102] | 0.117 [0.103, 0.132] |
| SnapKV 12.5% | 0.125 | 0.0678 [0.0582, 0.0779] | 0.0836 [0.0718, 0.0967] |
| H2O 12.5% | 0.125 | 0.05 [0.044, 0.0563] | 0.0591 [0.0517, 0.0672] |

Paired (book bootstrap on the spread set): H2O vs SnapKV 0.65 to 0.74,
SnapKV vs StreamingLLM 0.59 to 0.75, significant in all 8 (model, budget)
cells and also on the first-chunk set. The journal's "same ranking in all 8
cells" holds. KIVI-2 (0.20 memory) vs H2O at 25%: tie on Qwen2.5 (1.06
[0.95, 1.20]); on Qwen3 tie on the first chunks (1.10 [0.96, 1.28]) and H2O
better on the spread set (1.20 [1.06, 1.38]).

## Journal claims, with CIs

Holds:

- H2O < StreamingLLM at 25% memory: all 7 models, all 4 data settings. The
  "about 2x" in the journal is about right on the low end: 1.5x (Qwen2.5
  on code) to 8x (Mistral on WikiText).
- SnapKV < StreamingLLM: all 7 models on spread PG-19 and WikiText. On the
  first-chunk PG-19 set Qwen2-7B is not significant, on code Qwen2 and
  Granite are not.
- Bias models collapse under per token int4 and the no-bias ones do not.
  Every dataset, KL 3 to 6 vs 0.0008 to 0.018.
- Centering fixes the collapse (1250 to 1750x), every dataset.
- Hadamard + centering beats centering alone: 21 of 21 cells.
- Hadamard alone helps the no-bias models and hurts the bias ones: holds
  for Falcon, Mistral, Qwen3, Granite on every dataset. OLMo is not
  significant on PG-19 and helped on WikiText / code.
- KIVI-2 beats both centered per token int2 variants on every model and
  dataset. The journal's "2-10x" for centered int2 is about right (1.6x on
  OLMo to 14x on Qwen3).
- KIVI-4 beats Hadamard + centering on every model and dataset (1.25 to
  4.5x), but it also uses more memory (0.36 vs 0.31), so this is not a same
  budget result. Plain Hadamard int4 ties or beats KIVI-4 on OLMo
  WikiText (0.00060 vs 0.00068).
- Qwen2.5-7B per layer picture: layer 0 dominates, last layer second.

Does not hold, or needs rewording:

- "The ranking H2O < SnapKV < StreamingLLM holds on all 7 models." On
  Granite H2O and SnapKV are tied (0.93 to 1.05, CI includes 1, on both
  PG-19 sample sets). The journal's own numbers already showed it (0.031
  vs 0.030).
- "Falcon / Mistral / Qwen2 favour KIVI-2, OLMo / Qwen3 are about even." On
  PG-19 KIVI-2 is significantly better on Falcon, Qwen2 and Qwen2.5;
  Mistral is a tie (1.03 and 0.92 on the two sample sets). And on top-1
  agreement the verdict flips to H2O on most models. Better: "on PG-19 the
  two are within about 25% of each other on most models and which wins
  depends on the metric; on code KIVI-2 is 1.7 to 4x better everywhere".
- "Centering alone is neutral (Falcon, Mistral) or a bit worse." Mistral is
  2.3 to 3.5x worse with centering, significant on every dataset. Only
  Falcon is close to neutral (within about 10% either way).
- "The best int4 recipe overall is Hadamard + centering: best or within
  noise of best on every model." Not on Mistral (plain Hadamard is 1.9x
  better, plain int4 is also better) and not on Granite (plain Hadamard
  1.6x better). The fair summary is: Hadamard + centering is the only 4 bit
  per token recipe that never collapses, and it costs up to 3.6x (Granite
  on WikiText) against the best recipe for a given model.
- "On Qwen3-8B layer 0 is still the most sensitive single layer." Not
  significant against layer 5.

- "At similar memory quantization still wins: KIVI-2 at 0.20 memory has
  the same KL as H2O at 0.25" (8k). Still true that they are close, but on
  Qwen3-8B with spread samples H2O is now significantly better (KIVI-2 is
  1.2x [1.06, 1.38] worse). KIVI-2 does use 20% less memory.

Not rechecked here: everything at 8k except the eviction ranking above,
the tiered chain table, latency, and the per layer runs of the other five
models (still 16 samples). The tiered chain conclusions with large gaps
(uniform 4 bit 5 to 7x better than the best chain, raw score 4 to 10x
worse than recency) are far outside what sample noise did anywhere above,
but the 10 to 25% "score_norm beats recency" claim is exactly the size of
difference that needs a paired test before it goes in the paper.

## Caveats

- 13 comparisons x 7 models x 4 data settings is about 360 tests. At 95%
  a handful of the bold cells near 1 (e.g. 0.90, 1.11) are expected to be
  false positives. The large effects (anything beyond about 1.3x) are not
  in question; I would not quote anything between 0.9 and 1.1 as a result.
- Percentile bootstrap undercovers a little on skewed data (the unit test
  on exponential data gets about 93% coverage at nominal 95%).
- WikiText-103 test only has 129 chunks at 2k context, so "128 spread
  samples" there is basically the whole test set.
- Still one context length (2k) for most of this.
