# Do the 7-8B results hold on bigger models?

Everything so far was measured on 7-8B models. This note reruns the main
quantization and eviction table on 14B to 72B models and checks three
findings:

- (a) per token int4 keys collapse on the k_proj bias models (Qwen2 /
  Qwen2.5, KL 4-5), because of a near constant key channel at layer 0 and
  the last layer; centering fixes it, Hadamard alone makes it worse, KIVI is
  immune, layer 0 carries about 98% of the damage.
- (b) eviction ranking at 25% budget: H2O <= SnapKV < StreamingLLM.
- (c) PPL delta CIs include 0 for int8 / KIVI-4 while KL is clearly above 0.

Short version: (b) and (c) hold. (a) does not carry over as stated. The
collapse is not a property of "models with a k_proj bias", it is a property
of particular checkpoints whose bias (and so one key channel) is huge.
Qwen2.5-14B, 32B and 72B have the bias but it is 8 to 20x smaller, there is
no near constant channel, and per token int4 is as harmless there as on any
other model. The mechanism itself (constant channel -> per token int4
breaks) still predicts every model we have, including three small Qwen2.5
sizes run as a side check.

## Setup

Same settings as the spread PG-19 rows in `docs/findings/stats.md`: 2k
context, 256 scored tokens, 128 samples spread over the 20 PG-19 test books
(`--spread`), bf16 weights, bf16 cache baseline. 95% CIs are percentile
bootstrap over samples (4k resamples), not over books.

Models:

| model | k_proj bias | QK norm | layers | GPUs |
|---|---|---|---|---|
| Qwen/Qwen2.5-14B | yes | no | 48 | 1 H100 |
| Qwen/Qwen2.5-32B | yes | no | 64 | 1 H100 |
| Qwen/Qwen2.5-72B | yes | no | 80 | 2 H100, `device_map=auto` |
| mistralai/Mistral-Small-24B-Base-2501 | no | no | 40 | 1 H100 |
| Qwen/Qwen3-14B | no | yes | 40 | 1 H100 |

All base checkpoints except Qwen3-14B, which is the post-trained hybrid
checkpoint, the same kind as the Qwen3-8B used in the 7-8B runs. Mistral-Small
is not gated, uses plain GQA attention with no sliding window or
softcapping, and runs through the `kvlab` attention function unchanged. The
72B model is in bf16 split over two GPUs by `device_map=auto` (about 70 GB
on each), no weight quantization. Daytona v0 accepts `gpu=2` in
`Resources`, so `box.py up --gpus 2` was enough.

The 7-8B reference columns are the existing spread PG-19 files of the same
harness, so the reference numbers differ a little from the main table in
stats.md, which uses the first-chunk sample set. The per layer reference
rows for the 7-8B models are first-chunk runs (no spread per layer run
exists for them).

Scripts:

- `scripts/sweep_scale.sh`: the main sweep (14 methods, per layer key
  sensitivity, `key_outliers.py`, WikiText for 32B).
- `scripts/sweep_scale_small.sh`: Qwen2.5-0.5B / 1.5B / 3B, quant methods
  only, plus `scripts/kbias_stats.py` (size of the k_proj bias read from the
  checkpoints).
- `scripts/sweep_scale_center.sh`: centering split into keys and values on
  32B and 72B (follow up, see below).
- `scripts/scale_tables.py main|sig|ppl|layers|outliers|ladder|center`
  prints every table in this note.
- `kvlab.eval.kl` and `key_outliers.py` got a `--device-map` option
  (default off, so old runs are unchanged).

## Main table, PG-19 spread

Mean KL [95% CI]. `python scripts/scale_tables.py main`

Bias family (Qwen2.5):

| method | mem | Qwen2.5-7B | Qwen2.5-14B | Qwen2.5-32B | Qwen2.5-72B |
|---|---|---|---|---|---|
| int8 | 0.52 | 0.000893 [0.000852, 0.000941] | 0.000791 [0.000775, 0.000807] | 0.000677 [0.000664, 0.00069] | 0.000665 [0.000648, 0.000681] |
| int4 | 0.31 | 4.89 [4.77, 5.01] | 0.0033 [0.00298, 0.00369] | 0.00202 [0.00188, 0.00219] | 0.00178 [0.0016, 0.00201] |
| int4 centered | 0.31 | 0.00317 [0.00303, 0.00332] | 0.00389 [0.00366, 0.00415] | 0.0025 [0.00228, 0.00277] | 0.00486 [0.00443, 0.00539] |
| int4 skip first/last | 0.36 | 0.00521 [0.00488, 0.00562] | 0.00333 [0.00299, 0.00375] | 0.002 [0.00186, 0.00218] | 0.00175 [0.00158, 0.00199] |
| Hadamard int4 | 0.31 | 5.42 [5.35, 5.49] | 0.00213 [0.00198, 0.00231] | 0.00156 [0.00144, 0.00171] | 0.00139 [0.00129, 0.00151] |
| Hadamard int4 centered | 0.31 | 0.00211 [0.00204, 0.00219] | 0.00254 [0.00235, 0.0028] | 0.00158 [0.00152, 0.00166] | 0.00334 [0.00297, 0.0038] |
| KIVI-4 | 0.36 | 0.00137 [0.00134, 0.00141] | 0.00151 [0.00147, 0.00156] | 0.0011 [0.00108, 0.00112] | 0.00114 [0.00109, 0.00119] |
| int2 centered | 0.19 | 0.108 [0.102, 0.114] | 0.0957 [0.0904, 0.102] | 0.0525 [0.0499, 0.0554] | 0.901 [0.828, 0.972] |
| Hadamard int2 centered | 0.19 | 0.074 [0.0666, 0.085] | 0.0561 [0.0536, 0.059] | 0.0321 [0.0304, 0.0339] | 0.109 [0.0992, 0.121] |
| KIVI-2 | 0.24 | 0.0241 [0.0231, 0.0252] | 0.0208 [0.02, 0.0218] | 0.0125 [0.0119, 0.0132] | 0.0161 [0.0152, 0.0173] |
| StreamingLLM 25% | 0.25 | 0.0801 [0.0709, 0.09] | 0.0783 [0.0697, 0.0874] | 0.0797 [0.0703, 0.0896] | 0.0746 [0.0657, 0.0845] |
| SnapKV 25% | 0.25 | 0.0454 [0.0395, 0.0512] | 0.0369 [0.0322, 0.0417] | 0.0354 [0.0308, 0.0402] | 0.0322 [0.0277, 0.037] |
| H2O 25% | 0.25 | 0.032 [0.0282, 0.0361] | 0.03 [0.0269, 0.0334] | 0.0276 [0.0246, 0.0309] | 0.0215 [0.019, 0.0242] |

Controls without a key bias:

| method | mem | Mistral-7B | Mistral-Small-24B | Qwen3-8B | Qwen3-14B |
|---|---|---|---|---|---|
| int8 | 0.52 | 0.000312 [0.000306, 0.000319] | 0.000461 [0.000448, 0.000475] | 0.000966 [0.000943, 0.00099] | 0.000795 [0.000774, 0.000816] |
| int4 | 0.31 | 0.00207 [0.00183, 0.00233] | 0.00148 [0.00136, 0.00162] | 0.0111 [0.01, 0.0123] | 0.00659 [0.00617, 0.00708] |
| int4 centered | 0.31 | 0.00596 [0.00561, 0.00631] | 0.00256 [0.00239, 0.00275] | 0.0126 [0.0117, 0.0137] | 0.00776 [0.00727, 0.00831] |
| int4 skip first/last | 0.36 | 0.00198 [0.00174, 0.00225] | 0.00143 [0.00132, 0.00155] | 0.00968 [0.00864, 0.0109] | 0.00635 [0.00593, 0.00683] |
| Hadamard int4 | 0.31 | 0.00136 [0.00111, 0.00169] | 0.00114 [0.00106, 0.00123] | 0.00582 [0.00497, 0.00689] | 0.00292 [0.00272, 0.00316] |
| Hadamard int4 centered | 0.31 | 0.00255 [0.00243, 0.00267] | 0.00159 [0.00149, 0.00172] | 0.00535 [0.00505, 0.00568] | 0.00386 [0.00354, 0.00426] |
| KIVI-4 | 0.36 | 0.00103 [0.000988, 0.00107] | 0.000971 [0.000926, 0.00102] | 0.00192 [0.00186, 0.00199] | 0.00151 [0.00147, 0.00156] |
| int2 centered | 0.19 | 0.203 [0.193, 0.216] | 0.065 [0.0592, 0.072] | 0.465 [0.434, 0.5] | 0.22 [0.21, 0.23] |
| Hadamard int2 centered | 0.19 | 0.0778 [0.074, 0.0819] | 0.0311 [0.0285, 0.0342] | 0.145 [0.138, 0.152] | 0.112 [0.106, 0.118] |
| KIVI-2 | 0.24 | 0.0228 [0.0218, 0.0238] | 0.0136 [0.0127, 0.0147] | 0.0377 [0.0361, 0.0395] | 0.0267 [0.0253, 0.0283] |
| StreamingLLM 25% | 0.25 | 0.119 [0.0985, 0.141] | 0.0745 [0.066, 0.0833] | 0.107 [0.0962, 0.119] | 0.0933 [0.0824, 0.105] |
| SnapKV 25% | 0.25 | 0.0356 [0.0307, 0.0413] | 0.0342 [0.0301, 0.0386] | 0.0624 [0.055, 0.07] | 0.0496 [0.0428, 0.0567] |
| H2O 25% | 0.25 | 0.0248 [0.0205, 0.03] | 0.028 [0.0246, 0.0319] | 0.0406 [0.0356, 0.0463] | 0.0346 [0.0304, 0.0395] |

## (a) The bias collapse

### It is gone from 14B up

Per token int4 is KL 0.0033 / 0.0020 / 0.0018 on Qwen2.5-14B / 32B / 72B,
against 4.89 on Qwen2.5-7B. That is the normal range for a model without
any key problem (Mistral-Small-24B 0.0015, Mistral-7B 0.0021). Hadamard int4
is the same story (0.0014 to 0.0021, not 5.4).

The key structure explains why. `key_outliers.py` (const = |mean|/std over
tokens of the largest key channel; eff err = int4 error on the token varying
part of K, per token / per channel / Hadamard):

| model | k bias | qk norm | L0 const | L0 eff err tok / chan / had | last const | last eff err tok | median const | median eff err tok |
|---|---|---|---|---|---|---|---|---|
| Qwen2.5-0.5B | True | False | 1703 | 0.41 / 0.04 / 0.32 | 5 | 0.16 | 6 | 0.14 |
| Qwen2.5-1.5B | True | False | 202 | 2.64 / 0.06 / 2.29 | 4 | 0.13 | 8 | 0.13 |
| Qwen2.5-3B | True | False | 112 | 1.01 / 0.06 / 0.93 | 6 | 0.17 | 8 | 0.13 |
| Qwen2-7B | True | False | 398 | 1.94 / 0.06 / 1.33 | 258 | 1.73 | 11 | 0.13 |
| Qwen2.5-7B | True | False | 332 | 1.93 / 0.06 / 1.42 | 276 | 1.74 | 12 | 0.14 |
| Qwen2.5-14B | True | False | 21 | 0.30 / 0.06 / 0.23 | 11 | 0.16 | 9 | 0.13 |
| Qwen2.5-32B | True | False | 22 | 0.31 / 0.05 / 0.23 | 13 | 0.17 | 10 | 0.13 |
| Qwen2.5-72B | True | False | 0 | 0.09 / 0.05 / 0.08 | 9 | 0.16 | 11 | 0.15 |
| Mistral-7B | False | False | 0 | 0.14 / 0.05 / 0.12 | 8 | 0.12 | 7 | 0.13 |
| Mistral-Small-24B | False | False | 0 | 0.10 / 0.06 / 0.10 | 0 | 0.11 | 6 | 0.12 |
| Qwen3-8B | False | True | 7 | 0.36 / 0.06 / 0.22 | 6 | 0.20 | 4 | 0.14 |
| Qwen3-14B | False | True | 6 | 0.48 / 0.07 / 0.20 | 5 | 0.20 | 3 | 0.12 |

The 14B-72B models have a k_proj bias, but no near constant channel (const
0 to 22, against 332 to 398 at 7B), and their per token int4 error on the
varying part of the keys is 0.09 to 0.31, the same as the no-bias models.

The bias itself is much smaller. Largest |k_proj bias| entry, read from the
checkpoints (`scripts/kbias_stats.py`), next to per token int4 KL. The three
small Qwen2.5 sizes were added as a side check (quant methods only, same
settings):

| model | layers | max k bias L0 | max k bias last | int4 | int4 centered | Hadamard int4 | KIVI-4 |
|---|---|---|---|---|---|---|---|
| Qwen2.5-0.5B | 24 | 130 | 7 | 2.09 [1.89, 2.3] | 0.346 [0.292, 0.408] | 1.51 [1.32, 1.7] | 0.00347 [0.00337, 0.00358] |
| Qwen2.5-1.5B | 28 | 316 | 7 | 5.42 [5.34, 5.51] | 0.00627 [0.00604, 0.00651] | 5.45 [5.37, 5.52] | 0.00244 [0.00238, 0.0025] |
| Qwen2.5-3B | 36 | 92 | 11 | 0.621 [0.585, 0.657] | 0.00569 [0.00541, 0.006] | 0.258 [0.243, 0.274] | 0.00205 [0.00199, 0.00212] |
| Qwen2-7B | 28 | 166 | 404 | 3.93 [3.83, 4.03] | 0.00286 [0.00275, 0.00297] | 5.47 [5.39, 5.55] | 0.00119 [0.00116, 0.00122] |
| Qwen2.5-7B | 28 | 171 | 414 | 4.89 [4.77, 5.01] | 0.00317 [0.00303, 0.00332] | 5.42 [5.35, 5.49] | 0.00137 [0.00134, 0.00141] |
| Qwen2.5-14B | 48 | 22 | 15 | 0.0033 [0.00298, 0.00369] | 0.00389 [0.00366, 0.00415] | 0.00213 [0.00198, 0.00231] | 0.00151 [0.00147, 0.00156] |
| Qwen2.5-32B | 64 | 22 | 15 | 0.00202 [0.00188, 0.00219] | 0.0025 [0.00228, 0.00277] | 0.00156 [0.00144, 0.00171] | 0.0011 [0.00108, 0.00112] |
| Qwen2.5-72B | 80 | 18 | 11 | 0.00178 [0.0016, 0.00201] | 0.00486 [0.00443, 0.00539] | 0.00139 [0.00129, 0.00151] | 0.00114 [0.00109, 0.00119] |

So within one family, every checkpoint up to 7B has a layer 0 bias entry of
90 to 320 and collapses (KL 0.6 to 5.4), and every checkpoint from 14B up
has at most 22 and does not. The 7B models are also the only ones where the
last layer has a huge bias (about 400), which is why the last layer was the
second worst layer only there. This is 8 checkpoints of one family, so it is
a strong pattern, not a proof that bias size is the cause; the near
constant channel (const) is the more direct predictor and it lines up with
KL in all 12 models above.

What this means for the old claim: "the collapse lines up exactly with
k_proj bias" was true for the 7 models we had, but having the bias is not
what matters. It should be stated as "models with a near constant key
channel collapse; in our set those are the Qwen2 / Qwen2.5 checkpoints up to
7B, whose k_proj bias has entries of 100 to 400".

The rest of (a), at 14B-72B:

- **Centering fixes it**: nothing to fix any more. Centering now costs a
  bit, as on the no-bias models: int4 centered vs int4 is 1.18x [1.06, 1.30]
  (14B), 1.24x [1.15, 1.35] (32B), 2.74x [2.37, 3.10] (72B). The 72B cost
  is mostly from centering the values, see below.
- **Hadamard alone makes it worse**: flips. Hadamard int4 vs int4 is 0.65x
  (14B), 0.77x (32B), 0.78x (72B), all significant, the same direction as
  every no-bias model. On 7B it was 1.11x worse.
- **KIVI is immune**: holds everywhere. KIVI-4 is 0.0011 to 0.0015 and the
  per channel eff err at layer 0 and the last layer is 0.04 to 0.07 in
  every model. KIVI-4 is
  still the best 4 bit method in every column (Had+center int4 / KIVI-4 =
  1.4 to 2.9x), at 0.36 vs 0.31 memory.
- **Layer 0 carries ~98%**: no. See the per layer table.

On the small models: Qwen2.5-0.5B is the one case where centering does not
fully fix the collapse (2.09 -> 0.35, against 0.006 on 1.5B and 3B). Its
layer 0 channel is the most constant of all (const 1700) but the per token
error at layer 0 is only 0.41, so something else is going on there too. Not
followed up.

### Per layer key sensitivity

Per token int4 keys (values bf16) in one layer at a time.
`python scripts/scale_tables.py layers`. The 14B and 32B runs cover every
layer; the others a subset (listed). L0 / all is layer 0 alone over all
layers quantized.

| model | samples | layers run | all layers | skip first+last | layer 0 | layer 1 | last layer | median other | worst other | L0 / all |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-7B | first chunks | all | 4.84 [4.75, 4.94] | 0.00497 [0.00467, 0.0053] | 4.75 [4.65, 4.84] | 0.00346 [0.00312, 0.00381] | 0.139 [0.124, 0.155] (L27) | 0.000686 [0.000672, 0.0007] (L8) | 0.00346 [0.00312, 0.00381] (L1) | 98% |
| Qwen2.5-14B | spread | all | 0.00309 [0.00277, 0.00348] | 0.0031 [0.00278, 0.0035] | 0.000813 [0.000795, 0.000833] | 0.0008 [0.000781, 0.00082] | 0.000444 [0.000434, 0.000454] (L47) | 0.000734 [0.000719, 0.000749] (L18) | 0.00122 [0.000994, 0.0015] (L3) | 26% |
| Qwen2.5-32B | spread | all | 0.00191 [0.00177, 0.0021] | 0.0019 [0.00176, 0.0021] | 0.000697 [0.000682, 0.000713] | 0.000671 [0.000658, 0.000683] | 0.000374 [0.000366, 0.000382] (L63) | 0.00064 [0.000629, 0.000651] (L23) | 0.000828 [0.000751, 0.000932] (L3) | 36% |
| Qwen2.5-72B | spread | 0,1,2,3,20,40,60,78,79 | 0.00167 [0.0015, 0.00191] | 0.00165 [0.00148, 0.00189] | 0.000669 [0.000654, 0.000686] | 0.000715 [0.000678, 0.000764] | 0.000275 [0.000269, 0.000282] (L79) | 0.000625 [0.00061, 0.00064] (L20) | 0.000949 [0.000804, 0.00117] (L3) | 40% |
| Mistral-7B | first chunks | all | 0.0017 | 0.00164 | 0.000307 | 0.000475 | 0.000153 (L31) | 0.000249 (L17) | 0.000817 (L4) | 18% |
| Mistral-Small-24B | spread | 0,1,2,10,20,30,38,39 | 0.00129 [0.00118, 0.00142] | 0.00124 [0.00114, 0.00136] | 0.000456 [0.000442, 0.000469] | 0.000552 [0.000506, 0.000612] | 0.000221 [0.000214, 0.000229] (L39) | 0.000426 [0.000413, 0.000439] (L10) | 0.000593 [0.000519, 0.000687] (L2) | 35% |
| Qwen3-8B | first chunks | all | 0.0109 [0.0101, 0.0117] | 0.0092 [0.00853, 0.00994] | 0.00273 [0.00243, 0.00315] | 0.000959 [0.000929, 0.000993] | 0.000711 [0.000697, 0.000725] (L35) | 0.000911 [0.00089, 0.000932] (L15) | 0.00333 [0.00268, 0.00407] (L5) | 25% |
| Qwen3-14B | spread | 0,1,2,12,24,36,38,39 | 0.00651 [0.00608, 0.00701] | 0.00626 [0.00585, 0.00675] | 0.000871 [0.000837, 0.000911] | 0.000738 [0.000721, 0.000756] | 0.000639 [0.000627, 0.00065] (L39) | 0.000728 [0.000709, 0.00075] (L2) | 0.000749 [0.000732, 0.000767] (L12) | 13% |

On the big Qwen2.5 models the profile is flat, like the no-bias models:
layer 0 is about the median layer (0.0007 to 0.0008), the last layer is the
*least* sensitive one in each run (checked over all layers for 14B and
32B), and the worst single layer (L3 in all
three) is only 1.3 to 1.7x the median. Skipping the first and last layer
changes nothing (0.00309 vs 0.00310 on 14B). The "L0 / all" column means
little once nothing dominates: single layer KLs do not add up to the all
layer KL (on 14B the 48 single layer values sum to 0.035, 11x the all layer
0.0031), so 26-40% is not a share of the damage and does not make layer 0
special.

## The 72B centering anomaly

One thing that does change with size and was not expected: centering hurts
a lot on 72B. int2 centered (keys and values) goes to KL 0.90, against 0.05
on 32B and 0.11 on 7B, and centered int4 is 2.7x worse than plain int4.
Splitting centering into keys and values (`scripts/sweep_scale_center.sh`,
`python scripts/scale_tables.py center`):

| method | mem | Qwen2.5-32B | Qwen2.5-72B |
|---|---|---|---|
| K2 V2 | 0.19 | 0.0552 [0.0521, 0.0589] | 0.142 [0.121, 0.166] |
| K2 V2, center keys | 0.19 | 0.0448 [0.0427, 0.0472] | 0.0566 [0.0509, 0.0651] |
| K2 V2, center both | 0.19 | 0.0525 [0.0499, 0.0554] | 0.901 [0.828, 0.972] |
| K2 only | 0.62 | 0.0486 [0.0459, 0.0519] | 0.135 [0.11, 0.169] |
| K2 only, centered | 0.62 | 0.0382 [0.0362, 0.0404] | 0.0514 [0.0459, 0.0599] |
| V2 only | 0.62 | 0.00328 [0.00313, 0.00343] | 0.00258 [0.00241, 0.00282] |
| V2 only, centered | 0.62 | 0.0141 [0.0134, 0.0151] | 0.521 [0.471, 0.573] |
| K4 V4 | 0.31 | 0.00202 [0.00188, 0.00219] | 0.00178 [0.0016, 0.00201] |
| K4 V4, center keys | 0.31 | 0.0021 [0.00191, 0.00234] | 0.00247 [0.00226, 0.00273] |
| K4 V4, center both | 0.31 | 0.0025 [0.00228, 0.00277] | 0.00486 [0.00443, 0.00539] |
| V4 only, centered | 0.69 | 0.00126 [0.00122, 0.0013] | 0.00334 [0.003, 0.00379] |

- Centering the **values** is what breaks: V2 alone goes from 0.0026 to
  0.52 on 72B (200x), and from 0.0033 to 0.014 on 32B (4x). Value centering
  hurts on both, a lot more on 72B.
- Centering the **keys** still helps at 2 bits (72B: 0.135 -> 0.051, 32B:
  0.049 -> 0.038), and is roughly neutral at 4 bits.
- So `center=1` (both) was the wrong default for these models;
  `center=k` is the safe choice. With keys only centered, 72B int2 is 0.057,
  in line with 32B.

A guess at the reason, not tested: attention sink tokens usually have
values close to zero and get a large share of attention. Per token
quantization of a near zero vector is almost exact. Centering replaces that
vector with minus the channel mean, which is not small, so the token that
gets the most attention now carries a real quantization error. Checking it
needs a centering variant that leaves the first tokens alone (a change to
`methods.py`, which is out of scope for this branch). The same thing may be
behind centering being 2.9x worse on Mistral-7B in stats.md.

## (b) Eviction ranking

Paired bootstrap, ratio of mean KL A / B [95% CI] (share of samples where A
is lower), bold = CI of the difference excludes 0.
`python scripts/scale_tables.py sig`

| A vs B | Qwen2.5-7B | Qwen2.5-14B | Qwen2.5-32B | Qwen2.5-72B | Mistral-7B | Mistral-Small-24B | Qwen3-8B | Qwen3-14B |
|---|---|---|---|---|---|---|---|---|
| H2O vs SnapKV | **0.706 [0.648, 0.77]** (80%) | **0.812 [0.753, 0.881]** (65%) | **0.781 [0.721, 0.849]** (66%) | **0.668 [0.601, 0.742]** (76%) | **0.696 [0.576, 0.862]** (85%) | **0.82 [0.724, 0.933]** (66%) | **0.651 [0.598, 0.707]** (88%) | **0.697 [0.63, 0.769]** (78%) |
| SnapKV vs StreamingLLM | **0.566 [0.524, 0.611]** (91%) | **0.472 [0.434, 0.509]** (98%) | **0.444 [0.408, 0.481]** (98%) | **0.432 [0.395, 0.468]** (97%) | **0.3 [0.244, 0.371]** (93%) | **0.459 [0.427, 0.493]** (100%) | **0.581 [0.541, 0.622]** (93%) | **0.532 [0.49, 0.575]** (97%) |
| H2O vs StreamingLLM | **0.4 [0.361, 0.439]** (95%) | **0.383 [0.35, 0.418]** (94%) | **0.347 [0.314, 0.383]** (95%) | **0.288 [0.256, 0.323]** (97%) | **0.209 [0.161, 0.274]** (97%) | **0.376 [0.336, 0.42]** (97%) | **0.378 [0.341, 0.418]** (97%) | **0.371 [0.333, 0.411]** (95%) |
| KIVI-2 vs H2O | **0.753 [0.675, 0.849]** (56%) | **0.695 [0.628, 0.769]** (72%) | **0.453 [0.408, 0.502]** (90%) | **0.75 [0.655, 0.858]** (60%) | 0.917 [0.762, 1.1] (37%) | **0.486 [0.425, 0.558]** (88%) | 0.929 [0.818, 1.05] (39%) | **0.771 [0.677, 0.876]** (52%) |
| int4 centered vs int4 | **0.000648 [0.000615, 0.000683]** (100%) | **1.18 [1.06, 1.3]** (17%) | **1.24 [1.15, 1.35]** (16%) | **2.74 [2.37, 3.1]** (2%) | **2.88 [2.54, 3.28]** (3%) | **1.73 [1.58, 1.87]** (5%) | **1.14 [1.04, 1.26]** (24%) | **1.18 [1.09, 1.27]** (24%) |
| Hadamard int4 vs int4 | **1.11 [1.09, 1.13]** (16%) | **0.647 [0.576, 0.725]** (94%) | **0.774 [0.696, 0.863]** (89%) | **0.783 [0.681, 0.884]** (84%) | **0.657 [0.538, 0.818]** (93%) | **0.772 [0.703, 0.841]** (86%) | **0.525 [0.446, 0.625]** (95%) | **0.443 [0.408, 0.478]** (99%) |
| Had+center vs center (int4) | **0.666 [0.639, 0.692]** (99%) | **0.653 [0.601, 0.721]** (96%) | **0.632 [0.572, 0.695]** (98%) | **0.688 [0.621, 0.768]** (90%) | **0.427 [0.404, 0.452]** (100%) | **0.623 [0.598, 0.649]** (98%) | **0.423 [0.393, 0.454]** (99%) | **0.497 [0.456, 0.545]** (97%) |
| Had+center vs Hadamard (int4) | **0.000389 [0.000375, 0.000405]** (100%) | **1.19 [1.08, 1.33]** (16%) | 1.01 [0.921, 1.1] (28%) | **2.41 [2.12, 2.73]** (2%) | **1.87 [1.5, 2.28]** (5%) | **1.39 [1.28, 1.51]** (9%) | 0.919 [0.784, 1.06] (30%) | **1.32 [1.21, 1.45]** (8%) |
| Had+center int4 vs KIVI-4 | **1.53 [1.49, 1.58]** (1%) | **1.68 [1.57, 1.85]** (0%) | **1.44 [1.39, 1.51]** (0%) | **2.94 [2.68, 3.24]** (0%) | **2.48 [2.36, 2.61]** (0%) | **1.64 [1.58, 1.71]** (0%) | **2.78 [2.64, 2.95]** (0%) | **2.55 [2.35, 2.79]** (0%) |
| KIVI-2 vs Had+center int2 | **0.326 [0.282, 0.361]** (100%) | **0.371 [0.356, 0.386]** (100%) | **0.39 [0.367, 0.414]** (99%) | **0.148 [0.137, 0.16]** (100%) | **0.293 [0.277, 0.308]** (100%) | **0.438 [0.418, 0.458]** (100%) | **0.26 [0.25, 0.271]** (100%) | **0.239 [0.226, 0.253]** (100%) |

The ranking H2O < SnapKV < StreamingLLM holds, significantly, on all four
new models, with ratios in the same range as at 7-8B (H2O / SnapKV 0.67 to
0.82, SnapKV / StreamingLLM 0.43 to 0.47). If anything the gap to
StreamingLLM grows a little with size in the Qwen2.5 family (H2O /
StreamingLLM 0.40 -> 0.38 -> 0.35 -> 0.29): StreamingLLM stays at KL about
0.08 at every size while H2O drops from 0.032 to 0.022.

KIVI-2 vs H2O, which was a tie on half the 7-8B models on PG-19, is a clear
KIVI-2 win on every new model (0.45 to 0.77). At 32B and Mistral-Small it is
about 2x. Only KL was compared here, and stats.md showed that top-1
agreement can disagree on exactly this comparison, so I would not turn this
into a general "quantization beats eviction at scale" claim without the
top-1 table (`--metric top1`).

## (c) PPL vs KL

`python scripts/scale_tables.py ppl`. PPL delta [95% CI] for the two mild
methods; KL CIs of the same rows are all tight and far from 0 (see the main
table).

| model | method | mean KL | PPL base | PPL delta | delta CI has 0 |
|---|---|---|---|---|---|
| Qwen2.5-7B | int8 | 0.000893 [0.000852, 0.000941] | 10.724 | -0.0007 [-0.0056, +0.0042] | yes |
| Qwen2.5-7B | KIVI-4 | 0.00137 [0.00134, 0.00141] | 10.724 | +0.0019 [-0.0047, +0.0089] | yes |
| Qwen2.5-14B | int8 | 0.000791 [0.000775, 0.000807] | 9.345 | -0.0012 [-0.0053, +0.0029] | yes |
| Qwen2.5-14B | KIVI-4 | 0.00151 [0.00147, 0.00156] | 9.345 | +0.0070 [+0.0008, +0.0130] | no |
| Qwen2.5-32B | int8 | 0.000677 [0.000664, 0.00069] | 8.925 | +0.0006 [-0.0027, +0.0038] | yes |
| Qwen2.5-32B | KIVI-4 | 0.0011 [0.00108, 0.00112] | 8.925 | +0.0022 [-0.0028, +0.0073] | yes |
| Qwen2.5-72B | int8 | 0.000665 [0.000648, 0.000681] | 8.119 | +0.0008 [-0.0027, +0.0043] | yes |
| Qwen2.5-72B | KIVI-4 | 0.00114 [0.00109, 0.00119] | 8.119 | +0.0017 [-0.0022, +0.0058] | yes |
| Mistral-7B | int8 | 0.000312 [0.000306, 0.000319] | 7.748 | -0.0010 [-0.0034, +0.0013] | yes |
| Mistral-7B | KIVI-4 | 0.00103 [0.000988, 0.00107] | 7.748 | +0.0073 [+0.0031, +0.0115] | no |
| Mistral-Small-24B | int8 | 0.000461 [0.000448, 0.000475] | 8.028 | -0.0012 [-0.0037, +0.0013] | yes |
| Mistral-Small-24B | KIVI-4 | 0.000971 [0.000926, 0.00102] | 8.028 | +0.0058 [+0.0021, +0.0096] | no |
| Qwen3-8B | int8 | 0.000966 [0.000943, 0.00099] | 13.935 | -0.0039 [-0.0120, +0.0042] | yes |
| Qwen3-8B | KIVI-4 | 0.00192 [0.00186, 0.00199] | 13.935 | +0.0048 [-0.0072, +0.0166] | yes |
| Qwen3-14B | int8 | 0.000795 [0.000774, 0.000816] | 12.030 | -0.0021 [-0.0085, +0.0037] | yes |
| Qwen3-14B | KIVI-4 | 0.00151 [0.00147, 0.00156] | 12.030 | +0.0036 [-0.0047, +0.0118] | yes |

Holds. int8: the PPL CI includes 0 on all 4 new models (point estimates
even go negative). KIVI-4: includes 0 on 32B, 72B and Qwen3-14B; on 14B and
Mistral-Small it is just above 0 (lower ends +0.0008 and +0.0021, deltas
under 0.1% of PPL), the same split as Mistral-7B. The point stands as in
stats.md: at 128 x 256 tokens PPL barely sees a 4 bit cache, KL sees every
one of them.

## WikiText, Qwen2.5-32B

Same 14 methods on WikiText-103 test, 128 spread samples (that is nearly the
whole test set). `python scripts/scale_tables.py main --dataset wikitext`

| method | mem | Qwen2.5-7B | Qwen2.5-32B |
|---|---|---|---|
| int8 | 0.52 | 0.000824 [0.000769, 0.000887] | 0.000742 [0.000704, 0.000784] |
| int4 | 0.31 | 5.7 [5.57, 5.84] | 0.00293 [0.00265, 0.00324] |
| int4 centered | 0.31 | 0.00403 [0.00358, 0.00461] | 0.00402 [0.00355, 0.00453] |
| int4 skip first/last | 0.36 | 0.00423 [0.00373, 0.00482] | 0.00285 [0.00258, 0.00315] |
| Hadamard int4 | 0.31 | 6.02 [5.92, 6.12] | 0.00193 [0.00177, 0.0021] |
| Hadamard int4 centered | 0.31 | 0.00255 [0.0023, 0.00283] | 0.0025 [0.00224, 0.00278] |
| KIVI-4 | 0.36 | 0.00165 [0.00152, 0.0018] | 0.00153 [0.00141, 0.00166] |
| int2 centered | 0.19 | 0.121 [0.114, 0.13] | 0.0945 [0.0829, 0.107] |
| Hadamard int2 centered | 0.19 | 0.0757 [0.0685, 0.084] | 0.0547 [0.0477, 0.0623] |
| KIVI-2 | 0.24 | 0.0308 [0.0285, 0.0336] | 0.0221 [0.0198, 0.0247] |
| StreamingLLM 25% | 0.25 | 0.0842 [0.0733, 0.0956] | 0.0744 [0.065, 0.0848] |
| SnapKV 25% | 0.25 | 0.0577 [0.0491, 0.0671] | 0.0385 [0.0323, 0.0448] |
| H2O 25% | 0.25 | 0.0396 [0.034, 0.0458] | 0.0281 [0.024, 0.0326] |

Same picture as PG-19: no collapse at 32B, Hadamard better than plain int4,
the eviction ranking unchanged.

## Summary

| finding | at 14B-72B |
|---|---|
| per token int4 collapses on k_proj bias models | **does not hold.** Qwen2.5-14B/32B/72B have the bias but not the near constant channel; int4 KL 0.002-0.003. The collapse is specific to the Qwen2 / Qwen2.5 checkpoints up to 7B, whose bias is 5-20x larger |
| mechanism: near constant key channel -> per token int4 fails | holds, predicts all 12 models measured |
| centering fixes the collapse | nothing to fix; centering now costs 1.2-2.7x, and centering values is badly wrong on 72B (use `center=k`) |
| Hadamard alone makes bias models worse | flips: Hadamard helps on 14B-72B (0.65-0.78x), like on every no-bias model |
| KIVI immune | holds, KIVI-4 best 4 bit method everywhere |
| layer 0 carries ~98% | does not hold; flat per layer profile, last layer is the least sensitive |
| H2O <= SnapKV < StreamingLLM at 25% | holds on all 4 new models, all significant, similar ratios |
| PPL CI includes 0 for int8 / KIVI-4, KL clearly > 0 | holds (int8 4/4, KIVI-4 2/4 on new models plus Qwen3-14B; the others just above 0) |

## Caveats

- One family carries the whole size axis for the bias question. For
  whatever reason Qwen2.5 14B and up ended up with a small key bias; that is
  about these checkpoints, not about size as such.
  A different family with a key bias at large scale could still collapse.
- CIs are over samples, not over books (no per book index for the new
  tokenizers was built). stats.md found the two gave almost the same
  intervals on the spread set, slightly wider for eviction.
- 2k context only, PG-19 for everything, WikiText only for 32B, no code
  set.
- Per layer runs for 72B and the two controls are subsets (9 and 8 layers).
  The 7-8B per layer reference rows are first-chunk sample sets, the new
  ones spread.
- Qwen3-14B is the post-trained hybrid checkpoint, not a base model (same
  as the Qwen3-8B it is compared with).
- 72B ran split over two GPUs with `device_map=auto`. Same bf16 weights and
  kernels per layer, so no numerical difference is expected, but it is a
  different code path from the single GPU runs.
- The sink token explanation for the value centering problem is a guess.
- Qwen2.5-0.5B is not fully fixed by centering; not followed up.
- About 80 paired tests in the sig table. Ratios within 0.9 to 1.1 should
  not be quoted as results; none of the conclusions above rely on one.
