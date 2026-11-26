# Journal

Running log of what was tried and what came out. Newest at the bottom.

## 2026-11-25: harness smoke test

Setup: Qwen2.5-0.5B (bf16), WikiText-103 test, 8 samples, 1024 context tokens,
256 scored continuation tokens (2048 tokens total). Mac M5 Pro (MPS). This is
only a sanity check of the harness, the sample is far too small for real
conclusions. Raw output: `results/kl_Qwen2.5-0.5B_wikitext_c1024_1795588595.json`.

| method | KV mem | KL mean | KL p99 | KL max | top1 agree | PPL (base 12.71) |
|---|---|---|---|---|---|---|
| identity | 1.00 | 0 | 0 | 0 | 1.000 | 12.71 |
| int8 per token | 0.53 | 0.0033 | 0.038 | 0.18 | 0.972 | 12.73 |
| int4 per token, g32 | 0.31 | 0.408 | 3.57 | 12.1 | 0.710 | 18.74 |
| int2 per token, g32 | 0.19 | 2.41 | 8.84 | 14.5 | 0.304 | 131.3 |
| KIVI 4 bit | 0.40 | 0.0046 | 0.035 | 0.57 | 0.961 | 12.68 |
| KIVI 2 bit | 0.29 | 0.149 | 1.13 | 5.75 | 0.804 | 14.55 |
| K2 / V8 per token | 0.38 | 1.98 | 8.50 | 18.0 | 0.352 | 85.8 |
| K8 / V2 per token | 0.38 | 0.025 | 0.20 | 0.78 | 0.919 | 12.97 |
| window 256 | 0.25 | 4.66 | 15.2 | 22.8 | 0.200 | 1282 |
| StreamingLLM 4 sinks + 252 | 0.25 | 0.244 | 5.78 | 10.8 | 0.835 | 16.28 |

Notes:

- The sanity checks pass: identity gives exactly 0, and the error goes up
  steadily as bits go down.
- Keys are far more fragile than values. At the same memory (0.38), 2 bit
  keys are about 80x worse in mean KL than 2 bit values. This matches the
  KIVI / KVQuant argument and what the TurboQuant MLX ports reported.
- The quantization axis matters more than the bit width. KIVI 2 bit (keys
  per channel) is about 16x better in KL than per token int2, and better than
  per token int4 while using less memory. Qwen keys have strong outlier
  channels, so per token groups mix the large and small channels together.
- Attention sinks are real. Keeping just 4 initial tokens takes a sliding
  window from KL 4.66 to 0.24 at the same budget.
- StreamingLLM and KIVI-2 have similar mean KL (0.24 vs 0.15), but
  StreamingLLM's tail is 5x heavier (p99 5.8 vs 1.1). That is RQ2 showing up
  already: methods with similar means can have very different tails.
- Note that PPL can go *down* (KIVI 4 bit: 12.68 < 12.71) while KL is
  non-zero. PPL alone would call that free, but the distribution did change.
  This is the Dutta et al. point.
- Top-1 agreement for int8 is only 97.2%, which is lower than expected. It is
  probably the outlier channels again (one scale over all 64 dims). Check
  with group=32 and on a bigger model.

Next: repeat on a GPU box with 7-8B models, more samples (at least 64) and
longer contexts. Add H2O, SnapKV, and rotation + quant.

## 2026-11-25: Phase 1 quantization sweep on 7-8B (H100)

Setup: Qwen2.5-7B (base) and Qwen3-8B (the released hybrid checkpoint, see the 2026-11-26 correction), bf16, PG-19, 64 samples x 256 scored
tokens (16k tokens per row), contexts 2k and 8k. One H100 80GB on Daytona.
Raw output: `results/kl_Qwen2.5-7B_pg19_c{2048,8192}_*.json`,
`results/kl_Qwen3-8B_pg19_c{2048,8192}_*.json`. Each config took under a
minute.

Mean KL (top-1 agreement in brackets), 8k context:

| method | mem | Qwen2.5-7B | Qwen3-8B |
|---|---|---|---|
| int8 per token | 0.52 | 0.0012 (.981) | 0.0010 (.985) |
| K8 / V4 | 0.44 | 0.0010 (.982) | 0.0012 (.982) |
| K8 / V2 | 0.38 | 0.0048 (.963) | 0.0099 (.958) |
| int4 per token g32 | 0.31 | **5.52 (.070)** | 0.022 (.938) |
| KIVI 4 bit | 0.32 | 0.0015 (.976) | 0.0036 (.979) |
| KIVI 2 bit | 0.20 | 0.030 (.909) | 0.039 (.909) |
| K4 / V2 | 0.25 | 5.55 (.067) | 0.031 (.924) |
| int2 per token g32 | 0.19 | 6.21 (.027) | 1.13 (.540) |
| window 25% | 0.25 | 0.47 (.672) | 1.06 (.583) |
| StreamingLLM 25% | 0.25 | 0.068 (.896) | 0.093 (.889) |
| StreamingLLM 12.5% | 0.125 | 0.102 (.865) | 0.133 (.860) |

What we see:

- **Per token int4 keys break Qwen2.5-7B completely** (PPL 11 -> 2711). The
  same config is fine on Qwen3-8B (KL 0.02) and was only moderately bad on
  Qwen2.5-0.5B (0.41). So "int4 KV is safe" depends on the model, and a
  method ranking from one model family does not carry over.
- KIVI (keys per channel) works well on both models. KIVI-2 at 20% memory
  beats StreamingLLM at 25% by 2-3x in mean KL.
- Values still tolerate 2 bit much better than keys (K8/V2 is fine
  everywhere).
- Heavy tails show up at 8k on Qwen3-8B: KIVI-2 has mean KL 0.039 but max
  26.9, and K8/V2 has max 33. A few tokens get a completely different
  distribution. This needs a closer look (which tokens, which positions).
- KL barely changes from 2k to 8k for the quant methods. Eviction at a fixed
  25% ratio is also roughly flat, but the absolute budget is 4x bigger at
  8k.

## 2026-11-25: where the Qwen2.5-7B int4 collapse comes from

Per layer sensitivity: per token int4 on keys only (values left in bf16), one
layer at a time, 16 samples, 2k context. Raw output:
`results/kl_Qwen2.5-7B_pg19_c2048_1795595072.json`.

- All 28 layers: KL 5.18
- **Only layer 0: KL 5.06**, so almost all of the damage comes from one layer
- Only layer 27 (the last one): KL 0.112
- Any other single layer: 0.0005 to 0.0011
- All layers except 0: KL 0.115, which is almost entirely the layer 27
  contribution

The fix that follows from this, at 64 samples
(`results/kl_Qwen2.5-7B_pg19_c2048_1795595163.json`):

| method | mem | KL mean | p99 | top1 |
|---|---|---|---|---|
| int4 per token | 0.31 | 4.84 | 13.7 | 0.109 |
| int4, first + last layer kept bf16 | 0.36 | **0.0052** | 0.047 | 0.963 |
| K4/V2, first + last bf16 | 0.30 | 0.0084 | 0.062 | 0.949 |
| int2, first + last bf16 | 0.25 | 0.164 | 1.18 | 0.786 |
| KIVI-2 | 0.24 | 0.024 | 0.159 | 0.912 |
| KIVI-2, first + last bf16 | 0.29 | 0.022 | 0.139 | 0.915 |

Keeping 2 of 28 layers in bf16 costs 5% more memory and cuts KL about 900x.
KIVI gains almost nothing from the same trick, which fits: per channel key
quantization already handles what goes wrong at layer 0.

Same check on Qwen3-8B (32 samples,
`results/kl_Qwen3-8B_pg19_c2048_1795595240.json`): layer 0 is still the most
sensitive single layer (0.0024 vs about 0.0008 for others), but 2000x less
than on Qwen2.5-7B. The last layer is not special there.

Hypotheses that did not hold up:

- "Bigger key channel outliers mean worse per token quant." Max/median
  channel ratio at layer 0 is 45 on Qwen2.5-7B but 57 on Qwen3-8B, and
  absmax is 172 vs 228. Qwen3 has the bigger outliers and quantizes fine.
  (`results/outliers_*.json`)
- "QK-norm in Qwen3 keeps keys bounded." Its layer 0 keys still reach 228.

Current hypothesis, not tested yet: Qwen2.5 has a bias on the K projection,
so the outlier channel may be close to constant across tokens. A constant
key channel adds the same amount to every q.k score for a given query, and
softmax ignores that. But per token quantization spends the whole range on
it, so the channels that actually carry information get rounded to 1-2
levels. Test: per channel mean vs std across tokens at layer 0 on both
models, and the error of q.k before and after quantization.

## 2026-11-25: score based eviction (SnapKV, H2O) vs StreamingLLM

Same setup as the Phase 1 sweep (64 samples, PG-19). Eviction is done once
after prefill, and the budget is per KV head. Raw output:
`results/kl_Qwen2.5-7B_pg19_c{2048,8192}_179559{5402,5523}.json`,
`results/kl_Qwen3-8B_pg19_c{2048,8192}_179559{5560,5713}.json`.

Mean KL at 25% / 12.5% of the context:

| model, ctx | StreamingLLM | SnapKV | H2O |
|---|---|---|---|
| Qwen2.5-7B 2k | 0.068 / 0.111 | 0.039 / 0.073 | **0.031 / 0.061** |
| Qwen2.5-7B 8k | 0.068 / 0.102 | 0.040 / 0.076 | **0.030 / 0.060** |
| Qwen3-8B 2k | 0.091 / 0.148 | 0.053 / 0.100 | **0.033 / 0.073** |
| Qwen3-8B 8k | 0.093 / 0.133 | 0.047 / 0.093 | **0.035 / 0.071** |

- The ranking is the same in all 8 cells: H2O < SnapKV < StreamingLLM. H2O is
  about 2x better than StreamingLLM.
- Caveat for SnapKV: it is built for prompts that end with a question, where
  the last window of queries says what will matter later. On plain book
  continuation the last 32 tokens are just text, so this setup is not fair to
  it. Needs a QA / retrieval setup (Phase 5) before drawing conclusions.
- H2O on Qwen3-8B 8k: PPL 14.211 -> 14.212, basically unchanged, but mean KL
  is 0.035 and max KL 28. PPL says nothing changed, but the distribution did.
- The p99 ordering matches the means, but the max is ~10-28 for every
  eviction method. Every method has some tokens where it completely loses the
  thread, likely when the continuation refers to something that got evicted.
- At similar memory, quantization still wins: KIVI-2 at 0.20 memory has KL
  0.030 on Qwen2.5-7B 8k, the same as H2O at 0.25.

## Bug found on the way

`evicts` / `needs_scores` were annotated fields on the base `Method`
dataclass, so each instance got `False` and the subclasses' `True` was
ignored. SnapKV/H2O crashed in the real loop (unit tests passed because they
gave scores directly). Fixed with `ClassVar`, test added. Results above were
produced after the fix.

## Next

1. Test the constant-bias-channel hypothesis for the Qwen2.5 layer 0 case.
   Also run Llama-3.1-8B and Mistral-7B (needs HF token) to see whether a
   layer 0 or last layer cliff is common.
2. Look at the heavy-tail tokens: what they are and where they sit.
3. Rotation + quant (Hadamard), and Palu style low rank.
4. PyramidKV (per layer budgets, needs a custom attention mask path) and
   decode time H2O.
5. Phase 4: tiered cache chain.
6. QA / needle tasks so SnapKV gets a fair test.

## 2026-11-25: 7 model families, and the constant channel mechanism

Models (base, bf16, except Qwen3-8B which is the post-trained hybrid checkpoint): Qwen2-7B, Qwen2.5-7B, Qwen3-8B, Mistral-7B-v0.3,
OLMo-2-7B, Falcon3-7B, Granite-3.3-8B. Llama-3.1-8B is still missing (HF
license not accepted yet). PG-19, 2k context, 64 samples for the main table,
16 for per layer runs. The tables below are generated with
`python scripts/tables.py quant|layers|outliers`.

Mean KL (top-1 agreement), 2048 context

| method | mem | Falcon3-7B | Mistral-7B-v0.3 | OLMo-2-7B | Qwen2-7B | Qwen2.5-7B | Qwen3-8B | Granite-3.3-8B |
|---|---|---|---|---|---|---|---|---|
| int8 | 0.52 | 0.000199 (0.99) | 0.000315 (0.99) | 0.000167 (0.99) | 0.000617 (0.99) | 0.000885 (0.98) | 0.000932 (0.98) | 0.000694 (0.99) |
| int4 | 0.31 | 0.00152 (0.98) | 0.00189 (0.98) | 0.00118 (0.98) | 3.88 (0.19) | 4.84 (0.11) | 0.0111 (0.95) | 0.0068 (0.97) |
| int4 skip first/last | 0.35 | 0.00137 (0.98) | 0.00182 (0.98) | 0.00116 (0.98) | 0.00403 (0.96) | 0.00524 (0.96) | 0.00933 (0.95) | 0.0066 (0.97) |
| Hadamard int4 | 0.31 | 0.000971 (0.98) | 0.00137 (0.98) | 0.00174 (0.99) | 5.44 (0.07) | 5.45 (0.06) | 0.00509 (0.96) | 0.00352 (0.98) |
| KIVI-4 | 0.36 | 0.000677 (0.99) | 0.00106 (0.98) | 0.000675 (0.99) | 0.00118 (0.98) | 0.00143 (0.98) | 0.00192 (0.98) | 0.00161 (0.98) |
| KIVI-2 | 0.24 | 0.0157 (0.93) | 0.0231 (0.92) | 0.0339 (0.90) | 0.0227 (0.91) | 0.0244 (0.91) | 0.0389 (0.90) | 0.0291 (0.91) |
| StreamingLLM 25% | 0.25 | 0.0919 (0.87) | 0.123 (0.85) | 0.112 (0.85) | 0.0669 (0.89) | 0.0681 (0.89) | 0.0908 (0.87) | 0.0547 (0.91) |
| SnapKV 25% | 0.25 | 0.0421 (0.90) | 0.0379 (0.92) | 0.048 (0.90) | 0.0391 (0.91) | 0.0394 (0.91) | 0.0532 (0.90) | 0.0298 (0.93) |
| H2O 25% | 0.25 | 0.0304 (0.92) | 0.0253 (0.93) | 0.0364 (0.91) | 0.0302 (0.92) | 0.0312 (0.92) | 0.0332 (0.92) | 0.031 (0.93) |

Per layer key sensitivity (per token int4 keys in one layer only, mean KL)

| model | all layers | skip first+last | layer 0 | last layer | median other | worst other |
|---|---|---|---|---|---|---|
| Falcon3-7B | 0.00114 | 0.00102 | 0.000197 | 5.84e-05 | 0.000138 | 0.000293 (L1) |
| Mistral-7B-v0.3 | 0.0017 | 0.00164 | 0.000307 | 0.000153 | 0.000249 | 0.000817 (L4) |
| OLMo-2-7B | 0.000649 | 0.000641 | 0.000126 | 2.92e-05 | 8.84e-05 | 0.00029 (L5) |
| Qwen2-7B | 4.03 | 0.00433 | 4.02 | 0.0916 | 0.000517 | 0.00194 (L1) |
| Qwen2.5-7B | 5.18 | 0.00465 | 5.06 | 0.112 | 0.000671 | 0.00383 (L1) |
| Granite-3.3-8B | 0.00496 | 0.00497 | 0.000621 | 0.000317 | 0.000522 | 0.00206 (L2) |

Key structure. const = |mean|/std across tokens of the largest channel;
eff err = quant error on the token varying part of K (per token int4 / per channel int4 / Hadamard int4)

| model | k bias | qk norm | L0 const | L0 eff err tok / chan / had | last const | last eff err tok | median eff err tok |
|---|---|---|---|---|---|---|---|
| Falcon3-7B | False | False | 0 | 0.11 / 0.06 / 0.11 | 18 | 0.14 | 0.14 |
| Mistral-7B-v0.3 | False | False | 0 | 0.14 / 0.05 / 0.12 | 8 | 0.12 | 0.13 |
| OLMo-2-7B | False | True | 2 | 0.14 / 0.06 / 0.09 | 3 | 0.11 | 0.12 |
| Qwen2-7B | True | False | 398 | 1.94 / 0.06 / 1.33 | 258 | 1.73 | 0.13 |
| Qwen2.5-7B | True | False | 332 | 1.93 / 0.06 / 1.42 | 276 | 1.74 | 0.14 |
| Qwen3-8B | False | True | 7 | 0.36 / 0.06 / 0.22 | 6 | 0.20 | 0.14 |
| Granite-3.3-8B | False | False | 10 | 0.16 / 0.06 / 0.12 | 7 | 0.20 | 0.20 |

What this shows:

- **The collapse lines up exactly with k_proj bias.** The two models with a
  key bias (Qwen2, Qwen2.5) collapse under per token int4 (KL 3.9 / 4.8).
  The five without one are fine (KL 0.001 to 0.011). There are no
  exceptions in 7 models.
- **The mechanism checks out.** In the bias models, the largest key channel
  at layer 0 is almost a constant: |mean|/std is 332 to 398, against 0 to 10
  for the others. The last layer looks the same (258 to 276), which is why
  it is the second worst layer. Measured on the token varying part of the
  keys, the per token int4 error is 1.9 at layer 0, bigger than the signal,
  against 0.11 to 0.36 everywhere else.
- **Per layer sensitivity is flat in models without bias.** No single layer
  stands out (worst single layer within 3-6x of the median). With bias,
  layer 0 alone is about 7000x the median layer.
- **Rotation depends on the model.** Hadamard helps the no-bias models
  (Falcon 0.0015 -> 0.0010, Qwen3 0.011 -> 0.0051, Granite 0.0068 ->
  0.0035), but makes the bias models worse (3.9 -> 5.4 on Qwen2). With
  grouped per token quant, a constant offset hurts one group before rotation
  and every group after it.
- Per channel keys (KIVI) are immune everywhere: eff error 0.05 to 0.06 in
  every model and layer.
- The eviction ranking H2O < SnapKV < StreamingLLM holds on all 7 models.
  At 25% memory, H2O (0.025 to 0.036) is close to KIVI-2 at 24% (0.016 to
  0.039). Which one wins depends on the model: Falcon / Mistral / Qwen2
  favour KIVI-2, OLMo / Qwen3 are about even.

Process note: the follow up job (centering + tiers) was queued behind a
`while pgrep -f sweep_models.sh` loop. That pattern matches the loop's own
command line, so it waited forever and the GPU sat idle for about 35
minutes. Killed it and started the job directly. Do not wait on pgrep -f
with a pattern that appears in the waiting command itself.

## 2026-11-25: centering fixes the bias collapse, tiered chains, first latency

Llama-3.1-8B is left out: the HF license gate needs personal details and we
decided to skip it. The 7 families above cover both cases (with and without
k_proj bias).

### Centered per token quant (64 samples, 2k context)

Full model x method table (the newest results win):

Mean KL (top-1 agreement), 2048 context

| method | mem | Falcon3-7B | Mistral-7B-v0.3 | OLMo-2-7B | Qwen2-7B | Qwen2.5-7B | Qwen3-8B | Granite-3.3-8B |
|---|---|---|---|---|---|---|---|---|
| int8 | 0.52 | 0.000199 (0.99) | 0.000315 (0.99) | 0.000167 (0.99) | 0.000617 (0.99) | 0.000885 (0.98) | 0.000932 (0.98) | 0.000694 (0.99) |
| int4 | 0.31 | 0.00152 (0.98) | 0.00189 (0.98) | 0.00118 (0.98) | 3.88 (0.19) | 4.84 (0.11) | 0.0111 (0.95) | 0.0068 (0.97) |
| int4 centered | 0.31 | 0.00147 (0.98) | 0.00635 (0.96) | 0.00168 (0.98) | 0.00295 (0.97) | 0.00335 (0.97) | 0.0124 (0.95) | 0.0116 (0.95) |
| int4 skip first/last | 0.35 | 0.00137 (0.98) | 0.00182 (0.98) | 0.00116 (0.98) | 0.00403 (0.96) | 0.00524 (0.96) | 0.00933 (0.95) | 0.0066 (0.97) |
| Hadamard int4 | 0.31 | 0.000971 (0.98) | 0.00137 (0.98) | 0.00174 (0.99) | 5.44 (0.07) | 5.45 (0.06) | 0.00509 (0.96) | 0.00352 (0.98) |
| Hadamard int4 centered | 0.31 | 0.000877 (0.99) | 0.00257 (0.97) | 0.00132 (0.98) | 0.00196 (0.98) | 0.00219 (0.98) | 0.00527 (0.96) | 0.00625 (0.96) |
| KIVI-4 | 0.36 | 0.000677 (0.99) | 0.00106 (0.98) | 0.000675 (0.99) | 0.00118 (0.98) | 0.00143 (0.98) | 0.00192 (0.98) | 0.00161 (0.98) |
| int2 centered | 0.19 | 0.0469 (0.89) | 0.227 (0.77) | 0.054 (0.88) | 0.124 (0.82) | 0.118 (0.82) | 0.486 (0.69) | 0.369 (0.72) |
| Hadamard int2 centered | 0.19 | 0.0232 (0.92) | 0.0771 (0.86) | 0.0582 (0.88) | 0.0681 (0.86) | 0.0739 (0.86) | 0.148 (0.81) | 0.168 (0.80) |
| KIVI-2 | 0.24 | 0.0157 (0.93) | 0.0231 (0.92) | 0.0339 (0.90) | 0.0227 (0.91) | 0.0244 (0.91) | 0.0389 (0.90) | 0.0291 (0.91) |
| K4/V2 centered | 0.25 | 0.0109 (0.95) | 0.0619 (0.88) | 0.0304 (0.92) | 0.0302 (0.91) | 0.0319 (0.90) | 0.0596 (0.88) | 0.0797 (0.87) |
| StreamingLLM 25% | 0.25 | 0.0919 (0.87) | 0.123 (0.85) | 0.112 (0.85) | 0.0669 (0.89) | 0.0681 (0.89) | 0.0908 (0.87) | 0.0547 (0.91) |
| SnapKV 25% | 0.25 | 0.0421 (0.90) | 0.0379 (0.92) | 0.048 (0.90) | 0.0391 (0.91) | 0.0394 (0.91) | 0.0532 (0.90) | 0.0298 (0.93) |
| H2O 25% | 0.25 | 0.0304 (0.92) | 0.0253 (0.93) | 0.0364 (0.91) | 0.0302 (0.92) | 0.0312 (0.92) | 0.0332 (0.92) | 0.031 (0.93) |

- **Centering fixes the collapse at no memory cost.** Qwen2.5-7B int4 goes
  from 4.84 to 0.0034 (about 1400x), and Hadamard + centering gets 0.0022, at
  0.31 memory. Keeping first + last layer in bf16 needed 0.36 memory for
  0.0052.
- On models without bias, centering alone is neutral (Falcon, Mistral) or a
  bit worse (Granite 0.0068 -> 0.012, Qwen3 0.011 -> 0.012). The best int4
  recipe overall is **Hadamard + centering**: best or within noise of best on
  every model, never a collapse.
- At 2 bit, per channel keys (KIVI-2) are still the strongest. Centered
  per token int2 is 2-10x worse than KIVI-2 on most models.

### Tiered chains (8k context, 64 samples, block 64)

| model | chain | policy | mem | KL mean | p99 | max | top1 |
|---|---|---|---|---|---|---|---|
| Qwen2.5-7B 8192 | cpu:kivi4 | recency | 0.297 | 0.0021 | 0.011 | 2.7 | 0.975 |
| Qwen2.5-7B 8192 | cuda:bf16:0.1>cpu:kivi2 | recency | 0.256 | 0.0270 | 0.207 | 7.8 | 0.916 |
| Qwen2.5-7B 8192 | cuda:bf16:0.1>cpu:kivi4:0.4>disk:drop | recency | 0.220 | 0.0319 | 0.349 | 10.0 | 0.931 |
| Qwen2.5-7B 8192 | cuda:bf16:0.1>cpu:kivi4:0.4>disk:drop | score | 0.220 | 0.2579 | 4.149 | 12.1 | 0.809 |
| Qwen2.5-7B 8192 | cuda:bf16:0.1>cpu:kivi4:0.4>disk:kivi2 | recency | 0.306 | 0.0149 | 0.129 | 2.6 | 0.941 |
| Qwen2.5-7B 8192 | cuda:bf16:0.1>cpu:kivi4:0.4>disk:kivi2 | score | 0.306 | 0.0298 | 0.223 | 2.8 | 0.909 |
| Qwen2.5-7B 8192 | cuda:bf16:0.25>cpu:kivi2 | score | 0.379 | 0.0337 | 0.259 | 2.8 | 0.904 |
| Qwen2.5-7B 8192 | cuda:bf16:0.25>disk:drop | recency | 0.250 | 0.0692 | 0.842 | 11.9 | 0.896 |
| Qwen2.5-7B 8192 | cuda:bf16:0.25>disk:drop | score | 0.250 | 0.3135 | 4.655 | 13.4 | 0.783 |
| Qwen3-8B 8192 | cpu:kivi4 | recency | 0.297 | 0.0046 | 0.020 | 31.3 | 0.974 |
| Qwen3-8B 8192 | cuda:bf16:0.1>cpu:kivi2 | recency | 0.256 | 0.0334 | 0.303 | 35.0 | 0.917 |
| Qwen3-8B 8192 | cuda:bf16:0.1>cpu:kivi4:0.4>disk:drop | recency | 0.220 | 0.0431 | 0.477 | 24.7 | 0.928 |
| Qwen3-8B 8192 | cuda:bf16:0.1>cpu:kivi4:0.4>disk:drop | score | 0.220 | 0.3021 | 4.716 | 24.1 | 0.803 |
| Qwen3-8B 8192 | cuda:bf16:0.1>cpu:kivi4:0.4>disk:kivi2 | recency | 0.306 | 0.0218 | 0.213 | 31.9 | 0.936 |
| Qwen3-8B 8192 | cuda:bf16:0.1>cpu:kivi4:0.4>disk:kivi2 | score | 0.306 | 0.0399 | 0.383 | 24.1 | 0.915 |
| Qwen3-8B 8192 | cuda:bf16:0.25>cpu:kivi2 | score | 0.379 | 0.0434 | 0.422 | 26.5 | 0.910 |
| Qwen3-8B 8192 | cuda:bf16:0.25>disk:drop | recency | 0.250 | 0.0928 | 1.253 | 24.4 | 0.891 |
| Qwen3-8B 8192 | cuda:bf16:0.25>disk:drop | score | 0.250 | 0.3697 | 5.328 | 21.7 | 0.779 |

- **Uniform 4 bit beats a precision chain at the same memory.** On
  Qwen2.5-7B, all-kivi4 gives KL 0.0021 at 0.30 memory, while bf16 10% >
  kivi4 40% > kivi2 rest gives 0.015 at 0.31. Spending the bits on recent
  blocks costs more on old blocks than it saves on new ones.
- Recency placement with dropping (bf16 25% > drop) behaves like
  StreamingLLM, as it should (0.069 vs StreamingLLM 0.068 on Qwen2.5 8k).
- **policy=score was broken by design.** Raw accumulated attention favours
  old tokens (token j is seen by S - j queries), so it dropped the most
  recent blocks: KL 0.31 vs 0.07 for recency. Token level H2O avoids this
  because it always keeps a recent window. Added policy=score_norm (attention
  per query that can see the block). Rerun pending.
- Keeping dropped blocks at 2 bit instead of dropping them cuts KL a lot
  (Qwen2.5: 0.31 -> 0.034 with the raw score policy). Quantizing cold blocks
  is much safer than evicting them.

### Tier latency, first attempt (Qwen3-8B, H100, block-by-block codecs)

`results/tier_latency_Qwen3-8B_1795601213.json`

| ctx | recompute | bf16 from CPU | kivi4 from CPU | bf16 from disk | kivi2 from disk |
|---|---|---|---|---|---|
| 2k | 72 ms | 18 ms | 245 ms | 836 ms | 576 ms |
| 8k | 302 ms | 82 ms | 1048 ms | 3189 ms | 2363 ms |
| 32k | 1621 ms | 511 ms | 4135 ms | 12699 ms | 9935 ms |

- bf16 restore from pinned CPU memory is 3-4x faster than recomputing at every
  length (about 9 GB/s).
- Disk is slower than recomputing everywhere (about 360 MB/s effective). This
  matches what Tutti reports for SSD tiers.
- The quantized numbers are not meaningful yet. Codecs ran block by block
  (about 18k tiny kernel launches at 32k), so launch overhead dominated and
  the saved bytes did not show. Batched version committed and rerunning.

## 2026-11-26: lost runs redone, score_norm placement, batched latency

The first box hit its 8h TTL before the score_norm and batched latency
results were pulled, so they were lost (GPU boxes are ephemeral). Added
`box.py await`, which waits for the done marker and pulls right away, and
reran both on a new box. Raw output:
`results/kl_Qwen2.5-7B_pg19_c8192_1795632381.json`, the Qwen3-8B file from
the same run, and `results/tier_latency_Qwen3-8B_1795633083.json`.

### Placement policy, fixed (8k context, mean KL)

| chain | mem | model | raw score | recency | score_norm |
|---|---|---|---|---|---|
| bf16 25% > drop | 0.25 | Qwen2.5-7B | 0.313 | 0.069 | **0.062** |
| | | Qwen3-8B | 0.370 | 0.093 | **0.082** |
| bf16 10% > kivi4 40% > drop | 0.22 | Qwen2.5-7B | 0.258 | 0.032 | **0.026** |
| | | Qwen3-8B | - | 0.043 | **0.033** |
| bf16 10% > kivi4 40% > kivi2 | 0.31 | Qwen2.5-7B | 0.030 | 0.015 | **0.013** |
| | | Qwen3-8B | - | 0.022 | **0.017** |
| all kivi4 | 0.30 | Qwen2.5-7B | | **0.0021** | |
| | | Qwen3-8B | | **0.0046** | |

- With per query normalization, attention based placement beats recency by
  10 to 25% on both models. Raw accumulated attention was 4 to 10x worse
  than recency.
- Uniform 4 bit is still best by a wide margin at about 0.30 memory (5 to 7x
  lower KL than the best chain). A precision hierarchy only pays off when
  memory is below what uniform 4 bit needs. Below that, quantizing cold
  blocks (kivi2) beats dropping them at every budget we tried.
- Heavy tails again on Qwen3-8B at 8k: every chain, even all-kivi4, has max
  KL 24 to 35 while the mean is 0.005 to 0.09. Worth a dedicated look.

### Restore latency, batched codecs (Qwen3-8B, H100, pinned CPU, local disk)

| ctx | full KV | recompute | bf16 from CPU | kivi4 from CPU | kivi2 from CPU | bf16 from disk | kivi4 from disk | kivi2 from disk |
|---|---|---|---|---|---|---|---|---|
| 2k | 288 MiB | 71 ms | 6 | 6 | 9 | 234 | 122 | 106 |
| 8k | 1152 MiB | 296 ms | 22 | 18 | 17 | 729 | 222 | 166 |
| 32k | 4608 MiB | 1591 ms | 87 | 66 | 57 | 10213 | 740 | 433 |

- Batching fixed the CPU path. The first run took 4135 ms to restore kivi4
  at 32k; batched it takes 66 ms (63x faster). Restoring from pinned CPU
  memory is about 18x faster than recomputing at 32k, and the quantized
  codecs are a bit faster than bf16 (fewer bytes over PCIe, cheap dequant).
- Disk: at 2k every disk restore is slower than recomputing (106 to 234 ms
  vs 71 ms). At 8k the compressed ones win (kivi4 1.3x, kivi2 1.8x faster
  than recomputing) while bf16 from disk is still 2.5x slower. At 32k kivi2
  from disk (433 ms) is 3.7x faster than recomputing. So compression is what
  makes a disk tier worth having.
- **The 32k disk numbers for bf16 / int8 do not add up** (10.2 s and 11.9 s,
  against 0.74 s for kivi4 with 1/3 the bytes). That is 200 to 450 MB/s
  against about 1.8 GB/s, so something other than bandwidth is going on:
  page cache state, write back of the just written files, or sandbox disk
  throttling. posix_fadvise(DONTNEED) is not a guarantee. Until disk reads
  use O_DIRECT (or files are written, synced and dropped well before
  timing), treat the disk column as preliminary. The CPU column is solid.
- One more caveat: dequant here is a separate pass. A fused kernel would
  read the low bit data inside attention and skip materializing bf16.

## 2026-11-26: tier latency v2 (details in docs/findings/latency.md)

This replaces the disk numbers above. The 10 s bf16 disk restore at 32k came
from the old read path (pickled files, buffered reads at 0.5-1.3 GB/s,
copies from unpinned memory), not from the disk. With one raw file per layer
read with O_DIRECT, throughput is about the same for every codec (4.3-5.1
GB/s at 32k), close to what the disk can do.

Resume time to first token, Qwen3-8B, H100 (pipelined, kivi decode compiled):

| ctx | recompute | from CPU bf16 | from CPU kivi4 | from disk bf16 | from disk kivi2 |
|---|---|---|---|---|---|
| 2k | 71 ms | 32 | 37 | 69 | 45 |
| 8k | 287 ms | 32 | 35 | 258 | 61 |
| 32k | 1532 ms | 86 | 39 | 945 | 198 |

- Dequant needs a compiled kernel to be worth it. Eager dequant runs at
  100-170 GB/s (about 5% of HBM bandwidth), slower than the PCIe copy it
  saves; torch.compile makes it 10-15x faster.
- Restoring layer by layer while the model runs almost hides the restore at
  long context (CPU kivi4 at 32k: 65 -> 39 ms). At short context the extra
  thread costs a few ms.
- Break-even on the 8B model: the CPU tier wins from 1k tokens, compressed
  disk from 2k, bf16 disk only from 8k. On 0.5B / 1.5B models recompute is
  cheaper, so break-even moves to 4k-8k.
- There is a floor of about 30 ms (8B) from the HF eager forward itself, with
  no CUDA graphs. Restore-only numbers carry over to other stacks better
  than the TTFT numbers do.
- The disk is a shared virtual disk, and runs varied by up to 2x.

## 2026-11-26: where the heavy KL tails come from (details in docs/findings/tails.md)

- **The Qwen3-8B max KL of 25-33 that showed up everywhere is one unstable
  token,** not method damage. It is a space inside a "* * * * *" section
  break. The bf16 baseline itself is wrong and unsure there (0.60 on the
  wrong token), and almost any perturbation snaps it to the right answer.
  Even 5% Gaussian noise on the keys gives KL 31 on that token. It makes up
  45% of KIVI-4's total KL on Qwen3-8B; without it, KIVI-4 is 0.0020 instead
  of 0.0036 and the all-kivi4 tier is 0.0027 instead of 0.0046. So the
  earlier "Qwen3 is worse at 4 bit" impression mostly goes away. We saw this
  kind of token about once per 45k tokens.
- **Quantization tails are soft.** Apart from that token, the worst
  quantization tokens are KL 0.1-3.7, on tokens where the baseline was
  already unsure.
- **Eviction tails are real and of a different kind.** The model was
  confident and the method changes the answer. These are mostly pieces of
  rare names first mentioned 2k-7k tokens earlier ("Soubeit", "Wutzler"),
  whose earlier mention was evicted in most heads. H2O keeps one copy of
  names that come up often but loses names mentioned once.
- **For the paper:** max KL is a lottery. Report counts of tokens with
  KL > 1 and KL > 5 (and the share of the top 1%) instead, and use a
  random-noise control to tell baseline instability apart from method
  damage.

## 2026-11-26: downstream tasks (details in docs/findings/downstream.md)

Three instruct models (Qwen2.5-7B-Instruct, Qwen3-8B with thinking off,
Mistral-7B-Instruct-v0.3), on passkey retrieval (4k-32k), three LongBench QA
sets and 5-shot MMLU. The method is applied to the prompt cache, then the
model answers greedily.

- **The int4 collapse is a real task failure.** Plain per-token int4 on
  Qwen2.5-Instruct finds 0 of 120 passkeys and loses 27 F1 on QA (the
  outputs are garbage). Centered int4 is at baseline on every task. Qwen3
  and Mistral are fine with plain int4, as the KL said.
- **MMLU hides it.** The same broken cache loses only 1.6 MMLU points (4%
  of answers flip). A one-letter multiple-choice score can miss a broken
  cache that ruins free generation.
- **SnapKV beats H2O when the question is at the end.** SnapKV finds every
  passkey at 25% and 12.5% budget, H2O misses most (0.00-0.62). On QA,
  SnapKV minus H2O is +1.7 F1 [0.6, 2.8] at 25%. This reverses the KL
  ranking on plain text, where H2O was slightly ahead. H2O keeps the start
  and the recent window and loses the middle, the same old-token bias we
  saw with raw score tier placement.
- **KL predicts QA damage well but retrieval poorly.** Spearman between
  PG-19 KL and the task drop: 0.81-0.86 for QA, 0.54-0.66 for passkey.
  Flip rate tracks KL on the answer distribution almost perfectly
  (0.91-0.97) and catches changes that accuracy hides.

Correction: `Qwen/Qwen3-8B` is the post-trained hybrid checkpoint, not a
base model (that would be Qwen3-8B-Base). The earlier entries called it
base. The numbers are unchanged, only the label was wrong.

## 2026-11-26: low rank, PyramidKV, merging, decode time eviction (details in docs/findings/methods.md)

Qwen2.5-7B, Qwen3-8B, Mistral-7B-v0.3, PG-19 at 2k and 8k, same KL harness.

- **Low rank needs the sinks kept exact.** Keeping the first 4 tokens exact
  cuts KL 2-9x. Mistral also has secondary sinks (the first "." or ","
  and the first newline, positions 4-18); keeping the 16 most attended
  tokens exact fixes the rest (0.198 -> 0.010).
- **Keys are much more low rank than values,** the opposite of
  quantization: K at 50% rank costs KL 0.002-0.009, V at 50% costs
  0.022-0.052. Fitting the basis before RoPE matters (3.6-6x better at 8k).
- **Around 0.2 memory, low rank + 4 bit latents is the best point we
  have:** about 2x lower KL than KIVI-2 on all three models. Above about
  0.3 memory, plain 4 bit (KIVI-4) still wins easily. The k_proj bias
  shows up again: on Qwen2.5, 4 bit latents of plain PCA collapse (0.59)
  until centered or rotated.
- **PyramidKV (less budget in upper layers) is worse than a uniform budget
  in every cell here,** by 15-130%. The inverted pyramid helps Qwen2.5 by
  7-10%. Not tested on QA, which is what it was designed for.
- **Refinements are small next to the choice of family.** Merging near
  duplicate tokens with a log(n) bias beats dropping them in all 12 cells
  (3-16%). Eviction during decoding beats prefill-only eviction at equal
  memory only when the generated text is long relative to the budget.

## 2026-11-26: which results survive confidence intervals (details in docs/findings/stats.md)

Every KL result row now stores per sample numbers, and `scripts/tables.py`
prints bootstrap CIs (resampling samples, or whole books) and paired A/B
tests. All 7 models were rerun at 128 samples on PG-19, WikiText-103 and
code.

- **The old PG-19 samples came from only 3 books.** The harness took the
  first N chunks of the text. `--spread` now spreads samples over all 20
  books. The verdicts hardly changed, but the CIs are now by book.
- **What holds:** the k_proj bias collapse and the centering fix (on every
  dataset), the Qwen2.5 per layer picture (layer 0 is 98%), H2O and SnapKV
  beating StreamingLLM, Hadamard + centering beating centering alone (21 of
  21 cells), KIVI-2 beating centered int2, and the 8k eviction ranking.
- **Corrections to earlier entries:**
  - H2O < SnapKV holds on 6 of 7 models; on Granite they are tied.
  - "Mistral favours KIVI-2 over H2O" is a tie, and with top-1 agreement
    instead of KL the winner flips toward H2O on most models. The
    winner depends on the metric.
  - Centering is not neutral on models without the bias: it is 1.1-3.5x
    worse on Mistral, Qwen3 and Granite. Only use it where the constant
    channel exists.
  - Hadamard + centering is not the best int4 everywhere: plain Hadamard
    is 1.6-3.6x better on Mistral and Granite.
  - On Qwen3, layer 0 is not significantly more sensitive than layer 5.
  - At 8k on Qwen3, H2O is significantly better than KIVI-2 (1.2x) with
    spread samples.
- **Perplexity is blind here:** the PPL change CI includes 0 for int8 on 6
  of 7 models and KIVI-4 on 5 of 7, while KL is clearly above 0.
- Quantization CIs are tight (about 3-5%); eviction CIs are 3-4x wider.
- Not yet rechecked with CIs: the tier table (score_norm vs recency
  10-25% needs a paired test) and latency.

## 2026-11-26: automatic centering, tier CIs (details in docs/findings/autocenter_tiers.md)

- `center=auto`: per KV head, center the keys only if some key channel has
  |mean|/std above 50 over the prefill. It fires on layer 0, parts of
  layers 1 and 3 and the last layer of Qwen2 / Qwen2.5, and nowhere on the
  other five models (their max is 32; the bias models reach 270-630).
- **Hadamard int4 + auto is never significantly worse than the best hand
  picked int4 recipe** (5 better, 16 ties, 0 worse over 7 models x 3
  datasets). It is the recipe to recommend.
- **Correction:** part of "centering hurts the other models" was value
  centering. Keys only beats keys + values in 81 of 84 cells. No value
  channel is near constant (max 19).
- **At 2 bits the rule fails.** Centering rescues Qwen3 (Hadamard int2 0.145
  vs 1.40) at a statistic of 18 but hurts Mistral 2.8x at 20. Something
  else is going on at 2 bits; open question.
- **Tiers, 128 spread samples, 3 models, paired:** score_norm beats
  recency in 11 of 12 cells, but by 1-23%, not 10-25% (18-23% when cold
  blocks are dropped, 1-13% with a 2 bit cold tier). Raw score is 4.6-8.7x
  worse on drop chains, 1.7-2.4x on 2 bit chains. Uniform KIVI-4 beats the
  best chain at equal memory by 4.3-6.2x. Qwen3 all-KIVI-4 is 0.0025, not
  0.0046; the old samples contained the unstable token.
- The tier simulation in the KL harness is now batched (bit identical,
  about 6x faster).

## 2026-11-26: bigger models, 14B to 72B (details in docs/findings/scale.md)

Qwen2.5-14B / 32B / 72B (72B in bf16 on two H100s), Mistral-Small-24B,
Qwen3-14B, plus Qwen2.5-0.5B / 1.5B / 3B, PG-19 2k, 128 spread samples.

- **The int4 collapse is gone from 14B up,** even though those models
  have a k_proj bias: int4 KL 0.0033 / 0.0020 / 0.0018 vs 4.89 at 7B.
  Their bias is small (largest entry 22 or less, against 90-320 for every
  Qwen2.5 up to 7B), so no key channel is near constant (|mean|/std 0-22).
  Every Qwen2.5 up to 7B collapses (0.5B-3B: KL 0.6-5.4).
- **Correction to the main claim:** it is not "k_proj bias models
  collapse", it is "models with a near constant key channel collapse". A
  large bias is what makes that channel in Qwen2 / Qwen2.5 small models.
  This predicts all 12 models measured.
- With no channel, the side effects flip as expected: centering costs
  1.2-2.7x, Hadamard alone helps, the per layer profile is flat.
- **New:** on 72B, value centering at 2 bits breaks the cache (0.0026 ->
  0.52). Key centering still helps. Keys only should be the default.
- Eviction ranking H2O < SnapKV < StreamingLLM holds on all new models,
  and the gap to StreamingLLM grows with size. PPL is still blind to int8
  and mostly to KIVI-4.
- Qwen2.5-0.5B: centering only partly fixes it (2.09 -> 0.35). Not
  followed up.
