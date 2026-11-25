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

Setup: Qwen2.5-7B and Qwen3-8B (base, bf16), PG-19, 64 samples x 256 scored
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
