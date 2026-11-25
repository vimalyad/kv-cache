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
