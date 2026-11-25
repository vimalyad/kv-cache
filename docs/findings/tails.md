# The heavy KL tails: what the worst tokens are

The journal kept running into the same pattern: tiny mean KL, but a max of
10 to 35 on a few tokens (Qwen3-8B at 8k: all-kivi4 tier mean 0.0046 max 31,
KIVI-2 mean 0.039 max 26.9, every eviction method max 10 to 28). This note
looks at those tokens one by one.

Setup: Qwen3-8B and Qwen2.5-7B (base, bf16), PG-19, 8192 context, 256 scored
tokens, 64 samples (16384 tokens per row), the same samples as the journal's
8k runs. One H100. Per token data (baseline entropy / top-3 / NLL, method
KL / top-3 / NLL, and for eviction the fraction of layer x KV head pairs
that kept each context position) is dumped by `scripts/tails.py` and turned
into tables by `scripts/tails_report.py`. Summaries:
`results/tails_{Qwen3-8B,Qwen2.5-7B}_c8192.json`, top tokens with context:
`results/tails_examples_*.txt`. Controls (random noise, fp32 baseline) are
in `results/tails_noise_*` and `results/tails_fp32_*`.

Short version:

1. On Qwen3-8B, the max KL of 17 to 33 for every 4 and 2 bit quantization
   config we tried (all but int8 and 4 bit values only), for H2O,
   StreamingLLM, SnapKV and for the all-kivi4 tier is one and the same
   token. Random Gaussian noise on the keys hits it too. It is a
   token where the full precision model itself sits on a knife edge, not a
   failure of any method.
2. Without that token, quantization tails are soft: the worst token is KL
   0.1 to 3.7, on tokens where the baseline was unsure anyway. Quantization
   error shrinks as the baseline gets more confident.
3. Eviction tails are real and of a different kind. The worst tokens are
   ones the baseline predicts with high confidence (median top-1 p 0.92 to
   0.95 for KL > 5), mostly the middle or end of a rare name that appeared
   2k to 7k tokens earlier and was evicted. Eviction KL does *not* fall with
   baseline confidence; the share of KL > 5 tokens goes up with it.
4. On 28k fresh tokens there was no knife edge token at all (KIVI-4 max
   0.6), while the eviction tail reproduced (StreamingLLM 29 tokens with KL
   above 5, H2O 6).
5. Hard tokens are partly shared. Eviction methods share 30 to 47% of their
   top 1% tokens with each other; quantization methods share 13 to 25% with
   each other and 6 to 17% with eviction (random would be 1%).

## 1. Shape of the distribution

Share of the total KL carried by the top 0.1% / 1% / 10% of tokens, and
counts of bad tokens, out of 16384 per row.

Qwen3-8B, 8k

| method | KL mean | max | n KL>1 | n KL>5 | n KL>10 | top 0.1% | top 1% | top 10% | samples with KL>5 |
|---|---|---|---|---|---|---|---|---|---|
| int8 | 0.0010 | 0.2 | 0 | 0 | 0 | 0.05 | 0.11 | 0.35 | 0 |
| KIVI-4 | 0.0036 | 26.5 | 1 | 1 | 1 | 0.49 | 0.54 | 0.69 | 1 |
| KIVI-2 | 0.0386 | 26.9 | 15 | 1 | 1 | 0.08 | 0.19 | 0.52 | 1 |
| int4 g32 centered | 0.0123 | 30.6 | 4 | 1 | 1 | 0.23 | 0.34 | 0.59 | 1 |
| K8 / V2 | 0.0099 | 33.3 | 1 | 1 | 1 | 0.25 | 0.34 | 0.59 | 1 |
| H2O 2048 | 0.0347 | 28.0 | 58 | 8 | 3 | 0.20 | 0.42 | 0.68 | 6 |
| StreamingLLM 2048 | 0.0930 | 24.1 | 200 | 48 | 11 | 0.13 | 0.45 | 0.74 | 22 |
| SnapKV 2048 | 0.0473 | 17.1 | 99 | 11 | 3 | 0.15 | 0.43 | 0.72 | 8 |

Qwen2.5-7B, 8k

| method | KL mean | max | n KL>1 | n KL>5 | n KL>10 | top 0.1% | top 1% | top 10% | samples with KL>5 |
|---|---|---|---|---|---|---|---|---|---|
| int8 | 0.0012 | 0.2 | 0 | 0 | 0 | 0.06 | 0.20 | 0.46 | 0 |
| KIVI-4 | 0.0015 | 0.1 | 0 | 0 | 0 | 0.03 | 0.10 | 0.35 | 0 |
| KIVI-2 | 0.0298 | 2.6 | 10 | 0 | 0 | 0.04 | 0.15 | 0.44 | 0 |
| int4 g32 centered | 0.0039 | 3.7 | 3 | 0 | 0 | 0.15 | 0.24 | 0.49 | 0 |
| K8 / V2 | 0.0048 | 0.4 | 0 | 0 | 0 | 0.03 | 0.11 | 0.39 | 0 |
| H2O 2048 | 0.0302 | 11.2 | 49 | 7 | 1 | 0.17 | 0.40 | 0.66 | 5 |
| StreamingLLM 2048 | 0.0679 | 11.9 | 140 | 26 | 1 | 0.11 | 0.41 | 0.70 | 14 |
| SnapKV 2048 | 0.0401 | 8.3 | 79 | 7 | 0 | 0.12 | 0.36 | 0.69 | 5 |

- Quantization on Qwen2.5-7B has no heavy tail at all: the top 1% carries
  10 to 24% of the KL, about what you get from the spread of baseline
  entropies alone (int8: 11 to 20%).
- On Qwen3-8B, KIVI-4's top 0.1% (16 tokens) carry 49% of its total KL, and
  in fact a single token carries 45%. See section 2.
- Eviction has a real tail on both models: the top 1% carries 36 to 45% of
  the KL, and 5 to 22 of the 64 samples contain at least one token with KL
  above 5.

## 2. The Qwen3-8B max is one knife edge token

Sample 2, continuation position 26. The text (a history of St. Paul, MN) uses
a five asterisk section break, and the same break appeared 60 tokens earlier:

```
...were well patronized at the time of their destruction.\n\n
       *       *       *       *[[      ]]       *
```

The next token is the 6-space run before the fifth star. Qwen2.5-7B gives it
p = 0.99999. Qwen3-8B's full precision baseline does not: it puts 0.60 on
" *", 0.36 on " *\n\n" and only 0.03 on the right answer. Almost every
lossy cache snaps it to the right answer with p = 1.000, and the method
gives the baseline's favourite less than 1e-12. KL(base || method) is then
about 0.6 x ln(1e12) ~ 25 to 33, the biggest number in every table.

| method (Qwen3-8B) | KL at this token | method top-1 (p) | this token's share of total KL | mean KL without it |
|---|---|---|---|---|
| int8 | 0.16 | " *" (0.71) | 0.01 | 0.0010 |
| KIVI-4 | 26.5 | 6 spaces (1.000) | 0.45 | 0.0020 |
| KIVI-4, keys only | 24.9 | 6 spaces (1.000) | 0.47 | 0.0017 |
| KIVI-4, values only | 0.04 | " *" (0.72) | 0.00 | 0.0011 |
| KIVI-4, first 32 tokens bf16 | 1.37 | " *" (0.993) | 0.05 | 0.0015 |
| KIVI-2 | 26.9 | 6 spaces (1.000) | 0.04 | 0.0370 |
| KIVI-2, first 32 tokens bf16 | 21.6 | 6 spaces (1.000) | 0.05 | 0.0256 |
| int4 g32 centered | 30.6 | 6 spaces (1.000) | 0.15 | 0.0104 |
| K8 / V2 | 33.3 | 6 spaces (1.000) | 0.21 | 0.0079 |
| all-kivi4 tier (no recent window) | 31.3 | 6 spaces | 0.45 | 0.0027 |
| H2O 2048 | 28.0 | 6 spaces (1.000) | 0.05 | 0.0330 |
| StreamingLLM 2048 | 24.1 | 6 spaces (1.000) | 0.02 | 0.0916 |
| SnapKV 2048 | 17.1 | 6 spaces (1.000) | 0.02 | 0.0462 |
| noise on K, 2% of channel std | 0.04 | | 0.00 | 0.0011 |
| noise on K, 5% | 31.0 | | 0.50 | 0.0021 |
| noise on K, 10%, seed 0 / 1 / 2 | 30.4 / 30.6 / 4.0 | | 0.29 / 0.32 / 0.05 | 0.0054 / 0.0045 / 0.0046 |
| noise on V, 5% / 20% | 0.34 / 26.4 | | 0.01 / 0.07 | 0.0022 / 0.0218 |

Why we call it a knife edge rather than a method failure:

- Unstructured Gaussian noise on the keys (5% of the per channel std, mean
  KL 0.004, about KIVI-4's level) produces the same KL 31 on the same token,
  and nothing above 0.4 anywhere else. Two of three seeds at 10% flip it,
  one does not.
- The copy source (60 tokens back) sits inside KIVI's 128 token full
  precision window, and H2O and StreamingLLM keep it in every layer and
  head (SnapKV in 78%). Nothing near it was touched. What flips is the model's global state, not access
  to the earlier text.
- Which side a method lands on is close to arbitrary. Keeping the first 32
  tokens in bf16 sends KIVI-4 the other way (" *" with p 0.993, KL 1.4).
  With an fp32 model and fp32 cache (4 samples), the baseline is even more
  sure of " *" (0.84), KIVI-4 now stays on the baseline's side (KL 0.06),
  int8 crosses over (KL 3.2) and KIVI-2 still does (KL 25).
- The baseline is also "wrong" here: the method's NLL for the real next
  token is 0.00 against 3.52 for the baseline. Perplexity counts this token
  as a gain.

What this changes in the journal:

- The "Qwen3-8B heavy tails at 8k" note is mostly this one token. Without
  it, KIVI-4 on Qwen3-8B is 0.0020 instead of 0.0036 (Qwen2.5-7B: 0.0015),
  and the all-kivi4 tier is 0.0027 instead of 0.0046 (Qwen2.5-7B: 0.0021).
  The "Qwen3 is 2x worse than Qwen2.5 under 4 bit" impression mostly goes
  away.
- "KIVI-4 + 32 bf16 sinks" looks 2.4x better than KIVI-4 (0.0015 vs 0.0036),
  but most of that is landing on the other side of this token. Without it
  the gain is 0.0020 -> 0.0015 (25%), which is still real but small.
- Max KL over 16k tokens is not a usable statistic for methods this close to
  the baseline. It measures whether a sample happens to contain a bistable
  token. Counts of KL > 1 / > 5 and the top 1% share are much more stable.

## 3. Quantization tails are soft

Leaving out the knife edge token, the largest KL any quantization method
reaches is 0.1 to 3.7 (top 5 values: KIVI-2 on Qwen3 2.4, 2.0, 2.0, 1.7;
on Qwen2.5 2.6, 2.0, 1.9, 1.4). The tokens with KL > 1 are uncertain ones:
for KIVI-2 on Qwen2.5-7B the baseline top-1 p has median 0.37 and entropy
2.8 nats (all tokens: 0.43 and 2.25), none of them are copies, and the method
mostly swaps two close candidates.

Mean KL by baseline top-1 probability (Qwen3-8B; Qwen2.5-7B looks the same):

| method | p1 < 0.3 (n=3372) | 0.3-0.6 (5362) | 0.6-0.9 (3887) | 0.9-0.99 (1745) | > 0.99 (2018) |
|---|---|---|---|---|---|
| int8 | 0.0014 | 0.0014 | 0.0009 | 0.0002 | 0.0000 |
| KIVI-2 | 0.0590 | 0.0515 | 0.0338 | 0.0129 | 0.0019 |
| int4 centered | 0.0163 | 0.0199 | 0.0087 | 0.0032 | 0.0003 |
| H2O 2048 | 0.0373 | 0.0392 | 0.0352 | 0.0283 | 0.0232 |
| StreamingLLM 2048 | 0.0953 | 0.0905 | 0.0912 | 0.0929 | 0.0996 |
| SnapKV 2048 | 0.0459 | 0.0517 | 0.0483 | 0.0345 | 0.0468 |

Fraction of tokens with KL > 5 in the same bins:

| method | p1 < 0.3 | 0.3-0.6 | 0.6-0.9 | 0.9-0.99 | > 0.99 |
|---|---|---|---|---|---|
| Qwen3 StreamingLLM | 0 | 0.0007 | 0.0036 | 0.0057 | 0.0099 |
| Qwen3 H2O | 0 | 0.0002 | 0.0005 | 0.0011 | 0.0015 |
| Qwen2.5 StreamingLLM | 0 | 0.0010 | 0.0027 | 0.0058 | 0.0037 |
| Qwen2.5 H2O | 0 | 0 | 0.0010 | 0.0029 | 0 |

- Quantization KL falls by 30x to 1000x from unsure to sure tokens. Noise in
  the keys blurs close calls and leaves confident predictions alone.
- Eviction KL is flat across the bins, and the KL > 5 rate *rises* with
  baseline confidence. Eviction breaks exactly the predictions the model
  was sure of.
- Mean KL is the same for copy and non copy tokens under quantization: we
  see no dependence on copy distance or match length (table in the json,
  `by_match_len`). Long verbatim copies are rare in book text (42 tokens with
  a match of 8+ tokens in the first set, 69 in the fresh set), so this says
  little about copy heavy workloads.

## 4. Eviction tails: rare names whose first mention was evicted

For KL > 5 under eviction (Qwen3-8B / Qwen2.5-7B):

| | H2O | StreamingLLM | SnapKV |
|---|---|---|---|
| n tokens | 8 / 7 | 48 / 26 | 11 / 7 |
| baseline top-1 p (median) | 0.95 / 0.92 | 0.95 / 0.90 | 0.92 / 0.92 |
| baseline top-1 = actual next token | 0.75 / 1.00 | 0.69 / 0.73 | 0.64 / 0.86 |
| method changes top-1 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 |
| NLL of next token, base -> method | 2.2 -> 8.5 / 0.1 -> 8.0 | 1.6 -> 8.0 / 1.3 -> 7.3 | 2.7 -> 8.0 / 1.0 -> 7.6 |
| next token is a piece inside a word (all tokens: 0.09) | 0.75 / 1.00 | 0.50 / 0.58 | 0.82 / 1.00 |
| token level copy available (all tokens: 0.10) | 0.62 / 0.57 | 0.44 / 0.38 | 0.55 / 0.57 |

Is the next token still in the cache? For each scored token we take its
earlier occurrences in the text and the best kept fraction over them
(kept = in the cache of that layer x KV head). "Mostly evicted" means even
the best occurrence survives in fewer than 25% of layer x heads.

| method | KL <= 0.1 | 0.1-1 | 1-5 | > 5 |
|---|---|---|---|---|
| Qwen3 H2O | 0.14 | 0.22 | 0.50 | 0.57 |
| Qwen3 StreamingLLM | 0.13 | 0.21 | 0.42 | 0.64 |
| Qwen3 SnapKV | 0.10 | 0.17 | 0.20 | 0.11 |
| Qwen2.5 H2O | 0.14 | 0.24 | 0.47 | 0.71 |
| Qwen2.5 StreamingLLM | 0.13 | 0.21 | 0.54 | 0.68 |
| Qwen2.5 SnapKV | 0.10 | 0.16 | 0.21 | 0.33 |

(fraction of tokens, among those whose next token appeared before, whose
every earlier occurrence was mostly evicted; about 80% of tokens in every
bin have appeared before)

- For H2O and StreamingLLM, the probability that the needed token was
  evicted goes from 13-14% for harmless tokens to 57-71% for the worst ones.
  That is the "it refers to something that got evicted" story, now with
  numbers.
- SnapKV is different: its worst tokens mostly still have the next token
  somewhere in the cache. A guess we did not check: its scores come from
  the last 32 prompt queries, so it may keep scattered single tokens of a
  name but not the neighbours an induction style copy needs.
- The token level copy features miss a fair number of real copies, because a
  name is often tokenized differently the first time (" Wedyen" vs "Wedyen"
  after "to"). A string check finds the whole word earlier for 58 to 86% of
  the mid-word KL > 5 tokens under StreamingLLM and SnapKV, against 30% for
  random mid-word pieces. For H2O it is only 17 to 29% (n = 6 to 7): the
  names H2O still gets wrong tend to be ones the model completes without a
  matching earlier string (general knowledge, or a mention spelled
  differently).

Examples (all Qwen2.5-7B unless noted; distance is in tokens back to the
earlier mention; keep is the kept fraction of the token to copy):

| text before -> next token | baseline | method | KL | earlier mention |
|---|---|---|---|---|
| "...village of Taboulaunt, peopled mostly with Jews and ferrymen.\n\nSou" -> "beit" | "beit" 0.71 | Streaming: "k" 0.87 | 11.9 (H2O 11.2; Qwen3 16.9) | a list "--Tyijet.--Bulawan.--Soubeit", 2549 back, keep 0.00 |
| "...the country abounds in grain and cattle of the finest breed.\n\nBul" -> "awan" | "awan" 0.88 | Streaming: "bul" | 8.8 (H2O 8.3) | same list, 2424 back, keep 0.00 |
| "...and general air of contentment among the young people. Sexton" -> "ess" | "ess" 0.999 | Streaming: " was" | 9.2 (H2O 0.0) | "Sextoness" 9 times, 2687 to 7814 back; Streaming keeps none, H2O keeps one copy in 49% of heads |
| "...She was Cissy Trix" -> "it" | "it" 1.000 | Streaming: "," | 8.2 (H2O 0.0) | "Trixit" 8 times, nearest 2509 back |
| "...formed a loose "O. W."\n\n"From W" -> "utz", "ler" | 0.75, 0.98 | Streaming: ".", ',"' | 7.1, 7.0 (H2O 0.0) | "Wutzler" 8 times, 5237 to 7294 back |
| "...Three of the mamelukes and ourselves went to Wed" -> "yen" | "yen" 0.98 | Streaming: "a" | 9.8 | "Wedyen" once, tokenized differently |
| "...One excellent side to living without hope, mas" -> "kee" | "kee" 0.99 | Streaming: "quer" | 6.3 (H2O 5.9) | not in the earlier text; "maskee" (pidgin for "never mind") is predicted from the dialogue style |
| "...and welcome to our Street Chapel, Mr. Hack" -> "h" | "h" 0.985 | H2O: "!"" | 6.8 (Streaming 0.0) | "Hackh" twice, tokenized differently |

These are what eviction costs on plain book text: the model forgets how a
rare name it read 2k+ tokens ago is spelled, and does so with confidence.
Streaming loses everything outside the window; H2O often keeps one copy of
a frequent name ("Sextoness", "Trixit", "Wutzler" all KL 0.0 under H2O) but
loses names that were mentioned once or twice ("Soubeit", "Bulawan"). The
same handful of tokens shows up in both models' top lists. Sample 20 (a
travel book listing Moroccan places: "Soubeit", "Bulawan", "Meramer") has
the most KL > 5 tokens for H2O and StreamingLLM on both models. By total KL
the worst StreamingLLM sample on both is sample 53, a story written in Irish
dialect ("shtuck", "Oi dunno"), where the model has to keep inferring the
spelling style from earlier text.

## 5. Shared or method specific

Overlap of top 1% token sets (164 tokens) between methods, Qwen3-8B
(Qwen2.5-7B within a few points; random overlap would be 0.01):

| | KIVI-2 | int4 centered | K8/V2 | H2O | Streaming | SnapKV |
|---|---|---|---|---|---|---|
| KIVI-4 | 0.21 | 0.14 | 0.25 | 0.17 | 0.13 | 0.16 |
| KIVI-2 | | 0.13 | 0.21 | 0.19 | 0.17 | 0.16 |
| int4 centered | | | 0.18 | 0.08 | 0.06 | 0.08 |
| H2O | | | | | 0.42 | 0.30 |
| Streaming | | | | | | 0.39 |

Spearman rank correlation of per token KL is 0.58 to 0.76 for every pair.
Most of that is shared dependence on baseline entropy (flat distributions
move more under any change). Within eviction the hard tokens overlap a lot
(the forgotten names above); quantization methods share less with each
other than eviction methods do, which fits the "blurs close calls" picture:
which close call flips depends on the exact error pattern.

## 6. Fresh text: how common are knife edge tokens?

Same Qwen3-8B setup on the next 112 samples (28672 tokens, samples 64 to
175 of the same 20 books, no overlap with the 64 above). Summary:
`results/tails_fresh_Qwen3-8B_c8192_skip64.json`.

| method | KL mean | max | n KL>1 | n KL>5 | top 1% share | samples with KL>5 |
|---|---|---|---|---|---|---|
| int8 | 0.0009 | 0.1 | 0 | 0 | 0.10 | 0 |
| KIVI-4 | 0.0018 | 0.6 | 0 | 0 | 0.13 | 0 |
| KIVI-4, first 32 bf16 | 0.0013 | 0.2 | 0 | 0 | 0.12 | 0 |
| KIVI-2 | 0.0330 | 3.3 | 27 | 0 | 0.16 | 0 |
| noise on K 5%, seed 0 / 1 | 0.0019 / 0.0017 | 0.2 / 0.1 | 0 | 0 | 0.12 / 0.11 | 0 |
| H2O 2048 | 0.0291 | 11.1 | 84 | 6 | 0.37 | 5 |
| StreamingLLM 2048 | 0.0700 | 19.8 | 274 | 29 | 0.36 | 18 |

- No knife edge token in 28672 fresh tokens. Over both sets that is one in
  about 45k tokens on Qwen3-8B, and none in 16k on Qwen2.5-7B. Rare, but
  each one is big enough to double a 4 bit method's mean KL on a 16k token
  eval.
- KIVI-4 on fresh text (0.0018) matches the first set once the knife edge
  token is removed (0.0020). Sinks in bf16 still help a bit (0.0013, -28%).
- Eviction tails reproduce. StreamingLLM: 1.0 KL > 5 tokens per 1000 (2.9
  on the first set), H2O 0.2 (0.5). The worst tokens have baseline p 0.97
  to 0.996 (median) and the method always changes the top-1. The worst one:
  "...and Mr. Johnson in his History of English[[ Gard]]ening", baseline
  p = 1.000, StreamingLLM says " Literature" with p 0.985 (KL 19.8). The
  same title ("...History of English Gardening") appeared 5235 tokens back
  and was evicted. The word "Gardening" itself was less than 40 tokens back
  ("Encycl. of Gardening"), so the model did not need the word, it needed
  the earlier title.
- Eviction KL also rises with the length of the earlier verbatim match:
  StreamingLLM 0.045 for tokens with no earlier occurrence, 0.079 for
  matches of 2-3 tokens, 0.14 for 4-7, 0.18 for 8-15 (H2O 0.017 -> 0.033
  -> 0.054 -> 0.15). Quantization is flat across the same bins (KIVI-4
  0.0015 to 0.0018). Same pattern on the first set.

## Caveats

- 64 + 112 samples from the first 20 PG-19 test books, one domain. One
  bistable token in 45k is a single observation, so "rare" is all we can
  say about the rate. Other text (code, tables, lists) may have many more.
- "Copy available" is token level: it misses copies tokenized differently
  and counts accidental bigram repeats. The string check helps for words
  but was only applied to the hard set and a random reference.
- "Kept" is averaged over layers and KV heads. A name can be gone from 90%
  of heads and still be read from the other 10%; we did not trace which
  heads the baseline actually uses (attention from the hard token was not
  recorded).
- The noise control adds noise to everything except the last 128 context
  tokens, like KIVI. It is a control for "any perturbation of this size",
  not a model of any particular quantizer.

## What to do with this

- Report KL > 1 and KL > 5 counts (or the top 1% share) instead of max KL.
  Max is one token, and on Qwen3-8B it was the same token for 15 different
  configs.
- Before reading anything into a tail token, run a random-noise control of
  matching mean KL. If noise hits the same token, it is the baseline, not
  the method.
- For eviction, the tail is the metric that matters: mean KL hides that
  StreamingLLM breaks 48 confident predictions per 16k tokens on Qwen3-8B
  (H2O 8, SnapKV 11), mostly on names. Retrieval style tasks (needle,
  passkey) should hit the same mechanism much harder.
