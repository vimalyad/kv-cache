# Downstream tasks: does low KL mean right answers?

2026-11-26. Everything before this was teacher forced next token KL on PG-19.
This round checks whether the methods still get answers right, on three
instruct models: Qwen2.5-7B-Instruct (has a k_proj bias), Qwen3-8B (thinking
turned off through the chat template) and Mistral-7B-Instruct-v0.3. One H100,
about 2.5 hours for everything.

Code: `src/kvlab/eval/{common,needle,qa,mc}.py`, run by
`scripts/sweep_downstream.sh` and `scripts/followup_downstream.sh`. Tables
come from `python scripts/downstream_tables.py`. Raw files:
`results/{needle,qa,mc_mmlu}_<model>_*.json` and
`results/kl_<model>_pg19_c8192_*.json` (the instruct models, same method set,
32 x 256 tokens at 8k).

## Setup

Same idea as the KL harness: prefill the prompt, apply the method once to the
cache, then continue. Details that matter:

- The last prompt token is held back. We prefill `prompt[:-1]`, compress, then
  feed the last token on top of the compressed cache. So even the first answer
  token sees only the compressed cache. (The usual SnapKV setup produces the
  first token from the full prefill; ours is slightly stricter.)
- Greedy decoding after that. Tokens generated during decoding stay in bf16
  and are never evicted. Methods are prefill time only.
- Eviction budgets are a fraction of the prompt length (25% and 12.5%), per KV
  head, same as the journal. SnapKV window 32 and pooling kernel 7; H2O keeps
  budget/2 recent tokens plus heavy hitters by attention accumulated over all
  prompt queries; StreamingLLM keeps 4 sinks.
- int4 = per token, group 32. "centered" subtracts the per channel mean over
  tokens first. KIVI keeps the last 128 tokens in bf16.

Tasks:

1. **Passkey**: a random 6 digit number stated once ("The passkey is N.
   Remember it: the passkey is N.") at depth 10/30/50/70/90% of PG-19 text, at
   4k, 8k, 16k and 32k tokens, 6 prompts per cell, so 120 prompts per method.
   Question at the end, answer prefix "The passkey is", 12 new tokens, correct
   if the first number in the output is the key.
2. **LongBench QA**: hotpotqa, qasper, narrativeqa, 100 random examples each,
   LongBench prompts (question after the document) and its token F1. Documents
   are cut in the middle to fit 8k tokens (mean prompt 7.8k / 4.8k / 8.2k
   tokens). Max new tokens 32 / 64 / 64 (LongBench uses 128 for the last two;
   cut for time; the models answer in a few words anyway). Answers are cut at
   the first newline. Besides F1 against the gold answers we report F1 of each
   method's answer against the baseline answer, which is a cleaner "did the
   output change" measure.
3. **MMLU flips**: 500 random test questions, 5-shot from the dev split, plain
   text prompt ending in "Answer:" (mean 655-740 tokens). The answer is the
   argmax over the A/B/C/D logits. Flip rate = fraction of questions whose
   correctness differs from the baseline cache (Dutta et al. 2024). KL is on
   the renormalized A-D distribution.

## Results

Teacher forced KL on PG-19, 8k context, 32 x 256 tokens: mean KL (top-1
agreement). Same methods, same models as the tasks below.

| method | Qwen2.5-7B-Instruct | Qwen3-8B | Mistral-7B-Instruct-v0.3 |
|---|---|---|---|
| int4 | **6.14 (0.07)** | 0.025 (0.94) | 0.0024 (0.98) |
| int4 centered | 0.0038 (0.97) | 0.0139 (0.95) | 0.0054 (0.96) |
| Hadamard int4 centered | 0.0027 (0.98) | 0.0092 (0.97) | 0.0033 (0.97) |
| KIVI-4 | 0.0016 (0.98) | 0.0051 (0.98) | 0.0012 (0.98) |
| KIVI-2 | 0.035 (0.90) | 0.038 (0.91) | 0.028 (0.92) |
| StreamingLLM 25% | 0.074 (0.90) | 0.089 (0.89) | 0.098 (0.87) |
| SnapKV 25% | 0.039 (0.92) | 0.041 (0.92) | 0.038 (0.92) |
| H2O 25% | 0.039 (0.92) | 0.037 (0.92) | 0.023 (0.93) |
| StreamingLLM 12.5% | 0.108 (0.87) | 0.125 (0.87) | 0.125 (0.85) |
| SnapKV 12.5% | 0.075 (0.89) | 0.082 (0.89) | 0.064 (0.89) |
| H2O 12.5% | 0.070 (0.89) | 0.071 (0.90) | 0.053 (0.90) |

Passkey accuracy, all 120 prompts (by length 4k / 8k / 16k / 32k). Baseline is
1.00 everywhere on all three models.

| method | Qwen2.5-7B-Instruct | Qwen3-8B | Mistral-7B-Instruct-v0.3 |
|---|---|---|---|
| int4 | **0.00** (0 / 0 / 0 / 0) | 1.00 | 1.00 |
| int4 centered | 1.00 | 0.99 (one miss at 32k) | 1.00 |
| Hadamard int4 centered | 1.00 | 1.00 | 1.00 |
| KIVI-4 | 1.00 | 1.00 | 1.00 |
| KIVI-2 | 0.99 (one miss at 32k) | 1.00 | 1.00 |
| StreamingLLM 25% | 0.21 | 0.21 | 0.21 |
| SnapKV 25% | **1.00** | **1.00** | **1.00** |
| H2O 25% | 0.28 (.40 / .27 / .23 / .20) | 0.62 (.77 / .70 / .57 / .43) | 0.50 (.90 / .57 / .27 / .27) |
| StreamingLLM 12.5% | 0.20 | 0.20 | 0.19 |
| SnapKV 12.5% | **1.00** | **1.00** | **1.00** |
| H2O 12.5% | 0.00 | 0.04 | 0.10 |

Passkey by depth for the eviction methods (Qwen2.5-7B-Instruct / Qwen3-8B /
Mistral, 24 prompts per cell):

| method | 10% | 30% | 50% | 70% | 90% |
|---|---|---|---|---|---|
| StreamingLLM 25% | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | .04 / .04 / .04 | 1 / 1 / 1 |
| H2O 25% | .04 / .83 / .54 | .12 / .46 / .38 | .17 / .46 / .33 | .04 / .33 / .29 | 1 / 1 / .96 |
| H2O 12.5% | 0 / .17 / .21 | 0 / 0 / .08 | 0 / .04 / .08 | 0 / 0 / .12 | 0 / 0 / 0 |
| SnapKV 12.5% | 1 / 1 / 1 | 1 / 1 / 1 | 1 / 1 / 1 | 1 / 1 / 1 | 1 / 1 / 1 |

LongBench F1 against gold / F1 against the baseline answer (x100), n=100 per
task.

| method | Qwen2.5 hotpot | qasper | narr. | Qwen3 hotpot | qasper | narr. | Mistral hotpot | qasper | narr. |
|---|---|---|---|---|---|---|---|---|---|
| baseline | 46.9 | 42.7 | 25.6 | 53.4 | 50.7 | 24.4 | 44.4 | 40.8 | 25.3 |
| int4 | **20.6 / 31** | **9.0 / 11** | **5.8 / 22** | 50.6 / 86 | 49.8 / 89 | 26.2 / 82 | 44.2 / 97 | 41.5 / 91 | 26.9 / 90 |
| int4 centered | 45.9 / 89 | 43.1 / 91 | 25.9 / 85 | 53.9 / 93 | 48.0 / 87 | 26.7 / 84 | 44.5 / 93 | 39.4 / 89 | 26.4 / 89 |
| Had. int4 centered | 48.9 / 91 | 43.4 / 91 | 26.4 / 89 | 53.2 / 96 | 50.1 / 92 | 23.4 / 88 | 44.4 / 97 | 39.5 / 93 | 24.7 / 93 |
| KIVI-4 | 46.6 / 95 | 43.4 / 96 | 25.3 / 91 | 52.2 / 96 | 49.7 / 95 | 25.6 / 95 | 43.4 / 98 | 40.0 / 92 | 25.5 / 98 |
| KIVI-2 | 44.7 / 83 | 41.2 / 78 | 26.0 / 74 | 48.3 / 81 | 47.1 / 80 | 24.8 / 76 | 44.6 / 90 | 39.9 / 81 | 24.8 / 80 |
| StreamingLLM 25% | 28.6 / 50 | 26.0 / 52 | 21.7 / 53 | 39.1 / 48 | 29.1 / 50 | 18.8 / 54 | 36.6 / 63 | 26.3 / 49 | 21.3 / 64 |
| SnapKV 25% | 46.3 / 95 | 41.3 / 86 | 26.4 / 89 | 53.7 / 94 | 47.0 / 84 | 23.6 / 87 | 43.8 / 94 | 39.5 / 83 | 25.3 / 88 |
| H2O 25% | 43.5 / 76 | 37.8 / 75 | 28.0 / 77 | 51.8 / 82 | 41.9 / 74 | 24.6 / 79 | 42.6 / 87 | 36.0 / 74 | 25.4 / 76 |
| StreamingLLM 12.5% | 27.8 / 43 | 25.6 / 49 | 20.4 / 47 | 33.0 / 41 | 28.0 / 49 | 17.4 / 51 | 36.9 / 61 | 25.2 / 48 | 21.4 / 58 |
| SnapKV 12.5% | 46.0 / 86 | 39.2 / 80 | 27.7 / 79 | 52.0 / 90 | 45.5 / 79 | 26.0 / 78 | 43.6 / 90 | 36.4 / 76 | 24.2 / 78 |
| H2O 12.5% | 44.7 / 66 | 34.4 / 64 | 26.3 / 64 | 49.1 / 79 | 38.3 / 66 | 23.8 / 68 | 42.5 / 82 | 34.8 / 66 | 26.2 / 68 |

SnapKV minus H2O, F1 points, paired bootstrap 95% CI, pooled over the 3 tasks
(300 examples per model):

| budget | Qwen2.5-7B-Instruct | Qwen3-8B | Mistral-7B-Instruct | all 900 |
|---|---|---|---|---|
| 25% | +1.6 [-0.4, +3.8] | +2.0 [+0.2, +3.9] | +1.5 [-0.3, +3.3] | +1.7 [+0.6, +2.8] |
| 12.5% | +2.5 [-0.2, +5.2] | +4.1 [+2.0, +6.5] | +0.2 [-1.9, +2.4] | +2.3 [+1.0, +3.6] |

The biggest per task gap is qasper (+3.4 to +7.2). On narrativeqa the two are
even (H2O is slightly ahead in 3 of 6 cells, within noise).

MMLU 5-shot, n=500: accuracy % / flip rate % / KL on the A-D distribution.

| method | Qwen2.5-7B-Instruct | Qwen3-8B | Mistral-7B-Instruct-v0.3 |
|---|---|---|---|
| baseline | 73.8 / 0 / 0 | 74.2 / 0 / 0 | 59.2 / 0 / 0 |
| int4 | 72.2 / 4.0 / 0.039 | 74.6 / 1.2 / 0.0094 | 59.0 / 3.4 / 0.014 |
| int4 centered | 73.8 / 1.6 / 0.0044 | 74.6 / 2.4 / 0.0073 | 59.4 / 2.2 / 0.0079 |
| Hadamard int4 centered | 73.4 / 1.2 / 0.0035 | 74.6 / 1.6 / 0.0035 | 58.4 / 1.6 / 0.0066 |
| KIVI-4 | 73.8 / 0.0 / 0.0004 | 74.4 / 0.2 / 0.0005 | 59.2 / 0.8 / 0.0008 |
| KIVI-2 | 74.0 / 1.4 / 0.0057 | 74.2 / 2.4 / 0.017 | 59.2 / 2.4 / 0.014 |
| StreamingLLM 25% | 73.4 / 1.6 / 0.011 | 74.2 / 2.8 / 0.033 | 58.2 / 3.8 / 0.032 |
| SnapKV 25% | 73.4 / 1.2 / 0.0030 | 73.8 / 1.2 / 0.0075 | 59.4 / 2.6 / 0.0066 |
| H2O 25% | 73.8 / 2.0 / 0.026 | 74.0 / 3.4 / 0.041 | 57.8 / 5.0 / 0.040 |
| StreamingLLM 12.5% | 72.2 / 4.0 / 0.069 | 74.4 / 4.2 / 0.077 | 56.8 / 9.2 / 0.106 |
| SnapKV 12.5% | 73.2 / 3.0 / 0.050 | 74.0 / 4.6 / 0.077 | 57.0 / 7.4 / 0.062 |
| H2O 12.5% | 68.4 / 10.2 / 0.284 | 69.2 / 10.6 / 0.268 | 56.2 / 11.8 / 0.183 |

With 500 questions one question is 0.2 points; the paired 95% CI on an
accuracy change is about +-1.2 to 1.8 points for most rows. Only H2O 12.5% has
an accuracy drop clearly outside it on all three models (-3.0 to -5.4).

Rank agreement between PG-19 KL and the task drop, Spearman over the 11
methods (`downstream_tables.py` prints these):

| | passkey | QA F1 | MMLU acc |
|---|---|---|---|
| Qwen2.5-7B-Instruct | 0.66 | 0.85 | 0.74 |
| Qwen3-8B | 0.54 | 0.86 | 0.53 |
| Mistral-7B-Instruct | 0.63 | 0.81 | 0.57 |

Within MMLU, the KL on the answer distribution ranks the flip rate almost
perfectly (Spearman 0.91 to 0.97), but ranks the accuracy change less well
(0.62 to 0.89).

## What we see

- **The int4 collapse on Qwen2.5 is a real task failure, and centering fixes
  it.** Plain per token int4 on Qwen2.5-7B-Instruct: 0/120 passkeys, QA F1
  down 27 points pooled (hotpotqa 47 -> 21, qasper 43 -> 9). The answers are
  garbage ("primstt ret ret ret...", stray `<|im_start|>`). Centered int4 and
  Hadamard + centered int4 are at baseline on every task (QA within +-1.1 F1,
  passkey 120/120). On Qwen3 and Mistral plain int4 is fine everywhere. This
  matches the journal's k_proj bias story exactly, now on downstream tasks.
- **But MMLU barely notices the same collapse.** int4 on Qwen2.5-Instruct
  costs only 1.6 MMLU points (73.8 -> 72.2, 4% flips, answer KL 0.04), while
  PG-19 KL is 4.3 to 6.1 at every context length we tried (128, 512, 2k, 8k
  in `scripts/followup_downstream.sh`), and the KL at the very first
  continuation position is already 1.4 to 3.2. So it is not that MMLU prompts
  are short. Our guess: picking one letter after a 5-shot "Answer:" pattern is
  very constrained and survives a badly damaged cache, while free generation
  compounds the damage token by token (in QA the median first token KL is only
  0.05, then the answers fall apart). Not tested further. The lesson is that a
  single next token MC score can completely hide a broken cache.
- **SnapKV is the clear winner once the question comes last, H2O is not.** On
  passkey SnapKV gets 120/120 at 25% *and* 12.5% on all three models, while H2O
  gets 28-62% at 25% and 0-10% at 12.5%. On LongBench SnapKV beats H2O by 1.7
  F1 at 25% and 2.3 at 12.5% (900 paired examples, both CIs exclude 0), and its
  answers match the baseline answer much more often (F1 vs baseline 83-95 vs
  74-87 at 25%). This reverses the PG-19 KL ranking, where H2O was a bit better
  than SnapKV on 6 of 7 base models and equal to it on the instruct models.
- **Why H2O fails passkey.** H2O's accumulated attention favours old tokens
  (token j is attended by S - j queries; same issue as the raw `policy=score`
  tier placement in the journal), and half its budget is a recent window. So
  it keeps the start of the context and the end: passkeys at 90% depth are
  found (inside the recent window at 25%), and at 10% depth it does best on
  Qwen3 / Mistral (.83 / .54), but the middle gets lost. At 12.5% the recent
  window is 6.25% of the prompt and even the 90% depth fails. A needle stated
  once is not a heavy hitter for the queries that came before the question.
- **StreamingLLM only finds what is in its window.** Exactly the 90% depth
  cells (and one 70% prompt), i.e. 20% overall. On QA it loses 9 to 17 F1.
  KL had it worst too, so here KL and task agree.
- **KL ranks QA quality well but misses retrieval.** Spearman between PG-19 KL
  and QA drop is 0.81 to 0.86. For passkey it is 0.54 to 0.66, mostly because
  of H2O vs SnapKV: same KL, 100% vs 28-62%. The KL harness measures how well
  the cache predicts book text continuations, which is about recent and
  frequently attended context; it does not ask "can you still find this one
  sentence". For quantization the two agree: every quant method with PG-19 KL
  below about 0.04 kept passkey at 99-100%.
- **KIVI-2 has the largest output changes among the quant methods** (F1 vs
  baseline 74-90, MMLU flips 1.4-2.4%), but gold F1 only drops 0 to 2.8
  points. KIVI-4 is close to lossless on everything (MMLU flips 0 / 0.2 / 0.8%,
  F1 vs baseline 91-98).
- **Flips show change that accuracy hides** (the Dutta et al. point). StreamingLLM
  12.5% on Qwen3: accuracy 74.4 vs 74.2, flips 4.2%. SnapKV 12.5% on Qwen3:
  -0.2 accuracy, 4.6% flips. Even the free-looking methods change 1-3% of
  answers; only KIVI-4 is close to zero.

## Caveats

- Three models, 7-8B, one prompt format per task. Passkey is easy for the
  baseline (100% everywhere), so it only measures losses, and one needle type
  with a repeated sentence is the friendly version of the test. A harder
  multi-needle or multi-key variant would separate the quant methods more.
- QA: 100 examples per task, F1 per task has a standard error of about 4
  points, so per task differences under ~5 points mean little on their own.
  The paired comparisons and the pooled numbers are much tighter. Context is
  cut to 8k, max new tokens is lower than LongBench's for qasper and
  narrativeqa, and scores are not comparable to published LongBench numbers.
- MMLU prompts are short (655-740 tokens), so 12.5% is about 85 tokens. KIVI
  keeps 128 recent tokens in bf16, so on MMLU KIVI-2/4 only quantize part of
  the prompt (memory 0.43 / 0.52 instead of 0.20 / 0.32). For SnapKV with tiny
  budgets we shrink the observation window to budget/2 (it crashed otherwise
  when the budget was smaller than the 32 token window; this only affects
  MMLU at 12.5%).
- All methods are applied once at prefill; decoded tokens stay in bf16. A real
  KIVI or a decode time H2O would also compress the generated tokens. Answers
  here are short (at most 64 tokens), so this should not matter much.
- H2O is the one shot prefill variant with recent = budget/2. Other splits or
  normalizing the accumulated score (like `score_norm` for the tiers) may well
  fix much of its retrieval failure. Not tried.
- "Qwen/Qwen3-8B" is the post-trained hybrid thinking checkpoint (the base
  model is Qwen3-8B-Base). The journal's earlier "Qwen3-8B (base)" runs used
  this same checkpoint without a chat template.
- The Spearman numbers are over 11 methods with several ties at 0 or 100%
  (passkey), so treat them as rough.

## Process notes

- The first MMLU run for Qwen2.5-7B-Instruct crashed (SnapKV window larger
  than the budget, see above) and was rerun in the follow up job.
- `box.py await` died once on a transient 5xx page from the API while the job
  kept running. It now retries failed polls.
