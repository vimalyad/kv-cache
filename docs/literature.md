# Literature notes

These are the papers we started from. The notes are short on purpose. Numbers
quoted here are what the authors report, and we have not reproduced them yet.

## Surveys

- **Key, Value, Compress: A Systematic Exploration of KV Cache Compression
  Techniques** (arXiv 2503.11816, 2025). A taxonomy by underlying principle.
  https://arxiv.org/abs/2503.11816
- **Systematic review of KV cache optimization** (arXiv 2603.20397, 2026). Five
  directions: eviction, compression/reconstruction, hybrid memory, new
  attention designs, combinations. https://arxiv.org/html/2603.20397v1
- **Keep the Cost Down: A Review on Methods to Optimize LLM's KV Cache
  Consumption** (arXiv 2407.18003, 2024). Older, good background.
  https://arxiv.org/html/2407.18003v4
- **Rethinking KV Cache Compression Techniques for LLMs** (MLSys 2025, arXiv
  2503.24000). Speedups shrink a lot once FlashAttention / PagedAttention are
  in the baseline, and some task types fail badly. Worth keeping in mind before
  claiming any speed numbers. https://arxiv.org/html/2503.24000v1

## Evaluation methodology (closest to what we want to do)

- **Accuracy is Not All You Need** (Dutta et al., NeurIPS 2024, arXiv
  2407.09141). Compressed models can match accuracy within 2% while 5 to 13% of
  individual answers flip. They propose KL divergence and flips as distance
  metrics and show they correlate. This is the main precedent for using KL
  here. https://arxiv.org/abs/2407.09141
- **Benchmarking KV-cache optimizations across task quality and efficiency**
  (Bayreuth, arXiv 2607.05399). KIVI, TurboQuant, SnapKV, CaM on LongBench
  with Llama-3.1-8B and Mistral-7B. Compression ratio alone is not enough to
  judge a method. https://www.alphaxiv.org/abs/2607.05399
- **KVDiagnosis** (arXiv 2608.09412). Diagnostic benchmark for KV compression
  on long context. https://arxiv.org/pdf/2608.09412
- **Hold Onto That Thought: Assessing KV Cache Compression on Reasoning**
  (arXiv 2512.12008). H2O and a decode-time SnapKV do best on reasoning
  traces. Eviction at small budgets makes traces longer, so the saved memory
  is partly paid back in extra tokens. Has a kvpress fork with decode-time
  compression. https://arxiv.org/html/2512.12008v1

## Quantization

- **KIVI**: 2 bit, keys quantized per channel, values per token, with a
  full precision residual window of recent tokens.
- **KVQuant** (arXiv 2401.18079). Per channel pre-RoPE key quantization,
  non-uniform datatypes, dense+sparse outliers. Reports under 0.1 PPL increase
  at 3 bit on Wikitext-2. https://arxiv.org/abs/2401.18079
- **XQuant** (arXiv 2508.10395). Caches layer input X instead of K/V and
  rematerializes them. Has a stronger KIVI baseline (KIVI*) that is useful for
  checking our own KIVI numbers. https://arxiv.org/pdf/2508.10395
- **TurboQuant** (Zandieh et al., 2025). Random rotation + Lloyd-Max
  codebooks. Community MLX ports disagree on whether keys can go below 8 bit
  without breaking greedy decode (https://github.com/arozanov/turboquant-mlx).
  Keys seem much more sensitive than values, which is something to test
  directly.

## Eviction

- **StreamingLLM**: attention sinks (first few tokens) plus a recent window.
- **H2O**: keep heavy hitters by accumulated attention score.
- **SnapKV**: picks tokens using an observation window at the end of the
  prompt. Compresses once, after prefill.
- **PyramidKV** (arXiv 2406.02069). Gives lower layers a bigger budget and
  upper layers a smaller one. Authors report it beats H2O/SnapKV/StreamingLLM
  at small budgets. https://arxiv.org/abs/2406.02069
- Newer: ReST-KV (arXiv 2605.08840, layer output reconstruction), DropKV (arXiv
  2610.22130), EchoKV (arXiv 2611.05903), Lookahead Q-Cache (arXiv 2505.20334).
- Tooling: NVIDIA kvpress (https://github.com/NVIDIA/kvpress) has many of
  these implemented. Useful to cross check our implementations.

## Low rank and architecture conversion

- **Palu** (ICLR 2025, arXiv 2407.21118). Low rank decomposition of the K/V
  projection weights and caching of the latent. About 50% compression with
  little loss. 11.4x when combined with quantization, but low rank creates
  outliers, so it needs a low-rank-aware quantizer.
  https://arxiv.org/abs/2407.21118
- **TransMLA** (arXiv 2502.07864), **X-EcoMLA** (arXiv 2503.11132), **CARE**
  (ICLR 2026). Convert MHA/GQA models into MLA. Usually needs some training or
  distillation, so it is out of scope at first.

## Cache hierarchies / chains (systems side)

- **CachedAttention / AttentionStore** (arXiv 2403.19708). Saves a session's
  KV to a CPU/disk hierarchy when idle and reloads it layer by layer when it
  comes back. Up to 87% TTFT reduction. https://arxiv.org/abs/2403.19708
- **LMCache** (arXiv 2510.09665). KV cache layer outside vLLM/SGLang, tiers:
  CPU memory, local disk, remote disk, Redis. Up to 15x throughput on
  multi-round QA. https://arxiv.org/abs/2510.09665
- **SGLang HiCache** (LMSYS blog, Sep 2025). GPU / CPU / storage pools behind
  a radix tree prefix cache. https://lmsys.org/blog/2025-09-10-sglang-hicache
- **Mooncake** (FAST 2025). KV centric disaggregated serving, pools KV across
  CPU DRAM and SSD.
- **Tutti** (arXiv 2605.03375). SSD tier restores can be slower than
  recomputing, and GPU bubbles stay above 70% even with GPUDirect Storage.
  https://arxiv.org/abs/2605.03375
- **Where Should the KV Cache Live?** (arXiv 2609.16215). Placement policies
  across GPU, CPU and SSD for long lived sessions.
  https://arxiv.org/pdf/2609.16215

## Gap we think is open

Most compression papers report perplexity or task accuracy only. Most tiering
papers assume the cache is lossless and report only latency and throughput.
Two things look under-explored:

1. A single harness comparing quantization, eviction and low rank on
   distribution level metrics (KL mean and tail, flips, per layer error).
2. Tiered caches where each tier stores data at a different fidelity (hot =
   bf16, warm = int4, cold = int2 or evicted). This gives a quality / latency /
   memory trade-off per tier, and you can measure the quality side with KL.
