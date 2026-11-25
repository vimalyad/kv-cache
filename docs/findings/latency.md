# Tier latency, done more carefully

How long does it take to resume a cached session from each tier (pinned CPU
memory, local disk) in each codec, compared with recomputing the prefill?
This replaces the disk column of the first two latency runs in the journal,
which did not add up (bf16 at 32k took 10.2 s from disk while kivi4, with
1/3 of the bytes, took 0.74 s).

Date: 2026-11-26. One Daytona H100 box. Code: `src/kvlab/tiers/fileio.py`
(file format, O_DIRECT reads), `src/kvlab/tiers/restore.py` (serial and
pipelined restore), `scripts/tier_ttft.py`, `scripts/tier_decode.py`,
`scripts/disk_bench.sh`, `scripts/check_pipeline.py`, all run by
`scripts/latency_suite.sh`. Tables come from `scripts/latency_tables.py`.

Raw output:

- `results/tier_ttft_Qwen3-8B_1795635823.json`
- `results/tier_ttft_Qwen2.5-1.5B_1795636147.json`
- `results/tier_ttft_Qwen2.5-0.5B_1795636360.json`
- `results/tier_decode_h8d128_1795634976.json`
- `results/tier_latency_Qwen3-8B_1795636436.json` (the old script, rerun at 32k)
- `results/tier_ttft_*_inline_*.json` (CPU tier only, with the inline mode)

## What changed in the method

- **File format.** One raw binary file per layer instead of a `torch.save`
  pickle: a small JSON header, then each tensor at a 4 KiB aligned offset,
  file length padded to 4 KiB. The whole file is read with one `preadv` into
  a pinned, aligned buffer, and the tensors are views into that buffer. No
  unpickling, no extra CPU copy, and the H2D copy is from pinned memory.
- **Separate write phase.** All files for a context are written and
  fsynced first, then `os.sync()`, fadvise(DONTNEED), and a 5 s pause.
  Reads come after.
- **O_DIRECT reads.** Reads bypass the page cache, so it does not matter
  whether DONTNEED worked. O_DIRECT works on this box (overlayfs on kernel
  6.8 passes it through); every read in the json says whether it was used,
  and all were. As a check, `mincore` reports the fraction of each file in
  the page cache before reads.
- **Reads in parallel.** 4 reader threads, one layer file per request, so
  several requests are in flight. Also timed with 1 thread.
- **Timing.** 2 warmup runs, then 5 timed runs; tables show the median and
  the json keeps min / max / std / all runs. Recompute uses
  `logits_to_keep=1` now (the old script computed logits for all 32k
  positions, which adds about 60 ms of lm_head at 32k).
- **What is timed** is the thing a user waits for: restore a session of
  `ctx` tokens and get the logits for T new tokens (T = 1 and T = 512).
  Recompute is a fresh prefill of ctx + T tokens. Restore puts K/V in a
  `DynamicCache` and runs the T tokens on top.
- **Layout.** K/V of a layer, [1, H, S, D], is encoded as
  [H, S/64, 64, D], which is a free view, so decode writes straight back
  into the cache buffer with no transposes.

## The box

H100 80GB HBM3 in a QEMU VM (80 vCPU, 334 GB RAM, kernel 6.8). The sandbox
is a container with an overlayfs root on `/dev/vda`, a 500 GB virtio disk.
It is shared: used space went from 166 GB to 234 GB during the session, and
not all of that was ours. `drop_caches` is not writable. The guest cannot
see what backs the virtio disk or whether the host caches it, so "disk" here
means "this cloud box's local disk", not "an NVMe drive". Files we just
wrote could partly come from a host side cache, and we have no way to rule
that out from inside.

Raw bandwidth (`scripts/disk_bench.sh`, 8 GiB file, two runs a few minutes
apart, so the ranges show how much it moves):

| test | read GB/s |
|---|---|
| dd O_DIRECT, bs=1M (one request at a time) | 0.45 - 0.49 |
| dd O_DIRECT, bs=16M | 2.5 - 3.0 |
| dd O_DIRECT, bs=64M | 3.1 - 4.1 |
| fio O_DIRECT 1M, iodepth 1 / 4 / 32 | 0.64 / 1.7 / 5.2 - 5.8 |
| fio O_DIRECT 4M, iodepth 8, 4 jobs | 5.1 - 6.2 |
| dd buffered after fadvise(DONTNEED) | 1.1 - 1.4 |
| dd buffered, page cache warm | 7.2 - 14.1 |

Writes: 0.6 - 1.0 GB/s with dd, 2.0 - 2.4 GB/s with fio at iodepth 32.

So the disk does about 5 GB/s if enough requests are in flight, and about
0.5 GB/s with one 1 MiB request at a time. Queue depth matters more than
anything else here.

## 1. Disk, done right

Reading every layer file of one session (Qwen3-8B, O_DIRECT, 4 threads,
median of 5):

| ctx | codec | MiB | ms (min-max) | GB/s | GB/s, 1 thread | buffered after fadvise | page cache warm |
|---|---|---|---|---|---|---|---|
| 2048 | bf16 | 288 | 64 (63-78) | 4.72 | 1.93 | 0.90 | 9.50 |
| 2048 | kivi2 | 50 | 18 (17-19) | 2.97 | 1.04 | 0.61 | 8.96 |
| 8192 | bf16 | 1152 | 316 (275-427) | 3.82 | 3.00 | 1.28 | 12.09 |
| 8192 | int8 | 594 | 215 (130-322) | 2.90 | 2.45 | 0.96 | 10.70 |
| 8192 | kivi4 | 342 | 76 (74-77) | 4.71 | 1.98 | 0.96 | 11.13 |
| 8192 | kivi2 | 198 | 56 (54-57) | 3.70 | 1.49 | 0.83 | 10.86 |
| 32768 | bf16 | 4608 | 1105 (912-1137) | 4.37 | 1.86 | 1.20 | 12.60 |
| 32768 | int8 | 2376 | 493 (466-780) | 5.05 | 1.85 | 1.13 | 12.51 |
| 32768 | kivi4 | 1368 | 292 (272-318) | 4.92 | 2.71 | 1.08 | 12.30 |
| 32768 | kivi2 | 792 | 192 (189-248) | 4.32 | 3.07 | 1.28 | 8.40 |

- **Bytes per second is now roughly constant across codecs**: 4.3 to 5.1
  GB/s at 32k for every codec, which is what the raw disk does at high
  queue depth. Time scales with bytes, as it should. The small cases (a few
  MiB per layer, 1k-2k context, small models) drop to 1-3 GB/s because each
  request is small and latency bound.
- Run to run spread on disk is real: at 32k the std is 25 to 58 ms, and a
  few runs are 1.5x slower than the median (int8 8k: 130 to 322 ms). This
  is a shared disk. The CPU column has std under 1 ms.
- **fadvise did work here.** `mincore` said 0% of every file was cached
  before each "buffered after fadvise" read (and 100% before the warm ones).
  But buffered reads are still only 0.5 to 1.3 GB/s, 4x slower than O_DIRECT
  with 4 threads. The slow part of the old setup was the buffered read path
  (one reader, readahead sized requests), not page cache hits.
- **The old script, rerun on this box at 32k**: bf16 from disk 6.07 s
  (journal: 10.2 s), int8 3.12 s (11.9 s), kivi4 1.44 s (0.74 s), kivi2
  0.93 s (0.43 s). So the old numbers were both slow and noisy: 0.8 GB/s for
  bf16 this time, 0.45 GB/s last time, and kivi4 got 2x slower between runs.
  Buffered reads, unpickling, pageable (not pinned) H2D copies and a shared
  disk together explain it. The new path restores the same bf16 session from
  disk in 0.97 s, about 6x faster than the old script on the same box.
- Writing is slow and not on the restore path: 0.2 to 0.8 GB/s for the save
  phase (one fsync per layer file, done one after another). Batching the
  fsyncs or writing with O_DIRECT would help if saves ever matter.

## 2. Decode cost of the codecs

One layer, Qwen3-8B shape (8 KV heads, head_dim 128), CUDA events, 5 x 50
calls. GB/s is bf16 output (K and V) per second. "h2d" is the copy of that
codec's payload from pinned memory, for comparison.

| tokens | codec | payload MiB | decode ms | GB/s out | compiled ms | GB/s out | h2d ms | h2d GB/s |
|---|---|---|---|---|---|---|---|---|
| 8192 | int8 | 16.5 | 0.225 | 149 | 0.028 | 1187 | 0.331 | 52 |
| 8192 | kivi4 | 9.5 | 0.300 | 112 | 0.028 | 1179 | 0.204 | 49 |
| 8192 | kivi2 | 5.5 | 0.339 | 99 | 0.032 | 1065 | 0.116 | 50 |
| 32768 | int8 | 66.0 | 0.804 | 167 | 0.075 | 1789 | 1.219 | 57 |
| 32768 | kivi4 | 38.0 | 1.095 | 123 | 0.081 | 1658 | 0.798 | 50 |
| 32768 | kivi2 | 22.0 | 1.146 | 117 | 0.110 | 1223 | 0.559 | 41 |

(A bf16 device to device copy of 64 MiB takes 0.048 ms, about 2.8 TB/s
read + write. At 2k every compiled decode is about 0.028 ms, the launch
floor.)

- **Eager decode is not cheap.** At 100 to 170 GB/s it runs at about 5% of
  HBM bandwidth: it goes through fp32 temporaries, and the 2/4 bit unpack is
  a stack of shifts and masks, each its own kernel. For kivi4 and kivi2 the
  eager decode (1.1 ms per 32k layer) takes longer than copying the payload
  over PCIe (0.56 to 0.80 ms). So with eager decode a quantized CPU tier
  saves PCIe time and then spends it again on the GPU.
- **`torch.compile` of the same decode is 10 to 15x faster** (1.2 to 1.8
  TB/s of output, close to the copy roofline) with bit identical output.
  Then decode is 7 to 16x cheaper than the transfer, which is what makes
  compression pay off. Almost all of the eager cost is overhead, not math.
  A real fused kernel (dequant inside attention, never writing bf16) would
  skip the 128 MiB output write altogether.
- Encode (save side) is eager only: 1.5 to 2.2 ms per 32k layer, about 80 ms
  for the whole 8B model. Not on the restore path.

Whole model (36 layers, 8B, 32k), restore from pinned CPU only, no model
forward: bf16 84 ms (55 GB/s, PCIe), int8 77 / 50 ms (eager / compiled),
kivi4 74 / 37 ms, kivi2 65 / 27 ms. With compiled decode kivi2 is 3.1x
faster than bf16, eager it is only 1.3x.

## 3. Resume TTFT and overlap

Qwen3-8B, time to the logits of 1 new token after resuming a session.
Median ms, "serial / pipelined". "+c" is the compiled decode.

| ctx | recompute | cpu bf16 | cpu kivi4+c | cpu kivi2+c | disk bf16 | disk int8+c | disk kivi4+c | disk kivi2+c |
|---|---|---|---|---|---|---|---|---|
| 1024 | 37 | 30 / 32 | 33 / 37 | 33 / 37 | 65 / 45 | 60 / 48 | 49 / 47 | 42 / 45 |
| 2048 | 71 | 33 / 32 | 33 / 37 | 33 / 37 | 97 / 69 | 74 / 53 | 52 / 47 | 45 / 45 |
| 4096 | 140 | 38 / 32 | 34 / 36 | 33 / 35 | 174 / 145 | 98 / 70 | 78 / 50 | 66 / 49 |
| 8192 | 287 | 49 / 32 | 38 / 35 | 35 / 35 | 299 / 258 | 176 / 144 | 103 / 75 | 87 / 61 |
| 16384 | 647 | 71 / 44 | 47 / 35 | 42 / 35 | 509 / 478 | 298 / 285 | 261 / 166 | 139 / 108 |
| 32768 | 1532 | 113 / 86 | 65 / 39 | 66 / 47 | 913 / 945 | 519 / 505 | 330 / 318 | 275 / 198 |

Same with 512 new tokens (a new user turn rather than one token):

| ctx | recompute | cpu bf16 | cpu kivi4+c | cpu kivi2+c | disk bf16 | disk kivi4+c | disk kivi2+c |
|---|---|---|---|---|---|---|---|
| 2048 | 88 | 33 / 34 | 35 / 40 | 36 / 40 | 96 / 68 | 55 / 48 | 48 / 48 |
| 8192 | 318 | 61 / 43 | 50 / 46 | 47 / 46 | 428 / 259 | 119 / 88 | 100 / 56 |
| 32768 | 1586 | 173 / 93 | 126 / 102 | 116 / 103 | 1049 / 945 | 408 / 322 | 301 / 207 |

Pipelined without a producer thread ("inline": every copy and decode is
queued on the side stream first, then the model is launched; layer i still
waits only on its own event). Separate run, CPU tier only, 8B, 1 new token,
serial / threaded / inline (`results/tier_ttft_Qwen3-8B_inline_1795636651.json`):

| ctx | recompute | cpu bf16 | cpu kivi4 (eager) | cpu kivi4+c | cpu kivi2+c |
|---|---|---|---|---|---|
| 2048 | 70 | 33 / 32 / 30 | 39 / 45 / 40 | 33 / 35 / 34 | 33 / 35 / 34 |
| 8192 | 288 | 49 / 31 / 30 | 48 / 39 / 40 | 38 / 35 / 35 | 35 / 35 / 35 |
| 32768 | 1531 | 112 / 86 / 85 | 103 / 78 / 78 | 65 / 40 / 40 | 55 / 36 / 37 |

The same run on Qwen2.5-1.5B (`..._inline_1795636764.json`) is not usable:
its forward floor was about 40 ms for most rows instead of the 18-21 ms of
the main run, including plain serial bf16, so something else was using the
box. Left in results/ but not used here.

- **There is a floor of about 30 ms** on this 8B model: the HF eager
  forward of one token (or of 512 tokens, at short context they cost the
  same) is launch bound. CPU bf16 at 1k is 30 ms with 2.9 ms of restore.
  Every resume number includes it. A server with CUDA graphs would have a
  much lower floor, so read the restore parts (section 2 and "restore only"
  in the json) as the portable numbers, and the TTFT as what this stack
  gives.
- **At 32k, from pinned CPU, compiled kivi4 resumes in 39 ms vs 1532 ms
  recompute (39x)**, bf16 in 86 ms (18x). From disk, compiled kivi2 takes
  198 ms (7.7x faster than recompute) and bf16 913 ms (1.7x). The old
  journal row said bf16 from disk was 6x *slower* than recompute at 32k;
  that was the measurement, not the disk.
- **Pipelining helps when the restore is long and does not need the CPU**:
  disk reads (the reader threads release the GIL) and long CPU restores.
  Disk kivi2+c at 32k: 275 -> 198 ms; disk bf16 at 8k with 512 tokens:
  428 -> 259 ms; CPU kivi4+c at 32k: 65 -> 39 ms, which is about the forward
  floor, so the restore is almost fully hidden. CPU bf16 at 16k: 71 -> 44.
- **It hurts at short context.** With a producer thread, CPU restores at
  1k-2k are 2 to 7 ms slower pipelined than serial. HF's forward is
  launch bound on the CPU, and a second Python thread launching decode
  kernels competes with it for the GIL. Eager kivi (many small kernels) is
  hit hardest. The inline mode (queue all copies and decodes first, no
  thread, the GPU still overlaps them with the layers) avoids most of that:
  at 2k it is within 1 ms of serial (bf16 is 30 vs 33 ms serial), and at
  8k-32k it matches the threaded version. For a CPU tier it is the better
  choice; for disk a thread (or async IO) is still needed for the reads.
- Disk bf16 at 32k is the one case where pipelining did not help (913 vs
  945, within the run to run noise of about 50 ms): the restore (970 ms) is
  so much longer than the forward that there is little to hide.
- **Correctness.** Before every timed run the destination buffers are
  filled with NaN, so a layer that read its K/V before the copy landed would
  give NaN logits. None did, in any run, including with an artificial 3 ms
  delay per layer in the producer (`scripts/check_pipeline.py`). Pipelined
  and serial logits differ by at most one bf16 step (0.0625): the HF forward
  itself is not bit repeatable on the same cache for some inputs, which the
  check script shows directly. Top-1 matches the untouched cache for every
  codec at 32k; max logit error vs the original cache is about 0.06 (bf16,
  from the non contiguous original V layout), 0.13 (int8), 0.09 (kivi4) and
  0.69 (kivi2).

## 4. Break even: when is a restore faster than recompute?

First context length from which the best mode of a restore stays more than
5% faster than recompute, for 1 new token. In brackets, recompute / restore
at 32k.

| tier, codec | Qwen3-8B | Qwen2.5-1.5B | Qwen2.5-0.5B |
|---|---|---|---|
| cpu bf16 | 1k (17.8x) | 4k (18.3x) | 8k (11.0x) |
| cpu kivi4 (compiled) | 1k (39x) | 4k (15x) | 8k (10x) |
| cpu kivi2 (compiled) | 1k (33x) | 4k (16x) | 8k (10x) |
| disk bf16 | 8k (1.7x) | 4k (1.7x) | 8k (1.9x) |
| disk int8 (compiled) | 2k (3.0x) | 4k (3.1x) | 8k (4.0x) |
| disk kivi4 (compiled) | 2k (4.8x) | 4k (6.1x) | 8k (6.0x) |
| disk kivi2 (compiled) | 2k (7.7x) | 4k (8.2x) | 8k (6.3x) |

Recompute times for reference (1 new token): 8B 37 / 140 / 287 / 1532 ms at
1k / 4k / 8k / 32k; 1.5B 17 / 33 / 68 / 373; 0.5B 15 / 15 / 30 / 188.

- Recompute gets cheap for small models, so the break even moves out: from
  pinned CPU it is 1k for 8B, 4k for 1.5B and 8k for 0.5B. But a big part of
  that is the launch floor again: 0.5B recompute is flat at 15 ms up to 4k,
  and no resume can beat 15 ms here because it pays the same forward.
- For disk, compression is what makes the tier worth having. On 8B, disk
  bf16 only wins from 8k (and only 1.1x there), while disk kivi2 wins from 2k
  and is 4.7x faster than recompute at 8k. On every model, compressed disk
  restores beat bf16 disk restores by about 3x (kivi4) to 5x (kivi2) at 16k-32k.
- At 32k everything beats recompute on every model, and the CPU tier beats
  it by 10x or more.

## Caveats

- One box, one day, a shared virtio disk. Disk numbers moved by up to 2x
  between runs of the same test (dd O_DIRECT write 0.96 then 0.59 GB/s). Use
  the GB/s columns, and the ratio to the raw disk test, more than the ms.
- A host side cache behind the virtio disk cannot be ruled out. The fio
  numbers (5-6 GB/s) are plausible for a real NVMe drive, so it may not
  matter, but we cannot tell.
- The model forward is plain HF eager (sdpa), batch 1, no CUDA graphs.
  Server stacks would have a lower TTFT floor, which makes restores look
  better relative to recompute than here, especially for small models.
- Decode is still a separate pass that writes bf16. The compiled version
  shows the overhead is mostly gone with fusion; a kernel that reads the
  packed codes inside attention would also save the bf16 write.
- Recompute is timed at batch 1 on an otherwise idle GPU. Under load,
  recompute competes for the same GPU while a restore mostly uses PCIe and
  disk, which favours restoring even more.
