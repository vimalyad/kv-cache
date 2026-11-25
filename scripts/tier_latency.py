"""Resume cost of a cached context: recompute vs restore from a tier.

For each context length we time:
- recompute: a fresh prefill of the whole context on the GPU
- for each codec, for CPU (pinned) and disk:
    save    = encode on GPU + copy out (+ file write for disk)
    restore = (file read for disk) + copy to GPU + decode
The page cache is dropped for the files before reading (posix_fadvise), so
disk numbers are real reads, not RAM hits.

    python scripts/tier_latency.py --model Qwen/Qwen3-8B --contexts 2048 8192 32768
"""

import argparse
import functools
import json
import os
import platform
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

from kvlab.tiers import codecs

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen3-8B")
ap.add_argument("--contexts", type=int, nargs="+", default=[2048, 8192, 32768])
ap.add_argument("--codecs", nargs="+", default=["bf16", "int8", "kivi4", "kivi2"])
ap.add_argument("--block", type=int, default=64)
ap.add_argument("--disk-dir", default="/tmp/kvtier")
ap.add_argument("--reps", type=int, default=3)
ap.add_argument("--per-block", action="store_true", help="encode/decode block by block (slow path)")
args = ap.parse_args()

print = functools.partial(print, flush=True)  # noqa: A001  so logs show progress
dev = "cuda"
model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to(dev).eval()
Path(args.disk_dir).mkdir(parents=True, exist_ok=True)


def timed(fn, reps=args.reps):
    best = float("inf")
    out = None
    for _ in range(reps):
        torch.cuda.synchronize()
        t = time.perf_counter()
        out = fn()
        torch.cuda.synchronize()
        best = min(best, time.perf_counter() - t)
    return best, out


def blocks(cache):
    """Per layer, all full blocks batched: [n_blocks, H, block, D]. With
    --per-block, a list of single blocks instead (the slow path, kept to show
    the launch overhead)."""
    out = []
    for layer in cache.layers:
        k, v = layer.keys[0], layer.values[0]  # [H, S, D]
        H, S, D = k.shape
        n = S // args.block
        kb = k[:, : n * args.block].reshape(H, n, args.block, D).transpose(0, 1).contiguous()
        vb = v[:, : n * args.block].reshape(H, n, args.block, D).transpose(0, 1).contiguous()
        if args.per_block:
            out.append([(kb[i], vb[i]) for i in range(n)])
        else:
            out.append([(kb, vb)])
    return out


def to(p, device, pin=False):
    out = {}
    for n, x in p.items():
        if torch.is_tensor(x):
            x = x.to(device, non_blocking=True)
            if pin:
                x = x.pin_memory()
        out[n] = x
    return out


rows = []
for ctx in args.contexts:
    ids = torch.randint(100, 20000, (1, ctx), device=dev)
    with torch.no_grad():
        t_pre, out = timed(lambda: model(input_ids=ids, use_cache=True))
    cache = out.cache
    blk = blocks(cache)
    full_bytes = sum((l.keys.numel() + l.values.numel()) * 2 for l in cache.layers)
    print(f"ctx {ctx}: recompute {t_pre * 1000:.0f} ms, full KV {full_bytes / 2**20:.0f} MiB")
    rows.append({"ctx": ctx, "kind": "recompute", "ms": t_pre * 1000, "bytes": full_bytes})

    for cname in args.codecs:
        c = codecs.get(cname)
        t_enc, enc = timed(lambda: [[c.encode(k, v) for k, v in L] for L in blk])
        nbytes = sum(codecs.Codec.nbytes(p) for L in enc for p in L)

        # CPU tier
        t_out, cpu = timed(lambda: [[to(p, "cpu", pin=True) for p in L] for L in enc], reps=1)
        def restore_cpu():
            return [[c.decode(to(p, dev)) for p in L] for L in cpu]
        t_in, _ = timed(restore_cpu)

        # disk tier: one file per layer
        paths = [f"{args.disk_dir}/{cname}_{ctx}_{i}.pt" for i in range(len(cpu))]
        def save_disk():
            for path, L in zip(paths, cpu):
                torch.save(L, path)
                with open(path, "rb+") as f:
                    os.fsync(f.fileno())
        t_save_disk, _ = timed(save_disk, reps=1)

        def restore_disk():
            res = []
            for path in paths:
                fd = os.open(path, os.O_RDONLY)
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                os.close(fd)
                L = torch.load(path, weights_only=False)
                res.append([c.decode(to(p, dev)) for p in L])
            return res
        t_disk, _ = timed(restore_disk)
        for p in paths:
            os.remove(p)

        r = {
            "ctx": ctx, "codec": cname, "bytes": nbytes, "ratio": nbytes / full_bytes,
            "encode_ms": t_enc * 1000, "to_cpu_ms": t_out * 1000, "restore_cpu_ms": t_in * 1000,
            "save_disk_ms": t_save_disk * 1000, "restore_disk_ms": t_disk * 1000,
        }
        rows.append(r)
        print(
            f"  {cname:6s} {nbytes / 2**20:7.0f} MiB ({r['ratio']:.2f})  encode {r['encode_ms']:6.0f}  "
            f"restore cpu {r['restore_cpu_ms']:6.0f}  restore disk {r['restore_disk_ms']:6.0f} ms"
        )
    del cache, out, blk, enc, cpu
    torch.cuda.empty_cache()

meta = {
    "model": args.model, "gpu": torch.cuda.get_device_name(), "host": platform.node(),
    "block": args.block, "batched": not args.per_block,
}
out = Path("results") / f"tier_latency_{args.model.split('/')[-1]}_{int(time.time())}.json"
out.write_text(json.dumps({"meta": meta, "rows": rows}, indent=1))
print("wrote", out)
