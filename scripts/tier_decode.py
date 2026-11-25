"""How expensive is each codec's decode (dequant) on the GPU?

For one layer of a given shape (default: Qwen3-8B, 8 KV heads, head_dim 128,
32k tokens) we time, with CUDA events over many reps:

- decode, eager (what the restore path uses now)
- decode under torch.compile (one fused-ish kernel per output, shows how much
  of the eager time is launch overhead and fp32 temporaries)
- encode, eager
- references: a bf16 device to device copy of the same output size (the
  memory roofline for writing the output), and pinned host to device copy of
  the codec's payload (what PCIe costs for the same layer)

Throughput is reported as GB/s of bf16 output (K and V), so codecs can be
compared directly with the copy roofline.

    python scripts/tier_decode.py --tokens 2048 8192 32768
"""

import argparse
import functools
import json
import time
from pathlib import Path

import torch

from kvlab.tiers import codecs
from kvlab.tiers.restore import as_blocks, payload_bytes, pin, summarize, to_device

ap = argparse.ArgumentParser()
ap.add_argument("--heads", type=int, default=8)
ap.add_argument("--head-dim", type=int, default=128)
ap.add_argument("--tokens", type=int, nargs="+", default=[2048, 8192, 32768])
ap.add_argument("--block", type=int, default=64)
ap.add_argument("--codecs", nargs="+", default=["bf16", "int8", "kivi4", "kivi2"])
ap.add_argument("--reps", type=int, default=50)
ap.add_argument("--outer", type=int, default=5, help="repeat the whole timing loop, for variance")
ap.add_argument("--no-compile", action="store_true")
args = ap.parse_args()

print = functools.partial(print, flush=True)  # noqa: A001
# one compiled decode per (codec, shape); the default limit of 8 recompiles
# would silently fall back to eager for the later shapes
torch._dynamo.config.cache_size_limit = 256
torch._dynamo.config.accumulated_cache_size_limit = 4096
dev = "cuda"


def cuda_ms(fn, reps=args.reps, outer=args.outer, warmup=5):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    out = []
    for _ in range(outer):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(reps):
            fn()
        b.record()
        torch.cuda.synchronize()
        out.append(a.elapsed_time(b) / reps)
    return summarize(out)


rows = []
for S in args.tokens:
    S = S // args.block * args.block
    k = torch.randn(1, args.heads, S, args.head_dim, device=dev, dtype=torch.bfloat16)
    v = torch.randn_like(k)
    out_bytes = 2 * k.numel() * 2
    dst = torch.empty_like(k)
    s_copy = cuda_ms(lambda: dst.copy_(k))
    print(f"S {S}: layer bf16 {out_bytes / 2**20:.0f} MiB, d2d copy {k.numel() * 2 / 2**20:.0f} MiB "
          f"{s_copy['median']:.3f} ms = {k.numel() * 2 * 2 / s_copy['median'] / 1e6:.0f} GB/s read+write")
    rows.append({"tokens": S, "kind": "d2d_copy_one_tensor", "ms": s_copy, "bytes": k.numel() * 2})
    for cname in args.codecs:
        c = codecs.get(cname)
        kb, vb = as_blocks(k, args.block), as_blocks(v, args.block)
        p = c.encode(kb, vb)
        nb = payload_bytes(p)
        s_enc = cuda_ms(lambda: c.encode(kb, vb))
        s_dec = cuda_ms(lambda: c.decode(p))

        def dec_contig(p):
            a, b = c.decode(p)
            return a.contiguous(), b.contiguous()

        s_dec_c = cuda_ms(lambda: dec_contig(p))
        r = {"tokens": S, "codec": cname, "kind": "codec", "payload_bytes": nb, "out_bytes": out_bytes,
             "encode_ms": s_enc, "decode_ms": s_dec, "decode_contig_ms": s_dec_c}
        if not args.no_compile and cname != "bf16":
            comp = torch.compile(dec_contig, dynamic=False)
            try:
                s_comp = cuda_ms(lambda: comp(p))
                a1, b1 = comp(p)
                a2, b2 = dec_contig(p)
                r["compiled_ms"] = s_comp
                r["compiled_max_err"] = max((a1.float() - a2.float()).abs().max().item(),
                                            (b1.float() - b2.float()).abs().max().item())
            except Exception as e:  # keep going, report it
                r["compiled_error"] = repr(e)[:300]
        # what the same payload costs over PCIe from pinned memory
        pc = pin(p)
        s_h2d = cuda_ms(lambda: to_device(pc, dev), reps=10)
        r["h2d_ms"] = s_h2d
        rows.append(r)
        gb = lambda ms: out_bytes / ms / 1e6  # noqa: E731
        line = (f"  {cname:6s} payload {nb / 2**20:6.1f} MiB  enc {s_enc['median']:.3f}  "
                f"dec {s_dec['median']:.3f} ms ({gb(s_dec['median']):.0f} GB/s out)  "
                f"dec+contig {s_dec_c['median']:.3f} ({gb(s_dec_c['median']):.0f})")
        if "compiled_ms" in r:
            line += f"  compiled {r['compiled_ms']['median']:.3f} ({gb(r['compiled_ms']['median']):.0f}, err {r['compiled_max_err']:.2g})"
        elif "compiled_error" in r:
            line += f"  compile failed: {r['compiled_error'][:80]}"
        line += f"  h2d {s_h2d['median']:.3f} ms ({nb / s_h2d['median'] / 1e6:.1f} GB/s)"
        print(line)
    del k, v, dst
    torch.cuda.empty_cache()

meta = {"gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "heads": args.heads,
        "head_dim": args.head_dim, "block": args.block, "reps": args.reps, "outer": args.outer,
        "note": "ms per call, median/min/max over `outer` loops of `reps` calls (CUDA events)"}
Path("results").mkdir(exist_ok=True)
out = Path("results") / f"tier_decode_h{args.heads}d{args.head_dim}_{int(time.time())}.json"
out.write_text(json.dumps({"meta": meta, "rows": rows}, indent=1))
print("wrote", out)
