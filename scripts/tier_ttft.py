"""Time to first token when resuming a cached session, per tier and codec.

Second version of tier_latency.py, done more carefully:

- Disk files are one raw binary file per layer (kvlab.tiers.fileio), written
  and fsynced in a separate phase, then read with O_DIRECT into pinned,
  aligned buffers. Every read reports the bytes per second it got, so the
  disk numbers can be checked against the raw disk bandwidth
  (scripts/disk_bench.sh).
- Restores are measured both serial (all layers, then the model) and
  pipelined (layer i waits only for its own K/V; copies and decode on a side
  stream, disk reads in a thread pool).
- What is timed is the real thing a user waits for: "resume a session of
  ctx tokens and get the logits for `suffix` new tokens". Recompute is a
  prefill of ctx + suffix tokens from scratch. Both use logits_to_keep=1.
- Every number is a median over --reps runs after --warmup runs, with min,
  max and std kept in the json.

    python scripts/tier_ttft.py --model Qwen/Qwen3-8B --contexts 2048 8192 32768
"""

import argparse
import functools
import json
import os
import platform
import subprocess
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

from kvlab.tiers import codecs, fileio
from kvlab.tiers.restore import (
    DiskSource, PinnedSource, Restorer, bench, encode_layer, forward_suffix, payload_bytes, pin,
    restore_only, resume,
)

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen3-8B")
ap.add_argument("--contexts", type=int, nargs="+", default=[2048, 8192, 32768])
ap.add_argument("--codecs", nargs="+", default=["bf16", "int8", "kivi4", "kivi2"])
ap.add_argument("--tiers", nargs="+", default=["cpu", "disk"])
ap.add_argument("--suffix", type=int, nargs="+", default=[1])
ap.add_argument("--block", type=int, default=64)
ap.add_argument("--disk-dir", default="/home/daytona/kvtier")
ap.add_argument("--workers", type=int, default=4, help="reader threads for disk")
ap.add_argument("--warmup", type=int, default=2)
ap.add_argument("--reps", type=int, default=5)
ap.add_argument("--buffered-check", action="store_true",
                help="also time buffered reads after fadvise(DONTNEED) and report page cache residency")
ap.add_argument("--compile-decode", action="store_true",
                help="also run every lossy codec with a torch.compile'd decode (labelled <codec>+c)")
ap.add_argument("--modes", nargs="+", default=["serial", "pipelined"],
                help="serial, pipelined (producer thread), inline (pipelined without a thread, cpu tier only)")
ap.add_argument("--tag", default="")
args = ap.parse_args()

print = functools.partial(print, flush=True)  # noqa: A001
# one compiled decode per (codec, shape); the default limit of 8 recompiles
# would silently fall back to eager for the later shapes
torch._dynamo.config.cache_size_limit = 256
torch._dynamo.config.accumulated_cache_size_limit = 4096
dev = "cuda"
torch.manual_seed(0)
model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to(dev).eval()
cfg = model.config.get_text_config(decoder=True)
L = cfg.num_hidden_layers
H = cfg.num_key_value_heads
D = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
Path(args.disk_dir).mkdir(parents=True, exist_ok=True)
W, R = args.warmup, args.reps


def gbps(nbytes, ms):
    return nbytes / (ms / 1000) / 1e9


def fmt(s):
    return f"{s['median']:8.1f} [{s['min']:.1f}-{s['max']:.1f}]"


rows = []
direct_seen = set()
for ctx in args.contexts:
    ctx = ctx // args.block * args.block
    n_suffix = max(args.suffix)
    ids = torch.randint(100, 20000, (1, ctx + n_suffix), device=dev)
    full_bytes = 2 * L * H * ctx * D * 2

    # recompute: prefill ctx + suffix from scratch
    for T in args.suffix:
        def recompute():
            with torch.no_grad():
                return model(input_ids=ids[:, : ctx + T], use_cache=True, logits_to_keep=1).logits[0, -1].float()
        s = bench(recompute, W, R)
        rows.append({"ctx": ctx, "suffix": T, "kind": "recompute", "ms": s, "kv_bytes": full_bytes})
        print(f"ctx {ctx} T {T}: recompute {fmt(s)} ms  (KV {full_bytes / 2**20:.0f} MiB)")

    # the cache to be saved, plus reference logits on the untouched cache
    with torch.no_grad():
        out = model(input_ids=ids[:, :ctx], use_cache=True, logits_to_keep=1)
    cache = out.cache
    ref = {}
    for T in args.suffix:
        import copy

        c2 = copy.deepcopy(cache)
        ref[T] = forward_suffix(model, c2, ids[:, ctx : ctx + T], ctx).float()
        del c2

    # save phase: encode on GPU, copy to pinned CPU, write + fsync files
    store = {}
    for cname in args.codecs:
        c = codecs.get(cname)
        torch.cuda.synchronize()
        t = time.perf_counter()
        enc = [encode_layer(c, l.keys, l.values, args.block) for l in cache.layers]
        torch.cuda.synchronize()
        t_enc = (time.perf_counter() - t) * 1000
        t = time.perf_counter()
        cpu = [pin(p) for p in enc]
        t_d2h = (time.perf_counter() - t) * 1000
        del enc
        nbytes = sum(payload_bytes(p) for p in cpu)
        paths = []
        t = time.perf_counter()
        disk_bytes = 0
        if "disk" in args.tiers:
            for i, p in enumerate(cpu):
                path = f"{args.disk_dir}/{cname}_{ctx}_{i}.kv"
                disk_bytes += fileio.write_layer(path, p, cname, fsync=True)
                paths.append(path)
        t_write = (time.perf_counter() - t) * 1000
        store[cname] = (c, cpu, paths, None)
        if args.compile_decode and c.lossy:
            store[cname + "+c"] = (c, cpu, paths, torch.compile(c.decode, dynamic=False))
        rows.append({
            "ctx": ctx, "codec": cname, "kind": "save", "bytes": nbytes, "disk_bytes": disk_bytes,
            "ratio": nbytes / full_bytes, "encode_ms": t_enc, "to_pinned_ms": t_d2h, "write_fsync_ms": t_write,
            "write_GBps": gbps(disk_bytes, t_write) if disk_bytes else None,
        })
        print(f"  save {cname:6s} {nbytes / 2**20:7.0f} MiB ({nbytes / full_bytes:.2f})  encode {t_enc:6.1f}  "
              f"to pinned {t_d2h:6.0f}  write+fsync {t_write:6.0f} ms")
    del cache, out
    torch.cuda.empty_cache()
    os.sync()
    for _, _, paths, _ in store.values():
        for p in paths:
            fileio.drop_cache(p)
    time.sleep(5)  # let any write back settle before timing reads

    restorer = Restorer(codecs.get("bf16"), L, H, ctx, D, dev)
    for cname, (c, cpu, paths, dec_fn) in store.items():
        restorer.set_codec(c, dec_fn)
        variant = dec_fn is not None
        nbytes = sum(payload_bytes(p) for p in cpu)
        srcs = {}
        if "cpu" in args.tiers:
            srcs["cpu"] = PinnedSource(cpu)
        if "disk" in args.tiers:
            disk = DiskSource(paths, workers=args.workers, direct=True)
            srcs["disk"] = disk
        if "disk" in args.tiers and not variant:  # raw reads: same files as the plain codec
            file_bytes = sum(disk.sizes)
            resid = [fileio.resident_fraction(p) for p in paths]
            resid = None if any(r is None for r in resid) else sum(resid) / len(resid)
            # raw reads only, parallel and sequential
            s_par = bench(disk.read_all, W, R)
            seq = DiskSource(paths, workers=1, direct=True, bufs=disk.bufs)
            s_seq = bench(seq.read_all, W, R)
            seq.close()
            direct_seen.add(disk.used_direct)
            rows.append({
                "ctx": ctx, "codec": cname, "kind": "disk_read", "file_bytes": file_bytes,
                "direct": disk.used_direct, "resident_before": resid, "workers": args.workers,
                "ms": s_par, "GBps": gbps(file_bytes, s_par["median"]),
                "ms_seq": s_seq, "GBps_seq": gbps(file_bytes, s_seq["median"]),
            })
            print(f"  read {cname:6s} {file_bytes / 2**20:7.0f} MiB  direct={disk.used_direct} resident={resid}  "
                  f"{args.workers} threads {fmt(s_par)} ms = {gbps(file_bytes, s_par['median']):.2f} GB/s,  "
                  f"1 thread {s_seq['median']:.1f} ms = {gbps(file_bytes, s_seq['median']):.2f} GB/s")
        for tier, src in srcs.items():
            s_rest = bench(lambda: restore_only(restorer, src), W, R)
            rows.append({"ctx": ctx, "codec": cname, "tier": tier, "kind": "restore_only", "bytes": nbytes,
                         "ms": s_rest, "GBps": gbps(nbytes, s_rest["median"])})
            line = f"  {tier:4s} {cname:6s} restore only {fmt(s_rest)}"
            for T in args.suffix:
                suf = ids[:, ctx : ctx + T]
                res = {}
                for mode in [m for m in args.modes if not (m == "inline" and tier != "cpu")]:
                    logits = {}

                    def go():
                        logits["x"] = resume(model, restorer, src, suf, ctx, pipelined=(mode != "serial"),
                                             inline=(mode == "inline"))
                        logits["tok"] = int(logits["x"].argmax())

                    # dst is NaN before every run, so reading K/V too early cannot go unnoticed
                    s = bench(go, W, R, before=restorer.poison)
                    err = (logits["x"] - ref[T]).abs().max().item()
                    res[mode] = (s, logits["x"])
                    rows.append({
                        "ctx": ctx, "suffix": T, "codec": cname, "tier": tier, "kind": "ttft", "mode": mode,
                        "ms": s, "bytes": nbytes, "max_abs_logit_err": err,
                        "top1_match": int(logits["x"].argmax()) == int(ref[T].argmax()),
                    })
                    line += f" | T{T} {mode} {s['median']:7.1f} (err {err:.3g})"
                # not always bit equal: the forward itself is not bit repeatable
                # for some caches (scripts/check_pipeline.py), so keep the diff
                for mode in res:
                    if mode == "serial" or "serial" not in res:
                        continue
                    d = (res["serial"][1] - res[mode][1]).abs().max().item()
                    next(r for r in reversed(rows) if r.get("mode") == mode)["pipelined_vs_serial_max_diff"] = d
                    if not (d < 1.0):  # NaN or a real difference
                        line += f" {mode.upper()} MISMATCH {d}"
            print(line)
        if args.buffered_check and paths and not variant:
            # the old way: buffered read after fadvise(DONTNEED), and warm
            bufs = srcs["disk"].bufs
            for label in ("fadvise", "warm"):
                resid_before = []

                def before():
                    if label == "fadvise":
                        for p in paths:
                            fileio.drop_cache(p)
                    r = [fileio.resident_fraction(p) for p in paths]
                    resid_before.append(None if any(x is None for x in r) else sum(r) / len(r))

                def rd():
                    for p, b in zip(paths, bufs):
                        fileio.read_into(p, b, direct=False)

                s = bench(rd, W, R, before=before)
                rows.append({"ctx": ctx, "codec": cname, "kind": f"disk_read_buffered_{label}", "ms": s,
                             "GBps": gbps(sum(srcs["disk"].sizes), s["median"]), "resident_before": resid_before})
                print(f"  buffered {label:7s} {cname:6s} {fmt(s)} ms = {gbps(sum(srcs['disk'].sizes), s['median']):.2f} GB/s"
                      f"  resident before {[round(x, 3) if x is not None else None for x in resid_before]}")
        for src in srcs.values():
            src.close()
    for _, _, paths, dec_fn in store.values():
        for p in paths if dec_fn is None else []:
            os.remove(p)
    del restorer, store
    torch.cuda.empty_cache()


def sh(cmd):
    try:
        return subprocess.check_output(cmd, shell=True, text=True, stderr=subprocess.STDOUT).strip()
    except Exception as e:
        return str(e)


commit = Path("COMMIT").read_text().strip() if Path("COMMIT").exists() else sh("git rev-parse --short HEAD")
meta = {
    "model": args.model, "layers": L, "kv_heads": H, "head_dim": D, "gpu": torch.cuda.get_device_name(),
    "host": platform.node(), "torch": torch.__version__, "commit": commit, "block": args.block,
    "warmup": W, "reps": R, "workers": args.workers, "disk_dir": args.disk_dir,
    "disk": sh(f"df -hT {args.disk_dir} | tail -1"), "o_direct_used": sorted(str(x) for x in direct_seen),
    "note": "ms fields are dicts: median/min/max/mean/std/all over reps after warmup",
}
name = f"tier_ttft_{args.model.split('/')[-1]}{('_' + args.tag) if args.tag else ''}_{int(time.time())}.json"
out = Path("results") / name
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps({"meta": meta, "args": vars(args), "rows": rows}, indent=1))
print("wrote", out)
