"""Markdown tables from tier_ttft / tier_decode result files.

    python scripts/latency_tables.py results/tier_ttft_Qwen3-8B_*.json
    python scripts/latency_tables.py --decode results/tier_decode_*.json
"""

import argparse
import json
from collections import defaultdict

ap = argparse.ArgumentParser()
ap.add_argument("files", nargs="+")
ap.add_argument("--decode", action="store_true")
args = ap.parse_args()


def med(x):
    return x["median"] if isinstance(x, dict) else x


def spread(x):
    return f"{x['median']:.0f} ({x['min']:.0f}-{x['max']:.0f})"


def table(head, rows):
    print("| " + " | ".join(head) + " |")
    print("|" + "---|" * len(head))
    for r in rows:
        print("| " + " | ".join(str(c) for c in r) + " |")
    print()


if args.decode:
    for f in args.files:
        d = json.load(open(f))
        print(f"### {f}  ({d['meta']['gpu']})\n")
        out = []
        for r in d["rows"]:
            if r["kind"] != "codec":
                continue
            ob = r["out_bytes"]
            gb = lambda ms: f"{ob / ms / 1e6:.0f}"  # noqa: E731
            c = r.get("compiled_ms")
            out.append([
                r["tokens"], r["codec"], f"{r['payload_bytes'] / 2**20:.1f}",
                f"{med(r['encode_ms']):.3f}", f"{med(r['decode_ms']):.3f}", gb(med(r["decode_ms"])),
                f"{med(c):.3f}" if c else "-", gb(med(c)) if c else "-",
                f"{med(r['h2d_ms']):.3f}", f"{r['payload_bytes'] / med(r['h2d_ms']) / 1e6:.0f}",
            ])
        table(["tokens", "codec", "payload MiB", "encode ms", "decode ms", "GB/s out", "compiled ms",
               "GB/s out", "h2d ms", "h2d GB/s"], out)
    raise SystemExit

for f in args.files:
    d = json.load(open(f))
    m = d["meta"]
    rows = d["rows"]
    print(f"## {m['model']} on {m['gpu']}  ({f})\n")
    print(f"disk: `{m['disk']}`, O_DIRECT used: {m['o_direct_used']}, warmup {m['warmup']}, reps {m['reps']}\n")

    # disk read bandwidth
    out = []
    buf = defaultdict(dict)
    for r in rows:
        if r["kind"].startswith("disk_read_buffered"):
            buf[(r["ctx"], r["codec"])][r["kind"].rsplit("_", 1)[1]] = r["GBps"]
    for r in rows:
        if r["kind"] == "disk_read":
            b = buf.get((r["ctx"], r["codec"]), {})
            out.append([r["ctx"], r["codec"], f"{r['file_bytes'] / 2**20:.0f}", spread(r["ms"]),
                        f"{r['GBps']:.2f}", f"{r['GBps_seq']:.2f}",
                        f"{b['fadvise']:.2f}" if "fadvise" in b else "-", f"{b['warm']:.2f}" if "warm" in b else "-"])
    print("### Disk reads (all layers)\n")
    table(["ctx", "codec", "MiB", "O_DIRECT 4 thr ms", "GB/s", "GB/s 1 thr", "buffered after fadvise GB/s",
           "page cache warm GB/s"], out)

    # restore only
    rest = defaultdict(dict)
    for r in rows:
        if r["kind"] == "restore_only":
            rest[r["ctx"]][(r["tier"], r["codec"])] = r["ms"]
    cols = sorted({k for v in rest.values() for k in v}, key=lambda k: (k[0] != "cpu", k[1]))
    print("### Restore only (all layers to GPU bf16, no model), median ms\n")
    table(["ctx"] + [f"{t} {c}" for t, c in cols],
          [[ctx] + [f"{med(v[k]):.1f}" if k in v else "-" for k in cols] for ctx, v in sorted(rest.items())])

    # TTFT
    for T in sorted({r["suffix"] for r in rows if r["kind"] == "ttft"}):
        rec = {r["ctx"]: r["ms"] for r in rows if r["kind"] == "recompute" and r["suffix"] == T}
        tt = defaultdict(dict)
        for r in rows:
            if r["kind"] == "ttft" and r["suffix"] == T:
                tt[r["ctx"]][(r["tier"], r["codec"], r["mode"])] = r
        modes = [m for m in ("serial", "pipelined", "inline") if any(k[2] == m for v in tt.values() for k in v)]
        print(f"### Resume TTFT, {T} new token(s), median ms ({' / '.join(modes)})\n")
        cods = sorted({k[:2] for v in tt.values() for k in v}, key=lambda k: (k[0] != "cpu", k[1]))
        out = []
        for ctx in sorted(tt):
            row = [ctx, spread(rec[ctx])]
            for t, c in cods:
                vals = [tt[ctx].get((t, c, m)) for m in modes]
                row.append(" / ".join(f"{med(x['ms']):.0f}" for x in vals if x) or "-")
            out.append(row)
        table(["ctx", "recompute"] + [f"{t} {c}" for t, c in cods], out)
        # errors / sanity
        bad = [(ctx, k) for ctx, v in tt.items() for k, r in v.items()
               if r.get("pipelined_vs_serial_max_diff", 0) != r.get("pipelined_vs_serial_max_diff", 0)
               or r.get("pipelined_vs_serial_max_diff", 0) >= 1.0]
        print(f"pipelined vs serial mismatches >= 1.0 or NaN: {bad or 'none'}\n")

    # break even: from which context on is the best restore mode faster than
    # recompute (and stays faster at every longer context we measured)?
    for T in sorted({r["suffix"] for r in rows if r["kind"] == "ttft"}):
        rec = {r["ctx"]: med(r["ms"]) for r in rows if r["kind"] == "recompute" and r["suffix"] == T}
        best = defaultdict(dict)
        for r in rows:
            if r["kind"] == "ttft" and r["suffix"] == T:
                k = (r["tier"], r["codec"])
                best[k][r["ctx"]] = min(best[k].get(r["ctx"], 1e18), med(r["ms"]))
        out = []
        for k in sorted(best, key=lambda k: (k[0] != "cpu", k[1])):
            ctxs = sorted(best[k])
            be = next((c for i, c in enumerate(ctxs) if all(best[k][d] < 0.95 * rec[d] for d in ctxs[i:])), None)
            out.append([f"{k[0]} {k[1]}", be or "never", " ".join(f"{rec[c] / best[k][c]:.1f}" for c in ctxs)])
        print(f"### Break even, {T} new token(s), best of the modes: first ctx from which restore stays >5% faster\n")
        table(["tier codec", "break even ctx", "recompute / restore at " + ", ".join(str(c) for c in sorted(rec))], out)
