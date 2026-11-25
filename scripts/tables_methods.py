"""Tables for docs/findings/methods.md (low rank, PyramidKV, merging, decode
time eviction), from results/*.json. Only 64 sample kl runs are used; for
each (model, context, method) the newest file wins.

    python scripts/tables_methods.py main|lowrank|pyramid|merge|decode
"""

import glob
import json
import sys
from pathlib import Path

R = Path(__file__).resolve().parents[1] / "results"
MODELS = ["Qwen2.5-7B", "Qwen3-8B", "Mistral-7B-v0.3"]
CTXS = [2048, 8192]


def load(prefix, min_samples, cont=256):
    rows = {}
    for f in sorted(glob.glob(str(R / f"{prefix}_*.json"))):
        d = json.load(open(f))
        m = d["meta"]
        if m["samples"] < min_samples or m["dataset"] != "pg19" or m["cont"] != cont:
            continue
        for r in d["results"]:
            rows[(m["model"].split("/")[-1], m["context"], r["method"])] = (r, m)
    return rows


CONT = 256


def sub(spec, ctx):
    b25, b12 = ctx // 4, ctx // 8
    e = CONT // 2
    return spec.replace("B25", str(b25)).replace("B12", str(b12)).replace("E25", str(b25 - e)).replace("E12", str(b12 - e))


def fmt(x):
    if x == 0:
        return "0"
    if abs(x) >= 1:
        return f"{x:.2f}"
    if abs(x) >= 0.01:
        return f"{x:.3f}"
    return f"{x:.4f}"


def detail(methods, rows, models=MODELS, ctxs=CTXS, mem_key="kv_bytes_ratio", extra=None):
    """One table per (model, ctx): mem, KL mean / p99 / max, top1."""
    for model in models:
        for ctx in ctxs:
            if not any((model, ctx, sub(s, ctx)) in rows for _, s in methods):
                continue
            print(f"\n{model}, {ctx} context\n")
            head = "| method | mem | KL mean | p99 | max | top1 |"
            if extra:
                head += f" {extra[0]} |"
            print(head)
            print("|---|---|---|---|---|---|" + ("---|" if extra else ""))
            for label, spec in methods:
                hit = rows.get((model, ctx, sub(spec, ctx)))
                if not hit:
                    continue
                r = hit[0]
                line = (f"| {label} | {r[mem_key]:.3f} | {fmt(r['kl_mean'])} | {fmt(r['kl_p99'])} | "
                        f"{fmt(r['kl_max'])} | {r['top1_agree']:.3f} |")
                if extra:
                    line += f" {extra[1](r)} |"
                print(line)


BASE = [
    ("KIVI-4", "kivi:bits=4,group=32,residual=128"),
    ("int4 centered", "quant:bits=4,group=32,center=1"),
    ("KIVI-2", "kivi:bits=2,group=32,residual=128"),
]
LR = "sinks=4"
# centered PCA, joint K/V rank allocation, 4 sinks + 16 most attended tokens exact
BEST = "pc=1,sinks=4,exact=16,alloc=joint"


def main_table():
    """Mean KL (top1) per model, every family at its main operating points."""
    rows = load("kl", 64)
    methods = BASE + [
        ("low rank 50%, uniform, plain PCA", f"lowrank:kr=0.5,vr=0.5,{LR}"),
        ("low rank 50%, best recipe", f"lowrank:kr=0.5,vr=0.5,{BEST}"),
        ("low rank 50%, best recipe + 4 bit", f"lowrank:kr=0.5,vr=0.5,{BEST},bits=4"),
        ("low rank 25%, best recipe", f"lowrank:kr=0.25,vr=0.25,{BEST}"),
        ("StreamingLLM 25%", "streaming:budget=B25,sinks=4"),
        ("SnapKV 25%", "snapkv:budget=B25,window=32"),
        ("PyramidKV 25%", "pyramid:budget=B25,beta=20"),
        ("H2O 25%", "h2o:budget=B25"),
        ("H2O + merge 25%", "merge:budget=B25,mode=bias,thr=0.8"),
        ("StreamingLLM 12.5%", "streaming:budget=B12,sinks=4"),
        ("SnapKV 12.5%", "snapkv:budget=B12,window=32"),
        ("PyramidKV 12.5%", "pyramid:budget=B12,beta=20"),
        ("H2O 12.5%", "h2o:budget=B12"),
        ("H2O + merge 12.5%", "merge:budget=B12,mode=bias,thr=0.8"),
    ]
    for ctx in CTXS:
        print(f"\nMean KL (top-1 agreement), {ctx} context. mem = KV bytes / full bf16 cache (low rank includes one copy of the basis; latent only in brackets)\n")
        print("| method | mem | " + " | ".join(MODELS) + " |")
        print("|---|---|" + "---|" * len(MODELS))
        for label, spec in methods:
            s = sub(spec, ctx)
            cells, mems, nob = [], [], []
            for model in MODELS:
                hit = rows.get((model, ctx, s))
                if not hit:
                    cells.append("-")
                    continue
                r = hit[0]
                mems.append(r["kv_bytes_ratio"])
                if "kv_bytes_ratio_nobasis" in r:
                    nob.append(r["kv_bytes_ratio_nobasis"])
                cells.append(f"{fmt(r['kl_mean'])} ({r['top1_agree']:.2f})")
            rng = lambda xs: f"{min(xs):.2f}" if max(xs) - min(xs) < 0.005 else f"{min(xs):.2f}-{max(xs):.2f}"
            mem = rng(mems) if mems else ""
            if nob:
                mem += f" ({rng(nob)})"
            print(f"| {label} | {mem} | " + " | ".join(cells) + " |")


def lowrank():
    rows = load("kl", 64)
    U, C = "sinks=4", "pc=1,sinks=4"
    methods = [
        ("50%, uniform, no exact sinks", "lowrank:kr=0.5,vr=0.5"),
        ("50%, uniform", f"lowrank:kr=0.5,vr=0.5,{U}"),
        ("50%, uniform, post-RoPE", f"lowrank:kr=0.5,vr=0.5,{U},rope=post"),
        ("50%, uniform, centered PCA", f"lowrank:kr=0.5,vr=0.5,{C}"),
        ("50%, energy alloc (K, V separate)", f"lowrank:kr=0.5,vr=0.5,{U},alloc=energy"),
        ("50%, joint alloc", f"lowrank:kr=0.5,vr=0.5,{U},alloc=joint"),
        ("50%, joint alloc, centered PCA", f"lowrank:kr=0.5,vr=0.5,{C},alloc=joint"),
        ("50%, joint alloc, post-RoPE", f"lowrank:kr=0.5,vr=0.5,{U},alloc=joint,rope=post"),
        ("50%, joint alloc, per head (group=1)", f"lowrank:kr=0.5,vr=0.5,{U},alloc=joint,group=1"),
        ("K 50%, V full", f"lowrank:kr=0.5,vr=1,{U}"),
        ("K full, V 50%", f"lowrank:kr=1,vr=0.5,{U}"),
        ("K 25%, V full", f"lowrank:kr=0.25,vr=1,{U}"),
        ("K full, V 25%", f"lowrank:kr=1,vr=0.25,{U}"),
        ("25%, uniform", f"lowrank:kr=0.25,vr=0.25,{U}"),
        ("25%, joint alloc", f"lowrank:kr=0.25,vr=0.25,{U},alloc=joint"),
        ("25%, joint alloc, centered PCA", f"lowrank:kr=0.25,vr=0.25,{C},alloc=joint"),
        ("50% joint + 4 bit latent", f"lowrank:kr=0.5,vr=0.5,{U},alloc=joint,bits=4"),
        ("50% joint + 4 bit latent, Hadamard", f"lowrank:kr=0.5,vr=0.5,{U},alloc=joint,bits=4,had=1"),
        ("50% joint centered + 4 bit latent", f"lowrank:kr=0.5,vr=0.5,{C},alloc=joint,bits=4"),
        ("25% joint + 4 bit latent", f"lowrank:kr=0.25,vr=0.25,{U},alloc=joint,bits=4"),
        ("25% joint centered + 4 bit latent", f"lowrank:kr=0.25,vr=0.25,{C},alloc=joint,bits=4"),
    ] + BASE
    detail(methods, rows, extra=("mem w/o basis", lambda r: f"{r['kv_bytes_ratio_nobasis']:.3f}" if "kv_bytes_ratio_nobasis" in r else ""))


def pyramid():
    rows = load("kl", 64)
    methods = []
    for p, b in (("25%", "B25"), ("12.5%", "B12")):
        methods += [
            (f"SnapKV {p}", f"snapkv:budget={b},window=32"),
            (f"PyramidKV {p}, beta=1 (must equal SnapKV)", f"pyramid:budget={b},beta=1"),
            (f"PyramidKV {p}, beta=2", f"pyramid:budget={b},beta=2"),
            (f"PyramidKV {p}, beta=20", f"pyramid:budget={b},beta=20"),
            (f"inverted, beta=0.8 {p}", f"pyramid:budget={b},beta=0.8"),
            (f"inverted, beta=0.667 {p}", f"pyramid:budget={b},beta=0.667"),
            (f"H2O {p}", f"h2o:budget={b}"),
            (f"Pyramid + H2O select {p}, beta=2", f"pyramid:budget={b},select=h2o,beta=2"),
            (f"Pyramid + H2O select {p}, beta=20", f"pyramid:budget={b},select=h2o,beta=20"),
            (f"inverted + H2O select, beta=0.8 {p}", f"pyramid:budget={b},select=h2o,beta=0.8"),
            (f"inverted + H2O select, beta=0.667 {p}", f"pyramid:budget={b},select=h2o,beta=0.667"),
        ]
    detail(methods, rows)


def merge():
    rows = load("kl", 64)
    methods = []
    for p, b in (("25%", "B25"), ("12.5%", "B12")):
        methods += [
            (f"H2O {p} (drop)", f"h2o:budget={b}"),
            (f"merge avg, thr 0 {p}", f"merge:budget={b},mode=avg,thr=0"),
            (f"merge avg, thr 0.8 {p}", f"merge:budget={b},mode=avg,thr=0.8"),
            (f"merge bias, thr 0.8 {p}", f"merge:budget={b},mode=bias,thr=0.8"),
        ]
    detail(methods, rows, extra=("merged", lambda r: f"{r.get('merged_frac', 0):.2f}"))


def decode(cont=256):
    global CONT
    CONT = cont
    rows = load("decode", 16, cont)
    methods = []
    for p, b, e in (("25%", "B25", "E25"), ("12.5%", "B12", "E12")):
        for name, spec in (("H2O", "h2o:budget={}"), ("SnapKV", "snapkv:budget={},window=32"),
                           ("StreamingLLM", "streaming:budget={},sinks=4")):
            methods += [
                (f"{name} {p}, prefill only", spec.format(b)),
                (f"{name} {p}, prefill only, equal mean mem", spec.format(e)),
                (f"{name} {p}, decode time", spec.format(b) + ",decode=1"),
            ]
    detail(methods, rows, extra=("kept start -> peak", lambda r: f"{r['kept_start']:.0f} -> {r['kept_peak']:.0f}"))
    for (model, ctx, spec), (r, m) in sorted(rows.items()):
        if spec == "full":
            print(f"\n{model} {ctx}: step vs batched baseline KL mean {m['step_vs_batch_kl_mean']:.1e}, max {m['step_vs_batch_kl_max']:.1e}, {m['samples']} samples")


def compact(methods, rows, key="kl_mean"):
    """Mean KL, one column per (model, context)."""
    cols = [(m, c) for m in MODELS for c in CTXS]
    print("| method | " + " | ".join(f"{m.split('-')[0]} {c // 1024}k" for m, c in cols) + " |")
    print("|---|" + "---|" * len(cols))
    for label, spec in methods:
        cells = []
        for m, c in cols:
            hit = rows.get((m, c, sub(spec, c)))
            cells.append(fmt(hit[0][key]) if hit else "-")
        print(f"| {label} | " + " | ".join(cells) + " |")


def pyramid_c():
    rows = load("kl", 64)
    for p, b in (("25%", "B25"), ("12.5%", "B12")):
        print(f"\nMean KL at {p} of the context\n")
        compact([
            ("SnapKV (uniform)", f"snapkv:budget={b},window=32"),
            ("PyramidKV beta=1", f"pyramid:budget={b},beta=1"),
            ("PyramidKV beta=2", f"pyramid:budget={b},beta=2"),
            ("PyramidKV beta=20", f"pyramid:budget={b},beta=20"),
            ("inverted beta=0.8", f"pyramid:budget={b},beta=0.8"),
            ("inverted beta=0.667", f"pyramid:budget={b},beta=0.667"),
            ("H2O (uniform)", f"h2o:budget={b}"),
            ("H2O select, beta=2", f"pyramid:budget={b},select=h2o,beta=2"),
            ("H2O select, beta=20", f"pyramid:budget={b},select=h2o,beta=20"),
            ("H2O select, inverted 0.8", f"pyramid:budget={b},select=h2o,beta=0.8"),
            ("H2O select, inverted 0.667", f"pyramid:budget={b},select=h2o,beta=0.667"),
        ], rows)


def merge_c():
    rows = load("kl", 64)
    for p, b in (("25%", "B25"), ("12.5%", "B12")):
        print(f"\nMean KL at {p} of the context (max KL in the second table)\n")
        ms = [
            ("H2O, drop", f"h2o:budget={b}"),
            ("merge avg, thr 0", f"merge:budget={b},mode=avg,thr=0"),
            ("merge avg, thr 0.8", f"merge:budget={b},mode=avg,thr=0.8"),
            ("merge log(n) bias, thr 0.8", f"merge:budget={b},mode=bias,thr=0.8"),
        ]
        compact(ms, rows)
        print()
        compact([(l + " (max)", s_) for l, s_ in ms[:1] + ms[3:]], rows, "kl_max")
        print()
        compact([("fraction merged, thr 0.8", f"merge:budget={b},mode=bias,thr=0.8")], rows, "merged_frac")


def decode_c(cont=256):
    global CONT
    CONT = cont
    rows = load("decode", 16, cont)
    for p, b, e in (("25%", "B25", "E25"), ("12.5%", "B12", "E12")):
        ms = []
        for name, spec in (("H2O", "h2o:budget={}"), ("SnapKV", "snapkv:budget={},window=32"),
                           ("StreamingLLM", "streaming:budget={},sinks=4")):
            ms += [(f"{name}, prefill only, B", spec.format(b)),
                   (f"{name}, prefill only, B - {cont // 2}", spec.format(e)),
                   (f"{name}, decode time, B", spec.format(b) + ",decode=1")]
        print(f"\nMean KL, B = {p} of the context, {cont} decoded tokens\n")
        compact(ms, rows)


def lowrank_c():
    rows = load("kl", 64)
    U, C = "sinks=4", "pc=1,sinks=4"
    UE, CE = "sinks=4,exact=16", "pc=1,sinks=4,exact=16"
    groups = [
        ("Sinks and RoPE (50% K and V, uniform rank, plain PCA)", [
            ("no exact sinks", "lowrank:kr=0.5,vr=0.5"),
            ("4 exact sinks", f"lowrank:kr=0.5,vr=0.5,{U}"),
            ("4 exact sinks, post-RoPE PCA", f"lowrank:kr=0.5,vr=0.5,{U},rope=post"),
        ]),
        ("Keys vs values (plain PCA, 4 sinks)", [
            ("K 50%, V full (mem 0.75)", f"lowrank:kr=0.5,vr=1,{U}"),
            ("K full, V 50% (mem 0.75)", f"lowrank:kr=1,vr=0.5,{U}"),
            ("K 25%, V full (mem 0.63)", f"lowrank:kr=0.25,vr=1,{U}"),
            ("K full, V 25% (mem 0.63)", f"lowrank:kr=1,vr=0.25,{U}"),
        ]),
        ("Rank allocation and centering (50%, 4 sinks)", [
            ("uniform, plain", f"lowrank:kr=0.5,vr=0.5,{U}"),
            ("energy (K, V separate), plain", f"lowrank:kr=0.5,vr=0.5,{U},alloc=energy"),
            ("joint, plain", f"lowrank:kr=0.5,vr=0.5,{U},alloc=joint"),
            ("uniform, centered", f"lowrank:kr=0.5,vr=0.5,{C}"),
            ("joint, centered", f"lowrank:kr=0.5,vr=0.5,{C},alloc=joint"),
            ("joint, plain, per head (group=1)", f"lowrank:kr=0.5,vr=0.5,{U},alloc=joint,group=1"),
            ("joint, plain, post-RoPE", f"lowrank:kr=0.5,vr=0.5,{U},alloc=joint,rope=post"),
        ]),
        ("Plus the 16 most attended tokens exact", [
            ("uniform, plain", f"lowrank:kr=0.5,vr=0.5,{UE}"),
            ("uniform, centered", f"lowrank:kr=0.5,vr=0.5,{CE}"),
            ("joint, plain", f"lowrank:kr=0.5,vr=0.5,{UE},alloc=joint"),
            ("joint, centered", f"lowrank:kr=0.5,vr=0.5,{CE},alloc=joint"),
        ]),
        ("4 bit latents (50% rank, joint)", [
            ("plain, no rotation", f"lowrank:kr=0.5,vr=0.5,{U},alloc=joint,bits=4"),
            ("plain, Hadamard", f"lowrank:kr=0.5,vr=0.5,{U},alloc=joint,bits=4,had=1"),
            ("centered", f"lowrank:kr=0.5,vr=0.5,{C},alloc=joint,bits=4"),
            ("plain, Hadamard, 16 exact", f"lowrank:kr=0.5,vr=0.5,{UE},alloc=joint,bits=4,had=1"),
            ("centered, 16 exact", f"lowrank:kr=0.5,vr=0.5,{CE},alloc=joint,bits=4"),
        ]),
        ("25% rank", [
            ("uniform, plain", f"lowrank:kr=0.25,vr=0.25,{U}"),
            ("joint, plain", f"lowrank:kr=0.25,vr=0.25,{U},alloc=joint"),
            ("joint, centered", f"lowrank:kr=0.25,vr=0.25,{C},alloc=joint"),
            ("uniform, plain, 16 exact", f"lowrank:kr=0.25,vr=0.25,{UE}"),
            ("joint, centered, 16 exact", f"lowrank:kr=0.25,vr=0.25,{CE},alloc=joint"),
            ("joint, centered + 4 bit", f"lowrank:kr=0.25,vr=0.25,{C},alloc=joint,bits=4"),
        ]),
    ]
    for title, ms in groups:
        print(f"\n{title}\n")
        compact(ms, rows)


def tails():
    rows = load("kl", 64)
    ms = [
        ("KIVI-4", "kivi:bits=4,group=32,residual=128"),
        ("KIVI-2", "kivi:bits=2,group=32,residual=128"),
        ("low rank 50%, best recipe", f"lowrank:kr=0.5,vr=0.5,{BEST}"),
        ("low rank 50%, best recipe + 4 bit", f"lowrank:kr=0.5,vr=0.5,{BEST},bits=4"),
        ("H2O 25%", "h2o:budget=B25"),
        ("H2O + merge 25%", "merge:budget=B25,mode=bias,thr=0.8"),
        ("SnapKV 25%", "snapkv:budget=B25,window=32"),
    ]
    for key in ("kl_p99", "kl_max"):
        print(f"\n{key}\n")
        compact(ms, rows, key)


if __name__ == "__main__":
    if sys.argv[1] in ("pyramid_c", "merge_c", "decode_c", "lowrank_c", "tails"):
        globals()[sys.argv[1]]()
    elif sys.argv[1] == "decode_long_c":
        decode_c(1024)
    elif sys.argv[1] == "decode_long":
        decode(1024)
    else:
        {"main": main_table, "lowrank": lowrank, "pyramid": pyramid, "merge": merge, "decode": decode}[sys.argv[1]]()
