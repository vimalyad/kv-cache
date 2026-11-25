"""Build markdown tables from results/*.json.

    python scripts/tables.py quant      # model x method, mean KL (top1)
    python scripts/tables.py layers     # per layer key sensitivity
    python scripts/tables.py outliers   # key structure at the extreme layers
    python scripts/tables.py tiers
    python scripts/tables.py latency

For each (model, context, method) the newest file wins.
"""

import glob
import json
import sys
from pathlib import Path

R = Path(__file__).resolve().parents[1] / "results"


def load_kl():
    rows = {}
    for f in sorted(glob.glob(str(R / "kl_*.json"))):
        d = json.load(open(f))
        m = d["meta"]
        for r in d["results"]:
            rows[(m["model"].split("/")[-1], m["context"], r["method"])] = (r, m, Path(f).name)
    return rows


def short(model):
    return model.replace("-Base", "").replace("granite-3.3-8b-base", "Granite-3.3-8B").replace("OLMo-2-1124-7B", "OLMo-2-7B")


def quant(ctx=2048):
    rows = load_kl()
    methods = [
        ("int8", "quant:bits=8"),
        ("int4", "quant:bits=4,group=32"),
        ("int4 centered", "quant:bits=4,group=32,center=1"),
        ("int4 skip first/last", "quant:bits=4,group=32,skip=0+-1"),
        ("Hadamard int4", "had:bits=4,group=32"),
        ("Hadamard int4 centered", "had:bits=4,group=32,center=1"),
        ("KIVI-4", "kivi:bits=4,group=32,residual=128"),
        ("int2 centered", "quant:bits=2,group=32,center=1"),
        ("Hadamard int2 centered", "had:bits=2,group=32,center=1"),
        ("KIVI-2", "kivi:bits=2,group=32,residual=128"),
        ("K4/V2 centered", "quant:kbits=4,vbits=2,group=32,center=1"),
        ("StreamingLLM 25%", "streaming:budget=512,sinks=4"),
        ("SnapKV 25%", "snapkv:budget=512,window=32"),
        ("H2O 25%", "h2o:budget=512"),
    ]
    models = sorted({k[0] for k in rows if k[1] == ctx})
    print(f"Mean KL (top-1 agreement), {ctx} context\n")
    print("| method | mem | " + " | ".join(short(m) for m in models) + " |")
    print("|---|---|" + "---|" * len(models))
    for label, spec in methods:
        cells, mem = [], ""
        for m in models:
            hit = rows.get((m, ctx, spec))
            if hit:
                r = hit[0]
                mem = f"{r['kv_bytes_ratio']:.2f}"
                cells.append(f"{r['kl_mean']:.3g} ({r['top1_agree']:.2f})")
            else:
                cells.append("-")
        if any(c != "-" for c in cells):
            print(f"| {label} | {mem} | " + " | ".join(cells) + " |")


def layers():
    rows = load_kl()
    models = sorted({k[0] for k in rows if k[2].endswith(",only=0")})
    print("Per layer key sensitivity (per token int4 keys in one layer only, mean KL)\n")
    print("| model | all layers | skip first+last | layer 0 | last layer | median other | worst other |")
    print("|---|---|---|---|---|---|---|")
    for m in models:
        per = sorted(
            (int(k[2].rsplit("=", 1)[1]), v[0]["kl_mean"]) for k, v in rows.items() if k[0] == m and ",only=" in k[2]
        )
        if len(per) < 8 or per[0][0] < 0:
            continue  # partial spot check, not a full per layer run
        vals = [x for _, x in per]
        allk = rows.get((m, 2048, "quant:kbits=4,vbits=16,group=32"))
        skip = rows.get((m, 2048, "quant:kbits=4,vbits=16,group=32,skip=0+-1"))
        mid = sorted(vals[1:-1])
        worst = max(range(1, len(vals) - 1), key=lambda i: vals[i])
        print(
            f"| {short(m)} | {allk[0]['kl_mean'] if allk else float('nan'):.3g} | {skip[0]['kl_mean'] if skip else float('nan'):.3g} | {vals[0]:.3g} | {vals[-1]:.3g} | "
            f"{mid[len(mid) // 2]:.3g} | {vals[worst]:.3g} (L{worst}) |"
        )


def outliers():
    files = {}
    for f in sorted(glob.glob(str(R / "outliers_*.json"))):
        d = json.load(open(f))
        if "eff_err_tok4" in d["layers"][0]:
            files[d["model"].split("/")[-1]] = d
    print("Key structure. const = |mean|/std across tokens of the largest channel;")
    print("eff err = quant error on the token varying part of K (per token int4 / per channel int4 / Hadamard int4)\n")
    print("| model | k bias | qk norm | L0 const | L0 eff err tok / chan / had | last const | last eff err tok | median eff err tok |")
    print("|---|---|---|---|---|---|---|---|")
    for m, d in sorted(files.items()):
        L = d["layers"]
        med = sorted(x["eff_err_tok4"] for x in L)[len(L) // 2]
        print(
            f"| {short(m)} | {d['k_bias']} | {d['qk_norm']} | {L[0]['k_top_const']:.0f} | "
            f"{L[0]['eff_err_tok4']:.2f} / {L[0]['eff_err_chan4']:.2f} / {L[0]['eff_err_had4']:.2f} | "
            f"{L[-1]['k_top_const']:.0f} | {L[-1]['eff_err_tok4']:.2f} | {med:.2f} |"
        )


def tiers():
    rows = load_kl()
    keys = sorted(k for k in rows if k[2].startswith("tiered"))
    print("| model | chain | policy | mem | KL mean | p99 | max | top1 |")
    print("|---|---|---|---|---|---|---|---|")
    for k in keys:
        r = rows[k][0]
        spec = dict(x.split("=", 1) for x in k[2].split(":", 1)[1].split(","))
        print(
            f"| {short(k[0])} {k[1]} | {spec['chain']} | {spec.get('policy', 'recency')} | {r['kv_bytes_ratio']:.3f} | "
            f"{r['kl_mean']:.4f} | {r['kl_p99']:.3f} | {r['kl_max']:.1f} | {r['top1_agree']:.3f} |"
        )


def latency():
    for f in sorted(glob.glob(str(R / "tier_latency_*.json")))[-1:]:
        d = json.load(open(f))
        print(f"{d['meta']['model']} on {d['meta']['gpu']}\n")
        print("| ctx | codec | MiB | ratio | restore CPU ms | restore disk ms | recompute ms |")
        print("|---|---|---|---|---|---|---|")
        rec = {r["ctx"]: r["ms"] for r in d["rows"] if r.get("kind") == "recompute"}
        for r in d["rows"]:
            if r.get("kind") == "recompute":
                continue
            print(
                f"| {r['ctx']} | {r['codec']} | {r['bytes'] / 2**20:.0f} | {r['ratio']:.2f} | "
                f"{r['restore_cpu_ms']:.0f} | {r['restore_disk_ms']:.0f} | {rec[r['ctx']]:.0f} |"
            )


if __name__ == "__main__":
    {"quant": quant, "layers": layers, "outliers": outliers, "tiers": tiers, "latency": latency}[sys.argv[1]]()
