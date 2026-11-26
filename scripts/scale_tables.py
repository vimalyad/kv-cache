"""Tables for docs/findings/scale.md: the bigger models next to their 7-8B
counterparts. Same conventions as scripts/tables.py (newest file per
(model, method) wins, mean [95% CI] over samples), 2k context.

    python scripts/scale_tables.py main [--dataset wikitext]
    python scripts/scale_tables.py ppl
    python scripts/scale_tables.py sig
    python scripts/scale_tables.py layers
    python scripts/scale_tables.py outliers
    python scripts/scale_tables.py ladder   # Qwen2.5 sizes, int4 collapse vs k bias size
    python scripts/scale_tables.py center   # centering split into keys / values (32B, 72B)
"""

import argparse
import glob
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from kvlab.metrics.stats import paired, row_cis  # noqa: E402

R = Path(__file__).resolve().parents[1] / "results"

BIAS = ["Qwen2.5-7B", "Qwen2.5-14B", "Qwen2.5-32B", "Qwen2.5-72B"]
LADDER = ["Qwen2.5-0.5B", "Qwen2.5-1.5B", "Qwen2.5-3B", "Qwen2-7B", "Qwen2.5-7B", "Qwen2.5-14B", "Qwen2.5-32B", "Qwen2.5-72B"]
CONTROL = ["Mistral-7B-v0.3", "Mistral-Small-24B-Base-2501", "Qwen3-8B", "Qwen3-14B"]
SHORT = {"Mistral-Small-24B-Base-2501": "Mistral-Small-24B", "Mistral-7B-v0.3": "Mistral-7B"}

METHODS = [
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
    ("StreamingLLM 25%", "streaming:budget=512,sinks=4"),
    ("SnapKV 25%", "snapkv:budget=512,window=32"),
    ("H2O 25%", "h2o:budget=512"),
]
SPEC = dict(METHODS)

COMPARISONS = [
    ("H2O vs SnapKV", "H2O 25%", "SnapKV 25%"),
    ("SnapKV vs StreamingLLM", "SnapKV 25%", "StreamingLLM 25%"),
    ("H2O vs StreamingLLM", "H2O 25%", "StreamingLLM 25%"),
    ("KIVI-2 vs H2O", "KIVI-2", "H2O 25%"),
    ("int4 centered vs int4", "int4 centered", "int4"),
    ("Hadamard int4 vs int4", "Hadamard int4", "int4"),
    ("Had+center vs center (int4)", "Hadamard int4 centered", "int4 centered"),
    ("Had+center vs Hadamard (int4)", "Hadamard int4 centered", "Hadamard int4"),
    ("Had+center int4 vs KIVI-4", "Hadamard int4 centered", "KIVI-4"),
    ("KIVI-2 vs Had+center int2", "KIVI-2", "Hadamard int2 centered"),
]


def load(dataset="pg19", spread=True, ctx=2048):
    rows = {}
    for f in sorted(glob.glob(str(R / "kl_*.json"))):
        d = json.load(open(f))
        m = d["meta"]
        if m.get("dataset") != dataset or bool(m.get("spread")) != spread or m["context"] != ctx:
            continue
        for r in d["results"]:
            rows[(m["model"].split("/")[-1], r["method"])] = r
    return rows


def g(x):
    return f"{x:.3g}"


def cell(r, metric="kl_mean"):
    if r is None:
        return "-"
    ci = row_cis(r, n_boot=4000)
    if ci is None:
        return g(r["kl_mean"])
    m, lo, hi = ci[metric]
    if metric == "top1":
        return f"{m:.3f} [{lo:.3f}, {hi:.3f}]"
    return f"{g(m)} [{g(lo)}, {g(hi)}]"


def header(models):
    print("| method | mem | " + " | ".join(SHORT.get(m, m) for m in models) + " |")
    print("|---|---|" + "---|" * len(models))


def main_table(a):
    rows = load(a.dataset)
    for models in (BIAS, CONTROL):
        models = [m for m in models if any(k[0] == m for k in rows)]
        if not models:
            continue
        header(models)
        for label, spec in METHODS:
            rs = [rows.get((m, spec)) for m in models]
            mem = next((f"{r['kv_bytes_ratio']:.2f}" for r in rs if r), "")
            if any(rs):
                print(f"| {label} | {mem} | " + " | ".join(cell(r, a.metric) for r in rs) + " |")
        print()


def ppl(a):
    """KL and PPL delta side by side for the mild methods."""
    rows = load(a.dataset)
    models = [m for m in BIAS + CONTROL if any(k[0] == m for k in rows)]
    print("| model | method | mean KL | PPL base | PPL delta | delta CI has 0 |")
    print("|---|---|---|---|---|---|")
    for m in models:
        for label in ("int8", "KIVI-4", "Hadamard int4 centered", "KIVI-2"):
            r = rows.get((m, SPEC[label]))
            if not r or "per_sample" not in r:
                continue
            ci = row_cis(r, n_boot=4000)
            d, lo, hi = ci["ppl_delta"]
            print(f"| {SHORT.get(m, m)} | {label} | {cell(r)} | {r['ppl_base']:.3f} | "
                  f"{d:+.4f} [{lo:+.4f}, {hi:+.4f}] | {'yes' if lo <= 0 <= hi else 'no'} |")


def sig(a):
    rows = load(a.dataset)
    models = [m for m in BIAS + CONTROL if any(k[0] == m for k in rows)]
    print("Ratio of mean KL A/B [95% CI] (share of samples with A < B). Bold = CI of the difference excludes 0.\n")
    print("| A vs B | " + " | ".join(SHORT.get(m, m) for m in models) + " |")
    print("|---|" + "---|" * len(models))
    for label, x, y in COMPARISONS:
        cells = []
        for m in models:
            ra, rb = rows.get((m, SPEC[x])), rows.get((m, SPEC[y]))
            if not (ra and rb and "per_sample" in ra and "per_sample" in rb):
                cells.append("-")
                continue
            p = paired(ra["per_sample"]["kl_mean"], rb["per_sample"]["kl_mean"], n_boot=4000)
            txt = f"{g(p.ratio)} [{g(p.ratio_lo)}, {g(p.ratio_hi)}]"
            cells.append((f"**{txt}**" if p.significant else txt) + f" ({p.frac_a_lt_b:.0%})")
        print(f"| {label} | " + " | ".join(cells) + " |")


def layers(a):
    sp, fc = load("pg19", True), load("pg19", False)
    print("| model | samples | layers run | all layers | skip first+last | layer 0 | layer 1 | last layer | median other | worst other | L0 / all |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for m in BIAS + CONTROL:
        for rows, tag in ((sp, "spread"), (fc, "first chunks")):
            per = sorted((int(k[1].rsplit("=", 1)[1]), r) for k, r in rows.items()
                         if k[0] == m and k[1].startswith("quant:kbits=4,vbits=16,group=32,only="))
            if len(per) >= 4:
                break
        else:
            continue
        per = [x for x in per if x[0] >= 0]
        idx = [i for i, _ in per]
        by = dict(per)
        last = max(idx)
        allk = rows.get((m, "quant:kbits=4,vbits=16,group=32"))
        skip = rows.get((m, "quant:kbits=4,vbits=16,group=32,skip=0+-1"))
        mid = sorted((i for i in idx if 0 < i < last), key=lambda i: by[i]["kl_mean"])
        med, worst = mid[len(mid) // 2], mid[-1]
        share = f"{by[0]['kl_mean'] / allk['kl_mean']:.0%}" if allk and 0 in by else "-"
        ran = "all" if len(idx) == last + 1 else ",".join(map(str, idx))
        print(f"| {SHORT.get(m, m)} | {tag} | {ran} | {cell(allk)} | {cell(skip)} | {cell(by.get(0))} | {cell(by.get(1))} | "
              f"{cell(by[last])} (L{last}) | {cell(by[med])} (L{med}) | {cell(by[worst])} (L{worst}) | {share} |")


def outliers(a):
    files = {}
    for f in sorted(glob.glob(str(R / "outliers_*.json"))):
        d = json.load(open(f))
        if "eff_err_tok4" in d["layers"][0]:
            files[d["model"].split("/")[-1]] = d
    print("| model | k bias | qk norm | L0 const | L0 eff err tok / chan / had | last const | last eff err tok | median const | median eff err tok |")
    print("|---|---|---|---|---|---|---|---|---|")
    for m in LADDER + CONTROL:
        d = files.get(m)
        if not d:
            continue
        L = d["layers"]
        med = sorted(x["eff_err_tok4"] for x in L)[len(L) // 2]
        medc = sorted(x["k_top_const"] for x in L)[len(L) // 2]
        print(f"| {SHORT.get(m, m)} | {d['k_bias']} | {d['qk_norm']} | {L[0]['k_top_const']:.0f} | "
              f"{L[0]['eff_err_tok4']:.2f} / {L[0]['eff_err_chan4']:.2f} / {L[0]['eff_err_had4']:.2f} | "
              f"{L[-1]['k_top_const']:.0f} | {L[-1]['eff_err_tok4']:.2f} | {medc:.0f} | {med:.2f} |")


CENTER_SPLIT = [
    ("K2 V2", "quant:bits=2,group=32"),
    ("K2 V2, center keys", "quant:bits=2,group=32,center=k"),
    ("K2 V2, center both", "quant:bits=2,group=32,center=1"),
    ("K2 only", "quant:kbits=2,vbits=16,group=32"),
    ("K2 only, centered", "quant:kbits=2,vbits=16,group=32,center=1"),
    ("V2 only", "quant:kbits=16,vbits=2,group=32"),
    ("V2 only, centered", "quant:kbits=16,vbits=2,group=32,center=1"),
    ("K4 V4", "quant:bits=4,group=32"),
    ("K4 V4, center keys", "quant:bits=4,group=32,center=k"),
    ("K4 V4, center both", "quant:bits=4,group=32,center=1"),
    ("V4 only, centered", "quant:kbits=16,vbits=4,group=32,center=1"),
]


def center(a):
    rows = load("pg19")
    models = ["Qwen2.5-32B", "Qwen2.5-72B"]
    header(models)
    for label, spec in CENTER_SPLIT:
        rs = [rows.get((m, spec)) for m in models]
        mem = next((f"{r['kv_bytes_ratio']:.2f}" for r in rs if r), "")
        print(f"| {label} | {mem} | " + " | ".join(cell(r) for r in rs) + " |")


def ladder(a):
    rows = load("pg19")
    kb = {}
    for f in sorted(glob.glob(str(R / "kbias_*.json"))):
        kb.update({k.split("/")[-1]: v for k, v in json.load(open(f)).items()})
    labels = ["int4", "int4 centered", "Hadamard int4", "KIVI-4"]
    print("| model | layers | max k bias L0 | max k bias last | " + " | ".join(labels) + " |")
    print("|---|---|---|---|" + "---|" * len(labels))
    for m in LADDER:
        rs = [rows.get((m, SPEC[x])) for x in labels]
        if not any(rs):
            continue
        b = kb.get(m)
        b0, bl = (f"{b[0]['absmax']:.0f}", f"{b[-1]['absmax']:.0f}") if b else ("-", "-")
        n = len(b) if b else "-"
        print(f"| {m} | {n} | {b0} | {bl} | " + " | ".join(cell(r) for r in rs) + " |")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["main", "ppl", "sig", "layers", "outliers", "ladder", "center"])
    ap.add_argument("--dataset", default="pg19")
    ap.add_argument("--metric", default="kl_mean", choices=["kl_mean", "top1", "ppl_delta"])
    a = ap.parse_args()
    {"main": main_table, "ppl": ppl, "sig": sig, "layers": layers, "outliers": outliers, "ladder": ladder, "center": center}[a.what](a)
