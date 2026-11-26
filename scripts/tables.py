"""Build markdown tables from results/*.json.

    python scripts/tables.py quant      # model x method, mean KL (top1)
    python scripts/tables.py layers     # per layer key sensitivity
    python scripts/tables.py outliers   # key structure at the extreme layers
    python scripts/tables.py tiers      # tier chains, with paired tests (8k)
    python scripts/tables.py auto       # center=auto vs plain / centered
    python scripts/tables.py latency
    python scripts/tables.py sig        # paired comparisons with bootstrap CIs

Options: --dataset pg19|wikitext|code, --spread (samples spread over the
whole dataset), --books (PG-19 only: resample whole books, not samples).

For each (model, context, method) the newest file wins. Rows that have per
sample data are printed as "mean [lo, hi]" (95% bootstrap CI over samples).
"""

import argparse
import glob
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from kvlab.metrics.stats import paired, row_cis  # noqa: E402

R = Path(__file__).resolve().parents[1] / "results"
OPT = argparse.Namespace(dataset="pg19", spread=False, books=False, cthr=None, ctx=None)


def load_kl():
    rows = {}
    for f in sorted(glob.glob(str(R / "kl_*.json"))):
        d = json.load(open(f))
        m = d["meta"]
        if m.get("dataset", "pg19") != OPT.dataset or bool(m.get("spread", False)) != OPT.spread:
            continue
        for r in d["results"]:
            rows[(m["model"].split("/")[-1], m["context"], r["method"])] = (r, m, Path(f).name)
    return rows


def clusters(model, row):
    """Book of each sample, for --books (None means plain sample bootstrap)."""
    if not OPT.books or "per_sample" not in row:
        return None
    # the book map depends on the chunk length (context + 256 + 1), so 8k
    # runs need their own file (scripts/sample_docs.py --length 8449)
    ctx = OPT.ctx or 2048
    f = R / ("sample_docs_pg19.json" if ctx == 2048 else f"sample_docs_pg19_c{ctx}.json")
    docs = json.load(open(f)).get(model) if f.exists() else None
    if not docs or docs.get("length", ctx + 257) != ctx + 257:
        return None
    ids = docs["spread" if OPT.spread else "default"]
    n = len(row["per_sample"]["kl_mean"])
    return ids if len(ids) == n else None


def g(x):
    return f"{x:.3g}"


def cell(model, row, metric="kl_mean"):
    """'mean [lo, hi]' when the row has per sample data, else the point value."""
    ci = row_cis(row, clusters=clusters(model, row), n_boot=4000)
    if ci is None:
        v = {"kl_mean": row["kl_mean"], "top1": row["top1_agree"], "ppl_delta": row["ppl_test"] - row["ppl_base"]}[metric]
        return g(v)
    m, lo, hi = ci[metric]
    if metric == "top1":
        return f"{m:.3f} [{lo:.3f}, {hi:.3f}]"
    return f"{g(m)} [{g(lo)}, {g(hi)}]"


def short(model):
    return model.replace("-Base", "").replace("granite-3.3-8b-base", "Granite-3.3-8B").replace("OLMo-2-1124-7B", "OLMo-2-7B")


QUANT_METHODS = [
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
    ("K8/V2", "quant:kbits=8,vbits=2,group=32"),
    ("StreamingLLM 25%", "streaming:budget=512,sinks=4"),
    ("SnapKV 25%", "snapkv:budget=512,window=32"),
    ("H2O 25%", "h2o:budget=512"),
    # 8k context: the same 25% / 12.5% budgets
    ("StreamingLLM 25% (8k)", "streaming:budget=2048,sinks=4"),
    ("SnapKV 25% (8k)", "snapkv:budget=2048,window=32"),
    ("H2O 25% (8k)", "h2o:budget=2048"),
    ("StreamingLLM 12.5% (8k)", "streaming:budget=1024,sinks=4"),
    ("SnapKV 12.5% (8k)", "snapkv:budget=1024,window=32"),
    ("H2O 12.5% (8k)", "h2o:budget=1024"),
]
SPEC = dict(QUANT_METHODS)


def quant(ctx=2048, metric="kl_mean"):
    rows = load_kl()
    methods = QUANT_METHODS
    models = sorted({k[0] for k in rows if k[1] == ctx})
    with_ci = any("per_sample" in rows[k][0] for k in rows if k[1] == ctx)
    if with_ci:
        what = {"kl_mean": "Mean KL", "top1": "Top-1 agreement", "ppl_delta": "PPL delta"}[metric]
        print(f"{what} [95% CI], {ctx} context, {OPT.dataset}{' spread' if OPT.spread else ''}{', CI over books' if OPT.books else ''}\n")
    else:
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
                if with_ci:
                    cells.append(cell(m, r, metric))
                else:
                    cells.append(f"{r['kl_mean']:.3g} ({r['top1_agree']:.2f})")
            else:
                cells.append("-")
        if any(c != "-" for c in cells):
            print(f"| {label} | {mem} | " + " | ".join(cells) + " |")


def layers():
    rows = load_kl()
    models = sorted({k[0] for k in rows if k[2].endswith(",only=0")})
    print("Per layer key sensitivity (per token int4 keys in one layer only, mean KL)\n")
    print("| model | n | all layers | skip first+last | layer 0 | last layer | median other | worst other | L0 / worst other |")
    print("|---|---|---|---|---|---|---|---|---|")
    for m in models:
        per = sorted((int(k[2].rsplit("=", 1)[1]), v[0]) for k, v in rows.items() if k[0] == m and ",only=" in k[2])
        per = [x for x in per if x[0] >= 0]  # only=-1 spot checks duplicate the last layer
        if len(per) < 8:
            continue  # partial spot check, not a full per layer run
        rs = [r for _, r in per]
        vals = [r["kl_mean"] for r in rs]
        allk = rows.get((m, 2048, "quant:kbits=4,vbits=16,group=32"))
        skip = rows.get((m, 2048, "quant:kbits=4,vbits=16,group=32,skip=0+-1"))
        mid = sorted(range(1, len(vals) - 1), key=lambda i: vals[i])
        med = mid[len(mid) // 2]
        worst = mid[-1]
        n = len(rs[0]["per_sample"]["kl_mean"]) if "per_sample" in rs[0] else rs[0].get("n_tokens", 0) // 256
        c = lambda r: cell(m, r) if r else "-"  # noqa: E731
        vs = "-"
        if "per_sample" in rs[0]:
            p = paired(rs[0]["per_sample"]["kl_mean"], rs[worst]["per_sample"]["kl_mean"], clusters=clusters(m, rs[0]), n_boot=4000)
            vs = f"{g(p.ratio)} [{g(p.ratio_lo)}, {g(p.ratio_hi)}]{'' if p.significant else ' ns'}"
        print(
            f"| {short(m)} | {n} | {c(allk and allk[0])} | {c(skip and skip[0])} | {c(rs[0])} | {c(rs[-1])} | "
            f"{c(rs[med])} (L{med}) | {c(rs[worst])} (L{worst}) | {vs} |"
        )


# (label, A, B): is A better (lower KL) than B?
COMPARISONS = [
    ("H2O vs SnapKV", "H2O 25%", "SnapKV 25%"),
    ("SnapKV vs StreamingLLM", "SnapKV 25%", "StreamingLLM 25%"),
    ("H2O vs StreamingLLM", "H2O 25%", "StreamingLLM 25%"),
    ("KIVI-2 vs H2O", "KIVI-2", "H2O 25%"),
    ("int4 centered vs int4", "int4 centered", "int4"),
    ("Hadamard int4 vs int4", "Hadamard int4", "int4"),
    ("Had+center vs center (int4)", "Hadamard int4 centered", "int4 centered"),
    ("Had+center vs Hadamard (int4)", "Hadamard int4 centered", "Hadamard int4"),
    ("Had+center vs skip first/last", "Hadamard int4 centered", "int4 skip first/last"),
    ("Had+center int4 vs KIVI-4", "Hadamard int4 centered", "KIVI-4"),
    ("Had+center vs center (int2)", "Hadamard int2 centered", "int2 centered"),
    ("KIVI-2 vs Had+center int2", "KIVI-2", "Hadamard int2 centered"),
    ("KIVI-2 vs K4/V2 centered", "KIVI-2", "K4/V2 centered"),
    ("H2O vs SnapKV 25% (8k)", "H2O 25% (8k)", "SnapKV 25% (8k)"),
    ("SnapKV vs StreamingLLM 25% (8k)", "SnapKV 25% (8k)", "StreamingLLM 25% (8k)"),
    ("KIVI-2 vs H2O 25% (8k)", "KIVI-2", "H2O 25% (8k)"),
    ("H2O vs SnapKV 12.5% (8k)", "H2O 12.5% (8k)", "SnapKV 12.5% (8k)"),
    ("SnapKV vs StreamingLLM 12.5% (8k)", "SnapKV 12.5% (8k)", "StreamingLLM 12.5% (8k)"),
]


def sig(ctx=2048, metric="kl_mean"):
    """Paired bootstrap per model: ratio of means A/B [95% CI]. Bold when the
    CI of the difference excludes 0. In brackets after: share of samples
    where A has the lower value."""
    rows = load_kl()
    models = sorted({k[0] for k in rows if k[1] == ctx})
    print(f"Paired comparisons, {metric}, ratio A/B [95% CI] (share of samples with A < B), "
          f"{OPT.dataset}{' spread' if OPT.spread else ''}{', CI over books' if OPT.books else ''}. Bold = significant.\n")
    print("| A vs B | " + " | ".join(short(m) for m in models) + " | A better / ns / B better |")
    print("|---|" + "---|" * len(models) + "---|")
    for label, a, b in COMPARISONS:
        cells, tally = [], {"A": 0, "ns": 0, "B": 0}
        for m in models:
            ra, rb = rows.get((m, ctx, SPEC[a])), rows.get((m, ctx, SPEC[b]))
            if not (ra and rb and "per_sample" in ra[0] and "per_sample" in rb[0]):
                cells.append("-")
                continue
            xa, xb = ra[0]["per_sample"][metric], rb[0]["per_sample"][metric]
            if len(xa) != len(xb):
                cells.append("-")
                continue
            p = paired(xa, xb, clusters=clusters(m, ra[0]), n_boot=4000)
            v = p.verdict(lower_is_better=metric != "top1")
            tally[v] += 1
            txt = f"{g(p.ratio)} [{g(p.ratio_lo)}, {g(p.ratio_hi)}]"
            cells.append((f"**{txt}**" if v != "ns" else txt) + f" ({p.frac_a_lt_b:.0%})")
        if any(c != "-" for c in cells):
            print(f"| {label} | " + " | ".join(cells) + f" | {tally['A']} / {tally['ns']} / {tally['B']} |")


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


TIER_CHAINS = [
    "cuda:bf16:0.1>cpu:kivi4:0.4>disk:kivi2",
    "cuda:bf16:0.25>cpu:kivi2",
    "cuda:bf16:0.1>cpu:kivi4:0.4>disk:drop",
    "cuda:bf16:0.25>disk:drop",
]
TIER_UNIFORM = "tiered:chain=cpu:kivi4,block=64"


def _tier_spec(chain, policy):
    return f"tiered:chain={chain},policy={policy},block=64"


def _pair_cell(m, ra, rb, metric="kl_mean"):
    """ratio A/B [CI], bold when significant, or '-'."""
    if not (ra and rb and "per_sample" in ra and "per_sample" in rb):
        return "-", None
    xa, xb = ra["per_sample"][metric], rb["per_sample"][metric]
    if len(xa) != len(xb):
        return "-", None
    p = paired(xa, xb, clusters=clusters(m, ra), n_boot=4000)
    v = p.verdict(lower_is_better=metric != "top1")
    txt = f"{g(p.ratio)} [{g(p.ratio_lo)}, {g(p.ratio_hi)}]"
    return (f"**{txt}**" if v != "ns" else txt) + f" ({p.frac_a_lt_b:.0%})", v


def tiers(ctx=8192, metric="kl_mean"):
    rows = load_kl()
    keys = sorted(k for k in rows if k[2].startswith("tiered") and k[1] == ctx)
    models = sorted({k[0] for k in keys})
    with_ci = any("per_sample" in rows[k][0] for k in keys)
    if not with_ci:
        # old files: point values only
        print("| model | chain | policy | mem | KL mean | p99 | max | top1 |")
        print("|---|---|---|---|---|---|---|---|")
        for k in keys:
            r = rows[k][0]
            spec = dict(x.split("=", 1) for x in k[2].split(":", 1)[1].split(","))
            print(
                f"| {short(k[0])} {k[1]} | {spec['chain']} | {spec.get('policy', 'recency')} | {r['kv_bytes_ratio']:.3f} | "
                f"{r['kl_mean']:.4f} | {r['kl_p99']:.3f} | {r['kl_max']:.1f} | {r['top1_agree']:.3f} |"
            )
        return
    get = lambda m, spec: (rows.get((m, ctx, spec)) or (None,))[0]  # noqa: E731
    print(f"Tier chains, {metric} [95% CI], {ctx} context, {OPT.dataset}{' spread' if OPT.spread else ''}"
          f"{', CI over books' if OPT.books else ''}\n")
    print("| chain | mem | policy | " + " | ".join(short(m) for m in models) + " |")
    print("|---|---|---|" + "---|" * len(models))
    lines = [("all kivi4", TIER_UNIFORM, "-"), ("bf16 10% > kivi2", _tier_spec("cuda:bf16:0.1>cpu:kivi2", "recency"), "recency")]
    lines += [(c, _tier_spec(c, p), p) for c in TIER_CHAINS for p in ("recency", "score", "score_norm")]
    for label, spec, pol in lines:
        rs = [get(m, spec) for m in models]
        if not any(rs):
            continue
        mem = next(f"{r['kv_bytes_ratio']:.3f}" for r in rs if r)
        print(f"| {label} | {mem} | {pol} | " + " | ".join(cell(m, r, metric) if r else "-" for m, r in zip(models, rs)) + " |")

    print(f"\nPaired, ratio of mean {metric} A/B [95% CI] (share of samples with A < B). Bold = significant.\n")
    print("| A vs B | " + " | ".join(short(m) for m in models) + " |")
    print("|---|" + "---|" * len(models))
    comps = []
    for c in TIER_CHAINS:
        comps.append((f"{c}: score_norm vs recency", _tier_spec(c, "score_norm"), _tier_spec(c, "recency")))
        comps.append((f"{c}: score vs recency", _tier_spec(c, "score"), _tier_spec(c, "recency")))
    for c in TIER_CHAINS + ["cuda:bf16:0.1>cpu:kivi2"]:
        for p in ("recency", "score_norm"):
            if c == "cuda:bf16:0.1>cpu:kivi2" and p != "recency":
                continue
            comps.append((f"{c} ({p}) vs all kivi4", _tier_spec(c, p), TIER_UNIFORM))
    for label, a, b in comps:
        cells = [_pair_cell(m, get(m, a), get(m, b), metric)[0] for m in models]
        if any(c != "-" for c in cells):
            print(f"| {label} | " + " | ".join(cells) + " |")


# center=auto: (label, plain, centered, auto)
AUTO_GROUPS = [
    ("int4", "quant:bits=4,group=32", "quant:bits=4,group=32,center=1", "quant:bits=4,group=32,center=auto"),
    ("Hadamard int4", "had:bits=4,group=32", "had:bits=4,group=32,center=1", "had:bits=4,group=32,center=auto"),
    ("int2", "quant:bits=2,group=32", "quant:bits=2,group=32,center=1", "quant:bits=2,group=32,center=auto"),
    ("Hadamard int2", "had:bits=2,group=32", "had:bits=2,group=32,center=1", "had:bits=2,group=32,center=auto"),
]
AUTO_EXTRA = [
    ("int4 center=k (keys only)", "quant:bits=4,group=32,center=k"),
    ("int4 auto cthr=200", "quant:bits=4,group=32,center=auto,cthr=200"),
    ("Hadamard int4 auto cthr=200", "had:bits=4,group=32,center=auto,cthr=200"),
    ("int4 auto per layer", "quant:bits=4,group=32,center=auto,cgran=layer"),
    ("Hadamard int4 auto per layer", "had:bits=4,group=32,center=auto,cgran=layer"),
]
# threshold follow up (scripts/sweep_autocenter_thr.sh, PG-19 only)
for _q, _n in (("quant:bits=4", "int4"), ("had:bits=4", "Hadamard int4"), ("quant:bits=2", "int2"), ("had:bits=2", "Hadamard int2")):
    if _n != "int4":
        AUTO_EXTRA.append((f"{_n} center=k (keys only)", f"{_q},group=32,center=k"))
    AUTO_EXTRA += [(f"{_n} auto cthr=20", f"{_q},group=32,center=auto,cthr=20"), (f"{_n} auto cthr=10", f"{_q},group=32,center=auto,cthr=10")]


def auto(ctx=2048, metric="kl_mean"):
    """center=auto against plain and always-centered, per model. --cthr N
    compares center=auto,cthr=N instead of the default threshold."""
    rows = load_kl()
    groups = AUTO_GROUPS
    if OPT.cthr:
        groups = [(lab, p, c, f"{a},cthr={OPT.cthr}") for lab, p, c, a in AUTO_GROUPS]
    get = lambda m, spec: (rows.get((m, ctx, spec)) or (None,))[0]  # noqa: E731
    models = sorted({k[0] for k in rows if k[1] == ctx and k[2] == groups[0][3]})
    tag = f"{OPT.dataset}{' spread' if OPT.spread else ''}{', CI over books' if OPT.books else ''}"
    print(f"center=auto{',cthr=' + str(OPT.cthr) if OPT.cthr else ''}, {metric} [95% CI], {ctx} context, {tag}\n")
    print("| method | " + " | ".join(short(m) for m in models) + " |")
    print("|---|" + "---|" * len(models))
    for label, plain, cent, au in groups:
        for name, spec in ((label, plain), (f"{label} centered", cent), (f"{label} auto", au)):
            print(f"| {name} | " + " | ".join(cell(m, get(m, spec), metric) if get(m, spec) else "-" for m in models) + " |")
    for name, spec in AUTO_EXTRA:
        if any(get(m, spec) for m in models):
            print(f"| {name} | " + " | ".join(cell(m, get(m, spec), metric) if get(m, spec) else "-" for m in models) + " |")

    print("\nauto vs the better of {plain, centered} (picked by mean on the same data), ratio auto/best [95% CI]."
          " Bold = significant; '(p)' or '(c)' says which one was better.\n")
    print("| auto vs best | " + " | ".join(short(m) for m in models) + " | auto better / ns / worse |")
    print("|---|" + "---|" * len(models) + "---|")
    for label, plain, cent, au in groups:
        cells, tally = [], {"A": 0, "ns": 0, "B": 0}
        for m in models:
            rp, rc, ra = get(m, plain), get(m, cent), get(m, au)
            if not (rp and rc and ra):
                cells.append("-")
                continue
            best, which = (rp, "p") if rp["kl_mean"] <= rc["kl_mean"] else (rc, "c")
            txt, v = _pair_cell(m, ra, best, metric)
            if v:
                tally[v] += 1
            cells.append(f"{txt} ({which})")
        print(f"| {label} | " + " | ".join(cells) + f" | {tally['A']} / {tally['ns']} / {tally['B']} |")
    # the one recipe for every model: Hadamard + auto vs the best int4 per token recipe
    print("\nHadamard int4 auto vs the best of the 4 per token int4 recipes (plain, centered, Hadamard, Hadamard centered)\n")
    print("| | " + " | ".join(short(m) for m in models) + " |")
    print("|---|" + "---|" * len(models))
    cells = []
    for m in models:
        cands = [(n, get(m, s)) for n, s in (("int4", groups[0][1]), ("int4 c", groups[0][2]),
                                              ("had", groups[1][1]), ("had c", groups[1][2]))]
        cands = [(n, r) for n, r in cands if r]
        ra = get(m, groups[1][3])
        if not (cands and ra):
            cells.append("-")
            continue
        n, best = min(cands, key=lambda x: x[1]["kl_mean"])
        cells.append(f"{_pair_cell(m, ra, best, metric)[0]} vs {n}")
    print("| had auto / best | " + " | ".join(cells) + " |")

    print("\nLayers centered by center=auto (keys; share of heads, averaged over samples; only layers > 0)\n")
    for m in models:
        r = get(m, groups[0][3])
        if r and "centered_k" in r:
            ck, cv = r["centered_k"], r["centered_v"]
            ks = ", ".join(f"L{i}: {x:.2f}" for i, x in enumerate(ck) if x > 0) or "none"
            vs = ", ".join(f"L{i}: {x:.2f}" for i, x in enumerate(cv) if x > 0) or "none"
            print(f"- {short(m)}: K {ks}; V {vs}")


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
    ap = argparse.ArgumentParser()
    ap.add_argument("table", choices=["quant", "layers", "outliers", "tiers", "latency", "sig", "auto"])
    ap.add_argument("--dataset", default="pg19")
    ap.add_argument("--spread", action="store_true")
    ap.add_argument("--books", action="store_true", help="resample whole PG-19 books instead of samples")
    ap.add_argument("--context", type=int, default=None, help="context length (default 2048, 8192 for tiers)")
    ap.add_argument("--metric", default="kl_mean", help="kl_mean, top1 or ppl_delta (quant); kl_mean, top1 or kl_max (sig)")
    ap.add_argument("--cthr", help="auto: compare center=auto with this threshold")
    a = ap.parse_args()
    OPT.dataset, OPT.spread, OPT.books, OPT.cthr = a.dataset, a.spread, a.books, a.cthr
    fn = {"quant": quant, "layers": layers, "outliers": outliers, "tiers": tiers, "latency": latency, "sig": sig, "auto": auto}[a.table]
    ctx = a.context or (8192 if a.table == "tiers" else 2048)
    OPT.ctx = ctx
    fn(ctx=ctx, metric=a.metric) if a.table in ("quant", "sig", "tiers", "auto") else fn()
