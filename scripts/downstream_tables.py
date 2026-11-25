"""Markdown tables from the downstream result files (newest file per model wins).

    python scripts/downstream_tables.py [results_dir]
"""

from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

R = Path(sys.argv[1] if len(sys.argv) > 1 else "results")
MODELS = ["Qwen2.5-7B-Instruct", "Qwen3-8B", "Mistral-7B-Instruct-v0.3"]
SHORT = {
    "identity": "baseline",
    "int4": "int4",
    "quant:bits=4,group=32,center=1": "int4 centered",
    "had:bits=4,group=32,center=1": "Hadamard int4 centered",
    "kivi4": "KIVI-4",
    "kivi2": "KIVI-2",
    "streaming:budget=0.25": "StreamingLLM 25%",
    "snapkv:budget=0.25": "SnapKV 25%",
    "h2o:budget=0.25": "H2O 25%",
    "streaming:budget=0.125": "StreamingLLM 12.5%",
    "snapkv:budget=0.125": "SnapKV 12.5%",
    "h2o:budget=0.125": "H2O 12.5%",
}
ORDER = list(SHORT)
# kl.py uses absolute budgets at 8k context
KL_NAME = {
    "quant:bits=4,group=32": "int4",
    "kivi:bits=2,group=32,residual=128": "kivi2",
    "kivi:bits=4,group=32,residual=128": "kivi4",
    "streaming:budget=2048,sinks=4": "streaming:budget=0.25",
    "streaming:budget=1024,sinks=4": "streaming:budget=0.125",
    "snapkv:budget=2048,window=32": "snapkv:budget=0.25",
    "snapkv:budget=1024,window=32": "snapkv:budget=0.125",
    "h2o:budget=2048": "h2o:budget=0.25",
    "h2o:budget=1024": "h2o:budget=0.125",
}


def newest(prefix, model):
    fs = sorted(glob.glob(str(R / f"{prefix}_{model}_*.json")))
    if prefix == "kl":
        # only the 8k runs made by sweep_downstream.sh (same method list)
        fs = [f for f in fs if "_pg19_c8192_" in f and "had:bits=4,group=32,center=1" in Path(f).read_text()
              and "h2o:budget=1024" in Path(f).read_text()]
    return json.loads(Path(fs[-1]).read_text()) if fs else None


def table(title, cols, rows):
    print(f"\n{title}\n")
    print("| " + " | ".join(cols) + " |")
    print("|" + "---|" * len(cols))
    for r in rows:
        print("| " + " | ".join(r) + " |")


def by_method(summary, key="method"):
    return {s[key]: s for s in summary}


def main():
    data = {m: {p: newest(p, m) for p in ("mc_mmlu", "needle", "qa", "kl")} for m in MODELS}
    have = [m for m in MODELS if any(data[m].values())]

    # KL on PG-19
    rows = []
    for spec in ORDER:
        row = [SHORT[spec]]
        for m in have:
            d = data[m]["kl"]
            s = {KL_NAME.get(r["method"], r["method"]): r for r in d["results"]} if d else {}
            row.append(f"{s[spec]['kl_mean']:.3g} ({s[spec]['top1_agree']:.2f})" if spec in s else "-")
        rows.append(row)
    table("Teacher forced KL on PG-19, 8k context, 32 x 256 tokens: mean KL (top-1 agreement)", ["method"] + have, rows)

    # needle
    rows = []
    for spec in ORDER:
        row = [SHORT[spec]]
        for m in have:
            d = data[m]["needle"]
            s = by_method(d["summary"]) if d else {}
            if spec in s:
                bl = s[spec]["by_length"]
                row.append(f"{s[spec]['acc']:.2f} (" + " / ".join(f"{v:.2f}" for v in bl.values()) + ")")
            else:
                row.append("-")
        rows.append(row)
    lens = next((" / ".join(data[m]["needle"]["summary"][0]["by_length"]) for m in have if data[m]["needle"]), "")
    n = next((data[m]["needle"]["summary"][0]["n"] for m in have if data[m]["needle"]), 0)
    table(f"Passkey retrieval accuracy, all (by length {lens}), n={n} per method", ["method"] + have, rows)

    # needle by depth for eviction
    for m in have:
        d = data[m]["needle"]
        if not d:
            continue
        depths = list(d["summary"][0]["by_depth"])
        rows = [[SHORT[s["method"]]] + [f"{s['by_depth'][x]:.2f}" for x in depths] for s in d["summary"]]
        table(f"Passkey accuracy by depth, {m}", ["method"] + depths, rows)

    # QA
    for m in have:
        d = data[m]["qa"]
        if not d:
            continue
        tasks = list(dict.fromkeys(s["task"] for s in d["summary"]))
        rows = []
        for spec in ORDER:
            row = [SHORT[spec]]
            for t in tasks:
                s = [x for x in d["summary"] if x["task"] == t and x["method"] == spec]
                row.append(f"{100 * s[0]['f1']:.1f} / {100 * s[0]['f1_vs_base']:.0f}" if s else "-")
            rows.append(row)
        n = d["summary"][0]["n"]
        lens = " / ".join(f"{x['prompt_len']:.0f}" for x in d["summary"] if x["method"] == "identity")
        table(f"LongBench QA, {m}: F1 vs gold / F1 vs baseline output (n={n} per task, mean prompt {lens} tokens)",
              ["method"] + tasks, rows)

    # MC
    rows = []
    for spec in ORDER:
        row = [SHORT[spec]]
        for m in have:
            d = data[m]["mc_mmlu"]
            s = by_method(d["summary"]) if d else {}
            if spec in s:
                x = s[spec]
                row.append(f"{100 * x['acc']:.1f} / {100 * x['flip_rate']:.1f} / {x['kl4']:.3g}")
            else:
                row.append("-")
        rows.append(row)
    n = next((data[m]["mc_mmlu"]["summary"][0]["n"] for m in have if data[m]["mc_mmlu"]), 0)
    table(f"MMLU 5-shot (n={n}): accuracy % / flip rate % / KL on the A-D distribution", ["method"] + have, rows)


# ------------------------------------------------- paired CIs and rank agreement

def paired_ci(diffs, n_boot=2000, seed=0):
    import random

    rng = random.Random(seed)
    n = len(diffs)
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return sum(diffs) / n, means[int(0.025 * n_boot)], means[int(0.975 * n_boot)]


def spearman(a, b):
    def ranks(x):
        order = sorted(range(len(x)), key=lambda i: x[i])
        r = [0.0] * len(x)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and x[order[j + 1]] == x[order[i]]:
                j += 1
            for k in range(i, j + 1):
                r[order[k]] = (i + j) / 2
            i = j + 1
        return r

    ra, rb = ranks(a), ranks(b)
    ma, mb = sum(ra) / len(ra), sum(rb) / len(rb)
    cov = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    va = sum((x - ma) ** 2 for x in ra) ** 0.5
    vb = sum((y - mb) ** 2 for y in rb) ** 0.5
    return cov / (va * vb) if va and vb else float("nan")


def task_drops(d_task, kind):
    """method -> list of paired per item (method - baseline) scores."""
    rows = d_task["rows"]
    if kind == "qa":
        key, val = (lambda r: (r["task"], r["id"])), (lambda r: r["f1"])
    elif kind == "mc":
        key, val = (lambda r: r["q"]), (lambda r: float(r["correct"]))
    else:
        key, val = (lambda r: (r["length"], r["depth"], r["trial"])), (lambda r: float(r["correct"]))
    base = {key(r): val(r) for r in rows if r["method"] == "identity"}
    out = {}
    for r in rows:
        out.setdefault(r["method"], []).append(val(r) - base[key(r)])
    return out


def stats():
    for m in MODELS:
        d = {p: newest(p, m) for p in ("mc_mmlu", "needle", "qa", "kl")}
        if not any(d.values()):
            continue
        drops = {k: task_drops(d[p], k) for k, p in (("needle", "needle"), ("qa", "qa"), ("mc", "mc_mmlu")) if d[p]}
        rows = []
        for spec in ORDER[1:]:
            row = [SHORT[spec]]
            for k in ("needle", "qa", "mc"):
                if k in drops and spec in drops[k]:
                    mu, lo, hi = paired_ci(drops[k][spec])
                    row.append(f"{100 * mu:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]")
                else:
                    row.append("-")
            rows.append(row)
        table(f"{m}: change vs baseline in points, paired bootstrap 95% CI",
              ["method", "passkey acc", "QA F1 (3 tasks pooled)", "MMLU acc"], rows)
        if d["kl"]:
            kl = {KL_NAME.get(r["method"], r["method"]): r["kl_mean"] for r in d["kl"]["results"]}
            for k in drops:
                specs = [s for s in ORDER[1:] if kl.get(s) is not None and s in drops[k]]
                xs = [kl[s] for s in specs]
                ys = [-sum(drops[k][s]) / len(drops[k][s]) for s in specs]
                print(f"{m}: Spearman(PG-19 KL, {k} drop) over {len(xs)} methods = {spearman(xs, ys):.2f}")


if __name__ == "__main__":
    main()
    stats()
