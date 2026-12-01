"""Figures for the paper, built from results/*.json.

    uv run --group plots python scripts/figures.py          # all figures
    uv run --group plots python scripts/figures.py scale    # one figure

Writes PDF (for LaTeX) and PNG (for a quick look) to docs/paper/figures/.
For each (model, dataset, context, method) the newest run wins, and runs with
samples spread over the whole dataset win over first-chunk runs.
"""

import glob
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
OUT = ROOT / "docs" / "paper" / "figures"

# categorical slots, always used in this order
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

mpl.rcParams.update({
    "font.family": "serif",
    "font.size": 8,
    "axes.titlesize": 8.5,
    "axes.labelsize": 8,
    "legend.fontsize": 7,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "axes.edgecolor": INK2,
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "lines.linewidth": 1.6,
    "lines.markersize": 4.5,
    "legend.frameon": False,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
    "pdf.fonttype": 42,
})
COL1, COL2 = 3.3, 6.9  # single and double column width, inches


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=200)
    plt.close(fig)
    print("wrote", name)


def short(model):
    m = model.split("/")[-1]
    m = m.replace("-Base-2501", "").replace("-Base", "").replace("-1124", "")
    m = m.replace("granite-3.3-8b-base", "Granite-3.3-8B")
    return m


def load_kl(dataset="pg19", context=2048):
    """(short model, method) -> result row."""
    best = {}
    for f in sorted(glob.glob(str(R / f"kl_*_{dataset}_c{context}_*.json"))):
        d = json.load(open(f))
        m = d["meta"]
        rank = (bool(m.get("spread")), m.get("samples", 0), Path(f).stem.rsplit("_", 1)[1])
        for r in d["results"]:
            key = (short(m["model"]), r["method"])
            if key not in best or rank >= best[key][0]:
                best[key] = (rank, r)
    return {k: v[1] for k, v in best.items()}


def ci(row):
    """95% bootstrap CI over samples, if per sample data exist."""
    ps = row.get("per_sample")
    if not ps:
        return None
    x = np.asarray(ps["kl_mean"] if isinstance(ps, dict) else [s["kl_mean"] for s in ps], float)
    rng = np.random.default_rng(0)
    means = x[rng.integers(0, len(x), (2000, len(x)))].mean(1)
    return np.percentile(means, [2.5, 97.5])


# ---------------------------------------------------------------- figure 1


def quant():
    kl = load_kl()
    models = ["Falcon3-7B", "Mistral-7B-v0.3", "OLMo-2-7B", "Granite-3.3-8B", "Qwen3-8B", "Qwen2-7B", "Qwen2.5-7B"]
    methods = [
        ("int8", "quant:bits=8"),
        ("int4", "quant:bits=4,group=32"),
        ("int4, centered", "quant:bits=4,group=32,center=1"),
        ("Hadamard int4", "had:bits=4,group=32"),
        ("Hadamard int4, auto centering", "had:bits=4,group=32,center=auto"),
        ("KIVI-4", "kivi:bits=4,group=32,residual=128"),
        ("KIVI-2", "kivi:bits=2,group=32,residual=128"),
    ]
    alias = {"quant:bits=8": ["int8"], "quant:bits=4,group=32": ["int4"],
             "kivi:bits=4,group=32,residual=128": ["kivi4"], "kivi:bits=2,group=32,residual=128": ["kivi2"]}
    M = np.full((len(methods), len(models)), np.nan)
    for i, (_, spec) in enumerate(methods):
        for j, mod in enumerate(models):
            for s in [spec] + alias.get(spec, []):
                if (mod, s) in kl:
                    M[i, j] = kl[(mod, s)]["kl_mean"]
                    break
    fig, ax = plt.subplots(figsize=(COL2 * 0.72, 2.5))
    im = ax.imshow(M, cmap="Blues", norm=LogNorm(1e-4, 10), aspect="auto")
    ax.grid(False)
    ax.set_xticks(range(len(models)), models, rotation=25, ha="right")
    ax.set_yticks(range(len(methods)), [m[0] for m in methods])
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            if np.isnan(v):
                ax.text(j, i, "-", ha="center", va="center", color=INK2)
                continue
            txt = f"{v:.2g}" if v >= 0.01 else f"{v:.1e}".replace("e-0", "e-")
            ax.text(j, i, txt, ha="center", va="center", fontsize=6.5,
                    color="white" if v > 0.05 else INK, fontweight="bold" if v > 1 else "normal")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.axvline(4.5, color="white", lw=3)  # bias models on the right
    ax.text(5.5, -0.8, "near constant key channel", ha="center", fontsize=7, color=INK2)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("mean KL (log)")
    cb.outline.set_visible(False)
    save(fig, "fig_quant")


# ---------------------------------------------------------------- figure 2


def layers():
    kl = load_kl()
    per = defaultdict(dict)
    for (mod, spec), r in kl.items():
        m = re.fullmatch(r"quant:kbits=4,vbits=16,group=32,only=(-?\d+)", spec)
        if m:
            per[mod][int(m.group(1))] = r["kl_mean"]
    show = [("Qwen2.5-7B", C[0]), ("Qwen2-7B", C[1]), ("Qwen3-8B", C[2]), ("Mistral-7B-v0.3", C[3]), ("Qwen2.5-32B", C[4])]
    fig, ax = plt.subplots(figsize=(COL1, 2.2))
    for mod, c in show:
        d = per.get(mod)
        if not d or len(d) < 6:
            continue
        n = max(d) + 1 if min(d) >= 0 else None
        pts = sorted((l % n if n else l, v) for l, v in d.items())
        n = max(l for l, _ in pts) + 1
        x = [l / (n - 1) for l, _ in pts]
        y = [v for _, v in pts]
        ax.plot(x, y, color=c, marker="o", ms=2.5, lw=1.2, label=f"{mod} ({n} layers)")
    ax.set_yscale("log")
    ax.set_xlabel("layer (relative depth, 0 = first, 1 = last)")
    ax.set_ylabel("mean KL, int4 keys in this layer only")
    ax.legend(loc="upper center", ncol=1, bbox_to_anchor=(0.55, 1.0))
    save(fig, "fig_layers")


# ---------------------------------------------------------------- figure 3


def scale():
    kl = load_kl()
    sizes = [("Qwen2.5-0.5B", 0.5), ("Qwen2.5-1.5B", 1.5), ("Qwen2.5-3B", 3), ("Qwen2.5-7B", 7),
             ("Qwen2.5-14B", 14), ("Qwen2.5-32B", 32), ("Qwen2.5-72B", 72)]
    series = [("int4 per token", "quant:bits=4,group=32", "int4", C[0], "o"),
              ("Hadamard int4", "had:bits=4,group=32", None, C[1], "s"),
              ("KIVI-4", "kivi:bits=4,group=32,residual=128", "kivi4", C[2], "^")]
    fig, (a, b) = plt.subplots(1, 2, figsize=(COL2, 2.2), gridspec_kw={"wspace": 0.35})
    for label, spec, alt, c, mk in series:
        xs, ys = [], []
        for mod, s in sizes:
            r = kl.get((mod, spec)) or (kl.get((mod, alt)) if alt else None)
            if r:
                xs.append(s)
                ys.append(r["kl_mean"])
        a.plot(xs, ys, color=c, marker=mk, label=label)
    a.set_xscale("log")
    a.set_yscale("log")
    a.set_xticks([s for _, s in sizes], [f"{s:g}B" for _, s in sizes])
    a.minorticks_off()
    a.set_xlabel("Qwen2.5 model size")
    a.set_ylabel("mean KL (PG-19, 2k)")
    a.set_title("(a) per token int4 collapses up to 7B only", loc="left")
    a.legend(loc="center left")

    # largest |mean|/std of any key channel at layer 0
    const = {}
    for f in sorted(glob.glob(str(R / "outliers_*.json"))):
        d = json.load(open(f))
        if "k_top_const" in d["layers"][0]:
            const[short(d["model"])] = d["layers"][0]["k_top_const"]
    xs = [s for m, s in sizes if m in const]
    b.bar(range(len(xs)), [max(const[m], 0.5) for m, s in sizes if m in const], color=C[0], width=0.6)
    b.set_yscale("log")
    b.set_ylim(0.5, 5000)
    b.axhline(50, color=INK2, lw=0.8, ls="--")
    b.text(len(xs) - 0.6, 60, "threshold 50", ha="right", va="bottom", fontsize=6.5, color=INK2)
    b.set_xticks(range(len(xs)), [f"{s:g}B" for s in xs])
    b.set_xlabel("Qwen2.5 model size")
    b.set_ylabel("|mean| / std, most constant key channel")
    b.set_title("(b) the constant channel at layer 0", loc="left")
    b.grid(axis="x", visible=False)
    for i, (m, s) in enumerate([(m, s) for m, s in sizes if m in const]):
        b.text(i, max(const[m], 0.5) * 1.15, f"{const[m]:.0f}", ha="center", va="bottom", fontsize=6.5, color=INK)
    save(fig, "fig_scale")


# ---------------------------------------------------------------- figure 4


def tiers():
    fig, axes = plt.subplots(1, 3, figsize=(COL2, 2.3), sharey=True, gridspec_kw={"wspace": 0.08})
    pol_c = {"recency": C[0], "score_norm": C[2], "score": C[1]}
    pol_lbl = {"recency": "recency", "score_norm": "attention, normalized", "score": "attention, raw"}
    for ax, mod in zip(axes, ["Qwen2.5-7B", "Qwen3-8B", "Mistral-7B-v0.3"]):
        kl = load_kl(context=8192)
        rows = [(spec, r) for (m, spec), r in kl.items() if m == mod and spec.startswith("tiered")]
        for spec, r in rows:
            p = dict(x.split("=", 1) for x in spec.split(":", 1)[1].split(","))
            pol = p.get("policy", "recency")
            uniform = ">" not in p["chain"]
            lo_hi = ci(r)
            y = r["kl_mean"]
            if uniform:
                ax.plot(r["kv_bytes_ratio"], y, marker="*", ms=10, color=INK, ls="none", zorder=5)
                ax.annotate("uniform\nKIVI-4", (r["kv_bytes_ratio"], y), xytext=(-7, 0), ha="right", va="center",
                            textcoords="offset points", fontsize=6.5)
                continue
            ax.errorbar(r["kv_bytes_ratio"], y, yerr=None if lo_hi is None else [[y - lo_hi[0]], [lo_hi[1] - y]],
                        marker="o", color=pol_c[pol], ls="none", ms=4.5, elinewidth=0.8,
                        markeredgecolor="white", markeredgewidth=0.6)
        ax.set_yscale("log")
        ax.set_title(mod, loc="left")
        ax.set_xlabel("KV memory / bf16")
    axes[0].set_ylabel("mean KL (PG-19, 8k)")
    handles = [plt.Line2D([], [], marker="o", color=pol_c[p], ls="none", label=pol_lbl[p]) for p in pol_c]
    handles.append(plt.Line2D([], [], marker="*", color=INK, ls="none", ms=9, label="uniform KIVI-4"))
    fig.legend(handles=handles, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.07))
    save(fig, "fig_tiers")


# ---------------------------------------------------------------- figure 5


def latency():
    f = sorted(glob.glob(str(R / "tier_ttft_Qwen3-8B_*.json")))
    f = [x for x in f if "inline" not in x][-1]
    rows = json.load(open(f))["rows"]
    rec = {r["ctx"]: r["ms"]["median"] for r in rows if r["kind"] == "recompute" and r["suffix"] == 1}
    best = defaultdict(dict)
    for r in rows:
        if r["kind"] == "ttft" and r["suffix"] == 1:
            k = (r["tier"], r["codec"])
            best[k][r["ctx"]] = min(best[k].get(r["ctx"], 1e9), r["ms"]["median"])
    show = [(("cpu", "kivi4+c"), "pinned CPU, KIVI-4", C[0], "o"),
            (("cpu", "bf16"), "pinned CPU, bf16", C[1], "s"),
            (("disk", "kivi2+c"), "disk, KIVI-2", C[2], "^"),
            (("disk", "bf16"), "disk, bf16", C[3], "D")]
    fig, ax = plt.subplots(figsize=(COL1, 2.3))
    x = sorted(rec)
    ax.plot(x, [rec[c] for c in x], color=INK, lw=2, marker="o", label="recompute the prefill")
    for k, lbl, c, mk in show:
        d = best.get(k, {})
        xs = sorted(d)
        ax.plot(xs, [d[c_] for c_ in xs], color=c, marker=mk, label=lbl)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(x, [f"{c // 1024}k" for c in x])
    ax.minorticks_off()
    ax.set_xlabel("context length (tokens)")
    ax.set_ylabel("time to first token on resume (ms)")
    ax.legend(loc="upper left")
    save(fig, "fig_latency")


# ---------------------------------------------------------------- figure 6


def downstream():
    models = ["Qwen2.5-7B-Instruct", "Qwen3-8B", "Mistral-7B-Instruct-v0.3"]
    needle = {m: json.load(open(sorted(glob.glob(str(R / f"needle_{m}_*.json")))[-1])) for m in models}
    fig, (a, b) = plt.subplots(1, 2, figsize=(COL2, 2.3), gridspec_kw={"wspace": 0.3, "width_ratios": [1, 1.15]})
    show = [("snapkv:budget=0.25", "SnapKV 25%", C[0], "o"), ("h2o:budget=0.25", "H2O 25%", C[1], "s"),
            ("streaming:budget=0.25", "StreamingLLM 25%", C[2], "^")]
    depths = ["0.1", "0.3", "0.5", "0.7", "0.9"]
    for spec, lbl, c, mk in show:
        ys = []
        for dpt in depths:
            ys.append(np.mean([next(s for s in needle[m]["summary"] if s["method"] == spec)["by_depth"][dpt] for m in models]))
        a.plot([float(x) for x in depths], ys, color=c, marker=mk, label=lbl)
    a.set_ylim(-0.03, 1.05)
    a.set_xticks([float(x) for x in depths], ["10%", "30%", "50%", "70%", "90%"])
    a.set_xlabel("passkey depth in the prompt")
    a.set_ylabel("passkey accuracy (3 models)")
    a.set_title("(a) accuracy by needle depth, 25% budget", loc="left")
    a.legend(loc="center", bbox_to_anchor=(0.4, 0.72))

    # KL on PG-19 (8k) against passkey accuracy, one point per model and method
    kls = {}
    for m in models:
        fs = [f for f in sorted(glob.glob(str(R / f"kl_{m}_pg19_c8192_*.json")))
              if "h2o:budget=1024" in Path(f).read_text()]
        if fs:
            kls[m] = {r["method"]: r for r in json.load(open(fs[-1]))["results"]}
    to_kl = {"int4": "quant:bits=4,group=32", "kivi2": "kivi:bits=2,group=32,residual=128",
             "kivi4": "kivi:bits=4,group=32,residual=128",
             "streaming:budget=0.25": "streaming:budget=2048,sinks=4", "streaming:budget=0.125": "streaming:budget=1024,sinks=4",
             "snapkv:budget=0.25": "snapkv:budget=2048,window=32", "snapkv:budget=0.125": "snapkv:budget=1024,window=32",
             "h2o:budget=0.25": "h2o:budget=2048", "h2o:budget=0.125": "h2o:budget=1024"}
    fam = [("quantization", ("int4", "kivi", "quant", "had"), C[6], "D"), ("SnapKV", ("snapkv",), C[0], "o"),
           ("H2O", ("h2o",), C[1], "s"), ("StreamingLLM", ("streaming",), C[2], "^")]
    for lbl, pre, c, mk in fam:
        xs, ys = [], []
        for m in models:
            for s in needle[m]["summary"]:
                meth = s["method"]
                if meth == "identity" or not meth.startswith(pre):
                    continue
                r = kls.get(m, {}).get(to_kl.get(meth, meth))
                if r:
                    xs.append(r["kl_mean"])
                    ys.append(s["acc"])
        b.plot(xs, ys, color=c, marker=mk, ls="none", label=lbl, markeredgecolor="white", markeredgewidth=0.5, ms=5)
    b.set_xscale("log")
    b.set_ylim(-0.05, 1.08)
    b.set_xlabel("mean KL on PG-19 (8k)")
    b.set_ylabel("passkey accuracy")
    b.set_title("(b) similar KL, very different retrieval", loc="left")
    b.legend(loc="lower left")
    save(fig, "fig_downstream")


FIGS = {"quant": quant, "layers": layers, "scale": scale, "tiers": tiers, "latency": latency, "downstream": downstream}

if __name__ == "__main__":
    for name in sys.argv[1:] or FIGS:
        FIGS[name]()
