"""Tables and examples from a per token dump written by scripts/tails.py.

    python scripts/tails_report.py results/raw/tails_Qwen3-8B_c8192.pt

Writes results/tails_<model>_c<ctx>.json (compact summary) and
results/tails_examples_<model>_c<ctx>.txt (top tokens with context), and
prints markdown tables. Needs only the tokenizer, no model.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

from kvlab.analysis.tails import copy_features, spearman, tail_share, topk_overlap

R = Path(__file__).resolve().parents[1] / "results"


def load(path):
    d = torch.load(path, weights_only=False)
    m = d["meta"]
    ids = d["ids"].numpy()
    C, T = m["context"], m["cont"]
    feats = [copy_features(row, C, T) for row in ids]
    F = {k: np.stack([f[k] for f in feats]) for k in feats[0]}
    np_ = lambda v: v.float().numpy() if v.is_floating_point() else v.numpy()
    base = {k: np_(v) for k, v in d["base"].items()}
    meth = {name: {k: np_(v) for k, v in md.items()} for name, md in d["methods"].items()}
    return m, ids, F, base, meth


def short(name):
    return {
        "quant:bits=8": "int8",
        "kivi:bits=4,group=32,residual=128": "kivi4",
        "kivi:bits=2,group=32,residual=128": "kivi2",
        "quant:bits=4,group=32,center=1": "int4c",
        "quant:kbits=8,vbits=2,group=32": "K8V2",
        "kivix:kbits=4,vbits=16": "kivi K4 only",
        "kivix:kbits=16,vbits=4": "kivi V4 only",
        "kivix:kbits=2,vbits=16": "kivi K2 only",
        "kivix:kbits=16,vbits=2": "kivi V2 only",
        "kivix:bits=4,sinks=32": "kivi4 +32 sinks",
        "kivix:bits=2,sinks=32": "kivi2 +32 sinks",
        "h2o:budget=2048": "H2O 2048",
        "streaming:budget=2048,sinks=4": "Streaming 2048",
        "snapkv:budget=2048,window=32": "SnapKV 2048",
    }.get(name, name)


def summary(m, ids, F, base, meth):
    C, T = m["context"], m["cont"]
    b_top1 = base["top_ids"][..., 0]
    label = ids[:, C + 1 : C + T + 1]
    out = {}
    for name, x in meth.items():
        kl = x["kl"]
        flip = x["top_ids"][..., 0] != b_top1
        row = {
            "kl_mean": float(kl.mean()),
            "kl_max": float(kl.max()),
            "n_tokens": int(kl.size),
            "n_kl_gt_1": int((kl > 1).sum()),
            "n_kl_gt_5": int((kl > 5).sum()),
            "n_kl_gt_10": int((kl > 10).sum()),
            **tail_share(kl.ravel()),
            "samples_with_kl_gt_5": int((kl > 5).any(1).sum()),
            "top1_agree": float(1 - flip.mean()),
        }
        # what the hard tokens look like, vs all tokens
        hard = kl > 1
        def describe(mask):
            if not mask.any():
                return None
            return {
                "n": int(mask.sum()),
                "base_top1_p_median": float(np.median(base["top_p"][..., 0][mask])),
                "base_entropy_median": float(np.median(base["entropy"][mask])),
                "flip_frac": float(flip[mask].mean()),
                "base_top1_is_label": float((b_top1 == label)[mask].mean()),
                "copy_hit_frac": float(F["copy_hit"][mask].mean()),
                "match_len_median": float(np.median(F["match_len"][mask])),
                "match_len_ge4_frac": float((F["match_len"][mask] >= 4).mean()),
                "label_seen_frac": float(F["label_seen"][mask].mean()),
                "copy_dist_median": float(np.median((C + np.arange(T))[None].repeat(len(kl), 0)[mask] - F["match_pos"][mask])),
                "nll_base_mean": float(base["nll"][mask].mean()),
                "nll_test_mean": float(x["nll"][mask].mean()),
                "test_entropy_median": float(np.median(x["entropy"][mask])),
            }
        row["all"] = describe(np.ones_like(hard))
        row["kl_gt_1"] = describe(hard)
        row["kl_gt_5"] = describe(kl > 5)
        # mean KL by copy strength
        ml = F["match_len"]
        bins = [(0, 0), (1, 1), (2, 3), (4, 7), (8, 15), (16, 10**9)]
        row["by_match_len"] = {
            f"{a}-{b}" if b < 10**9 else f"{a}+": {
                "n": int(((ml >= a) & (ml <= b)).sum()),
                "kl_mean": float(kl[(ml >= a) & (ml <= b)].mean()) if ((ml >= a) & (ml <= b)).any() else None,
                "frac_kl_gt_1": float((kl[(ml >= a) & (ml <= b)] > 1).mean()) if ((ml >= a) & (ml <= b)).any() else None,
            }
            for a, b in bins
        }
        # share of total KL from strong copy tokens (match_len >= 8 and the copy is right)
        strong = (ml >= 8) & F["copy_hit"]
        row["strong_copy_token_frac"] = float(strong.mean())
        row["strong_copy_kl_share"] = float(kl[strong].sum() / kl.sum())
        if "keep" in x:
            keep = x["keep"]  # [N, C]
            pos = F["match_pos"] + 1  # the token an induction head would copy
            in_ctx = (pos >= 0) & (pos < C) & strong
            kk = np.zeros_like(kl)
            rows_i = np.arange(len(kl))[:, None].repeat(T, 1)
            kk[in_ctx] = keep[rows_i[in_ctx], pos[in_ctx]]
            sel_hard, sel_easy = in_ctx & (kl > 1), in_ctx & (kl <= 0.1)
            row["evict"] = {
                "strong_copy_src_in_ctx": int(in_ctx.sum()),
                "keep_at_src_hard_mean": float(kk[sel_hard].mean()) if sel_hard.any() else None,
                "keep_at_src_easy_mean": float(kk[sel_easy].mean()) if sel_easy.any() else None,
                "n_hard": int(sel_hard.sum()),
                "n_easy": int(sel_easy.sum()),
                "kl_mean_src_mostly_dropped": float(kl[in_ctx & (kk < 0.25)].mean()) if (in_ctx & (kk < 0.25)).any() else None,
                "kl_mean_src_mostly_kept": float(kl[in_ctx & (kk >= 0.75)].mean()) if (in_ctx & (kk >= 0.75)).any() else None,
                "n_src_mostly_dropped": int((in_ctx & (kk < 0.25)).sum()),
                "n_src_mostly_kept": int((in_ctx & (kk >= 0.75)).sum()),
            }
        out[name] = row
    # shared hard tokens between methods
    names = list(meth)
    N = meth[names[0]]["kl"].size
    k1 = max(1, N // 100)
    k01 = max(1, N // 1000)
    out["_overlap"] = {
        f"{short(a)} | {short(b)}": {
            "top1%": topk_overlap(meth[a]["kl"], meth[b]["kl"], k1),
            "top0.1%": topk_overlap(meth[a]["kl"], meth[b]["kl"], k01),
            "spearman": spearman(meth[a]["kl"], meth[b]["kl"]),
        }
        for i, a in enumerate(names)
        for b in names[i + 1 :]
    }
    return out


def examples(m, ids, F, base, meth, tok, n=12, width=40):
    C, T = m["context"], m["cont"]
    dec = lambda a: tok.decode([int(t) for t in a]).replace("\n", "\\n")
    lines = []
    for name, x in meth.items():
        kl = x["kl"]
        order = np.argsort(-kl.ravel())[:n]
        lines.append(f"==== {name}   (top {n} tokens by KL)")
        for flat in order:
            s, t = divmod(int(flat), T)
            j = C + t
            mp = F["match_pos"][s, t]
            lines.append(
                f"-- sample {s} t={t} KL={kl[s, t]:.2f} label={dec([ids[s, j + 1]])!r} "
                f"base: {dec([base['top_ids'][s, t, 0]])!r} p={base['top_p'][s, t, 0]:.3f} H={base['entropy'][s, t]:.2f} | "
                f"method: {dec([x['top_ids'][s, t, 0]])!r} p={x['top_p'][s, t, 0]:.3f} "
                f"p(base top1)={x['p_test_of_base_top1'][s, t]:.2e} | match_len={F['match_len'][s, t]} "
                f"dist={j - mp if mp >= 0 else -1} copy_hit={bool(F['copy_hit'][s, t])}"
                + (f" keep@src={x['keep'][s, mp + 1]:.2f}" if "keep" in x and 0 <= mp + 1 < C else "")
            )
            lines.append(f"   context: ...{dec(ids[s, j - width + 1 : j + 1])}[[{dec([ids[s, j + 1]])}]]")
            if mp >= 0:
                lines.append(f"   earlier: ...{dec(ids[s, max(0, mp - width + 1) : mp + 1])}[[{dec([ids[s, mp + 1]])}]]")
        lines.append("")
    return "\n".join(lines)


def md_tables(out):
    names = [k for k in out if not k.startswith("_")]
    print("| method | KL mean | max | n>1 | n>5 | n>10 | top 0.1% share | top 1% share | top 10% share | samples with KL>5 |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for k in names:
        r = out[k]
        print(f"| {short(k)} | {r['kl_mean']:.4f} | {r['kl_max']:.1f} | {r['n_kl_gt_1']} | {r['n_kl_gt_5']} | {r['n_kl_gt_10']} | "
              f"{r['top0.1%']:.2f} | {r['top1%']:.2f} | {r['top10%']:.2f} | {r['samples_with_kl_gt_5']} |")
    print()
    print("| method | set | n | base top1 p (med) | base H (med) | flip | base top1 = label | copy hit | match len>=4 | copy dist (med) | NLL base | NLL method |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for k in names:
        for setn in ("all", "kl_gt_1", "kl_gt_5"):
            d = out[k][setn]
            if d is None:
                continue
            print(f"| {short(k)} | {setn} | {d['n']} | {d['base_top1_p_median']:.3f} | {d['base_entropy_median']:.2f} | {d['flip_frac']:.2f} | "
                  f"{d['base_top1_is_label']:.2f} | {d['copy_hit_frac']:.2f} | {d['match_len_ge4_frac']:.2f} | {d['copy_dist_median']:.0f} | "
                  f"{d['nll_base_mean']:.2f} | {d['nll_test_mean']:.2f} |")
    print()
    bins = list(out[names[0]]["by_match_len"])
    print("Mean KL (fraction of tokens with KL>1) by match length")
    print("| method | " + " | ".join(f"L={b} (n={out[names[0]]['by_match_len'][b]['n']})" for b in bins) + " | strong copy share of tokens / of KL |")
    print("|---|" + "---|" * (len(bins) + 1))
    for k in names:
        cells = []
        for b in bins:
            c = out[k]["by_match_len"][b]
            cells.append("-" if c["kl_mean"] is None else f"{c['kl_mean']:.4f} ({c['frac_kl_gt_1']:.3f})")
        print(f"| {short(k)} | " + " | ".join(cells) + f" | {out[k]['strong_copy_token_frac']:.2f} / {out[k]['strong_copy_kl_share']:.2f} |")
    print()
    ev = [k for k in names if "evict" in out[k]]
    if ev:
        print("| method | strong copies w/ source in ctx | keep@src, KL>1 | keep@src, KL<=0.1 | KL mean, src mostly dropped (n) | KL mean, src mostly kept (n) |")
        print("|---|---|---|---|---|---|")
        for k in ev:
            e = out[k]["evict"]
            f = lambda v: "-" if v is None else f"{v:.3f}"
            print(f"| {short(k)} | {e['strong_copy_src_in_ctx']} | {f(e['keep_at_src_hard_mean'])} (n={e['n_hard']}) | {f(e['keep_at_src_easy_mean'])} (n={e['n_easy']}) | "
                  f"{f(e['kl_mean_src_mostly_dropped'])} ({e['n_src_mostly_dropped']}) | {f(e['kl_mean_src_mostly_kept'])} ({e['n_src_mostly_kept']}) |")
        print()


def main():
    from transformers import AutoTokenizer

    for path in sys.argv[1:]:
        m, ids, F, base, meth = load(path)
        tag = f"{m['model'].split('/')[-1]}_c{m['context']}"
        out = summary(m, ids, F, base, meth)
        out["_meta"] = m
        (R / f"tails_{tag}.json").write_text(json.dumps(out, indent=1))
        tok = AutoTokenizer.from_pretrained(m["model"])
        (R / f"tails_examples_{tag}.txt").write_text(examples(m, ids, F, base, meth, tok))
        print(f"## {tag} ({m['samples']} samples x {m['cont']} tokens)\n")
        md_tables(out)


if __name__ == "__main__":
    main()
