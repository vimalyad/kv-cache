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


def word_info(tok, row, j):
    """(mid_word, seen): is the label a piece inside a word (no leading
    space, not punctuation), and if so does the whole word up to and
    including the label appear earlier in the text as a string? The string
    check also catches copies that were tokenized differently the first time."""
    lab = tok.decode([int(row[j + 1])])
    if lab[:1].isspace() or not lab[:1].isalpha():
        return False, None
    prev = tok.decode([int(row[j])])
    if not prev.strip() or not prev.strip()[-1:].isalpha():
        return False, None
    w0 = j
    while w0 > 0 and not tok.decode([int(row[w0])])[:1].isspace() and j - w0 < 8:
        w0 -= 1
    word = tok.decode([int(t) for t in row[w0 : j + 2]]).strip()
    return True, word in tok.decode([int(t) for t in row[:w0]])


def summary(m, ids, F, base, meth, tok=None):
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
        # mean KL by how confident the baseline is
        p1 = base["top_p"][..., 0]
        row["by_base_p"] = {}
        for lo, hi in [(0, 0.3), (0.3, 0.6), (0.6, 0.9), (0.9, 0.99), (0.99, 1.01)]:
            sel = (p1 >= lo) & (p1 < hi)
            row["by_base_p"][f"{lo}-{min(hi, 1)}"] = {
                "n": int(sel.sum()),
                "kl_mean": float(kl[sel].mean()),
                "frac_kl_gt_1": float((kl[sel] > 1).mean()),
                "frac_kl_gt_5": float((kl[sel] > 5).mean()),
            }
        row["top5_kl"] = [float(v) for v in np.sort(kl.ravel())[::-1][:5]]
        if tok is not None:
            # string level copy check for the KL>5 tokens, and for a fixed
            # random sample of all tokens as the reference rate
            rng = np.random.default_rng(0)
            ref = rng.choice(kl.size, 1000, replace=False)
            def rate(flat_idx):
                v = [word_info(tok, ids[f // T], C + f % T) for f in flat_idx]
                mid = [x for x in v if x[0]]
                return {
                    "n": len(v),
                    "mid_word": float(len(mid) / len(v)) if v else None,
                    "mid_word_seen_before": float(np.mean([x[1] for x in mid])) if mid else None,
                }
            row["word_seen_kl_gt_5"] = rate(np.nonzero(kl.ravel() > 5)[0])
            row["word_seen_kl_gt_1"] = rate(np.nonzero(kl.ravel() > 1)[0])
            if name == next(iter(meth)):
                out["_word_seen_reference"] = rate(ref)
        if "keep" in x:
            # Is the label still in the cache? For each token take the best
            # kept fraction (over layers x heads) among the earlier
            # occurrences of the label. Continuation tokens are always kept.
            keep = x["keep"]
            lab_keep = np.full(kl.shape, np.nan)
            for s_ in range(len(kl)):
                kfull = np.r_[keep[s_], np.ones(T + 1)]
                for t in range(T):
                    j = C + t
                    prev = np.nonzero(ids[s_, : j + 1] == ids[s_, j + 1])[0]
                    if len(prev):
                        lab_keep[s_, t] = kfull[prev].max()
            row["label_kept"] = {}
            for lo, hi in [(0, 0.1), (0.1, 1), (1, 5), (5, 1e9)]:
                sel = (kl > lo) & (kl <= hi) if lo > 0 else (kl <= hi)
                seen = sel & ~np.isnan(lab_keep)
                row["label_kept"][f"{lo}-{hi:g}"] = {
                    "n": int(sel.sum()),
                    "label_seen": float(seen.sum() / max(1, sel.sum())),
                    "label_mostly_evicted": float((lab_keep[seen] < 0.25).mean()) if seen.any() else None,
                    "copy_hit": float(F["copy_hit"][sel].mean()),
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
    if "_word_seen_reference" in out:
        ref = out["_word_seen_reference"]
        g = lambda v: "-" if v is None else f"{v:.2f}"
        print(f"Label is a piece inside a word / of those, the word appeared earlier. Random 1000 tokens: {g(ref['mid_word'])} / {g(ref['mid_word_seen_before'])}")
        print("| method | KL>1 | KL>5 |")
        print("|---|---|---|")
        for k in names:
            a, b = out[k]["word_seen_kl_gt_1"], out[k]["word_seen_kl_gt_5"]
            f = lambda d: "-" if not d["n"] else f"n={d['n']}: {g(d['mid_word'])} / {g(d['mid_word_seen_before'])}"
            print(f"| {short(k)} | {f(a)} | {f(b)} |")
        print()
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
    print("Mean KL / fraction KL>1 / fraction KL>5 by baseline top-1 probability")
    bp = list(out[names[0]]["by_base_p"])
    print("| method | " + " | ".join(f"p1 {b} (n={out[names[0]]['by_base_p'][b]['n']})" for b in bp) + " |")
    print("|---|" + "---|" * len(bp))
    for k in names:
        c = out[k]["by_base_p"]
        print(f"| {short(k)} | " + " | ".join(f"{c[b]['kl_mean']:.4f} / {c[b]['frac_kl_gt_1']:.4f} / {c[b]['frac_kl_gt_5']:.4f}" for b in bp) + " |")
    print()
    print("| method | top 5 KL |")
    print("|---|---|")
    for k in names:
        print(f"| {short(k)} | {', '.join(f'{v:.1f}' for v in out[k]['top5_kl'])} |")
    print()
    ev = [k for k in names if "label_kept" in out[k]]
    if ev:
        print("Eviction: label seen earlier / of those, all earlier copies mostly evicted (kept in <25% of layer x heads) / copy hit")
        bins = list(out[ev[0]]["label_kept"])
        print("| method | " + " | ".join(f"KL {b}" for b in bins) + " |")
        print("|---|" + "---|" * len(bins))
        for k in ev:
            c = out[k]["label_kept"]
            f = lambda v: "-" if v is None else f"{v:.2f}"
            print(f"| {short(k)} | " + " | ".join(f"n={c[b]['n']}: {f(c[b]['label_seen'])} / {f(c[b]['label_mostly_evicted'])} / {f(c[b]['copy_hit'])}" for b in bins) + " |")
        print()


def main():
    from transformers import AutoTokenizer

    for path in sys.argv[1:]:
        m, ids, F, base, meth = load(path)
        # results/raw/<group>/tails_X.pt -> tails_<group>_X so control runs
        # do not overwrite the main summary
        p = Path(path)
        group = "" if p.parent.name == "raw" else p.parent.name + "_"
        tag = group + p.stem.removeprefix("tails_")
        tok = AutoTokenizer.from_pretrained(m["model"])
        out = summary(m, ids, F, base, meth, tok)
        out["_meta"] = m
        (R / f"tails_{tag}.json").write_text(json.dumps(out, indent=1))
        (R / f"tails_examples_{tag}.txt").write_text(examples(m, ids, F, base, meth, tok))
        print(f"## {tag} ({m['samples']} samples x {m['cont']} tokens)\n")
        md_tables(out)


if __name__ == "__main__":
    main()
