"""Passkey retrieval (needle in a haystack) under compressed KV caches.

A random 6 digit passkey is stated once at some depth of PG-19 filler text.
The question comes at the end, the model answers greedily and we check if the
number it gives is the passkey. The method is applied once to the prefilled
prompt cache (see common.py).

    python -m kvlab.eval.needle --model Qwen/Qwen2.5-7B-Instruct --lengths 4096 8192 \
        --methods identity int4 snapkv:budget=0.25
"""

from __future__ import annotations

import argparse
import json
import random
import re
import time
from pathlib import Path

import torch

from kvlab.eval import common
from kvlab.eval.kl import load_text, pick_device
from kvlab.metrics.divergence import token_kl

INTRO = (
    "There is a passkey hidden somewhere in the text below. Find it and remember it, "
    "I will ask you about it at the end.\n\n"
)
QUESTION = "\n\nWhat is the passkey mentioned in the text above? Answer with the number only."
PREFIX = "The passkey is"


def needle_sentence(key: str) -> str:
    return f" The passkey is {key}. Remember it: the passkey is {key}. "


def insert_at_depth(filler: str, needle: str, depth: float) -> str:
    """Put `needle` at the first sentence end after `depth` of the filler."""
    cut = int(len(filler) * depth)
    m = re.search(r"[.!?]\s", filler[cut:])
    if m:
        cut += m.end() - 1
    return filler[:cut] + needle + filler[cut:]


def build_prompt(tok, filler_ids: list[int], key: str, depth: float, length: int) -> list[int]:
    """Prompt ids of about `length` tokens with the passkey at `depth`."""
    overhead = len(common.chat_ids(tok, INTRO + needle_sentence(key) + QUESTION, PREFIX))
    filler = tok.decode(filler_ids[: max(0, length - overhead)])
    return common.chat_ids(tok, INTRO + insert_at_depth(filler, needle_sentence(key), depth) + QUESTION, PREFIX)


def extract_number(text: str) -> str | None:
    m = re.search(r"\d+", text.replace(",", ""))
    return m.group(0) if m else None


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--methods", nargs="+", default=["identity", "int4", "kivi2", "snapkv:budget=0.25"])
    ap.add_argument("--lengths", nargs="+", type=int, default=[4096, 8192])
    ap.add_argument("--depths", nargs="+", type=float, default=[0.1, 0.3, 0.5, 0.7, 0.9])
    ap.add_argument("--trials", type=int, default=6, help="prompts per (length, depth)")
    ap.add_argument("--max-new", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default="results")
    args = ap.parse_args(argv)

    device = pick_device(args.device)
    tok, model = common.load_model(args.model, device, args.dtype)
    stops = common.stop_ids(tok)
    need_scores, need_acc = common.needs(args.methods)
    if "identity" not in args.methods:
        args.methods = ["identity"] + args.methods

    text_ids = tok(load_text("pg19")).input_ids
    rng = random.Random(args.seed)
    rows = []
    t0 = time.time()
    for L in args.lengths:
        for d in args.depths:
            for trial in range(args.trials):
                key = str(rng.randint(100000, 999999))
                off = rng.randint(0, len(text_ids) - L - 1)
                ids = build_prompt(tok, text_ids[off : off + L], key, d, L)
                ids = torch.tensor([ids], device=device)
                pre = common.prefill(model, ids, need_scores, need_acc)
                base_logits = None
                for spec in args.methods:
                    m = common.resolve(spec, pre.ctx_len)
                    cache, kv_len, nb, full = common.compress(pre.cache, m, pre.ctx_len, pre.scores)
                    out, first = common.greedy(model, cache, kv_len, pre.ctx_len, pre.last, args.max_new, stops)
                    del cache
                    if spec == "identity":
                        base_logits = first
                    ans = tok.decode(out)
                    rows.append({
                        "method": spec, "length": L, "prompt_len": ids.shape[1], "depth": d, "trial": trial,
                        "key": key, "answer": ans, "correct": extract_number(ans) == key,
                        "first_kl": token_kl(base_logits, first).item(), "kv_len": kv_len, "mem": nb / full,
                    })
                print(f"L={L} d={d} t={trial} " + " ".join(
                    f"{r['method'].split(':')[0]}={int(r['correct'])}" for r in rows[-len(args.methods):]
                ), flush=True)

    summary = summarize(rows, args.methods)
    for s in summary:
        print(f"{s['method']:40s} acc={s['acc']:.3f} " + " ".join(f"{k}={v:.2f}" for k, v in s["by_length"].items()))
    m = common.meta(args, device)
    m["seconds"] = round(time.time() - t0, 1)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    name = f"needle_{args.model.split('/')[-1]}_{int(time.time())}.json"
    (out / name).write_text(json.dumps({"meta": m, "summary": summary, "rows": rows}, indent=1))
    print(f"wrote {out / name}")


def summarize(rows, methods):
    out = []
    for spec in methods:
        rs = [r for r in rows if r["method"] == spec]
        if not rs:
            continue
        acc = lambda xs: sum(r["correct"] for r in xs) / max(1, len(xs))
        out.append({
            "method": spec,
            "n": len(rs),
            "acc": acc(rs),
            "first_kl_mean": sum(r["first_kl"] for r in rs) / len(rs),
            "mem": sum(r["mem"] for r in rs) / len(rs),
            "by_length": {str(L): acc([r for r in rs if r["length"] == L]) for L in sorted({r["length"] for r in rs})},
            "by_depth": {str(d): acc([r for r in rs if r["depth"] == d]) for d in sorted({r["depth"] for r in rs})},
            "by_cell": {f"{L}/{d}": acc([r for r in rs if r["length"] == L and r["depth"] == d])
                        for L in sorted({r["length"] for r in rs}) for d in sorted({r["depth"] for r in rs})},
        })
    return out


if __name__ == "__main__":
    main()
