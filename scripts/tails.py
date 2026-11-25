"""Dump per token data for a few methods, to study the heavy KL tail.

Same setup and samples as kvlab.eval.kl (teacher forced, prefill once,
baseline vs method on the same continuation), but instead of summary stats
it saves, for every scored token: baseline entropy / top-k / NLL, and per
method KL, top-k, NLL and (for eviction) which context positions survived.

    python scripts/tails.py --model Qwen/Qwen3-8B --context 8192 --samples 64 \
        --methods kivi4 kivi2 h2o:budget=2048

Output goes to results/raw/tails_<model>_c<ctx>.pt (gitignored). Use
scripts/tails_report.py to turn it into tables.
"""

from __future__ import annotations

import argparse
import contextlib
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from kvlab.analysis.tails import keep_fraction, logit_stats, pair_stats, record_indices
from kvlab.caches import scoring
from kvlab.caches.methods import parse
from kvlab.eval.kl import git_commit, load_text, make_samples, pick_device, run_method


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--methods", nargs="+", default=["kivi2"])
    ap.add_argument("--dataset", default="pg19")
    ap.add_argument("--context", type=int, default=1024)
    ap.add_argument("--cont", type=int, default=256)
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--skip", type=int, default=0, help="skip the first N samples (to get fresh text)")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default="results/raw")
    args = ap.parse_args(argv)

    device = pick_device(args.device)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=getattr(torch, args.dtype), attn_implementation="kvlab")
    model = model.to(device).eval()
    cfg = model.config
    n_layers = cfg.num_hidden_layers
    n_kv = getattr(cfg, "num_key_value_heads", cfg.num_attention_heads)

    methods = [parse(m) for m in args.methods]
    stores = {m.name: record_indices(m) for m in methods if m.evicts}
    samples = make_samples(tok, load_text(args.dataset), args.context + args.cont + 1, args.skip + args.samples)[args.skip :]

    base_rows, rows = [], {m.name: [] for m in methods}
    t0 = time.time()
    for n, s in enumerate(samples):
        s = s.to(device).unsqueeze(0)
        ctx = s[:, : args.context]
        cont = s[:, args.context : args.context + args.cont]
        labels = s[0, args.context + 1 : args.context + args.cont + 1]

        need = any(m.needs_scores for m in methods)
        rec = scoring.Recorder(window=32, accumulate=any(m.name.startswith("h2o") for m in methods))
        with torch.no_grad(), scoring.recording(rec) if need else contextlib.nullcontext():
            cache = model(input_ids=ctx, use_cache=True).cache
        scores = {"obs": rec.obs, "acc": rec.acc}

        base, _, _ = run_method(model, cache, parse("identity"), cont, args.context, device)
        base_rows.append(logit_stats(base, labels))
        for m in methods:
            if m.name in stores:
                stores[m.name].clear()
            test, _, _ = run_method(model, cache, m, cont, args.context, device, scores)
            r = {**pair_stats(base, test), **logit_stats(test, labels)}
            if m.name in stores:
                r["keep"] = keep_fraction(stores[m.name], args.context, n_layers, n_kv).half()
            rows[m.name].append(r)
        del cache, scores, rec
        print(f"sample {n + 1}/{len(samples)} {time.time() - t0:.0f}s", flush=True)

    stack = lambda lst: {k: torch.stack([d[k] for d in lst]) for k in lst[0]}
    data = {
        "meta": {
            "model": args.model,
            "dataset": args.dataset,
            "context": args.context,
            "cont": args.cont,
            "samples": len(samples),
            "skip": args.skip,
            "commit": git_commit(),
            "gpu": torch.cuda.get_device_name() if device == "cuda" else device,
            "seconds": round(time.time() - t0, 1),
        },
        "ids": samples.int(),
        "base": stack(base_rows),
        "methods": {k: stack(v) for k, v in rows.items()},
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    suffix = f"_skip{args.skip}" if args.skip else ""
    path = out / f"tails_{args.model.split('/')[-1]}_c{args.context}{suffix}.pt"
    torch.save(data, path)
    for k, v in data["methods"].items():
        kl = v["kl"].double()
        print(f"{k:45s} mean={kl.mean():.4f} max={kl.max():.2f} n>1={(kl > 1).sum().item()} n>5={(kl > 5).sum().item()}")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
