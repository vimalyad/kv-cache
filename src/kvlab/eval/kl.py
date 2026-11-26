"""Teacher forced KL evaluation of KV cache methods.

For each sample: prefill `context` tokens with a normal cache, then score the
next `cont` tokens twice, once on the untouched cache (baseline) and once on
the cache after a method was applied. Compare the two sets of logits.

    python -m kvlab.eval.kl --model Qwen/Qwen2.5-0.5B --methods int8 kivi2 streaming:budget=256
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import json
import platform
import subprocess
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from kvlab.caches import scoring
from kvlab.caches.methods import parse
from kvlab.metrics.divergence import per_sample, summarize, token_stats


def pick_device(name: str | None) -> str:
    if name:
        return name
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_text(dataset: str) -> str:
    from datasets import load_dataset

    if dataset == "wikitext":
        ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")
        return "".join(ds["text"])
    if dataset == "pg19":
        ds = load_dataset("emozilla/pg19-test", split="test")
        return "\n\n".join(ds["text"][:20])
    if dataset == "code":
        # python files from GitHub, the validation split of codeparrot-clean
        ds = load_dataset("codeparrot/codeparrot-clean-valid", split="train", streaming=True)
        parts, n = [], 0
        for row in ds:
            parts.append(row["content"])
            n += len(row["content"])
            if n > 6_000_000:
                break
        return "\n\n".join(parts)
    raise ValueError(dataset)


def make_samples(tok, text: str, length: int, n: int, spread: bool = False) -> torch.Tensor:
    """n chunks of `length` tokens. By default the first n chunks of the text;
    with spread=True, n chunks evenly spaced over the whole text (so samples
    come from more documents)."""
    ids = tok(text, return_tensors="pt").input_ids[0]
    total = len(ids) // length
    chunks = ids[: total * length].view(total, length)
    n = min(n, total)
    if not spread:
        return chunks[:n]
    return chunks[torch.linspace(0, total - 1, n).round().long()]


def _layer_set(spec, n):
    if spec is None:
        return None
    return {int(x) % n for x in str(spec).split("+")}


@torch.no_grad()
def run_method(model, cache, method, cont_ids, ctx_len, device, scores=None):
    """Apply `method` to a copy of `cache` and return logits for `cont_ids`."""
    cache = copy.deepcopy(cache)
    scoring.KEY_BIAS.clear()  # methods that mask slots set this in apply()
    kv_len = ctx_len
    nbytes = 0.0
    # only=L / skip=L restrict a (non evicting) method to some layers. Several
    # layers are joined with "+" (skip=0+27). Negative numbers count from the end.
    n_layers = len(cache.layers)
    only, skip = _layer_set(method.params.get("only"), n_layers), _layer_set(method.params.get("skip"), n_layers)
    for i, layer in enumerate(cache.layers):
        if not method.evicts and ((only is not None and i not in only) or (skip is not None and i in skip)):
            nbytes += (layer.keys.numel() + layer.values.numel()) * layer.keys.element_size()
            continue
        k, v, idx = method.apply(i, layer.keys, layer.values, {"ctx_len": ctx_len, **(scores or {})})
        layer.keys, layer.values = k, v
        nbytes += method.bytes_per_layer(k, v)
        kv_len = k.shape[-2]
    T = cont_ids.shape[-1]
    pos = torch.arange(ctx_len, ctx_len + T, device=device).unsqueeze(0)
    mask = torch.ones(1, kv_len + T, dtype=torch.long, device=device)
    out = model(
        input_ids=cont_ids,
        cache=cache,
        position_ids=pos,
        cache_position=torch.arange(kv_len, kv_len + T, device=device),
        attention_mask=mask,
        use_cache=True,
    )
    scoring.KEY_BIAS.clear()
    return out.logits[0], nbytes, kv_len


def calib_samples(tok, text: str, length: int, n: int, reserved: int) -> torch.Tensor:
    """Calibration sequences taken from the end of the text, so they never
    overlap the first `reserved` tokens used for evaluation."""
    ids = tok(text, return_tensors="pt").input_ids[0]
    start = len(ids) - n * length
    if start < reserved:
        raise ValueError(f"not enough text for calibration: {len(ids)} tokens, {reserved} reserved")
    return ids[start:].view(n, length)


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        # remote boxes get the code without .git; box.py sync writes this file
        p = Path("COMMIT")
        return p.read_text().strip() if p.exists() else "unknown"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--methods", nargs="+", default=["identity", "int8", "int4", "kivi2"])
    ap.add_argument("--dataset", default="wikitext")
    ap.add_argument("--context", type=int, default=1024)
    ap.add_argument("--cont", type=int, default=256)
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default="results")
    ap.add_argument("--calib-samples", type=int, default=16)
    ap.add_argument("--calib-len", type=int, default=2048)
    ap.add_argument("--spread", action="store_true", help="spread samples evenly over the dataset text")
    ap.add_argument("--device-map", default=None, help="e.g. auto: split the model over several GPUs")
    args = ap.parse_args(argv)

    device = pick_device(args.device)
    dtype = getattr(torch, args.dtype)
    tok = AutoTokenizer.from_pretrained(args.model)
    if args.device_map:
        # weights spread over the GPUs; inputs go to the first one
        model = AutoModelForCausalLM.from_pretrained(
            args.model, dtype=dtype, attn_implementation="kvlab", device_map=args.device_map
        ).eval()
    else:
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype, attn_implementation="kvlab")
        model = model.to(device).eval()

    methods = [parse(m) for m in args.methods]
    text = load_text(args.dataset)
    samples = make_samples(tok, text, args.context + args.cont + 1, args.samples, args.spread)
    calib_meta = None
    if any(getattr(m, "needs_calibration", False) for m in methods):
        # methods with a learned basis (low rank) fit it on separate text
        if args.spread:
            # spread samples reach the end of the text, where calibration comes from
            raise SystemExit("--spread cannot be combined with calibrated methods (would overlap)")
        calib = calib_samples(tok, text, args.calib_len, args.calib_samples, samples.numel())
        for m in methods:
            if getattr(m, "needs_calibration", False):
                m.calibrate(model, calib, device)
        calib_meta = {"samples": args.calib_samples, "len": args.calib_len, "source": f"{args.dataset} tail"}

    acc = {m.name: {"stats": [], "bytes": 0.0, "kv_len": 0} for m in methods}
    full_bytes = 0.0
    t0 = time.time()
    for s in samples:
        s = s.to(device).unsqueeze(0)
        ctx = s[:, : args.context]
        cont = s[:, args.context : args.context + args.cont]
        labels = s[0, args.context + 1 : args.context + args.cont + 1]

        rec = scoring.Recorder(window=32, accumulate=any(m.name.startswith("h2o") or "policy=score" in m.name or getattr(m, "needs_acc", False) for m in methods))
        need = any(m.needs_scores for m in methods)
        with torch.no_grad(), scoring.recording(rec) if need else contextlib.nullcontext():
            pre = model(input_ids=ctx, use_cache=True)
        cache = pre.cache
        scores = {"obs": rec.obs, "acc": rec.acc}
        full_bytes = sum((l.keys.numel() + l.values.numel()) * l.keys.element_size() for l in cache.layers)

        base, _, _ = run_method(model, cache, parse("identity"), cont, args.context, device)
        for m in methods:
            test, nb, kv_len = run_method(model, cache, m, cont, args.context, device, scores)
            a = acc[m.name]
            a["stats"].append(token_stats(base, test, labels))
            a["bytes"], a["kv_len"] = nb, kv_len

    results = []
    for m in methods:
        a = acc[m.name]
        row = {"method": m.name, **summarize(a["stats"])}
        row["kv_bytes_ratio"] = a["bytes"] / full_bytes
        row["kv_len"] = a["kv_len"]
        if hasattr(m, "report"):
            # extra per method numbers (e.g. bytes without the low rank basis)
            row.update(m.report(full_bytes))
        # mean KL as a function of position in the continuation
        row["kl_by_pos"] = torch.stack([st["kl"] for st in a["stats"]]).mean(0).tolist()
        # per sample summaries, for bootstrap CIs (kvlab.metrics.stats)
        row["per_sample"] = per_sample(a["stats"])
        results.append(row)
        print(
            f"{m.name:40s} kl_mean={row['kl_mean']:.5f} p99={row['kl_p99']:.4f} "
            f"max={row['kl_max']:.3f} top1={row['top1_agree']:.4f} "
            f"ppl {row['ppl_base']:.3f}->{row['ppl_test']:.3f} mem={row['kv_bytes_ratio']:.3f}"
        )

    meta = {
        "model": args.model,
        "dataset": args.dataset,
        "context": args.context,
        "cont": args.cont,
        "samples": len(samples),
        "spread": args.spread,
        "dtype": args.dtype,
        "device": device,
        "gpu": torch.cuda.get_device_name() if device == "cuda" else platform.processor(),
        "commit": git_commit(),
        "seconds": round(time.time() - t0, 1),
        "calib": calib_meta,
        "device_map": args.device_map,
        "n_gpus": torch.cuda.device_count() if device == "cuda" else 0,
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    name = f"kl_{args.model.split('/')[-1]}_{args.dataset}_c{args.context}_{int(time.time())}.json"
    (out / name).write_text(json.dumps({"meta": meta, "results": results}, indent=1))
    print(f"wrote {out / name}")


if __name__ == "__main__":
    main()
