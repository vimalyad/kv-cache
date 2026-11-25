"""Why does centered PCA break low rank values on Mistral? Per sample KL for
plain vs centered PCA, and for the worst samples the tokens with the largest
value reconstruction error (position, text, norm)."""

import argparse
import json

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from kvlab.caches.methods import parse
from kvlab.eval.kl import calib_samples, load_text, make_samples, run_method
from kvlab.metrics.divergence import token_kl

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="mistralai/Mistral-7B-v0.3")
ap.add_argument("--samples", type=int, default=64)
a = ap.parse_args()
tok = AutoTokenizer.from_pretrained(a.model)
model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="kvlab").cuda().eval()
text = load_text("pg19")
samples = make_samples(tok, text, 2048 + 257, a.samples)
calib = calib_samples(tok, text, 2048, 16, samples.numel())
specs = {"plain": "lowrank:kr=1,vr=0.5,sinks=4", "centered": "lowrank:kr=1,vr=0.5,sinks=4,pc=1"}
meths = {k: parse(v) for k, v in specs.items()}
for m in meths.values():
    m.calibrate(model, calib, "cuda")
out = {"per_sample": [], "worst": []}
with torch.no_grad():
    for n, s in enumerate(samples):
        s = s.cuda().unsqueeze(0)
        cache = model(input_ids=s[:, :2048], use_cache=True).cache
        cont = s[:, 2048:2304]
        base, _, _ = run_method(model, cache, parse("identity"), cont, 2048, "cuda")
        row = {"i": n}
        for k, m in meths.items():
            lg, _, _ = run_method(model, cache, m, cont, 2048, "cuda")
            row[k] = token_kl(base, lg).mean().item()
        out["per_sample"].append(row)
        if row["centered"] > 0.3 and len(out["worst"]) < 4:
            # tokens with the largest relative value error, summed over layers
            errs = {k: torch.zeros(2048, device="cuda") for k in meths}
            norms = torch.zeros(2048, device="cuda")
            for li, layer in enumerate(cache.layers):
                v = layer.values.float()
                for k, m in meths.items():
                    _, v2, _ = m.apply(li, layer.keys, layer.values, {})
                    errs[k] += ((v2.float() - v).norm(dim=-1) / v.norm(dim=-1).clamp(min=1e-6)).mean((0, 1))
                norms += v.norm(dim=-1).mean((0, 1))
            top = errs["centered"].topk(8).indices.tolist()
            out["worst"].append({
                "sample": n, **row,
                "tokens": [{"pos": p, "text": tok.decode(s[0, p : p + 1]), "v_norm": norms[p].item() / len(cache.layers),
                            "err_centered": errs["centered"][p].item() / len(cache.layers),
                            "err_plain": errs["plain"][p].item() / len(cache.layers)} for p in top],
                "median_err": {k: e.median().item() / len(cache.layers) for k, e in errs.items()},
                "median_v_norm": norms.median().item() / len(cache.layers),
            })
        print(row, flush=True)
for w in out["worst"]:
    print(json.dumps(w, indent=1))
json.dump(out, open(f"results/lowrank_outliers_{a.model.split('/')[-1]}.json", "w"), indent=1)
print("=== diag done")
