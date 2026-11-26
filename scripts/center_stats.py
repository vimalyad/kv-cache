"""const_stat (max over channels of |mean| / std across tokens) per layer and
KV head, for K and V, on a few prefill samples. Used to pick the center=auto
threshold.

    python scripts/center_stats.py --model Qwen/Qwen2.5-7B
"""

import argparse
import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from kvlab.caches.methods import const_stat
from kvlab.eval.kl import load_text, make_samples, pick_device

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen2.5-7B")
ap.add_argument("--datasets", nargs="+", default=["pg19", "wikitext", "code"])
ap.add_argument("--context", type=int, default=2048)
ap.add_argument("--samples", type=int, default=16)
args = ap.parse_args()

dev = pick_device(None)
tok = AutoTokenizer.from_pretrained(args.model)
model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to(dev).eval()
attn0 = model.model.layers[0].self_attn
out = {"model": args.model, "context": args.context, "samples": args.samples,
       "k_bias": getattr(getattr(attn0, "k_proj", None), "bias", None) is not None,
       "v_bias": getattr(getattr(attn0, "v_proj", None), "bias", None) is not None, "data": {}}
for ds in args.datasets:
    samples = make_samples(tok, load_text(ds), args.context, args.samples, spread=True)
    st = {"k": [], "v": [], "k_nosink": [], "v_nosink": []}  # [sample][layer][head]
    for s in samples:
        with torch.no_grad():
            cache = model(input_ids=s[None].to(dev), use_cache=True).cache
        for name, attr in (("k", "keys"), ("v", "values")):
            st[name].append([const_stat(getattr(l, attr))[0].tolist() for l in cache.layers])
            # without the first 4 tokens (attention sinks often have odd values)
            st[f"{name}_nosink"].append([const_stat(getattr(l, attr)[..., 4:, :])[0].tolist() for l in cache.layers])
    out["data"][ds] = st
    k = torch.tensor(st["k"])  # [S, L, H]
    print(f"{args.model} {ds}: K max over heads, median over samples, per layer:")
    print(" ", [round(x) for x in k.amax(-1).median(0).values.tolist()])
    print("  V:", [round(x, 1) for x in torch.tensor(st["v"]).amax(-1).median(0).values.tolist()])
p = Path("results") / f"center_stats_{args.model.split('/')[-1]}_{int(time.time())}.json"
p.parent.mkdir(exist_ok=True)
p.write_text(json.dumps(out))
print(f"wrote {p}")
