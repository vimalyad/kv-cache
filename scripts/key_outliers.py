"""How uneven are the K and V channels? Prefill some text and, per layer, report
the largest per channel abs max relative to the median channel.

    python scripts/key_outliers.py --model Qwen/Qwen2.5-7B
"""

import argparse
import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from kvlab.eval.kl import load_text, pick_device

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen2.5-7B")
ap.add_argument("--tokens", type=int, default=2048)
args = ap.parse_args()

dev = pick_device(None)
tok = AutoTokenizer.from_pretrained(args.model)
model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to(dev).eval()
ids = tok(load_text("pg19")[:200_000], return_tensors="pt").input_ids[:, : args.tokens].to(dev)
with torch.no_grad():
    cache = model(input_ids=ids, use_cache=True).cache

rows = []
for i, layer in enumerate(cache.layers):
    row = {"layer": i}
    for name, t in (("k", layer.keys), ("v", layer.values)):
        # t [1, H, S, D] -> per channel abs max over tokens, for every head
        ch = t[0].float().abs().amax(1)  # [H, D]
        ratio = ch.amax(-1) / ch.median(-1).values  # per head
        tokmax = t[0].float().abs().amax(-1)  # [H, S] per token abs max
        row[f"{name}_chan_ratio_max"] = ratio.max().item()
        row[f"{name}_chan_ratio_mean"] = ratio.mean().item()
        row[f"{name}_absmax"] = ch.max().item()
        row[f"{name}_tok_absmax_median"] = tokmax.median().item()
    rows.append(row)
    print(
        f"L{i:02d}  K chan max/median {row['k_chan_ratio_max']:7.1f} (mean {row['k_chan_ratio_mean']:6.1f}) "
        f"absmax {row['k_absmax']:7.1f} | V chan max/median {row['v_chan_ratio_max']:6.1f} absmax {row['v_absmax']:6.1f}"
    )

out = Path("results") / f"outliers_{args.model.split('/')[-1]}_{int(time.time())}.json"
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps({"model": args.model, "tokens": args.tokens, "layers": rows}, indent=1))
print("wrote", out)
