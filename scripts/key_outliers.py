"""How are the K and V channels shaped, and what does quantization do to them?

Per layer we report:

- chan_ratio: largest per channel abs max over the median channel
- const: for the largest channel, |mean| / std across tokens. A big value
  means the channel is close to a constant offset.
- eff_err_*: quantization error measured only on the part of the key that
  changes across tokens. For a fixed query, adding the same vector to every
  key shifts all q.k scores equally and softmax ignores that, so what matters
  is the error after removing the per channel mean over tokens:
      ||center(Q(k) - k)|| / ||center(k)||
  for per token int4 (g32), per channel int4 (KIVI style) and Hadamard +
  per token int4.

    python scripts/key_outliers.py --model Qwen/Qwen2.5-7B
"""

import argparse
import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from kvlab.caches.methods import fake_quant, hadamard
from kvlab.eval.kl import load_text, pick_device

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen2.5-7B")
ap.add_argument("--tokens", type=int, default=2048)
ap.add_argument("--every", type=int, default=1, help="print every n-th layer")
ap.add_argument("--device-map", default=None, help="e.g. auto, for models that need several GPUs")
args = ap.parse_args()

dev = pick_device(None)
tok = AutoTokenizer.from_pretrained(args.model)
if args.device_map:
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map=args.device_map).eval()
else:
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to(dev).eval()
attn0 = model.model.layers[0].self_attn
k_bias = getattr(getattr(attn0, "k_proj", None), "bias", None) is not None
qk_norm = hasattr(attn0, "k_norm")
ids = tok(load_text("pg19")[:200_000], return_tensors="pt").input_ids[:, : args.tokens].to(dev)
with torch.no_grad():
    cache = model(input_ids=ids, use_cache=True).cache


def center(x):
    return x - x.mean(-2, keepdim=True)


def eff_err(k, kq):
    return (center(kq - k).norm() / center(k).norm()).item()


print(f"{args.model}: k_proj bias={k_bias} qk_norm={qk_norm}")
rows = []
for i, layer in enumerate(cache.layers):
    row = {"layer": i}
    for name, t in (("k", layer.keys), ("v", layer.values)):
        x = t[0].float()  # [H, S, D]
        ch = x.abs().amax(1)  # [H, D]
        row[f"{name}_chan_ratio_max"] = (ch.amax(-1) / ch.median(-1).values).max().item()
        row[f"{name}_absmax"] = ch.max().item()
        h, d = divmod(ch.argmax().item(), ch.shape[-1])
        c = x[h, :, d]
        row[f"{name}_top_const"] = (c.mean().abs() / c.std().clamp(min=1e-6)).item()
    k = layer.keys.float()
    row["eff_err_tok4"] = eff_err(k, fake_quant(k, 4, -1, 32))
    row["eff_err_chan4"] = eff_err(k, fake_quant(k, 4, -2, 32))
    H = hadamard(k.shape[-1], k.device)
    row["eff_err_had4"] = eff_err(k, fake_quant(k @ H, 4, -1, 32) @ H.T)
    rows.append(row)
    if i % args.every == 0 or i == len(cache.layers) - 1:
        print(
            f"L{i:02d} K ratio {row['k_chan_ratio_max']:6.1f} absmax {row['k_absmax']:6.1f} "
            f"const {row['k_top_const']:6.1f} | eff err tok4 {row['eff_err_tok4']:.3f} "
            f"chan4 {row['eff_err_chan4']:.3f} had4 {row['eff_err_had4']:.3f}"
        )

out = Path("results") / f"outliers_{args.model.split('/')[-1]}_{int(time.time())}.json"
out.parent.mkdir(exist_ok=True)
meta = {"model": args.model, "tokens": args.tokens, "k_bias": k_bias, "qk_norm": qk_norm}
out.write_text(json.dumps({**meta, "layers": rows}, indent=1))
print("wrote", out)
