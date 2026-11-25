"""Where does low rank reconstruction error sit? Relative error per token
position bucket and per layer, for keys (pre-RoPE) and values."""

import argparse
import json

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from kvlab.caches.lowrank import rope_cos_sin, undo_rope
from kvlab.caches.methods import parse
from kvlab.eval.kl import calib_samples, load_text, make_samples

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen2.5-7B")
ap.add_argument("--specs", nargs="+", default=["lowrank:kr=0.5,vr=0.5", "lowrank:kr=0.5,vr=0.5,pc=1"])
a = ap.parse_args()
tok = AutoTokenizer.from_pretrained(a.model)
model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="kvlab").cuda().eval()
text = load_text("pg19")
samples = make_samples(tok, text, 2049, 4)
calib = calib_samples(tok, text, 2048, 16, samples.numel())
out = {}
with torch.no_grad():
    caches = [model(input_ids=s[:2048].view(1, -1).cuda(), use_cache=True).cache for s in samples]
    cos, sin = rope_cos_sin(model, torch.arange(2048), "cuda")
    for spec in a.specs:
        m = parse(spec)
        m.calibrate(model, calib, "cuda")
        rows = []
        for i in range(len(caches[0].layers)):
            e = {"k_first4": 0, "k_rest": 0, "v_first4": 0, "v_rest": 0, "knorm_first4": 0, "knorm_rest": 0,
                 "vnorm_first4": 0, "vnorm_rest": 0}
            for c in caches:
                k, v = c.layers[i].keys, c.layers[i].values
                k2, v2, _ = m.apply(i, k, v, {})
                kp, kp2 = undo_rope(k.float(), cos, sin), undo_rope(k2.float(), cos, sin)
                for name, x, y in (("k", kp, kp2), ("v", v.float(), v2.float())):
                    err = (y - x).norm(dim=-1) / x.norm(dim=-1).clamp(min=1e-6)  # [1, H, S]
                    e[f"{name}_first4"] += err[..., :4].mean().item() / len(caches)
                    e[f"{name}_rest"] += err[..., 4:].mean().item() / len(caches)
                    n = x.norm(dim=-1)
                    e[f"{name}norm_first4"] += n[..., :4].mean().item() / len(caches)
                    e[f"{name}norm_rest"] += n[..., 4:].mean().item() / len(caches)
            rows.append(e)
        out[spec] = rows
        avg = {k: sum(r[k] for r in rows) / len(rows) for k in rows[0]}
        print(spec, {k: round(v, 3) for k, v in avg.items()})
        print("  layer0", {k: round(v, 3) for k, v in rows[0].items()})
        print("  last  ", {k: round(v, 3) for k, v in rows[-1].items()})
json.dump(out, open(f"results/lowrank_diag_{a.model.split('/')[-1]}.json", "w"), indent=1)
