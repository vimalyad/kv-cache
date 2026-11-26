"""Size of the k_proj bias per layer, read straight from the checkpoint
(no model load). For each layer: the largest |bias| entry and its ratio to
the median |bias| entry.

    python scripts/kbias_stats.py Qwen/Qwen2.5-7B Qwen/Qwen2.5-14B
"""

import json
import re
import sys
import time
from pathlib import Path

from huggingface_hub import hf_hub_download
from safetensors import safe_open

out = {}
for model in sys.argv[1:]:
    try:
        idx = json.load(open(hf_hub_download(model, "model.safetensors.index.json")))["weight_map"]
    except Exception:  # small models ship a single file
        with safe_open(hf_hub_download(model, "model.safetensors"), "pt") as fh:
            idx = {k: "model.safetensors" for k in fh.keys()}
    keys = sorted((int(re.search(r"layers\.(\d+)\.", k).group(1)), k, f) for k, f in idx.items() if k.endswith("k_proj.bias"))
    rows = []
    for layer, k, f in keys:
        with safe_open(hf_hub_download(model, f), "pt") as fh:
            b = fh.get_tensor(k).float().abs()
        rows.append({"layer": layer, "absmax": b.max().item(), "max_over_median": (b.max() / b.median().clamp(min=1e-6)).item()})
    out[model] = rows
    s = " ".join(f"L{r['layer']}:{r['absmax']:.0f}" for r in rows[:3] + rows[-2:])
    print(f"{model}: {len(rows)} layers with k bias, absmax {s}", flush=True)
p = Path("results") / f"kbias_{int(time.time())}.json"
p.parent.mkdir(exist_ok=True)
p.write_text(json.dumps(out, indent=1))
print("wrote", p)
