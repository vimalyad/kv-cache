"""Download model weights (and the eval datasets) ahead of the runs.

Writes <cache>/.kvlab_ready/<org>__<name> when a model is complete, so a
sweep can wait for it while earlier models are already running.

    python scripts/prefetch_models.py Qwen/Qwen2.5-14B Qwen/Qwen2.5-32B
"""

import argparse
import os
import time
from pathlib import Path

from huggingface_hub import constants, snapshot_download

ap = argparse.ArgumentParser()
ap.add_argument("models", nargs="+")
ap.add_argument("--datasets", action="store_true", help="also cache pg19 and wikitext first")
a = ap.parse_args()

ready = Path(constants.HF_HUB_CACHE) / ".kvlab_ready"
ready.mkdir(parents=True, exist_ok=True)

if a.datasets:
    from kvlab.eval.kl import load_text

    for ds in ("pg19", "wikitext"):
        t = time.time()
        load_text(ds)
        print(f"dataset {ds} cached in {time.time() - t:.0f}s", flush=True)
    (ready / "datasets").touch()

for m in a.models:
    t = time.time()
    # only the HF format shards; some repos also ship a consolidated copy
    snapshot_download(
        m,
        allow_patterns=["*.json", "*.txt", "*.model", "tokenizer*", "model*.safetensors"],
        max_workers=16,
    )
    (ready / m.replace("/", "__")).touch()
    print(f"{m} ready in {time.time() - t:.0f}s, disk free {os.statvfs('/').f_bavail * os.statvfs('/').f_frsize / 1e9:.0f} GB", flush=True)
print("=== prefetch done")
