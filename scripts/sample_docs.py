"""Which PG-19 book each KL sample comes from, per tokenizer.

kvlab.eval.kl joins the first 20 PG-19 test books and cuts the token stream
into chunks, so several samples come from the same book. For CIs that
resample whole books we need the book of every sample. Tokenizer only, no
model.

    python scripts/sample_docs.py --models Qwen/Qwen2.5-7B ... --samples 128
"""

import argparse
import bisect
import json
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--length", type=int, default=2048 + 256 + 1)
    ap.add_argument("--samples", type=int, default=128)
    ap.add_argument("--out", default="results/sample_docs_pg19.json")
    a = ap.parse_args()

    books = load_dataset("emozilla/pg19-test", split="test")["text"][:20]
    text = "\n\n".join(books)  # same as kvlab.eval.kl.load_text("pg19")
    starts, c = [], 0
    for b in books:
        starts.append(c)
        c += len(b) + 2
    out = {}
    for m in a.models:
        tok = AutoTokenizer.from_pretrained(m)
        enc = tok(text, return_offsets_mapping=True)
        offs = enc["offset_mapping"]
        total = len(enc["input_ids"]) // a.length
        n = min(a.samples, total)
        spread = torch.linspace(0, total - 1, n).round().long().tolist()

        def book(chunk):
            # first token with a real character span at or after the chunk start
            i = chunk * a.length
            while offs[i][1] == 0:
                i += 1
            return bisect.bisect_right(starts, offs[i][0]) - 1

        out[m.split("/")[-1]] = {
            "length": a.length,
            "default": [book(i) for i in range(n)],
            "spread": [book(i) for i in spread],
        }
        print(m, "default books", sorted(set(out[m.split("/")[-1]]["default"])), "spread books", len(set(out[m.split("/")[-1]]["spread"])))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out))


if __name__ == "__main__":
    main()
