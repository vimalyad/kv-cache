"""Is the pipelined restore correct, or does a layer ever run before its K/V
has landed? And is the model forward itself bit for bit repeatable?

Before every run the destination buffers are filled with NaN. If any layer
read its K/V early, the logits would come out NaN (or far off). We also add
an artificial delay in the producer to make a race more likely.

    python scripts/check_pipeline.py --model Qwen/Qwen3-8B --ctx 8192
"""

import argparse
import threading
import time

import torch
from transformers import AutoModelForCausalLM

from kvlab.tiers import codecs
from kvlab.tiers.restore import PinnedSource, Restorer, encode_layer, forward_suffix, pin, resume

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen3-8B")
ap.add_argument("--ctx", type=int, default=8192)
ap.add_argument("--codecs", nargs="+", default=["bf16", "kivi4"])
ap.add_argument("--runs", type=int, default=5)
args = ap.parse_args()

dev = "cuda"
torch.manual_seed(0)
model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to(dev).eval()
cfg = model.config.get_text_config(decoder=True)
L, H = cfg.num_hidden_layers, cfg.num_key_value_heads
D = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
ctx = args.ctx
ids = torch.randint(100, 20000, (1, ctx + 1), device=dev)
with torch.no_grad():
    cache = model(input_ids=ids[:, :ctx], use_cache=True, logits_to_keep=1).cache
suf = ids[:, ctx:]


class SlowSource(PinnedSource):
    def get(self, i):
        time.sleep(0.003)
        return self.payloads[i]


def diff(a, b):
    return (a - b).abs().max().item()


for cname in args.codecs:
    c = codecs.get(cname)
    cpu = [pin(encode_layer(c, l.keys, l.values, 64)) for l in cache.layers]
    r = Restorer(c, L, H, ctx, D, dev)

    def run(mode, src):
        for t in r.k + r.v:
            t.fill_(float("nan"))
        torch.cuda.synchronize()
        out = resume(model, r, src, suf, ctx, pipelined=(mode == "pipelined"))
        torch.cuda.synchronize()
        return out

    base = run("serial", PinnedSource(cpu))
    print(f"{cname}: serial nan={base.isnan().any().item()}")
    for mode, src in [("serial", PinnedSource(cpu)), ("pipelined", PinnedSource(cpu)), ("pipelined", SlowSource(cpu))]:
        ds = [diff(run(mode, src), base) for _ in range(args.runs)]
        print(f"  {mode:9s} {type(src).__name__:12s} max diff vs first serial over {args.runs} runs: {ds}")
    # plain forward twice on the same restored, contiguous cache
    r.run(PinnedSource(cpu))
    r.wait_all()
    a = forward_suffix(model, r.make_cache(model.config), suf, ctx).float()
    b = forward_suffix(model, r.make_cache(model.config), suf, ctx).float()
    print(f"  same cache, forward twice: diff {diff(a, b)}")
    # forward while an unrelated side stream is busy (does concurrency alone change results?)
    s = torch.cuda.Stream()
    x = torch.randn(8192, 8192, device=dev, dtype=torch.bfloat16)
    done = threading.Event()

    def busy():
        with torch.cuda.stream(s):
            for _ in range(50):
                x @ x
        done.set()

    t = threading.Thread(target=busy)
    t.start()
    cc = forward_suffix(model, r.make_cache(model.config), suf, ctx).float()
    t.join()
    torch.cuda.synchronize()
    print(f"  forward with a busy side stream: diff {diff(a, cc)}")
    del r, cpu
    torch.cuda.empty_cache()
print("=== check done")
