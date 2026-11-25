"""Token by token KL evaluation, for eviction that keeps going during decoding.

kl.py scores the whole continuation in one teacher forced forward on a cache
that was compressed once after prefill. Here the continuation is fed one
token at a time, so a method can look at the attention of every new query
and evict as it goes, the way H2O / StreamingLLM run at inference time.

All rows of one sample run together as one batch: row 0 is the full cache
(the baseline), the other rows are methods. The physical cache keeps every
token; evicted slots are hidden with a -inf bias per layer and KV head
(scoring.KEY_BIAS), which gives the same attention output as dropping them.
Memory is counted from the kept slots.

Row specs are the eviction specs of methods.py. Without `decode=1` the row is
prefill only: the method picks tokens once after prefill and every new token
is kept, so the cache grows from `budget` to `budget + cont`. With
`decode=1` the cache is held at `budget` tokens per KV head at every step:

- streaming: sinks + the most recent tokens (a rolling window)
- h2o: accumulated attention from prefill plus every decode query; the
  lowest scoring token outside the recent window is evicted
- snapkv: attention from the last `window` queries (sliding, max pooled);
  at the first decode steps the window still holds prefill queries, which
  are approximated by their average (the prefill recorder only keeps sums)

    python -m kvlab.eval.decode --model Qwen/Qwen2.5-7B --context 2048 \\
        --rows h2o:budget=512 h2o:budget=512,decode=1
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from kvlab.caches import scoring
from kvlab.caches.methods import parse
from kvlab.caches.pyramid import keep_mask
from kvlab.eval.kl import git_commit, load_text, make_samples, pick_device, run_method
from kvlab.metrics.divergence import summarize, token_kl, token_nll


class Row:
    """State of one batch row: its keep mask per layer and its scores."""

    def __init__(self, spec, n_layers, S, T, device):
        self.spec = spec
        self.method = parse(spec) if spec != "full" else None
        p = self.method.params if self.method else {}
        self.decode = bool(p.get("decode"))
        self.kind = spec.split(":")[0]
        self.budget = p.get("budget")
        self.sinks = p.get("sinks", 4)
        self.recent = p.get("recent", (self.budget or 0) // 2)
        self.window = p.get("window", 32)
        self.kernel = p.get("kernel", 7)
        self.keep = {}
        self.acc = {}
        self.ring = {}
        self.kept_tokens = []  # per step, averaged over layers and heads

    def init(self, layer, k, v, scores, S_max):
        B, H, S, D = k.shape
        keep = torch.ones(H, S_max, dtype=torch.bool, device=k.device)
        if self.method is not None:
            _, _, idx = self.method.apply(layer, k, v, {"ctx_len": S, **scores})
            keep[:, :S] = keep_mask(idx, (1, H, S), k.device)[0]
        self.keep[layer] = keep
        if self.decode and self.kind == "h2o":
            a = torch.zeros(H, S_max, device=k.device)
            a[:, :S] = scores["acc"][layer][0]
            self.acc[layer] = a
        if self.decode and self.kind == "snapkv":
            ring = torch.zeros(self.window, H, S_max, device=k.device)
            ring[:, :, :S] = scores["obs"][layer][0] / self.window
            self.ring[layer] = [ring, 0]

    def step(self, layer, probs, L):
        """probs [H, L]: attention of the newest query (position L-1)."""
        if not self.decode:
            return
        keep = self.keep[layer]
        b = self.budget
        if self.kind == "streaming":
            keep[:, self.sinks : max(self.sinks, L - (b - self.sinks))] = False
            return
        n_kept = keep[:, :L].sum(-1)
        if self.kind == "h2o":
            a = self.acc[layer]
            a[:, :L] += probs
            score = a[:, :L].clone()
            protect = L - self.recent
        elif self.kind == "snapkv":
            ring, i = self.ring[layer]
            ring[i, :, :L] = probs
            ring[i, :, L:] = 0
            self.ring[layer][1] = (i + 1) % self.window
            score = ring[:, :, :L].sum(0)
            if self.kernel > 1:
                score = torch.nn.functional.max_pool1d(score.unsqueeze(1), self.kernel, stride=1,
                                                       padding=self.kernel // 2).squeeze(1)
            protect = L - self.window
        else:
            raise ValueError(f"no decode rule for {self.kind}")
        cand = keep[:, :L].clone()
        cand[:, max(protect, 0) :] = False
        score = score.masked_fill(~cand, float("inf"))
        drop = score.argmin(-1)  # [H]
        over = (n_kept > b) & cand.any(-1)
        # no .nonzero() here, it would sync with the GPU for every row and layer
        cur = keep.gather(1, drop[:, None])
        keep.scatter_(1, drop[:, None], cur & ~over[:, None])


@torch.no_grad()
def run_sample(model, ids, ctx_len, T, specs, device):
    ctx = ids[:, :ctx_len]
    cont = ids[0, ctx_len : ctx_len + T]
    labels = ids[0, ctx_len + 1 : ctx_len + T + 1]
    rec = scoring.Recorder(window=32, accumulate=True)
    with scoring.recording(rec):
        pre = model(input_ids=ctx, use_cache=True)
    cache = pre.cache
    scores = {"obs": rec.obs, "acc": rec.acc}
    n_layers = len(cache.layers)
    S_max = ctx_len + T
    rows = [Row("full", n_layers, ctx_len, T, device)] + [Row(s, n_layers, ctx_len, T, device) for s in specs]
    B = len(rows)

    # reference: the same continuation in one batched forward (kl.py style)
    batch_logits, _, _ = run_method(model, cache, parse("identity"), cont.view(1, -1), ctx_len, device)

    for i, layer in enumerate(cache.layers):
        for r in rows:
            r.init(i, layer.keys, layer.values, scores, S_max)
        layer.keys = layer.keys.repeat(B, 1, 1, 1)
        layer.values = layer.values.repeat(B, 1, 1, 1)
    keep = {i: torch.stack([r.keep[i] for r in rows]) for i in range(n_layers)}
    for bi, r in enumerate(rows):  # rows work on views into the stacked masks
        for i in range(n_layers):
            r.keep[i] = keep[i][bi]

    probs = {}

    def hook(layer_idx, p):
        probs[layer_idx] = p

    # per step stats, so the [B, T, vocab] logits never have to be kept
    kl, agree, nll, floor = [], [], [], []
    scoring.KEY_BIAS.clear()
    scoring.KEY_BIAS.update(keep)
    scoring.DECODE_HOOK = hook
    try:
        for t in range(T):
            L = ctx_len + t + 1
            kept = torch.stack([keep[i][:, :, :L].sum((1, 2)) for i in range(n_layers)]).sum(0)
            H = keep[0].shape[1]
            for r, c in zip(rows, (kept.float() / (n_layers * H)).tolist()):
                r.kept_tokens.append(c)
            out = model(
                input_ids=cont[t].view(1, 1).expand(B, 1),
                cache=cache,
                position_ids=torch.full((B, 1), ctx_len + t, device=device),
                cache_position=torch.tensor([ctx_len + t], device=device),
                attention_mask=torch.ones(B, L, dtype=torch.long, device=device),
                use_cache=True,
            )
            lg = out.logits[:, -1].float()  # [B, V]
            kl.append(token_kl(lg[:1].expand_as(lg), lg))
            agree.append(lg.argmax(-1) == lg[0].argmax())
            nll.append(token_nll(lg, labels[t].expand(B)))
            floor.append(token_kl(batch_logits[t].float(), lg[0]))
            for i in range(n_layers):
                for bi, r in enumerate(rows):
                    r.step(i, probs[i][bi], L)
    finally:
        scoring.DECODE_HOOK = None
        scoring.KEY_BIAS.clear()
    kl, agree, nll = (torch.stack(x, 1).cpu() for x in (kl, agree, nll))  # [B, T]
    stats = {}
    for bi, r in enumerate(rows):
        stats[r.spec] = {
            "kl": kl[bi],
            "agree": agree[bi],
            "nll_base": nll[0],
            "nll_test": nll[bi],
            "kept": torch.tensor(r.kept_tokens),
        }
    return stats, torch.stack(floor).cpu()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--rows", nargs="+", required=True)
    ap.add_argument("--dataset", default="pg19")
    ap.add_argument("--context", type=int, default=2048)
    ap.add_argument("--cont", type=int, default=256)
    ap.add_argument("--samples", type=int, default=16)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default="results")
    args = ap.parse_args(argv)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = pick_device(args.device)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=getattr(torch, args.dtype), attn_implementation="kvlab")
    model = model.to(device).eval()
    samples = make_samples(tok, load_text(args.dataset), args.context + args.cont + 1, args.samples)

    acc = {}
    floors = []
    t0 = time.time()
    for n, s in enumerate(samples):
        st, floor = run_sample(model, s.to(device).unsqueeze(0), args.context, args.cont, args.rows, device)
        floors.append(floor)
        for k, v in st.items():
            acc.setdefault(k, []).append(v)
        print(f"sample {n + 1}/{len(samples)} done, {time.time() - t0:.0f}s", flush=True)

    results = []
    for spec, stats in acc.items():
        row = {"method": spec, **summarize(stats)}
        kept = torch.stack([s["kept"] for s in stats]).mean(0)  # [T]
        row["kept_start"] = kept[0].item()
        row["kept_mean"] = kept.mean().item()
        row["kept_peak"] = kept.max().item()
        # mean kept slots over the continuation, as a fraction of the full
        # cache at the same step
        full = torch.arange(args.context + 1, args.context + args.cont + 1).float()
        row["kv_bytes_ratio"] = (kept / full).mean().item()
        row["kl_by_pos"] = torch.stack([s["kl"] for s in stats]).mean(0).tolist()
        results.append(row)
        print(
            f"{spec:40s} kl_mean={row['kl_mean']:.5f} p99={row['kl_p99']:.4f} max={row['kl_max']:.3f} "
            f"top1={row['top1_agree']:.4f} kept {row['kept_start']:.0f}->{kept[-1]:.0f} mem={row['kv_bytes_ratio']:.3f}"
        )
    fl = torch.cat(floors)
    print(f"step vs batch baseline: kl_mean={fl.mean():.2e} max={fl.max():.2e}")
    meta = {
        "model": args.model, "dataset": args.dataset, "context": args.context, "cont": args.cont,
        "samples": len(samples), "dtype": args.dtype, "device": device,
        "gpu": torch.cuda.get_device_name() if device == "cuda" else "",
        "commit": git_commit(), "seconds": round(time.time() - t0, 1),
        "mode": "decode", "step_vs_batch_kl_mean": fl.mean().item(), "step_vs_batch_kl_max": fl.max().item(),
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    name = f"decode_{args.model.split('/')[-1]}_{args.dataset}_c{args.context}_{int(time.time())}.json"
    (out / name).write_text(json.dumps({"meta": meta, "results": results}, indent=1))
    print(f"wrote {out / name}")


if __name__ == "__main__":
    main()
