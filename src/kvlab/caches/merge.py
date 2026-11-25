"""KV merging instead of dropping (D2O / CaM style).

Tokens are chosen like H2O (accumulated attention + a recent window). Each
evicted token is then folded into the kept token whose key is most similar
(cosine of the mean centered keys, per KV head), if the similarity is at
least `thr`. Two ways to fold:

- mode=avg (close to D2O): kept key and value become the attention weighted
  average of the kept token and everything merged into it. Weights are the
  accumulated attention scores from prefill.
- mode=bias: keys stay as they are. The value becomes the plain mean of the
  cluster, and the slot gets a logit bias of log(n), n = cluster size. If the
  merged keys were identical to the kept one this reproduces their total
  attention weight and their summed values exactly; it is the cheapest
  correction that keeps the attention mass of the evicted tokens instead of
  handing it to the survivors. The bias is applied through
  scoring.KEY_BIAS.

    merge:budget=512,recent=256,mode=avg,thr=0.0
"""

from __future__ import annotations

import torch

from kvlab.caches import scoring
from kvlab.caches.methods import H2O, Method, _gather


class Merge(Method):
    evicts = True
    needs_scores = True
    needs_acc = True

    def apply(self, layer, k, v, ctx):
        b = int(self.params["budget"])
        r = int(self.params.get("recent", b // 2))
        mode = self.params.get("mode", "avg")
        thr = float(self.params.get("thr", 0.0))
        B, H, S, D = k.shape
        if S <= b:
            return k, v, None
        _, _, idx = H2O(params={"budget": b, "recent": r}).apply(layer, k, v, ctx)
        keep = torch.zeros(B, H, S, dtype=torch.bool, device=k.device).scatter_(2, idx, True)
        ev = (~keep).nonzero(as_tuple=False)  # rows of (b, h, s)
        n_ev = S - b
        ev_idx = ev[:, 2].view(B, H, n_ev)
        kk, vk = _gather(k, idx).float(), _gather(v, idx).float()
        ke, ve = _gather(k, ev_idx).float(), _gather(v, ev_idx).float()
        acc = ctx["acc"][layer].float()
        wk = acc.gather(2, idx).clamp(min=1e-6)
        we = acc.gather(2, ev_idx).clamp(min=1e-6)
        # nearest kept token for every evicted one, chunked over evicted tokens
        # cosine on keys minus their per head mean: raw post-RoPE keys share a
        # big common direction (k_proj bias, sinks), so raw cosines are almost
        # all close to 1 and say little about which keys behave alike
        mu = k.float().mean(2, keepdim=True) if self.params.get("center", 1) else 0
        kn = torch.nn.functional.normalize(kk - mu, dim=-1)
        target = torch.empty(B, H, n_ev, dtype=torch.long, device=k.device)
        sim = torch.empty(B, H, n_ev, device=k.device)
        for st in range(0, n_ev, 2048):
            en = torch.nn.functional.normalize(ke[:, :, st : st + 2048] - mu, dim=-1)
            s = en @ kn.transpose(-1, -2)
            sim[:, :, st : st + 2048], target[:, :, st : st + 2048] = s.max(-1)
        ok = (sim >= thr).float()
        if mode == "avg":
            w = we * ok
            num_k = kk * wk.unsqueeze(-1)
            num_v = vk * wk.unsqueeze(-1)
            den = wk.clone()
            num_k.scatter_add_(2, target.unsqueeze(-1).expand(-1, -1, -1, D), ke * w.unsqueeze(-1))
            num_v.scatter_add_(2, target.unsqueeze(-1).expand(-1, -1, -1, D), ve * w.unsqueeze(-1))
            den.scatter_add_(2, target, w)
            k2 = num_k / den.unsqueeze(-1)
            v2 = num_v / den.unsqueeze(-1)
        else:
            cnt = torch.ones(B, H, b, device=k.device)
            cnt.scatter_add_(2, target, ok)
            num_v = vk.clone()
            num_v.scatter_add_(2, target.unsqueeze(-1).expand(-1, -1, -1, D), ve * ok.unsqueeze(-1))
            k2 = kk
            v2 = num_v / cnt.unsqueeze(-1)
            scoring.KEY_BIAS[layer] = cnt.log()
        self.merged_frac = float(ok.mean())
        return k2.to(k.dtype), v2.to(v.dtype), idx

    def bytes_per_layer(self, k, v):
        extra = 0
        if self.params.get("mode", "avg") == "bias":
            extra = k.shape[0] * k.shape[1] * k.shape[2] * 2  # one fp16 bias per slot
        return (k.numel() + v.numel()) * k.element_size() + extra

    def report(self, full_bytes):
        return {"merged_frac": getattr(self, "merged_frac", 0.0)}

