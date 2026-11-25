"""PyramidKV (arXiv 2406.02069): per layer eviction budgets, large for the
low layers and shrinking linearly towards the top.

HF uses one attention mask for all layers, so the layers cannot simply hold
different numbers of tokens. Instead every layer keeps its full physical
cache and the evicted slots get a -inf bias inside the "kvlab" attention
function (scoring.KEY_BIAS). That gives exactly the same attention output as
physically dropping them. Memory is counted from the kept slots only.

Within a layer the tokens are chosen like SnapKV (select=snap, the default,
which is what the paper does) or like H2O (select=h2o). The budget schedule
follows the reference implementation: with B the average budget and w the
always kept window, the selected part goes from (B-w)*2 - (B-w)/beta at layer
0 down to (B-w)/beta at the last layer. beta=1 gives the same budget in every
layer, which must reproduce SnapKV / H2O exactly.

    pyramid:budget=512,beta=20,window=32,select=snap
"""

from __future__ import annotations

import torch

from kvlab.caches import scoring
from kvlab.caches.methods import H2O, Method, SnapKV


def pyramid_budgets(budget: int, window: int, n_layers: int, beta: float, seq_len: int) -> list[int]:
    """Number of selected (non window) tokens per layer."""
    base = budget - window
    lo = int(base // beta)
    hi = base * 2 - lo
    if hi >= seq_len - window:
        hi = seq_len - window
        lo = base * 2 - hi
    steps = (hi - lo) // max(1, n_layers - 1)
    return [hi - i * steps for i in range(n_layers)]


def keep_mask(idx, shape, device) -> torch.Tensor:
    """idx from an eviction method ([S'] or [B, H, S']) -> bool [B, H, S]."""
    B, H, S = shape
    keep = torch.zeros(B, H, S, dtype=torch.bool, device=device)
    if idx is None:
        keep[:] = True
    elif idx.dim() == 1:
        keep[..., idx] = True
    else:
        keep.scatter_(2, idx, True)
    return keep


class PyramidKV(Method):
    needs_scores = True

    def __post_init__(self):
        p = self.params
        self.select = p.get("select", "snap")
        self.beta = float(p.get("beta", 20))
        self.budget = int(p["budget"])
        self.window = int(p.get("window", 32) if self.select == "snap" else p.get("recent", self.budget // 2))
        self.needs_acc = self.select == "h2o"
        self.kept: dict[int, int] = {}

    def apply(self, layer, k, v, ctx):
        B, H, S, D = k.shape
        n_layers = len(ctx["obs"]) if self.select == "snap" else len(ctx["acc"])
        sel = pyramid_budgets(self.budget, self.window, n_layers, self.beta, S)[layer]
        if self.select == "snap":
            inner = SnapKV(params={"budget": sel + self.window, "window": self.window,
                                   "kernel": self.params.get("kernel", 7)})
        else:
            inner = H2O(params={"budget": sel + self.window, "recent": self.window})
        _, _, idx = inner.apply(layer, k, v, ctx)
        keep = keep_mask(idx, (B, H, S), k.device)
        scoring.KEY_BIAS[layer] = keep
        self.kept[layer] = int(keep[0, 0].sum())
        self._last = layer
        return k, v, None

    def bytes_per_layer(self, k, v):
        B, H, S, D = k.shape
        return 2 * B * H * self.kept[self._last] * D * k.element_size()

    def report(self, full_bytes):
        return {"kept_by_layer": [self.kept[i] for i in sorted(self.kept)]}
