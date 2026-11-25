"""Tools for looking at the heavy KL tail: which tokens blow up and why.

Two halves:

- collection (runs next to the model): per token stats that are cheap to
  keep (entropy, top-k, NLL, KL, ...) and, for eviction methods, which
  context positions survived.
- analysis (runs on the saved dump, no model needed): copy / induction
  features from the token ids, tail shares, overlap between methods.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from kvlab.caches.methods import KIVI, REGISTRY, fake_quant

# ----------------------------------------------------------------- collection


@torch.no_grad()
def logit_stats(logits: torch.Tensor, labels: torch.Tensor, k: int = 3) -> dict:
    """Per position summary of one set of logits [T, V]."""
    lp = F.log_softmax(logits.float(), dim=-1)
    p = lp.exp()
    top = lp.topk(k, dim=-1)
    return {
        "entropy": -(p * lp).sum(-1).cpu(),
        "top_ids": top.indices.int().cpu(),
        "top_p": top.values.exp().cpu(),
        "nll": -lp.gather(-1, labels[:, None])[:, 0].cpu(),
    }


@torch.no_grad()
def pair_stats(base_logits: torch.Tensor, test_logits: torch.Tensor) -> dict:
    """Things that need both distributions."""
    lp = F.log_softmax(base_logits.float(), dim=-1)
    lq = F.log_softmax(test_logits.float(), dim=-1)
    kl = (lp.exp() * (lp - lq)).sum(-1).clamp(min=0)
    b1 = lp.argmax(-1)
    return {
        "kl": kl.cpu(),
        # probability the method gives to the baseline's top-1 token
        "p_test_of_base_top1": lq.gather(-1, b1[:, None])[:, 0].exp().cpu(),
    }


def keep_fraction(idx_by_layer: dict, ctx_len: int, n_layers: int, n_heads: int) -> torch.Tensor:
    """Fraction of (layer, kv head) pairs that kept each context position.

    idx_by_layer maps layer -> the index tensor an eviction method returned:
    either [b] (same for all heads) or [B, H, b]. Layers that returned None
    kept everything."""
    count = torch.zeros(ctx_len)
    for i in range(n_layers):
        idx = idx_by_layer.get(i)
        if idx is None:
            count += n_heads
            continue
        idx = idx.long().cpu()
        if idx.ndim == 1:
            c = torch.zeros(ctx_len)
            c[idx] = 1.0
            count += c * n_heads
        else:
            flat = idx.reshape(-1, idx.shape[-1])
            for row in flat:
                count[row] += 1.0
    return count / (n_layers * n_heads)


def record_indices(method):
    """Wrap method.apply so the eviction indices it returns are kept, per
    layer, in the returned dict. The caller clears it per sample."""
    store: dict = {}
    orig = method.apply

    def apply(layer, k, v, ctx):
        out = orig(layer, k, v, ctx)
        store[layer] = out[2]
        return out

    method.apply = apply
    return store


class KIVIParts(KIVI):
    """KIVI with separate key / value bits and optional full precision sinks,
    to take the KIVI tail apart.

        kivix:kbits=4,vbits=16,sinks=0   keys only
        kivix:kbits=16,vbits=4           values only
        kivix:bits=4,sinks=32            first 32 tokens kept in bf16
    """

    def apply(self, layer, k, v, ctx):
        bits = self.params.get("bits", 2)
        kb, vb = self.params.get("kbits", bits), self.params.get("vbits", bits)
        g = self.params.get("group", 32)
        r = self.params.get("residual", 128)
        s = self.params.get("sinks", 0)
        S = k.shape[-2]
        q_len = max(0, ((S - r - s) // g) * g)
        if q_len == 0:
            return k, v, None
        sl = slice(s, s + q_len)
        kq = fake_quant(k[..., sl, :], kb, dim=-2, group=g)
        vq = fake_quant(v[..., sl, :], vb, dim=-1, group=g if g <= v.shape[-1] else None)
        k = torch.cat([k[..., :s, :], kq, k[..., s + q_len :, :]], dim=-2)
        v = torch.cat([v[..., :s, :], vq, v[..., s + q_len :, :]], dim=-2)
        return k, v, None


class Noise(KIVI):
    """Gaussian noise instead of quantization, as a control: does an
    unstructured perturbation of the same size hit the same tokens?

        noise:scale=0.05,target=k,seed=0

    Noise std is `scale` times the per channel std over tokens (per head),
    so scale=0.1 is roughly the error of 4 bit per channel keys. The last
    `residual` tokens are left alone, as in KIVI.
    """

    def apply(self, layer, k, v, ctx):
        scale = float(self.params.get("scale", 0.05))
        target = str(self.params.get("target", "k"))
        r = self.params.get("residual", 128)
        g = torch.Generator(device="cpu").manual_seed(int(self.params.get("seed", 0)) * 1000 + layer)
        S = k.shape[-2]
        n = max(0, S - r)

        def noisy(x):
            xf = x.float()
            std = xf[..., :n, :].std(-2, keepdim=True)
            eps = torch.randn(xf[..., :n, :].shape, generator=g).to(x.device)
            out = xf.clone()
            out[..., :n, :] += scale * std * eps
            return out.to(x.dtype)

        if n == 0:
            return k, v, None
        return (noisy(k) if "k" in target else k), (noisy(v) if "v" in target else v), None


REGISTRY.setdefault("kivix", KIVIParts)
REGISTRY.setdefault("noise", Noise)


# ------------------------------------------------------------------- analysis


def copy_features(ids: np.ndarray, start: int, T: int, max_match: int = 64) -> dict:
    """Copy / induction features for the T predictions starting at `start`.

    Prediction t is made at position j = start + t (current token ids[j]) for
    the label ids[j + 1]. For each j we look for the earlier position i < j
    whose left context matches the left context of j for the most tokens
    (ids[i - m] == ids[j - m] for m = 0..L-1). That is what an induction head
    would latch onto, and ids[i + 1] is the token it would copy.

    Returns arrays of length T:
      match_len   L for the best earlier match (0 if ids[j] never appeared)
      match_pos   i for that match (-1 if none)
      copy_hit    ids[i + 1] == label
      label_seen  the label appeared anywhere before j + 1
      label_dist  distance from j + 1 back to the latest earlier occurrence
                  of the label (-1 if none)
    """
    ids = np.asarray(ids)
    out = {k: np.full(T, -1, dtype=np.int64) for k in ("match_len", "match_pos", "label_dist")}
    out["match_len"][:] = 0
    out["copy_hit"] = np.zeros(T, dtype=bool)
    out["label_seen"] = np.zeros(T, dtype=bool)
    # positions of each token id, built once
    order = np.argsort(ids, kind="stable")
    uniq, first = np.unique(ids[order], return_index=True)
    bounds = dict(zip(uniq.tolist(), np.split(order, first[1:])))
    for t in range(T):
        j = start + t
        lab = ids[j + 1]
        pl = bounds[int(lab)]
        prev = pl[pl < j + 1]
        if len(prev):
            out["label_seen"][t] = True
            out["label_dist"][t] = j + 1 - prev[-1]
        cand = bounds[int(ids[j])]
        cand = cand[cand < j]
        if not len(cand):
            continue
        L = np.ones(len(cand), dtype=np.int64)
        alive = np.ones(len(cand), dtype=bool)
        for m in range(1, max_match):
            ok = alive & (cand - m >= 0)
            if not ok.any():
                break
            same = np.zeros(len(cand), dtype=bool)
            same[ok] = ids[cand[ok] - m] == ids[j - m]
            alive = same
            L += alive
        # longest match, ties broken by the most recent one
        best = np.lexsort((cand, L))[-1]
        i = cand[best]
        out["match_len"][t] = L[best]
        out["match_pos"][t] = i
        out["copy_hit"][t] = ids[i + 1] == lab
    return out


def tail_share(kl: np.ndarray, fracs=(0.001, 0.01, 0.1)) -> dict:
    """Share of the total KL carried by the top `f` fraction of tokens."""
    kl = np.sort(np.asarray(kl, dtype=np.float64))[::-1]
    tot = kl.sum()
    res = {}
    for f in fracs:
        n = max(1, int(round(f * len(kl))))
        res[f"top{f * 100:g}%"] = float(kl[:n].sum() / tot) if tot > 0 else 0.0
    return res


def topk_overlap(a: np.ndarray, b: np.ndarray, k: int) -> float:
    """|top-k(a) & top-k(b)| / k, over flattened token positions."""
    ta = set(np.argsort(-np.asarray(a).ravel())[:k].tolist())
    tb = set(np.argsort(-np.asarray(b).ravel())[:k].tolist())
    return len(ta & tb) / k


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra = np.argsort(np.argsort(np.asarray(a).ravel())).astype(np.float64)
    rb = np.argsort(np.argsort(np.asarray(b).ravel())).astype(np.float64)
    return float(np.corrcoef(ra, rb)[0, 1])
