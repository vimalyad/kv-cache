"""Low rank KV cache (Palu style, arXiv 2407.21118).

Each layer's keys and values are split into groups of `group` KV heads. For a
group, the concatenated head vectors (dim g*D) are projected onto a rank r
basis, and only the r dim latent is cached. At attention time the latent is
multiplied back up. Palu gets the basis from an SVD of the (whitened) K/V
projection weights. Here it comes straight from calibration data: the top
eigenvectors of K^T K over calibration tokens. With whitening, Palu's
weight SVD and this data PCA target the same thing (the rank r subspace with
the lowest reconstruction error on the data), and the data version needs no
access to the weights.

Keys and RoPE. The HF cache holds post-RoPE keys. RoPE rotates each token by
a position dependent angle, which spreads a low dim pre-RoPE subspace over
many more dims (different for each position), so post-RoPE keys are much less
low rank. Palu caches the pre-RoPE latent and applies RoPE after the
reconstruction. We do the same: RoPE is an orthogonal rotation per position,
so we undo it exactly on the cached keys (positions 0..S-1 after prefill),
project, reconstruct and rotate again. rope=post skips this and does PCA on
post-RoPE keys, for comparison. For Qwen3 the pre-RoPE key is the output of
k_norm, not k_proj; undoing RoPE gives exactly that.

Spec: lowrank:kr=0.5,vr=0.5,group=4,rope=pre,alloc=uniform,bits=16

- kr / vr: rank as a fraction of the full dim (1 = untouched)
- group: KV heads per group (0 = all heads of the layer)
- alloc: uniform (same rank everywhere), energy (ranks per layer and group
  chosen greedily to minimize the summed relative reconstruction error on
  the calibration data, K and V budgets kept separate), joint (same, but K
  and V share one budget)
- bits: quantize the latent per token in groups of 32 (asymmetric, fp16
  scale and zero). center=1 subtracts the per channel mean first. had=1
  rotates each group of 32 latent dims with a Hadamard matrix first.
- sinks=n: keep the first n tokens exact (they are attention sinks with
  unusual K/V, see the findings doc)
- exact=n: also keep the n tokens with the largest accumulated attention
  exact (needs the prefill scores)
- pc=1: PCA on the centered data (covariance instead of K^T K). The
  calibration mean is subtracted before projecting and added back after,
  so it acts like a bias on the projection. Without it the first component
  of a k_proj bias model is mostly the constant channel, which also throws
  off alloc=energy.

Memory: latent bytes plus the reconstruction basis (g*D x r, fp16) for every
group. The basis is really a weight, shared by every sequence in a batch, and
Palu fuses it into the projections. We still count one copy in
kv_bytes_ratio (conservative, batch 1), and report the latent only number as
kv_bytes_ratio_nobasis.
"""

from __future__ import annotations

import torch

from kvlab.caches.methods import Method, fake_quant, hadamard

# calibration statistics, shared by every low rank method on the same model
_GRAM: dict = {}


def rope_cos_sin(model, positions: torch.Tensor, device, dtype=torch.float32):
    rot = model.model.rotary_emb
    x = torch.zeros(1, device=device, dtype=dtype)
    cos, sin = rot(x, positions.view(1, -1).to(device))
    return cos.float(), sin.float()  # [1, S, D]


def _rotate_half(x):
    a, b = x.chunk(2, dim=-1)
    return torch.cat([-b, a], dim=-1)


def apply_rope(k, cos, sin):
    # k [B, H, S, D]; cos/sin [1, S, D]
    c, s = cos.unsqueeze(1), sin.unsqueeze(1)
    return k * c + _rotate_half(k) * s


def undo_rope(k, cos, sin):
    """Inverse of apply_rope. cos^2 + sin^2 is 1 unless the rope type scales
    both (attention_scaling), so divide by it to stay exact."""
    c, s = cos.unsqueeze(1), sin.unsqueeze(1)
    return (k * c - _rotate_half(k) * s) / (c * c + s * s)


@torch.no_grad()
def gram_stats(model, calib: torch.Tensor, device, skip: int = 0) -> dict:
    """Per layer K^T K (pre and post RoPE) and V^T V over calibration tokens,
    with the KV heads concatenated: [layer] -> [Hkv*D, Hkv*D] float64.
    The first `skip` tokens of every sequence are left out (attention sinks,
    which have huge, atypical K/V and would pull the mean and the top
    components towards themselves)."""
    key = (id(model), calib.shape, int(calib[0, :8].sum()), skip)
    if key in _GRAM:
        return _GRAM[key]
    st = {"kpre": {}, "kpost": {}, "v": {}, "sum": {}, "n": 0}
    L = calib.shape[1]
    cos, sin = rope_cos_sin(model, torch.arange(L), device)
    for seq in calib:
        out = model(input_ids=seq.view(1, -1).to(device), use_cache=True)
        for i, layer in enumerate(out.cache.layers):
            k = layer.keys.float()
            v = layer.values.float()
            for name, x in (("kpost", k), ("kpre", undo_rope(k, cos, sin)), ("v", v)):
                flat = x[0, :, skip:].permute(1, 0, 2).reshape(L - skip, -1).double()  # [S, Hkv*D]
                g = flat.T @ flat
                st[name][i] = st[name].get(i, 0) + g
                st["sum"][(name, i)] = st["sum"].get((name, i), 0) + flat.sum(0)
        st["n"] += L - skip
        del out
    _GRAM[key] = st
    return st


def _groups(n_heads: int, group: int):
    g = n_heads if group in (0, None) else min(group, n_heads)
    return [(h, h + g) for h in range(0, n_heads, g)]


def allocate(spectra: list[torch.Tensor], budget: int, step: int, floor: int) -> list[int]:
    """Greedy rank allocation. spectra are eigenvalues (descending) of each
    block. Add `step` dims at a time to the block whose relative residual
    energy drops the most, until the total rank hits `budget`. The gains are
    non increasing per block (sorted eigenvalues), so greedy is optimal for
    the summed relative error."""
    gains = []
    for lam in spectra:
        lam = lam.clamp(min=0)
        tot = lam.sum().clamp(min=1e-12)
        chunks = lam[: (len(lam) // step) * step].view(-1, step).sum(-1) / tot
        gains.append(chunks.tolist())
    ranks = [floor] * len(spectra)
    used = sum(ranks)
    pos = [floor // step] * len(spectra)
    import heapq

    heap = [(-gains[i][pos[i]], i) for i in range(len(spectra)) if pos[i] < len(gains[i])]
    heapq.heapify(heap)
    while used + step <= budget and heap:
        _, i = heapq.heappop(heap)
        ranks[i] += step
        used += step
        pos[i] += 1
        if pos[i] < len(gains[i]):
            heapq.heappush(heap, (-gains[i][pos[i]], i))
    return ranks


class LowRank(Method):
    needs_calibration = True

    def __post_init__(self):
        p = self.params
        self.kr = float(p.get("kr", p.get("ratio", 0.5)))
        self.vr = float(p.get("vr", p.get("ratio", 0.5)))
        self.group = int(p.get("group", 4))
        self.rope = p.get("rope", "pre")
        self.alloc = p.get("alloc", "uniform")
        self.bits = int(p.get("bits", 16))
        self.step = int(p.get("step", 32 if self.bits < 16 else 16))
        self.pc = bool(p.get("pc", 0))
        self.sinks = int(p.get("sinks", 0))
        # exact=n: also keep the n tokens with the most accumulated attention
        # exact (secondary sinks, e.g. the first "." or newline on Mistral)
        self.exact = int(p.get("exact", 0))
        self.needs_scores = self.needs_acc = self.exact > 0
        self.bases = None  # (kind, layer) -> list of [gD, r] float32 per group
        self.latent_bytes: dict = {}
        self.basis_bytes: dict = {}
        self.ranks: dict = {}
        self._last = None

    # ------------------------------------------------------------ calibration
    def calibrate(self, model, calib, device):
        # calib_skip defaults to the number of exact sink tokens: those are
        # never projected, so the basis should not be fitted to them
        st = gram_stats(model, calib, device, int(self.params.get("calib_skip", self.sinks)))
        self.model = model
        cfg = model.config
        D = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
        Hkv = cfg.num_key_value_heads
        groups = _groups(Hkv, self.group)
        kname = "kpre" if self.rope == "pre" else "kpost"
        eig = {}
        self.means = {}
        for kind, name in (("k", kname), ("v", "v")):
            for layer, G in st[name].items():
                mu_all = st["sum"][(name, layer)] / st["n"]
                for gi, (a, b) in enumerate(groups):
                    sub = G[a * D : b * D, a * D : b * D]
                    if self.pc:
                        # PCA of the token varying part; the mean (a fixed
                        # vector, like a bias) is added back after reconstruction
                        mu = mu_all[a * D : b * D]
                        sub = sub / st["n"] - torch.outer(mu, mu)
                        self.means[(kind, layer, gi)] = mu.float()
                    lam, vec = torch.linalg.eigh(sub)
                    eig[(kind, layer, gi)] = (lam.flip(0).float(), vec.flip(1).float())
        dims = {key: e[0].numel() for key, e in eig.items()}
        frac = {"k": self.kr, "v": self.vr}
        ranks = {}
        if self.alloc == "uniform":
            for key, n in dims.items():
                f = frac[key[0]]
                ranks[key] = n if f >= 1 else max(1, int(round(f * n)))
        else:
            pools = [["k"], ["v"]] if self.alloc == "energy" else [["k", "v"]]
            for kinds in pools:
                keys = [k for k in eig if k[0] in kinds]
                if all(frac[k] >= 1 for k in kinds):
                    for k in keys:
                        ranks[k] = dims[k]
                    continue
                budget = int(round(sum(frac[k[0]] * dims[k] for k in keys)))
                r = allocate([eig[k][0] for k in keys], budget, self.step, self.step)
                ranks.update(zip(keys, r))
        self.bases = {}
        for (kind, layer, gi), (lam, vec) in eig.items():
            r = ranks[(kind, layer, gi)]
            self.bases.setdefault((kind, layer), []).append(None if r >= dims[(kind, layer, gi)] else vec[:, :r].contiguous())
            self.ranks[(kind, layer, gi)] = r
        self.groups = groups
        self.D = D

    # ------------------------------------------------------------------ apply
    def _quant_latent(self, z):
        # z [S, r] float. Per token groups of 32 along the latent dim.
        if self.bits >= 16:
            return z
        g = 32
        r = z.shape[-1]
        H = None
        if self.params.get("had") and r % g == 0:
            H = hadamard(g, z.device)
            z = (z.view(-1, r // g, g) @ H).view_as(z)
        mu = z.mean(0, keepdim=True) if self.params.get("center") else 0
        zq = fake_quant(z - mu, self.bits, -1, g) + mu
        if H is not None:
            zq = (zq.view(-1, r // g, g) @ H.T).view_as(zq)
        return zq

    def _latent_cost(self, S, r):
        if self.bits >= 16:
            return S * r * 2
        groups = -(-r // 32)
        c = S * r * self.bits / 8 + S * groups * 4  # fp16 scale + zero per group
        if self.params.get("center"):
            c += r * 2
        return c

    def _project(self, x, layer, kind, cos, sin, exact):
        # x [B, Hkv, S, D] -> reconstructed, same shape and dtype. exact: bool
        # [S], tokens that are stored as they are
        B, H, S, D = x.shape
        xf = x.float()
        if kind == "k" and self.rope == "pre":
            xf = undo_rope(xf, cos, sin)
        out = xf.clone()
        lat, basis = 0.0, 0.0
        n_sink = int(exact.sum())
        for gi, ((a, b), P) in enumerate(zip(self.groups, self.bases[(kind, layer)])):
            if P is None:
                lat += B * (S - n_sink) * (b - a) * D * 2
                continue
            flat = xf[:, a:b].permute(0, 2, 1, 3).reshape(B * S, -1)  # [B*S, gD]
            mu = self.means.get((kind, layer, gi))
            if mu is not None:
                flat = flat - mu
                basis += mu.numel() * 2
            z = (flat @ P).to(x.dtype).float()  # the latent is stored in 16 bit
            z = self._quant_latent(z)
            rec = z @ P.T
            if mu is not None:
                rec = rec + mu
            rec = rec.view(B, S, b - a, D).permute(0, 2, 1, 3)
            out[:, a:b] = rec
            lat += B * self._latent_cost(S - n_sink, P.shape[1])
            basis += P.numel() * 2
        if kind == "k" and self.rope == "pre":
            out = apply_rope(out, cos, sin)
        out = out.to(x.dtype)
        if n_sink:
            # attention sinks stay exact, at full cost
            out[:, :, exact] = x[:, :, exact]
            lat += B * H * n_sink * D * 2
        return out, lat, basis

    def apply(self, layer, k, v, ctx):
        if self.bases is None:
            raise RuntimeError("lowrank needs calibrate() first")
        S = k.shape[-2]
        cos = sin = None
        if self.rope == "pre":
            cos, sin = rope_cos_sin(self.model, torch.arange(S), k.device)
        exact = torch.arange(S, device=k.device) < self.sinks
        if self.exact:
            acc = ctx["acc"][layer][0].sum(0)  # [S], summed over KV heads
            exact[acc.topk(min(self.exact, S)).indices] = True
        k2, kl, kb = self._project(k, layer, "k", cos, sin, exact)
        v2, vl, vb = self._project(v, layer, "v", cos, sin, exact)
        self.latent_bytes[layer] = kl + vl
        self.basis_bytes[layer] = kb + vb
        self._last = layer
        return k2, v2, None

    def bytes_per_layer(self, k, v):
        # called right after apply() for the same layer
        return self.latent_bytes[self._last] + self.basis_bytes[self._last]

    def report(self, full_bytes):
        lat = sum(self.latent_bytes.values())
        kr = [r for (kind, _, _), r in self.ranks.items() if kind == "k"]
        vr = [r for (kind, _, _), r in self.ranks.items() if kind == "v"]
        per_layer = {}
        for (kind, layer, _), r in sorted(self.ranks.items()):
            per_layer.setdefault(kind, {}).setdefault(layer, 0)
            per_layer[kind][layer] += r
        return {
            "kv_bytes_ratio_nobasis": lat / full_bytes,
            "basis_bytes": sum(self.basis_bytes.values()),
            "rank_k_mean": sum(kr) / len(kr),
            "rank_v_mean": sum(vr) / len(vr),
            "ranks_by_layer": {k: list(d.values()) for k, d in per_layer.items()},
        }
