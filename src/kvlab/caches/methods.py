"""KV cache methods.

Every method takes the per layer K/V tensors after prefill and returns new ones.
Tensors have shape [batch, kv_heads, seq, head_dim] and are post-RoPE, which is
what the HF cache stores.

Quantization methods return tensors with the same shape (quantize and then
dequantize right away, so the effect on attention is the same as a real low
bit cache without needing custom kernels). Eviction methods return fewer tokens
along the seq dim. For now every layer must keep the same number of tokens,
because HF uses one attention mask for all layers. Per layer budgets
(PyramidKV) need a custom attention function and will come later.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import ClassVar

import torch


# ---------------------------------------------------------------- quant utils

def fake_quant(x: torch.Tensor, bits: int, dim: int, group: int | None = None) -> torch.Tensor:
    """Asymmetric min/max quantization along `dim`, in groups of `group`.

    group=None means one group over the whole dim.
    """
    if bits >= 16:
        return x
    orig_dtype = x.dtype
    x = x.float()
    dim = dim % x.ndim
    n = x.shape[dim]
    g = n if group is None else group
    pad = (-n) % g
    xt = x.movedim(dim, -1)
    if pad:
        # pad with the last value so it does not change min/max of the group
        xt = torch.cat([xt, xt[..., -1:].expand(*xt.shape[:-1], pad)], dim=-1)
    shp = xt.shape
    xg = xt.reshape(*shp[:-1], -1, g)
    mn = xg.amin(-1, keepdim=True)
    mx = xg.amax(-1, keepdim=True)
    levels = 2**bits - 1
    scale = (mx - mn).clamp(min=1e-8) / levels
    q = ((xg - mn) / scale).round().clamp(0, levels)
    out = (q * scale + mn).reshape(shp)
    if pad:
        out = out[..., :n]
    return out.movedim(-1, dim).to(orig_dtype)


_HAD = {}


def hadamard(n: int, device) -> torch.Tensor:
    """Orthonormal Sylvester Hadamard matrix (n must be a power of 2)."""
    if n & (n - 1):
        raise ValueError(f"head_dim {n} is not a power of 2")
    key = (n, str(device))
    if key not in _HAD:
        h = torch.ones(1, 1)
        while h.shape[0] < n:
            h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
        _HAD[key] = (h / n**0.5).to(device)
    return _HAD[key]


# ------------------------------------------------------------------- methods

@dataclass
class Method:
    name: str = "base"
    params: dict = field(default_factory=dict)

    # Class level flags. They must be ClassVar, otherwise the dataclass turns
    # them into __init__ fields and every instance gets the base default.
    # does this method change the number of cached tokens
    evicts: ClassVar[bool] = False
    # does it need attention scores from prefill (see scoring.py)
    needs_scores: ClassVar[bool] = False

    def __post_init__(self):
        # defined here so the dataclass __init__ calls it for subclasses too
        pass

    def apply(self, layer: int, k: torch.Tensor, v: torch.Tensor, ctx: dict):
        return k, v, None

    def bytes_per_layer(self, k: torch.Tensor, v: torch.Tensor) -> float:
        """Approximate storage cost of the compressed layer, in bytes."""
        return (k.numel() + v.numel()) * k.element_size()


class Identity(Method):
    pass


def _centered(fn, x):
    """Quantize x - mean_over_tokens(x) and add the mean back.

    For keys, adding the same vector c to every key a query sees shifts all
    its scores by q.c, and softmax ignores that. So the key mean would not
    even need storing, as long as the same mean is also subtracted from keys
    added later during decoding. For values the output shifts by exactly the
    mean (attention weights sum to 1), so it has to be added back. Here we
    simply store it (one fp16 vector per head per layer, negligible) and add
    it back for both. The point is that the quantizer no longer spends its
    range on a near constant channel (e.g. from a k_proj bias).
    """
    mu = x.float().mean(-2, keepdim=True)
    return (fn((x.float() - mu)) + mu).to(x.dtype)


class PerTokenQuant(Method):
    """Both K and V quantized per token (groups along head_dim).
    center=1 removes the per channel mean over tokens first (see _centered)."""

    def apply(self, layer, k, v, ctx):
        kb = self.params.get("kbits", self.params.get("bits", 8))
        vb = self.params.get("vbits", self.params.get("bits", 8))
        g = self.params.get("group")
        qk = lambda x: fake_quant(x, kb, -1, g)
        qv = lambda x: fake_quant(x, vb, -1, g)
        if self.params.get("center"):
            return _centered(qk, k), _centered(qv, v), None
        return qk(k), qv(v), None

    def bytes_per_layer(self, k, v):
        kb = self.params.get("kbits", self.params.get("bits", 8))
        vb = self.params.get("vbits", self.params.get("bits", 8))
        g = self.params.get("group") or k.shape[-1]
        groups = k.numel() / g
        meta = groups * 2 * 2 * 2  # scale + zero, fp16, for K and V
        return k.numel() * kb / 8 + v.numel() * vb / 8 + meta


class HadamardQuant(PerTokenQuant):
    """Rotate along head_dim with a Hadamard matrix, quantize per token, rotate
    back (QuaRot / TurboQuant style, without the learned or random parts). In a
    real kernel the query would be rotated too and the inverse never applied;
    since H is orthogonal the attention scores come out the same."""

    def apply(self, layer, k, v, ctx):
        H = hadamard(k.shape[-1], k.device).to(torch.float32)
        kr, vr = (k.float() @ H), (v.float() @ H)
        kq, vq, _ = super().apply(layer, kr, vr, ctx)
        return (kq @ H.T).to(k.dtype), (vq @ H.T).to(v.dtype), None


class KIVI(Method):
    """KIVI style: keys per channel, values per token, last `residual` tokens
    kept in full precision. Groups along seq for keys use `group` tokens."""

    def apply(self, layer, k, v, ctx):
        bits = self.params.get("bits", 2)
        g = self.params.get("group", 32)
        r = self.params.get("residual", 128)
        S = k.shape[-2]
        q_len = max(0, ((S - r) // g) * g)  # only full groups get quantized
        if q_len == 0:
            return k, v, None
        kq = fake_quant(k[..., :q_len, :], bits, dim=-2, group=g)
        vq = fake_quant(v[..., :q_len, :], bits, dim=-1, group=g if g <= v.shape[-1] else None)
        k = torch.cat([kq, k[..., q_len:, :]], dim=-2)
        v = torch.cat([vq, v[..., q_len:, :]], dim=-2)
        return k, v, None

    def bytes_per_layer(self, k, v):
        bits = self.params.get("bits", 2)
        r = self.params.get("residual", 128)
        g = self.params.get("group", 32)
        S = k.shape[-2]
        q_len = max(0, ((S - r) // g) * g)
        frac = q_len / S
        es = k.element_size()
        full = (k.numel() + v.numel()) * (1 - frac) * es
        quant = (k.numel() + v.numel()) * frac * bits / 8
        meta = 2 * (k.numel() * frac / g) * 2 * 2
        return full + quant + meta


class Window(Method):
    """Keep only the most recent `budget` tokens."""

    evicts = True

    def apply(self, layer, k, v, ctx):
        b = self.params["budget"]
        S = k.shape[-2]
        if S <= b:
            return k, v, torch.arange(S, device=k.device)
        idx = torch.arange(S - b, S, device=k.device)
        return k[..., idx, :], v[..., idx, :], idx


class StreamingLLM(Method):
    """Attention sinks (first `sinks` tokens) plus a recent window, `budget`
    tokens total."""

    evicts = True

    def apply(self, layer, k, v, ctx):
        b = self.params["budget"]
        s = self.params.get("sinks", 4)
        S = k.shape[-2]
        if S <= b:
            return k, v, torch.arange(S, device=k.device)
        idx = torch.cat([torch.arange(s), torch.arange(S - (b - s), S)]).to(k.device)
        return k[..., idx, :], v[..., idx, :], idx


def _gather(x, idx):
    # x [B, H, S, D], idx [B, H, b] -> [B, H, b, D]
    return x.gather(2, idx.unsqueeze(-1).expand(*idx.shape, x.shape[-1]))


class SnapKV(Method):
    """SnapKV: score tokens by the attention they get from the last `window`
    prompt queries, smooth with max pooling, keep the top ones per KV head plus
    the window itself. `budget` tokens total."""

    evicts = True
    needs_scores = True

    def apply(self, layer, k, v, ctx):
        b = self.params["budget"]
        w = self.params.get("window", 32)
        ks = self.params.get("kernel", 7)
        S = k.shape[-2]
        if S <= b:
            return k, v, None
        score = ctx["obs"][layer][..., : S - w]
        if ks > 1:
            score = torch.nn.functional.max_pool1d(
                score.flatten(0, 1).unsqueeze(1), ks, stride=1, padding=ks // 2
            ).view_as(score)
        top = score.topk(b - w, dim=-1).indices.sort(-1).values
        tail = torch.arange(S - w, S, device=k.device).expand(*top.shape[:-1], w)
        idx = torch.cat([top, tail], -1)
        return _gather(k, idx), _gather(v, idx), idx


class H2O(Method):
    """H2O: keep `recent` latest tokens plus heavy hitters by accumulated
    attention, `budget` tokens total, chosen per KV head. Applied once after
    prefill (the decode time version comes with the token by token scorer)."""

    evicts = True
    needs_scores = True

    def apply(self, layer, k, v, ctx):
        b = self.params["budget"]
        r = self.params.get("recent", b // 2)
        S = k.shape[-2]
        if S <= b:
            return k, v, None
        score = ctx["acc"][layer][..., : S - r]
        top = score.topk(b - r, dim=-1).indices.sort(-1).values
        tail = torch.arange(S - r, S, device=k.device).expand(*top.shape[:-1], r)
        idx = torch.cat([top, tail], -1)
        return _gather(k, idx), _gather(v, idx), idx


class Tiered(Method):
    """KV split into blocks spread over a chain of tiers, each with its own
    codec (see kvlab/tiers/store.py). Spec example:

        tiered:chain=cuda:bf16:0.1>cpu:kivi4:0.4>disk:kivi2,policy=recency,block=64

    policy=score ranks blocks by accumulated attention (H2O scores),
    policy=score_norm by attention per query that could see the block.
    """

    def __post_init__(self):
        from kvlab.tiers.store import parse_chain

        self.tiers = parse_chain(str(self.params["chain"]))
        self.policy = self.params.get("policy", "recency")
        self.block = int(self.params.get("block", 64))
        # instance level overrides of the class flags
        self.evicts = any(t.codec.name == "drop" for t in self.tiers)
        self.needs_scores = self.policy in ("score", "score_norm")
        self.last_bytes = None

    def apply(self, layer, k, v, ctx):
        from kvlab.tiers.store import TieredLayer, assign_blocks

        S = k.shape[-2]
        n = S // self.block
        scores = None
        if self.policy in ("score", "score_norm"):
            acc = ctx["acc"][layer][0].sum(0)  # sum over kv heads -> [S]
            if self.policy == "score_norm":
                # Under a causal mask token j is seen by S - j queries, so raw
                # accumulated attention favours old tokens and pushes the most
                # recent blocks out. Divide by the number of queries that
                # could attend to get the average attention per query.
                acc = acc / torch.arange(S, 0, -1, device=acc.device, dtype=acc.dtype)
            scores = acc[: n * self.block].view(n, self.block).sum(-1).tolist()
        assignment = assign_blocks(n, self.tiers, self.policy, scores)
        store = TieredLayer(k, v, self.tiers, self.block, assignment)
        self.last_bytes = store.bytes_by_tier()
        k2, v2, idx = store.materialize(k.device, k.dtype)
        return k2, v2, idx

    def bytes_per_layer(self, k, v):
        return float(sum(self.last_bytes.values()))


REGISTRY = {
    "identity": Identity,
    "quant": PerTokenQuant,
    "kivi": KIVI,
    "had": HadamardQuant,
    "tiered": Tiered,
    "window": Window,
    "streaming": StreamingLLM,
    "snapkv": SnapKV,
    "h2o": H2O,
}

# short names for common configs
ALIASES = {
    "int8": "quant:bits=8",
    "int4": "quant:bits=4,group=32",
    "int2": "quant:bits=2,group=32",
    "kivi2": "kivi:bits=2,group=32,residual=128",
    "had4": "had:bits=4,group=32",
    "had2": "had:bits=2,group=32",
    "kivi4": "kivi:bits=4,group=32,residual=128",
}


def _register_extra():
    # other method families live in their own files
    from kvlab.caches.lowrank import LowRank
    from kvlab.caches.merge import Merge
    from kvlab.caches.pyramid import PyramidKV

    REGISTRY.update({"lowrank": LowRank, "pyramid": PyramidKV, "merge": Merge})


def parse(spec: str) -> Method:
    """'kivi:bits=2,group=32' -> KIVI(params={...})"""
    spec = ALIASES.get(spec, spec)
    name, _, rest = spec.partition(":")
    params = {}
    for kv in filter(None, rest.split(",")):
        key, _, val = kv.partition("=")
        if val.lstrip("-").isdigit():
            params[key] = int(val)
        else:
            try:
                params[key] = float(val)
            except ValueError:
                params[key] = val
    if name not in REGISTRY:
        _register_extra()
    if name not in REGISTRY:
        raise ValueError(f"unknown method {name!r}, have {sorted(REGISTRY)}")
    return REGISTRY[name](name=spec, params=params)
