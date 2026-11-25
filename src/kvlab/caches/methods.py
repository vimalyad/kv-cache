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


# ------------------------------------------------------------------- methods

@dataclass
class Method:
    name: str = "base"
    params: dict = field(default_factory=dict)

    # does this method change the number of cached tokens
    evicts: bool = False

    def apply(self, layer: int, k: torch.Tensor, v: torch.Tensor, ctx: dict):
        return k, v, None

    def bytes_per_layer(self, k: torch.Tensor, v: torch.Tensor) -> float:
        """Approximate storage cost of the compressed layer, in bytes."""
        return (k.numel() + v.numel()) * k.element_size()


class Identity(Method):
    pass


class PerTokenQuant(Method):
    """Both K and V quantized per token (groups along head_dim)."""

    def apply(self, layer, k, v, ctx):
        kb = self.params.get("kbits", self.params.get("bits", 8))
        vb = self.params.get("vbits", self.params.get("bits", 8))
        g = self.params.get("group")
        return fake_quant(k, kb, -1, g), fake_quant(v, vb, -1, g), None

    def bytes_per_layer(self, k, v):
        kb = self.params.get("kbits", self.params.get("bits", 8))
        vb = self.params.get("vbits", self.params.get("bits", 8))
        g = self.params.get("group") or k.shape[-1]
        groups = k.numel() / g
        meta = groups * 2 * 2 * 2  # scale + zero, fp16, for K and V
        return k.numel() * kb / 8 + v.numel() * vb / 8 + meta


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


REGISTRY = {
    "identity": Identity,
    "quant": PerTokenQuant,
    "kivi": KIVI,
    "window": Window,
    "streaming": StreamingLLM,
}

# short names for common configs
ALIASES = {
    "int8": "quant:bits=8",
    "int4": "quant:bits=4,group=32",
    "int2": "quant:bits=2,group=32",
    "kivi2": "kivi:bits=2,group=32,residual=128",
    "kivi4": "kivi:bits=4,group=32,residual=128",
}


def parse(spec: str) -> Method:
    """'kivi:bits=2,group=32' -> KIVI(params={...})"""
    spec = ALIASES.get(spec, spec)
    name, _, rest = spec.partition(":")
    params = {}
    for kv in filter(None, rest.split(",")):
        key, _, val = kv.partition("=")
        params[key] = int(val) if val.lstrip("-").isdigit() else val
    if name not in REGISTRY:
        raise ValueError(f"unknown method {name!r}, have {sorted(REGISTRY)}")
    return REGISTRY[name](name=spec, params=params)
