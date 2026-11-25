"""Codecs that turn a block of K/V into real packed bytes and back.

Unlike `fake_quant`, these produce the actual storage (uint8 packed codes plus
fp16 scale/zero), so the byte counts are real and the payload can be moved
between GPU, CPU and disk for latency measurements.

Block layout: k, v are [..., block_tokens, head_dim]. Leading dims are free,
so a whole layer can be encoded in one call as [n_blocks, heads, block, D]
(much faster than looping over blocks: one kernel launch instead of
thousands).
KIVI style: keys quantized per channel over the block's tokens, values per
token over groups of head_dim.
"""

from __future__ import annotations

import torch


def pack(q: torch.Tensor, bits: int) -> torch.Tensor:
    """uint8 codes in [0, 2^bits) -> packed uint8, along the last dim."""
    if bits == 8:
        return q.to(torch.uint8)
    per = 8 // bits
    q = q.to(torch.uint8).view(*q.shape[:-1], -1, per)
    out = torch.zeros(q.shape[:-1], dtype=torch.uint8, device=q.device)
    for i in range(per):
        out |= q[..., i] << (i * bits)
    return out


def unpack(p: torch.Tensor, bits: int) -> torch.Tensor:
    if bits == 8:
        return p
    per = 8 // bits
    mask = (1 << bits) - 1
    parts = [(p >> (i * bits)) & mask for i in range(per)]
    return torch.stack(parts, -1).flatten(-2)


def _quant(x: torch.Tensor, bits: int, dim: int, group: int | None):
    """Returns packed codes and fp16 scale / min. Quantizes along `dim` in
    groups of `group` (None = whole dim)."""
    x = x.float().movedim(dim, -1)
    n = x.shape[-1]
    g = group or n
    assert n % g == 0, (n, g)
    xg = x.reshape(*x.shape[:-1], n // g, g)
    mn = xg.amin(-1, keepdim=True)
    scale = (xg.amax(-1, keepdim=True) - mn).clamp(min=1e-8) / (2**bits - 1)
    q = ((xg - mn) / scale).round().clamp(0, 2**bits - 1)
    return pack(q.flatten(-2), bits), scale.half(), mn.half()


def _dequant(p, scale, mn, bits, dim, shape_moved):
    q = unpack(p, bits).float()
    n = shape_moved[-1]
    g = n // scale.shape[-2]
    x = q.view(*shape_moved[:-1], n // g, g) * scale.float() + mn.float()
    return x.reshape(shape_moved).movedim(-1, dim)


class Codec:
    name = "bf16"
    lossy = False

    def encode(self, k, v):
        return {"k": k.contiguous(), "v": v.contiguous()}

    def decode(self, p, dtype=torch.bfloat16):
        return p["k"].to(dtype), p["v"].to(dtype)

    @staticmethod
    def nbytes(p) -> int:
        return sum(t.numel() * t.element_size() for t in p.values() if torch.is_tensor(t))


class KIVICodec(Codec):
    lossy = True

    def __init__(self, bits: int, vgroup: int = 32):
        self.bits, self.vgroup = bits, vgroup
        self.name = f"kivi{bits}"

    def encode(self, k, v):
        *lead, T, D = k.shape
        kp, ks, km = _quant(k, self.bits, dim=-2, group=None)  # per channel over block tokens
        vp, vs, vm = _quant(v, self.bits, dim=-1, group=min(self.vgroup, D))
        return {"kp": kp, "ks": ks, "km": km, "vp": vp, "vs": vs, "vm": vm, "shape": (*lead, T, D)}

    def decode(self, p, dtype=torch.bfloat16):
        *lead, T, D = p["shape"]
        k = _dequant(p["kp"], p["ks"], p["km"], self.bits, -2, (*lead, D, T))
        v = _dequant(p["vp"], p["vs"], p["vm"], self.bits, -1, (*lead, T, D))
        return k.to(dtype), v.to(dtype)


class Int8Codec(Codec):
    """Per token int8 for both K and V (one scale per token and head)."""

    name = "int8"
    lossy = True

    def encode(self, k, v):
        kp, ks, km = _quant(k, 8, -1, None)
        vp, vs, vm = _quant(v, 8, -1, None)
        return {"kp": kp, "ks": ks, "km": km, "vp": vp, "vs": vs, "vm": vm, "shape": tuple(k.shape)}

    def decode(self, p, dtype=torch.bfloat16):
        s = p["shape"]
        return (
            _dequant(p["kp"], p["ks"], p["km"], 8, -1, s).to(dtype),
            _dequant(p["vp"], p["vs"], p["vm"], 8, -1, s).to(dtype),
        )


class Drop(Codec):
    """Not stored at all: the block is evicted."""

    name = "drop"
    lossy = True

    def encode(self, k, v):
        return {}

    def decode(self, p, dtype=torch.bfloat16):
        return None, None


def get(name: str) -> Codec:
    if name in ("bf16", "fp16", "none"):
        return Codec()
    if name == "int8":
        return Int8Codec()
    if name.startswith("kivi"):
        return KIVICodec(int(name[4:]))
    if name == "drop":
        return Drop()
    raise ValueError(name)
