"""A block based KV store with a chain of tiers.

The context is cut into blocks of `block` tokens. Every block lives in one
tier. Each tier has a device (where the bytes sit) and a codec (how they are
stored). A typical chain:

    hot   GPU   bf16     sinks + most recent blocks (+ top scored ones)
    warm  CPU   kivi4
    cold  disk  kivi2 or drop

Blocks move only downward here (demotion). Once a block went through a lossy
codec, promoting it back cannot recover the lost precision, so the quality
cost is decided at demotion time. The last partial block always stays hot
(like the KIVI residual window).

For attention everything gets materialized back to the GPU as bf16. That is
what the KL harness measures. The latency side (how long a restore from each
tier takes) is measured separately in scripts/tier_latency.py, on the same
payloads.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from kvlab.tiers import codecs


@dataclass
class Tier:
    name: str
    device: str  # "cuda", "cpu" or "disk"
    codec: codecs.Codec
    capacity: float  # fraction of the context's full blocks this tier may hold


def assign_blocks(n_blocks: int, tiers: list[Tier], policy: str, block_scores=None, sink_blocks: int = 1):
    """Return the tier index for each full block.

    recency: sinks and newest blocks go to the first tier, older ones
             cascade down the chain.
    score:   sinks first, then blocks ranked by score (e.g. accumulated
             attention), the best go to the first tier.
    The last tier takes whatever is left, whatever its capacity says.
    """
    if policy == "recency":
        order = list(range(min(sink_blocks, n_blocks))) + list(range(n_blocks - 1, sink_blocks - 1, -1))
    elif policy in ("score", "score_norm"):
        rest = [b for b in range(n_blocks) if b >= sink_blocks]
        rest.sort(key=lambda b: -float(block_scores[b]))
        order = list(range(min(sink_blocks, n_blocks))) + rest
    else:
        raise ValueError(policy)
    out = [len(tiers) - 1] * n_blocks
    pos = 0
    for ti, t in enumerate(tiers[:-1]):
        cap = int(round(t.capacity * n_blocks))
        for b in order[pos : pos + cap]:
            out[b] = ti
        pos += cap
    return out


class TieredLayer:
    """The tiered store for one layer of one sequence (batch 1)."""

    def __init__(self, k, v, tiers: list[Tier], block: int, assignment: list[int]):
        # k, v: [1, H, S, D]
        k, v = k[0], v[0]
        S = k.shape[-2]
        self.block = block
        self.n_full = S // block
        self.tiers = tiers
        self.assignment = assignment
        self.payloads = []
        for b in range(self.n_full):
            sl = slice(b * block, (b + 1) * block)
            t = tiers[assignment[b]]
            p = t.codec.encode(k[:, sl], v[:, sl])
            if t.device == "cpu":
                p = {n: (x.cpu() if torch.is_tensor(x) else x) for n, x in p.items()}
            self.payloads.append(p)
        self.tail_k, self.tail_v = k[:, self.n_full * block :], v[:, self.n_full * block :]

    def bytes_by_tier(self):
        out = {t.name: 0 for t in self.tiers}
        for b, p in enumerate(self.payloads):
            out[self.tiers[self.assignment[b]].name] += codecs.Codec.nbytes(p)
        out[self.tiers[0].name] += (self.tail_k.numel() + self.tail_v.numel()) * self.tail_k.element_size()
        return out

    def materialize(self, device, dtype):
        """Back to [1, H, S', D] on `device`. Dropped blocks are left out, the
        returned index tensor gives the original positions that remain."""
        ks, vs, idx = [], [], []
        for b, p in enumerate(self.payloads):
            t = self.tiers[self.assignment[b]]
            p = {n: (x.to(device) if torch.is_tensor(x) else x) for n, x in p.items()}
            k, v = t.codec.decode(p, dtype)
            if k is None:
                continue
            ks.append(k)
            vs.append(v)
            idx.append(torch.arange(b * self.block, (b + 1) * self.block))
        ks.append(self.tail_k.to(device, dtype))
        vs.append(self.tail_v.to(device, dtype))
        S = self.n_full * self.block
        idx.append(torch.arange(S, S + self.tail_k.shape[-2]))
        return torch.cat(ks, -2)[None], torch.cat(vs, -2)[None], torch.cat(idx).to(device)


def parse_chain(spec: str) -> list[Tier]:
    """'cuda:bf16:0.1>cpu:kivi4:0.4>disk:kivi2' -> list of tiers.

    Each element is device:codec[:capacity]. The last tier has no capacity, it
    takes the rest. Uses '>' so it fits inside a method spec."""
    tiers = []
    names = ["hot", "warm", "cold", "cold2", "cold3"]
    for i, part in enumerate(spec.split(">")):
        bits = part.split(":")
        cap = float(bits[2]) if len(bits) > 2 else 1.0
        tiers.append(Tier(names[i], bits[0], codecs.get(bits[1]), cap))
    return tiers
