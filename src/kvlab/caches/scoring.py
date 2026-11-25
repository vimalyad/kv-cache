"""Attention statistics collected during prefill, used by score based eviction.

We register an attention function called "kvlab". It runs normal SDPA and,
while a Recorder is active, also computes per KV head token scores:

- obs: attention mass each key gets from the last `window` queries (SnapKV)
- acc: attention mass each key gets from all queries (H2O heavy hitters)

Query heads that share a KV head (GQA) are averaged, so scores are
[batch, kv_heads, seq]. The full attention matrix is never stored: queries are
processed in chunks and only column sums are kept.
"""

from __future__ import annotations

import contextlib

import torch
from transformers import AttentionInterface
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.masking_utils import AttentionMaskInterface, sdpa_mask

_active: "Recorder | None" = None


class Recorder:
    def __init__(self, window: int = 32, accumulate: bool = True, chunk: int = 1024):
        self.window = window
        self.accumulate = accumulate
        self.chunk = chunk
        self.obs: dict[int, torch.Tensor] = {}
        self.acc: dict[int, torch.Tensor] = {}


@contextlib.contextmanager
def recording(rec: Recorder):
    global _active
    _active, prev = rec, _active
    try:
        yield rec
    finally:
        _active = prev


@torch.no_grad()
def _scores(query, key, scaling, rec: Recorder):
    # query [B, Hq, S, D], key [B, Hkv, S, D]; prefill only, so S matches
    B, Hq, S, D = query.shape
    Hkv = key.shape[1]
    g = Hq // Hkv
    k = key.float().repeat_interleave(g, dim=1)
    pos_k = torch.arange(S, device=query.device)

    def col_sums(start, end):
        q = query[:, :, start:end].float()
        s = (q @ k.transpose(-1, -2)) * scaling
        pos_q = torch.arange(start, end, device=query.device)
        s = s.masked_fill(pos_k[None, :] > pos_q[:, None], float("-inf"))
        p = s.softmax(-1).sum(-2)  # [B, Hq, S]
        return p.view(B, Hkv, g, S).mean(2)

    w = min(rec.window, S)
    obs = col_sums(S - w, S)
    acc = None
    if rec.accumulate:
        acc = torch.zeros(B, Hkv, S, device=query.device)
        for st in range(0, S, rec.chunk):
            acc += col_sums(st, min(S, st + rec.chunk))
    return obs, acc


def kvlab_attention(module, query, key, value, attention_mask, scaling=None, **kwargs):
    rec = _active
    if rec is not None and query.shape[2] == key.shape[2]:
        sc = scaling if scaling is not None else query.shape[-1] ** -0.5
        obs, acc = _scores(query, key, sc, rec)
        rec.obs[module.layer_idx] = obs
        if acc is not None:
            rec.acc[module.layer_idx] = acc
    return sdpa_attention_forward(module, query, key, value, attention_mask, scaling=scaling, **kwargs)


AttentionInterface.register("kvlab", kvlab_attention)
AttentionMaskInterface.register("kvlab", sdpa_mask)
