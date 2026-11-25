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

# Per layer key bias, used by methods that keep the physical cache but hide or
# reweight some slots (PyramidKV budgets, masked / decode time eviction,
# merging with a log count bias). layer -> tensor [batch, kv_heads, S] that is
# either bool (True = keep) or float (added to the attention logits, -inf =
# evicted). Keys past S (tokens added after the bias was set) get bias 0.
KEY_BIAS: dict[int, torch.Tensor] = {}

# If set, called as DECODE_HOOK(layer_idx, probs) for every single query step,
# with the attention probabilities after KEY_BIAS, averaged over the query
# heads of each KV head: probs [batch, kv_heads, kv_len].
DECODE_HOOK = None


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


def _key_bias(bias, query, key):
    """[B, Hkv, S] keep mask or bias -> float bias [B, Hq, 1, K] for SDPA."""
    K = key.shape[2]
    neg = torch.finfo(query.dtype).min
    if bias.dtype == torch.bool:
        b = torch.zeros(bias.shape, dtype=torch.float32, device=bias.device).masked_fill(~bias, float("-inf"))
    else:
        b = bias.float()
    b = b[..., :K]
    if b.shape[-1] < K:
        b = torch.nn.functional.pad(b, (0, K - b.shape[-1]))
    b = b.clamp(min=neg).to(query.dtype)
    g = query.shape[1] // key.shape[1]
    return b.repeat_interleave(g, dim=1).unsqueeze(2)


def _decode_probs(query, key, scaling, bias):
    # query [B, Hq, 1, D], key [B, Hkv, K, D] -> [B, Hkv, K]
    B, Hq, _, D = query.shape
    Hkv, K = key.shape[1], key.shape[2]
    g = Hq // Hkv
    s = query.float().view(B, Hkv, g, D) @ key.float().transpose(-1, -2) * scaling
    if bias is not None:
        s = s + bias.float().view(B, Hkv, g, K)
    return s.softmax(-1).mean(2)


def kvlab_attention(module, query, key, value, attention_mask, scaling=None, **kwargs):
    layer_bias = KEY_BIAS.get(module.layer_idx)
    if layer_bias is not None:
        pb = _key_bias(layer_bias, query, key)
        if kwargs.get("position_bias") is not None:
            pb = pb + kwargs["position_bias"]
        kwargs["position_bias"] = pb
    if DECODE_HOOK is not None and query.shape[2] == 1:
        sc = scaling if scaling is not None else query.shape[-1] ** -0.5
        DECODE_HOOK(module.layer_idx, _decode_probs(query, key, sc, kwargs.get("position_bias")))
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
