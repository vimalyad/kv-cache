"""Shared pieces for the downstream task evals (needle, qa, mc).

The flow is the same everywhere and mirrors the teacher forced harness:

1. Prefill the prompt minus its last token, recording attention scores if a
   method needs them.
2. Apply the method to (a copy of) that cache once. Eviction keeps the
   original position ids, quantization is quantize + dequantize.
3. Feed the last prompt token on top of the compressed cache. Its logits give
   the first answer token, so even the first answer token already sees the
   compressed cache. Greedy decoding goes on from there. Tokens added during
   decoding are kept in full precision and never evicted (the method is only
   applied once, at prefill time).

Holding back the last prompt token is a slight difference from how SnapKV is
usually run (there the first token comes from the full prefill). It makes the
test a bit stricter and keeps every method on the same footing.
"""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass

import torch

from kvlab.caches import scoring
from kvlab.caches.methods import Method, parse


def load_model(name: str, device: str, dtype: str = "bfloat16"):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=getattr(torch, dtype), attn_implementation="kvlab")
    return tok, model.to(device).eval()


def chat_ids(tok, user: str, assistant_prefix: str = "") -> list[int]:
    """Token ids for a single user turn plus the start of the assistant turn.

    Falls back to the raw text for tokenizers without a chat template.
    enable_thinking=False turns off Qwen3 thinking (other templates ignore it).
    """
    if getattr(tok, "chat_template", None):
        text = tok.apply_chat_template(
            [{"role": "user", "content": user}], tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        return tok(text + assistant_prefix, add_special_tokens=False).input_ids
    return tok(user + assistant_prefix).input_ids


def resolve(spec: str, ctx_len: int) -> Method:
    """parse() a spec, turning a fractional budget (budget=0.25) into tokens."""
    m = parse(spec)
    b = m.params.get("budget")
    if isinstance(b, float) and b < 1:
        b = max(2, int(round(b * ctx_len)))
        m.params = {**m.params, "budget": b}
        # SnapKV keeps its observation window on top of the selected tokens,
        # so on short prompts (MMLU at 12.5%) the window can be as big as the
        # whole budget. Shrink it to half the budget there.
        if m.name.startswith("snapkv") and b < 2 * m.params.get("window", 32):
            m.params["window"] = b // 2
        m.name = spec
    return m


@dataclass
class Prefill:
    cache: object
    scores: dict
    ctx_len: int
    last: torch.Tensor  # [1, 1], the held back last prompt token
    seconds: float


@torch.no_grad()
def prefill(model, ids: torch.Tensor, need_scores: bool, need_acc: bool, window: int = 32) -> Prefill:
    """ids: [1, L] prompt. Prefills ids[:, :-1]."""
    t = time.time()
    ctx = ids[:, :-1]
    rec = scoring.Recorder(window=window, accumulate=need_acc)
    if need_scores:
        with scoring.recording(rec):
            out = model(input_ids=ctx, use_cache=True, logits_to_keep=1)
    else:
        out = model(input_ids=ctx, use_cache=True, logits_to_keep=1)
    return Prefill(out.cache, {"obs": rec.obs, "acc": rec.acc}, ctx.shape[1], ids[:, -1:], time.time() - t)


def needs(specs: list[str]) -> tuple[bool, bool]:
    ms = [parse(s) for s in specs]
    return any(m.needs_scores for m in ms), any(m.name.startswith("h2o") or "policy=score" in m.name for m in ms)


@torch.no_grad()
def compress(cache, method: Method, ctx_len: int, scores: dict | None = None):
    """Copy of `cache` with `method` applied. Returns (cache, kv_len, bytes, full_bytes)."""
    from kvlab.eval.kl import _layer_set

    cache = copy.deepcopy(cache)
    kv_len, nbytes, full = ctx_len, 0.0, 0.0
    n_layers = len(cache.layers)
    only, skip = _layer_set(method.params.get("only"), n_layers), _layer_set(method.params.get("skip"), n_layers)
    for i, layer in enumerate(cache.layers):
        full += (layer.keys.numel() + layer.values.numel()) * layer.keys.element_size()
        if not method.evicts and ((only is not None and i not in only) or (skip is not None and i in skip)):
            nbytes += (layer.keys.numel() + layer.values.numel()) * layer.keys.element_size()
            continue
        k, v, _ = method.apply(i, layer.keys, layer.values, {"ctx_len": ctx_len, **(scores or {})})
        layer.keys, layer.values = k, v
        nbytes += method.bytes_per_layer(k, v)
        kv_len = k.shape[-2]
    return cache, kv_len, nbytes, full


@torch.no_grad()
def step(model, cache, tok: torch.Tensor, pos: int, kv_pos: int):
    """One token forward on top of `cache` (mutated). tok [1, T]. Returns logits [T, V]."""
    T = tok.shape[1]
    dev = tok.device
    out = model(
        input_ids=tok,
        cache=cache,
        position_ids=torch.arange(pos, pos + T, device=dev).unsqueeze(0),
        cache_position=torch.arange(kv_pos, kv_pos + T, device=dev),
        attention_mask=torch.ones(1, kv_pos + T, dtype=torch.long, device=dev),
        use_cache=True,
    )
    return out.logits[0]


@torch.no_grad()
def greedy(model, cache, kv_len: int, ctx_len: int, first: torch.Tensor, max_new: int, stop_ids=()):
    """Greedy decode on top of a (compressed) cache.

    Returns (new token ids, logits of the first answer token)."""
    tok, out, first_logits = first, [], None
    stop = set(int(s) for s in stop_ids if s is not None)
    for t in range(max_new):
        logits = step(model, cache, tok, ctx_len + t, kv_len + t)[-1]
        if first_logits is None:
            first_logits = logits.float()
        nxt = int(logits.argmax())
        if nxt in stop:
            break
        out.append(nxt)
        tok = torch.tensor([[nxt]], device=first.device)
    return out, first_logits


def stop_ids(tok) -> list[int]:
    ids = {tok.eos_token_id}
    for t in ("<|im_end|>", "<|endoftext|>", "</s>", "<|eot_id|>"):
        i = tok.convert_tokens_to_ids(t)
        if isinstance(i, int) and tok.convert_ids_to_tokens(i) == t:
            ids.add(i)
    return [i for i in ids if i is not None]


def meta(args, device) -> dict:
    import platform

    from kvlab.eval.kl import git_commit

    return {
        **{k: v for k, v in vars(args).items()},
        "device": device,
        "gpu": torch.cuda.get_device_name() if device == "cuda" else platform.processor(),
        "commit": git_commit(),
    }
