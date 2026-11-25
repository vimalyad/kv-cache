"""Restore a cached context to the GPU layer by layer.

This is the latency side of the tier store. A context that was prefilled
earlier sits in some tier (pinned CPU memory or files on disk) in some codec.
To resume it we need every layer's K/V back on the GPU as bf16.

Two ways to do that:

serial     restore all layers, then run the model on the new tokens
pipelined  start the model right away; layer i only waits for its own K/V.
           Copies and decode run on a side stream (and disk reads in a
           thread pool), so the transfer of layer i+1 overlaps the compute
           of layer i (the CachedAttention / LMCache layer wise idea).

Payload layout: a layer's K is [1, H, S, D] with S a multiple of the block.
We encode it as [H, n_blocks, block, D], which is a free view of the same
memory, so decode can write straight back into a [1, H, S, D] buffer with no
transposes.
"""

from __future__ import annotations

import concurrent.futures as cf
import contextlib
import statistics
import threading
import time

import torch

from kvlab.tiers import codecs, fileio


def as_blocks(x: torch.Tensor, block: int) -> torch.Tensor:
    """[1, H, S, D] -> [H, S // block, block, D] (a view)."""
    _, H, S, D = x.shape
    assert S % block == 0, (S, block)
    return x[0].view(H, S // block, block, D)


def encode_layer(codec: codecs.Codec, k, v, block: int) -> dict:
    return codec.encode(as_blocks(k, block), as_blocks(v, block))


def pin(p: dict) -> dict:
    return {n: (x.cpu().pin_memory() if torch.is_tensor(x) else x) for n, x in p.items()}


def to_device(p: dict, device, non_blocking=True) -> dict:
    return {n: (x.to(device, non_blocking=non_blocking) if torch.is_tensor(x) else x) for n, x in p.items()}


def payload_bytes(p: dict) -> int:
    return codecs.Codec.nbytes(p)


class PinnedSource:
    """Layers already sitting in pinned CPU memory."""

    def __init__(self, payloads: list[dict]):
        self.payloads = payloads

    def start(self):
        pass

    def get(self, i):
        return self.payloads[i]

    def close(self):
        pass


class DiskSource:
    """Layer files read into preallocated pinned, aligned buffers.

    `start` submits every layer read to a thread pool (in layer order), `get`
    waits for layer i. With workers=1 this is a plain sequential read."""

    def __init__(self, paths: list[str], workers: int = 4, direct: bool = True, bufs=None):
        import os

        self.paths = paths
        self.direct = direct
        self.workers = workers
        self.sizes = [os.path.getsize(p) for p in paths]
        self.bufs = bufs or [fileio.aligned_empty(n, pin=torch.cuda.is_available()) for n in self.sizes]
        self.pool = cf.ThreadPoolExecutor(workers)
        self.futs = None
        self.used_direct = None

    def start(self):
        self.futs = [self.pool.submit(fileio.read_into, p, b, self.direct) for p, b in zip(self.paths, self.bufs)]

    def get(self, i):
        n, used = self.futs[i].result()
        assert n == self.sizes[i], (n, self.sizes[i])
        self.used_direct = used if self.used_direct is None else (self.used_direct and used)
        return fileio.parse(self.bufs[i])[0]

    def read_all(self):
        """Just the reads (for raw bandwidth), no parsing, no GPU."""
        self.start()
        for i in range(len(self.paths)):
            n, used = self.futs[i].result()
            self.used_direct = used if self.used_direct is None else (self.used_direct and used)
        return sum(self.sizes)

    def close(self):
        self.pool.shutdown()


class Restorer:
    """Owns the destination K/V buffers on the GPU and a side stream."""

    def __init__(self, codec: codecs.Codec, n_layers: int, H: int, S: int, D: int, device="cuda",
                 dtype=torch.bfloat16, decode_fn=None):
        self.codec = codec
        self.n = n_layers
        self.device = device
        self.dtype = dtype
        self.k = [torch.empty(1, H, S, D, device=device, dtype=dtype) for _ in range(n_layers)]
        self.v = [torch.empty(1, H, S, D, device=device, dtype=dtype) for _ in range(n_layers)]
        self.stream = torch.cuda.Stream(device)
        self.decode_fn = decode_fn or codec.decode
        self.reset()

    def reset(self):
        self.events = [torch.cuda.Event() for _ in range(self.n)]
        self.ready = [threading.Event() for _ in range(self.n)]
        self.error = None

    def poison(self):
        """Fill the destination with NaN, so a layer that reads its K/V
        before the restore landed shows up as NaN logits."""
        for t in self.k + self.v:
            t.fill_(float("nan"))

    def set_codec(self, codec, decode_fn=None):
        self.codec = codec
        self.decode_fn = decode_fn or codec.decode

    def issue(self, i, p_cpu: dict):
        """Queue copy + decode of layer i on the side stream."""
        with torch.cuda.stream(self.stream):
            if self.codec.name == "bf16":
                self.k[i].view(p_cpu["k"].shape).copy_(p_cpu["k"], non_blocking=True)
                self.v[i].view(p_cpu["v"].shape).copy_(p_cpu["v"], non_blocking=True)
            else:
                g = to_device(p_cpu, self.device)
                k, v = self.decode_fn(g, self.dtype)
                self.k[i].view(k.shape).copy_(k)
                self.v[i].view(v.shape).copy_(v)
            self.events[i].record(self.stream)
        self.ready[i].set()

    def run(self, source):
        try:
            for i in range(self.n):
                self.issue(i, source.get(i))
        except BaseException as e:  # surface errors from the producer thread
            self.error = e
            for r in self.ready:
                r.set()
            raise

    def wait_all(self):
        torch.cuda.current_stream().wait_stream(self.stream)

    def make_cache(self, config):
        from transformers import DynamicCache

        cache = DynamicCache(config=config)
        for i, layer in enumerate(cache.layers):
            layer.lazy_initialization(self.k[i], self.v[i])
            layer.keys, layer.values = self.k[i], self.v[i]
        return cache

    @contextlib.contextmanager
    def layer_hooks(self, layers):
        """While active, decoder layer i waits (CPU side for the copy to be
        queued, GPU side for it to finish) before it runs."""

        def make(i):
            def hook(module, args):
                self.ready[i].wait()
                if self.error is not None:
                    raise RuntimeError("restore failed") from self.error
                torch.cuda.current_stream().wait_event(self.events[i])

            return hook

        hs = [layer.register_forward_pre_hook(make(i)) for i, layer in enumerate(layers)]
        try:
            yield
        finally:
            for h in hs:
                h.remove()


def decoder_layers(model):
    return model.model.layers


@torch.no_grad()
def forward_suffix(model, cache, suffix_ids, ctx_len):
    T = suffix_ids.shape[-1]
    dev = suffix_ids.device
    out = model(
        input_ids=suffix_ids,
        cache=cache,
        position_ids=torch.arange(ctx_len, ctx_len + T, device=dev)[None],
        cache_position=torch.arange(ctx_len, ctx_len + T, device=dev),
        attention_mask=torch.ones(1, ctx_len + T, dtype=torch.long, device=dev),
        use_cache=True,
        logits_to_keep=1,
    )
    return out.logits[0, -1]


@torch.no_grad()
def resume(model, restorer: Restorer, source, suffix_ids, ctx_len, pipelined: bool, inline: bool = False):
    """Restore the context from `source` and run `suffix_ids` on top.
    Returns the last position's logits (float32, on GPU).

    pipelined + inline: queue every layer's copy and decode on the side
    stream first (no thread), then launch the model; the GPU still overlaps
    them, layer i waits on its event. Only makes sense when `source.get`
    does not block (pinned CPU), and it avoids the GIL fight between a
    producer thread and the model's own kernel launches."""
    restorer.reset()
    source.start()
    if pipelined and inline:
        restorer.run(source)
        with restorer.layer_hooks(decoder_layers(model)):
            logits = forward_suffix(model, restorer.make_cache(model.config), suffix_ids, ctx_len)
        restorer.wait_all()
    elif pipelined:
        t = threading.Thread(target=restorer.run, args=(source,), daemon=True)
        t.start()
        try:
            with restorer.layer_hooks(decoder_layers(model)):
                logits = forward_suffix(model, restorer.make_cache(model.config), suffix_ids, ctx_len)
        finally:
            t.join()
        # the model may not have touched every layer's events (it does), but
        # make sure nothing is left in flight before buffers are reused
        restorer.wait_all()
    else:
        restorer.run(source)
        restorer.wait_all()
        logits = forward_suffix(model, restorer.make_cache(model.config), suffix_ids, ctx_len)
    return logits.float()


def restore_only(restorer: Restorer, source):
    restorer.reset()
    source.start()
    restorer.run(source)
    restorer.wait_all()


def bench(fn, warmup: int = 1, reps: int = 5, sync=True, before=None) -> dict:
    """Wall clock of fn() over reps after warmup, in ms. `before` runs
    untimed before every call (e.g. dropping caches)."""
    ts = []
    for r in range(warmup + reps):
        if before:
            before()
        if sync and torch.cuda.is_available():
            torch.cuda.synchronize()
        t = time.perf_counter()
        fn()
        if sync and torch.cuda.is_available():
            torch.cuda.synchronize()
        if r >= warmup:
            ts.append((time.perf_counter() - t) * 1000)
    return summarize(ts)


def summarize(ts: list[float]) -> dict:
    return {
        "median": statistics.median(ts), "min": min(ts), "max": max(ts),
        "mean": statistics.fmean(ts), "std": statistics.pstdev(ts) if len(ts) > 1 else 0.0, "all": ts,
    }
