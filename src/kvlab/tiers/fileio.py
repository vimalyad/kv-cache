"""On disk format for one layer's KV payload, and reads that skip the page cache.

One file per layer, raw bytes (no pickle):

    [0:16)      magic b"KVL1", u32 version, u64 json length
    [16:..)     json header: codec name, non tensor fields, and for every
                tensor its name, dtype, shape, byte offset and size
    padding to ALIGN
    tensor 0 bytes, padded to ALIGN
    tensor 1 bytes, padded to ALIGN
    ...

Every tensor starts at a multiple of ALIGN and the file length is a
multiple of ALIGN, so the whole file can be read with O_DIRECT in one call
into an aligned (pinned) buffer, and the tensors are then just views into
that buffer. Nothing is copied on the CPU side.

O_DIRECT is Linux only. Where it is missing (macOS, tmpfs) `read_into`
falls back to a buffered read and says so in its return value.
"""

from __future__ import annotations

import ctypes
import json
import mmap
import os
import struct

import torch

ALIGN = 4096
MAGIC = b"KVL1"
VERSION = 1
_PRE = struct.Struct("<4sIQ")

_DTYPES = {
    "uint8": torch.uint8, "int8": torch.int8, "float16": torch.float16,
    "bfloat16": torch.bfloat16, "float32": torch.float32, "int32": torch.int32,
}
_NAMES = {v: k for k, v in _DTYPES.items()}


def round_up(n: int, a: int = ALIGN) -> int:
    return (n + a - 1) // a * a


def build_header(payload: dict, codec: str = "") -> tuple[bytes, list[dict]]:
    """Header bytes (padded to ALIGN) and the tensor entries with offsets.

    Non tensor values (like the codec's "shape" tuple) go to `meta`; tuples
    are restored as tuples on read."""
    tensors = [(n, x) for n, x in payload.items() if torch.is_tensor(x)]
    meta = {n: {"tuple": list(x)} if isinstance(x, tuple) else x for n, x in payload.items() if not torch.is_tensor(x)}
    entries = [
        {"name": n, "dtype": _NAMES[x.dtype], "shape": list(x.shape), "nbytes": x.numel() * x.element_size()}
        for n, x in tensors
    ]
    # the header size depends on the offsets, which depend on the header size:
    # guess, then grow until it fits
    hsize = ALIGN
    while True:
        off = hsize
        for e in entries:
            e["offset"] = off
            off += round_up(e["nbytes"])
        body = json.dumps({"codec": codec, "meta": meta, "tensors": entries, "size": off}).encode()
        if _PRE.size + len(body) <= hsize:
            break
        hsize = round_up(_PRE.size + len(body))
    head = _PRE.pack(MAGIC, VERSION, len(body)) + body
    return head + b"\0" * (hsize - len(head)), entries


def file_size(header: bytes) -> int:
    magic, ver, n = _PRE.unpack_from(header)
    assert magic == MAGIC and ver == VERSION, (magic, ver)
    return json.loads(bytes(header[_PRE.size : _PRE.size + n]))["size"]


def write_layer(path: str, payload: dict, codec: str = "", fsync: bool = True) -> int:
    """Write one payload (tensors may live on any device). Returns bytes on disk."""
    head, entries = build_header(payload, codec)
    tensors = {n: x for n, x in payload.items() if torch.is_tensor(x)}
    with open(path, "wb") as f:
        f.write(head)
        for e in entries:
            x = tensors[e["name"]].detach().contiguous().cpu()
            if x.numel():
                f.write(memoryview(x.view(-1).view(torch.uint8).numpy()))
            f.write(b"\0" * (round_up(e["nbytes"]) - e["nbytes"]))
        size = f.tell()
        if fsync:
            f.flush()
            os.fsync(f.fileno())
    return size


def parse(buf: torch.Tensor) -> tuple[dict, str]:
    """Payload dict whose tensors are views into `buf` (a uint8 tensor that
    holds the whole file), and the codec name."""
    raw = buf[: ALIGN].numpy().tobytes()
    magic, ver, n = _PRE.unpack_from(raw)
    assert magic == MAGIC and ver == VERSION, (magic, ver)
    if _PRE.size + n > len(raw):
        raw = buf[: round_up(_PRE.size + n)].numpy().tobytes()
    h = json.loads(raw[_PRE.size : _PRE.size + n])
    out = {}
    for name, val in h["meta"].items():
        out[name] = tuple(val["tuple"]) if isinstance(val, dict) and "tuple" in val else val
    for e in h["tensors"]:
        dt = _DTYPES[e["dtype"]]
        x = buf[e["offset"] : e["offset"] + e["nbytes"]]
        out[e["name"]] = x.view(dt).view(e["shape"]) if e["nbytes"] else torch.empty(e["shape"], dtype=dt)
    return out, h["codec"]


def aligned_empty(nbytes: int, pin: bool = False) -> torch.Tensor:
    """uint8 CPU tensor of `nbytes` whose data pointer is ALIGN aligned."""
    base = torch.empty(nbytes + ALIGN, dtype=torch.uint8, pin_memory=pin)
    skip = (-base.data_ptr()) % ALIGN
    out = base[skip : skip + nbytes]
    assert out.data_ptr() % ALIGN == 0
    return out


HAS_DIRECT = hasattr(os, "O_DIRECT")


def read_into(path: str, buf: torch.Tensor, direct: bool = True) -> tuple[int, bool]:
    """Read the whole file into `buf` (uint8, aligned, at least file size).

    Returns (bytes read, whether O_DIRECT was used). With direct=True and
    O_DIRECT available but refused by the file system (EINVAL), falls back to
    a buffered read."""
    n = os.path.getsize(path)
    assert buf.numel() >= n, (buf.numel(), n)
    mv = memoryview(buf.numpy())[:n]
    used = False
    fd = None
    if direct and HAS_DIRECT:
        try:
            fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
            used = True
        except OSError:
            fd = None
    if fd is None:
        fd = os.open(path, os.O_RDONLY)
    try:
        got = 0
        while got < n:
            try:
                r = os.preadv(fd, [mv[got:]], got)
            except OSError:
                if not used:
                    raise
                # O_DIRECT open worked but the read was refused: buffered
                os.close(fd)
                fd = os.open(path, os.O_RDONLY)
                used = False
                continue
            if r == 0:
                break
            got += r
    finally:
        os.close(fd)
    return got, used


def drop_cache(path: str) -> None:
    """Ask the kernel to drop the file's clean pages. Not a guarantee (it
    skips dirty pages and some file systems ignore it), check with
    `resident_fraction`."""
    if hasattr(os, "posix_fadvise"):
        fd = os.open(path, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)


def resident_fraction(path: str) -> float | None:
    """Fraction of the file's pages that are in the page cache (mincore on
    a libc mmap of the file). None if it cannot be determined here."""
    n = os.path.getsize(path)
    if n == 0:
        return 0.0
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        libc.mmap.restype = ctypes.c_void_p
        libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
        libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
    except (OSError, AttributeError):
        return None
    page = mmap.PAGESIZE
    npages = (n + page - 1) // page
    fd = os.open(path, os.O_RDONLY)
    try:
        addr = libc.mmap(None, n, mmap.PROT_READ, mmap.MAP_SHARED, fd, 0)
        if addr in (None, ctypes.c_void_p(-1).value):
            return None
        try:
            vec = (ctypes.c_ubyte * npages)()
            if libc.mincore(addr, n, vec) != 0:
                return None
            return sum(b & 1 for b in vec) / npages
        finally:
            libc.munmap(addr, n)
    finally:
        os.close(fd)
