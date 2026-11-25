import os

import torch

from kvlab.tiers import codecs, fileio
from kvlab.tiers.restore import DiskSource, as_blocks, encode_layer


def _kv(H=2, S=256, D=64):
    torch.manual_seed(0)
    return torch.randn(1, H, S, D).to(torch.bfloat16), torch.randn(1, H, S, D).to(torch.bfloat16)


def test_header_offsets_are_aligned_and_size_is_padded():
    k, v = _kv()
    p = encode_layer(codecs.get("kivi4"), k, v, 64)
    head, entries = fileio.build_header(p, "kivi4")
    assert len(head) % fileio.ALIGN == 0
    assert all(e["offset"] % fileio.ALIGN == 0 for e in entries)
    assert fileio.file_size(head) % fileio.ALIGN == 0
    ends = [e["offset"] + e["nbytes"] for e in entries]
    assert all(a <= b["offset"] for a, b in zip(ends, entries[1:]))  # no overlap


def test_big_header_grows_past_one_page():
    p = {f"t{i}": torch.zeros(3, dtype=torch.uint8) for i in range(400)}
    head, entries = fileio.build_header(p)
    assert len(head) > fileio.ALIGN and len(head) % fileio.ALIGN == 0
    assert entries[0]["offset"] == len(head)


def test_write_read_roundtrip_every_codec(tmp_path):
    k, v = _kv()
    for name in ("bf16", "int8", "kivi4", "kivi2"):
        c = codecs.get(name)
        p = encode_layer(c, k, v, 64)
        path = str(tmp_path / f"{name}.kv")
        n = fileio.write_layer(path, p, name)
        assert n == os.path.getsize(path) and n % fileio.ALIGN == 0
        buf = fileio.aligned_empty(n)
        got, _ = fileio.read_into(path, buf, direct=True)  # falls back where O_DIRECT is missing
        assert got == n
        q, cname = fileio.parse(buf)
        assert cname == name
        assert set(q) == set(p)
        for key, x in p.items():
            if torch.is_tensor(x):
                assert q[key].dtype == x.dtype and torch.equal(q[key], x), (name, key)
                # views into the read buffer, not copies
                assert buf.data_ptr() <= q[key].data_ptr() < buf.data_ptr() + n
            else:
                assert q[key] == x and type(q[key]) is type(x)
        k2, v2 = c.decode(q, torch.float32)
        k1, v1 = c.decode(p, torch.float32)
        assert torch.equal(k1, k2) and torch.equal(v1, v2)


def test_block_view_decodes_back_to_layer_layout():
    k, v = _kv(S=128)
    c = codecs.get("bf16")
    p = encode_layer(c, k, v, 64)
    assert p["k"].shape == (2, 2, 64, 64)
    assert torch.equal(p["k"].reshape(k.shape), k)  # free view, same memory order
    c = codecs.get("kivi4")
    k2, _ = c.decode(encode_layer(c, k, v, 64), torch.float32)
    assert (k2.reshape(k.shape) - k.float()).abs().mean() < 0.15


def test_as_blocks_rejects_partial_block():
    k, _ = _kv(S=100)
    try:
        as_blocks(k, 64)
    except AssertionError:
        return
    raise AssertionError("expected a failure")


def test_aligned_empty():
    for n in (1, 4095, 4096, 10_000):
        b = fileio.aligned_empty(n)
        assert b.numel() == n and b.data_ptr() % fileio.ALIGN == 0


def test_disk_source_reads_layers_in_order(tmp_path):
    k, v = _kv()
    c = codecs.get("int8")
    paths = []
    for i in range(3):
        p = encode_layer(c, k * (i + 1), v, 64)
        paths.append(str(tmp_path / f"l{i}.kv"))
        fileio.write_layer(paths[-1], p, "int8")
    src = DiskSource(paths, workers=2)
    src.start()
    for i in range(3):
        q = src.get(i)
        assert torch.equal(q["kp"], encode_layer(c, k * (i + 1), v, 64)["kp"])
    assert src.read_all() == sum(os.path.getsize(p) for p in paths)
    src.close()


def test_resident_fraction_is_none_or_a_fraction(tmp_path):
    path = str(tmp_path / "x")
    with open(path, "wb") as f:
        f.write(b"x" * 20000)
    r = fileio.resident_fraction(path)
    assert r is None or 0.0 <= r <= 1.0
    fileio.drop_cache(path)
