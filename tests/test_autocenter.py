"""center=auto: center only heads with a near constant channel."""

import torch

from kvlab.caches.methods import _centered, const_stat, fake_quant, parse


def _keys(offset_head=None, offset=1000.0, seed=0):
    torch.manual_seed(seed)
    k = torch.randn(1, 4, 512, 64)
    if offset_head is not None:
        k[:, offset_head, :, 5] += offset
    return k


def test_const_stat_separates_offset_channel():
    st = const_stat(_keys(offset_head=2))
    assert st.shape == (1, 4)
    assert st[0, 2] > 500
    assert st[0, [0, 1, 3]].max() < 1  # noise only: |mean| / std ~ 1/sqrt(512)


def test_const_stat_edge_cases():
    x = torch.zeros(1, 2, 16, 8)
    x[:, 1, :, 0] = 3.0  # exactly constant, std 0
    st = const_stat(x)
    assert st[0, 0] == 0 and torch.isinf(st[0, 1])
    assert const_stat(torch.randn(1, 2, 1, 8)).eq(0).all()  # one token: no decision


def _quant(spec, k, v=None):
    m = parse(spec)
    kq, vq, _ = m.apply(0, k, k if v is None else v, {})
    return m, kq, vq


def test_auto_centers_constant_channel_head_only():
    k = _keys(offset_head=2)
    m, auto, _ = _quant("quant:bits=4,group=32,center=auto", k)
    # per head: head 2 matches full centering, the other heads match plain quant
    _, full, _ = _quant("quant:bits=4,group=32,center=1", k)
    _, plain, _ = _quant("quant:bits=4,group=32", k)
    assert torch.allclose(auto[:, 2], full[:, 2])
    assert torch.allclose(auto[:, [0, 1, 3]], plain[:, [0, 1, 3]])
    r = m.report(1.0)
    assert r["centered_k"] == [0.25] and r["cstat_k"][0] > 500


def test_auto_leaves_random_input_alone():
    k = _keys()
    for base in ("quant", "had"):
        m, auto, autov = _quant(f"{base}:bits=4,group=32,center=auto", k)
        _, plain, plainv = _quant(f"{base}:bits=4,group=32", k)
        assert torch.equal(auto, plain) and torch.equal(autov, plainv)
        assert m.report(1.0)["centered_k"] == [0.0]


def test_auto_layer_granularity_centers_all_heads():
    k = _keys(offset_head=1)
    m, auto, _ = _quant("quant:bits=4,group=32,center=auto,cgran=layer", k)
    _, full, _ = _quant("quant:bits=4,group=32,center=1", k)
    assert torch.allclose(auto, full)
    assert m.report(1.0)["centered_k"] == [1.0]


def test_autok_never_centers_values():
    k = _keys(offset_head=0)
    m, _, vq = _quant("quant:bits=4,group=32,center=autok", k, k.clone())
    _, _, plainv = _quant("quant:bits=4,group=32", k, k.clone())
    assert torch.equal(vq, plainv)
    assert m.report(1.0)["centered_v"] == [0.0]


def test_threshold_param():
    k = _keys(offset_head=3, offset=20.0)  # stat about 20
    m, _, _ = _quant("quant:bits=4,group=32,center=auto", k)
    assert m.report(1.0)["centered_k"] == [0.0]
    m, _, _ = _quant("quant:bits=4,group=32,center=auto,cthr=10", k)
    assert m.report(1.0)["centered_k"] == [0.25]


def test_hadamard_auto_matches_centered_and_helps():
    k = _keys(offset_head=0)
    c = lambda t: t - t.mean(-2, keepdim=True)  # noqa: E731
    err = lambda x: (c(x - k)[:, 0].norm() / c(k)[:, 0].norm()).item()  # noqa: E731
    _, auto, _ = _quant("had:bits=4,group=32,center=auto", k)
    _, full, _ = _quant("had:bits=4,group=32,center=1", k)
    _, plain, _ = _quant("had:bits=4,group=32", k)
    assert torch.allclose(auto[:, 0], full[:, 0], atol=1e-4)
    assert err(auto) < 0.2 * err(plain)


def test_center_k_mode_and_masked_centering():
    k = _keys(offset_head=0)
    _, kq, vq = _quant("quant:bits=4,group=32,center=k", k, k.clone())
    _, full, _ = _quant("quant:bits=4,group=32,center=1", k)
    _, _, plainv = _quant("quant:bits=4,group=32", k)
    assert torch.allclose(kq, full) and torch.equal(vq, plainv)
    fn = lambda x: fake_quant(x, 4, -1, 32)  # noqa: E731
    zero = torch.zeros(1, 4, 1, 1)
    assert torch.allclose(_centered(fn, k, zero), fn(k))
