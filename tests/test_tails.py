import numpy as np
import torch

from kvlab.analysis.tails import (
    copy_features,
    keep_fraction,
    pair_stats,
    record_indices,
    tail_share,
    topk_overlap,
)
from kvlab.caches.methods import parse
from kvlab.eval.kl import run_method
from tests.test_harness import _prefill, tiny_model


def test_copy_features_finds_longest_match():
    #         0  1  2  3  4  5  6  7  8  9 10 11
    ids = [5, 1, 2, 3, 9, 7, 2, 3, 8, 1, 2, 3, 4]
    # predictions start at j=9..11: (1->2), (2->3), (3->4)
    f = copy_features(np.array(ids), start=9, T=3)
    # j=9 (token 1): only earlier 1 at i=1, next is 2 = label
    assert f["match_pos"][0] == 1 and f["copy_hit"][0]
    # j=11 (token 3): earlier 3s at 3 and 7; "1 2 3" matches at 3 (L=3),
    # "2 3" at 7 (L=2), so the best is i=3 which copies 9, label is 4
    assert f["match_pos"][2] == 3 and f["match_len"][2] == 3
    assert not f["copy_hit"][2]
    assert not f["label_seen"][2] and f["label_dist"][2] == -1
    # label of j=10 is 3, last seen at 7, distance 11 - 7
    assert f["label_seen"][1] and f["label_dist"][1] == 4


def test_copy_features_no_earlier_occurrence():
    f = copy_features(np.array([1, 2, 3, 4]), start=2, T=1)
    assert f["match_len"][0] == 0 and f["match_pos"][0] == -1


def test_tail_share():
    kl = np.r_[np.zeros(999), 10.0]
    s = tail_share(kl, fracs=(0.001, 0.1))
    assert s["top0.1%"] == 1.0 and s["top10%"] == 1.0
    s = tail_share(np.ones(100), fracs=(0.01,))
    assert abs(s["top1%"] - 0.01) < 1e-9


def test_topk_overlap():
    a = np.array([5, 4, 3, 0, 0])
    b = np.array([5, 0, 3, 4, 0])
    assert topk_overlap(a, b, 1) == 1.0
    assert abs(topk_overlap(a, b, 2) - 0.5) < 1e-9


def test_keep_fraction():
    # 2 layers, 2 heads, ctx 6. layer 0 keeps [0, 4, 5] for all heads,
    # layer 1 keeps per head [0, 1] / [0, 5]
    idx = {0: torch.tensor([0, 4, 5]), 1: torch.tensor([[[0, 1], [0, 5]]])}
    f = keep_fraction(idx, 6, n_layers=2, n_heads=2)
    assert torch.allclose(f, torch.tensor([1.0, 0.25, 0.0, 0.0, 0.5, 0.75]))
    assert torch.equal(keep_fraction({}, 3, 2, 2), torch.ones(3))


def test_record_indices_with_streaming():
    model = tiny_model()
    ids, _, cache = _prefill(model)
    m = parse("streaming:budget=16,sinks=4")
    store = record_indices(m)
    run_method(model, cache, m, ids[:, 40:], 40, "cpu")
    assert len(store) == 2
    f = keep_fraction(store, 40, 2, 2)
    assert f[:4].eq(1).all() and f[4:28].eq(0).all() and f[28:].eq(1).all()


def test_kivix_matches_kivi_and_splits_parts():
    torch.manual_seed(0)
    k, v = torch.randn(2, 1, 2, 300, 64).unbind(0)
    a = parse("kivi4").apply(0, k, v, {})
    b = parse("kivix:bits=4,group=32,residual=128").apply(0, k, v, {})
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])
    ko = parse("kivix:kbits=4,vbits=16").apply(0, k, v, {})
    assert not torch.equal(ko[0], k) and torch.equal(ko[1], v)
    s = parse("kivix:bits=4,sinks=32").apply(0, k, v, {})
    assert torch.equal(s[0][..., :32, :], k[..., :32, :])
    assert not torch.equal(s[0][..., 32:64, :], k[..., 32:64, :])


def test_pair_stats_identity_is_zero():
    x = torch.randn(5, 11)
    st = pair_stats(x, x)
    assert torch.allclose(st["kl"], torch.zeros(5), atol=1e-6)
    assert torch.allclose(st["p_test_of_base_top1"], x.softmax(-1).max(-1).values, atol=1e-6)


def test_noise_is_seeded_and_spares_the_recent_window():
    torch.manual_seed(0)
    k, v = torch.randn(2, 1, 2, 300, 16).unbind(0)
    a = parse("noise:scale=0.1,target=k,seed=1").apply(3, k, v, {})
    b = parse("noise:scale=0.1,target=k,seed=1").apply(3, k, v, {})
    c = parse("noise:scale=0.1,target=k,seed=2").apply(3, k, v, {})
    assert torch.equal(a[0], b[0]) and not torch.equal(a[0], c[0])
    assert torch.equal(a[1], v) and torch.equal(a[0][..., -128:, :], k[..., -128:, :])
    rel = ((a[0] - k)[..., :172, :].std() / k.std()).item()
    assert 0.07 < rel < 0.13
