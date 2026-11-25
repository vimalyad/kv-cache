import numpy as np
import pytest

from kvlab.metrics.stats import mean_ci, paired, ppl_delta_ci, row_cis, weights


def test_weights_rows_sum_to_n():
    W = weights(20, n_boot=50)
    assert W.shape == (50, 20)
    assert np.all(W.sum(1) == 20)


def test_cluster_weights_move_whole_clusters():
    cl = [0, 0, 0, 1, 1, 2]
    W = weights(6, n_boot=200, clusters=cl)
    # samples in the same cluster always get the same weight
    assert np.all(W[:, 0] == W[:, 1]) and np.all(W[:, 1] == W[:, 2])
    assert np.all(W[:, 3] == W[:, 4])
    # three clusters drawn each time
    assert np.all((W[:, [0, 3, 5]]).sum(1) == 3)


def test_mean_ci_covers_true_mean():
    rng = np.random.default_rng(1)
    hits = 0
    for s in range(200):
        x = rng.exponential(1.0, size=60)
        _, lo, hi = mean_ci(x, n_boot=1000, seed=s)
        hits += lo <= 1.0 <= hi
    # nominal 95%; percentile bootstrap on skewed data undercovers a little
    assert 0.88 <= hits / 200 <= 0.99


def test_mean_ci_width_shrinks_with_n():
    rng = np.random.default_rng(0)
    w = []
    for n in (30, 300):
        _, lo, hi = mean_ci(rng.normal(size=n), n_boot=2000)
        w.append(hi - lo)
    assert w[1] < w[0] / 2


def test_constant_data_gives_zero_width():
    m, lo, hi = mean_ci([0.5] * 10, n_boot=100)
    assert m == lo == hi == 0.5


def test_paired_detects_small_consistent_difference():
    # b is a lot noisier between samples than the gap, but the gap is the
    # same on every sample: an unpaired test would miss it, a paired one not
    rng = np.random.default_rng(0)
    base = rng.lognormal(0, 1, size=64)
    a, b = base, base * 1.05
    r = paired(a, b, n_boot=2000)
    assert r.significant and r.verdict() == "A"
    assert r.frac_a_lt_b == 1.0
    assert r.ratio_hi < 1.0
    assert r.p < 0.01


def test_paired_not_significant_for_noise():
    rng = np.random.default_rng(3)
    a = rng.normal(1, 0.5, size=64)
    b = a + rng.normal(0, 0.5, size=64) * np.where(rng.random(64) < 0.5, 1, -1)
    b = b - b.mean() + a.mean()  # exactly equal means
    r = paired(a, b, n_boot=2000)
    assert not r.significant and r.verdict() == "ns"
    assert r.p > 0.5


def test_paired_needs_same_length():
    with pytest.raises(ValueError):
        paired([1, 2, 3], [1, 2])


def test_ppl_delta_ci():
    nb = np.log(np.full(32, 10.0))
    nt = nb + 0.1
    d, lo, hi = ppl_delta_ci(nb, nt, n_boot=200)
    assert d == pytest.approx(10 * (np.exp(0.1) - 1))
    assert lo == pytest.approx(d) and hi == pytest.approx(d)


def test_row_cis_old_and_new_rows():
    assert row_cis({"kl_mean": 0.1}) is None
    ps = {"kl_mean": [0.1, 0.2, 0.3], "top1": [0.9, 0.8, 0.7], "nll_base": [2, 2, 2], "nll_test": [2.1, 2.2, 2.3], "kl_max": [1, 2, 3]}
    c = row_cis({"per_sample": ps}, n_boot=200)
    assert c["n"] == 3
    m, lo, hi = c["kl_mean"]
    assert m == pytest.approx(0.2) and 0.1 <= lo <= m <= hi <= 0.3
