"""Bootstrap confidence intervals over samples.

Tokens inside one sample are strongly correlated (same text, same cache), so
the unit we resample is the sample, never the token. Optionally samples can be
grouped into clusters (e.g. the PG-19 book a sample came from) and whole
clusters are resampled instead.

All statistics here are ratios of weighted sums, so a bootstrap replicate is
just a vector of weights over samples (how often each sample was drawn). That
keeps everything vectorized and makes paired comparisons trivial: two methods
evaluated on the same samples share the same weights.

    from kvlab.metrics.stats import mean_ci, ppl_delta_ci, paired
    mean_ci(row["per_sample"]["kl_mean"])          # (point, lo, hi)
    paired(h2o["per_sample"]["kl_mean"], snap["per_sample"]["kl_mean"])
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

N_BOOT = 10_000


def weights(n: int, n_boot: int = N_BOOT, seed: int = 0, clusters=None) -> np.ndarray:
    """[n_boot, n] bootstrap weights. Each row sums to n (or to the size of
    the drawn clusters, when clusters are given)."""
    rng = np.random.default_rng(seed)
    if clusters is None:
        return rng.multinomial(n, np.full(n, 1.0 / n), size=n_boot).astype(np.float64)
    _, cid = np.unique(np.asarray(clusters), return_inverse=True)
    k = cid.max() + 1
    counts = rng.multinomial(k, np.full(k, 1.0 / k), size=n_boot).astype(np.float64)
    return counts[:, cid]


def _wmean(W, x):
    return (W * x).sum(1) / W.sum(1)


def _ci(point, reps, alpha):
    lo, hi = np.quantile(reps, [alpha / 2, 1 - alpha / 2])
    return float(point), float(lo), float(hi)


def mean_ci(x, alpha=0.05, n_boot=N_BOOT, seed=0, clusters=None, W=None):
    """Percentile bootstrap CI of the mean over samples. Returns (mean, lo, hi)."""
    x = np.asarray(x, dtype=np.float64)
    if W is None:
        W = weights(len(x), n_boot, seed, clusters)
    return _ci(x.mean(), _wmean(W, x), alpha)


def ppl_delta_ci(nll_base, nll_test, alpha=0.05, n_boot=N_BOOT, seed=0, clusters=None, W=None):
    """CI of PPL_test - PPL_base, with PPL = exp(mean token NLL). Samples have
    the same number of tokens, so the mean of per sample means is the token
    mean."""
    nb, nt = np.asarray(nll_base, np.float64), np.asarray(nll_test, np.float64)
    if W is None:
        W = weights(len(nb), n_boot, seed, clusters)
    point = np.exp(nt.mean()) - np.exp(nb.mean())
    return _ci(point, np.exp(_wmean(W, nt)) - np.exp(_wmean(W, nb)), alpha)


@dataclass
class Paired:
    mean_a: float
    mean_b: float
    diff: float  # mean(a) - mean(b)
    diff_lo: float
    diff_hi: float
    ratio: float  # mean(a) / mean(b)
    ratio_lo: float
    ratio_hi: float
    frac_a_lt_b: float  # fraction of samples where a < b
    p: float  # two sided bootstrap p value for diff == 0
    n: int

    @property
    def significant(self) -> bool:
        return self.diff_lo > 0 or self.diff_hi < 0

    def verdict(self, lower_is_better=True) -> str:
        """'A' / 'B' (which one is better) or 'ns'."""
        if not self.significant:
            return "ns"
        a_lower = self.diff_hi < 0
        return "A" if a_lower == lower_is_better else "B"


def paired(a, b, alpha=0.05, n_boot=N_BOOT, seed=0, clusters=None) -> Paired:
    """Compare two methods measured on the same samples (same order).

    The bootstrap resamples samples jointly for both, so sample to sample
    variation (some texts are just harder) cancels out of the difference."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    if a.shape != b.shape:
        raise ValueError(f"paired comparison needs the same samples, got {a.shape} vs {b.shape}")
    W = weights(len(a), n_boot, seed, clusters)
    ma, mb = _wmean(W, a), _wmean(W, b)
    d = ma - mb
    with np.errstate(divide="ignore", invalid="ignore"):
        r = ma / mb
        ratio = a.mean() / b.mean() if b.mean() else float("inf")
    _, dlo, dhi = _ci(0.0, d, alpha)
    _, rlo, rhi = _ci(0.0, r, alpha)
    p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
    return Paired(
        mean_a=float(a.mean()), mean_b=float(b.mean()),
        diff=float(a.mean() - b.mean()), diff_lo=dlo, diff_hi=dhi,
        ratio=float(ratio), ratio_lo=rlo, ratio_hi=rhi,
        frac_a_lt_b=float((a < b).mean()), p=float(p), n=len(a),
    )


def row_cis(row: dict, alpha=0.05, n_boot=N_BOOT, seed=0, clusters=None) -> dict | None:
    """CIs for one result row of kvlab.eval.kl, or None for old rows that
    have no per sample data."""
    ps = row.get("per_sample")
    if not ps:
        return None
    W = weights(len(ps["kl_mean"]), n_boot, seed, clusters)
    return {
        "kl_mean": mean_ci(ps["kl_mean"], alpha, W=W),
        "top1": mean_ci(ps["top1"], alpha, W=W),
        "ppl_delta": ppl_delta_ci(ps["nll_base"], ps["nll_test"], alpha, W=W),
        "n": len(ps["kl_mean"]),
    }
