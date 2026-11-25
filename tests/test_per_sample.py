import torch

from kvlab.eval.kl import make_samples
from kvlab.metrics.divergence import per_sample, summarize, token_stats


def _stats(n=5, T=16, V=32):
    torch.manual_seed(0)
    out = []
    for _ in range(n):
        base, test = torch.randn(T, V), torch.randn(T, V)
        out.append(token_stats(base, test, torch.randint(0, V, (T,))))
    return out


def test_per_sample_means_match_summary():
    st = _stats()
    ps = per_sample(st)
    s = summarize(st)
    assert all(len(v) == 5 for v in ps.values())
    # equal length samples: mean of per sample means is the token mean
    assert abs(sum(ps["kl_mean"]) / 5 - s["kl_mean"]) < 1e-5 * max(1, s["kl_mean"])
    assert abs(sum(ps["top1"]) / 5 - s["top1_agree"]) < 1e-6
    assert abs(max(ps["kl_max"]) - s["kl_max"]) < 1e-4 * s["kl_max"]
    nb = torch.tensor(ps["nll_base"]).double().mean().exp().item()
    assert abs(nb - s["ppl_base"]) < 1e-4 * s["ppl_base"]


class _Tok:
    def __call__(self, text, return_tensors=None):
        class R:
            input_ids = torch.arange(len(text.split())).unsqueeze(0)

        return R()


def test_make_samples_default_and_spread():
    text = " ".join(["w"] * 100)
    a = make_samples(_Tok(), text, 10, 3)
    assert a[:, 0].tolist() == [0, 10, 20]
    b = make_samples(_Tok(), text, 10, 3, spread=True)
    starts = b[:, 0].tolist()
    assert starts[0] == 0 and starts[-1] == 90 and starts[0] < starts[1] < starts[2]
    assert make_samples(_Tok(), text, 10, 50).shape == (10, 10)
