"""Distribution level metrics between a baseline and a modified model."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def token_kl(base_logits: torch.Tensor, test_logits: torch.Tensor) -> torch.Tensor:
    """KL(p_base || p_test) for every position. Inputs [..., vocab]. Returns [...]."""
    lp = F.log_softmax(base_logits.float(), dim=-1)
    lq = F.log_softmax(test_logits.float(), dim=-1)
    return (lp.exp() * (lp - lq)).sum(-1).clamp(min=0)


def token_nll(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(logits.float().flatten(0, -2), labels.flatten(), reduction="none").view(labels.shape)


def token_stats(base_logits, test_logits, labels) -> dict:
    """Per token numbers we keep for each sample. Avoids holding full logits."""
    return {
        "kl": token_kl(base_logits, test_logits).cpu(),
        "agree": (base_logits.argmax(-1) == test_logits.argmax(-1)).cpu(),
        "nll_base": token_nll(base_logits, labels).cpu(),
        "nll_test": token_nll(test_logits, labels).cpu(),
    }


def summarize(stats: list[dict]) -> dict:
    """Combine the per sample outputs of token_stats."""
    kl = torch.cat([s["kl"] for s in stats]).double()
    q = torch.quantile(kl.float(), torch.tensor([0.5, 0.9, 0.99, 0.999]))
    nb = torch.cat([s["nll_base"] for s in stats])
    nt = torch.cat([s["nll_test"] for s in stats])
    return {
        "kl_mean": kl.mean().item(),
        "kl_median": q[0].item(),
        "kl_p90": q[1].item(),
        "kl_p99": q[2].item(),
        "kl_p999": q[3].item(),
        "kl_max": kl.max().item(),
        "top1_agree": torch.cat([s["agree"] for s in stats]).float().mean().item(),
        "ppl_base": nb.mean().exp().item(),
        "ppl_test": nt.mean().exp().item(),
        "n_tokens": kl.numel(),
    }


def per_sample(stats: list[dict]) -> dict:
    """One number per sample for each metric, so CIs can be computed later by
    resampling samples (tokens inside one sample are correlated)."""

    def r(xs):
        return [float(f"{float(x):.6g}") for x in xs]

    return {
        "kl_mean": r(s["kl"].double().mean() for s in stats),
        "kl_max": r(s["kl"].max() for s in stats),
        "top1": r(s["agree"].float().mean() for s in stats),
        "nll_base": r(s["nll_base"].double().mean() for s in stats),
        "nll_test": r(s["nll_test"].double().mean() for s in stats),
    }
