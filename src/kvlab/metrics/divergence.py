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


def summarize(kl: torch.Tensor, base_logits, test_logits, labels) -> dict:
    """kl, labels: [N]; logits: [N, vocab] (already flattened over samples)."""
    kl = kl.double()
    q = torch.quantile(kl.float(), torch.tensor([0.5, 0.9, 0.99, 0.999], device=kl.device))
    top1_b = base_logits.argmax(-1)
    top1_t = test_logits.argmax(-1)
    nll_b = token_nll(base_logits, labels)
    nll_t = token_nll(test_logits, labels)
    return {
        "kl_mean": kl.mean().item(),
        "kl_median": q[0].item(),
        "kl_p90": q[1].item(),
        "kl_p99": q[2].item(),
        "kl_p999": q[3].item(),
        "kl_max": kl.max().item(),
        "top1_agree": (top1_b == top1_t).float().mean().item(),
        "ppl_base": nll_b.mean().exp().item(),
        "ppl_test": nll_t.mean().exp().item(),
        "n_tokens": kl.numel(),
    }
