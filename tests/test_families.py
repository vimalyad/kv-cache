"""Low rank, PyramidKV, merging and the token by token decode path."""

import torch

from kvlab.caches import scoring
from kvlab.caches.methods import parse
from kvlab.eval.kl import run_method
from kvlab.metrics.divergence import token_kl
from tests.test_harness import tiny_model


def _model():
    m = tiny_model()
    m.config._attn_implementation = "kvlab"
    return m


def _prefill_scores(model, ids, ctx_len):
    with torch.no_grad(), scoring.recording(scoring.Recorder(window=8)) as rec:
        cache = model(input_ids=ids[:, :ctx_len], use_cache=True).cache
    return cache, {"obs": rec.obs, "acc": rec.acc}


# ------------------------------------------------------------------ low rank

def test_undo_rope_recovers_k_proj_output():
    from kvlab.caches.lowrank import rope_cos_sin, undo_rope
    model = _model()
    ids = torch.randint(0, 128, (1, 30))
    seen = {}
    h = model.model.layers[1].self_attn.k_proj.register_forward_hook(lambda m, i, o: seen.update(k=o))
    with torch.no_grad():
        cache = model(input_ids=ids, use_cache=True).cache
    h.remove()
    k_pre = seen["k"].view(1, 30, 2, 16).transpose(1, 2)
    cos, sin = rope_cos_sin(model, torch.arange(30), "cpu")
    assert torch.allclose(undo_rope(cache.layers[1].keys.float(), cos, sin), k_pre, atol=1e-5)


def test_lowrank_full_rank_is_lossless():
    model = _model()
    ids = torch.randint(0, 128, (1, 50))
    with torch.no_grad():
        full = model(input_ids=ids).logits[0, 40:]
        cache = model(input_ids=ids[:, :40], use_cache=True).cache
    calib = torch.randint(0, 128, (4, 64))
    for spec in ["lowrank:kr=1,vr=1", "lowrank:kr=1,vr=1,rope=post"]:
        m = parse(spec)
        m.calibrate(model, calib, "cpu")
        out, nb, _ = run_method(model, cache, m, ids[:, 40:], 40, "cpu")
        assert torch.allclose(out, full, atol=1e-4)


def test_lowrank_error_and_bytes():
    model = _model()
    ids = torch.randint(0, 128, (1, 50))
    with torch.no_grad():
        full = model(input_ids=ids).logits[0, 40:]
        cache = model(input_ids=ids[:, :40], use_cache=True).cache
    calib = torch.randint(0, 128, (4, 64))
    full_bytes = sum((l.keys.numel() + l.values.numel()) * 4 for l in cache.layers)
    kls = []
    for r in (0.75, 0.5, 0.25):
        m = parse(f"lowrank:kr={r},vr={r},group=0")
        m.calibrate(model, calib, "cpu")
        out, nb, _ = run_method(model, cache, m, ids[:, 40:], 40, "cpu")
        kls.append(token_kl(full, out).mean().item())
        rep = m.report(full_bytes)
        # tiny model is fp32, latents are counted as 16 bit: ratio r/2, plus basis
        assert abs(rep["kv_bytes_ratio_nobasis"] - r / 2) < 1e-6
        assert nb > rep["kv_bytes_ratio_nobasis"] * full_bytes
    assert kls[0] < kls[1] < kls[2]


def test_rank_allocation_keeps_budget_and_favors_spread_spectra():
    from kvlab.caches.lowrank import allocate
    flat = torch.ones(64)
    steep = torch.tensor([100.0] * 8 + [0.01] * 56)
    r = allocate([flat, steep], budget=64, step=8, floor=8)
    assert sum(r) == 64 and r[0] > r[1]


def test_lowrank_energy_alloc_runs_and_matches_budget():
    model = _model()
    calib = torch.randint(0, 128, (4, 64))
    m = parse("lowrank:kr=0.5,vr=0.5,alloc=energy,step=4,group=1")
    m.calibrate(model, calib, "cpu")
    total_k = sum(r for (kind, _, _), r in m.ranks.items() if kind == "k")
    assert total_k == 2 * 2 * 8  # 2 layers x 2 heads x 16 dims x 0.5


# ------------------------------------------------------------------ pyramid

def test_pyramid_budgets_shape():
    from kvlab.caches.pyramid import pyramid_budgets
    b = pyramid_budgets(512, 32, 28, 20, 2048)
    assert b[0] > b[-1] and all(x >= y for x, y in zip(b, b[1:]))
    assert pyramid_budgets(512, 32, 28, 1, 2048) == [480] * 28


def test_pyramid_uniform_matches_snapkv():
    model = _model()
    ids = torch.randint(0, 128, (1, 50))
    cache, sc = _prefill_scores(model, ids, 40)
    snap, _, kv = run_method(model, cache, parse("snapkv:budget=16,window=8"), ids[:, 40:], 40, "cpu", sc)
    pyr, nb, _ = run_method(model, cache, parse("pyramid:budget=16,window=8,beta=1"), ids[:, 40:], 40, "cpu", sc)
    assert kv == 16
    assert torch.allclose(snap, pyr, atol=1e-5)
    # and the same for H2O selection
    h2o, _, _ = run_method(model, cache, parse("h2o:budget=16,recent=8"), ids[:, 40:], 40, "cpu", sc)
    pyr, _, _ = run_method(model, cache, parse("pyramid:budget=16,recent=8,beta=1,select=h2o"), ids[:, 40:], 40, "cpu", sc)
    assert torch.allclose(h2o, pyr, atol=1e-5)
    assert not scoring.KEY_BIAS  # cleared after the run


def test_pyramid_counts_kept_bytes():
    model = _model()
    ids = torch.randint(0, 128, (1, 50))
    cache, sc = _prefill_scores(model, ids, 40)
    m = parse("pyramid:budget=16,window=4,beta=4")
    _, nb, _ = run_method(model, cache, m, ids[:, 40:], 40, "cpu", sc)
    kept = m.report(0)["kept_by_layer"]
    assert kept[0] > kept[1]
    assert nb == sum(kept) * 2 * 16 * 2 * 4  # kept x heads x dim x (K,V) x fp32


# ------------------------------------------------------------------ merging

def test_merge_keeps_budget_and_differs_from_drop():
    model = _model()
    ids = torch.randint(0, 128, (1, 50))
    cache, sc = _prefill_scores(model, ids, 40)
    with torch.no_grad():
        full = model(input_ids=ids).logits[0, 40:]
    drop, _, _ = run_method(model, cache, parse("h2o:budget=16,recent=8"), ids[:, 40:], 40, "cpu", sc)
    for mode in ("avg", "bias"):
        out, _, kv = run_method(model, cache, parse(f"merge:budget=16,recent=8,mode={mode}"), ids[:, 40:], 40, "cpu", sc)
        assert kv == 16 and torch.isfinite(out).all()
        assert not torch.allclose(out, drop)
    # thr above any cosine: nothing merged, same as dropping
    out, _, _ = run_method(model, cache, parse("merge:budget=16,recent=8,thr=2"), ids[:, 40:], 40, "cpu", sc)
    assert torch.allclose(out, drop, atol=1e-5)
    assert token_kl(full, drop).mean() > 0


def test_merge_bias_is_exact_for_duplicate_keys():
    # if an evicted token is an exact copy of a kept one, mode=bias must give
    # the same attention output as keeping both
    import torch.nn.functional as F
    from kvlab.caches.scoring import _key_bias
    torch.manual_seed(0)
    k = torch.randn(1, 1, 6, 8)
    v = torch.randn(1, 1, 6, 8)
    k[..., 5, :] = k[..., 2, :]
    q = torch.randn(1, 1, 1, 8)
    ref = F.scaled_dot_product_attention(q, k, v)
    kept = [0, 1, 2, 3, 4]
    v2 = v[..., kept, :].clone()
    v2[..., 2, :] = (v[..., 2, :] + v[..., 5, :]) / 2
    bias = torch.zeros(1, 1, 5)
    bias[..., 2] = torch.log(torch.tensor(2.0))
    out = F.scaled_dot_product_attention(q, k[..., kept, :], v2, attn_mask=_key_bias(bias, q, k[..., kept, :]))
    assert torch.allclose(out, ref, atol=1e-5)


# ------------------------------------------------------------------ decode

def test_decode_path_matches_batch_and_budgets_hold():
    from kvlab.eval.decode import run_sample
    model = _model()
    ids = torch.randint(0, 128, (1, 61))
    specs = ["h2o:budget=16,recent=4", "h2o:budget=16,recent=4,decode=1",
             "streaming:budget=16,sinks=2,decode=1", "snapkv:budget=16,window=4,decode=1",
             "streaming:budget=64,sinks=2"]
    stats, floor = run_sample(model, ids, 40, 20, specs, "cpu")
    assert floor.max() < 1e-6  # step by step == one batched forward
    assert stats["full"]["kl"].max() == 0
    assert stats["streaming:budget=64,sinks=2"]["kl"].max() < 1e-6  # budget above context: lossless
    for s in specs[1:4]:
        kept = stats[s]["kept"]
        assert kept[0] == 17 and (kept == 17).all(), s  # budget + the new token, at every step
    grow = stats["h2o:budget=16,recent=4"]["kept"]
    assert grow[0] == 17 and grow[-1] == 36


def test_decode_static_row_matches_kl_harness():
    # a prefill only row in the decode path is the same as kl.py's physical eviction
    from kvlab.eval.decode import run_sample
    model = _model()
    ids = torch.randint(0, 128, (1, 61))
    cache, sc = _prefill_scores(model, ids, 40)
    base, _, _ = run_method(model, cache, parse("identity"), ids[:, 40:60], 40, "cpu")
    phys, _, _ = run_method(model, cache, parse("h2o:budget=16,recent=4"), ids[:, 40:60], 40, "cpu", sc)
    stats, _ = run_sample(model, ids, 40, 20, ["h2o:budget=16,recent=4"], "cpu")
    assert torch.allclose(stats["h2o:budget=16,recent=4"]["kl"], token_kl(base, phys), atol=1e-4)


def test_lowrank_sinks_are_exact_and_counted():
    model = _model()
    ids = torch.randint(0, 128, (1, 50))
    with torch.no_grad():
        cache = model(input_ids=ids[:, :40], use_cache=True).cache
    calib = torch.randint(0, 128, (4, 64))
    m = parse("lowrank:kr=0.25,vr=0.25,sinks=4,pc=1")
    m.calibrate(model, calib, "cpu")
    L = cache.layers[0]
    k2, v2, _ = m.apply(0, L.keys, L.values, {})
    assert torch.equal(k2[:, :, :4], L.keys[:, :, :4]) and torch.equal(v2[:, :, :4], L.values[:, :, :4])
    assert not torch.allclose(v2[:, :, 4:], L.values[:, :, 4:])
    # one group of both heads (32 dims) -> rank 8 latent for 36 tokens, plus
    # 4 exact sink tokens x 2 heads x 16 dims; K and V; 16 bit
    assert m.latent_bytes[0] == 2 * (36 * 8 * 2 + 4 * 2 * 16 * 2)


def test_inverted_pyramid_grows_with_depth():
    from kvlab.caches.pyramid import pyramid_budgets
    b = pyramid_budgets(512, 32, 28, 0.667, 2048)
    assert b[0] < b[-1] and abs(sum(b) / 28 - 480) < 10


def test_lowrank_exact_tokens_follow_attention():
    model = _model()
    ids = torch.randint(0, 128, (1, 50))
    cache, sc = _prefill_scores(model, ids, 40)
    calib = torch.randint(0, 128, (4, 64))
    m = parse("lowrank:kr=0.25,vr=0.25,sinks=2,exact=3")
    assert m.needs_scores and m.needs_acc
    m.calibrate(model, calib, "cpu")
    L = cache.layers[1]
    _, v2, _ = m.apply(1, L.keys, L.values, {"acc": sc["acc"]})
    top = sc["acc"][1][0].sum(0).topk(3).indices
    assert torch.equal(v2[:, :, top], L.values[:, :, top])
    assert torch.equal(v2[:, :, :2], L.values[:, :, :2])
