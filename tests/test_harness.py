import torch
from transformers import LlamaConfig, LlamaForCausalLM

from kvlab.caches.methods import fake_quant, parse
from kvlab.eval.kl import run_method
from kvlab.metrics.divergence import token_kl


def tiny_model():
    torch.manual_seed(0)
    cfg = LlamaConfig(
        vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512,
    )
    return LlamaForCausalLM(cfg).eval()


def test_fake_quant_error_shrinks_with_bits():
    x = torch.randn(2, 4, 64, 32)
    errs = [(fake_quant(x, b, -1, 32) - x).abs().mean().item() for b in (2, 4, 8)]
    assert errs[0] > errs[1] > errs[2]
    assert torch.equal(fake_quant(x, 16, -1), x)


def test_fake_quant_handles_padding():
    x = torch.randn(1, 2, 50, 16)
    y = fake_quant(x, 4, dim=-2, group=32)
    assert y.shape == x.shape


def _prefill(model, ctx_len=40, cont_len=10):
    ids = torch.randint(0, 128, (1, ctx_len + cont_len))
    with torch.no_grad():
        full = model(input_ids=ids).logits[0, ctx_len:]
        cache = model(input_ids=ids[:, :ctx_len], use_cache=True).cache
    return ids, full, cache


def test_identity_matches_full_forward():
    model = tiny_model()
    ids, full, cache = _prefill(model)
    out, _, _ = run_method(model, cache, parse("identity"), ids[:, 40:], 40, "cpu")
    assert torch.allclose(out, full, atol=1e-4)


def test_eviction_with_full_budget_is_lossless():
    # keeps all tokens, but goes through the explicit position / mask path
    model = tiny_model()
    ids, full, cache = _prefill(model)
    out, _, kv_len = run_method(model, cache, parse("streaming:budget=64,sinks=4"), ids[:, 40:], 40, "cpu")
    assert kv_len == 40
    assert torch.allclose(out, full, atol=1e-4)


def test_eviction_changes_output_and_shrinks_cache():
    model = tiny_model()
    ids, full, cache = _prefill(model)
    out, _, kv_len = run_method(model, cache, parse("streaming:budget=16,sinks=4"), ids[:, 40:], 40, "cpu")
    assert kv_len == 16
    assert token_kl(full, out).mean() > 0


def test_method_does_not_mutate_original_cache():
    model = tiny_model()
    ids, _, cache = _prefill(model)
    before = cache.layers[0].keys.clone()
    run_method(model, cache, parse("int2"), ids[:, 40:], 40, "cpu")
    assert torch.equal(cache.layers[0].keys, before)


def _model_kvlab():
    from kvlab.caches import scoring  # noqa: F401  registers "kvlab"
    m = tiny_model()
    m.config._attn_implementation = "kvlab"
    return m


def test_kvlab_attention_matches_sdpa():
    from kvlab.caches import scoring
    model = tiny_model()
    ids = torch.randint(0, 128, (1, 50))
    with torch.no_grad():
        ref = model(input_ids=ids).logits
        model.config._attn_implementation = "kvlab"
        with scoring.recording(scoring.Recorder(window=8)) as rec:
            out = model(input_ids=ids).logits
    assert torch.allclose(ref, out, atol=1e-5)
    # obs: each of the 8 window queries contributes total mass 1, averaged over the GQA group
    assert torch.allclose(rec.obs[0].sum(-1), torch.full((1, 2), 8.0), atol=1e-4)
    assert torch.allclose(rec.acc[1].sum(-1), torch.full((1, 2), 50.0), atol=1e-3)


def test_score_based_eviction_runs():
    from kvlab.caches import scoring
    model = _model_kvlab()
    ids = torch.randint(0, 128, (1, 50))
    with torch.no_grad(), scoring.recording(scoring.Recorder(window=8)) as rec:
        cache = model(input_ids=ids[:, :40], use_cache=True).cache
    sc = {"obs": rec.obs, "acc": rec.acc}
    for spec in ["snapkv:budget=16,window=8", "h2o:budget=16,recent=8"]:
        out, _, kv_len = run_method(model, cache, parse(spec), ids[:, 40:], 40, "cpu", sc)
        assert kv_len == 16 and torch.isfinite(out).all()


def test_method_flags_survive_construction():
    assert parse("snapkv:budget=8").needs_scores and parse("snapkv:budget=8").evicts
    assert parse("h2o:budget=8").needs_scores
    assert parse("streaming:budget=8").evicts and not parse("streaming:budget=8").needs_scores
    assert not parse("int4").evicts


def test_hadamard_is_orthonormal_and_quant_roundtrips():
    from kvlab.caches.methods import hadamard
    H = hadamard(64, "cpu")
    assert torch.allclose(H @ H.T, torch.eye(64), atol=1e-5)
    k = torch.randn(1, 2, 40, 64)
    out, _, _ = parse("had:bits=16").apply(0, k, k, {})
    assert torch.allclose(out, k, atol=1e-5)


def test_hadamard_helps_with_a_constant_outlier_channel():
    # one huge near constant channel, the case per token quant handles badly
    torch.manual_seed(0)
    k = torch.randn(1, 2, 256, 64)
    k[..., 3] += 100.0
    def err(x):
        c = lambda t: t - t.mean(-2, keepdim=True)
        return (c(x - k).norm() / c(k).norm()).item()
    plain, _, _ = parse("quant:bits=4,group=32").apply(0, k, k, {})
    rot, _, _ = parse("had:bits=4,group=32").apply(0, k, k, {})
    assert err(rot) < 0.5 * err(plain)


def test_constant_key_offset_does_not_change_attention_output():
    # the property centering relies on: the same vector added to every key
    # (cached and new) shifts all scores of a query equally
    import torch.nn.functional as F
    q, k, v = torch.randn(3, 1, 4, 30, 16).unbind(0)
    c = torch.randn(1, 4, 1, 16) * 50
    a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    b = F.scaled_dot_product_attention(q, k + c, v, is_causal=True)
    assert torch.allclose(a, b, atol=1e-3)


def test_centering_fixes_constant_channel():
    torch.manual_seed(0)
    k = torch.randn(1, 2, 256, 64)
    k[..., 3] += 100.0
    c = lambda t: t - t.mean(-2, keepdim=True)
    err = lambda x: (c(x - k).norm() / c(k).norm()).item()
    plain, _, _ = parse("quant:bits=4,group=32").apply(0, k, k, {})
    cent, _, _ = parse("quant:bits=4,group=32,center=1").apply(0, k, k, {})
    assert err(cent) < 0.2 * err(plain)
