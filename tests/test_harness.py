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
