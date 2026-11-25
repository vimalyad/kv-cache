import torch

from kvlab.eval import common
from kvlab.eval.mc import summarize as mc_summary
from kvlab.eval.needle import extract_number, insert_at_depth
from kvlab.eval.qa import best_em, best_f1, clean
from tests.test_harness import tiny_model


def _model():
    from kvlab.caches import scoring  # noqa: F401  registers "kvlab"
    m = tiny_model()
    m.config._attn_implementation = "kvlab"
    return m


def _reference_greedy(model, ids, n):
    out = []
    with torch.no_grad():
        for _ in range(n):
            nxt = int(model(input_ids=ids).logits[0, -1].argmax())
            out.append(nxt)
            ids = torch.cat([ids, torch.tensor([[nxt]])], 1)
    return out


def test_greedy_identity_matches_full_recompute():
    model = _model()
    ids = torch.randint(0, 128, (1, 30))
    pre = common.prefill(model, ids, need_scores=False, need_acc=False)
    cache, kv_len, _, _ = common.compress(pre.cache, common.resolve("identity", pre.ctx_len), pre.ctx_len)
    out, first = common.greedy(model, cache, kv_len, pre.ctx_len, pre.last, 8)
    assert out == _reference_greedy(model, ids, 8)
    with torch.no_grad():
        ref_first = model(input_ids=ids).logits[0, -1]
    assert torch.allclose(first, ref_first, atol=1e-4)


def test_lossless_eviction_matches_identity_and_cache_is_copied():
    model = _model()
    ids = torch.randint(0, 128, (1, 30))
    pre = common.prefill(model, ids, need_scores=True, need_acc=True, window=8)
    before = pre.cache.layers[0].keys.clone()
    outs = []
    for spec in ["identity", "streaming:budget=64", "snapkv:budget=64,window=8"]:
        m = common.resolve(spec, pre.ctx_len)
        cache, kv_len, _, _ = common.compress(pre.cache, m, pre.ctx_len, pre.scores)
        outs.append(common.greedy(model, cache, kv_len, pre.ctx_len, pre.last, 6)[0])
    assert outs[0] == outs[1] == outs[2]
    assert torch.equal(pre.cache.layers[0].keys, before)


def test_fractional_budget_and_real_eviction():
    model = _model()
    ids = torch.randint(0, 128, (1, 41))
    pre = common.prefill(model, ids, need_scores=True, need_acc=True, window=8)
    for spec in ["streaming:budget=0.25", "snapkv:budget=0.25,window=8", "h2o:budget=0.25"]:
        m = common.resolve(spec, pre.ctx_len)
        assert m.params["budget"] == 10 and m.name == spec
        cache, kv_len, nb, full = common.compress(pre.cache, m, pre.ctx_len, pre.scores)
        assert kv_len == 10 and abs(nb / full - 0.25) < 1e-6
        out, first = common.greedy(model, cache, kv_len, pre.ctx_len, pre.last, 4)
        assert len(out) == 4 and torch.isfinite(first).all()


def test_greedy_stops_on_stop_token():
    model = _model()
    ids = torch.randint(0, 128, (1, 20))
    ref = _reference_greedy(model, ids, 5)
    pre = common.prefill(model, ids, False, False)
    cache, kv_len, _, _ = common.compress(pre.cache, common.resolve("identity", pre.ctx_len), pre.ctx_len)
    out, _ = common.greedy(model, cache, kv_len, pre.ctx_len, pre.last, 5, stop_ids=[ref[2]])
    assert out == ref[: ref.index(ref[2])]


def test_needle_helpers():
    filler = "One two. Three four. Five six. Seven eight."
    s = insert_at_depth(filler, " NEEDLE.", 0.5)
    assert "NEEDLE" in s and s.replace(" NEEDLE.", "") == filler
    assert s.index("NEEDLE") > len(filler) // 2 - 2
    assert extract_number(" 123,456.") == "123456"
    assert extract_number("none") is None


def test_qa_scoring():
    assert best_f1("The Eiffel Tower", ["eiffel tower"]) == 1.0
    assert best_em("the Eiffel tower.", ["Eiffel Tower"]) == 1.0
    assert 0 < best_f1("Paris France", ["Paris"]) < 1
    assert clean("  yes\nbecause") == "yes"


def test_mc_flip_accounting():
    rows = []
    for q, (ans, base_pred, test_pred) in enumerate([(0, 0, 1), (1, 2, 1), (2, 2, 2), (3, 0, 1)]):
        for m, p in [("identity", base_pred), ("x", test_pred)]:
            rows.append({"q": q, "method": m, "pred": p, "correct": p == ans, "kl4": 0.0, "kl_full": 0.0,
                         "mem": 1.0, "prompt_len": 10})
    s = {r["method"]: r for r in mc_summary(rows, ["identity", "x"])}
    assert s["identity"]["flip_rate"] == 0 and s["identity"]["acc"] == 0.5
    assert s["x"]["acc"] == 0.5
    assert s["x"]["flip_rate"] == 0.5  # q0 right->wrong, q1 wrong->right
    assert s["x"]["changed"] == 0.75


def test_snapkv_window_shrinks_on_short_prompts():
    m = common.resolve("snapkv:budget=0.125", 200)
    assert m.params["budget"] == 25 and m.params["window"] == 12
    assert common.resolve("snapkv:budget=0.25", 8000).params.get("window", 32) == 32
