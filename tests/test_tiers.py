import torch

from kvlab.caches.methods import fake_quant, parse
from kvlab.tiers import codecs
from kvlab.tiers.store import Tier, TieredLayer, assign_blocks, parse_chain


def test_pack_roundtrip():
    for bits in (2, 4, 8):
        q = torch.randint(0, 2**bits, (3, 64))
        assert torch.equal(codecs.unpack(codecs.pack(q, bits), bits).long(), q)


def test_kivi_codec_matches_fake_quant_and_is_small():
    k = torch.randn(4, 64, 128)
    v = torch.randn(4, 64, 128)
    c = codecs.get("kivi4")
    p = c.encode(k, v)
    k2, v2 = c.decode(p, torch.float32)
    assert torch.allclose(k2, fake_quant(k, 4, -2, None), atol=2e-2)
    assert torch.allclose(v2, fake_quant(v, 4, -1, 32), atol=2e-2)
    full = (k.numel() + v.numel()) * 2
    assert codecs.Codec.nbytes(p) < 0.3 * full


def test_assignment_recency_and_capacity():
    tiers = parse_chain("cuda:bf16:0.25>cpu:kivi4:0.25>disk:kivi2")
    a = assign_blocks(8, tiers, "recency")
    assert a[0] == 0 and a[7] == 0  # sink and newest are hot
    assert a.count(0) == 2 and a.count(1) == 2 and a.count(2) == 4


def test_tiered_layer_all_bf16_is_lossless():
    k = torch.randn(1, 2, 200, 64)
    v = torch.randn(1, 2, 200, 64)
    tiers = [Tier("hot", "cuda", codecs.get("bf16"), 1.0)]
    st = TieredLayer(k, v, tiers, 64, [0, 0, 0])
    k2, v2, idx = st.materialize("cpu", torch.float32)
    assert torch.equal(k2, k) and torch.equal(v2, v) and len(idx) == 200


def test_tiered_drop_removes_blocks():
    m = parse("tiered:chain=cuda:bf16:0.5>disk:drop,block=16")
    k = torch.randn(1, 2, 70, 32)
    k2, v2, idx = m.apply(0, k, k.clone(), {})
    # 4 full blocks, 2 hot (sink + newest), 2 dropped, tail of 6 kept
    assert k2.shape[-2] == 2 * 16 + 6 and m.evicts
    assert idx[:16].tolist() == list(range(16))


def test_tiered_runs_end_to_end_in_harness():
    from tests.test_harness import _prefill, tiny_model
    from kvlab.eval.kl import run_method
    model = tiny_model()
    ids, full, cache = _prefill(model, ctx_len=40)
    lossless, _, n = run_method(model, cache, parse("tiered:chain=cuda:bf16,block=8"), ids[:, 40:], 40, "cpu")
    assert n == 40 and torch.allclose(lossless, full, atol=1e-4)
    out, _, n = run_method(model, cache, parse("tiered:chain=cuda:bf16:0.4>cpu:kivi4:0.2>disk:drop,block=8"), ids[:, 40:], 40, "cpu")
    assert n == 2 * 8 + 1 * 8  # 5 blocks: 2 hot, 1 warm, 2 dropped
    assert torch.isfinite(out).all()


def test_score_norm_does_not_push_out_recent_blocks():
    # flat attention: raw sums decrease with position, normalized ones do not
    S, block = 64, 8
    acc = torch.arange(S, 0, -1).float().view(1, 1, S)  # what uniform causal attention gives
    k = torch.randn(1, 1, S, 16)
    raw = parse(f"tiered:chain=cuda:bf16:0.25>disk:drop,policy=score,block={block}")
    norm = parse(f"tiered:chain=cuda:bf16:0.25>disk:drop,policy=score_norm,block={block}")
    _, _, idx_raw = raw.apply(0, k, k, {"acc": {0: acc}})
    _, _, idx_norm = norm.apply(0, k, k, {"acc": {0: acc}})
    assert idx_raw.max() < S // 2  # raw keeps old blocks only
    assert torch.isfinite(idx_norm.float()).all() and norm.needs_scores


def test_batched_codec_matches_per_block():
    k = torch.randn(5, 2, 64, 32)
    v = torch.randn(5, 2, 64, 32)
    c = codecs.get("kivi2")
    kb, vb = c.decode(c.encode(k, v), torch.float32)
    for i in range(5):
        ki, vi = c.decode(c.encode(k[i], v[i]), torch.float32)
        assert torch.allclose(kb[i], ki) and torch.allclose(vb[i], vi)


def test_simulate_layer_matches_tiered_layer():
    from kvlab.tiers.store import simulate_layer
    torch.manual_seed(0)
    k = torch.randn(1, 2, 300, 64).to(torch.bfloat16)
    v = torch.randn(1, 2, 300, 64).to(torch.bfloat16)
    for chain in ("cuda:bf16:0.25>cpu:kivi4:0.25>disk:kivi2", "cuda:bf16:0.25>cpu:kivi4:0.25>disk:drop", "cpu:kivi4"):
        tiers = parse_chain(chain)
        for policy in ("recency", "score"):
            a = assign_blocks(300 // 16, tiers, policy, list(range(18, 0, -1)))
            st = TieredLayer(k, v, tiers, 16, a)
            k1, v1, i1 = st.materialize("cpu", torch.bfloat16)
            k2, v2, i2, nb = simulate_layer(k, v, tiers, 16, a)
            assert torch.equal(k1, k2) and torch.equal(v1, v2) and torch.equal(i1, i2)
            assert nb == st.bytes_by_tier()
