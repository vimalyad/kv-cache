"""The tiers and auto views of scripts/tables.py."""

from tests.test_tables import _row, _tables, _write


def _ps(k, n=6):
    return {"kl_mean": [k * (1 + 0.05 * i) for i in range(n)], "top1": [0.9] * n, "nll_base": [2.0] * n,
            "nll_test": [2.05] * n, "kl_max": [1.0] * n}


def test_tiers_view_paired(tmp_path, capsys):
    meta = {"model": "org/T-7B", "dataset": "pg19", "context": 8192, "spread": True}
    c = "cuda:bf16:0.1>cpu:kivi4:0.4>disk:kivi2"
    rows = [_row("tiered:chain=cpu:kivi4,block=64", 0.002, _ps(0.002))]
    for p, k in (("recency", 0.015), ("score", 0.03), ("score_norm", 0.013)):
        rows.append(_row(f"tiered:chain={c},policy={p},block=64", k, _ps(k)))
    _write(tmp_path, "kl_t_1.json", meta, rows)
    t = _tables(tmp_path)
    t.OPT.spread = True
    t.tiers()
    out = capsys.readouterr().out
    assert "score_norm vs recency | **0.867" in out
    assert f"{c} (recency) vs all kivi4 | **7.5" in out


def test_auto_view(tmp_path, capsys):
    meta = {"model": "org/A-7B", "dataset": "pg19", "context": 2048, "spread": True}
    t = _tables(tmp_path)
    rows = []
    for _, plain, cent, au in t.AUTO_GROUPS:
        rows += [_row(plain, 1.0, _ps(1.0)), _row(cent, 0.01, _ps(0.01)), _row(au, 0.01, _ps(0.01))]
    rows[2]["centered_k"], rows[2]["centered_v"] = [1.0, 0.0, 0.5], [0.0, 0.0, 0.0]
    _write(tmp_path, "kl_a_1.json", meta, rows)
    t.OPT.spread = True
    t.auto()
    out = capsys.readouterr().out
    assert "| int4 | 1 [1, 1] (0%) (c) |" in out  # auto equals the centered row
    assert "A-7B: K L0: 1.00, L2: 0.50; V none" in out
