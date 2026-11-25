import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _tables(tmp_path):
    spec = importlib.util.spec_from_file_location("tables", ROOT / "scripts" / "tables.py")
    t = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(t)
    t.R = tmp_path
    return t


def _row(method, kl, per_sample=None):
    r = {"method": method, "kl_mean": kl, "top1_agree": 0.9, "ppl_base": 10.0, "ppl_test": 10.5,
         "kv_bytes_ratio": 0.25, "n_tokens": 256 * 4}
    if per_sample:
        r["per_sample"] = per_sample
    return r


def _write(tmp_path, name, meta, rows):
    (tmp_path / name).write_text(json.dumps({"meta": meta, "results": rows}))


def test_old_and_new_rows_both_print(tmp_path, capsys):
    meta = {"model": "org/Old-7B", "dataset": "pg19", "context": 2048}
    _write(tmp_path, "kl_old_1.json", meta, [_row("h2o:budget=512", 0.03), _row("snapkv:budget=512,window=32", 0.04)])
    ps = lambda k: {"kl_mean": [k, k * 1.1, k * 0.9, k], "top1": [0.9] * 4, "nll_base": [2.0] * 4,  # noqa: E731
                    "nll_test": [2.05] * 4, "kl_max": [1.0] * 4}
    meta2 = {"model": "org/New-7B", "dataset": "pg19", "context": 2048, "spread": False}
    _write(tmp_path, "kl_new_2.json", meta2, [_row("h2o:budget=512", 0.03, ps(0.03)), _row("snapkv:budget=512,window=32", 0.04, ps(0.04))])
    # other datasets are filtered out by default
    _write(tmp_path, "kl_code_3.json", {**meta2, "dataset": "code"}, [_row("h2o:budget=512", 9.0)])
    t = _tables(tmp_path)
    t.quant()
    out = capsys.readouterr().out
    line = [x for x in out.splitlines() if x.startswith("| H2O 25%")][0]
    new, old = [c.strip(" |") for c in line.split(" | ")[2:4]]
    assert new.startswith("0.03 [") and old == "0.03"  # old file: point value, no CI
    t.sig()
    out = capsys.readouterr().out
    assert "H2O vs SnapKV" in out and "| - |" in out  # old model has no per sample data
