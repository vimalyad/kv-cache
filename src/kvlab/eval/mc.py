"""Multiple choice accuracy and flips (Dutta et al. 2024) under compressed KV caches.

MMLU, 5-shot, plain text prompt ending in "Answer:". The answer is the
letter with the highest logit among A/B/C/D at the next position. The last
prompt token is fed on top of the compressed cache, so the answer
distribution is computed entirely from the compressed prompt cache.

Reported per method: accuracy, flip rate (fraction of questions whose
correctness differs from the baseline cache), answer change rate, KL on the
4-way answer distribution and on the full next token distribution.

    python -m kvlab.eval.mc --model Qwen/Qwen2.5-7B-Instruct --n 500 --methods identity int4 kivi2
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import torch

from kvlab.eval import common
from kvlab.eval.kl import pick_device
from kvlab.metrics.divergence import token_kl

LETTERS = "ABCD"


def fmt_question(ex: dict, with_answer: bool) -> str:
    s = ex["question"].strip() + "\n"
    s += "".join(f"{l}. {c}\n" for l, c in zip(LETTERS, ex["choices"]))
    s += "Answer:"
    if with_answer:
        s += f" {LETTERS[ex['answer']]}\n\n"
    return s


def build_prompt(ex: dict, shots: list[dict]) -> str:
    subj = ex["subject"].replace("_", " ")
    head = f"The following are multiple choice questions (with answers) about {subj}.\n\n"
    return head + "".join(fmt_question(s, True) for s in shots) + fmt_question(ex, False)


def letter_ids(tok) -> list[int]:
    """Token id of " A" etc. right after "Answer:" (robust to sentencepiece prefixes)."""
    probe = tok("Answer:", add_special_tokens=False).input_ids
    out = []
    for l in LETTERS:
        full = tok("Answer: " + l, add_special_tokens=False).input_ids
        assert full[: len(probe)] == probe, "tokenizer merges across the prompt boundary"
        out.append(full[len(probe)] if len(full) == len(probe) + 1 else full[-1])
    assert len(set(out)) == 4, out
    return out


def load_mmlu(n: int, seed: int, shots: int):
    from datasets import load_dataset

    test = load_dataset("cais/mmlu", "all", split="test")
    dev = load_dataset("cais/mmlu", "all", split="dev")
    by_subj = {}
    for ex in dev:
        by_subj.setdefault(ex["subject"], []).append(ex)
    idx = list(range(len(test)))
    random.Random(seed).shuffle(idx)
    return [(test[i], by_subj[test[i]["subject"]][:shots]) for i in idx[:n]]


def kl4(p_logits: torch.Tensor, q_logits: torch.Tensor) -> float:
    return token_kl(p_logits, q_logits).item()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--methods", nargs="+", default=["identity", "int4", "kivi2"])
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--shots", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default="results")
    args = ap.parse_args(argv)

    device = pick_device(args.device)
    tok, model = common.load_model(args.model, device, args.dtype)
    need_scores, need_acc = common.needs(args.methods)
    if "identity" not in args.methods:
        args.methods = ["identity"] + args.methods
    lids = torch.tensor(letter_ids(tok), device=device)

    rows = []
    t0 = time.time()
    for qi, (ex, shots) in enumerate(load_mmlu(args.n, args.seed, args.shots)):
        ids = tok(build_prompt(ex, shots)).input_ids
        ids = torch.tensor([ids], device=device)
        pre = common.prefill(model, ids, need_scores, need_acc)
        base = None
        for spec in args.methods:
            m = common.resolve(spec, pre.ctx_len)
            cache, kv_len, nb, full = common.compress(pre.cache, m, pre.ctx_len, pre.scores)
            logits = common.step(model, cache, pre.last, pre.ctx_len, kv_len)[-1].float()
            del cache
            if spec == "identity":
                base = logits
            pred = int(logits[lids].argmax())
            rows.append({
                "q": qi, "subject": ex["subject"], "method": spec, "prompt_len": ids.shape[1],
                "answer": ex["answer"], "pred": pred, "correct": pred == ex["answer"],
                "probs": logits[lids].softmax(-1).tolist(),
                "kl4": kl4(base[lids], logits[lids]), "kl_full": kl4(base, logits),
                "kv_len": kv_len, "mem": nb / full,
            })
        if qi % 50 == 0:
            print(f"{qi} len={ids.shape[1]} {time.time() - t0:.0f}s", flush=True)

    summary = summarize(rows, args.methods)
    for s in summary:
        print(f"{s['method']:40s} acc={s['acc']:.3f} flips={s['flip_rate']:.3f} changed={s['changed']:.3f} "
              f"kl4={s['kl4']:.4f} kl_full={s['kl_full']:.4f} mem={s['mem']:.3f}")
    meta = common.meta(args, device)
    meta["seconds"] = round(time.time() - t0, 1)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    name = f"mc_mmlu_{args.model.split('/')[-1]}_{int(time.time())}.json"
    (out / name).write_text(json.dumps({"meta": meta, "summary": summary, "rows": rows}, indent=1))
    print(f"wrote {out / name}")


def summarize(rows, methods):
    base = {r["q"]: r for r in rows if r["method"] == "identity"}
    out = []
    for spec in methods:
        rs = [r for r in rows if r["method"] == spec]
        if not rs:
            continue
        n = len(rs)
        flips = [r["correct"] != base[r["q"]]["correct"] for r in rs]
        out.append({
            "method": spec, "n": n,
            "acc": sum(r["correct"] for r in rs) / n,
            "flip_rate": sum(flips) / n,
            "right_to_wrong": sum(base[r["q"]]["correct"] and not r["correct"] for r in rs) / n,
            "wrong_to_right": sum(not base[r["q"]]["correct"] and r["correct"] for r in rs) / n,
            "changed": sum(r["pred"] != base[r["q"]]["pred"] for r in rs) / n,
            "kl4": sum(r["kl4"] for r in rs) / n,
            "kl_full": sum(r["kl_full"] for r in rs) / n,
            "mem": sum(r["mem"] for r in rs) / n,
            "prompt_len": sum(r["prompt_len"] for r in rs) / n,
        })
    return out


if __name__ == "__main__":
    main()
