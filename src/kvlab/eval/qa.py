"""LongBench QA (question after a long document) under compressed KV caches.

Uses the LongBench prompts and the token F1 from its eval code. Long
documents are cut in the middle so the prompt fits in --max-len tokens, as
LongBench does. Data comes from data.zip in the THUDM/LongBench dataset repo
(the dataset loading script does not work with recent `datasets`).

    python -m kvlab.eval.qa --model Qwen/Qwen2.5-7B-Instruct --tasks hotpotqa qasper \
        --methods identity kivi2 snapkv:budget=0.25
"""

from __future__ import annotations

import argparse
import json
import random
import re
import string
import time
import zipfile
from collections import Counter
from pathlib import Path

import torch

from kvlab.eval import common
from kvlab.eval.kl import pick_device
from kvlab.metrics.divergence import token_kl

PROMPTS = {
    "narrativeqa": (
        "You are given a story, which can be either a novel or a movie script, and a question. Answer the "
        "question asconcisely as you can, using a single phrase if possible. Do not provide any explanation."
        "\n\nStory: {context}\n\nNow, answer the question based on the story asconcisely as you can, using a "
        "single phrase if possible. Do not provide any explanation.\n\nQuestion: {input}\n\nAnswer:"
    ),
    "qasper": (
        "You are given a scientific article and a question. Answer the question as concisely as you can, "
        "using a single phrase or sentence if possible. If the question cannot be answered based on the "
        "information in the article, write \"unanswerable\". If the question is a yes/no question, answer "
        "\"yes\", \"no\", or \"unanswerable\". Do not provide any explanation.\n\nArticle: {context}\n\n Answer "
        "the question based on the above article as concisely as you can, using a single phrase or sentence "
        "if possible. If the question cannot be answered based on the information in the article, write "
        "\"unanswerable\". If the question is a yes/no question, answer \"yes\", \"no\", or \"unanswerable\". "
        "Do not provide any explanation.\n\nQuestion: {input}\n\nAnswer:"
    ),
    "hotpotqa": (
        "Answer the question based on the given passages. Only give me the answer and do not output any other "
        "words.\n\nThe following are given passages.\n{context}\n\nAnswer the question based on the given "
        "passages. Only give me the answer and do not output any other words.\n\nQuestion: {input}\nAnswer:"
    ),
    "2wikimqa": (
        "Answer the question based on the given passages. Only give me the answer and do not output any other "
        "words.\n\nThe following are given passages.\n{context}\n\nAnswer the question based on the given "
        "passages. Only give me the answer and do not output any other words.\n\nQuestion: {input}\nAnswer:"
    ),
    "multifieldqa_en": (
        "Read the following text and answer briefly.\n\n{context}\n\nNow, answer the following question based "
        "on the above text, only give me the answer and do not output any other words.\n\nQuestion: {input}\n"
        "Answer:"
    ),
}
MAX_NEW = {"narrativeqa": 64, "qasper": 64, "hotpotqa": 32, "2wikimqa": 32, "multifieldqa_en": 64}


# ------------------------------------------------------- LongBench scoring

def normalize_answer(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def f1(pred: str, gold: str) -> float:
    p, g = normalize_answer(pred).split(), normalize_answer(gold).split()
    common_ = Counter(p) & Counter(g)
    same = sum(common_.values())
    if same == 0:
        return 0.0
    prec, rec = same / len(p), same / len(g)
    return 2 * prec * rec / (prec + rec)


def best_f1(pred: str, golds: list[str]) -> float:
    return max(f1(pred, g) for g in golds)


def best_em(pred: str, golds: list[str]) -> float:
    return float(any(normalize_answer(pred) == normalize_answer(g) for g in golds))


def clean(pred: str) -> str:
    return pred.strip().split("\n")[0].strip()


# ---------------------------------------------------------------- data

def load_task(name: str) -> list[dict]:
    from huggingface_hub import hf_hub_download

    path = hf_hub_download("THUDM/LongBench", "data.zip", repo_type="dataset")
    with zipfile.ZipFile(path) as z:
        with z.open(f"data/{name}.jsonl") as f:
            return [json.loads(line) for line in f]


def build_prompt(tok, ex: dict, task: str, max_len: int) -> list[int]:
    """Chat formatted prompt, with the context cut in the middle to fit."""
    tmpl = PROMPTS[task]
    overhead = len(common.chat_ids(tok, tmpl.format(context="", input=ex["input"])))
    ctx = tok(ex["context"], add_special_tokens=False).input_ids
    room = max_len - overhead - 8
    if len(ctx) > room:
        half = room // 2
        context = tok.decode(ctx[:half]) + tok.decode(ctx[-half:])
    else:
        context = ex["context"]
    return common.chat_ids(tok, tmpl.format(context=context, input=ex["input"]))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--methods", nargs="+", default=["identity", "kivi2", "snapkv:budget=0.25"])
    ap.add_argument("--tasks", nargs="+", default=["hotpotqa", "qasper", "narrativeqa"])
    ap.add_argument("--n", type=int, default=100, help="examples per task")
    ap.add_argument("--max-len", type=int, default=8192)
    ap.add_argument("--min-len", type=int, default=0, help="skip examples with shorter prompts")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default="results")
    args = ap.parse_args(argv)

    device = pick_device(args.device)
    tok, model = common.load_model(args.model, device, args.dtype)
    stops = common.stop_ids(tok)
    need_scores, need_acc = common.needs(args.methods)
    if "identity" not in args.methods:
        args.methods = ["identity"] + args.methods

    rows = []
    t0 = time.time()
    for task in args.tasks:
        data = load_task(task)
        random.Random(args.seed).shuffle(data)
        done = 0
        for ex in data:
            if done >= args.n:
                break
            ids = build_prompt(tok, ex, task, args.max_len)
            if len(ids) < args.min_len:
                continue
            done += 1
            ids = torch.tensor([ids], device=device)
            pre = common.prefill(model, ids, need_scores, need_acc)
            base_logits, base_pred = None, None
            for spec in args.methods:
                m = common.resolve(spec, pre.ctx_len)
                cache, kv_len, nb, full = common.compress(pre.cache, m, pre.ctx_len, pre.scores)
                out, first = common.greedy(model, cache, kv_len, pre.ctx_len, pre.last, MAX_NEW[task], stops)
                del cache
                pred = clean(tok.decode(out))
                if spec == "identity":
                    base_logits, base_pred = first, pred
                rows.append({
                    "task": task, "id": ex.get("_id"), "method": spec, "prompt_len": ids.shape[1],
                    "pred": pred, "answers": ex["answers"],
                    "f1": best_f1(pred, ex["answers"]), "em": best_em(pred, ex["answers"]),
                    "f1_vs_base": f1(pred, base_pred) if base_pred else 1.0,
                    "same_as_base": normalize_answer(pred) == normalize_answer(base_pred),
                    "first_kl": token_kl(base_logits, first).item(), "kv_len": kv_len, "mem": nb / full,
                })
            print(f"{task} {done} len={ids.shape[1]} " + " ".join(
                f"{r['method'].split(':')[0]}={r['f1']:.2f}" for r in rows[-len(args.methods):]
            ), flush=True)

    summary = summarize(rows, args.methods)
    for s in summary:
        print(f"{s['task']:12s} {s['method']:40s} f1={s['f1']:.3f} em={s['em']:.3f} "
              f"f1_vs_base={s['f1_vs_base']:.3f} same={s['same_as_base']:.3f}")
    m = common.meta(args, device)
    m["seconds"] = round(time.time() - t0, 1)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    name = f"qa_{args.model.split('/')[-1]}_{int(time.time())}.json"
    (out / name).write_text(json.dumps({"meta": m, "summary": summary, "rows": rows}, indent=1))
    print(f"wrote {out / name}")


def summarize(rows, methods):
    out = []
    for task in dict.fromkeys(r["task"] for r in rows):
        for spec in methods:
            rs = [r for r in rows if r["task"] == task and r["method"] == spec]
            if not rs:
                continue
            mean = lambda k: sum(float(r[k]) for r in rs) / len(rs)
            out.append({"task": task, "method": spec, "n": len(rs), **{
                k: mean(k) for k in ("f1", "em", "f1_vs_base", "same_as_base", "first_kl", "mem", "prompt_len")
            }})
    return out


if __name__ == "__main__":
    main()
