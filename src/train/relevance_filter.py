"""Relevance filter: a small cross-encoder that decides, per retrieved entry, whether it answers the question.

Wide search (src.train.wide_retrieval) showed that taking the top 8 entries and keeping only those that answer the
question helps, with the 235B teacher as the judge. The teacher can't run on the free gateway, so this trains a small
cross-encoder on the teacher's judgments and uses it the same way ("fallback": the relevant entries, at most 4; if none
passes, the usual top 2).

No test question is used for training: questions come from the paraphrase set and the knowledge base's own questions;
any question whose top-2 entries include the gold entry of a test question (sets A, B, C) is left out, so the filter
never sees a pair from a discussion the tests ask about. The teacher's labels on sets A and B (wide_*_relevance.jsonl)
are used only to check agreement.

Usage:
    V=$ZOLAK_VENVS/vllm/bin/python T=$ZOLAK_VENVS/train/bin/python
    $T -m src.train.relevance_filter pairs                           # questions + top-8 candidates (CPU)
    CUDA_VISIBLE_DEVICES=$ZOLAK_TEACHER_GPUS $V -m src.train.relevance_filter label   # teacher labels
    CUDA_VISIBLE_DEVICES=$ZOLAK_GPU $T -m src.train.relevance_filter train --base cross-encoder/mmarco-mMiniLMv2-L12-H384-v1 \
        --out $ZOLAK_MODELS/zolak-relevance
    $T -m src.train.relevance_filter check --model $ZOLAK_MODELS/zolak-relevance
    $T -m src.train.relevance_filter apply --model $ZOLAK_MODELS/zolak-relevance \
        --src data/interim/eval_2026-12_noswap --out data/interim/small_A
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "space"))

WORK = Path("data/interim/relfilter")
TESTS = {"A": "data/interim/eval_2026-12_noswap/tests.jsonl", "B": "data/interim/newtopics/questions.jsonl",
         "C": "data/interim/voicetopics/questions.jsonl"}
TEACHER_LABELS = {"A": ("data/interim/eval_2026-12_noswap", "data/interim/wide_A_relevance.jsonl"),
                  "B": ("data/interim/newtopics_newkb", "data/interim/wide_B_relevance.jsonl")}


def _load(p: str | Path) -> list[dict]:
    return [json.loads(l) for l in open(p, encoding="utf-8")]


def _records(index: str) -> dict[str, dict]:
    return {r["id"]: r for r in _load(Path(index) / "kb.jsonl")}


def pair_text(rec: dict) -> str:
    from retriever import doc_text
    return doc_text(rec)


# ---------------------------------------------------------------- pairs
def cmd_pairs(args) -> None:
    from retriever import HybridRetriever
    gold, test_q = set(), set()
    for p in TESTS.values():
        if Path(p).exists():
            for t in _load(p):
                if t.get("gold"):
                    gold.add(t["gold"])
                test_q.add(t["query"].strip())
    qs = [(q["query"], q["style"]) for q in _load(args.paraphrases)]
    own = [(r["question"], "kb") for r in _records(args.index).values() if r.get("source") in ("thread", "post")]
    rnd = random.Random(0)
    rnd.shuffle(own)
    qs += own
    retr = HybridRetriever(args.index, device=args.device)
    out, skipped, seen = [], Counter(), set()
    for q, style in qs:
        q = q.strip()
        if q in test_q or q in seen:
            skipped["test_or_duplicate"] += 1
            continue
        cands = retr.top_entries(q, k=args.k)
        if any(c["id"] in gold or set(c.get("members", [])) & gold for c in cands[:2]):
            skipped["near_test_gold"] += 1
            continue
        seen.add(q)
        out.append({"qid": len(out), "query": q, "style": style, "cands": [c["id"] for c in cands]})
        if len(out) >= args.n:
            break
    WORK.mkdir(parents=True, exist_ok=True)
    with (WORK / "pairs.jsonl").open("w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(out)} questions ({dict(Counter(r['style'] for r in out))}), skipped {dict(skipped)}, "
          f"{sum(len(r['cands']) for r in out)} pairs -> {WORK / 'pairs.jsonl'}")


# ---------------------------------------------------------------- label
def cmd_label(args) -> None:
    from prompts import format_context
    from src.train.wide_retrieval import PROMPT, SCHEMA
    recs = _records(args.index)
    qs = _load(WORK / "pairs.jsonl")
    cache_path = WORK / "labels.jsonl"
    done = {(r["qid"], r["id"]) for r in _load(cache_path)} if cache_path.exists() else set()
    jobs = [(q, cid) for q in qs for cid in q["cands"] if (q["qid"], cid) not in done]
    print(f"{len(jobs)} pairs to label ({len(done)} cached)", flush=True)
    if not jobs:
        return
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import GuidedDecodingParams
    from src.ingest.distill import TEACHER
    llm = LLM(model=TEACHER, tensor_parallel_size=args.tp, max_model_len=4096, gpu_memory_utilization=0.90)
    params = SamplingParams(temperature=0, max_tokens=300, guided_decoding=GuidedDecodingParams(json=SCHEMA))
    for s in range(0, len(jobs), 5000):   # write as we go
        part = jobs[s: s + 5000]
        outs = llm.chat([[{"role": "user", "content": PROMPT.format(ctx=format_context([recs[cid]]), q=q["query"])}]
                         for q, cid in part], params, use_tqdm=False)
        with cache_path.open("a", encoding="utf-8") as f:
            for (q, cid), o in zip(part, outs):
                try:
                    ok = bool(json.loads(o.outputs[0].text)["answers"])
                except (json.JSONDecodeError, KeyError):
                    continue
                f.write(json.dumps({"qid": q["qid"], "id": cid, "answers": ok}) + "\n")
        print(f"labelled {s + len(part)}/{len(jobs)}", flush=True)


# ---------------------------------------------------------------- train / score
def auc(scores: list[float], labels: list[int]) -> float:
    pos = sum(labels)
    neg = len(labels) - pos
    if not pos or not neg:
        return float("nan")
    order = sorted(range(len(scores)), key=lambda i: scores[i])
    rank_sum, i = 0.0, 0
    while i < len(order):   # average ranks for ties
        j = i
        while j + 1 < len(order) and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        for k in range(i, j + 1):
            if labels[order[k]]:
                rank_sum += (i + j) / 2 + 1
        i = j + 1
    return (rank_sum - pos * (pos + 1) / 2) / (pos * neg)


def prf(scores: list[float], labels: list[int], thr: float) -> tuple[float, float, float, float]:
    tp = sum(s >= thr and y for s, y in zip(scores, labels))
    fp = sum(s >= thr and not y for s, y in zip(scores, labels))
    fn = sum(s < thr and y for s, y in zip(scores, labels))
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    acc = sum((s >= thr) == bool(y) for s, y in zip(scores, labels)) / len(labels)
    return p, r, 2 * p * r / (p + r) if p + r else 0.0, acc


def best_threshold(scores: list[float], labels: list[int]) -> float:
    cands = sorted(set(round(s, 3) for s in scores))
    return max(cands, key=lambda t: prf(scores, labels, t)[2])


class Scorer:
    """Probability that an entry answers the question (sigmoid of the cross-encoder logit)."""

    def __init__(self, model_dir: str, device: str = "cpu", threads: int = 0):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        if threads:
            torch.set_num_threads(threads)
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device).eval()
        self.device = device
        meta = Path(model_dir) / "relevance.json"
        self.meta = json.loads(meta.read_text()) if meta.exists() else {"threshold": 0.5, "max_len": 384}

    def __call__(self, pairs: list[tuple[str, str]], batch: int = 64) -> list[float]:
        out = []
        with self.torch.inference_mode():
            for s in range(0, len(pairs), batch):
                q, d = zip(*pairs[s: s + batch])
                x = self.tok(list(q), list(d), truncation="only_second", max_length=self.meta["max_len"],
                             padding=True, return_tensors="pt").to(self.device)
                out += self.torch.sigmoid(self.model(**x).logits[:, 0].float()).tolist()
        return out


def _labelled(recs: dict) -> list[dict]:
    qs = {q["qid"]: q for q in _load(WORK / "pairs.jsonl")}
    return [{"q": qs[l["qid"]]["query"], "qid": l["qid"], "d": pair_text(recs[l["id"]]), "y": int(l["answers"])}
            for l in _load(WORK / "labels.jsonl") if l["id"] in recs]


def cmd_train(args) -> None:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup
    torch.manual_seed(0)
    rows = _labelled(_records(args.index))
    qids = sorted({r["qid"] for r in rows})
    random.Random(0).shuffle(qids)
    val_q = set(qids[: len(qids) // 10])
    train = [r for r in rows if r["qid"] not in val_q]
    val = [r for r in rows if r["qid"] in val_q]
    print(f"train {len(train)} pairs ({sum(r['y'] for r in train) / len(train):.0%} relevant), val {len(val)}", flush=True)

    tok = AutoTokenizer.from_pretrained(args.base)
    model = AutoModelForSequenceClassification.from_pretrained(args.base, num_labels=1,
                                                               ignore_mismatched_sizes=True).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = args.epochs * ((len(train) + args.batch - 1) // args.batch)
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
    lossf = torch.nn.BCEWithLogitsLoss()

    def enc(batch):
        return tok([r["q"] for r in batch], [r["d"] for r in batch], truncation="only_second",
                   max_length=args.max_len, padding=True, return_tensors="pt").to("cuda")

    def evaluate() -> tuple[float, list[float]]:
        model.eval()
        sc = []
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            for s in range(0, len(val), 128):
                sc += torch.sigmoid(model(**enc(val[s: s + 128])).logits[:, 0].float()).tolist()
        model.train()
        return auc(sc, [r["y"] for r in val]), sc

    best = -1.0
    out = Path(args.out)
    for ep in range(args.epochs):
        random.Random(ep).shuffle(train)
        t0 = time.time()
        for s in range(0, len(train), args.batch):
            b = train[s: s + args.batch]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(**enc(b)).logits[:, 0].float()
            loss = lossf(logits, torch.tensor([float(r["y"]) for r in b], device="cuda"))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(), sched.step(), opt.zero_grad()
        a, sc = evaluate()
        ys = [r["y"] for r in val]
        thr = best_threshold(sc, ys)
        p, r, f1, acc = prf(sc, ys, thr)
        print(f"epoch {ep + 1}: val AUC {a:.3f}, best F1 {f1:.3f} at {thr:.3f} (P {p:.3f} R {r:.3f} acc {acc:.3f}), "
              f"{time.time() - t0:.0f}s", flush=True)
        if a > best:
            best = a
            model.save_pretrained(out)
            tok.save_pretrained(out)
            (out / "relevance.json").write_text(json.dumps(
                {"base": args.base, "threshold": thr, "max_len": args.max_len, "val_auc": a, "val_f1": f1,
                 "val_precision": p, "val_recall": r, "epoch": ep + 1}, indent=1))
    print("saved ->", out)


def _teacher_set(name: str) -> tuple[list[dict], dict]:
    src, lab = TEACHER_LABELS[name]
    tests = {t["qid"]: t for t in _load(Path(src) / "tests.jsonl")}
    return tests, {(l["qid"], l["id"]): int(l["answers"]) for l in _load(lab)}


def cmd_check(args) -> None:
    recs = _records(args.index)
    sc = Scorer(args.model, device=args.device)
    thr = args.threshold if args.threshold is not None else sc.meta["threshold"]
    for name in TEACHER_LABELS:
        tests, labels = _teacher_set(name)
        keys = [k for k in labels if k[0] in tests and k[1] in recs]
        scores = sc([(tests[q]["query"], pair_text(recs[i])) for q, i in keys])
        ys = [labels[k] for k in keys]
        p, r, f1, acc = prf(scores, ys, thr)
        print(f"set {name}: {len(keys)} pairs, teacher says relevant {sum(ys) / len(ys):.0%}; AUC {auc(scores, ys):.3f}; "
              f"at {thr:.3f}: precision {p:.3f} recall {r:.3f} F1 {f1:.3f} agreement {acc:.3f}")
    # latency as on the free gateway: 2 CPU threads, 8 candidates
    cpu = Scorer(args.model, device="cpu", threads=2)
    recs_l = list(recs.values())[:8]
    q = "كيف أفتح حساب مغلق وكم المبلغ المطلوب للفيزا؟"
    times = []
    for _ in range(4):
        t = time.time()
        cpu([(q, pair_text(r)) for r in recs_l], batch=8)
        times.append(time.time() - t)
    print(f"CPU latency, 2 threads, 8 candidates: {min(times[1:]):.2f}s")


# ---------------------------------------------------------------- apply
def cmd_apply(args) -> None:
    from retriever import HybridRetriever
    from src.train.wide_retrieval import _hit
    sc = Scorer(args.model, device=args.device)
    thr = args.threshold if args.threshold is not None else sc.meta["threshold"]
    tests = [t for t in _load(Path(args.src) / "tests.jsonl") if t["set"] != "detail"]
    retr = HybridRetriever(args.index, device="cpu")
    stats, rows, n_rel = Counter(), [], []
    for t in tests:
        cs = retr.top_entries(t["query"], k=args.k)
        s = sc([(t["query"], pair_text(c)) for c in cs])
        rel = [c for c, x in zip(cs, s) if x >= thr]
        n_rel.append(len(rel))
        ctx = rel[: args.max_ctx] or cs[:2]
        stats["gold_tests"] += bool(t["gold"])
        stats["gold_in_top2"] += any(_hit(c, t["gold"]) for c in cs[:2])
        stats["gold_kept"] += any(_hit(c, t["gold"]) for c in rel[: args.max_ctx])
        stats["gold_in_ctx"] += any(_hit(c, t["gold"]) for c in ctx)
        stats["none_relevant"] += not rel
        rows.append({**t, "ctx": ctx, "gold_in_ctx": any(_hit(c, t["gold"]) for c in ctx)})
    d = Path(f"{args.out}_fallback")
    d.mkdir(parents=True, exist_ok=True)
    with (d / "tests.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(tests)} tests, threshold {thr:.3f}: mean relevant {sum(n_rel) / len(n_rel):.2f} of {args.k}; "
          f"{dict(stats)} -> {d / 'tests.jsonl'}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--index", default="data/index")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pairs")
    p.add_argument("--paraphrases", default="data/processed/paraphrases.jsonl")
    p.add_argument("--n", type=int, default=5000)
    p.add_argument("--k", type=int, default=8)
    p.add_argument("--device", default="cpu")
    lb = sub.add_parser("label")
    lb.add_argument("--tp", type=int, default=4)
    t = sub.add_parser("train")
    t.add_argument("--base", default="cross-encoder/mmarco-mMiniLMv2-L12-H384-v1")
    t.add_argument("--out", required=True)
    t.add_argument("--epochs", type=int, default=3)
    t.add_argument("--batch", type=int, default=32)
    t.add_argument("--lr", type=float, default=3e-5)
    t.add_argument("--max-len", type=int, default=384)
    c = sub.add_parser("check")
    c.add_argument("--model", required=True)
    c.add_argument("--threshold", type=float)
    c.add_argument("--device", default="cpu")
    a = sub.add_parser("apply")
    a.add_argument("--model", required=True)
    a.add_argument("--src", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--threshold", type=float)
    a.add_argument("--k", type=int, default=8)
    a.add_argument("--max-ctx", type=int, default=4)
    a.add_argument("--device", default="cpu")
    args = ap.parse_args()
    {"pairs": cmd_pairs, "label": cmd_label, "train": cmd_train, "check": cmd_check, "apply": cmd_apply}[args.cmd](args)


if __name__ == "__main__":
    main()
