"""Experiment: search wide, keep only the entries that answer the question, give the model all of them.

Today the model sees the two best entries. When a topic was discussed several times, the other discussions never
reach it; when a near miss ranks high, it answers from the wrong discussion. Here the retriever returns the top `--k`
candidates (deployed hybrid search), the teacher judges each candidate alone with the grader's rule ("an entry about a
different question, country, office, document, permit type or situation does NOT count"), and the model gets the
relevant ones in retrieval order, at most `--max-ctx`. This is an upper bound with a 235B filter; a deployable filter
comes only if it helps.

Two variants, both written as eval folders for `eval_rag gen/judge --out <dir>`:
  <out>_fallback   relevant entries; if none passed, the usual top 2 (the model decides, as today)
  <out>_strict     relevant entries; if none passed, no entries (the prompt says there is no information)

Usage (teacher GPUs):
    CUDA_VISIBLE_DEVICES=$ZOLAK_TEACHER_GPUS $ZOLAK_VENVS/vllm/bin/python -m src.train.wide_retrieval \
        --src data/interim/eval_2026-12_noswap --out data/interim/wide_A
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "space"))
from prompts import format_context  # noqa: E402

SCHEMA = {"type": "object", "properties": {"reason": {"type": "string"}, "answers": {"type": "boolean"}},
          "required": ["reason", "answers"]}
PROMPT = """Below is one entry from a Sudanese students' WhatsApp group in Germany and a student's question.
"answers" is true if the entry answers the question (fully, or its main point). An entry about a different question,
country, office, document, permit type or situation does NOT count, even if it looks similar.

ENTRY:
{ctx}

QUESTION: {q}"""


def _hit(c: dict, gold: str | None) -> bool:
    return bool(gold) and (c["id"] == gold or gold in c.get("members", []))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="eval folder whose tests.jsonl gives the questions")
    ap.add_argument("--out", required=True, help="prefix of the two output folders")
    ap.add_argument("--index", default="data/index")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--max-ctx", type=int, default=4)
    ap.add_argument("--tp", type=int, default=4)
    ap.add_argument("--device", default="cpu", help="for the query embedder")
    args = ap.parse_args()

    from retriever import HybridRetriever
    tests = [json.loads(l) for l in open(Path(args.src) / "tests.jsonl", encoding="utf-8")]
    tests = [t for t in tests if t["set"] != "detail"]
    retr = HybridRetriever(args.index, device=args.device)
    cands = {t["qid"]: retr.top_entries(t["query"], k=args.k) for t in tests}

    cache_path = Path(args.out + "_relevance.jsonl")
    cache = {(r["qid"], r["id"]): r["answers"] for r in map(json.loads, cache_path.open(encoding="utf-8"))} \
        if cache_path.exists() else {}
    jobs = [(t, c) for t in tests for c in cands[t["qid"]] if (t["qid"], c["id"]) not in cache]
    if jobs:
        from vllm import LLM, SamplingParams
        from vllm.sampling_params import GuidedDecodingParams
        from src.ingest.distill import TEACHER
        llm = LLM(model=TEACHER, tensor_parallel_size=args.tp, max_model_len=4096, gpu_memory_utilization=0.90)
        params = SamplingParams(temperature=0, max_tokens=300, guided_decoding=GuidedDecodingParams(json=SCHEMA))
        outs = llm.chat([[{"role": "user", "content": PROMPT.format(ctx=format_context([c]), q=t["query"])}]
                         for t, c in jobs], params)
        with cache_path.open("a", encoding="utf-8") as f:
            for (t, c), o in zip(jobs, outs):
                try:
                    ok = bool(json.loads(o.outputs[0].text)["answers"])
                except (json.JSONDecodeError, KeyError):
                    ok = False
                cache[(t["qid"], c["id"])] = ok
                f.write(json.dumps({"qid": t["qid"], "id": c["id"], "answers": ok}) + "\n")

    stats: Counter = Counter()
    n_rel = []
    variants = {"fallback": [], "strict": []}
    for t in tests:
        cs = cands[t["qid"]]
        rel = [c for c in cs if cache[(t["qid"], c["id"])]]
        n_rel.append(len(rel))
        keep = rel[: args.max_ctx]
        stats["gold_in_top2"] += any(_hit(c, t["gold"]) for c in cs[:2])
        stats["gold_in_topk"] += any(_hit(c, t["gold"]) for c in cs)
        stats["gold_kept"] += any(_hit(c, t["gold"]) for c in keep)
        stats["none_relevant"] += not rel
        stats["gold_tests"] += bool(t["gold"])
        for name in variants:
            ctx = keep or (cs[:2] if name == "fallback" else [])
            variants[name].append({**t, "ctx": ctx, "gold_in_ctx": any(_hit(c, t["gold"]) for c in ctx)})
    for name, rows in variants.items():
        d = Path(f"{args.out}_{name}")
        d.mkdir(parents=True, exist_ok=True)
        with (d / "tests.jsonl").open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    dist = Counter(min(n, 5) for n in n_rel)
    print(f"{len(tests)} tests; relevant candidates per question (of {args.k}): "
          f"{ {k if k < 5 else '5+': dist[k] for k in sorted(dist)} }, mean {sum(n_rel) / len(n_rel):.2f}")
    print(f"gold (of {stats['gold_tests']}): in top 2 {stats['gold_in_top2']}, in top {args.k} {stats['gold_in_topk']}, "
          f"kept by the filter {stats['gold_kept']}; no relevant candidate: {stats['none_relevant']}")
    print("written:", ", ".join(f"{args.out}_{n}/tests.jsonl" for n in variants))


if __name__ == "__main__":
    main()
