"""Test set for what a new export adds: questions about discussions the previous knowledge base never saw.

The regular test set was written from the previous knowledge base's entries, so it can only show what a rebuild
loses. This one is written from entries of the new build whose discussion lies outside the previous export's date
range (newer, or older ones the previous export was missing); discussions inside the range are left out, since a
changed thread may have an older twin. Entries are sampled round-robin over topics (the group is mostly visa
questions), only threads and info posts (no summaries), only audited and not low-confidence.

Questions: the entry's own question plus three teacher paraphrases (casual / short / mixed, as paraphrase_eval).
The reference answer is the entry's answer. The same questions are then retrieved against each index, so models
or knowledge bases are compared on identical questions (`eval_rag gen/judge --out <dir>` as usual).

Usage (teacher GPUs):
    CUDA_VISIBLE_DEVICES=$ZOLAK_TEACHER_GPUS $ZOLAK_VENVS/vllm/bin/python -m src.train.new_topic_tests make \
        --kb data/processed/kb_group.jsonl --prev-index data/index_guides --n 120 --out data/interim/newtopics/questions.jsonl
    $ZOLAK_VENVS/vllm/bin/python -m src.train.new_topic_tests retrieve --questions data/interim/newtopics/questions.jsonl \
        --index data/index_guides --out data/interim/newtopics_oldkb
    $ZOLAK_VENVS/vllm/bin/python -m src.train.new_topic_tests retrieve --questions data/interim/newtopics/questions.jsonl \
        --index data/index_2026-12_guides --no-summary-swap --out data/interim/newtopics_newkb
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "space"))


def _load(p: str | Path) -> list[dict]:
    return [json.loads(l) for l in open(p, encoding="utf-8")]


def pick(kb: list[dict], lo: str, hi: str, n: int, seed: int = 0) -> list[dict]:
    """n entries dated before lo or after hi, round-robin over topics, half from each side where possible."""
    ok = [r for r in kb if r["id"][:1] in "tp" and r["id"][1:].isdigit() and r.get("date")
          and r.get("confidence") != "low" and (r["date"] < lo or r["date"] > hi)]
    rnd = random.Random(seed)
    out = []
    for side, want in (("after", n - n // 2), ("before", n // 2)):
        by_topic = defaultdict(list)
        for r in ok:
            if (r["date"] > hi) == (side == "after"):
                by_topic[r.get("topic") or "other"].append(r)
        for v in by_topic.values():
            rnd.shuffle(v)
        topics = sorted(by_topic)
        got = []
        while len(got) < want and any(by_topic.values()):
            for t in topics:
                if by_topic[t] and len(got) < want:
                    got.append(by_topic[t].pop())
        out += [dict(r, period=side) for r in got]
    return out


def pick_ids(kb: list[dict], ids: set[str], n: int, seed: int = 0) -> list[dict]:
    """n entries among `ids` (e.g. discussions that contain a voice note), round-robin over topics."""
    by_topic = defaultdict(list)
    for r in kb:
        if r["id"] in ids and r.get("confidence") != "low":
            by_topic[r.get("topic") or "other"].append(r)
    rnd = random.Random(seed)
    for v in by_topic.values():
        rnd.shuffle(v)
    out = []
    while len(out) < n and any(by_topic.values()):
        for t in sorted(by_topic):
            if by_topic[t] and len(out) < n:
                out.append(dict(by_topic[t].pop(), period="ids"))
    return out


def cmd_make(args) -> None:
    from src.ingest.paraphrase_eval import PROMPT, SCHEMA
    from src.ingest.distill import TEACHER
    if args.ids:
        lo = hi = "-"
        items = pick_ids(_load(args.kb), set(json.load(open(args.ids, encoding="utf-8"))), args.n)
    else:
        prev = [r["date"] for r in _load(Path(args.prev_index) / "kb.jsonl") if r.get("date")]
        lo, hi = min(prev), max(prev)
        items = pick(_load(args.kb), lo, hi, args.n)
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import GuidedDecodingParams
    llm = LLM(model=TEACHER, tensor_parallel_size=args.tp, max_model_len=4096, gpu_memory_utilization=0.90)
    params = SamplingParams(temperature=0.8, top_p=0.95, max_tokens=300, guided_decoding=GuidedDecodingParams(json=SCHEMA))
    res = llm.chat([[{"role": "user", "content": PROMPT.format(q=it["question"])}] for it in items], params)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(args.out, "w", encoding="utf-8") as f:
        for it, r in zip(items, res):
            qs = [("distilled", it["question"])]
            try:
                o = json.loads(r.outputs[0].text)
                qs += [(s, o[s]) for s in ("casual", "short", "mixed") if o.get(s)]
            except (json.JSONDecodeError, KeyError):
                pass
            for style, q in qs:
                f.write(json.dumps({"set": f"new_{style}", "period": it["period"], "topic": it.get("topic"),
                                    "date": it["date"], "query": q, "gold": it["id"], "gold_answer": it["answer"]},
                                   ensure_ascii=False) + "\n")
                n += 1
    by = defaultdict(int)
    for it in items:
        by[it["period"]] += 1
    print(f"previous range {lo}..{hi}; {len(items)} entries {dict(by)} -> {n} questions -> {args.out}")


def cmd_retrieve(args) -> None:
    from retriever import HybridRetriever
    retr = HybridRetriever(args.index, device=args.device)
    if args.no_summary_swap:
        retr.summary_of = {}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    hit = 0
    qs = _load(args.questions)
    with (out / "tests.jsonl").open("w", encoding="utf-8") as f:
        for i, t in enumerate(qs):
            t["qid"] = i
            t["ctx"] = retr.top_entries(t["query"], k=2)
            t["gold_in_ctx"] = any(c["id"] == t["gold"] or t["gold"] in c.get("members", []) for c in t["ctx"])
            hit += t["gold_in_ctx"]
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    print(f"{len(qs)} tests -> {out / 'tests.jsonl'}; gold retrieved in top-2: {hit}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("--kb", default="data/processed/kb_group.jsonl")
    m.add_argument("--prev-index", default="data/index_guides")
    m.add_argument("--n", type=int, default=120)
    m.add_argument("--tp", type=int, default=4)
    m.add_argument("--out", default="data/interim/newtopics/questions.jsonl")
    m.add_argument("--ids", default="", help="JSON list of entry ids to sample from instead of the date rule")
    r = sub.add_parser("retrieve")
    r.add_argument("--questions", default="data/interim/newtopics/questions.jsonl")
    r.add_argument("--index", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--device", default="cpu")
    r.add_argument("--no-summary-swap", action="store_true")
    args = ap.parse_args()
    cmd_make(args) if args.cmd == "make" else cmd_retrieve(args)


if __name__ == "__main__":
    main()
