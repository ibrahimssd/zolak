"""Multi-turn test: how much of the conversation should the search and the model use?

Every test so far is one question with no conversation before it. Here short conversations are replayed through the
gateway's logic (space/app.answer: search query, history given to the model, link guard, dialect normalizer); our
model writes every assistant turn, and only the last turn is graded (eval_rag judge, against a self-contained version
of the last question, since «وكم مدته؟» means nothing on its own).

Conversations (cases.jsonl):
  followup       q1, then a short follow-up that depends on it (teacher-written from one entry)
  chain          q1, follow-up, second follow-up (does the topic survive two steps?)
  switch_short   q1 about one entry, then a short question (<= 6 words) about another topic
  switch_long    the same with a full-length second question (control)
The switch questions are set B questions (gold entry and reference answer as there).

Policies (one eval folder each, data/interim/mt_<policy>):
  none      search the question alone, no history for the model
  old       short questions always searched with the previous question (before 188abd2), 2 exchanges of history
  live      the deployed gateway: a short question that matches an entry on its own is searched alone; 2 exchanges
  carry     live, but a follow-up of a follow-up is searched with the previous turn's search text (keeps the topic)
  live_h1   live with 1 exchange of history

Usage:
    CUDA_VISIBLE_DEVICES=$ZOLAK_TEACHER_GPUS $ZOLAK_VENVS/vllm/bin/python -m src.train.multiturn_tests make
    CUDA_VISIBLE_DEVICES=$ZOLAK_GPU LOCAL_EMBED=$ZOLAK_MODELS/zolak-embed-v1 $ZOLAK_VENVS/vllm/bin/python -m src.train.multiturn_tests \
        run --model $ZOLAK_MODELS/zolak-allam-v4
    for p in none old live carry live_h1; do CUDA_VISIBLE_DEVICES=$ZOLAK_TEACHER_GPUS $ZOLAK_VENVS/vllm/bin/python -m src.train.eval_rag \
        judge --names mt --out data/interim/mt_$p; done
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "space"))

WORK = Path("data/interim/multiturn")
POLICIES = ("none", "old", "live", "carry", "live_h1")

SCHEMA = {"type": "object", "properties": {
    "useful": {"type": "boolean"},
    "q1": {"type": "string"},
    "f1": {"type": "string"}, "f1_full": {"type": "string"}, "f1_reference": {"type": "string"},
    "f2": {"type": "string"}, "f2_full": {"type": "string"}, "f2_reference": {"type": "string"}},
    "required": ["useful", "q1", "f1", "f1_full", "f1_reference", "f2", "f2_full", "f2_reference"]}
PROMPT = """Below is one entry from a Sudanese students' WhatsApp group in Germany (question, answer, facts).
Write a short chat of a student with a chatbot about it, in Sudanese Arabic as students write in the group.

- "q1": the student's first question; the entry answers it.
- "f1": a SHORT follow-up (2 to 6 words) that only makes sense after q1: it must not repeat the topic
  (e.g. «وكم بتاخد؟», «طيب والرسوم؟», «ولو ما عندي عقد؟», «بالنسبة للأسرة نفس الشي؟»). It asks a DIFFERENT detail than
  q1, and the entry answers it.
- "f1_full": the same follow-up written as a self-contained question (with the topic), in Arabic.
- "f1_reference": the answer to f1 according to the entry, one or two sentences.
- "f2", "f2_full", "f2_reference": a second short follow-up after f1, same rules, again a different detail the entry
  answers.
"useful" is false if the entry does not have enough separate details for q1 and two follow-ups (then write empty
strings).

ENTRY:
{ctx}"""


def _load(p) -> list[dict]:
    return [json.loads(l) for l in open(p, encoding="utf-8")]


def _round_robin(items: list[dict], n: int, seed: int) -> list[dict]:
    by = defaultdict(list)
    for r in items:
        by[r.get("topic") or "other"].append(r)
    rnd = random.Random(seed)
    for v in by.values():
        rnd.shuffle(v)
    out = []
    while len(out) < n and any(by.values()):
        for t in sorted(by):
            if by[t] and len(out) < n:
                out.append(by[t].pop())
    return out


def cmd_make(args) -> None:
    from prompts import format_context
    from src.ingest.distill import TEACHER
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import GuidedDecodingParams
    recs = _load(Path(args.index) / "kb.jsonl")
    pool = [r for r in recs if r.get("source") in ("thread", "post") and r.get("confidence") != "low"
            and len(r.get("facts", [])) >= 3 and len(r["answer"]) >= 250]
    entries = _round_robin(pool, args.n_entries, seed=1)
    llm = LLM(model=TEACHER, tensor_parallel_size=args.tp, max_model_len=4096, gpu_memory_utilization=0.90)
    params = SamplingParams(temperature=0.7, top_p=0.95, max_tokens=700, guided_decoding=GuidedDecodingParams(json=SCHEMA))
    outs = llm.chat([[{"role": "user", "content": PROMPT.format(ctx=format_context([e]))}] for e in entries], params)
    cases = []
    short = lambda s: 1 <= len(s.split()) <= 7  # noqa: E731
    for e, o in zip(entries, outs):
        try:
            c = json.loads(o.outputs[0].text)
        except json.JSONDecodeError:
            continue
        if not c.get("useful") or not all(c.get(k, "").strip() for k in SCHEMA["required"][1:]):
            continue
        if not (short(c["f1"]) and short(c["f2"])):
            continue
        base = {"gold": e["id"], "topic": e.get("topic")}
        cases.append({**base, "kind": "followup", "turns": [c["q1"], c["f1"]], "judge_query": c["f1_full"],
                      "gold_answer": c["f1_reference"]})
        cases.append({**base, "kind": "chain", "turns": [c["q1"], c["f1"], c["f2"]], "judge_query": c["f2_full"],
                      "gold_answer": c["f2_reference"]})
    # topic switches from set B: a first question about one entry, then a question about an entry of another topic
    qb = _load(args.setb)
    first = {t["gold"]: t for t in qb if t["set"] == "new_distilled"}
    by_style = defaultdict(dict)
    for t in qb:
        by_style[t["set"]][t["gold"]] = t
    rnd = random.Random(2)
    golds = sorted(first)
    rnd.shuffle(golds)
    for kind, style, cond in (("switch_short", "new_short", lambda q: len(q.split()) <= 6),
                              ("switch_long", "new_casual", lambda q: len(q.split()) > 6)):
        n = 0
        for g in golds:
            t2 = by_style[style].get(g)
            if not t2 or not cond(t2["query"]):
                continue
            others = [first[x] for x in golds if x != g and first[x].get("topic") != t2.get("topic")]
            t1 = others[rnd.randrange(len(others))]
            cases.append({"gold": g, "topic": t2.get("topic"), "kind": kind, "turns": [t1["query"], t2["query"]],
                          "judge_query": t2["query"], "gold_answer": t2["gold_answer"]})
            n += 1
            if n >= args.n_switch:
                break
    WORK.mkdir(parents=True, exist_ok=True)
    with (WORK / "cases.jsonl").open("w", encoding="utf-8") as f:
        for i, c in enumerate(cases):
            f.write(json.dumps({"qid": i, **c}, ensure_ascii=False) + "\n")
    print(f"{len(entries)} entries -> {len(cases)} conversations {dict(Counter(c['kind'] for c in cases))} "
          f"-> {WORK / 'cases.jsonl'}")


def search_text(policy: str, q: str, turns: list[dict], retr) -> str:
    """turns: earlier turns of this conversation, each {"q", "search"}."""
    from retriever import retrieval_query
    if policy == "none":
        return q
    if policy == "old":
        hist = [{"role": "user", "content": t["q"]} for t in turns]
        return retrieval_query(q, hist, max_carry=1)
    if policy == "carry":   # previous turn's search text, which already carries its topic
        hist = [{"role": "user", "content": t["search"]} for t in turns]
        return retrieval_query(q, hist, standalone=retr.is_standalone)
    hist = [{"role": "user", "content": t["q"]} for t in turns]
    return retrieval_query(q, hist, standalone=retr.is_standalone)


def model_history(policy: str, turns: list[dict]) -> list[dict]:
    """As app._clean_history: the last N exchanges, answers cut to 1,500 characters (sources line already absent)."""
    n = {"none": 0, "live_h1": 1}.get(policy, 2)
    msgs = []
    for t in turns[-n:] if n else []:
        msgs += [{"role": "user", "content": t["q"]}, {"role": "assistant", "content": t["answer"][:1500]}]
    return msgs


def cmd_run(args) -> None:
    from dialect_fix import build_vocab, sudanize_text
    from prompts import build_messages, guard_links
    from retriever import HybridRetriever
    from vllm import LLM, SamplingParams
    cases = _load(WORK / "cases.jsonl")
    if args.limit:
        cases = cases[: args.limit]
    retr = HybridRetriever(args.index, device="cpu")
    vocab = build_vocab([" ".join([r["question"], r["answer"], *r.get("facts", [])]) for r in retr.records])
    llm = LLM(model=args.model, tensor_parallel_size=1, max_model_len=4096, gpu_memory_utilization=0.85, dtype="bfloat16")
    params = SamplingParams(temperature=0.0, max_tokens=300, repetition_penalty=1.1)
    hit = lambda ctx, g: any(c["id"] == g or g in c.get("members", []) for c in ctx)  # noqa: E731
    for policy in args.policies:
        state = {c["qid"]: [] for c in cases}
        for step in range(max(len(c["turns"]) for c in cases)):
            live = [c for c in cases if step < len(c["turns"])]
            jobs = []
            for c in live:
                q, turns = c["turns"][step], state[c["qid"]]
                s = search_text(policy, q, turns, retr)
                recs = retr.top_entries(s, k=2)
                jobs.append((c, q, s, recs, build_messages(q, recs, model_history(policy, turns))))
            outs = llm.chat([j[4] for j in jobs], params, use_tqdm=False)
            for (c, q, s, recs, _), o in zip(jobs, outs):
                raw = o.outputs[0].text.strip()
                state[c["qid"]].append({"q": q, "search": s, "ctx": recs, "raw": raw,
                                        "answer": guard_links(sudanize_text(raw, vocab), recs, final=True)})
        d = Path(f"data/interim/mt_{policy}")
        d.mkdir(parents=True, exist_ok=True)
        n_hit = Counter()
        with (d / "tests.jsonl").open("w", encoding="utf-8") as ft, (d / "answers_mt.jsonl").open("w", encoding="utf-8") as fa, \
                (d / "transcripts.jsonl").open("w", encoding="utf-8") as fx:
            for c in cases:
                last = state[c["qid"]][-1]
                g = hit(last["ctx"], c["gold"])
                n_hit[c["kind"]] += g
                ft.write(json.dumps({"qid": c["qid"], "set": c["kind"], "query": c["judge_query"], "gold": c["gold"],
                                     "gold_answer": c["gold_answer"], "ctx": last["ctx"], "gold_in_ctx": g},
                                    ensure_ascii=False) + "\n")
                fa.write(json.dumps({"qid": c["qid"], "raw": last["raw"], "answer": last["answer"]}, ensure_ascii=False) + "\n")
                fx.write(json.dumps({"qid": c["qid"], "kind": c["kind"], "turns": [
                    {k: t[k] for k in ("q", "search", "answer")} | {"ctx": [x["id"] for x in t["ctx"]]}
                    for t in state[c["qid"]]]}, ensure_ascii=False) + "\n")
        tot = Counter(c["kind"] for c in cases)
        print(f"{policy}: gold entry in the last turn's context " +
              ", ".join(f"{k} {n_hit[k]}/{tot[k]}" for k in sorted(tot)), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--index", default="data/index")
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("--n-entries", type=int, default=70)
    m.add_argument("--n-switch", type=int, default=50)
    m.add_argument("--setb", default="data/interim/newtopics/questions.jsonl")
    m.add_argument("--tp", type=int, default=4)
    r = sub.add_parser("run")
    r.add_argument("--model", required=True)
    r.add_argument("--policies", nargs="+", default=list(POLICIES))
    r.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    cmd_make(args) if args.cmd == "make" else cmd_run(args)


if __name__ == "__main__":
    main()
