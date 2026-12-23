"""Give knowledge-base entries the PDFs that were shared for them, so the chatbot can hand the file over with the
answer, the way members did. The file's content is never read: answers come only from what members wrote.

A shared file is a line of its discussion (anonymize.ATTACH_TEXT, field "attachment"). Most files are posted as
announcements (job ads, calendars, flyers) and only land inside other discussions' reply windows, so position alone
does not say which question a file belongs to. Candidates are the discussions that contain the file and produced an
entry; with --check the teacher decides, from the file's title, what the member wrote around it and the entry's
question and answer, whether the file was shared for that question. Without --check only files the asker shared
with the question itself are attached. One owner per file: asker-shared first, then the latest question before it.
A summary gets the files of its members. Only files that data/raw/attachments.json allows reach this point.

Input : data/processed/{threads,messages}.jsonl, the KB (default data/processed/kb_group.jsonl, rewritten in place),
        data/raw/attachments.json  {key: {media, allowed, title}}
Output: the KB with "attachments": [{"key", "title", "date"}] on the entries that own a file;
        data/interim/attach_decisions.jsonl (every candidate and the teacher's verdict)
Usage:
    CUDA_VISIBLE_DEVICES=$ZOLAK_TEACHER_GPUS $ZOLAK_VENVS/vllm/bin/python -m src.rag.attach_files --check
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timedelta
from pathlib import Path

SCHEMA = {"type": "object", "properties": {"reason": {"type": "string"}, "shared_for_this": {"type": "boolean"}},
          "required": ["reason", "shared_for_this"]}
PROMPT = """In a WhatsApp group of Sudanese students in Germany a member shared a PDF file.
File title: {title}
What the same member wrote just before/after sharing it: {caption}

Below is a question-and-answer entry made from a discussion that was going on at that time.
QUESTION: {q}
ANSWER: {a}

"shared_for_this" is true only if the file was shared as part of answering this question (or by the asker with
this question), so that someone asking this question would want the file. A file posted as a separate
announcement (job ad, event, calendar, flyer) while this discussion happened to be going on is false."""


def caption(msgs: list[dict], i: int, minutes: int = 3) -> str:
    """Text messages by the same member within a few minutes of the file."""
    f, t0 = msgs[i], datetime.fromisoformat(msgs[i]["ts"])
    near = [m["text"] for m in msgs[max(0, i - 4):i + 5]
            if m is not f and m["speaker"] == f["speaker"] and not m.get("attachment")
            and abs(datetime.fromisoformat(m["ts"]) - t0) <= timedelta(minutes=minutes)]
    return " / ".join(near)[:600] or "(nothing)"


def candidates(threads: list[dict], kb_ids: set[str]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for t in threads:
        if t["thread_id"] not in kb_ids:
            continue
        anchor_ts = next(m["ts"] for m in t["messages"] if m["part"] == "question")
        for m in t["messages"]:
            if m.get("attachment"):
                out.setdefault(m["attachment"], []).append({
                    "tid": t["thread_id"], "asker_shared": m["part"] in ("prelude", "question"),
                    "anchor_ts": anchor_ts, "date": m["ts"][:10]})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--threads", default="data/processed/threads.jsonl")
    ap.add_argument("--messages", default="data/processed/messages.jsonl")
    ap.add_argument("--kb", default="data/processed/kb_group.jsonl")
    ap.add_argument("--attachments", default="data/raw/attachments.json")
    ap.add_argument("--decisions", default="data/interim/attach_decisions.jsonl")
    ap.add_argument("--check", action="store_true", help="let the teacher decide which candidate the file was for")
    ap.add_argument("--tp", type=int, default=4)
    args = ap.parse_args()

    manifest = json.load(open(args.attachments, encoding="utf-8"))
    kb = [json.loads(l) for l in open(args.kb, encoding="utf-8")]
    by_id = {r["id"]: r for r in kb}
    msgs = [json.loads(l) for l in open(args.messages, encoding="utf-8")]
    caps = {m["attachment"]: caption(msgs, i) for i, m in enumerate(msgs) if m.get("attachment")}
    cand = {k: v for k, v in candidates([json.loads(l) for l in open(args.threads, encoding="utf-8")],
                                        set(by_id)).items() if manifest.get(k, {}).get("allowed")}
    pairs = [(k, c) for k, cs in cand.items() for c in cs]
    if args.check and pairs:
        from vllm import LLM, SamplingParams
        from vllm.sampling_params import GuidedDecodingParams
        from src.ingest.distill import TEACHER
        llm = LLM(model=TEACHER, tensor_parallel_size=args.tp, max_model_len=4096, gpu_memory_utilization=0.90)
        params = SamplingParams(temperature=0, max_tokens=300, guided_decoding=GuidedDecodingParams(json=SCHEMA))
        prompts = [[{"role": "user", "content": PROMPT.format(
            title=manifest[k]["title"], caption=caps.get(k, "(nothing)"),
            q=by_id[c["tid"]]["question"], a=by_id[c["tid"]]["answer"][:1500])}] for k, c in pairs]
        for (k, c), r in zip(pairs, llm.chat(prompts, params)):
            try:
                o = json.loads(r.outputs[0].text)
                c["ok"], c["reason"] = bool(o["shared_for_this"]), o["reason"]
            except (json.JSONDecodeError, KeyError):
                c["ok"], c["reason"] = False, "unparsed"
    else:
        for _, c in pairs:
            c["ok"], c["reason"] = c["asker_shared"], "asker shared it with the question" if c["asker_shared"] else "no check"
    Path(args.decisions).parent.mkdir(parents=True, exist_ok=True)
    with open(args.decisions, "w", encoding="utf-8") as f:
        for k, c in pairs:
            f.write(json.dumps({"key": k, "title": manifest[k]["title"], "caption": caps.get(k), **c,
                                "question": by_id[c["tid"]]["question"]}, ensure_ascii=False) + "\n")

    by_owner: dict[str, list[dict]] = {}
    for k, cs in cand.items():
        ok = [c for c in cs if c["ok"]]
        if ok:
            best = max(ok, key=lambda c: (c["asker_shared"], c["anchor_ts"]))
            by_owner.setdefault(best["tid"], []).append({"key": k, "title": manifest[k]["title"], "date": best["date"]})
    n = 0
    for r in kb:
        files = list(by_owner.get(r["id"], []))
        for mid in r.get("members", []) or []:   # summaries: the files of the discussions they cover
            files += by_owner.get(mid if isinstance(mid, str) else f"t{mid}", [])
        r.pop("attachments", None)
        if files:
            r["attachments"] = list({f["key"]: f for f in files}.values())
            n += 1
    Path(args.kb).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kb), encoding="utf-8")
    shared = sum(bool(m.get("attachment")) for m in msgs)
    print(f"{shared} shared files; {len(cand)} inside discussions with an entry ({len(pairs)} candidates); "
          f"{sum(len(v) for v in by_owner.values())} attached; {n} entries carry a file -> {args.kb}")


if __name__ == "__main__":
    main()
