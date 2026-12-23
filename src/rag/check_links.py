"""Keep only the links of a knowledge-base entry that belong to what the entry says.

The links of an entry are the links members posted in its discussion. Some are about something else: the
health-insurance discussions carry the Sperrkonto page (a member posted it in passing), and the model then gave it
as «رابط رسمي» for insurance. A word match between URL and text (src.rag.build_guides.guide_links, used for the topic
guides) does not work here: the answers are Arabic and the URLs German or English («kairo.diplo.de» for «السفارة
الألمانية في القاهرة»). So the teacher judges each link against the entry; advertising-tracking parameters are cut off.

Topic guides (id guide-*) are left as they are: their links already went through guide_links.
Only kb.jsonl changes (links are not embedded), so the index folder is copied and the vectors kept.

Usage:  python3 -m src.rag.check_links --index data/index --out data/index_links
Report: $ZOLAK_STORAGE/logs/check_links.json (every dropped link with its entry question)
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

from src.rag.build_guides import _TRACKING_RE

SCHEMA = {"type": "object", "properties": {"reason": {"type": "string"}, "on_topic": {"type": "boolean"}},
          "required": ["reason", "on_topic"]}
PROMPT = """Below is one entry from a Sudanese students' WhatsApp group in Germany (a question and the group's answer)
and one link that a member posted in that discussion. The bot shows the link to a student who asks this question.

"on_topic" is false only if the page is clearly about something else: another office, document, country,
procedure or subject that the answer does not discuss (e.g. the blocked-account page for a health-insurance
question, a noise-complaint page for a passport question, a scholarship page for a Saudi visa question).
It is true if a student asking this question could use the page, including general official pages for the same
procedure: the German embassy's visa page for a study-visa question, uni-assist for a university application,
a student-jobs page for a question about student work. When in doubt, true.
Judge from the URL (host and path) and the entry.

QUESTION: {q}
ANSWER: {a}

LINK: {u}"""


def strip_tracking(u: str) -> str:
    return _TRACKING_RE.split(u, 1)[0] if _TRACKING_RE.search(u) else u


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--index", default="data/index")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tp", type=int, default=4)
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(Path(args.index) / "kb.jsonl", encoding="utf-8")]
    jobs = []   # (row index, url)
    for i, r in enumerate(rows):
        if r["id"].startswith("guide-") or not r.get("links"):
            continue
        r["links"] = list(dict.fromkeys(strip_tracking(u) for u in r["links"]))
        jobs += [(i, u) for u in r["links"]]
    print(f"{len(jobs)} links in {len({i for i, _ in jobs})} entries")

    from vllm import LLM, SamplingParams
    from vllm.sampling_params import GuidedDecodingParams
    from src.ingest.distill import TEACHER
    llm = LLM(model=TEACHER, tensor_parallel_size=args.tp, max_model_len=4096, gpu_memory_utilization=0.90)
    params = SamplingParams(temperature=0, max_tokens=300, guided_decoding=GuidedDecodingParams(json=SCHEMA))
    outs = llm.chat([[{"role": "user", "content": PROMPT.format(q=rows[i].get("question", ""),
                                                                a=rows[i].get("answer", "")[:1500], u=u)}]
                     for i, u in jobs], params)

    keep, dropped, failed = {}, [], 0
    for (i, u), o in zip(jobs, outs):
        try:
            v = json.loads(o.outputs[0].text)
            ok, why = bool(v["on_topic"]), v.get("reason", "")
        except (json.JSONDecodeError, KeyError):
            ok, why, failed = True, "parse error: kept", failed + 1
        if ok:
            keep.setdefault(i, []).append(u)
        else:
            dropped.append({"id": rows[i]["id"], "question": rows[i].get("question", ""), "link": u, "reason": why})
    for i, _ in jobs:
        rows[i]["links"] = keep.get(i, [])

    out = Path(args.out)
    if out.resolve() != Path(args.index).resolve():
        shutil.rmtree(out, ignore_errors=True)
        shutil.copytree(args.index, out)
    with (out / "kb.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    log = Path(os.environ.get("ZOLAK_STORAGE", "data")) / "logs" / "check_links.json"
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(json.dumps({"links": len(jobs), "dropped": dropped, "parse_errors": failed},
                              ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"kept {len(jobs) - len(dropped)}, dropped {len(dropped)}, parse errors {failed} -> {out}; report {log}")


if __name__ == "__main__":
    main()
