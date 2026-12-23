"""Reuse teacher outputs from a previous run for discussions that did not change (new export of the same group).

A discussion (thread or info post) whose teacher prompt is exactly the same as in the previous run gets the previous
teacher output, under its new id. Only new or changed discussions go to the teacher again. Also writes the map from
previous ids to new ids, so held-out test questions keep pointing at the same discussions.

Input : data/processed/{threads,info_posts}.jsonl              (new run)
        <prev>/processed/{threads,info_posts}.jsonl, <prev>/interim/distill_raw.jsonl   (previous run)
Output: data/interim/reuse/distill_reused.jsonl   previous outputs, new ids
        data/interim/reuse/todo/{threads,info_posts}.jsonl   for `distill --proc data/interim/reuse/todo`
        data/interim/reuse/id_map.json            {previous id: new id}
Usage:
    python -m src.ingest.reuse_previous --prev data/snapshots/2026-11_v4
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from src.ingest.distill import POST_TMPL, format_thread


def _load(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.open(encoding="utf-8")] if p.exists() else []


def _prompts(proc: Path) -> dict[str, tuple[str, dict]]:
    """id -> (teacher prompt, record), exactly as distill.load_jobs builds them."""
    out = {t["thread_id"]: (format_thread(t), t) for t in _load(proc / "threads.jsonl")}
    out.update({p["post_id"]: (POST_TMPL.format(date=p["date"], body=p["text"][:9000]), p)
                for p in _load(proc / "info_posts.jsonl")})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prev", required=True, help="snapshot of the previous run (with processed/ and interim/)")
    ap.add_argument("--proc", default="data/processed")
    ap.add_argument("--out", default="data/interim/reuse")
    args = ap.parse_args()
    prev, out = Path(args.prev), Path(args.out)

    new = _prompts(Path(args.proc))
    old = _prompts(prev / "processed")
    by_prompt = {p: i for i, (p, _) in old.items()}
    raw = {r["src_id"]: r for r in _load(prev / "interim" / "distill_raw.jsonl")}

    id_map, reused, todo = {}, [], {"threads": [], "info_posts": []}
    for nid, (prompt, rec) in new.items():
        oid = by_prompt.get(prompt)
        if oid is not None and oid in raw:
            id_map[oid] = nid
            reused.append({**raw[oid], "src_id": nid, "reused_from": oid})
        else:
            todo["threads" if nid.startswith("t") else "info_posts"].append(rec)

    (out / "todo").mkdir(parents=True, exist_ok=True)
    for name, rows in todo.items():
        with (out / "todo" / f"{name}.jsonl").open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with (out / "distill_reused.jsonl").open("w", encoding="utf-8") as f:
        for r in reused:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (out / "id_map.json").write_text(json.dumps(id_map, ensure_ascii=False, indent=0))

    kinds = lambda ids: dict(Counter("thread" if i.startswith("t") else "post" for i in ids))  # noqa: E731
    print(f"new run: {kinds(new)} | previous run: {kinds(old)}")
    print(f"reused (unchanged): {kinds(id_map.values())} | to the teacher: "
          f"threads {len(todo['threads'])}, posts {len(todo['info_posts'])}")
    print(f"previous discussions not found unchanged: {kinds(set(old) - set(id_map))}")


if __name__ == "__main__":
    main()
