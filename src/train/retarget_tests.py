"""Re-run an existing test set against another knowledge base: same questions, same qids and reference answers,
entries retrieved again from the new index. Used to compare two knowledge-base builds with the same model.

The "gold" id of each test (the discussion its reference answer comes from) is mapped to the new build with an id map
({previous id: new id}); a test whose discussion is not in the new build keeps a "lost:<id>" marker, so its
correctness is still judged against the reference answer but its gold entry can never be retrieved.

Usage:
    python -m src.train.retarget_tests --src data/interim/eval_guides --out data/interim/eval_2026-12 \
        --index data/index_2026-12_guides --id-map data/interim/reuse/eval_id_map.json
then `eval_rag gen --out <out> ...` and `eval_rag judge --out <out> ...` as usual.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "space"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="eval folder whose tests.jsonl is reused")
    ap.add_argument("--out", required=True)
    ap.add_argument("--index", required=True)
    ap.add_argument("--id-map", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--no-summary-swap", action="store_true",
                    help="do not replace a hit by its cluster's summary (summaries can still be retrieved themselves)")
    args = ap.parse_args()
    from retriever import HybridRetriever

    id_map = json.load(open(args.id_map, encoding="utf-8"))
    tests = [json.loads(l) for l in open(Path(args.src) / "tests.jsonl", encoding="utf-8")]
    retr = HybridRetriever(args.index, device=args.device)
    if args.no_summary_swap:
        retr.summary_of = {}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    lost = hit = n_gold = 0
    with (out / "tests.jsonl").open("w", encoding="utf-8") as f:
        for t in tests:
            if t["gold"]:
                new = id_map.get(t["gold"])
                lost += new is None
                t["gold"] = new or f"lost:{t['gold']}"
            t["ctx"] = retr.top_entries(t["query"], k=2)
            t["gold_in_ctx"] = bool(t["gold"]) and any(c["id"] == t["gold"] or t["gold"] in c.get("members", [])
                                                       for c in t["ctx"])
            n_gold += bool(t["gold"])
            hit += t["gold_in_ctx"]
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    print(f"{len(tests)} tests -> {out / 'tests.jsonl'}; gold retrieved in top-2: {hit}/{n_gold} "
          f"({lost} tests whose discussion is not in the new build)")


if __name__ == "__main__":
    main()
