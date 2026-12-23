#!/usr/bin/env bash
# One-off rebuild of the knowledge base from the 2026-12 export (text only; voice notes come later).
# Teacher outputs of unchanged discussions are reused (src/ingest/reuse_previous.py); only new or changed ones are
# distilled. Writes the new indexes to data/index_2026-12{,_guides}: the live data/index is not touched.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
V=$ZOLAK_VENVS/vllm/bin/python
L=$ZOLAK_STORAGE/logs/kb_2026-12
mkdir -p "$L"
export CUDA_VISIBLE_DEVICES=$ZOLAK_TEACHER_GPUS
step() { echo "== $(date +%H:%M) $1"; }

step "distill new/changed discussions"
$V -m src.ingest.distill --proc data/interim/reuse/todo --out data/interim/distill_new.jsonl > "$L/distill.log" 2>&1
cat data/interim/reuse/distill_reused.jsonl data/interim/distill_new.jsonl > data/interim/distill_raw.jsonl
wc -l data/interim/distill_raw.jsonl

step "postprocess (test ids pinned to the previous test discussions)"
python3 -c "import json; print(json.dumps(sorted(set(json.load(open('data/interim/reuse/eval_id_map.json')).values()))))" \
    > data/interim/reuse/eval_ids.json
$V -m src.ingest.postprocess --eval-ids data/interim/reuse/eval_ids.json > "$L/postprocess.log" 2>&1
tail -3 "$L/postprocess.log"

step "fix links"
$V -m src.rag.fix_links > "$L/fix_links.log" 2>&1; tail -2 "$L/fix_links.log"

step "audit entries against their discussions"
$V -m src.rag.audit_kb > "$L/audit.log" 2>&1; tail -3 "$L/audit.log"

step "summaries"
$V -m src.rag.build_summaries --kb data/processed/kb_audited.jsonl > "$L/summaries.log" 2>&1; tail -3 "$L/summaries.log"

step "dialect normalizer"
$V -m src.rag.sudanize_kb > "$L/sudanize.log" 2>&1; tail -2 "$L/sudanize.log"

step "index (fine-tuned embedder v1)"
EMB="--embed-model $ZOLAK_MODELS/zolak-embed-v1 --embed-repo ibrahimssd11/zolak-models"
CUDA_VISIBLE_DEVICES=${ZOLAK_TEACHER_GPUS%%,*} $V -m src.rag.build_index --kb data/processed/kb_group.jsonl --out data/index_2026-12 $EMB \
    > "$L/index.log" 2>&1; tail -1 "$L/index.log"

step "topic guides"
LOCAL_EMBED=$ZOLAK_MODELS/zolak-embed-v1 $V -m src.rag.build_guides --index data/index_2026-12 > "$L/guides.log" 2>&1
tail -3 "$L/guides.log"
CUDA_VISIBLE_DEVICES=${ZOLAK_TEACHER_GPUS%%,*} $V -m src.rag.build_index --kb data/processed/kb_group_guides.jsonl --out data/index_2026-12_guides \
    $EMB --no-summary-swap > "$L/index_guides.log" 2>&1; tail -1 "$L/index_guides.log"

step "leak test"
$V -m pytest -q tests > "$L/tests.log" 2>&1; tail -1 "$L/tests.log"
step "done"
