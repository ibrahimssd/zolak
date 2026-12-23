#!/usr/bin/env bash
# One-off: the 2026-12 knowledge base again, now with the voice-note transcripts as messages, to measure whether they
# help. The text-only build is kept in data/snapshots/2026-12_text (and the live index in data/index is not touched);
# only discussions that changed (they contain a voice note) go to the teacher again.
# Writes data/index_2026-12v and data/index_2026-12v_guides.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
V=$ZOLAK_VENVS/vllm/bin/python
T=$ZOLAK_VENVS/train/bin/python
L=$ZOLAK_STORAGE/logs/kb_2026-12v
SNAP=data/snapshots/2026-12_text
mkdir -p "$L"
export CUDA_VISIBLE_DEVICES=$ZOLAK_TEACHER_GPUS
step() { echo "== $(date +%H:%M) $1"; }

if [ ! -d "$SNAP" ]; then
  step "snapshot of the text-only build -> $SNAP"
  mkdir -p "$SNAP/interim"
  cp -r data/processed "$SNAP/processed"
  cp data/interim/{anon.jsonl,distill_raw.jsonl,pii_lexicon.json} "$SNAP/interim/"
fi

step "anonymize with transcripts (attachments left out: one change at a time)"
CUDA_VISIBLE_DEVICES=$ZOLAK_GPU $T -m src.ingest.anonymize --ner --transcripts data/interim/asr/transcripts.jsonl \
    --attachments none > "$L/anonymize.log" 2>&1
grep -E "voice notes|anonymized|residual" "$L/anonymize.log"
$T -m src.ingest.filter > "$L/filter.log" 2>&1; tail -2 "$L/filter.log"
$T -m src.ingest.threads > "$L/threads.log" 2>&1; tail -2 "$L/threads.log"

step "reuse unchanged discussions, distill the rest"
$T -m src.ingest.reuse_previous --prev "$SNAP" --out data/interim/reuse_voice > "$L/reuse.log" 2>&1; tail -3 "$L/reuse.log"
$V -m src.ingest.distill --proc data/interim/reuse_voice/todo --out data/interim/distill_new_voice.jsonl > "$L/distill.log" 2>&1
cat data/interim/reuse_voice/distill_reused.jsonl data/interim/distill_new_voice.jsonl > data/interim/distill_raw.jsonl
wc -l data/interim/distill_raw.jsonl

step "postprocess (same held-out test ids)"
$V -m src.ingest.postprocess --eval-ids data/interim/reuse/eval_ids.json > "$L/postprocess.log" 2>&1
tail -3 "$L/postprocess.log"
$V -m src.rag.fix_links > "$L/fix_links.log" 2>&1; tail -1 "$L/fix_links.log"

step "audit"
$V -m src.rag.audit_kb > "$L/audit.log" 2>&1; tail -3 "$L/audit.log"
step "summaries"
$V -m src.rag.build_summaries --kb data/processed/kb_audited.jsonl > "$L/summaries.log" 2>&1; tail -2 "$L/summaries.log"
step "dialect normalizer"
$V -m src.rag.sudanize_kb > "$L/sudanize.log" 2>&1; tail -2 "$L/sudanize.log"

step "index + topic guides"
EMB="--embed-model $ZOLAK_MODELS/zolak-embed-v1 --embed-repo ibrahimssd11/zolak-models"
CUDA_VISIBLE_DEVICES=${ZOLAK_TEACHER_GPUS%%,*} $V -m src.rag.build_index --kb data/processed/kb_group.jsonl --out data/index_2026-12v $EMB \
    > "$L/index.log" 2>&1; tail -1 "$L/index.log"
LOCAL_EMBED=$ZOLAK_MODELS/zolak-embed-v1 $V -m src.rag.build_guides --index data/index_2026-12v > "$L/guides.log" 2>&1
tail -1 "$L/guides.log"
CUDA_VISIBLE_DEVICES=${ZOLAK_TEACHER_GPUS%%,*} $V -m src.rag.build_index --kb data/processed/kb_group_guides.jsonl \
    --out data/index_2026-12v_guides $EMB --no-summary-swap > "$L/index_guides.log" 2>&1; tail -1 "$L/index_guides.log"

step "leak test"
$V -m pytest -q tests > "$L/tests.log" 2>&1; tail -1 "$L/tests.log"
step "done"
