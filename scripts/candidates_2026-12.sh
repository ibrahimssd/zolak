#!/usr/bin/env bash
# One-off: LoRA-train the candidate chat models on v4's SFT data and answer v4's test set (same contexts), one
# after another on one GPU ($ZOLAK_GPU), after the Fanar run. Judging happens later, together with v4, on the teacher GPUs.
# Usage: scripts/candidates_2026-12.sh qwen3.5:Qwen/Qwen3.5-9B jais2:inceptionai/Jais-2-8B-Chat
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
V=$ZOLAK_VENVS/next/bin/python
L=$ZOLAK_STORAGE/logs/models_2026-12
export CUDA_VISIBLE_DEVICES=$ZOLAK_GPU
export VLLM_USE_FLASHINFER_SAMPLER=0   # its JIT kernels need nvcc/ninja, which this node lacks

# wait for the Fanar chain (training, merge, answers) to finish
# (the Fanar run is finished; start right away)

for spec in "$@"; do
  name=${spec%%:*}; base=${spec#*:}
  extra=""; [[ "$base" == Qwen/Qwen3* ]] && extra="--no-thinking"
  echo "== $(date +%H:%M) $name ($base)"
  if $V -m src.train.sft_lora --base "$base" --name "$name" --run v4 $extra > "$L/train_$name.log" 2>&1; then
    grep -E "^eval:|merged" "$L/train_$name.log"
    $V -m src.train.eval_rag gen --name "${name}_v4" --model "$ZOLAK_MODELS/zolak-$name-v4" --index data/index_guides \
        --out data/interim/eval_guides $extra > "$L/gen_$name.log" 2>&1 && tail -1 "$L/gen_$name.log" \
        || { echo "gen failed:"; tail -5 "$L/gen_$name.log"; }
  else
    echo "training failed:"; tail -8 "$L/train_$name.log"
  fi
done
echo "== $(date +%H:%M) done"
