# Source this before any heavy step:  source scripts/env.sh
# Puts all large files (HF models, checkpoints, venvs, pip/tmp caches) on /temp-data, not the (nearly full) root disk.
export ZOLAK_STORAGE="${ZOLAK_STORAGE:-/temp-data/$USER/zolak}"

export HF_HOME="$ZOLAK_STORAGE/hf_cache"
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export VLLM_CACHE_ROOT="$ZOLAK_STORAGE/vllm_cache"
export TORCH_HOME="$ZOLAK_STORAGE/torch_cache"
export PIP_CACHE_DIR="$ZOLAK_STORAGE/pip_cache"
export TMPDIR="$ZOLAK_STORAGE/tmp"
export CUDA_DEVICE_ORDER=PCI_BUS_ID   # CUDA ids == nvidia-smi ids (needed when picking GPUs by index)

# Which GPUs to use is machine-specific: set it in scripts/env.local.sh (not in git), e.g.
#   export ZOLAK_TEACHER_GPUS=0,1,2,3   # the teacher model (vLLM; as many GPUs as --tp)
#   export ZOLAK_GPU=0                  # one GPU: our model, LoRA training, embeddings, speech recognition
_env_dir="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
[ -f "$_env_dir/env.local.sh" ] && source "$_env_dir/env.local.sh"
export ZOLAK_TEACHER_GPUS="${ZOLAK_TEACHER_GPUS:-0,1,2,3}"
export ZOLAK_GPU="${ZOLAK_GPU:-0}"

export ZOLAK_MODELS="$ZOLAK_STORAGE/models"            # merged / GGUF models
export ZOLAK_CHECKPOINTS="$ZOLAK_STORAGE/checkpoints"  # LoRA training runs
export ZOLAK_VENVS="$ZOLAK_STORAGE/venvs"              # vllm + training venvs

mkdir -p "$HF_HUB_CACHE" "$HF_DATASETS_CACHE" "$VLLM_CACHE_ROOT" "$TORCH_HOME" "$PIP_CACHE_DIR" "$TMPDIR" \
         "$ZOLAK_MODELS" "$ZOLAK_CHECKPOINTS" "$ZOLAK_VENVS"
