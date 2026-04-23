#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TRAIN_SCRIPT="${TRAIN_SCRIPT:-$PROJECT_DIR/training/lerobot/train_lerobot.py}"

usage() {
  echo "Usage: bash train.sh <single|8gpu> [offline] [accelerate extra args...] [checkpoint_subdir_name]"
  echo "  Saves under: \$PROJECT_DIR/checkpoints/<checkpoint_subdir_name>/"
  echo "  If <checkpoint_subdir_name> is omitted, uses: run_YYYYMMDD_HHMMSS (see log line \"Using default run name\")."
  echo "  Optional: NORA_DEFAULT_RUN_PREFIX=foo  ->  foo_YYYYMMDD_HHMMSS"
  echo "Examples:"
  echo "  bash train.sh 8gpu offline my_exp_001"
  echo "  bash train.sh 8gpu offline              # default timestamped folder + offline"
  echo "  bash train.sh single run_bs8"
  echo "  If you pass accelerate flags, keep the run name as the last token, e.g.:"
  echo "    bash train.sh 8gpu offline --mixed_precision fp16 my_run"
}

MODE="${1:-}"
if [ -z "$MODE" ]; then
  usage
  exit 1
fi
shift

WANDB_MODE_ARG="online"
OFFLINE_MODE=0
declare -a args=("$@")

if [ "${args[0]:-}" = "offline" ]; then
  WANDB_MODE_ARG="offline"
  OFFLINE_MODE=1
  if [ "${#args[@]}" -gt 1 ]; then
    args=("${args[@]:1}")
  else
    args=()
  fi
fi

# Last remaining token = run folder name; if none, default to timestamp (not passed to accelerate).
if [ "${#args[@]}" -eq 0 ]; then
  _prefix="${NORA_DEFAULT_RUN_PREFIX:-run}"
  CHECKPOINT_RUN_NAME="${_prefix}_$(date +%Y%m%d_%H%M%S)"
  echo "Using default run name (no checkpoint arg): $CHECKPOINT_RUN_NAME"
  set --
else
  _last=$(( ${#args[@]} - 1 ))
  CHECKPOINT_RUN_NAME="${args[_last]}"
  unset "args[_last]"
  declare -a _rest=()
  for _i in "${!args[@]}"; do
    _rest+=("${args[_i]}")
  done
  set -- "${_rest[@]}"
fi

case "$CHECKPOINT_RUN_NAME" in
  ""| -* )
    echo "error: checkpoint folder name must be non-empty and not start with '-'."
    usage
    exit 1
    ;;
  offline )
    echo "error: run name cannot be 'offline'. Put 'offline' right after the mode, e.g. bash train.sh 8gpu offline my_run"
    exit 1
    ;;
  */* )
    echo "error: checkpoint folder name must not contain '/'."
    exit 1
    ;;
esac

export NORA_DATA_ROOT_DIR="${NORA_DATA_ROOT_DIR:-/mnt/nas/linyumin/datasets/lerobot/desk_basket_place/basket_place_merged_v3}"
export NORA_RESUME_FROM_CHECKPOINT="${NORA_RESUME_FROM_CHECKPOINT:-}"
export NORA_LOAD_MODEL_WEIGHTS="${NORA_LOAD_MODEL_WEIGHTS:-}"
export NORA_WANDB_PROJECT="${NORA_WANDB_PROJECT:-Nora-1.5 basket_place_v3}"
export NORA_PER_DEVICE_BATCH_SIZE="${NORA_PER_DEVICE_BATCH_SIZE:-8}"
export NORA_GRADIENT_ACCUMULATION_STEPS="${NORA_GRADIENT_ACCUMULATION_STEPS:-2}"
export NORA_LEARNING_RATE="${NORA_LEARNING_RATE:-2e-5}"
export NORA_NUM_WORKERS="${NORA_NUM_WORKERS:-8}"
export NORA_LORA_RANK="${NORA_LORA_RANK:-32}"
export NORA_LORA_ALPHA="${NORA_LORA_ALPHA:-64}"
export NORA_LORA_DROPOUT="${NORA_LORA_DROPOUT:-0.05}"

export NORA_PROCESSOR_PATH="${NORA_PROCESSOR_PATH:-}"
export NORA_MODEL_PATH="${NORA_MODEL_PATH:-}"
export NORA_VLM_PATH="${NORA_VLM_PATH:-}"
export NORA_FAST_TOKENIZER_PATH="${NORA_FAST_TOKENIZER_PATH:-}"

if [ -f "/mnt/data/miniconda/bin/activate" ]; then
  # shellcheck disable=SC1091
  source /mnt/data/miniconda/bin/activate nora1_5
elif [ -f "/mnt/data/miniconda3/bin/activate" ]; then
  # shellcheck disable=SC1091
  source /mnt/data/miniconda3/bin/activate nora1_5
else
  echo "Conda activate script not found."
  exit 1
fi

case "$MODE" in
  single|1|1gpu)
    CONFIG_FILE="$PROJECT_DIR/configs/accelerate_single_gpu_fp16.yaml"
    ;;
  8|8gpu|multi)
    CONFIG_FILE="$PROJECT_DIR/configs/accelerate_8gpu_fp16.yaml"
    ;;
  *)
    echo "Unknown mode: $MODE"
    usage
    exit 1
    ;;
esac

export NORA_OUTPUT_DIR="${NORA_OUTPUT_DIR:-$PROJECT_DIR/checkpoints/$CHECKPOINT_RUN_NAME}"

cd "$PROJECT_DIR"

if [ ! -f "$TRAIN_SCRIPT" ]; then
  echo "error: training script not found: $TRAIN_SCRIPT"
  echo "hint:  restore with: git checkout HEAD -- training/lerobot/"
  exit 1
fi

export HF_HOME="${HF_HOME:-/mnt/nas/linyumin/.hf_cache}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-/mnt/data/yangrun/hf_cache/hub}"
export HUGGINGFACE_HUB_CACHE="$HF_HUB_CACHE"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$HF_HUB_CACHE}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$HF_HOME/datasets}"
export TMPDIR="${TMPDIR:-/tmp/nora_tmp}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

mkdir -p "$HF_HUB_CACHE" "$HF_DATASETS_CACHE" "$TMPDIR"
mkdir -p "$NORA_OUTPUT_DIR"

echo "Using config: $CONFIG_FILE"
echo "Training script: $TRAIN_SCRIPT"
echo "Output dir (checkpoints/<run>): $NORA_OUTPUT_DIR"
echo "Dataset path: $NORA_DATA_ROOT_DIR"
echo "Per-device batch size: $NORA_PER_DEVICE_BATCH_SIZE"
echo "Gradient accumulation: $NORA_GRADIENT_ACCUMULATION_STEPS"
echo "Learning rate: $NORA_LEARNING_RATE"
echo "Data workers: $NORA_NUM_WORKERS"
echo "LoRA config: r=$NORA_LORA_RANK alpha=$NORA_LORA_ALPHA dropout=$NORA_LORA_DROPOUT"
if [ -n "$NORA_RESUME_FROM_CHECKPOINT" ]; then
  echo "Resume checkpoint: $NORA_RESUME_FROM_CHECKPOINT"
fi
if [ -n "$NORA_MODEL_PATH" ]; then
  echo "Model path override: $NORA_MODEL_PATH"
fi
echo "Wandb mode: $WANDB_MODE_ARG"
echo "HF endpoint: $HF_ENDPOINT"
echo "HF cache: $HF_HUB_CACHE"
echo "HF datasets cache: $HF_DATASETS_CACHE"
echo "TMPDIR: $TMPDIR"
echo "PYTORCH_CUDA_ALLOC_CONF: $PYTORCH_CUDA_ALLOC_CONF"
if [ "$WANDB_MODE_ARG" = "offline" ]; then
  export WANDB_MODE=offline
fi
if [ "$OFFLINE_MODE" = "1" ]; then
  export HF_HUB_OFFLINE=1
  export TRANSFORMERS_OFFLINE=1
  export NORA_FORCE_LOCAL=1
  echo "HF mode: offline (local cache only)"
fi
accelerate launch --config_file "$CONFIG_FILE" "$@" "$TRAIN_SCRIPT"
