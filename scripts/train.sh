#!/usr/bin/env bash
# Train a SkillRL SFT model with LLaMA-Factory (full fine-tune).
#
# Usage (run from the skill_sft/ directory):
#   bash scripts/train.sh <model> <env>
#
#   model: qwen2.5-3b | qwen3-1.7b
#   env:   alfworld | webshop | search
#
# Optional: set MODEL_PATH to a local model directory to skip HF download, e.g.
#   MODEL_PATH=/models/wanjh2/models/Qwen/Qwen3-1.7B bash scripts/train.sh qwen3-1.7b alfworld
set -euo pipefail

MODEL="${1:?usage: bash scripts/train.sh <model> <env>}"
ENV="${2:?usage: bash scripts/train.sh <model> <env>}"

case "$MODEL" in
  qwen2.5-3b) CONFIG="configs/qwen2.5-3b_full_sft.yaml" ;;
  qwen3-1.7b) CONFIG="configs/qwen3-1.7b_full_sft.yaml" ;;
  *) echo "unknown model: $MODEL (expected qwen2.5-3b or qwen3-1.7b)" >&2; exit 1 ;;
esac

case "$ENV" in
  alfworld|webshop|search) ;;
  *) echo "unknown env: $ENV (expected alfworld|webshop|search)" >&2; exit 1 ;;
esac

OUTPUT_DIR="saves/${MODEL}-${ENV}-sft"

# Local model path override (skips HuggingFace download)
EXTRA_ARGS=()
if [ -n "${MODEL_PATH:-}" ]; then
  echo "==> Using local model: ${MODEL_PATH}"
  EXTRA_ARGS+=(model_name_or_path="${MODEL_PATH}")
fi

echo "==> Training ${MODEL} on ${ENV}"
echo "==> Output: ${OUTPUT_DIR}"

llamafactory-cli train "${CONFIG}" \
  dataset="skillrl_${ENV}" \
  output_dir="${OUTPUT_DIR}" \
  "${EXTRA_ARGS[@]}"

echo "==> Done. Checkpoint saved to ${OUTPUT_DIR}"
