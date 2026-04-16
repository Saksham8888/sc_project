#!/bin/bash
# =============================================================================
# CMSAN Evaluation Script
# =============================================================================
# Usage:
#   bash scripts/eval.sh                                    # Evaluate best model
#   bash scripts/eval.sh --checkpoint checkpoints/epoch_50.pt  # Specific checkpoint
#   bash scripts/eval.sh --model baseline                   # Evaluate baseline
# =============================================================================

set -euo pipefail

CONFIG="${CONFIG:-configs/default.yaml}"
CHECKPOINT="${CHECKPOINT:-checkpoints/best_model.pt}"
MODEL="${MODEL:-cmsan}"
OUTPUT_DIR="${OUTPUT_DIR:-results/evaluation}"

while [[ $# -gt 0 ]]; do
    case $1 in
        --config) CONFIG="$2"; shift 2 ;;
        --checkpoint) CHECKPOINT="$2"; shift 2 ;;
        --model) MODEL="$2"; shift 2 ;;
        --output-dir) OUTPUT_DIR="$2"; shift 2 ;;
        *) echo "Unknown argument: $1"; exit 1 ;;
    esac
done

echo "============================================="
echo " CMSAN Evaluation"
echo "============================================="
echo " Config:     ${CONFIG}"
echo " Checkpoint: ${CHECKPOINT}"
echo " Model:      ${MODEL}"
echo " Output:     ${OUTPUT_DIR}"
echo "============================================="

python main.py \
    --mode eval \
    --config "${CONFIG}" \
    --checkpoint "${CHECKPOINT}" \
    --model "${MODEL}"

echo ""
echo "============================================="
echo " Evaluation complete!"
echo " Results saved to: ${OUTPUT_DIR}/"
echo "============================================="
