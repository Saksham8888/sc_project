#!/bin/bash
# =============================================================================
# CMSAN Training Script
# =============================================================================
# Usage:
#   bash scripts/train.sh                          # Default training
#   bash scripts/train.sh --epochs 50              # Custom epochs
#   bash scripts/train.sh --model baseline         # Train baseline
#   bash scripts/train.sh --config configs/custom.yaml  # Custom config
# =============================================================================

set -euo pipefail

# Default arguments
CONFIG="${CONFIG:-configs/default.yaml}"
MODEL="${MODEL:-cmsan}"
NAME="${NAME:-default_run}"
EPOCHS="${EPOCHS:-}"
BATCH_SIZE="${BATCH_SIZE:-}"
LR="${LR:-}"

# Parse CLI overrides
while [[ $# -gt 0 ]]; do
    case $1 in
        --config) CONFIG="$2"; shift 2 ;;
        --model) MODEL="$2"; shift 2 ;;
        --name) NAME="$2"; shift 2 ;;
        --epochs) EPOCHS="$2"; shift 2 ;;
        --batch-size) BATCH_SIZE="$2"; shift 2 ;;
        --lr) LR="$2"; shift 2 ;;
        *) echo "Unknown argument: $1"; exit 1 ;;
    esac
done

echo "============================================="
echo " CMSAN Training"
echo "============================================="
echo " Config:     ${CONFIG}"
echo " Model:      ${MODEL}"
echo " Experiment: ${NAME}"
echo "============================================="

# Build command
CMD="python experiments/run_experiment.py --config ${CONFIG} --model ${MODEL} --name ${NAME}"

if [[ -n "${EPOCHS}" ]]; then
    CMD="${CMD} --epochs ${EPOCHS}"
fi
if [[ -n "${BATCH_SIZE}" ]]; then
    CMD="${CMD} --batch-size ${BATCH_SIZE}"
fi
if [[ -n "${LR}" ]]; then
    CMD="${CMD} --lr ${LR}"
fi

echo "Running: ${CMD}"
echo ""

eval ${CMD}

echo ""
echo "============================================="
echo " Training complete!"
echo " Results saved to: results/${NAME}/"
echo "============================================="
