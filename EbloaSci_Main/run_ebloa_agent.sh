#!/usr/bin/env bash
set -euo pipefail

if [ -d /root/qwen-env ]; then
  # shellcheck disable=SC1091
  source /root/qwen-env/bin/activate
fi

export EBLOASCI_DISEASE_PROFILE="${EBLOASCI_DISEASE_PROFILE:-ebloa}"
export EBLOASCI_QWEN_TEXT_SIGNAL="${EBLOASCI_QWEN_TEXT_SIGNAL:-true}"
export EBLOASCI_QWEN_MODEL_STRATEGY="${EBLOASCI_QWEN_MODEL_STRATEGY:-true}"
export EBLOASCI_PUBLIC_HEALTH_FORECAST_BACKEND="${EBLOASCI_PUBLIC_HEALTH_FORECAST_BACKEND:-auto}"
export EBLOASCI_LOCAL_MODEL_PATH="${EBLOASCI_LOCAL_MODEL_PATH:-/root/offline/models/Qwen3-8B}"

DATASET_KEY="${1:-latest}"
case "$DATASET_KEY" in
  latest|third|03_update_to_2026_05_27|update_2026_05_27)
    DATASET_DIR="data/tasks/public_health/datasets/ebloa/03_update_to_2026_05_27"
    ;;
  second|02_update_to_2026_05_25|update_2026_05_25)
    DATASET_DIR="data/tasks/public_health/datasets/ebloa/02_update_to_2026_05_25"
    ;;
  initial|first|01_initial_case|current)
    DATASET_DIR="data/tasks/public_health/datasets/ebloa/01_initial_case"
    ;;
  history|00_historical_reference)
    DATASET_DIR="data/tasks/public_health/datasets/ebloa/00_historical_reference"
    ;;
  *)
    if [ -d "$DATASET_KEY" ]; then
      DATASET_DIR="$DATASET_KEY"
    else
      echo "Unknown EbloaSci dataset: $DATASET_KEY" >&2
      echo "Use: latest, second, initial, history, or a dataset directory." >&2
      exit 2
    fi
    ;;
esac

OUTPUT_DIR="${2:-outputs/ebloasci_runs/$(basename "$DATASET_DIR")}"

python -m agentic_ext.run_ebloa_agent \
  --dataset_dir "$DATASET_DIR" \
  --output_dir "$OUTPUT_DIR"