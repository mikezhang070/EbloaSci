#!/usr/bin/env bash
set -euo pipefail

DATASET_DIR="${1:-data/tasks/public_health/datasets/ebloa/03_update_to_2026_05_27}"
OUTPUT_DIR="${2:-outputs/ebloasci_runs/$(basename "$DATASET_DIR")}"

python -m agentic_ext.run_self_correction \
  --dataset_dir "$DATASET_DIR" \
  --output_dir "$OUTPUT_DIR"