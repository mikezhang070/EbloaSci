#!/usr/bin/env bash
set -euo pipefail

INPUT_PATH="${1:-}"
OUTPUT_DIR="${2:-data/tasks/public_health/datasets/ebloa/curated_outbreak}"
DATASET_NAME="${3:-curated_outbreak}"
DEFAULT_LOCATION="${4:-unknown}"

if [ -z "$INPUT_PATH" ]; then
  echo "Usage: bash run_case_curator.sh <input_file_or_dir> [output_dir] [dataset_name] [default_location]" >&2
  exit 2
fi

python -m agentic_ext.run_case_curator \
  --input "$INPUT_PATH" \
  --output_dir "$OUTPUT_DIR" \
  --dataset_name "$DATASET_NAME" \
  --default_location "$DEFAULT_LOCATION"
