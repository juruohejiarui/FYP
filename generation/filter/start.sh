#!/usr/bin/env bash
set -euo pipefail
FILTER_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
PROJECT_DIR=$(cd -- "$FILTER_DIR/../.." && pwd)
cd "$PROJECT_DIR"
if screen -ls | grep -q '[.]fyp-filter[[:space:]]'; then
  echo 'fyp-filter is already running; refusing a duplicate launcher.' >&2
  exit 1
fi
screen -dmS fyp-filter /home/hjr/miniconda3/envs/vllm/bin/python -u \
  -m generation.filter.launch --config "$FILTER_DIR/config.json"
echo 'Started screen fyp-filter. Attach with: screen -r fyp-filter'
