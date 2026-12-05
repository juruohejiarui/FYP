#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
if screen -ls | grep -qE '[0-9]+\.fyp-disease[[:space:]]'; then
  echo 'fyp-disease screen already exists; inspect it instead of starting a duplicate.' >&2
  exit 1
fi
screen -dmS fyp-disease /home/hjr/miniconda3/envs/vllm/bin/python -u -m generation.filter.disease_launch --config generation/filter/disease_config.json
echo 'Started screen fyp-disease; FP8 service is reused or restored before resuming.'
