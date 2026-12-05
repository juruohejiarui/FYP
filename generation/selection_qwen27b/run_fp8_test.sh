#!/usr/bin/env bash
set -euo pipefail
cd /home/hjr/Documents/Projects/FYP/generation/selection_qwen27b
PY=/home/hjr/miniconda3/envs/vllm/bin/python
while screen -ls | grep -q '[.]qwen-fp8-baseline'; do sleep 3; done
"$PY" -c 'from pathlib import Path; from evaluate import TRIALS, read_rows; rs=read_rows(Path("fp8_comparison/bf16_thinking.csv"), TRIALS); assert sum("scores" in r and "error" not in r for r in rs)==4'
# Stop only the BF16 screen observed at the start of this test, leaving download alone.
screen -S 373480.qwen27b-score -X quit
for i in $(seq 1 60); do
  if ! kill -0 373639 2>/dev/null; then break; fi
  sleep 2
done
if kill -0 373639 2>/dev/null; then echo 'BF16 engine still present; refuse double model load'; exit 1; fi
screen -dmS qwen27b-fp8-score bash -c 'exec bash /home/hjr/Documents/Projects/FYP/generation/selection_qwen27b/serve_fp8.sh > /home/hjr/Documents/Projects/FYP/generation/selection_qwen27b/fp8_comparison/vllm_fp8.log 2>&1'
ready=0
for i in $(seq 1 180); do
  if curl -fsS http://127.0.0.1:19198/health >/dev/null 2>&1; then ready=1; break; fi
  if ! screen -ls | grep -q '[.]qwen27b-fp8-score'; then echo 'FP8 service exited'; exit 1; fi
  sleep 5
done
if [ "$ready" != 1 ]; then echo 'FP8 service startup timeout'; exit 1; fi
curl -fsS http://127.0.0.1:19198/v1/models > fp8_comparison/models.json
"$PY" fp8_compare.py fp8 > fp8_comparison/fp8_test.log
free -b > fp8_comparison/memory_after.txt
echo 'DONE: FP8 thinking comparison complete'
