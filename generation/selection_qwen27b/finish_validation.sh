#!/usr/bin/env bash
set -euo pipefail
cd /home/hjr/Documents/Projects/FYP/generation/selection_qwen27b
PY=/home/hjr/miniconda3/envs/vllm/bin/python
while screen -ls | grep -q '[.]qwen27b-pilot'; do sleep 5; done
"$PY" summarize.py > pilot_summary.txt
# This is the engine PID observed for the service created in this session.
screen -S qwen27b-score -X quit
for i in $(seq 1 60); do
  if ! kill -0 355485 2>/dev/null; then break; fi
  sleep 2
done
if kill -0 355485 2>/dev/null; then echo 'Old engine still running; refusing to start a second model'; exit 1; fi
screen -dmS qwen27b-score bash -lc 'exec bash /home/hjr/Documents/Projects/FYP/generation/selection_qwen27b/serve.sh > /home/hjr/Documents/Projects/FYP/generation/selection_qwen27b/vllm_32k.log 2>&1'
ready=0
for i in $(seq 1 180); do
  if curl -fsS http://127.0.0.1:19198/health >/dev/null 2>&1; then ready=1; break; fi
  sleep 5
done
if [ "$ready" != 1 ]; then echo '32k service did not become ready'; exit 1; fi
"$PY" verify.py > validation_32k.log
free -b > memory_32k.txt
curl -fsS http://127.0.0.1:19198/v1/models > models_32k.json
echo 'DONE: 32k service and validation completed'
