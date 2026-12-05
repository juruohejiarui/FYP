#!/usr/bin/env bash
set -euo pipefail
export PATH=/home/hjr/miniconda3/envs/vllm/bin:$PATH
unset VLLM_API_KEY
exec vllm serve /home/hjr/Documents/Resources/Models/Chats/Qwen3.8-27B-FP8 \
  --served-model-name qwen3.8-27b --host 127.0.0.1 --port 19198 \
  --dtype bfloat16 --attention-backend FLASH_ATTN \
  --max-model-len 32768 --max-num-seqs 4 --max-num-batched-tokens 4096 \
  --kv-cache-memory-bytes 25769803776 --enable-prefix-caching --mamba-cache-mode align \
  --generation-config vllm --language-model-only --reasoning-parser qwen3
