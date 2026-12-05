#!/usr/bin/env bash
set -euo pipefail
export PATH=/home/hjr/miniconda3/envs/vllm/bin:$PATH
unset VLLM_API_KEY
case "$1" in
 bf16) MODEL_PATH=/home/hjr/Documents/Resources/Models/Chats/Qwen3.8-27B;;
 fp8) MODEL_PATH=/home/hjr/Documents/Resources/Models/Chats/Qwen3.8-27B-FP8;;
 nvfp4) MODEL_PATH=/home/hjr/Documents/Resources/Models/Chats/Qwen3.8-27B-NVFP4;;
 *) exit 2;;
esac
exec vllm serve "$MODEL_PATH" --served-model-name qwen3.8-27b \
 --host 127.0.0.1 --port 19198 --dtype bfloat16 --attention-backend FLASH_ATTN \
 --max-model-len 32768 --max-num-seqs 8 --max-num-batched-tokens 4096 \
 --kv-cache-memory-bytes 25769803776 --kv-cache-dtype auto \
 --enable-prefix-caching --mamba-cache-mode align --generation-config vllm \
 --language-model-only --reasoning-parser qwen3 \
 --chat-template /home/hjr/Documents/Projects/FYP/generation/selection_qwen27b/benchmark50_20261116/chat_template.jinja
