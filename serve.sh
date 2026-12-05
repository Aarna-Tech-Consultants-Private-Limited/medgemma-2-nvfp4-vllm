#!/usr/bin/env bash
set -euo pipefail
: "${VLLM_API_KEY:?Set VLLM_API_KEY for the local API}"
exec vllm serve "${MODEL_PATH:-biltiqai/medgemma-2-26B-A4B-it-NVFP4}" \
  --host 127.0.0.1 --port "${PORT:-8000}" \
  --served-model-name medgemma-2-26b \
  --moe-backend marlin --enforce-eager \
  --gpu-memory-utilization 0.62 --max-model-len 8192 \
  --max-num-seqs 4 --max-num-batched-tokens 8192 --mm-processor-cache-gb 0
