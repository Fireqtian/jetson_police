#!/usr/bin/env bash
set -euo pipefail
root="$(dirname "$(readlink -f "$0")")"
python=${TRAFFIC_PYTHON:-python3}
if [[ -z ${TRAFFIC_PYTHON:-} && -x "$root/.venv/bin/python" ]]; then
  python="$root/.venv/bin/python"
fi
export PYTHONPATH="$root/.vendor:$root${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} MKL_NUM_THREADS=${MKL_NUM_THREADS:-4}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-4} MALLOC_ARENA_MAX=2
export VLM_ENABLED=${VLM_ENABLED:-1}
export VLM_BACKEND=${VLM_BACKEND:-vllm_http}
export VLM_BASE_URL=${VLM_BASE_URL:-http://127.0.0.1:8000/v1}
export VLM_MODEL=${VLM_MODEL:-qwen3.5-4b}
export VLM_MAX_IMAGES=${VLM_MAX_IMAGES:-8}
export MAX_CONCURRENT_ANALYSIS=${MAX_CONCURRENT_ANALYSIS:-1}
exec "$python" -m uvicorn app:app --app-dir "$root" --host "${WEB_HOST:-127.0.0.1}" --port "${WEB_PORT:-8002}"
