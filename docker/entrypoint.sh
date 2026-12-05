#!/usr/bin/env bash
# Lex4 single-container entrypoint: supervises vLLM (:8000 internal) + Lex4 Smart Proxy (:8888).
# Also supports `pull` subcommand so hosts never need host-side `huggingface_hub` installed!
set -euo pipefail

if [[ "${1:-}" == "pull" ]]; then
  shift
  exec python3 - "$@" <<'PY'
import os
import sys
from pathlib import Path
from huggingface_hub import snapshot_download

args = sys.argv[1:]
if len(args) < 2:
    print("Usage: pull <repo_id> <local_dir_or_cache> [allow_patterns]", file=sys.stderr)
    sys.exit(2)

repo_id = args[0]
target = args[1]
token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or None

print(f"[lex4-pull] Downloading {repo_id} ...", flush=True)
if target == "CACHE":
    path = snapshot_download(repo_id=repo_id, token=token)
else:
    Path(target).mkdir(parents=True, exist_ok=True)
    path = snapshot_download(repo_id=repo_id, local_dir=target, token=token)
print(f"[lex4-pull] Ready: {path}", flush=True)
PY
fi

if [[ "${1:-}" == "encode" ]]; then
  shift
  exec python3 -m lex4.engine.encoder "$@"
fi

# Seed b12x SM121a cache if image includes pre-warmed tables and host cache is empty
if [[ -d /opt/lex4/seed_b12x ]] && [[ -n "$(ls -A /opt/lex4/seed_b12x 2>/dev/null || true)" ]]; then
  mkdir -p /root/.cache/b12x
  if [[ -z "$(ls -A /root/.cache/b12x 2>/dev/null || true)" ]]; then
    echo "[lex4] Seeding pre-warmed SM121a b12x cache..."
    cp -a /opt/lex4/seed_b12x/. /root/.cache/b12x/
  fi
fi

MODEL_PATH="${LEX4_MODEL_PATH:-/models/model}"
SERVED_NAME="${LEX4_SERVED_NAME:-GLM-5.3-Flash}"
VLLM_HOST="${LEX4_VLLM_HOST:-127.0.0.1}"
VLLM_PORT="${LEX4_VLLM_PORT:-8000}"
PROXY_HOST="${LEX4_PROXY_HOST:-0.0.0.0}"
PROXY_PORT="${LEX4_PROXY_PORT:-8888}"
CACHE_BUDGET_GB="${LEX4_CACHE_BUDGET_GB:-83}"
KV_BYTES="${LEX4_KV_BYTES:-8589934592}"
MAX_MODEL_LEN="${LEX4_MAX_MODEL_LEN:-262144}"
MAX_NUM_SEQS="${LEX4_MAX_NUM_SEQS:-2}"
DEFAULT_MODE="${LEX4_DEFAULT_MODE:-balanced}"
DRAFTER="${LEX4_DRAFTER:-incoai/GLM-5.3-Flash-DFlash2}"
ENABLE_PROXY="${LEX4_ENABLE_PROXY:-1}"

if [[ ! -d "$MODEL_PATH" ]]; then
  echo "[lex4] ERROR: Model directory not found at $MODEL_PATH" >&2
  exit 1
fi

export LEX4_ENABLED=1
export LEXICON_V4=1
export LEX4_CACHE_BUDGET_GB="$CACHE_BUDGET_GB"
export LEXICON_V4_CACHE_BUDGET_GB="$CACHE_BUDGET_GB"
export LEX4_DEFAULT_MODE="$DEFAULT_MODE"
export LEXICON_V4_DEFAULT_MODE="$DEFAULT_MODE"
export LEX4_EXACT_SPEC_TOKENS="${LEX4_EXACT_SPEC_TOKENS:--1}"
export LEXICON_V4_EXACT_SPEC_TOKENS="${LEX4_EXACT_SPEC_TOKENS}"
export LEX4_EXT_CACHE="${LEX4_EXT_CACHE:-/opt/lex4/ext_cache}"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-/opt/lex4/ext_cache}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export VLLM_WORKER_MULTIPROC_METHOD="${VLLM_WORKER_MULTIPROC_METHOD:-spawn}"
export VLLM_USE_MEGA_AOT_ARTIFACT="${VLLM_USE_MEGA_AOT_ARTIFACT:-1}"
export VLLM_GLM53_SPLIT_MAMBA_BLOCK_SIZE="${VLLM_GLM53_SPLIT_MAMBA_BLOCK_SIZE:-2048}"
export VLLM_GLM53_SPLIT_TARGET_BLOCK_SIZE="${VLLM_GLM53_SPLIT_TARGET_BLOCK_SIZE:-2048}"
export B12X_POLICY_MODE="${B12X_POLICY_MODE:-auto}"
export B12X_AUTOTUNE="${B12X_AUTOTUNE:-1}"
export B12X_WEIGHTS_COMPILE_WORKERS="${B12X_WEIGHTS_COMPILE_WORKERS:-1}"
export B12X_BIND_COMPILE_WORKERS="${B12X_BIND_COMPILE_WORKERS:-1}"
export B12X_STATE_COMPILE_WORKERS="${B12X_STATE_COMPILE_WORKERS:-1}"
export VLLM_HOST_IP="${VLLM_HOST_IP:-127.0.0.1}"
export CUTE_DSL_ARCH="${CUTE_DSL_ARCH:-sm_121a}"
export VLLM_SSM_CONV_STATE_LAYOUT="${VLLM_SSM_CONV_STATE_LAYOUT:-DS}"
export SAFETENSORS_FAST_GPU="${SAFETENSORS_FAST_GPU:-1}"
export VLLM_USE_AOT_COMPILE="${VLLM_USE_AOT_COMPILE:-1}"
export VLLM_USE_V2_MODEL_RUNNER="${VLLM_USE_V2_MODEL_RUNNER:-1}"

VLLM_ARGS=(
  serve "$MODEL_PATH"
  --served-model-name "$SERVED_NAME"
  --tensor-parallel-size 1
  --mamba-cache-mode align
  --enable-prefix-caching
  --enable-chunked-prefill
  --dtype bfloat16
  --kv-cache-dtype fp8
  --quantization modelopt_mixed
  --attention-backend B12X
  --block-size 256
  --linear-backend b12x
  --no-enable-flashinfer-autotune
  --load-format fastsafetensors
  --limit-mm-per-prompt '{"image":16,"video":0}'
  --kv-cache-memory-bytes "$KV_BYTES"
  --max-model-len "$MAX_MODEL_LEN"
  --max-num-seqs "$MAX_NUM_SEQS"
  --max-num-batched-tokens 2048
  --reasoning-parser glm45
  --tool-call-parser glm47
  --enable-auto-tool-choice
  --gpu-memory-utilization 0.93
  --no-enforce-eager
  --host "$VLLM_HOST"
  --port "$VLLM_PORT"
)

if [[ -n "$DRAFTER" ]] && [[ "${DRAFTER,,}" != "none" ]] && [[ "${DRAFTER,,}" != "off" ]]; then
  export LEX4_ADAPT_GEAR="${LEX4_ADAPT_GEAR:-1}"
  export LEXICON_ADAPT_GEAR="${LEX4_ADAPT_GEAR}"
  export LEX4_ADAPT_LOW="${LEX4_ADAPT_LOW:-2}"
  export LEX4_ADAPT_HIGH="${LEX4_ADAPT_HIGH:-7}"
  export LEX4_ADAPT_DOWN_RATIO="${LEX4_ADAPT_DOWN_RATIO:-0.28}"
  export LEX4_ADAPT_DOWN_INSTANT="${LEX4_ADAPT_DOWN_INSTANT:-0.20}"
  export LEX4_ADAPT_UP_RATIO="${LEX4_ADAPT_UP_RATIO:-0.64}"
  export LEX4_ADAPT_CONFIRM_DOWN="${LEX4_ADAPT_CONFIRM_DOWN:-2}"
  export LEX4_ADAPT_CONFIRM_UP="${LEX4_ADAPT_CONFIRM_UP:-1}"

  # Auto-detect ModelOpt quantized local drafter vs official HF BF16 DFlash2
  EXTRA_QUANT=""
  if [[ -f "${DRAFTER}/hf_quant_config.json" ]]; then
    EXTRA_QUANT=',"quantization":"modelopt_mixed"'
  fi
  SPEC_JSON="{\"method\":\"dflash\",\"model\":\"${DRAFTER}\",\"num_speculative_tokens\":7,\"num_speculative_tokens_per_batch_size\":[[1,4,7]],\"adaptive_speculative_tokens_window\":8,\"rejection_sample_method\":\"block\",\"kv_cache_dtype\":\"auto\"${EXTRA_QUANT}}"
  VLLM_ARGS+=(
    --speculative-config "$SPEC_JSON"
    --compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[3,6,8,16]}'
  )
else
  export LEX4_ADAPT_GEAR=0
  export LEXICON_ADAPT_GEAR=0
  VLLM_ARGS+=(
    --compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4,8]}'
  )
fi

echo "[lex4] Starting vLLM (${SERVED_NAME}, budget=${CACHE_BUDGET_GB} GB, ctx=${MAX_MODEL_LEN}, mode=${DEFAULT_MODE}, drafter=${DRAFTER:-none})"
vllm "${VLLM_ARGS[@]}" &
VLLM_PID=$!

PROXY_PID=""
if [[ "$ENABLE_PROXY" == "1" ]]; then
  export LEX4_PROXY_HOST="$PROXY_HOST"
  export LEX4_PROXY_PORT="$PROXY_PORT"
  export LEX4_PROXY_TARGET="${VLLM_HOST}:${VLLM_PORT}"
  export LEX4_AUTO_MODE="${LEX4_AUTO_MODE:-true}"
  export LEX4_PREFIX_COMMANDS="${LEX4_PREFIX_COMMANDS:-true}"
  export LEX4_MAX_THINKING_TOKENS="${LEX4_MAX_THINKING_TOKENS:-512}"
  python3 -m lex4.proxy &
  PROXY_PID=$!
fi

shutdown() {
  echo "[lex4] Shutting down..."
  [[ -n "$PROXY_PID" ]] && kill -TERM "$PROXY_PID" 2>/dev/null || true
  kill -TERM "$VLLM_PID" 2>/dev/null || true
  wait "$VLLM_PID" 2>/dev/null || true
  [[ -n "$PROXY_PID" ]] && wait "$PROXY_PID" 2>/dev/null || true
  exit 0
}
trap shutdown SIGTERM SIGINT

# Exit cleanly if vLLM crashes or exits
wait "$VLLM_PID"
STATUS=$?
[[ -n "$PROXY_PID" ]] && kill -TERM "$PROXY_PID" 2>/dev/null || true
exit "$STATUS"
