#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "${script_dir}/../.." && pwd)"
runtime_contract="${APODEX_RUNTIME_CONTRACT:-${script_dir}/reference-runtime.json}"
model_dir="${APODEX_MODEL_DIR:?Set APODEX_MODEL_DIR to the pinned checkpoint directory}"
bind_host="${APODEX_BIND_HOST:-127.0.0.1}"
port="${APODEX_PORT:-18082}"

if [[ -f "${model_dir}/APODEX_MTP_MATERIALIZATION.json" ]]; then
  python3 "${repo_root}/deploy/training/preflight-materialized-native-mtp.py" \
    --contract "${APODEX_MTP_TRAINING_CONTRACT:-${repo_root}/training/apodex-native-mtp-v1.json}" \
    --checkpoint-manifest "${APODEX_CHECKSUM_MANIFEST:-${repo_root}/provenance/apodex-1.1-mini-62583b.sha256}" \
    --model-dir "${model_dir}"
else
  "${script_dir}/checkpoint-preflight.sh"
fi
python3 "${script_dir}/runtime-preflight.py" "${runtime_contract}"

if [[ "${bind_host}" != "127.0.0.1" && "${APODEX_ALLOW_NONLOCAL_BIND:-0}" != "1" ]]; then
  printf 'launch-native-mtp: refusing non-local bind without APODEX_ALLOW_NONLOCAL_BIND=1\n' >&2
  exit 1
fi

command=(
  python3 -m sglang.launch_server
  --model-path "${model_dir}"
  --tokenizer-path "${model_dir}"
  --served-model-name apodex-1.1-mini-62583b-native-mtp
  --host "${bind_host}"
  --port "${port}"
  --load-format safetensors
  --dtype bfloat16
  --context-length 262144
  --tp-size 1
  --mem-fraction-static 0.82
  --max-running-requests 1
  --max-total-tokens 262144
  --chunked-prefill-size 8192
  --max-prefill-tokens 16384
  --schedule-policy fcfs
  --disable-radix-cache
  --disable-overlap-schedule
  --attention-backend triton
  --mamba-backend triton
  --sampling-backend pytorch
  --reasoning-parser qwen3
  --tool-call-parser qwen3_coder
  --random-seed 62583
  --cuda-graph-max-bs-decode 1
  --disable-prefill-cuda-graph
  --speculative-algorithm NEXTN
  --speculative-draft-model-path "${model_dir}"
  --speculative-num-steps 3
  --speculative-eagle-topk 1
  --speculative-num-draft-tokens 4
  --speculative-accept-threshold-single 1.0
  --speculative-accept-threshold-acc 1.0
  --speculative-attention-mode prefill
  --enable-cache-report
  --enable-metrics
  --log-level info
)

if [[ "${APODEX_PRINT_COMMAND_ONLY:-0}" == "1" ]]; then
  printf '%q ' "${command[@]}"
  printf '\n'
  exit 0
fi

cd -- "${repo_root}"
exec "${command[@]}"
