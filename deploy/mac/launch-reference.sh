#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "${script_dir}/../.." && pwd)"
runtime_contract="${APODEX_RUNTIME_CONTRACT:-${script_dir}/reference-runtime.json}"
model_dir="${APODEX_MODEL_DIR:?Set APODEX_MODEL_DIR to the pinned checkpoint directory}"
python_bin="${APODEX_PYTHON_BIN:-/Users/Shared/Apodex/runtimes/mlx-lm-0.31.3-py312/bin/python}"
bind_host="${APODEX_BIND_HOST:-127.0.0.1}"
port="${APODEX_PORT:-18081}"

"${script_dir}/checkpoint-preflight.sh"
"${python_bin}" "${script_dir}/runtime-preflight.py" "${runtime_contract}" "${model_dir}"

if [[ "${bind_host}" != "127.0.0.1" && "${APODEX_ALLOW_NONLOCAL_BIND:-0}" != "1" ]]; then
  printf 'launch-reference: refusing non-local bind without APODEX_ALLOW_NONLOCAL_BIND=1\n' >&2
  exit 1
fi

command=(
  "${python_bin}" -m mlx_lm.server
  --model "${model_dir}"
  --host "${bind_host}"
  --port "${port}"
  --allowed-origins http://127.0.0.1,http://localhost
  --temp 0
  --top-p 1
  --top-k 0
  --min-p 0
  --max-tokens 4096
  --chat-template-args '{"enable_thinking":false,"identity_mode":"fallback"}'
  --decode-concurrency 1
  --prompt-concurrency 1
  --prefill-step-size 2048
  --prompt-cache-size 0
  --log-level INFO
)

if [[ "${APODEX_PRINT_COMMAND_ONLY:-0}" == "1" ]]; then
  printf '%q ' "${command[@]}"
  printf '\n'
  exit 0
fi

cd -- "${repo_root}"
export TOKENIZERS_PARALLELISM=false
exec "${command[@]}"
