#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
python_bin="${APODEX_PYTHON_BIN:-/Users/Shared/Apodex/runtimes/mlx-lm-0.31.3-py312/bin/python}"
exec "${python_bin}" "${script_dir}/launch-yarn.py"
