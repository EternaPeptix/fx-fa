#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
contract="${APODEX_PD_RUNTIME_CONTRACT:-${script_dir}/pd-runtime.json}"
requirements="${APODEX_PD_REQUIREMENTS:-${script_dir}/pd-requirements.lock}"
runtime_root="${APODEX_PD_RUNTIME_ROOT:-/home/jeweled/apodex-runtimes/pd-mooncake-0.3.12.post1-router-0.3.2}"
site_packages="${runtime_root}/site-packages"
wheel_dir="${APODEX_PD_WHEEL_DIR:-/home/jeweled/apodex-packages/pd-0.3.12.post1}"

if [[ "$(id -u)" == "0" ]]; then
  printf 'install-pd-runtime: refusing to install a user runtime as root\n' >&2
  exit 1
fi

mkdir -p -- "$(dirname -- "${runtime_root}")" "${wheel_dir}"

python3 -m pip download \
  --disable-pip-version-check \
  --require-hashes \
  --only-binary=:all: \
  --no-deps \
  --dest "${wheel_dir}" \
  --requirement "${requirements}"

if [[ -d "${runtime_root}" ]]; then
  PYTHONDONTWRITEBYTECODE=1 \
  PYTHONPATH="${site_packages}" \
    /usr/bin/python3 "${script_dir}/pd-runtime-preflight.py" "${contract}" "${site_packages}"
  printf 'install-pd-runtime: runtime=%s status=REUSED\n' "${runtime_root}"
  exit 0
fi

temporary="$(mktemp -d "${runtime_root}.incomplete.XXXXXX")"
cleanup() {
  if [[ -n "${temporary:-}" && -d "${temporary}" ]]; then
    rm -rf -- "${temporary}"
  fi
}
trap cleanup EXIT
mkdir -p -- "${temporary}/site-packages"

python3 -m pip install \
  --disable-pip-version-check \
  --require-hashes \
  --only-binary=:all: \
  --no-deps \
  --no-index \
  --find-links "${wheel_dir}" \
  --target "${temporary}/site-packages" \
  --requirement "${requirements}"

PYTHONDONTWRITEBYTECODE=1 \
PYTHONPATH="${temporary}/site-packages" \
APODEX_PD_RUNTIME_ROOT="${temporary}" \
  /usr/bin/python3 "${script_dir}/pd-runtime-preflight.py" \
    "${contract}" "${temporary}/site-packages"

chmod -R a-w -- "${temporary}"
mv -- "${temporary}" "${runtime_root}"
temporary=""
printf 'install-pd-runtime: runtime=%s status=INSTALLED\n' "${runtime_root}"
