#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
contract="${APODEX_RUNTIME_CONTRACT:-${script_dir}/reference-runtime.json}"
source_site="${APODEX_REPLICA_SOURCE_SITE:-/home/jeweled/.local/lib/python3.12/site-packages}"
target_site="${APODEX_REPLICA_TARGET_SITE:-/home/jeweled/.local/lib/python3.12/site-packages}"
target="${APODEX_REPLICA_TARGET:-}"
target_user="${APODEX_REPLICA_TARGET_USER:-jeweled}"

if [[ -z "${target}" ]]; then
  printf 'replicate-reference-runtime: set APODEX_REPLICA_TARGET to the target RoCE IPv4 address\n' >&2
  exit 1
fi
if [[ ! "${target}" =~ ^[0-9]{1,3}(\.[0-9]{1,3}){3}$ ]]; then
  printf 'replicate-reference-runtime: target must be an IPv4 address\n' >&2
  exit 1
fi
if [[ "${target_user}" != "jeweled" ]]; then
  printf 'replicate-reference-runtime: target user must be jeweled\n' >&2
  exit 1
fi
if [[ ! -d "${source_site}" ]]; then
  printf 'replicate-reference-runtime: missing source site-packages: %s\n' "${source_site}" >&2
  exit 1
fi

ssh_options=(
  -o BatchMode=yes
  -o ConnectTimeout=10
  -o StrictHostKeyChecking=accept-new
)
remote="${target_user}@${target}"

if ssh "${ssh_options[@]}" "${remote}" test -e "${target_site}"; then
  printf 'replicate-reference-runtime: refusing to replace existing target: %s\n' "${target_site}" >&2
  exit 1
fi

target_parent="$(dirname -- "${target_site}")"
ssh "${ssh_options[@]}" "${remote}" mkdir -p -- "${target_parent}"
temporary="$(ssh "${ssh_options[@]}" "${remote}" mktemp -d "${target_site}.incomplete.XXXXXX")"
if [[ "${temporary}" != "${target_site}.incomplete."* ]]; then
  printf 'replicate-reference-runtime: unsafe temporary path returned by target\n' >&2
  exit 1
fi

source_inventory="$({
  PYTHONDONTWRITEBYTECODE=1 /usr/bin/python3 \
    "${script_dir}/reference-stack-inventory.py" \
    "${source_site}" \
    --contract "${contract}"
})"

rsync \
  --archive \
  --hard-links \
  --human-readable \
  --info=stats2 \
  --exclude='__pycache__/' \
  --exclude='*.pyc' \
  -e "ssh -o BatchMode=yes -o ConnectTimeout=10 -o StrictHostKeyChecking=accept-new" \
  "${source_site}/" \
  "${remote}:${temporary}/"

target_inventory="$(
  ssh "${ssh_options[@]}" "${remote}" \
    env PYTHONDONTWRITEBYTECODE=1 \
    /usr/bin/python3 \
    "${script_dir}/reference-stack-inventory.py" \
    "${temporary}" \
    --contract "${contract}"
)"
if [[ "${source_inventory}" != "${target_inventory}" ]]; then
  printf 'replicate-reference-runtime: source and target package inventories differ\n' >&2
  exit 1
fi

ssh "${ssh_options[@]}" "${remote}" \
  env PYTHONDONTWRITEBYTECODE=1 \
  PYTHONPATH="${temporary}:${temporary}/nvidia_cutlass_dsl/python_packages" \
  /usr/bin/python3 \
  "${script_dir}/runtime-preflight.py" \
  "${contract}"

ssh "${ssh_options[@]}" "${remote}" mv -- "${temporary}" "${target_site}"
ssh "${ssh_options[@]}" "${remote}" \
  env PYTHONDONTWRITEBYTECODE=1 \
  /usr/bin/python3 \
  "${script_dir}/runtime-preflight.py" \
  "${contract}"

printf 'replicate-reference-runtime: target=%s inventory=%s status=INSTALLED\n' \
  "${target}" \
  "$(printf '%s' "${source_inventory}" | /usr/bin/python3 -c 'import json,sys; print(json.load(sys.stdin)["inventory_sha256"])')"
