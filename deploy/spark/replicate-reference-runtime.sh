#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
contract="${APODEX_RUNTIME_CONTRACT:-${script_dir}/reference-runtime.json}"
source_site="${APODEX_REPLICA_SOURCE_SITE:-/home/jeweled/.local/lib/python3.12/site-packages}"
target_site="${APODEX_REPLICA_TARGET_SITE:-/home/jeweled/.local/lib/python3.12/site-packages}"
target="${APODEX_REPLICA_TARGET:-}"
target_user="${APODEX_REPLICA_TARGET_USER:-jeweled}"
target_control="${APODEX_REPLICA_TARGET_CONTROL:-}"
source_address="${APODEX_REPLICA_SOURCE_ADDRESS:-10.20.1.12}"
source_port="${APODEX_REPLICA_SOURCE_PORT:-18093}"
archive_dir="${APODEX_REPLICA_ARCHIVE_DIR:-/home/jeweled/apodex-packages/reference-runtime}"

if [[ -z "${target}" ]]; then
  printf 'replicate-reference-runtime: set APODEX_REPLICA_TARGET to the target RoCE IPv4 address\n' >&2
  exit 1
fi
if [[ ! "${target}" =~ ^[0-9]{1,3}(\.[0-9]{1,3}){3}$ ]]; then
  printf 'replicate-reference-runtime: target must be an IPv4 address\n' >&2
  exit 1
fi
if [[ ! "${source_address}" =~ ^[0-9]{1,3}(\.[0-9]{1,3}){3}$ ]]; then
  printf 'replicate-reference-runtime: source address must be an IPv4 address\n' >&2
  exit 1
fi
if [[ ! "${source_port}" =~ ^[0-9]+$ ]] || (( source_port < 1024 || source_port > 65535 )); then
  printf 'replicate-reference-runtime: source port must be between 1024 and 65535\n' >&2
  exit 1
fi
if [[ "${target_user}" != "jeweled" ]]; then
  printf 'replicate-reference-runtime: target user must be jeweled\n' >&2
  exit 1
fi
if [[ -z "${target_control}" ]]; then
  printf 'replicate-reference-runtime: set APODEX_REPLICA_TARGET_CONTROL to the management address\n' >&2
  exit 1
fi
if [[ ! "${target_control}" =~ ^[A-Za-z0-9.-]+$ ]]; then
  printf 'replicate-reference-runtime: target control address is invalid\n' >&2
  exit 1
fi
if [[ ! -d "${source_site}" ]]; then
  printf 'replicate-reference-runtime: missing source site-packages: %s\n' "${source_site}" >&2
  exit 1
fi
source_ninja="$(
  /usr/bin/python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["build_tools"]["ninja"]["path"])' "${contract}"
)"
ninja_digest="$(
  /usr/bin/python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["build_tools"]["ninja"]["sha256"])' "${contract}"
)"
ninja_version="$(
  /usr/bin/python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["build_tools"]["ninja"]["version_output"])' "${contract}"
)"
if [[ ! -x "${source_ninja}" ]] || [[ "$(sha256sum -- "${source_ninja}" | awk '{ print $1 }')" != "${ninja_digest}" ]]; then
  printf 'replicate-reference-runtime: source Ninja identity mismatch\n' >&2
  exit 1
fi
if [[ "$("${source_ninja}" --version)" != "${ninja_version}" ]]; then
  printf 'replicate-reference-runtime: source Ninja version mismatch\n' >&2
  exit 1
fi

ssh_options=(
  -o BatchMode=yes
  -o ConnectTimeout=10
  -o RekeyLimit=16G
  -o ServerAliveCountMax=12
  -o ServerAliveInterval=10
  -o StrictHostKeyChecking=accept-new
)
remote="${target_user}@${target_control}"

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
inventory_digest="$(
  printf '%s' "${source_inventory}" \
    | /usr/bin/python3 -c 'import json,sys; print(json.load(sys.stdin)["inventory_sha256"])'
)"
if [[ ! "${inventory_digest}" =~ ^[0-9a-f]{64}$ ]]; then
  printf 'replicate-reference-runtime: invalid source inventory digest\n' >&2
  exit 1
fi

mkdir -p -- "${archive_dir}"
archive_name="sglang-reference-${inventory_digest}.tar"
archive_path="${archive_dir}/${archive_name}"
archive_digest_path="${archive_path}.sha256"
if [[ ! -f "${archive_path}" ]]; then
  archive_temporary="$(mktemp "${archive_path}.incomplete.XXXXXX")"
  tar \
    --create \
    --file="${archive_temporary}" \
    --directory="${source_site}" \
    --exclude='*/__pycache__' \
    --exclude='*.pyc' \
    .
  archive_digest="$(sha256sum -- "${archive_temporary}" | awk '{ print $1 }')"
  printf '%s\n' "${archive_digest}" > "${archive_digest_path}.incomplete"
  mv -- "${archive_temporary}" "${archive_path}"
  mv -- "${archive_digest_path}.incomplete" "${archive_digest_path}"
fi
if [[ ! -f "${archive_digest_path}" ]]; then
  printf 'replicate-reference-runtime: archive digest is missing\n' >&2
  exit 1
fi
archive_digest="$(tr -d '[:space:]' < "${archive_digest_path}")"
if [[ ! "${archive_digest}" =~ ^[0-9a-f]{64}$ ]]; then
  printf 'replicate-reference-runtime: invalid archive digest\n' >&2
  exit 1
fi
observed_archive_digest="$(sha256sum -- "${archive_path}" | awk '{ print $1 }')"
if [[ "${observed_archive_digest}" != "${archive_digest}" ]]; then
  printf 'replicate-reference-runtime: cached archive digest mismatch\n' >&2
  exit 1
fi
ninja_archive_name="ninja-${ninja_digest}"
ninja_archive_path="${archive_dir}/${ninja_archive_name}"
if [[ ! -f "${ninja_archive_path}" ]]; then
  ninja_temporary="$(mktemp "${ninja_archive_path}.incomplete.XXXXXX")"
  cp -- "${source_ninja}" "${ninja_temporary}"
  chmod 755 "${ninja_temporary}"
  mv -- "${ninja_temporary}" "${ninja_archive_path}"
fi
if [[ "$(sha256sum -- "${ninja_archive_path}" | awk '{ print $1 }')" != "${ninja_digest}" ]]; then
  printf 'replicate-reference-runtime: cached Ninja digest mismatch\n' >&2
  exit 1
fi

server_log="${archive_dir}/http-${source_port}.log"
PYTHONDONTWRITEBYTECODE=1 /usr/bin/python3 -m http.server \
  "${source_port}" \
  --bind "${source_address}" \
  --directory "${archive_dir}" \
  > "${server_log}" 2>&1 &
server_pid="$!"
cleanup_server() {
  if kill -0 "${server_pid}" 2>/dev/null; then
    kill "${server_pid}"
    wait "${server_pid}" 2>/dev/null || true
  fi
}
trap cleanup_server EXIT
sleep 1
if ! kill -0 "${server_pid}" 2>/dev/null; then
  printf 'replicate-reference-runtime: source archive server failed to start\n' >&2
  exit 1
fi

archive_url="http://${source_address}:${source_port}/${archive_name}"
ninja_url="http://${source_address}:${source_port}/${ninja_archive_name}"
curl --fail --silent --show-error --head "${archive_url}" >/dev/null
curl --fail --silent --show-error --head "${ninja_url}" >/dev/null
target_ninja="${source_ninja}"
target_ninja_parent="$(dirname -- "${target_ninja}")"
ssh "${ssh_options[@]}" "${remote}" mkdir -p -- "${target_ninja_parent}"
if ssh "${ssh_options[@]}" "${remote}" test -e "${target_ninja}"; then
  target_ninja_digest="$(
    ssh "${ssh_options[@]}" "${remote}" sha256sum -- "${target_ninja}" \
      | awk '{ print $1 }'
  )"
  if [[ "${target_ninja_digest}" != "${ninja_digest}" ]]; then
    printf 'replicate-reference-runtime: target Ninja identity mismatch\n' >&2
    exit 1
  fi
else
  ssh "${ssh_options[@]}" "${remote}" \
    curl \
      --fail \
      --location \
      --retry 5 \
      --retry-all-errors \
      --silent \
      --show-error \
      --output "${target_ninja}.incomplete" \
      "${ninja_url}"
  target_ninja_digest="$(
    ssh "${ssh_options[@]}" "${remote}" sha256sum -- "${target_ninja}.incomplete" \
      | awk '{ print $1 }'
  )"
  if [[ "${target_ninja_digest}" != "${ninja_digest}" ]]; then
    printf 'replicate-reference-runtime: transferred Ninja digest mismatch\n' >&2
    exit 1
  fi
  ssh "${ssh_options[@]}" "${remote}" chmod 775 "${target_ninja}.incomplete"
  ssh "${ssh_options[@]}" "${remote}" mv -- "${target_ninja}.incomplete" "${target_ninja}"
fi
target_archive_dir="/home/jeweled/apodex-packages/reference-runtime"
target_archive="${target_archive_dir}/${archive_name}.incomplete"
ssh "${ssh_options[@]}" "${remote}" mkdir -p -- "${target_archive_dir}"
ssh "${ssh_options[@]}" "${remote}" \
  curl \
    --fail \
    --location \
    --retry 5 \
    --retry-all-errors \
    --silent \
    --show-error \
    --output "${target_archive}" \
    "${archive_url}"
target_archive_digest="$(
  ssh "${ssh_options[@]}" "${remote}" sha256sum -- "${target_archive}" \
    | awk '{ print $1 }'
)"
if [[ "${target_archive_digest}" != "${archive_digest}" ]]; then
  printf 'replicate-reference-runtime: transferred archive digest mismatch\n' >&2
  exit 1
fi

ssh "${ssh_options[@]}" "${remote}" \
  tar --extract --file="${target_archive}" --directory="${temporary}" --no-same-owner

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
ssh "${ssh_options[@]}" "${remote}" rm -- "${target_archive}"

printf 'replicate-reference-runtime: target=%s control=%s inventory=%s archive=%s ninja=%s status=INSTALLED\n' \
  "${target}" \
  "${target_control}" \
  "${inventory_digest}" \
  "${archive_digest}" \
  "${ninja_digest}"
