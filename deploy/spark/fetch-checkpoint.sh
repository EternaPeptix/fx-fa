#!/usr/bin/env bash
set -euo pipefail

readonly expected_revision="62583b464707ad58848bc2ab066747d8d5b02533"

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "${script_dir}/../.." && pwd)"
model_dir="${APODEX_MODEL_DIR:?Set APODEX_MODEL_DIR to the pinned checkpoint directory}"
base_url="${APODEX_SOURCE_BASE_URL:?Set APODEX_SOURCE_BASE_URL to the reviewed checkpoint source}"
checksum_manifest="${APODEX_CHECKSUM_MANIFEST:-${repo_root}/provenance/apodex-1.1-mini-62583b.sha256}"
file_list="${APODEX_FILE_LIST:-}"
single_file="${APODEX_FILE:-}"

fail() {
  printf 'fetch-checkpoint: %s\n' "$*" >&2
  exit 1
}

[[ "${base_url}" == http://* || "${base_url}" == https://* ]] || \
  fail "source URL must use HTTP or HTTPS"
base_url="${base_url%/}"
[[ "$(basename -- "${model_dir}")" == "${expected_revision}" ]] || \
  fail "model directory basename is not the pinned revision"
[[ -f "${checksum_manifest}" ]] || fail "checksum manifest does not exist: ${checksum_manifest}"
[[ -z "${file_list}" || -f "${file_list}" ]] || fail "file list does not exist: ${file_list}"
[[ -z "${file_list}" || -z "${single_file}" ]] || fail "set APODEX_FILE or APODEX_FILE_LIST, not both"
command -v curl >/dev/null 2>&1 || fail "curl is unavailable"
command -v sha256sum >/dev/null 2>&1 || fail "sha256sum is unavailable"

mkdir -p -- "${model_dir}"

if [[ -n "${single_file}" ]]; then
  files=("${single_file}")
elif [[ -n "${file_list}" ]]; then
  mapfile -t files < <(awk 'NF { print $1 }' "${file_list}")
else
  mapfile -t files < <(awk 'NF == 2 { print $2 }' "${checksum_manifest}")
fi
[[ "${#files[@]}" -gt 0 ]] || fail "no checkpoint files were selected"

completed=0
for relative in "${files[@]}"; do
  [[ "${relative}" != /* && "${relative}" != *".."* ]] || fail "unsafe checkpoint path: ${relative}"
  expected="$(awk -v target="${relative}" '$2 == target { print $1 }' "${checksum_manifest}")"
  [[ "${expected}" =~ ^[0-9a-f]{64}$ ]] || fail "file is absent or duplicated in manifest: ${relative}"

  final="${model_dir}/${relative}"
  partial="${final}.incomplete"
  mkdir -p -- "$(dirname -- "${final}")"

  if [[ -f "${final}" ]]; then
    observed="$(sha256sum -- "${final}" | awk '{ print $1 }')"
    [[ "${observed}" == "${expected}" ]] || fail "existing final file has the wrong digest: ${relative}"
    printf 'fetch-checkpoint: file=%s status=REUSED\n' "${relative}"
    completed=$((completed + 1))
    continue
  fi

  curl \
    --fail \
    --silent \
    --show-error \
    --location \
    --retry 5 \
    --retry-all-errors \
    --retry-delay 2 \
    --connect-timeout 10 \
    --speed-time 300 \
    --speed-limit 65536 \
    --continue-at - \
    --output "${partial}" \
    "${base_url}/${relative}"

  observed="$(sha256sum -- "${partial}" | awk '{ print $1 }')"
  [[ "${observed}" == "${expected}" ]] || fail "downloaded file has the wrong digest: ${relative}"
  mv -- "${partial}" "${final}"
  printf 'fetch-checkpoint: file=%s status=VERIFIED\n' "${relative}"
  completed=$((completed + 1))
done

printf 'fetch-checkpoint: revision=%s files=%s status=OK\n' \
  "${expected_revision}" "${completed}"
