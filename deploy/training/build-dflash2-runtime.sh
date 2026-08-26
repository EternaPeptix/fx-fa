#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "${script_dir}/../.." && pwd)"
contract_path="${APODEX_DFLASH2_CONTRACT:-${repo_root}/training/apodex-dflash2-v1.json}"
nemo_source="${APODEX_NEMO_SOURCE:-}"

if [[ -z "${nemo_source}" ]]; then
  echo "build-dflash2-runtime: set APODEX_NEMO_SOURCE to the pinned AutoModel checkout" >&2
  exit 1
fi
if [[ ! -d "${nemo_source}" ]]; then
  echo "build-dflash2-runtime: AutoModel source directory does not exist: ${nemo_source}" >&2
  exit 1
fi

readarray -t contract_values < <(
  python3 - "${contract_path}" <<'PY'
import json
import pathlib
import sys

value = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
print(value["implementation"]["source_revision"])
print(value["runtime"]["base_image"])
print(value["runtime"]["base_image_id"])
print(value["runtime"]["image_tag"])
PY
)
expected_revision="${contract_values[0]}"
base_image="${contract_values[1]}"
expected_base_id="${contract_values[2]}"
image_tag="${contract_values[3]}"

actual_revision="$(git -C "${nemo_source}" rev-parse HEAD)"
if [[ "${actual_revision}" != "${expected_revision}" ]]; then
  echo "build-dflash2-runtime: AutoModel revision drift: ${actual_revision} != ${expected_revision}" >&2
  exit 1
fi
if ! git -C "${nemo_source}" diff --quiet || ! git -C "${nemo_source}" diff --cached --quiet; then
  echo "build-dflash2-runtime: refusing a dirty AutoModel source checkout" >&2
  exit 1
fi

if [[ -d "${repo_root}/.git" ]]; then
  harness_revision="$(git -C "${repo_root}" rev-parse HEAD)"
  if ! git -C "${repo_root}" diff --quiet || ! git -C "${repo_root}" diff --cached --quiet; then
    echo "build-dflash2-runtime: refusing a dirty harness checkout" >&2
    exit 1
  fi
else
  harness_revision_file="${APODEX_HARNESS_REVISION_FILE:-${repo_root}/APODEX_HARNESS_REVISION}"
  if [[ ! -f "${harness_revision_file}" ]]; then
    echo "build-dflash2-runtime: packaged harness omits revision receipt: ${harness_revision_file}" >&2
    exit 1
  fi
  harness_revision="$(tr -d '\r\n' < "${harness_revision_file}")"
  PYTHONPATH="${script_dir}" python3 - "${repo_root}" "${harness_revision}" <<'PY'
import pathlib
import sys

from dflash2_contract import validate_harness_bundle

validate_harness_bundle(pathlib.Path(sys.argv[1]), sys.argv[2])
PY
fi
if [[ ! "${harness_revision}" =~ ^[0-9a-f]{40}$ ]]; then
  echo "build-dflash2-runtime: invalid harness revision: ${harness_revision}" >&2
  exit 1
fi

actual_base_id="$(docker image inspect "${base_image}" --format '{{.Id}}')"
if [[ "${actual_base_id}" != "${expected_base_id}" ]]; then
  echo "build-dflash2-runtime: base image drift: ${actual_base_id} != ${expected_base_id}" >&2
  exit 1
fi
if docker image inspect "${image_tag}" >/dev/null 2>&1; then
  echo "build-dflash2-runtime: refusing to replace existing image tag: ${image_tag}" >&2
  exit 1
fi

docker build \
  --pull=false \
  --build-arg "BASE_IMAGE=${base_image}" \
  --build-arg "APODEX_NEMO_AUTOMODEL_REVISION=${expected_revision}" \
  --build-arg "APODEX_BASE_IMAGE_ID=${expected_base_id}" \
  --label "ai.apodex.harness.revision=${harness_revision}" \
  --file "${script_dir}/Dockerfile.dflash2" \
  --tag "${image_tag}" \
  "${nemo_source}"

image_id="$(docker image inspect "${image_tag}" --format '{{.Id}}')"
echo "build-dflash2-runtime: image=${image_tag} id=${image_id} source=${expected_revision} harness=${harness_revision} status=BUILT"
