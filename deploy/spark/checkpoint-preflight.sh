#!/usr/bin/env bash
set -euo pipefail

readonly expected_revision="62583b464707ad58848bc2ab066747d8d5b02533"
readonly expected_architecture="Qwen3_5MoeForConditionalGeneration"
readonly expected_context="262144"
readonly expected_files="28"

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "${script_dir}/../.." && pwd)"
model_dir="${APODEX_MODEL_DIR:?Set APODEX_MODEL_DIR to the pinned checkpoint directory}"
checksum_manifest="${APODEX_CHECKSUM_MANIFEST:-${repo_root}/provenance/apodex-1.1-mini-62583b.sha256}"

fail() {
  printf 'checkpoint-preflight: %s\n' "$*" >&2
  exit 1
}

[[ -d "${model_dir}" ]] || fail "model directory does not exist: ${model_dir}"
[[ -f "${checksum_manifest}" ]] || fail "checksum manifest does not exist: ${checksum_manifest}"
[[ "$(basename -- "${model_dir}")" == "${expected_revision}" ]] || \
  fail "model directory basename is not the pinned revision"

partial_file="$(find "${model_dir}" -type f -name '*.incomplete' -print -quit)"
[[ -z "${partial_file}" ]] || fail "partial download marker remains: ${partial_file}"

manifest_files="$(awk 'NF == 2 { count += 1 } END { print count + 0 }' "${checksum_manifest}")"
[[ "${manifest_files}" == "${expected_files}" ]] || fail "checksum manifest must contain exactly ${expected_files} files"

if command -v sha256sum >/dev/null 2>&1; then
  (
    cd -- "${model_dir}"
    sha256sum --check --strict "${checksum_manifest}"
  )
elif command -v shasum >/dev/null 2>&1; then
  (
    cd -- "${model_dir}"
    shasum -a 256 --check "${checksum_manifest}"
  )
else
  fail "no SHA-256 checker is available"
fi

python3 - "${model_dir}" <<'PY'
import json
import pathlib
import sys

model_dir = pathlib.Path(sys.argv[1])
config_path = model_dir / "config.json"
config = json.loads(config_path.read_text(encoding="utf-8"))
text = config.get("text_config", {})
architectures = config.get("architectures", [])
index = json.loads((model_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
weight_map = index.get("weight_map", {})
mtp_weights = {key: shard for key, shard in weight_map.items() if "mtp." in key}

expected_layers = [
    "linear_attention",
    "linear_attention",
    "linear_attention",
    "full_attention",
] * 10

checks = {
    "architecture": architectures == ["Qwen3_5MoeForConditionalGeneration"],
    "native context": text.get("max_position_embeddings") == 262144,
    "layer topology": text.get("layer_types") == expected_layers,
    "MTP layer": text.get("mtp_num_hidden_layers") == 1,
    "mamba state dtype": text.get("mamba_ssm_dtype") == "float32",
    "mRoPE sections": text.get("rope_parameters", {}).get("mrope_section") == [11, 11, 10],
    "mRoPE interleaving": text.get("rope_parameters", {}).get("mrope_interleaved") is True,
    "native RoPE": text.get("rope_parameters", {}).get("rope_type") == "default",
    "native RoPE theta": text.get("rope_parameters", {}).get("rope_theta") == 10_000_000,
    "weight tensor count": len(weight_map) == 1811,
    "native MTP tensor count": len(mtp_weights) == 785,
    "native MTP shard": set(mtp_weights.values()) == {"model-00015-of-00015.safetensors"},
    "native MTP projection": "mtp.fc.weight" in mtp_weights,
    "native MTP layer": "mtp.layers.0.input_layernorm.weight" in mtp_weights,
}

failed = [name for name, passed in checks.items() if not passed]
if failed:
    raise SystemExit("checkpoint-preflight: config mismatch: " + ", ".join(failed))

print("checkpoint-preflight: config and native MTP identities OK")
PY

printf 'checkpoint-preflight: revision=%s files=%s architecture=%s context=%s status=OK\n' \
  "${expected_revision}" "${expected_files}" "${expected_architecture}" "${expected_context}"
