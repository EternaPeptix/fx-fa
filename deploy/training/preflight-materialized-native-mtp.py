#!/usr/bin/env python3
"""Fail-closed preflight for a materialized Apodex native-MTP candidate."""

from __future__ import annotations

import argparse
import copy
import json
import pathlib

from mtp_contract import (
    CHECKPOINT_MANIFEST_SHA256,
    MODEL_ID,
    REVISION,
    canonical_digest,
    load_json,
    safe_relative,
    sha256_file,
    validate_contract,
    validate_overlay,
)


def fail(message: str) -> None:
    raise SystemExit(f"preflight-materialized-native-mtp: {message}")


def checkpoint_entries(path: pathlib.Path) -> dict[str, str]:
    if sha256_file(path) != CHECKPOINT_MANIFEST_SHA256:
        fail("checkpoint manifest digest mismatch")
    entries: dict[str, str] = {}
    for line_number, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        parts = raw_line.split()
        if len(parts) != 2:
            fail(f"invalid checkpoint manifest line {line_number}")
        digest, relative_value = parts
        relative = str(safe_relative(relative_value, "checkpoint path"))
        if relative in entries:
            fail(f"duplicate checkpoint path: {relative}")
        entries[relative] = digest
    if len(entries) != 28 or "config.json" not in entries or "model.safetensors.index.json" not in entries:
        fail("checkpoint manifest must contain the pinned 28 files")
    return entries


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", type=pathlib.Path, required=True)
    parser.add_argument("--checkpoint-manifest", type=pathlib.Path, required=True)
    parser.add_argument("--model-dir", type=pathlib.Path, required=True)
    args = parser.parse_args()
    contract_path = args.contract.expanduser().resolve()
    checkpoint_manifest = args.checkpoint_manifest.expanduser().resolve()
    model_dir = args.model_dir.expanduser().resolve()
    contract = load_json(contract_path, "training contract")
    validate_contract(contract)
    entries = checkpoint_entries(checkpoint_manifest)
    receipt_path = model_dir / "APODEX_MTP_MATERIALIZATION.json"
    receipt = load_json(receipt_path, "MTP materialization receipt")
    if receipt.get("schema_version") != 1 or receipt.get("status") != "materialized_candidate_not_promoted":
        fail("wrong materialization receipt identity")
    if receipt.get("target") != {"model_id": MODEL_ID, "revision": REVISION}:
        fail("materialized target identity mismatch")
    if receipt.get("contract_sha256") != sha256_file(contract_path):
        fail("materialized training contract mismatch")
    if receipt.get("checkpoint_manifest_sha256") != CHECKPOINT_MANIFEST_SHA256:
        fail("materialized checkpoint manifest mismatch")

    materialized_config = model_dir / "config.json"
    if not materialized_config.is_symlink():
        fail("materialized config must be an immutable base symlink")
    base_dir = materialized_config.resolve(strict=True).parent
    candidate_manifest_link = model_dir / "APODEX_MTP_OVERLAY.json"
    if not candidate_manifest_link.is_symlink():
        fail("materialized overlay manifest must be a candidate symlink")
    candidate_dir = candidate_manifest_link.resolve(strict=True).parent
    overlay_manifest, schema, tensor_artifacts, artifact_digests = validate_overlay(
        contract_path, contract, base_dir, candidate_dir
    )

    for relative, expected_digest in entries.items():
        base_path = base_dir / relative
        if not base_path.is_file() or sha256_file(base_path) != expected_digest:
            fail(f"immutable base checkpoint mismatch: {relative}")
        if relative == "model.safetensors.index.json":
            continue
        materialized_path = model_dir / relative
        if not materialized_path.is_symlink() or materialized_path.resolve(strict=True) != base_path.resolve(strict=True):
            fail(f"materialized base link mismatch: {relative}")

    for artifact_name, expected_digest in artifact_digests.items():
        materialized_path = model_dir / artifact_name
        candidate_path = candidate_dir / artifact_name
        if not materialized_path.is_symlink() or materialized_path.resolve(strict=True) != candidate_path.resolve(strict=True):
            fail(f"materialized candidate link mismatch: {artifact_name}")
        if sha256_file(materialized_path) != expected_digest:
            fail(f"materialized candidate digest mismatch: {artifact_name}")

    base_index_path = base_dir / "model.safetensors.index.json"
    materialized_index_path = model_dir / "model.safetensors.index.json"
    if materialized_index_path.is_symlink() or not materialized_index_path.is_file():
        fail("materialized model index must be a receipt-bound regular file")
    base_index = load_json(base_index_path, "base checkpoint index")
    materialized_index = load_json(materialized_index_path, "materialized checkpoint index")
    expected_index = copy.deepcopy(base_index)
    for name, artifact_name in tensor_artifacts.items():
        expected_index["weight_map"][name] = artifact_name
    if materialized_index != expected_index:
        fail("materialized model index differs from the exact base-plus-overlay mapping")
    expected_receipt_fields = {
        "base_index_sha256": sha256_file(base_index_path),
        "overlay_manifest_sha256": sha256_file(candidate_manifest_link),
        "artifact_digests": artifact_digests,
        "tensor_count": len(schema),
        "tensor_schema_sha256": canonical_digest(schema),
        "resolved_index_sha256": sha256_file(materialized_index_path),
        "training": overlay_manifest["training"],
    }
    for field, expected in expected_receipt_fields.items():
        if receipt.get(field) != expected:
            fail(f"materialization receipt field mismatch: {field}")

    allowed = set(entries)
    allowed.update(artifact_digests)
    allowed.update(
        {
            "APODEX_MTP_OVERLAY.json",
            "APODEX_MTP_MATERIALIZATION.json",
        }
    )
    observed = {
        str(path.relative_to(model_dir))
        for path in model_dir.rglob("*")
        if path.is_file() or path.is_symlink()
    }
    if observed != allowed:
        fail(f"materialized file set mismatch: extra={sorted(observed - allowed)[:3]} missing={sorted(allowed - observed)[:3]}")
    print(
        f"preflight-materialized-native-mtp: base_files={len(entries)} tensors={len(schema)} "
        "status=OK_CANDIDATE_NOT_PROMOTED"
    )


if __name__ == "__main__":
    main()
