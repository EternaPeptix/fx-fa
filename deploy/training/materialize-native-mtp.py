#!/usr/bin/env python3
"""Materialize an immutable full model view backed by a validated MTP overlay."""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import shutil
import tempfile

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
    raise SystemExit(f"materialize-native-mtp: {message}")


def write_json(path: pathlib.Path, value: object) -> None:
    with path.open("xb") as handle:
        handle.write(json.dumps(value, sort_keys=True, indent=2).encode("utf-8") + b"\n")
        handle.flush()
        os.fsync(handle.fileno())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", type=pathlib.Path, required=True)
    parser.add_argument("--model-dir", type=pathlib.Path, required=True)
    parser.add_argument("--candidate-dir", type=pathlib.Path, required=True)
    parser.add_argument("--checkpoint-manifest", type=pathlib.Path, required=True)
    parser.add_argument("--destination", type=pathlib.Path, required=True)
    args = parser.parse_args()
    contract_path = args.contract.expanduser().resolve()
    model_dir = args.model_dir.expanduser().resolve()
    candidate_dir = args.candidate_dir.expanduser().resolve()
    checkpoint_manifest = args.checkpoint_manifest.expanduser().resolve()
    destination = args.destination.expanduser().resolve()
    if destination.exists():
        fail(f"refusing to replace existing destination: {destination}")
    contract = load_json(contract_path, "training contract")
    validate_contract(contract)
    if sha256_file(checkpoint_manifest) != CHECKPOINT_MANIFEST_SHA256:
        fail("checkpoint manifest digest mismatch")
    checkpoint_files: list[str] = []
    for line_number, raw_line in enumerate(checkpoint_manifest.read_text(encoding="utf-8").splitlines(), 1):
        parts = raw_line.split()
        if len(parts) != 2:
            fail(f"invalid checkpoint manifest line {line_number}")
        relative = str(safe_relative(parts[1], "checkpoint manifest path"))
        if relative in checkpoint_files:
            fail(f"duplicate checkpoint manifest path: {relative}")
        checkpoint_files.append(relative)
    if len(checkpoint_files) != 28 or "model.safetensors.index.json" not in checkpoint_files:
        fail("checkpoint manifest must contain the pinned 28 files")
    manifest, schema, tensor_artifacts, artifact_digests = validate_overlay(
        contract_path, contract, model_dir, candidate_dir
    )
    if set(artifact_digests) & set(checkpoint_files):
        fail("candidate artifact path collides with the pinned checkpoint")
    base_index_path = model_dir / "model.safetensors.index.json"
    base_index = load_json(base_index_path, "base checkpoint index")
    resolved_index = json.loads(json.dumps(base_index))
    for name, artifact_name in tensor_artifacts.items():
        resolved_index["weight_map"][name] = artifact_name

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = pathlib.Path(tempfile.mkdtemp(prefix=f".{destination.name}.", dir=destination.parent))
    try:
        reserved = {
            "model.safetensors.index.json",
            "APODEX_MTP_OVERLAY.json",
            "APODEX_MTP_MATERIALIZATION.json",
            *artifact_digests,
        }
        for relative_value in checkpoint_files:
            if relative_value in reserved:
                continue
            source = model_dir / relative_value
            if not source.is_file():
                fail(f"base model omits checkpoint file: {relative_value}")
            target = temporary / relative_value
            target.parent.mkdir(parents=True, exist_ok=True)
            os.symlink(source.resolve(), target)
        for artifact_name in sorted(artifact_digests):
            safe_relative(artifact_name, "candidate artifact")
            target = temporary / artifact_name
            target.parent.mkdir(parents=True, exist_ok=True)
            os.symlink((candidate_dir / artifact_name).resolve(), target)
        os.symlink((candidate_dir / "APODEX_MTP_OVERLAY.json").resolve(), temporary / "APODEX_MTP_OVERLAY.json")
        write_json(temporary / "model.safetensors.index.json", resolved_index)
        receipt = {
            "schema_version": 1,
            "status": "materialized_candidate_not_promoted",
            "target": {"model_id": MODEL_ID, "revision": REVISION},
            "contract_sha256": sha256_file(contract_path),
            "base_index_sha256": sha256_file(base_index_path),
            "checkpoint_manifest_sha256": sha256_file(checkpoint_manifest),
            "overlay_manifest_sha256": sha256_file(candidate_dir / "APODEX_MTP_OVERLAY.json"),
            "artifact_digests": artifact_digests,
            "tensor_count": len(schema),
            "tensor_schema_sha256": canonical_digest(schema),
            "resolved_index_sha256": sha256_file(temporary / "model.safetensors.index.json"),
            "training": manifest["training"],
        }
        write_json(temporary / "APODEX_MTP_MATERIALIZATION.json", receipt)
        os.replace(temporary, destination)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    print(
        f"materialize-native-mtp: tensors={len(schema)} destination={destination} "
        "status=materialized_candidate_not_promoted"
    )


if __name__ == "__main__":
    main()
