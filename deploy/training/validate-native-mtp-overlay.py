#!/usr/bin/env python3
"""Validate that a trained overlay changes exactly the 785 native MTP tensors."""

from __future__ import annotations

import argparse
import pathlib

from mtp_contract import (
    MODEL_ID,
    REVISION,
    atomic_write_json,
    canonical_digest,
    load_json,
    sha256_file,
    validate_contract,
    validate_overlay,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", type=pathlib.Path, required=True)
    parser.add_argument("--model-dir", type=pathlib.Path, required=True)
    parser.add_argument("--candidate-dir", type=pathlib.Path, required=True)
    parser.add_argument("--receipt", type=pathlib.Path)
    args = parser.parse_args()
    contract_path = args.contract.expanduser().resolve()
    model_dir = args.model_dir.expanduser().resolve()
    candidate_dir = args.candidate_dir.expanduser().resolve()
    contract = load_json(contract_path, "training contract")
    validate_contract(contract)
    manifest, schema, _, artifact_digests = validate_overlay(
        contract_path, contract, model_dir, candidate_dir
    )
    receipt = {
        "schema_version": 1,
        "status": "candidate_validated_not_promoted",
        "target": {"model_id": MODEL_ID, "revision": REVISION},
        "contract_sha256": sha256_file(contract_path),
        "overlay_manifest_sha256": sha256_file(candidate_dir / "APODEX_MTP_OVERLAY.json"),
        "artifact_digests": artifact_digests,
        "tensor_count": len(schema),
        "tensor_schema_sha256": canonical_digest(schema),
        "training": manifest["training"],
    }
    if args.receipt:
        atomic_write_json(args.receipt.expanduser().resolve(), receipt)
    print(
        f"validate-native-mtp-overlay: tensors={len(schema)} "
        f"schema={receipt['tensor_schema_sha256']} status=candidate_validated_not_promoted"
    )


if __name__ == "__main__":
    main()
