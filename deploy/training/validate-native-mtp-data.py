#!/usr/bin/env python3
"""Validate a prepared Apodex native-MTP token cache without model imports."""

from __future__ import annotations

import argparse
import pathlib

from mtp_contract import load_json, validate_contract, validate_dataset_files


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", type=pathlib.Path, required=True)
    parser.add_argument("--manifest", type=pathlib.Path, required=True)
    args = parser.parse_args()
    contract_path = args.contract.expanduser().resolve()
    manifest_path = args.manifest.expanduser().resolve()
    contract = load_json(contract_path, "training contract")
    manifest = load_json(manifest_path, "dataset manifest")
    validate_contract(contract)
    totals = validate_dataset_files(manifest_path, manifest, contract, contract_path)
    print(
        f"validate-native-mtp-data: rows={totals['rows']} tokens={totals['tokens']} "
        f"supervised={totals['supervised_tokens']} status=OK"
    )


if __name__ == "__main__":
    main()
