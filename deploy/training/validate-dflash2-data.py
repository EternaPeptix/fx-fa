#!/usr/bin/env python3
"""Validate target-regenerated DFlash2 JSONL and emit an immutable manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import tempfile
from typing import Any

from dflash2_contract import (
    DATASET_SCHEMA,
    canonical_json_sha256,
    load_contract,
    sha256_file,
)


MANIFEST_SCHEMA = "apodex-dflash2-dataset-manifest-v1"


def fail(message: str) -> None:
    raise SystemExit(f"validate-dflash2-data: {message}")


def validate_split(
    path: pathlib.Path,
    split: str,
    contract: dict[str, Any],
    prompt_hashes: set[str],
) -> dict[str, Any]:
    sample_ids: set[str] = set()
    response_hashes: set[str] = set()
    row_count = 0
    prompt_characters = 0
    response_characters = 0
    with path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, 1):
            try:
                row = json.loads(raw_line)
            except json.JSONDecodeError as exc:
                fail(f"invalid JSON at {path}:{line_number}: {exc}")
            if not isinstance(row, dict) or row.get("schema") != DATASET_SCHEMA or row.get("split") != split:
                fail(f"row identity drift at {path}:{line_number}")
            sample_id = row.get("sample_id")
            if not isinstance(sample_id, str) or not sample_id or sample_id in sample_ids:
                fail(f"invalid or duplicate sample_id at {path}:{line_number}")
            if row.get("group_id") != sample_id or row.get("secret_free") is not True:
                fail(f"group or secret-free contract drift at {path}:{line_number}")
            messages = row.get("messages")
            if (
                not isinstance(messages, list)
                or len(messages) != 2
                or not all(isinstance(message, dict) for message in messages)
                or [message.get("role") for message in messages] != ["user", "assistant"]
            ):
                fail(f"messages must be one user/assistant pair at {path}:{line_number}")
            prompt = messages[0].get("content")
            response = messages[1].get("content")
            if not isinstance(prompt, str) or not prompt.strip() or not isinstance(response, str) or not response.strip():
                fail(f"empty prompt or response at {path}:{line_number}")
            prompt_meta = row.get("prompt")
            generation = row.get("target_generation")
            if not isinstance(prompt_meta, dict) or not isinstance(generation, dict):
                fail(f"row omits provenance at {path}:{line_number}")
            prompt_sha = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
            response_sha = hashlib.sha256(response.encode("utf-8")).hexdigest()
            if prompt_meta.get("sha256") != prompt_sha or generation.get("response_sha256") != response_sha:
                fail(f"text digest mismatch at {path}:{line_number}")
            source = prompt_meta.get("source")
            dataset = contract["dataset"]
            if not isinstance(source, dict) or source.get("dataset") != dataset["prompt_source"]:
                fail(f"prompt dataset drift at {path}:{line_number}")
            if source.get("revision") != dataset["prompt_source_revision"] or source.get("license") != dataset["prompt_source_license"]:
                fail(f"prompt source revision/license drift at {path}:{line_number}")
            if source.get("file") != dataset["prompt_source_file"]:
                fail(f"prompt source file drift at {path}:{line_number}")
            if source.get("file_sha256") != dataset["prompt_source_file_sha256"]:
                fail(f"prompt source file digest drift at {path}:{line_number}")
            expected_generation = {
                "model_id": contract["target"]["model_id"],
                "served_model_id": contract["target"]["served_model_id"],
                "revision": contract["target"]["revision"],
                "thinking": False,
                "generated_by_target": True,
                "temperature": 0.0,
            }
            for key, value in expected_generation.items():
                if generation.get(key) != value:
                    fail(f"target generation drift for {key} at {path}:{line_number}")
            if prompt_sha in prompt_hashes:
                fail(f"prompt overlap across splits at {path}:{line_number}")
            prompt_hashes.add(prompt_sha)
            sample_ids.add(sample_id)
            response_hashes.add(response_sha)
            row_count += 1
            prompt_characters += len(prompt)
            response_characters += len(response)
    if row_count == 0:
        fail(f"empty dataset split: {path}")
    return {
        "path": str(path),
        "sha256": sha256_file(path),
        "rows": row_count,
        "unique_responses": len(response_hashes),
        "prompt_characters": prompt_characters,
        "response_characters": response_characters,
    }


def write_manifest(path: pathlib.Path, value: dict[str, Any]) -> None:
    if path.exists():
        fail(f"refusing to replace existing manifest: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = pathlib.Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", type=pathlib.Path, required=True)
    parser.add_argument("--train", type=pathlib.Path, required=True)
    parser.add_argument("--validation", type=pathlib.Path, required=True)
    parser.add_argument("--manifest", type=pathlib.Path)
    parser.add_argument("--allow-smoke-size", action="store_true")
    args = parser.parse_args()

    contract_path = args.contract.expanduser().resolve()
    contract = load_contract(contract_path)
    prompt_hashes: set[str] = set()
    train = validate_split(args.train.expanduser().resolve(), "train", contract, prompt_hashes)
    validation = validate_split(args.validation.expanduser().resolve(), "validation", contract, prompt_hashes)
    if not args.allow_smoke_size:
        if train["rows"] < contract["dataset"]["minimum_train_rows"]:
            fail("train split is below the production minimum")
        if validation["rows"] < contract["dataset"]["minimum_validation_rows"]:
            fail("validation split is below the production minimum")
    manifest = {
        "schema_version": 1,
        "schema": MANIFEST_SCHEMA,
        "contract": {
            "id": contract["id"],
            "path": str(contract_path),
            "sha256": sha256_file(contract_path),
        },
        "target": {
            "model_id": contract["target"]["model_id"],
            "revision": contract["target"]["revision"],
        },
        "prompt_source": {
            "dataset": contract["dataset"]["prompt_source"],
            "revision": contract["dataset"]["prompt_source_revision"],
            "license": contract["dataset"]["prompt_source_license"],
        },
        "splits": {"train": train, "validation": validation},
        "unique_prompt_count": len(prompt_hashes),
    }
    manifest["content_sha256"] = canonical_json_sha256(manifest)
    if args.manifest is not None:
        write_manifest(args.manifest.expanduser().resolve(), manifest)
    print(json.dumps(manifest, sort_keys=True))


if __name__ == "__main__":
    main()
