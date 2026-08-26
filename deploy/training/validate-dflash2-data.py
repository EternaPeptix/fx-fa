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
    DATASET_MANIFEST_SCHEMA,
    DATASET_SCHEMA,
    canonical_json_sha256,
    load_contract,
    sha256_file,
    validate_model_metadata,
)
from dflash2_tokenization import load_training_tokenizer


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
            tokenization = prompt_meta.get("tokenization")
            if (
                not isinstance(tokenization, dict)
                or not isinstance(tokenization.get("prompt_tokens"), int)
                or tokenization["prompt_tokens"] <= 0
            ):
                fail(f"prompt tokenization metadata drift at {path}:{line_number}")
            maximum_prompt_tokens = (
                contract["dataset"]["maximum_sequence_tokens"]
                - contract["dataset"]["maximum_target_response_tokens"]
                - contract["dataset"]["response_template_overhead_tokens"]
            )
            if (
                tokenization.get("mode") != "enable_thinking_false_template_prefix"
                or tokenization.get("maximum_prompt_tokens") != maximum_prompt_tokens
                or tokenization["prompt_tokens"] > maximum_prompt_tokens
            ):
                fail(f"prompt token budget drift at {path}:{line_number}")
            for digest_key in ("original_sha256", "effective_sha256", "probe_sha256"):
                digest = tokenization.get(digest_key)
                if not isinstance(digest, str) or len(digest) != 64:
                    fail(f"prompt tokenizer digest drift at {path}:{line_number}")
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
                "max_tokens": dataset["maximum_target_response_tokens"],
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


def audit_split_tokens(
    path: pathlib.Path,
    split: str,
    tokenizer,
    contract: dict[str, Any],
) -> dict[str, Any]:
    from nemo_automodel.components.datasets.llm.chat_dataset import ChatDataset

    dataset = ChatDataset(
        str(path),
        tokenizer=tokenizer,
        seq_length=None,
        padding="do_not_pad",
        truncation="do_not_truncate",
        shuffle_seed=None,
        unshifted=True,
        mask_reasoning_content=True,
    )
    maximum = contract["dataset"]["maximum_sequence_tokens"]
    block_size = contract["draft"]["block_size"]
    total_tokens: list[int] = []
    supervised_tokens: list[int] = []
    for index in range(len(dataset)):
        sample = dataset[index]
        input_ids = sample.get("input_ids")
        loss_mask = sample.get("loss_mask")
        if not isinstance(input_ids, list) or not isinstance(loss_mask, list) or len(input_ids) != len(loss_mask):
            fail(f"tokenizer emitted an invalid sample for {split}:{index + 1}")
        if len(input_ids) > maximum:
            fail(f"{split}:{index + 1} has {len(input_ids)} tokens and would be truncated at {maximum}")
        supervised = [position for position, value in enumerate(loss_mask) if value]
        if not supervised:
            fail(f"{split}:{index + 1} has no assistant-supervised tokens")
        if supervised[0] > maximum - block_size:
            fail(f"{split}:{index + 1} has no valid DFlash2 anchor before the block boundary")
        if supervised != list(range(supervised[0], supervised[-1] + 1)):
            fail(f"{split}:{index + 1} has a non-contiguous assistant loss mask")
        if any(token_id < 0 or token_id >= contract["target"]["vocab_size"] for token_id in input_ids):
            fail(f"{split}:{index + 1} contains an out-of-range token ID")
        total_tokens.append(len(input_ids))
        supervised_tokens.append(len(supervised))
    if not total_tokens:
        fail(f"token audit found no rows in {split}")
    ordered_total = sorted(total_tokens)
    ordered_supervised = sorted(supervised_tokens)
    return {
        "rows": len(total_tokens),
        "sequence_tokens": {
            "minimum": ordered_total[0],
            "median": ordered_total[len(ordered_total) // 2],
            "p95": ordered_total[int((len(ordered_total) - 1) * 0.95)],
            "maximum": ordered_total[-1],
        },
        "supervised_tokens": {
            "minimum": ordered_supervised[0],
            "median": ordered_supervised[len(ordered_supervised) // 2],
            "maximum": ordered_supervised[-1],
        },
        "truncated_rows": 0,
        "rows_without_valid_anchor": 0,
    }


def validate_empty_error_ledger(path: pathlib.Path, split: str) -> dict[str, Any]:
    if not path.is_file():
        fail(f"missing generation error ledger for {split}: {path}")
    rows = 0
    with path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, 1):
            if raw_line.strip():
                rows += 1
                try:
                    json.loads(raw_line)
                except json.JSONDecodeError as exc:
                    fail(f"invalid generation error ledger at {path}:{line_number}: {exc}")
    if rows:
        fail(f"generation error ledger for {split} contains {rows} unresolved errors")
    return {"file": path.name, "sha256": sha256_file(path), "rows": 0}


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
    parser.add_argument("--model-dir", type=pathlib.Path, required=True)
    parser.add_argument("--train", type=pathlib.Path, required=True)
    parser.add_argument("--validation", type=pathlib.Path, required=True)
    parser.add_argument("--manifest", type=pathlib.Path)
    parser.add_argument("--allow-smoke-size", action="store_true")
    args = parser.parse_args()

    contract_path = args.contract.expanduser().resolve()
    contract = load_contract(contract_path)
    model_dir = args.model_dir.expanduser().resolve()
    validate_model_metadata(model_dir, contract)
    tokenizer, tokenizer_contract = load_training_tokenizer(str(model_dir))
    prompt_hashes: set[str] = set()
    train_path = args.train.expanduser().resolve()
    validation_path = args.validation.expanduser().resolve()
    train = validate_split(train_path, "train", contract, prompt_hashes)
    validation = validate_split(validation_path, "validation", contract, prompt_hashes)
    train["token_audit"] = audit_split_tokens(train_path, "train", tokenizer, contract)
    validation["token_audit"] = audit_split_tokens(
        validation_path, "validation", tokenizer, contract
    )
    error_ledgers = {
        "train": validate_empty_error_ledger(train_path.with_name("train-errors.jsonl"), "train"),
        "validation": validate_empty_error_ledger(
            validation_path.with_name("validation-errors.jsonl"), "validation"
        ),
    }
    if not args.allow_smoke_size:
        if train["rows"] < contract["dataset"]["minimum_train_rows"]:
            fail("train split is below the production minimum")
        if validation["rows"] < contract["dataset"]["minimum_validation_rows"]:
            fail("validation split is below the production minimum")
    manifest = {
        "schema_version": 1,
        "schema": DATASET_MANIFEST_SCHEMA,
        "contract": {
            "id": contract["id"],
            "path": str(contract_path),
            "sha256": sha256_file(contract_path),
        },
        "target": {
            "model_id": contract["target"]["model_id"],
            "revision": contract["target"]["revision"],
        },
        "tokenizer": tokenizer_contract,
        "prompt_source": {
            "dataset": contract["dataset"]["prompt_source"],
            "revision": contract["dataset"]["prompt_source_revision"],
            "license": contract["dataset"]["prompt_source_license"],
            "file": contract["dataset"]["prompt_source_file"],
            "file_sha256": contract["dataset"]["prompt_source_file_sha256"],
        },
        "splits": {"train": train, "validation": validation},
        "generation_errors": error_ledgers,
        "unique_prompt_count": len(prompt_hashes),
    }
    manifest["content_sha256"] = canonical_json_sha256(manifest)
    if args.manifest is not None:
        write_manifest(args.manifest.expanduser().resolve(), manifest)
    print(json.dumps(manifest, sort_keys=True))


if __name__ == "__main__":
    main()
