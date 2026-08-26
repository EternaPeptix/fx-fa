#!/usr/bin/env python3
"""Create an exact, text-free token cache for Apodex native-MTP training."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
import hashlib
import json
import os
import pathlib
import shutil
import sys
import tempfile
from typing import Any

from mtp_contract import (
    CONTRACT_ID,
    DATASET_SCHEMA,
    MODEL_ID,
    REVISION,
    canonical_bytes,
    canonical_digest,
    load_json,
    safe_relative,
    sha256_file,
    validate_contract,
    validate_dataset_files,
)


ALLOWED_SPLITS = ("train", "validation", "test")


def fail(message: str) -> None:
    raise SystemExit(f"prepare-native-mtp-data: {message}")


def parse_input(value: str) -> tuple[str, pathlib.Path]:
    split, separator, path_value = value.partition("=")
    if separator != "=" or split not in ALLOWED_SPLITS or not path_value:
        fail(f"--input must use SPLIT=PATH with split in {ALLOWED_SPLITS}: {value!r}")
    return split, pathlib.Path(path_value).expanduser().resolve()


def require_target_metadata(row: dict[str, Any], source: pathlib.Path, line_number: int) -> None:
    target = row.get("target_generation")
    if not isinstance(target, dict):
        fail(f"{source}:{line_number} omits target_generation")
    expected = {
        "model_id": MODEL_ID,
        "revision": REVISION,
        "thinking": False,
        "generated_by_target": True,
    }
    for key, value in expected.items():
        if target.get(key) != value:
            fail(f"{source}:{line_number} target_generation.{key} must equal {value!r}")
    if row.get("secret_free") is not True:
        fail(f"{source}:{line_number} requires an explicit secret_free=true attestation")


def validate_messages(messages: Any, source: pathlib.Path, line_number: int) -> list[dict[str, Any]]:
    if not isinstance(messages, list) or len(messages) < 2:
        fail(f"{source}:{line_number} messages must contain at least two entries")
    normalized: list[dict[str, Any]] = []
    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            fail(f"{source}:{line_number} message {index} is not an object")
        role = message.get("role")
        if role not in {"system", "user", "assistant", "tool"}:
            fail(f"{source}:{line_number} message {index} has invalid role {role!r}")
        if role == "system" and index != 0:
            fail(f"{source}:{line_number} system message must be first")
        if "content" not in message and "tool_calls" not in message:
            fail(f"{source}:{line_number} message {index} has no content or tool_calls")
        normalized.append(message)
    if normalized[-1].get("role") != "assistant":
        fail(f"{source}:{line_number} must end with a target-generated assistant message")
    return normalized


def tokenize_with_assistant_mask(tokenizer: Any, messages: list[dict[str, Any]], tools: Any) -> tuple[list[int], list[int]]:
    previous: list[int] = []
    loss_mask: list[int] = []
    for index, message in enumerate(messages):
        kwargs: dict[str, Any] = {
            "tokenize": True,
            "add_generation_prompt": False,
            "enable_thinking": False,
        }
        if tools is not None:
            kwargs["tools"] = tools
        current = tokenizer.apply_chat_template(messages[: index + 1], **kwargs)
        if isinstance(current, Mapping):
            if "input_ids" not in current:
                fail("tokenizer chat-template mapping omits input_ids")
            current = current["input_ids"]
        if hasattr(current, "tolist"):
            current = current.tolist()
        if not isinstance(current, list) or not all(isinstance(token, int) for token in current):
            fail("tokenizer returned a non-integral chat-template result")
        if current[: len(previous)] != previous:
            fail(f"chat template rewrote an existing prefix at message {index}; refusing ambiguous loss masks")
        delta = len(current) - len(previous)
        loss_mask.extend([1 if message.get("role") == "assistant" else 0] * delta)
        previous = current
    if len(previous) != len(loss_mask):
        fail("internal token/loss-mask length mismatch")
    return previous, loss_mask


def canonical_line(value: Any) -> bytes:
    return canonical_bytes(value) + b"\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", type=pathlib.Path, required=True)
    parser.add_argument("--model-dir", type=pathlib.Path, required=True)
    parser.add_argument("--input", action="append", required=True, metavar="SPLIT=PATH")
    parser.add_argument("--output-dir", type=pathlib.Path, required=True)
    parser.add_argument("--max-length", type=int)
    args = parser.parse_args()

    contract_path = args.contract.expanduser().resolve()
    model_dir = args.model_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    contract = load_json(contract_path, "training contract")
    validate_contract(contract)
    max_length = (
        args.max_length
        if args.max_length is not None
        else contract["dataset"]["maximum_sequence_tokens"]
    )
    if max_length < 3 or max_length > contract["dataset"]["maximum_sequence_tokens"]:
        fail("--max-length must fit inside the training-contract sequence bound")
    if output_dir.exists():
        fail(f"refusing to replace existing output directory: {output_dir}")
    sources = [parse_input(value) for value in args.input]
    present_splits = {split for split, _ in sources}
    for required in contract["dataset"]["required_splits"]:
        if required not in present_splits:
            fail(f"missing required --input split: {required}")
    for _, source in sources:
        if not source.is_file() or source.stat().st_size <= 0:
            fail(f"input must be a non-empty regular file: {source}")

    tokenizer_files: dict[str, str] = {}
    for name in ("tokenizer.json", "tokenizer_config.json", "config.json"):
        path = model_dir / name
        if not path.is_file():
            fail(f"model directory omits {name}")
        tokenizer_files[name] = sha256_file(path)
    if tokenizer_files != contract["target"]["tokenizer_files"]:
        fail("model tokenizer/config files do not match the pinned training contract")

    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        fail(f"the pinned Transformers runtime is required: {exc}")
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    temporary = pathlib.Path(tempfile.mkdtemp(prefix=f".{output_dir.name}.", dir=output_dir.parent))
    handles: dict[str, Any] = {}
    paths: dict[str, pathlib.Path] = {}
    stats = {
        split: {"rows": 0, "tokens": 0, "supervised_tokens": 0, "minimum_tokens": None, "maximum_tokens": 0}
        for split in ALLOWED_SPLITS
    }
    seen_samples: set[str] = set()
    group_splits: dict[str, str] = {}
    sequence_splits: dict[str, str] = {}
    source_receipts: list[dict[str, Any]] = []
    minimum_supervised = contract["dataset"]["minimum_supervised_tokens"]
    try:
        for split in sorted(present_splits):
            path = temporary / f"{split}.jsonl"
            paths[split] = path
            handles[split] = path.open("xb")
        for split, source in sources:
            source_receipts.append({"split": split, "sha256": sha256_file(source), "bytes": source.stat().st_size})
            with source.open("r", encoding="utf-8") as input_handle:
                for line_number, raw_line in enumerate(input_handle, 1):
                    try:
                        row = json.loads(raw_line)
                    except json.JSONDecodeError as exc:
                        fail(f"invalid JSON at {source}:{line_number}: {exc}")
                    if not isinstance(row, dict):
                        fail(f"{source}:{line_number} must contain a JSON object")
                    require_target_metadata(row, source, line_number)
                    sample_id = row.get("sample_id")
                    group_id = row.get("group_id")
                    if not isinstance(sample_id, str) or not sample_id or not isinstance(group_id, str) or not group_id:
                        fail(f"{source}:{line_number} requires non-empty sample_id and group_id")
                    sample_digest = hashlib.sha256(sample_id.encode("utf-8")).hexdigest()
                    group_digest = hashlib.sha256(group_id.encode("utf-8")).hexdigest()
                    if sample_digest in seen_samples:
                        fail(f"duplicate sample_id at {source}:{line_number}")
                    seen_samples.add(sample_digest)
                    previous_group_split = group_splits.setdefault(group_digest, split)
                    if previous_group_split != split:
                        fail(f"group_id crosses {previous_group_split} and {split} at {source}:{line_number}")
                    messages = validate_messages(row.get("messages"), source, line_number)
                    tools = row.get("tools")
                    input_ids, loss_mask = tokenize_with_assistant_mask(tokenizer, messages, tools)
                    if len(input_ids) > max_length:
                        fail(f"{source}:{line_number} tokenized length {len(input_ids)} exceeds {max_length}")
                    if not all(0 <= token < contract["target"]["vocab_size"] for token in input_ids):
                        fail(f"{source}:{line_number} contains an out-of-range token id")
                    supervised = sum(loss_mask[2:])
                    if supervised < minimum_supervised:
                        fail(f"{source}:{line_number} has only {supervised} shifted assistant target tokens")
                    sequence_digest = canonical_digest(input_ids)
                    previous_sequence_split = sequence_splits.setdefault(sequence_digest, split)
                    if previous_sequence_split != split:
                        fail(f"tokenized sequence crosses {previous_sequence_split} and {split} at {source}:{line_number}")
                    output_row = {
                        "schema_version": 1,
                        "schema": DATASET_SCHEMA,
                        "split": split,
                        "sample_digest": sample_digest,
                        "group_digest": group_digest,
                        "source_row_sha256": hashlib.sha256(canonical_bytes(row)).hexdigest(),
                        "token_sequence_sha256": sequence_digest,
                        "input_ids": input_ids,
                        "loss_mask": loss_mask,
                        "token_count": len(input_ids),
                        "supervised_token_count": supervised,
                    }
                    handles[split].write(canonical_line(output_row))
                    split_stats = stats[split]
                    split_stats["rows"] += 1
                    split_stats["tokens"] += len(input_ids)
                    split_stats["supervised_tokens"] += supervised
                    split_stats["minimum_tokens"] = (
                        len(input_ids)
                        if split_stats["minimum_tokens"] is None
                        else min(split_stats["minimum_tokens"], len(input_ids))
                    )
                    split_stats["maximum_tokens"] = max(split_stats["maximum_tokens"], len(input_ids))
        for handle in handles.values():
            handle.flush()
            os.fsync(handle.fileno())
            handle.close()
        handles.clear()
        file_entries = []
        for split in sorted(present_splits):
            split_stats = stats[split]
            if split_stats["rows"] <= 0:
                fail(f"split is empty: {split}")
            path = paths[split]
            file_entries.append(
                {
                    "split": split,
                    "path": str(safe_relative(path.name, "dataset file path")),
                    "sha256": sha256_file(path),
                    "bytes": path.stat().st_size,
                    **split_stats,
                }
            )
        totals = {
            "rows": sum(stats[split]["rows"] for split in present_splits),
            "tokens": sum(stats[split]["tokens"] for split in present_splits),
            "supervised_tokens": sum(stats[split]["supervised_tokens"] for split in present_splits),
        }
        manifest = {
            "schema_version": 1,
            "schema": DATASET_SCHEMA,
            "contract_id": CONTRACT_ID,
            "contract_sha256": sha256_file(contract_path),
            "target": {
                "model_id": MODEL_ID,
                "revision": REVISION,
                "thinking": False,
                "responses_regenerated_by_target": True,
            },
            "tokenizer_files": tokenizer_files,
            "max_length": max_length,
            "sources": sorted(source_receipts, key=lambda entry: (entry["split"], entry["sha256"])),
            "files": file_entries,
            "totals": totals,
        }
        manifest_path = temporary / "APODEX_MTP_DATASET.json"
        manifest_path.write_bytes(json.dumps(manifest, sort_keys=True, indent=2).encode("utf-8") + b"\n")
        with manifest_path.open("rb") as handle:
            os.fsync(handle.fileno())
        validate_dataset_files(manifest_path, manifest, contract, contract_path)
        os.replace(temporary, output_dir)
    except BaseException:
        for handle in handles.values():
            handle.close()
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    print(
        f"prepare-native-mtp-data: rows={totals['rows']} tokens={totals['tokens']} "
        f"supervised={totals['supervised_tokens']} output={output_dir}"
    )


if __name__ == "__main__":
    main()
