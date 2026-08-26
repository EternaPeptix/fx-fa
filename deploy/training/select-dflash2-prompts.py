#!/usr/bin/env python3
"""Select deterministic, deduplicated DFlash2 prompts from pinned Open-PerfectBlend data."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import tempfile
from typing import Any

from dflash2_contract import load_contract, sha256_file, validate_model_metadata
from dflash2_tokenization import load_training_tokenizer, prompt_token_count


def fail(message: str) -> None:
    raise SystemExit(f"select-dflash2-prompts: {message}")


def first_user_prompt(row: dict[str, Any]) -> str | None:
    turns = row.get("conversations")
    if not isinstance(turns, list):
        turns = row.get("messages")
    if not isinstance(turns, list):
        return None
    for turn in turns:
        if not isinstance(turn, dict):
            continue
        role = turn.get("from", turn.get("role"))
        if role not in ("human", "user"):
            continue
        content = turn.get("value", turn.get("content"))
        if isinstance(content, str):
            normalized = content.replace("\x00", "").strip()
            return normalized or None
    return None


def selection_key(seed: int, source_row: int, prompt: str) -> str:
    value = f"{seed}\x00{source_row}\x00{prompt}".encode("utf-8")
    return hashlib.sha256(value).hexdigest()


def iter_source_rows(path: pathlib.Path, scan_rows: int):
    """Yield source rows from the pinned Parquet shard or a JSONL fixture."""
    if path.suffix.lower() == ".parquet":
        try:
            import pyarrow.parquet as parquet
        except ImportError as exc:
            fail(f"reading Parquet requires pyarrow in the qualified runtime: {exc}")
        emitted = 0
        source = parquet.ParquetFile(path)
        for batch in source.iter_batches(batch_size=2048, columns=["conversations", "source"]):
            for row in batch.to_pylist():
                if emitted >= scan_rows:
                    return
                yield emitted, row
                emitted += 1
        return

    with path.open("r", encoding="utf-8") as handle:
        for source_row, raw_line in enumerate(handle):
            if source_row >= scan_rows:
                return
            try:
                row = json.loads(raw_line)
            except json.JSONDecodeError as exc:
                fail(f"invalid JSON at source row {source_row}: {exc}")
            yield source_row, row


def atomic_write_jsonl(path: pathlib.Path, rows: list[dict[str, Any]]) -> None:
    if path.exists():
        fail(f"refusing to replace existing output: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = pathlib.Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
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
    parser.add_argument("--input", type=pathlib.Path, required=True)
    parser.add_argument("--train-output", type=pathlib.Path, required=True)
    parser.add_argument("--validation-output", type=pathlib.Path, required=True)
    parser.add_argument("--train-rows", type=int, default=4096)
    parser.add_argument("--validation-rows", type=int, default=256)
    parser.add_argument("--scan-rows", type=int, default=65536)
    parser.add_argument("--seed", type=int, default=62583)
    parser.add_argument("--maximum-prompt-characters", type=int, default=16000)
    args = parser.parse_args()

    contract = load_contract(args.contract.expanduser().resolve())
    model_dir = args.model_dir.expanduser().resolve()
    validate_model_metadata(model_dir, contract)
    tokenizer, tokenizer_contract = load_training_tokenizer(str(model_dir))
    input_path = args.input.expanduser().resolve()
    if not input_path.is_file():
        fail(f"input does not exist: {input_path}")
    dataset_contract = contract["dataset"]
    expected_source_file = pathlib.PurePosixPath(dataset_contract["prompt_source_file"])
    if input_path.name != expected_source_file.name:
        fail(f"source filename drift: {input_path.name} != {expected_source_file.name}")
    input_sha256 = sha256_file(input_path)
    if input_sha256 != dataset_contract["prompt_source_file_sha256"]:
        fail("source shard digest drift")
    required = args.train_rows + args.validation_rows
    if min(args.train_rows, args.validation_rows, args.scan_rows, args.maximum_prompt_characters) <= 0:
        fail("row counts, scan rows, and maximum prompt characters must be positive")
    if args.scan_rows < required:
        fail("--scan-rows must be at least train rows plus validation rows")

    candidates: list[tuple[str, dict[str, Any]]] = []
    prompt_hashes: set[str] = set()
    scanned_rows = 0
    for source_row, row in iter_source_rows(input_path, args.scan_rows):
        scanned_rows += 1
        if not isinstance(row, dict):
            continue
        prompt = first_user_prompt(row)
        if prompt is None or len(prompt) > args.maximum_prompt_characters:
            continue
        prompt_sha256 = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        if prompt_sha256 in prompt_hashes:
            continue
        prompt_hashes.add(prompt_sha256)
        key = selection_key(args.seed, source_row, prompt)
        candidates.append(
            (
                key,
                {
                    "prompt_id": f"open-perfectblend-{source_row}-{prompt_sha256[:16]}",
                    "prompt": prompt,
                    "prompt_sha256": prompt_sha256,
                    "source": {
                        "dataset": dataset_contract["prompt_source"],
                        "revision": dataset_contract["prompt_source_revision"],
                        "license": dataset_contract["prompt_source_license"],
                        "file": dataset_contract["prompt_source_file"],
                        "file_sha256": input_sha256,
                        "row": source_row,
                        "mixture_source": row.get("source"),
                    },
                    "selection": {"seed": args.seed, "key": key},
                },
            )
        )
    if len(candidates) < required:
        fail(f"only {len(candidates)} eligible unique prompts; need {required}")
    maximum_prompt_tokens = (
        dataset_contract["maximum_sequence_tokens"]
        - dataset_contract["maximum_target_response_tokens"]
        - dataset_contract["response_template_overhead_tokens"]
    )
    selected = []
    rejected_by_token_bound = 0
    tokenized_candidates = 0
    for _, row in sorted(candidates, key=lambda item: item[0]):
        tokenized_candidates += 1
        tokens = prompt_token_count(tokenizer, row["prompt"])
        if tokens > maximum_prompt_tokens:
            rejected_by_token_bound += 1
            continue
        row["tokenization"] = {
            **tokenizer_contract,
            "prompt_tokens": tokens,
            "maximum_prompt_tokens": maximum_prompt_tokens,
        }
        selected.append(row)
        if len(selected) == required:
            break
    if len(selected) < required:
        fail(
            f"only {len(selected)} prompts fit the exact token budget; need {required} "
            f"after tokenizing {tokenized_candidates} candidates"
        )
    validation_rows = selected[: args.validation_rows]
    train_rows = selected[args.validation_rows :]
    atomic_write_jsonl(args.train_output.expanduser().resolve(), train_rows)
    atomic_write_jsonl(args.validation_output.expanduser().resolve(), validation_rows)
    print(
        json.dumps(
            {
                "status": "selected",
                "input": str(input_path),
                "scanned_rows": scanned_rows,
                "eligible_unique_prompts": len(candidates),
                "tokenized_candidates": tokenized_candidates,
                "rejected_by_token_bound": rejected_by_token_bound,
                "maximum_prompt_tokens": maximum_prompt_tokens,
                "tokenizer_contract": tokenizer_contract,
                "train_rows": len(train_rows),
                "validation_rows": len(validation_rows),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
