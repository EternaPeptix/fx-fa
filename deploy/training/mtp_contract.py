#!/usr/bin/env python3
"""Shared, dependency-free validation helpers for Apodex MTP artifacts."""

from __future__ import annotations

import hashlib
import json
import math
import os
import pathlib
import struct
from typing import Any


MODEL_ID = "apodex/Apodex-1.1-mini"
REVISION = "62583b464707ad58848bc2ab066747d8d5b02533"
CONTRACT_ID = "apodex-native-mtp-v1"
DATASET_SCHEMA = "apodex-mtp-token-cache-v1"
OVERLAY_SCHEMA = "apodex-mtp-overlay-v1"
MTP_PREFIX = "mtp."
MTP_TENSOR_COUNT = 785
CHECKPOINT_MANIFEST_SHA256 = "1eeab961976a0961019b0a3b3f6e667aa2b94f06f92de307f2875c2753b18127"


def fail(message: str) -> None:
    raise SystemExit(f"mtp-contract: {message}")


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def canonical_digest(value: Any) -> str:
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def sha256_file(path: pathlib.Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: pathlib.Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        fail(f"cannot read {label} {path}: {exc}")
    if not isinstance(value, dict):
        fail(f"{label} must be a JSON object: {path}")
    return value


def safe_relative(value: str, label: str) -> pathlib.PurePosixPath:
    if not isinstance(value, str) or not value:
        fail(f"{label} must be a non-empty relative path")
    relative = pathlib.PurePosixPath(value)
    if relative.is_absolute() or ".." in relative.parts or str(relative) != value:
        fail(f"unsafe {label}: {value!r}")
    return relative


def require_regular_file(path: pathlib.Path, label: str) -> None:
    try:
        stat = path.stat(follow_symlinks=True)
    except OSError as exc:
        fail(f"cannot stat {label} {path}: {exc}")
    if not path.is_file() or stat.st_size <= 0:
        fail(f"{label} must be a non-empty regular file: {path}")


def validate_contract(contract: dict[str, Any]) -> None:
    if contract.get("schema_version") != 1 or contract.get("id") != CONTRACT_ID:
        fail("wrong training contract identity")
    target = contract.get("target")
    if not isinstance(target, dict):
        fail("training contract omits target")
    if target.get("model_id") != MODEL_ID or target.get("revision") != REVISION:
        fail("training contract target drift")
    if target.get("checkpoint_manifest_sha256") != CHECKPOINT_MANIFEST_SHA256:
        fail("training contract checkpoint manifest drift")
    tokenizer_files = target.get("tokenizer_files")
    if (
        not isinstance(tokenizer_files, dict)
        or set(tokenizer_files) != {"config.json", "tokenizer.json", "tokenizer_config.json"}
        or not all(
            isinstance(digest, str)
            and len(digest) == 64
            and all(character in "0123456789abcdef" for character in digest)
            for digest in tokenizer_files.values()
        )
    ):
        fail("training contract tokenizer identity drift")
    dataset = contract.get("dataset")
    if (
        not isinstance(dataset, dict)
        or not isinstance(dataset.get("maximum_sequence_tokens"), int)
        or dataset["maximum_sequence_tokens"] < 3
        or dataset["maximum_sequence_tokens"] > target.get("native_context_tokens", 0)
    ):
        fail("training contract dataset length bound is invalid")
    native = contract.get("native_mtp")
    if not isinstance(native, dict):
        fail("training contract omits native_mtp")
    if native.get("trainable_prefixes") != [MTP_PREFIX] or native.get("tensor_count") != MTP_TENSOR_COUNT:
        fail("training contract MTP surface drift")
    related = contract.get("related_tracks", {})
    if related.get("dspark2", {}).get("status") != "blocked_primary_source":
        fail("DSpark 2 must fail closed without a primary source")


def read_safetensors_header(path: pathlib.Path) -> dict[str, dict[str, Any]]:
    require_regular_file(path, "safetensors artifact")
    file_size = path.stat().st_size
    with path.open("rb") as handle:
        prefix = handle.read(8)
        if len(prefix) != 8:
            fail(f"truncated safetensors prefix: {path}")
        (header_length,) = struct.unpack("<Q", prefix)
        if header_length <= 2 or header_length > 64 * 1024 * 1024:
            fail(f"invalid safetensors header length in {path}: {header_length}")
        header_bytes = handle.read(header_length)
    if len(header_bytes) != header_length:
        fail(f"truncated safetensors header: {path}")
    try:
        raw = json.loads(header_bytes)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        fail(f"invalid safetensors header in {path}: {exc}")
    if not isinstance(raw, dict):
        fail(f"safetensors header is not an object: {path}")
    payload_size = file_size - 8 - header_length
    tensors: dict[str, dict[str, Any]] = {}
    intervals: list[tuple[int, int, str]] = []
    for name, entry in raw.items():
        if name == "__metadata__":
            continue
        if not isinstance(name, str) or not name or not isinstance(entry, dict):
            fail(f"invalid safetensors tensor entry in {path}")
        dtype = entry.get("dtype")
        shape = entry.get("shape")
        offsets = entry.get("data_offsets")
        if not isinstance(dtype, str) or not dtype:
            fail(f"invalid dtype for {name} in {path}")
        if not isinstance(shape, list) or not all(isinstance(dim, int) and dim >= 0 for dim in shape):
            fail(f"invalid shape for {name} in {path}")
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or not all(isinstance(offset, int) for offset in offsets)
            or offsets[0] < 0
            or offsets[1] <= offsets[0]
            or offsets[1] > payload_size
        ):
            fail(f"invalid data offsets for {name} in {path}")
        tensors[name] = {"dtype": dtype, "shape": shape}
        intervals.append((offsets[0], offsets[1], name))
    intervals.sort()
    if not intervals or intervals[0][0] != 0 or intervals[-1][1] != payload_size:
        fail(f"safetensors payload is not covered exactly by tensor entries: {path}")
    for previous, current in zip(intervals, intervals[1:]):
        if previous[1] != current[0]:
            fail(f"non-contiguous safetensors payloads: {previous[2]} and {current[2]} in {path}")
    if not tensors:
        fail(f"safetensors artifact has no tensors: {path}")
    return tensors


def base_mtp_schema(model_dir: pathlib.Path) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    index_path = model_dir / "model.safetensors.index.json"
    index = load_json(index_path, "base checkpoint index")
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict) or len(weight_map) != 1811:
        fail("base checkpoint index must contain exactly 1811 tensors")
    mtp_map = {name: shard for name, shard in weight_map.items() if isinstance(name, str) and name.startswith(MTP_PREFIX)}
    if len(mtp_map) != MTP_TENSOR_COUNT:
        fail(f"base checkpoint must contain exactly {MTP_TENSOR_COUNT} MTP tensors")
    if not all(isinstance(shard, str) for shard in mtp_map.values()):
        fail("base checkpoint contains an invalid MTP shard path")
    headers: dict[str, dict[str, dict[str, Any]]] = {}
    for shard_name in sorted(set(mtp_map.values())):
        safe_relative(shard_name, "base shard path")
        headers[shard_name] = read_safetensors_header(model_dir / shard_name)
    schema: dict[str, dict[str, Any]] = {}
    for name, shard_name in mtp_map.items():
        entry = headers[shard_name].get(name)
        if entry is None:
            fail(f"base checkpoint index points to a missing tensor: {name}")
        schema[name] = entry
    return schema, mtp_map


def validate_dataset_manifest(manifest: dict[str, Any], contract: dict[str, Any]) -> None:
    expected_keys = {
        "schema_version",
        "schema",
        "contract_id",
        "contract_sha256",
        "target",
        "tokenizer_files",
        "max_length",
        "sources",
        "files",
        "totals",
    }
    if set(manifest) != expected_keys:
        fail("dataset manifest field set mismatch")
    if manifest.get("schema_version") != 1 or manifest.get("schema") != DATASET_SCHEMA:
        fail("wrong dataset manifest schema")
    if manifest.get("contract_id") != contract.get("id"):
        fail("dataset manifest contract mismatch")
    target = manifest.get("target")
    if target != {
        "model_id": MODEL_ID,
        "revision": REVISION,
        "thinking": False,
        "responses_regenerated_by_target": True,
    }:
        fail("dataset target identity mismatch")
    if manifest.get("tokenizer_files") != contract["target"]["tokenizer_files"]:
        fail("dataset tokenizer identity mismatch")
    max_length = manifest.get("max_length")
    if (
        not isinstance(max_length, int)
        or isinstance(max_length, bool)
        or max_length < 3
        or max_length > contract["dataset"]["maximum_sequence_tokens"]
    ):
        fail("dataset max_length exceeds the training contract")
    sources = manifest.get("sources")
    if not isinstance(sources, list) or not sources:
        fail("dataset manifest has no source identities")
    source_identities: set[tuple[str, str]] = set()
    source_splits: set[str] = set()
    for source in sources:
        if not isinstance(source, dict) or set(source) != {"split", "sha256", "bytes"}:
            fail("dataset source identity field set mismatch")
        split = source.get("split")
        digest = source.get("sha256")
        size = source.get("bytes")
        if split not in {"train", "validation", "test"}:
            fail(f"invalid dataset source split: {split!r}")
        if (
            not isinstance(digest, str)
            or len(digest) != 64
            or any(character not in "0123456789abcdef" for character in digest)
        ):
            fail("invalid dataset source digest")
        if not isinstance(size, int) or isinstance(size, bool) or size <= 0:
            fail("invalid dataset source size")
        identity = (split, digest)
        if identity in source_identities:
            fail("duplicate dataset source identity")
        source_identities.add(identity)
        source_splits.add(split)
    files = manifest.get("files")
    if not isinstance(files, list) or not files:
        fail("dataset manifest has no files")
    splits = {entry.get("split") for entry in files if isinstance(entry, dict)}
    for required in contract["dataset"]["required_splits"]:
        if required not in splits or required not in source_splits:
            fail(f"dataset omits required split: {required}")


def validate_dataset_files(
    manifest_path: pathlib.Path,
    manifest: dict[str, Any],
    contract: dict[str, Any],
    contract_path: pathlib.Path | None = None,
) -> dict[str, int]:
    validate_dataset_manifest(manifest, contract)
    if contract_path is not None and manifest.get("contract_sha256") != sha256_file(contract_path):
        fail("dataset manifest training-contract digest mismatch")
    root = manifest_path.resolve().parent
    vocab_size = contract["target"]["vocab_size"]
    minimum_supervised = contract["dataset"]["minimum_supervised_tokens"]
    seen_samples: set[str] = set()
    group_splits: dict[str, str] = {}
    sequence_splits: dict[str, str] = {}
    total_rows = 0
    total_tokens = 0
    total_supervised = 0
    split_rows: dict[str, int] = {}
    seen_paths: set[str] = set()
    seen_file_splits: set[str] = set()
    row_keys = {
        "schema_version",
        "schema",
        "split",
        "sample_digest",
        "group_digest",
        "source_row_sha256",
        "token_sequence_sha256",
        "input_ids",
        "loss_mask",
        "token_count",
        "supervised_token_count",
    }
    for file_entry in manifest["files"]:
        expected_file_keys = {
            "split",
            "path",
            "sha256",
            "bytes",
            "rows",
            "tokens",
            "supervised_tokens",
            "minimum_tokens",
            "maximum_tokens",
        }
        if not isinstance(file_entry, dict) or set(file_entry) != expected_file_keys:
            fail("dataset file entry field set mismatch")
        split = file_entry.get("split")
        if split not in {"train", "validation", "test"}:
            fail(f"invalid dataset split: {split!r}")
        relative = safe_relative(file_entry.get("path"), "dataset file path")
        if str(relative) in seen_paths or split in seen_file_splits:
            fail("dataset manifest has duplicate file path or split")
        seen_paths.add(str(relative))
        seen_file_splits.add(split)
        path = root / relative
        require_regular_file(path, "dataset file")
        expected_digest = file_entry.get("sha256")
        if not isinstance(expected_digest, str) or len(expected_digest) != 64 or sha256_file(path) != expected_digest:
            fail(f"dataset file digest mismatch: {relative}")
        expected_rows = file_entry.get("rows")
        rows = 0
        file_tokens = 0
        file_supervised = 0
        minimum_tokens: int | None = None
        maximum_tokens = 0
        with path.open("r", encoding="utf-8") as handle:
            for line_number, raw_line in enumerate(handle, 1):
                try:
                    row = json.loads(raw_line)
                except json.JSONDecodeError as exc:
                    fail(f"invalid JSON in {relative}:{line_number}: {exc}")
                if not isinstance(row, dict) or row.get("schema_version") != 1 or row.get("schema") != DATASET_SCHEMA:
                    fail(f"wrong row schema in {relative}:{line_number}")
                if set(row) != row_keys:
                    fail(f"dataset row field set mismatch in {relative}:{line_number}")
                if row.get("split") != split:
                    fail(f"row split mismatch in {relative}:{line_number}")
                sample_digest = row.get("sample_digest")
                group_digest = row.get("group_digest")
                sequence_digest = row.get("token_sequence_sha256")
                source_row_digest = row.get("source_row_sha256")
                for label, digest in (
                    ("sample", sample_digest),
                    ("group", group_digest),
                    ("source row", source_row_digest),
                    ("token sequence", sequence_digest),
                ):
                    if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
                        fail(f"invalid {label} digest in {relative}:{line_number}")
                if sample_digest in seen_samples:
                    fail(f"duplicate sample digest in {relative}:{line_number}")
                seen_samples.add(sample_digest)
                previous_group_split = group_splits.setdefault(group_digest, split)
                if previous_group_split != split:
                    fail(f"group leakage between {previous_group_split} and {split}")
                previous_sequence_split = sequence_splits.setdefault(sequence_digest, split)
                if previous_sequence_split != split:
                    fail(f"token-sequence leakage between {previous_sequence_split} and {split}")
                input_ids = row.get("input_ids")
                loss_mask = row.get("loss_mask")
                if not isinstance(input_ids, list) or len(input_ids) < 3:
                    fail(f"invalid input_ids in {relative}:{line_number}")
                if len(input_ids) > manifest["max_length"]:
                    fail(f"row exceeds manifest max_length in {relative}:{line_number}")
                if not all(isinstance(token, int) and 0 <= token < vocab_size for token in input_ids):
                    fail(f"out-of-range token id in {relative}:{line_number}")
                if not isinstance(loss_mask, list) or len(loss_mask) != len(input_ids) or not all(value in (0, 1) for value in loss_mask):
                    fail(f"invalid loss mask in {relative}:{line_number}")
                supervised = sum(loss_mask[2:])
                if supervised < minimum_supervised:
                    fail(f"insufficient shifted supervision in {relative}:{line_number}")
                if row.get("token_count") != len(input_ids) or row.get("supervised_token_count") != supervised:
                    fail(f"row count metadata mismatch in {relative}:{line_number}")
                if canonical_digest(input_ids) != sequence_digest:
                    fail(f"token sequence digest mismatch in {relative}:{line_number}")
                rows += 1
                file_tokens += len(input_ids)
                file_supervised += supervised
                minimum_tokens = len(input_ids) if minimum_tokens is None else min(minimum_tokens, len(input_ids))
                maximum_tokens = max(maximum_tokens, len(input_ids))
                total_tokens += len(input_ids)
                total_supervised += supervised
        if rows != expected_rows or rows <= 0:
            fail(f"dataset row count mismatch for {relative}: expected {expected_rows}, observed {rows}")
        expected_file_metadata = {
            "bytes": path.stat().st_size,
            "tokens": file_tokens,
            "supervised_tokens": file_supervised,
            "minimum_tokens": minimum_tokens,
            "maximum_tokens": maximum_tokens,
        }
        for field, expected_value in expected_file_metadata.items():
            if file_entry.get(field) != expected_value:
                fail(f"dataset file metadata mismatch for {relative}: {field}")
        split_rows[split] = split_rows.get(split, 0) + rows
        total_rows += rows
    for required in contract["dataset"]["required_splits"]:
        if split_rows.get(required, 0) <= 0:
            fail(f"dataset split is empty: {required}")
    totals = manifest.get("totals")
    expected_totals = {
        "rows": total_rows,
        "tokens": total_tokens,
        "supervised_tokens": total_supervised,
    }
    if totals != expected_totals:
        fail(f"dataset totals mismatch: expected {expected_totals}, observed {totals}")
    return expected_totals


def validate_overlay(
    contract_path: pathlib.Path,
    contract: dict[str, Any],
    model_dir: pathlib.Path,
    candidate_dir: pathlib.Path,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]], dict[str, str], dict[str, str]]:
    validate_contract(contract)
    manifest_path = candidate_dir / "APODEX_MTP_OVERLAY.json"
    manifest = load_json(manifest_path, "MTP overlay manifest")
    if manifest.get("schema_version") != 1 or manifest.get("schema") != OVERLAY_SCHEMA:
        fail("wrong MTP overlay manifest schema")
    if manifest.get("contract_id") != CONTRACT_ID or manifest.get("contract_sha256") != sha256_file(contract_path):
        fail("MTP overlay training contract mismatch")
    target = manifest.get("target")
    if not isinstance(target, dict) or target.get("model_id") != MODEL_ID or target.get("revision") != REVISION:
        fail("MTP overlay target mismatch")
    if manifest.get("trainable_prefixes") != [MTP_PREFIX] or manifest.get("tensor_count") != MTP_TENSOR_COUNT:
        fail("MTP overlay trainable surface mismatch")
    training = manifest.get("training")
    if not isinstance(training, dict):
        fail("MTP overlay omits training provenance")
    if training.get("mode") != "production_five_spark":
        fail("MTP overlay is not a production five-Spark candidate")
    for field in ("dataset_manifest_sha256", "trainer_sha256"):
        digest = training.get(field)
        if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            fail(f"MTP overlay has invalid training.{field}")
    if not isinstance(training.get("optimizer_steps"), int) or training["optimizer_steps"] <= 0:
        fail("MTP overlay must record at least one optimizer step")
    if (
        not isinstance(training.get("epochs_completed"), int)
        or isinstance(training["epochs_completed"], bool)
        or training["epochs_completed"] < 0
    ):
        fail("MTP overlay has invalid completed epoch count")
    if not isinstance(training.get("seed"), int) or isinstance(training["seed"], bool):
        fail("MTP overlay has invalid training seed")
    learning_rate = training.get("learning_rate")
    if (
        not isinstance(learning_rate, (int, float))
        or isinstance(learning_rate, bool)
        or not math.isfinite(learning_rate)
        or learning_rate <= 0
    ):
        fail("MTP overlay has invalid learning rate")
    if training.get("world_size") != 5:
        fail("MTP overlay was not trained across exactly five Sparks")
    gradient_accumulation = training.get("gradient_accumulation")
    if (
        not isinstance(gradient_accumulation, int)
        or isinstance(gradient_accumulation, bool)
        or gradient_accumulation <= 0
    ):
        fail("MTP overlay has invalid gradient accumulation")
    harness_revision = training.get("harness_revision")
    if (
        not isinstance(harness_revision, str)
        or len(harness_revision) != 40
        or any(c not in "0123456789abcdef" for c in harness_revision)
    ):
        fail("MTP overlay has invalid training.harness_revision")
    metrics = training.get("metrics")
    if not isinstance(metrics, dict):
        fail("MTP overlay omits training metrics identity")
    metrics_relative = safe_relative(metrics.get("path"), "training metrics path")
    metrics_path = candidate_dir / metrics_relative
    require_regular_file(metrics_path, "training metrics")
    if metrics.get("sha256") != sha256_file(metrics_path) or metrics.get("bytes") != metrics_path.stat().st_size:
        fail("MTP overlay training metrics identity mismatch")
    metric_rows = []
    with metrics_path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, 1):
            try:
                metric = json.loads(raw_line)
            except json.JSONDecodeError as exc:
                fail(f"invalid training metric line {line_number}: {exc}")
            if not isinstance(metric, dict) or metric.get("schema_version") != 1:
                fail(f"invalid training metric schema at line {line_number}")
            if metric.get("optimizer_step") != line_number:
                fail(f"non-contiguous training metric step at line {line_number}")
            if (
                not isinstance(metric.get("micro_steps"), int)
                or isinstance(metric["micro_steps"], bool)
                or metric["micro_steps"] <= 0
                or not isinstance(metric.get("epoch"), int)
                or isinstance(metric["epoch"], bool)
                or metric["epoch"] < 0
                or metric.get("world_size") != 5
                or not isinstance(metric.get("gradient_accumulation"), int)
                or isinstance(metric["gradient_accumulation"], bool)
                or metric["gradient_accumulation"] <= 0
                or metric["gradient_accumulation"] > gradient_accumulation
            ):
                fail(f"invalid training metric counters at line {line_number}")
            for field, allow_zero in (
                ("loss", False),
                ("grad_norm", True),
                ("elapsed_seconds", False),
            ):
                value = metric.get(field)
                if (
                    not isinstance(value, (int, float))
                    or isinstance(value, bool)
                    or not math.isfinite(value)
                    or (value < 0 if allow_zero else value <= 0)
                ):
                    fail(f"invalid training metric {field} at line {line_number}")
            metric_rows.append(metric)
    if len(metric_rows) != training["optimizer_steps"]:
        fail("training metric count differs from optimizer_steps")
    for previous, current in zip(metric_rows, metric_rows[1:]):
        if current["micro_steps"] <= previous["micro_steps"]:
            fail("training micro-step count is not strictly increasing")
        if current["elapsed_seconds"] < previous["elapsed_seconds"]:
            fail("training elapsed time regressed")
    collective = training.get("collective")
    if not isinstance(collective, dict):
        fail("MTP overlay omits collective receipt identity")
    collective_relative = safe_relative(collective.get("path"), "collective receipt path")
    collective_path = candidate_dir / collective_relative
    require_regular_file(collective_path, "collective receipt")
    if (
        collective.get("sha256") != sha256_file(collective_path)
        or collective.get("bytes") != collective_path.stat().st_size
    ):
        fail("MTP overlay collective receipt identity mismatch")
    collective_receipt = load_json(collective_path, "collective benchmark receipt")
    if (
        collective_receipt.get("schema_version") != 1
        or collective_receipt.get("schema") != "apodex-native-mtp-collective-v1"
        or collective_receipt.get("status") != "pass_functional_measured"
        or collective_receipt.get("target") != {"model_id": MODEL_ID, "revision": REVISION}
        or collective_receipt.get("harness_revision") != harness_revision
        or collective_receipt.get("world_size") != 5
        or collective_receipt.get("topology_sha256") != collective.get("topology_sha256")
        or collective_receipt.get("network_profile") != collective.get("network_profile")
    ):
        fail("MTP overlay collective receipt content mismatch")
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, list) or not artifacts:
        fail("MTP overlay has no artifacts")
    candidate_schema: dict[str, dict[str, Any]] = {}
    tensor_artifacts: dict[str, str] = {}
    artifact_digests: dict[str, str] = {}
    for artifact in artifacts:
        if not isinstance(artifact, dict):
            fail("MTP overlay artifact entry must be an object")
        relative = safe_relative(artifact.get("path"), "MTP overlay artifact path")
        if str(relative) in artifact_digests:
            fail(f"duplicate MTP overlay artifact path: {relative}")
        path = candidate_dir / relative
        require_regular_file(path, "MTP overlay artifact")
        digest = sha256_file(path)
        if artifact.get("sha256") != digest or artifact.get("bytes") != path.stat().st_size:
            fail(f"MTP overlay artifact identity mismatch: {relative}")
        artifact_digests[str(relative)] = digest
        header = read_safetensors_header(path)
        for name, entry in header.items():
            if not name.startswith(MTP_PREFIX):
                fail(f"candidate artifact contains a frozen tensor: {name}")
            if name in candidate_schema:
                fail(f"candidate tensor appears in multiple artifacts: {name}")
            candidate_schema[name] = entry
            tensor_artifacts[name] = str(relative)
    base_schema, _ = base_mtp_schema(model_dir)
    if set(candidate_schema) != set(base_schema):
        missing = sorted(set(base_schema) - set(candidate_schema))
        extra = sorted(set(candidate_schema) - set(base_schema))
        fail(f"candidate MTP tensor set mismatch: missing={missing[:3]} extra={extra[:3]}")
    for name, base_entry in base_schema.items():
        if candidate_schema[name] != base_entry:
            fail(f"candidate dtype/shape drift for {name}: {candidate_schema[name]} != {base_entry}")
    if manifest.get("tensor_schema_sha256") != canonical_digest(candidate_schema):
        fail("candidate tensor-schema digest mismatch")
    expected_files = {
        "APODEX_MTP_OVERLAY.json",
        str(metrics_relative),
        str(collective_relative),
        *artifact_digests,
    }
    observed_files = {
        str(path.relative_to(candidate_dir))
        for path in candidate_dir.rglob("*")
        if path.is_file() or path.is_symlink()
    }
    if observed_files != expected_files:
        fail(
            "MTP overlay file set mismatch: "
            f"extra={sorted(observed_files - expected_files)[:3]} "
            f"missing={sorted(expected_files - observed_files)[:3]}"
        )
    return manifest, candidate_schema, tensor_artifacts, artifact_digests


def atomic_write_json(path: pathlib.Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, sort_keys=True, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
