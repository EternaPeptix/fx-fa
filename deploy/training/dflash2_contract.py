#!/usr/bin/env python3
"""Dependency-free contract validation for the Apodex DFlash2 lane."""

from __future__ import annotations

import hashlib
import json
import pathlib
from typing import Any


CONTRACT_ID = "apodex-dflash2-v1"
DATASET_SCHEMA = "apodex-dflash2-regenerated-v1"
MODEL_ID = "apodex/Apodex-1.1-mini"
MODEL_REVISION = "62583b464707ad58848bc2ab066747d8d5b02533"
MODEL_ARCHITECTURE = "Qwen3_5MoeForConditionalGeneration"
NEMO_AUTOMODEL_REVISION = "6a61cc4186fa75fecc3a59df0c8a268664ae64e0"


def fail(message: str) -> None:
    raise SystemExit(f"dflash2-contract: {message}")


def load_json(path: pathlib.Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        fail(f"cannot read {label} {path}: {exc}")
    if not isinstance(value, dict):
        fail(f"{label} must be a JSON object: {path}")
    return value


def sha256_file(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError as exc:
        fail(f"cannot hash {path}: {exc}")
    return digest.hexdigest()


def validate_contract(contract: dict[str, Any]) -> None:
    if contract.get("schema_version") != 1 or contract.get("id") != CONTRACT_ID:
        fail("wrong DFlash2 contract identity")
    target = contract.get("target")
    if not isinstance(target, dict):
        fail("contract omits target")
    if target.get("model_id") != MODEL_ID or target.get("revision") != MODEL_REVISION:
        fail("target identity drift")
    if target.get("architecture") != MODEL_ARCHITECTURE:
        fail("target architecture drift")
    if target.get("hidden_size") != 2048 or target.get("vocab_size") != 248320:
        fail("target dimensions drift")
    implementation = contract.get("implementation")
    if not isinstance(implementation, dict):
        fail("contract omits implementation")
    if implementation.get("algorithm") != "DFlash2":
        fail("algorithm must be DFlash2")
    if implementation.get("source_revision") != NEMO_AUTOMODEL_REVISION:
        fail("NeMo AutoModel source revision drift")
    if not implementation.get("upstream_qwen_registry_workaround"):
        fail("Qwen registry workaround must remain explicit")
    draft = contract.get("draft")
    if not isinstance(draft, dict):
        fail("contract omits draft")
    expected = {
        "architecture": "Qwen3DFlash2DraftModel",
        "num_hidden_layers": 5,
        "hidden_size": 2048,
        "intermediate_size": 4096,
        "num_attention_heads": 16,
        "num_key_value_heads": 4,
        "head_dim": 128,
        "target_layer_ids": [1, 10, 19, 28, 37],
        "block_size": 8,
        "mask_token_id": 248070,
        "sliding_window": 2048,
        "is_causal": False,
        "conv_kernel_size": 2,
        "conv_group_size": 16,
        "selector_rank": 256,
        "selector_top_k": 16,
    }
    for key, value in expected.items():
        if draft.get(key) != value:
            fail(f"draft field drift: {key}")
    token_ids = target.get("token_ids")
    if not isinstance(token_ids, dict):
        fail("contract omits target token IDs")
    mask_id = draft["mask_token_id"]
    eos_ids = token_ids.get("eos")
    if mask_id in (token_ids.get("pad"), *(eos_ids if isinstance(eos_ids, list) else [])):
        fail("DFlash2 mask token collides with pad or EOS")
    if not token_ids.get("reserved_start") <= mask_id <= token_ids.get("reserved_end"):
        fail("DFlash2 mask token is outside the reserved range")
    dataset = contract.get("dataset")
    if not isinstance(dataset, dict) or dataset.get("schema") != DATASET_SCHEMA:
        fail("dataset contract drift")
    if dataset.get("prompt_source_file") != "data/train-00000-of-00006.parquet":
        fail("prompt source file drift")
    source_digest = dataset.get("prompt_source_file_sha256")
    if not isinstance(source_digest, str) or len(source_digest) != 64:
        fail("prompt source file digest drift")
    if not dataset.get("target_regenerated_responses") or dataset.get("thinking") is not False:
        fail("dataset must use non-thinking target-regenerated responses")
    training = contract.get("training")
    if not isinstance(training, dict) or training.get("world_size") != 5:
        fail("training must use exactly five Spark ranks")
    if training.get("strategy") != "one_frozen_target_replica_per_spark_ddp_drafter_only":
        fail("training strategy drift")


def load_contract(path: pathlib.Path) -> dict[str, Any]:
    contract = load_json(path, "DFlash2 contract")
    validate_contract(contract)
    return contract


def validate_model_metadata(model_dir: pathlib.Path, contract: dict[str, Any]) -> dict[str, Any]:
    if not model_dir.is_dir():
        fail(f"model directory does not exist: {model_dir}")
    target = contract["target"]
    metadata = target.get("metadata_files")
    if not isinstance(metadata, dict) or not metadata:
        fail("contract omits target metadata hashes")
    for name, expected_digest in metadata.items():
        path = model_dir / name
        if not path.is_file():
            fail(f"model directory omits {name}")
        if sha256_file(path) != expected_digest:
            fail(f"target metadata digest mismatch: {name}")
    config = load_json(model_dir / "config.json", "target config")
    if config.get("architectures") != [MODEL_ARCHITECTURE]:
        fail("deployed target architecture mismatch")
    text = config.get("text_config")
    if not isinstance(text, dict):
        fail("target config omits text_config")
    dimension_checks = {
        "hidden_size": 2048,
        "vocab_size": 248320,
        "num_hidden_layers": 40,
        "num_experts": 256,
        "num_experts_per_tok": 8,
        "max_position_embeddings": 262144,
    }
    for key, expected in dimension_checks.items():
        if text.get(key) != expected:
            fail(f"deployed target config drift: text_config.{key}")
    tokenizer = load_json(model_dir / "tokenizer.json", "target tokenizer")
    model_vocab = tokenizer.get("model", {}).get("vocab")
    added_tokens = tokenizer.get("added_tokens")
    if not isinstance(model_vocab, dict) or not isinstance(added_tokens, list):
        fail("tokenizer vocabulary structure drift")
    occupied_ids = set(model_vocab.values())
    for row in added_tokens:
        if not isinstance(row, dict) or not isinstance(row.get("id"), int):
            fail("tokenizer added-token structure drift")
        occupied_ids.add(row["id"])
    mask_id = contract["draft"]["mask_token_id"]
    if mask_id in occupied_ids:
        fail("DFlash2 mask token is assigned by the deployed tokenizer")
    if max(occupied_ids) != target["token_ids"]["highest_assigned"]:
        fail("deployed tokenizer highest assigned ID drift")
    return config


def canonical_json_sha256(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
