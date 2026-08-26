#!/usr/bin/env python3
"""Validate one rank-local DFlash2 checkpoint and emit an immutable receipt."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import re
import tempfile
from typing import Any

from dflash2_contract import (
    canonical_json_sha256,
    load_contract,
    load_json,
    sha256_file,
    validate_dataset_manifest,
    validate_harness_bundle,
    validate_runtime_receipt,
)
from training_cluster import (
    WORLD_SIZE,
    load_topology,
    node_for_rank,
    resolve_harness_revision,
    validate_collective_receipt,
    validate_local_node,
)


SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
RECEIPT_SCHEMA = "apodex-dflash2-rank-checkpoint-v2"


def fail(message: str) -> None:
    raise SystemExit(f"validate-dflash2-checkpoint: {message}")


def atomic_write_json(path: pathlib.Path, value: dict[str, Any]) -> None:
    if path.exists():
        fail(f"refusing to replace existing receipt: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = pathlib.Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def resolve_latest_checkpoint(output_dir: pathlib.Path) -> pathlib.Path:
    checkpoint_root = output_dir / "checkpoints"
    if not checkpoint_root.is_dir():
        fail(f"checkpoint root does not exist: {checkpoint_root}")
    pointer = checkpoint_root / "LATEST"
    text_pointer = checkpoint_root / "LATEST.txt"
    if pointer.is_symlink():
        destination = (checkpoint_root / os.readlink(pointer)).resolve()
    elif text_pointer.is_file():
        destination = (checkpoint_root / text_pointer.read_text(encoding="utf-8").strip()).resolve()
    else:
        fail("checkpoint root omits a published LATEST pointer")
    try:
        destination.relative_to(checkpoint_root.resolve())
    except ValueError:
        fail("LATEST points outside the checkpoint root")
    if not destination.is_dir() or not re.fullmatch(r"epoch_[0-9]+_step_[0-9]+", destination.name):
        fail(f"LATEST does not name a checkpoint directory: {destination}")
    if (destination / ".incomplete").exists():
        fail("LATEST checkpoint is still marked incomplete")
    return destination


def tree_inventory(root: pathlib.Path) -> tuple[list[dict[str, Any]], str]:
    if not root.is_dir():
        fail(f"required checkpoint tree does not exist: {root}")
    entries: list[dict[str, Any]] = []
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            fail(f"checkpoint tree contains a symlink: {path}")
        if not path.is_file():
            continue
        entries.append(
            {
                "path": path.relative_to(root).as_posix(),
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    if not entries:
        fail(f"checkpoint tree is empty: {root}")
    return entries, canonical_json_sha256(entries)


def inspect_consolidated_model(
    consolidated: pathlib.Path, contract: dict[str, Any]
) -> dict[str, Any]:
    import torch
    from safetensors import safe_open
    from transformers.models.qwen3.configuration_qwen3 import Qwen3Config

    from nemo_automodel.components.speculative.dflash.draft_qwen3_dflash2 import (
        Qwen3DFlash2DraftModel,
    )

    config_path = consolidated / "config.json"
    config_data = load_json(config_path, "consolidated DFlash2 config")
    draft_contract = contract["draft"]
    expected_config = {
        "architectures": [draft_contract["architecture"]],
        "model_type": "qwen3",
        "hidden_size": draft_contract["hidden_size"],
        "intermediate_size": draft_contract["intermediate_size"],
        "num_hidden_layers": draft_contract["num_hidden_layers"],
        "num_attention_heads": draft_contract["num_attention_heads"],
        "num_key_value_heads": draft_contract["num_key_value_heads"],
        "head_dim": draft_contract["head_dim"],
        "vocab_size": contract["target"]["vocab_size"],
        "sliding_window": draft_contract["sliding_window"],
        "is_causal": False,
    }
    for key, expected in expected_config.items():
        if config_data.get(key) != expected:
            fail(f"consolidated DFlash2 config drift: {key}")
    dflash_config = config_data.get("dflash_config")
    expected_dflash = {
        "block_size": draft_contract["block_size"],
        "mask_token_id": draft_contract["mask_token_id"],
        "target_layer_ids": draft_contract["target_layer_ids"],
        "conv_kernel_size": draft_contract["conv_kernel_size"],
        "conv_group_size": draft_contract["conv_group_size"],
        "selector_rank": draft_contract["selector_rank"],
        "selector_top_k": draft_contract["selector_top_k"],
    }
    if not isinstance(dflash_config, dict):
        fail("consolidated config omits dflash_config")
    for key, expected in expected_dflash.items():
        if dflash_config.get(key) != expected:
            fail(f"consolidated dflash_config drift: {key}")

    config = Qwen3Config.from_dict(config_data)
    with torch.device("meta"):
        model = Qwen3DFlash2DraftModel(config)
    expected_state = model.state_dict()
    expected_keys = sorted(expected_state)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    state_schema_sha256 = hashlib.sha256("\n".join(expected_keys).encode()).hexdigest()
    if parameter_count != draft_contract["parameter_count"]:
        fail("rebuilt DFlash2 parameter count drift")
    if len(expected_keys) != draft_contract["state_key_count"]:
        fail("rebuilt DFlash2 state key count drift")
    if state_schema_sha256 != draft_contract["state_schema_sha256"]:
        fail("rebuilt DFlash2 state schema drift")

    observed_shapes: dict[str, list[int]] = {}
    shard_paths = sorted(consolidated.glob("*.safetensors"))
    if not shard_paths:
        fail("consolidated model omits safetensors shards")
    for shard_path in shard_paths:
        with safe_open(shard_path, framework="pt", device="cpu") as handle:
            for key in handle.keys():
                if key in observed_shapes:
                    fail(f"duplicate tensor across consolidated shards: {key}")
                observed_shapes[key] = list(handle.get_slice(key).get_shape())
    if sorted(observed_shapes) != expected_keys:
        missing = sorted(set(expected_keys) - set(observed_shapes))[:5]
        extra = sorted(set(observed_shapes) - set(expected_keys))[:5]
        fail(f"consolidated state keys drift: missing={missing} extra={extra}")
    for key, expected_tensor in expected_state.items():
        if observed_shapes[key] != list(expected_tensor.shape):
            fail(f"consolidated tensor shape drift: {key}")

    entries, tree_sha256 = tree_inventory(consolidated)
    return {
        "config_sha256": sha256_file(config_path),
        "parameter_count": parameter_count,
        "state_key_count": len(expected_keys),
        "state_schema_sha256": state_schema_sha256,
        "safetensors_shards": len(shard_paths),
        "files": entries,
        "tree_sha256": tree_sha256,
    }


def load_dflash_metadata(checkpoint: pathlib.Path, contract: dict[str, Any]) -> dict[str, Any]:
    import torch

    path = checkpoint / "dflash_meta.pt"
    if not path.is_file():
        fail("checkpoint omits dflash_meta.pt")
    try:
        metadata = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:
        fail(f"cannot read DFlash2 metadata: {exc}")
    if not isinstance(metadata, dict):
        fail("DFlash2 metadata must be a dictionary")
    if not isinstance(metadata.get("global_step"), int) or metadata["global_step"] <= 0:
        fail("DFlash2 metadata has no completed optimizer step")
    expected = {
        "block_size": contract["draft"]["block_size"],
        "mask_token_id": contract["draft"]["mask_token_id"],
        "target_layer_ids": contract["draft"]["target_layer_ids"],
    }
    for key, value in expected.items():
        if metadata.get(key) != value:
            fail(f"DFlash2 checkpoint metadata drift: {key}")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("smoke", "train"), required=True)
    parser.add_argument("--node-rank", type=int, required=True)
    parser.add_argument("--contract", type=pathlib.Path, required=True)
    parser.add_argument("--topology", type=pathlib.Path, required=True)
    parser.add_argument("--network-profile", required=True)
    parser.add_argument("--harness-revision", required=True)
    parser.add_argument("--runtime-image-id", required=True)
    parser.add_argument("--runtime-receipt", type=pathlib.Path, required=True)
    parser.add_argument("--runtime-artifact", type=pathlib.Path, required=True)
    parser.add_argument("--collective-receipt", type=pathlib.Path, required=True)
    parser.add_argument("--dataset-manifest", type=pathlib.Path, required=True)
    parser.add_argument("--train-data", type=pathlib.Path, required=True)
    parser.add_argument("--validation-data", type=pathlib.Path, required=True)
    parser.add_argument("--output-dir", type=pathlib.Path, required=True)
    parser.add_argument("--receipt", type=pathlib.Path, required=True)
    args = parser.parse_args()

    if args.node_rank not in range(WORLD_SIZE):
        fail("--node-rank must be in [0, 4]")
    contract_path = args.contract.expanduser().resolve()
    contract = load_contract(contract_path)
    topology_path = args.topology.expanduser().resolve()
    topology = load_topology(topology_path)
    node = node_for_rank(topology, args.node_rank)
    actual_revision = resolve_harness_revision(REPO_ROOT)
    if args.harness_revision != actual_revision:
        fail("harness revision drift")
    validate_harness_bundle(REPO_ROOT, actual_revision)
    validate_local_node(topology, args.network_profile, args.node_rank)
    runtime_receipt_path = args.runtime_receipt.expanduser().resolve()
    runtime_artifact_path = args.runtime_artifact.expanduser().resolve()
    runtime_probe = validate_runtime_receipt(
        runtime_receipt_path,
        contract_path,
        SCRIPT_DIR / "apodex_dflash2_recipe.py",
        runtime_artifact_path,
        args.runtime_image_id,
        actual_revision,
        expected_node_id=node["node_id"],
    )
    collective_receipt_path = args.collective_receipt.expanduser().resolve()
    validate_collective_receipt(
        collective_receipt_path,
        topology_path,
        topology,
        args.network_profile,
        actual_revision,
    )
    dataset_manifest_path = args.dataset_manifest.expanduser().resolve()
    train_data = args.train_data.expanduser().resolve()
    validation_data = args.validation_data.expanduser().resolve()
    validate_dataset_manifest(
        dataset_manifest_path,
        contract_path,
        train_data,
        validation_data,
        require_production_size=args.mode == "train",
    )

    output_dir = args.output_dir.expanduser().resolve()
    checkpoint = resolve_latest_checkpoint(output_dir)
    metadata = load_dflash_metadata(checkpoint, contract)
    consolidated = inspect_consolidated_model(checkpoint / "model/consolidated", contract)
    model_dcp_files, model_dcp_sha256 = tree_inventory(checkpoint / "model")
    optimizer_files, optimizer_sha256 = tree_inventory(checkpoint / "optim")
    config_snapshot = checkpoint / "config.yaml"
    if not config_snapshot.is_file():
        fail("checkpoint omits the reviewed config snapshot")

    receipt = {
        "schema_version": 2,
        "schema": RECEIPT_SCHEMA,
        "status": "pass_complete_rank_local_copy",
        "mode": args.mode,
        "node": {"rank": args.node_rank, "node_id": node["node_id"]},
        "contract": {"id": contract["id"], "sha256": sha256_file(contract_path)},
        "harness_revision": actual_revision,
        "runtime_image_id": args.runtime_image_id,
        "runtime_artifact": runtime_probe["runtime_artifact"],
        "bindings": {
            "runtime_receipt_sha256": sha256_file(runtime_receipt_path),
            "collective_receipt_sha256": sha256_file(collective_receipt_path),
            "dataset_manifest_sha256": sha256_file(dataset_manifest_path),
        },
        "checkpoint": {
            "name": checkpoint.name,
            "global_step": metadata["global_step"],
            "epoch": metadata.get("epoch"),
            "config_sha256": sha256_file(config_snapshot),
            "consolidated": consolidated,
            "model_tree_file_count": len(model_dcp_files),
            "model_tree_sha256": model_dcp_sha256,
            "optimizer_tree_file_count": len(optimizer_files),
            "optimizer_tree_sha256": optimizer_sha256,
        },
    }
    receipt["content_sha256"] = canonical_json_sha256(receipt)
    atomic_write_json(args.receipt.expanduser().resolve(), receipt)
    print(json.dumps(receipt, sort_keys=True))


if __name__ == "__main__":
    main()
