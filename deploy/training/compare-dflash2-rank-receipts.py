#!/usr/bin/env python3
"""Require five matching rank-local DFlash2 checkpoint receipts."""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import tempfile
from typing import Any

from dflash2_contract import canonical_json_sha256, load_json, sha256_file
from training_cluster import WORLD_SIZE


RANK_RECEIPT_SCHEMA = "apodex-dflash2-rank-checkpoint-v2"
CLUSTER_RECEIPT_SCHEMA = "apodex-dflash2-cluster-checkpoint-v2"


def fail(message: str) -> None:
    raise SystemExit(f"compare-dflash2-rank-receipts: {message}")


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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", type=pathlib.Path, action="append", required=True)
    parser.add_argument("--output", type=pathlib.Path, required=True)
    args = parser.parse_args()
    if len(args.receipt) != WORLD_SIZE:
        fail(f"exactly {WORLD_SIZE} rank receipts are required")

    rows: list[tuple[pathlib.Path, dict[str, Any]]] = []
    for raw_path in args.receipt:
        path = raw_path.expanduser().resolve()
        value = load_json(path, "DFlash2 rank checkpoint receipt")
        expected_content = value.get("content_sha256")
        content = dict(value)
        content.pop("content_sha256", None)
        if expected_content != canonical_json_sha256(content):
            fail(f"rank receipt content digest drift: {path}")
        if (
            value.get("schema_version") != 2
            or value.get("schema") != RANK_RECEIPT_SCHEMA
            or value.get("status") != "pass_complete_rank_local_copy"
        ):
            fail(f"rank receipt did not pass: {path}")
        rows.append((path, value))

    ranks = [value.get("node", {}).get("rank") for _, value in rows]
    node_ids = [value.get("node", {}).get("node_id") for _, value in rows]
    if sorted(ranks) != list(range(WORLD_SIZE)) or len(set(node_ids)) != WORLD_SIZE:
        fail("rank receipt node inventory mismatch")
    reference = rows[0][1]
    equality_paths = (
        ("mode",),
        ("contract",),
        ("harness_revision",),
        ("runtime_artifact",),
        ("bindings", "collective_receipt_sha256"),
        ("bindings", "dataset_manifest_sha256"),
        ("checkpoint", "name"),
        ("checkpoint", "global_step"),
        ("checkpoint", "epoch"),
        ("checkpoint", "config_sha256"),
        ("checkpoint", "consolidated", "parameter_count"),
        ("checkpoint", "consolidated", "state_key_count"),
        ("checkpoint", "consolidated", "state_schema_sha256"),
        ("checkpoint", "consolidated", "tree_sha256"),
        ("checkpoint", "optimizer_tree_sha256"),
    )

    def nested(value: dict[str, Any], keys: tuple[str, ...]) -> Any:
        current: Any = value
        for key in keys:
            if not isinstance(current, dict) or key not in current:
                fail(f"rank receipt omits {'.'.join(keys)}")
            current = current[key]
        return current

    for keys in equality_paths:
        expected = nested(reference, keys)
        for path, value in rows[1:]:
            if nested(value, keys) != expected:
                fail(f"rank-local checkpoint mismatch for {'.'.join(keys)}: {path}")

    rank_inventory = [
        {
            "rank": value["node"]["rank"],
            "node_id": value["node"]["node_id"],
            "receipt_sha256": sha256_file(path),
            "runtime_receipt_sha256": value["bindings"]["runtime_receipt_sha256"],
            "engine_local_image_id": value["runtime_image_id"],
        }
        for path, value in sorted(rows, key=lambda item: item[1]["node"]["rank"])
    ]
    cluster = {
        "schema_version": 2,
        "schema": CLUSTER_RECEIPT_SCHEMA,
        "status": "pass_five_matching_rank_local_copies",
        "mode": reference["mode"],
        "contract": reference["contract"],
        "harness_revision": reference["harness_revision"],
        "runtime_artifact": reference["runtime_artifact"],
        "world_size": WORLD_SIZE,
        "ranks": rank_inventory,
        "checkpoint": {
            "name": reference["checkpoint"]["name"],
            "global_step": reference["checkpoint"]["global_step"],
            "epoch": reference["checkpoint"]["epoch"],
            "consolidated_tree_sha256": reference["checkpoint"]["consolidated"]["tree_sha256"],
            "optimizer_tree_sha256": reference["checkpoint"]["optimizer_tree_sha256"],
        },
    }
    cluster["content_sha256"] = canonical_json_sha256(cluster)
    atomic_write_json(args.output.expanduser().resolve(), cluster)
    print(json.dumps(cluster, sort_keys=True))


if __name__ == "__main__":
    main()
