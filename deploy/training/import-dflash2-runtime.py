#!/usr/bin/env python3
"""Import DFlash2 and require portable config/RootFS identity plus provenance."""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import subprocess

from dflash2_contract import (
    load_contract,
    validate_harness_bundle,
    validate_runtime_artifact,
    validate_runtime_image,
)
from training_cluster import resolve_harness_revision


def fail(message: str) -> None:
    raise SystemExit(f"import-dflash2-runtime: {message}")


def inspect_image(tag: str) -> dict | None:
    completed = subprocess.run(
        ["docker", "image", "inspect", tag],
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        return None
    try:
        payload = json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        fail(f"cannot parse Docker inspection output: {exc}")
    if not isinstance(payload, list) or len(payload) != 1 or not isinstance(payload[0], dict):
        fail("unexpected Docker image inspection payload")
    return payload[0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", type=pathlib.Path, required=True)
    parser.add_argument("--harness-revision", required=True)
    parser.add_argument("--artifact-manifest", type=pathlib.Path, required=True)
    parser.add_argument("--archive", type=pathlib.Path, required=True)
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9a-f]{40}", args.harness_revision):
        fail("invalid harness revision")
    repo_root = pathlib.Path(__file__).resolve().parents[2]
    actual_revision = resolve_harness_revision(repo_root)
    if actual_revision != args.harness_revision:
        fail(f"harness revision drift: {actual_revision} != {args.harness_revision}")
    validate_harness_bundle(repo_root, actual_revision)
    contract_path = args.contract.expanduser().resolve()
    contract = load_contract(contract_path)
    archive = args.archive.expanduser().resolve()
    artifact_path = args.artifact_manifest.expanduser().resolve()
    artifact = validate_runtime_artifact(
        artifact_path,
        contract_path,
        actual_revision,
        archive_path=archive,
    )
    tag = contract["runtime"]["image_tag"]
    existing = inspect_image(tag)
    if existing is not None:
        local_id = validate_runtime_image(existing, artifact, contract)
        print(
            json.dumps(
                {
                    "status": "already_present",
                    "image_tag": tag,
                    "engine_local_image_id": local_id,
                    "image_content_sha256": artifact["image"]["content_sha256"],
                },
                sort_keys=True,
            )
        )
        return

    zstd = subprocess.Popen(["zstd", "-d", "-q", "-c", str(archive)], stdout=subprocess.PIPE)
    assert zstd.stdout is not None
    docker = subprocess.run(["docker", "load"], stdin=zstd.stdout, check=False)
    zstd.stdout.close()
    zstd_code = zstd.wait()
    if zstd_code != 0 or docker.returncode != 0:
        fail(f"image import failed: zstd={zstd_code} docker={docker.returncode}")
    image = inspect_image(tag)
    if image is None:
        fail(f"docker load did not create the expected tag: {tag}")
    local_id = validate_runtime_image(image, artifact, contract)
    print(
        json.dumps(
            {
                "status": "imported",
                "image_tag": tag,
                "engine_local_image_id": local_id,
                "image_content_sha256": artifact["image"]["content_sha256"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
