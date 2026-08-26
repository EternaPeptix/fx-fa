#!/usr/bin/env python3
"""Import a DFlash2 image archive and require its exact ID and provenance labels."""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import subprocess

from dflash2_contract import NEMO_AUTOMODEL_REVISION, load_contract, sha256_file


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


def validate_image(image: dict, contract: dict, image_id: str, harness_revision: str) -> None:
    if image.get("Id") != image_id:
        fail(f"loaded image ID drift: {image.get('Id')} != {image_id}")
    labels = image.get("Config", {}).get("Labels", {})
    expected = {
        "ai.apodex.nemo-automodel.revision": NEMO_AUTOMODEL_REVISION,
        "ai.apodex.base-image.id": contract["runtime"]["base_image_id"],
        "ai.apodex.harness.revision": harness_revision,
    }
    if not isinstance(labels, dict):
        fail("loaded image omits labels")
    for key, value in expected.items():
        if labels.get(key) != value:
            fail(f"loaded image label drift: {key}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", type=pathlib.Path, required=True)
    parser.add_argument("--harness-revision", required=True)
    parser.add_argument("--image-id", required=True)
    parser.add_argument("--archive", type=pathlib.Path, required=True)
    parser.add_argument("--archive-sha256", required=True)
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9a-f]{40}", args.harness_revision):
        fail("invalid harness revision")
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", args.image_id):
        fail("invalid exact image ID")
    if not re.fullmatch(r"[0-9a-f]{64}", args.archive_sha256):
        fail("invalid archive digest")
    contract = load_contract(args.contract.expanduser().resolve())
    archive = args.archive.expanduser().resolve()
    if not archive.is_file() or sha256_file(archive) != args.archive_sha256:
        fail("runtime archive digest drift")
    tag = contract["runtime"]["image_tag"]
    existing = inspect_image(tag)
    if existing is not None:
        if existing.get("Id") == args.image_id:
            validate_image(existing, contract, args.image_id, args.harness_revision)
            print(json.dumps({"status": "already_present", "image_tag": tag, "image_id": args.image_id}))
            return
        fail(
            f"runtime tag {tag} already names {existing.get('Id')}; archive or remove only that tag before import"
        )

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
    validate_image(image, contract, args.image_id, args.harness_revision)
    print(json.dumps({"status": "imported", "image_tag": tag, "image_id": args.image_id}, sort_keys=True))


if __name__ == "__main__":
    main()
