#!/usr/bin/env python3
"""Export the exact DFlash2 Docker image to one checksummed zstd archive."""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import tempfile

from dflash2_contract import NEMO_AUTOMODEL_REVISION, load_contract, sha256_file


def fail(message: str) -> None:
    raise SystemExit(f"export-dflash2-runtime: {message}")


def inspect_image(tag: str) -> dict:
    try:
        completed = subprocess.run(
            ["docker", "image", "inspect", tag],
            check=True,
            capture_output=True,
            text=True,
        )
        payload = json.loads(completed.stdout)
    except (FileNotFoundError, subprocess.CalledProcessError, json.JSONDecodeError) as exc:
        fail(f"cannot inspect {tag}: {exc}")
    if not isinstance(payload, list) or len(payload) != 1 or not isinstance(payload[0], dict):
        fail("unexpected Docker image inspection payload")
    return payload[0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", type=pathlib.Path, required=True)
    parser.add_argument("--harness-revision", required=True)
    parser.add_argument("--output", type=pathlib.Path, required=True)
    parser.add_argument("--compression-level", type=int, default=10)
    args = parser.parse_args()
    if args.compression_level not in range(1, 20):
        fail("--compression-level must be in [1, 19]")
    contract = load_contract(args.contract.expanduser().resolve())
    tag = contract["runtime"]["image_tag"]
    image = inspect_image(tag)
    image_id = image.get("Id")
    labels = image.get("Config", {}).get("Labels", {})
    expected_labels = {
        "ai.apodex.nemo-automodel.revision": NEMO_AUTOMODEL_REVISION,
        "ai.apodex.base-image.id": contract["runtime"]["base_image_id"],
        "ai.apodex.harness.revision": args.harness_revision,
    }
    if not isinstance(image_id, str) or not image_id.startswith("sha256:"):
        fail("Docker image omits an exact ID")
    if not isinstance(labels, dict) or any(labels.get(key) != value for key, value in expected_labels.items()):
        fail("Docker image label drift")

    output = args.output.expanduser().resolve()
    if output.exists():
        fail(f"refusing to replace existing archive: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{output.name}.", dir=output.parent)
    os.close(descriptor)
    temporary = pathlib.Path(temporary_name)
    temporary.unlink()
    try:
        docker = subprocess.Popen(["docker", "save", tag], stdout=subprocess.PIPE)
        assert docker.stdout is not None
        zstd = subprocess.run(
            ["zstd", "-T0", f"-{args.compression_level}", "-q", "-o", str(temporary)],
            stdin=docker.stdout,
            check=False,
        )
        docker.stdout.close()
        docker_code = docker.wait()
        if docker_code != 0 or zstd.returncode != 0:
            fail(f"image export failed: docker={docker_code} zstd={zstd.returncode}")
        os.replace(temporary, output)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    print(
        json.dumps(
            {
                "status": "exported",
                "image_tag": tag,
                "image_id": image_id,
                "harness_revision": args.harness_revision,
                "archive": str(output),
                "archive_bytes": output.stat().st_size,
                "archive_sha256": sha256_file(output),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
