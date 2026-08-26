#!/usr/bin/env python3
"""Export the exact DFlash2 Docker image to one checksummed zstd archive."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import re
import subprocess
import tarfile
import tempfile
from typing import Any

from dflash2_contract import (
    NEMO_AUTOMODEL_REVISION,
    RUNTIME_ARTIFACT_SCHEMA,
    canonical_json_sha256,
    image_content_descriptor,
    load_contract,
    sha256_file,
    validate_harness_bundle,
)
from training_cluster import resolve_harness_revision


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


def atomic_write_json(path: pathlib.Path, value: dict[str, Any]) -> None:
    if path.exists():
        fail(f"refusing to replace existing artifact manifest: {path}")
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


def inspect_docker_archive(path: pathlib.Path, tag: str) -> tuple[dict[str, Any], str]:
    """Read Docker-save metadata without extracting any layer payloads."""
    process = subprocess.Popen(
        ["zstd", "-d", "-q", "-c", str(path)],
        stdout=subprocess.PIPE,
    )
    assert process.stdout is not None
    small_files: dict[str, bytes] = {}
    try:
        with tarfile.open(fileobj=process.stdout, mode="r|") as archive:
            for member in archive:
                if not member.isfile() or member.size > 16 * 1024 * 1024:
                    continue
                if member.name != "manifest.json" and not (
                    member.name.endswith(".json") or member.name.startswith("blobs/sha256/")
                ):
                    continue
                handle = archive.extractfile(member)
                if handle is None:
                    fail(f"cannot read Docker archive metadata member: {member.name}")
                small_files[member.name] = handle.read()
    except BaseException:
        process.stdout.close()
        process.terminate()
        process.wait()
        raise
    process.stdout.close()
    if process.wait() != 0:
        fail("cannot decompress Docker archive metadata")
    try:
        manifest = json.loads(small_files["manifest.json"])
    except (KeyError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        fail(f"cannot read Docker archive manifest: {exc}")
    if not isinstance(manifest, list):
        fail("Docker archive manifest must be a list")
    matches = [
        row
        for row in manifest
        if isinstance(row, dict)
        and isinstance(row.get("RepoTags"), list)
        and tag in row["RepoTags"]
    ]
    if len(matches) != 1 or not isinstance(matches[0].get("Config"), str):
        fail(f"Docker archive does not contain exactly one manifest row for {tag}")
    config_name = matches[0]["Config"]
    try:
        config_payload = small_files[config_name]
        config = json.loads(config_payload)
    except (KeyError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        fail(f"cannot read Docker archive image config {config_name}: {exc}")
    if not isinstance(config, dict):
        fail("Docker archive image config must be an object")
    config_digest = hashlib.sha256(config_payload).hexdigest()
    config_leaf = pathlib.PurePosixPath(config_name).name
    expected_leaf = config_digest if "." not in config_leaf else f"{config_digest}.json"
    if config_leaf != expected_leaf:
        fail("Docker archive image config filename digest drift")
    rootfs = config.get("rootfs")
    if not isinstance(rootfs, dict):
        fail("Docker archive image config omits rootfs")
    descriptor = {
        "architecture": config.get("architecture"),
        "config": config.get("config"),
        "created": config.get("created"),
        "os": config.get("os"),
        "rootfs": {"layers": rootfs.get("diff_ids"), "type": rootfs.get("type")},
    }
    return descriptor, config_digest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", type=pathlib.Path, required=True)
    parser.add_argument("--harness-revision", required=True)
    parser.add_argument("--build-harness-revision", required=True)
    parser.add_argument("--output", type=pathlib.Path, required=True)
    parser.add_argument("--manifest", type=pathlib.Path, required=True)
    parser.add_argument("--reuse-existing-output", action="store_true")
    parser.add_argument("--compression-level", type=int, default=10)
    args = parser.parse_args()
    if args.compression_level not in range(1, 20):
        fail("--compression-level must be in [1, 19]")
    if not re.fullmatch(r"[0-9a-f]{40}", args.harness_revision):
        fail("invalid operational harness revision")
    if not re.fullmatch(r"[0-9a-f]{40}", args.build_harness_revision):
        fail("invalid build harness revision")
    repo_root = pathlib.Path(__file__).resolve().parents[2]
    actual_revision = resolve_harness_revision(repo_root)
    if actual_revision != args.harness_revision:
        fail(f"operational harness revision drift: {actual_revision} != {args.harness_revision}")
    validate_harness_bundle(repo_root, actual_revision)
    contract_path = args.contract.expanduser().resolve()
    contract = load_contract(contract_path)
    tag = contract["runtime"]["image_tag"]
    image = inspect_image(tag)
    image_id = image.get("Id")
    labels = image.get("Config", {}).get("Labels", {})
    expected_labels = {
        "ai.apodex.nemo-automodel.revision": NEMO_AUTOMODEL_REVISION,
        "ai.apodex.base-image.id": contract["runtime"]["base_image_id"],
        "ai.apodex.harness.revision": args.build_harness_revision,
    }
    if not isinstance(image_id, str) or not re.fullmatch(r"sha256:[0-9a-f]{64}", image_id):
        fail("Docker image omits an exact ID")
    if not isinstance(labels, dict) or any(labels.get(key) != value for key, value in expected_labels.items()):
        fail("Docker image label drift")
    image_content = image_content_descriptor(image)

    output = args.output.expanduser().resolve()
    if args.reuse_existing_output:
        if not output.is_file():
            fail(f"--reuse-existing-output requires an existing archive: {output}")
    else:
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
    archive_content, archive_config_sha256 = inspect_docker_archive(output, tag)
    if archive_content != image_content:
        fail("Docker archive canonical image content does not match the source tag")
    archive_sha256 = sha256_file(output)
    artifact = {
        "schema_version": 1,
        "schema": RUNTIME_ARTIFACT_SCHEMA,
        "contract": {"id": contract["id"], "sha256": sha256_file(contract_path)},
        "harness_revision": actual_revision,
        "build_harness_revision": args.build_harness_revision,
        "image": {
            "tag": tag,
            "source_engine_image_id": image_id,
            "archive_config_sha256": archive_config_sha256,
            "content": image_content,
            "content_sha256": canonical_json_sha256(image_content),
        },
        "archive": {
            "file": output.name,
            "bytes": output.stat().st_size,
            "sha256": archive_sha256,
        },
    }
    artifact["content_sha256"] = canonical_json_sha256(artifact)
    manifest = args.manifest.expanduser().resolve()
    atomic_write_json(manifest, artifact)
    print(
        json.dumps(
            {
                "status": "exported",
                "image_tag": tag,
                "source_engine_image_id": image_id,
                "archive_config_sha256": archive_config_sha256,
                "image_content_sha256": artifact["image"]["content_sha256"],
                "harness_revision": actual_revision,
                "build_harness_revision": args.build_harness_revision,
                "archive": str(output),
                "archive_bytes": output.stat().st_size,
                "archive_sha256": archive_sha256,
                "manifest": str(manifest),
                "manifest_sha256": sha256_file(manifest),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
