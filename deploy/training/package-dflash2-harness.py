#!/usr/bin/env python3
"""Package the exact committed DFlash2 runtime files into a deterministic tar."""

from __future__ import annotations

import argparse
import io
import json
import os
import pathlib
import re
import subprocess
import tarfile
import tempfile

from dflash2_contract import (
    HARNESS_BUNDLE_FILES,
    HARNESS_BUNDLE_SCHEMA,
    canonical_json_sha256,
    sha256_file,
)


def fail(message: str) -> None:
    raise SystemExit(f"package-dflash2-harness: {message}")


def git(repo_root: pathlib.Path, *args: str) -> str:
    try:
        completed = subprocess.run(
            ["git", "-C", str(repo_root), *args],
            check=True,
            capture_output=True,
            text=True,
        )
    except (FileNotFoundError, subprocess.CalledProcessError) as exc:
        fail(f"Git command failed: {exc}")
    return completed.stdout.strip()


def add_bytes(archive: tarfile.TarFile, name: str, payload: bytes, mode: int) -> None:
    info = tarfile.TarInfo(name=name)
    info.size = len(payload)
    info.mode = mode
    info.uid = 0
    info.gid = 0
    info.uname = "root"
    info.gname = "root"
    info.mtime = 0
    archive.addfile(info, io.BytesIO(payload))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=pathlib.Path, default=pathlib.Path(__file__).resolve().parents[2])
    parser.add_argument("--output", type=pathlib.Path, required=True)
    args = parser.parse_args()

    repo_root = args.repo_root.expanduser().resolve()
    revision = git(repo_root, "rev-parse", "HEAD")
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        fail("invalid Git revision")
    if git(repo_root, "status", "--porcelain", "--untracked-files=no"):
        fail("tracked harness files are dirty; commit before packaging")
    for relative in HARNESS_BUNDLE_FILES:
        git(repo_root, "ls-files", "--error-unmatch", relative)

    files = {relative: sha256_file(repo_root / relative) for relative in HARNESS_BUNDLE_FILES}
    manifest = {
        "schema_version": 1,
        "schema": HARNESS_BUNDLE_SCHEMA,
        "harness_revision": revision,
        "contract_sha256": files["training/apodex-dflash2-v1.json"],
        "files": files,
    }
    manifest["content_sha256"] = canonical_json_sha256(manifest)
    revision_payload = f"{revision}\n".encode("utf-8")
    manifest_payload = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")

    output = args.output.expanduser().resolve()
    if output.exists():
        fail(f"refusing to replace existing bundle: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{output.name}.", dir=output.parent)
    os.close(descriptor)
    temporary = pathlib.Path(temporary_name)
    try:
        with tarfile.open(temporary, mode="w", format=tarfile.PAX_FORMAT) as archive:
            for relative in HARNESS_BUNDLE_FILES:
                path = repo_root / relative
                mode = 0o755 if os.access(path, os.X_OK) else 0o644
                add_bytes(archive, relative, path.read_bytes(), mode)
            add_bytes(archive, "APODEX_HARNESS_REVISION", revision_payload, 0o644)
            add_bytes(archive, "APODEX_DFLASH2_BUNDLE.json", manifest_payload, 0o644)
        os.replace(temporary, output)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    print(
        json.dumps(
            {
                "status": "packaged",
                "harness_revision": revision,
                "output": str(output),
                "bytes": output.stat().st_size,
                "sha256": sha256_file(output),
                "bundle_content_sha256": manifest["content_sha256"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
