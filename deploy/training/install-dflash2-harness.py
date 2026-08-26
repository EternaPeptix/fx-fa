#!/usr/bin/env python3
"""Install a checksummed DFlash2 harness tar into one immutable directory."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import re
import shutil
import tarfile
import tempfile
import sys


def fail(message: str) -> None:
    raise SystemExit(f"install-dflash2-harness: {message}")


def sha256_file(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=pathlib.Path, required=True)
    parser.add_argument("--archive-sha256", required=True)
    parser.add_argument("--harness-revision", required=True)
    parser.add_argument("--destination", type=pathlib.Path, required=True)
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9a-f]{64}", args.archive_sha256):
        fail("invalid archive digest")
    if not re.fullmatch(r"[0-9a-f]{40}", args.harness_revision):
        fail("invalid harness revision")
    archive = args.archive.expanduser().resolve()
    if not archive.is_file() or sha256_file(archive) != args.archive_sha256:
        fail("harness archive digest drift")
    destination = args.destination.expanduser().resolve()
    if destination.exists():
        fail(f"refusing to replace existing destination: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = pathlib.Path(tempfile.mkdtemp(prefix=f".{destination.name}.", dir=destination.parent))
    try:
        with tarfile.open(archive, mode="r:") as bundle:
            members = bundle.getmembers()
            for member in members:
                pure = pathlib.PurePosixPath(member.name)
                if pure.is_absolute() or ".." in pure.parts or member.issym() or member.islnk():
                    fail(f"unsafe harness archive entry: {member.name}")
                if not member.isfile():
                    fail(f"harness archive contains a non-file entry: {member.name}")
            bundle.extractall(temporary, filter="data")
        sys.path.insert(0, str(temporary / "deploy/training"))
        from dflash2_contract import validate_harness_bundle

        validate_harness_bundle(temporary, args.harness_revision)
        os.replace(temporary, destination)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    print(
        json.dumps(
            {
                "status": "installed",
                "destination": str(destination),
                "harness_revision": args.harness_revision,
                "archive_sha256": args.archive_sha256,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
