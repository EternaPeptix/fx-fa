#!/usr/bin/env python3
import argparse
import hashlib
import pathlib
import re
import subprocess


LFS_POINTER = re.compile(
    rb"\Aversion https://git-lfs.github.com/spec/v1\n"
    rb"oid sha256:([0-9a-f]{64})\n"
    rb"size ([0-9]+)\n\Z"
)


def fail(message: str) -> None:
    raise SystemExit(f"verify-model-source-manifest: {message}")


def parse_manifest(path: pathlib.Path) -> dict[str, str]:
    entries = {}
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line:
            continue
        parts = line.split("  ", 1)
        if len(parts) != 2 or not re.fullmatch(r"[0-9a-f]{64}", parts[0]):
            fail(f"invalid manifest line {line_number}")
        digest, relative = parts
        if relative in entries:
            fail(f"duplicate manifest path: {relative}")
        entries[relative] = digest
    return entries


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Bind a checksum manifest to ordinary Git blobs and Git LFS pointer OIDs"
    )
    parser.add_argument("pointer_tree", type=pathlib.Path)
    parser.add_argument("manifest", type=pathlib.Path)
    args = parser.parse_args()

    tree = args.pointer_tree.resolve()
    manifest = parse_manifest(args.manifest.resolve())
    result = subprocess.run(
        ["git", "-C", str(tree), "ls-files", "-z"],
        check=True,
        capture_output=True,
    )
    tracked = {entry.decode("utf-8") for entry in result.stdout.split(b"\0") if entry}
    if tracked != set(manifest):
        missing = sorted(tracked - set(manifest))
        extra = sorted(set(manifest) - tracked)
        fail(f"path set mismatch: missing={missing!r} extra={extra!r}")

    lfs_files = 0
    lfs_bytes = 0
    ordinary_files = 0
    for relative in sorted(tracked):
        payload = (tree / relative).read_bytes()
        pointer = LFS_POINTER.fullmatch(payload)
        if pointer:
            observed = pointer.group(1).decode("ascii")
            lfs_files += 1
            lfs_bytes += int(pointer.group(2))
        else:
            observed = hashlib.sha256(payload).hexdigest()
            ordinary_files += 1
        if observed != manifest[relative]:
            fail(f"digest mismatch: {relative}")

    print(
        "verify-model-source-manifest: "
        f"files={len(tracked)} ordinary={ordinary_files} lfs={lfs_files} "
        f"lfs_bytes={lfs_bytes} status=OK"
    )


if __name__ == "__main__":
    main()
