#!/usr/bin/env python3
import hashlib
import importlib.metadata
import json
import os
import pathlib
import platform
import subprocess
import sys


def fail(message: str) -> None:
    raise SystemExit(f"runtime-preflight: {message}")


def digest(path: pathlib.Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def package_version(distribution: str) -> str:
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        fail(f"missing package: {distribution}")


if len(sys.argv) != 2:
    fail("usage: runtime-preflight.py <reference-runtime.json>")

contract_path = pathlib.Path(sys.argv[1]).resolve()
contract = json.loads(contract_path.read_text(encoding="utf-8"))

if pathlib.Path(sys.executable).resolve() != pathlib.Path(contract["python"]["executable"]).resolve():
    fail(f"wrong Python executable: {sys.executable}")
if not platform.python_version().startswith(contract["python"]["version_prefix"]):
    fail(f"wrong Python version: {platform.python_version()}")

for name, tool in contract["build_tools"].items():
    path = pathlib.Path(tool["path"])
    if not path.is_file() or not os.access(path, os.X_OK):
        fail(f"missing executable build tool: {name}")
    if digest(path) != tool["sha256"]:
        fail(f"build tool digest mismatch: {name}")
    version = subprocess.run(
        [str(path), "--version"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if version != tool["version_output"]:
        fail(f"build tool {name} expected {tool['version_output']}, observed {version}")

import flashinfer
import sglang
import torch
import transformers

observed = {
    "sglang": sglang.__version__,
    "torch": torch.__version__,
    "transformers": transformers.__version__,
    "flashinfer": flashinfer.__version__,
    "safetensors": package_version("safetensors"),
    "cuda": torch.version.cuda,
}

for name, expected in contract["packages"].items():
    if observed.get(name) != expected:
        fail(f"{name} expected {expected}, observed {observed.get(name)}")

if not torch.cuda.is_available():
    fail("CUDA is unavailable")
device_name = torch.cuda.get_device_name(0)
capability = ".".join(str(part) for part in torch.cuda.get_device_capability(0))
if device_name != contract["host"]["gpu"]:
    fail(f"GPU expected {contract['host']['gpu']}, observed {device_name}")
if capability != contract["host"]["compute_capability"]:
    fail(f"compute capability expected {contract['host']['compute_capability']}, observed {capability}")

sglang_root = pathlib.Path(sglang.__file__).resolve().parent
for relative, expected in contract["sglang_source_sha256"].items():
    source_path = sglang_root / relative
    if not source_path.is_file():
        fail(f"missing SGLang source: {relative}")
    observed_digest = digest(source_path)
    if observed_digest != expected:
        fail(f"SGLang source digest mismatch: {relative}")

print(
    "runtime-preflight: "
    f"python={platform.python_version()} sglang={observed['sglang']} "
    f"torch={observed['torch']} cuda={observed['cuda']} gpu={device_name} "
    f"capability={capability} status=OK"
)
