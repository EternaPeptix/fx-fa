#!/usr/bin/env python3
import hashlib
import importlib.metadata
import json
import pathlib
import platform
import re
import sys


def fail(message: str) -> None:
    raise SystemExit(f"runtime-preflight: {message}")


def digest(path: pathlib.Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def canonical_name(value: str) -> str:
    return re.sub(r"[-_.]+", "-", value).lower()


def parse_lock(path: pathlib.Path) -> dict[str, str]:
    locked: dict[str, str] = {}
    for line_number, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.count("==") != 1:
            fail(f"unsupported package lock entry at line {line_number}: {line!r}")
        name, version = line.split("==", 1)
        normalized = canonical_name(name)
        if not normalized or not version or normalized in locked:
            fail(f"invalid package lock entry at line {line_number}: {line!r}")
        locked[normalized] = version
    return locked


if len(sys.argv) != 3:
    fail("usage: runtime-preflight.py <reference-runtime.json> <model-dir>")

contract_path = pathlib.Path(sys.argv[1]).resolve()
model_dir = pathlib.Path(sys.argv[2]).resolve()
contract = json.loads(contract_path.read_text(encoding="utf-8"))
repo_root = contract_path.parents[2]

expected_python = pathlib.Path(contract["python"]["executable"]).resolve()
if pathlib.Path(sys.executable).resolve() != expected_python:
    fail(f"wrong Python executable: {sys.executable}")
if platform.python_version() != contract["python"]["version"]:
    fail(f"wrong Python version: {platform.python_version()}")
if platform.machine() != contract["host"]["architecture"]:
    fail(f"wrong machine architecture: {platform.machine()}")
if platform.mac_ver()[0] != contract["host"]["macos"]:
    fail(f"wrong macOS version: {platform.mac_ver()[0]}")

lock_path = repo_root / contract["package_lock"]
expected_packages = parse_lock(lock_path)
observed_packages = {
    canonical_name(distribution.metadata["Name"]): distribution.version
    for distribution in importlib.metadata.distributions()
    if distribution.metadata.get("Name")
}
if observed_packages != expected_packages:
    missing = sorted(set(expected_packages) - set(observed_packages))
    extra = sorted(set(observed_packages) - set(expected_packages))
    changed = sorted(
        name
        for name in set(expected_packages) & set(observed_packages)
        if expected_packages[name] != observed_packages[name]
    )
    fail(f"package lock mismatch: missing={missing} extra={extra} changed={changed}")

for distribution, expected in contract["packages"].items():
    observed = importlib.metadata.version(distribution)
    if observed != expected:
        fail(f"{distribution} expected {expected}, observed {observed}")

import mlx.core as mx
import mlx_lm
from mlx_lm.tokenizer_utils import load as load_tokenizer
from mlx_lm.utils import _get_classes

if not mx.metal.is_available():
    fail("Metal is unavailable")
if str(mx.default_device()) != "Device(gpu, 0)":
    fail(f"wrong default MLX device: {mx.default_device()}")
device = mx.device_info()
if device.get("device_name") != contract["host"]["soc"]:
    fail(f"wrong SoC: {device.get('device_name')}")
if device.get("architecture") != contract["host"]["metal_architecture"]:
    fail(f"wrong Metal architecture: {device.get('architecture')}")
if device.get("memory_size", 0) < contract["host"]["minimum_unified_memory_bytes"]:
    fail(f"insufficient unified memory: {device.get('memory_size')}")
if device.get("max_recommended_working_set_size", 0) < contract["host"]["minimum_recommended_working_set_bytes"]:
    fail(f"insufficient recommended working set: {device.get('max_recommended_working_set_size')}")

mlx_lm_root = pathlib.Path(mlx_lm.__file__).resolve().parent
for relative, expected in contract["mlx_lm_source_sha256"].items():
    source_path = mlx_lm_root / relative
    if not source_path.is_file():
        fail(f"missing MLX-LM source: {relative}")
    if digest(source_path) != expected:
        fail(f"MLX-LM source digest mismatch: {relative}")

if not model_dir.is_dir():
    fail(f"model directory does not exist: {model_dir}")
config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
if config.get("model_type") != contract["model"]["mlx_model_type"]:
    fail(f"wrong MLX model type: {config.get('model_type')}")
model_class, model_args_class = _get_classes(config)
if model_class.__module__ != "mlx_lm.models.qwen3_5_moe" or model_class.__name__ != "Model":
    fail(f"wrong MLX model class: {model_class.__module__}.{model_class.__name__}")
model_args = model_args_class.from_dict(config)
text_config = model_args.text_config
if text_config.get("max_position_embeddings") != contract["model"]["native_context_tokens"]:
    fail("wrong native context length")
if text_config.get("num_hidden_layers") != 40:
    fail("wrong hidden layer count")
if text_config.get("num_experts") != 256 or text_config.get("num_experts_per_tok") != 8:
    fail("wrong MoE topology")
if text_config.get("mtp_num_hidden_layers") != 1:
    fail("wrong native MTP layer count")

tokenizer = load_tokenizer(model_dir)
if not tokenizer.has_chat_template:
    fail("tokenizer has no chat template")
if not tokenizer.has_tool_calling or tokenizer.tool_parser is None:
    fail("Qwen3 Coder tool parser was not inferred")
if tokenizer.tool_parser.__module__ != contract["loader_contract"]["tool_parser"]:
    fail(f"wrong tool parser: {tokenizer.tool_parser.__module__}")

print(
    "runtime-preflight: "
    f"python={platform.python_version()} mlx={importlib.metadata.version('mlx')} "
    f"mlx-lm={importlib.metadata.version('mlx-lm')} soc={device['device_name']} "
    f"metal={device['architecture']} model={model_class.__module__}.{model_class.__name__} "
    f"tool_parser={tokenizer.tool_parser.__module__} status=OK"
)
