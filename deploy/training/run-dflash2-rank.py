#!/usr/bin/env python3
"""Run the pinned DFlash2 rank launcher inside the exact qualified image."""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import pwd
import re
import shlex
import subprocess
import sys

from dflash2_contract import (
    NEMO_AUTOMODEL_REVISION,
    load_contract,
    validate_dataset_manifest,
    validate_harness_bundle,
    validate_runtime_artifact,
    validate_runtime_image,
    validate_runtime_receipt,
)
from training_cluster import (
    WORLD_SIZE,
    load_topology,
    node_for_rank,
    resolve_harness_revision,
    validate_collective_receipt,
    validate_local_node,
)


SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
DEFAULT_CONTRACT = REPO_ROOT / "training/apodex-dflash2-v1.json"
DEFAULT_TOPOLOGY = SCRIPT_DIR / "native-mtp-topology-v1.json"


def fail(message: str) -> None:
    raise SystemExit(f"run-dflash2-rank: {message}")


def require_file(path: pathlib.Path, label: str) -> pathlib.Path:
    resolved = path.expanduser().resolve()
    if not resolved.is_file():
        fail(f"{label} must be a regular file: {resolved}")
    return resolved


def require_directory(path: pathlib.Path, label: str) -> pathlib.Path:
    resolved = path.expanduser().resolve()
    if not resolved.is_dir():
        fail(f"{label} must be a directory: {resolved}")
    return resolved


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
        fail(f"cannot inspect runtime image {tag}: {exc}")
    if not isinstance(payload, list) or len(payload) != 1 or not isinstance(payload[0], dict):
        fail(f"unexpected Docker inspection payload for {tag}")
    return payload[0]


def require_clean_checkout(repo_root: pathlib.Path) -> None:
    if not (repo_root / ".git").exists():
        return
    for extra in ([], ["--cached"]):
        completed = subprocess.run(
            ["git", "-C", str(repo_root), "diff", "--quiet", *extra],
            check=False,
        )
        if completed.returncode != 0:
            fail("tracked harness files are dirty; deploy an exact committed revision")


def device_groups() -> list[int]:
    groups: set[int] = set()
    for path in (pathlib.Path("/dev/nvidiactl"), pathlib.Path("/dev/nvidia0"), pathlib.Path("/dev/nvidia-uvm")):
        try:
            groups.add(path.stat().st_gid)
        except FileNotFoundError:
            continue
    return sorted(groups)


def host_username(uid: int) -> str:
    try:
        username = pwd.getpwuid(uid).pw_name
    except KeyError:
        fail(f"cannot resolve host user name for uid {uid}")
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.-]{0,63}\$?", username):
        fail(f"host user name is not safe to propagate: {username!r}")
    return username


def mount(command: list[str], host: pathlib.Path, container: str, read_only: bool) -> None:
    suffix = ":ro" if read_only else ""
    command.extend(["--volume", f"{host}:{container}{suffix}"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("benchmark", "smoke", "train"), required=True)
    parser.add_argument("--node-rank", type=int, required=True)
    parser.add_argument("--network-profile")
    parser.add_argument("--harness-revision", required=True)
    parser.add_argument("--runtime-image-id", required=True)
    parser.add_argument("--runtime-receipt", type=pathlib.Path, required=True)
    parser.add_argument("--runtime-artifact", type=pathlib.Path, required=True)
    parser.add_argument("--collective-receipt", type=pathlib.Path, required=True)
    parser.add_argument("--contract", type=pathlib.Path, default=DEFAULT_CONTRACT)
    parser.add_argument("--topology", type=pathlib.Path, default=DEFAULT_TOPOLOGY)
    parser.add_argument("--model-dir", type=pathlib.Path)
    parser.add_argument("--train-data", type=pathlib.Path)
    parser.add_argument("--validation-data", type=pathlib.Path)
    parser.add_argument("--dataset-manifest", type=pathlib.Path)
    parser.add_argument("--output-dir", type=pathlib.Path)
    parser.add_argument("--checkpoint-receipt", type=pathlib.Path)
    parser.add_argument("--iterations", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--print-command-only", action="store_true")
    args = parser.parse_args()

    contract_path = require_file(args.contract, "--contract")
    contract = load_contract(contract_path)
    topology_path = require_file(args.topology, "--topology")
    topology = load_topology(topology_path)
    if args.node_rank not in range(WORLD_SIZE):
        fail("--node-rank must be in [0, 4]")
    node = node_for_rank(topology, args.node_rank)
    profile_name = args.network_profile or topology["network"]["default_profile"]
    actual_revision = resolve_harness_revision(REPO_ROOT)
    if args.harness_revision != actual_revision or not re.fullmatch(r"[0-9a-f]{40}", actual_revision):
        fail(f"harness revision drift: {args.harness_revision} != {actual_revision}")
    require_clean_checkout(REPO_ROOT)
    validate_harness_bundle(REPO_ROOT, actual_revision)
    runtime_artifact = require_file(args.runtime_artifact, "--runtime-artifact")
    artifact = validate_runtime_artifact(
        runtime_artifact,
        contract_path,
        actual_revision,
    )

    image_tag = contract["runtime"]["image_tag"]
    image = inspect_image(image_tag)
    local_image_id = validate_runtime_image(image, artifact, contract)
    if local_image_id != args.runtime_image_id:
        fail(f"runtime engine-local image ID drift: {local_image_id} != {args.runtime_image_id}")

    adapter_path = SCRIPT_DIR / "apodex_dflash2_recipe.py"
    runtime_receipt = require_file(args.runtime_receipt, "--runtime-receipt")
    validate_runtime_receipt(
        runtime_receipt,
        contract_path,
        adapter_path,
        runtime_artifact,
        args.runtime_image_id,
        actual_revision,
        expected_node_id=node["node_id"],
    )
    collective_receipt = args.collective_receipt.expanduser().resolve()
    if args.mode != "benchmark":
        if args.model_dir is None or args.train_data is None or args.validation_data is None:
            fail("--model-dir, --train-data, and --validation-data are required for training")
        if args.dataset_manifest is None or args.output_dir is None or args.checkpoint_receipt is None:
            fail("--dataset-manifest, --output-dir, and --checkpoint-receipt are required for training")
        model_dir = require_directory(args.model_dir, "--model-dir")
        train_data = require_file(args.train_data, "--train-data")
        validation_data = require_file(args.validation_data, "--validation-data")
        train_errors = require_file(train_data.with_name("train-errors.jsonl"), "train generation errors")
        validation_errors = require_file(
            validation_data.with_name("validation-errors.jsonl"), "validation generation errors"
        )
        dataset_manifest = require_file(args.dataset_manifest, "--dataset-manifest")
        output_dir = require_directory(args.output_dir, "--output-dir")
        checkpoint_receipt = args.checkpoint_receipt.expanduser().resolve()
        if checkpoint_receipt.exists():
            fail(f"refusing to replace existing checkpoint receipt: {checkpoint_receipt}")
        checkpoint_receipt.parent.mkdir(parents=True, exist_ok=True)
        validate_dataset_manifest(
            dataset_manifest,
            contract_path,
            train_data,
            validation_data,
            require_production_size=args.mode == "train",
        )
        validate_collective_receipt(
            require_file(collective_receipt, "--collective-receipt"),
            topology_path,
            topology,
            profile_name,
            actual_revision,
        )
    else:
        model_dir = train_data = validation_data = train_errors = validation_errors = None
        dataset_manifest = output_dir = checkpoint_receipt = None
        collective_receipt.parent.mkdir(parents=True, exist_ok=True)

    if not args.print_command_only:
        if os.environ.get("APODEX_TRAINING_MAINTENANCE") != "1":
            fail("set APODEX_TRAINING_MAINTENANCE=1 only for an approved maintenance window")
        if os.environ.get("APODEX_LIVE_WORKERS_VERIFIED_STOPPED") != "1":
            fail("set APODEX_LIVE_WORKERS_VERIFIED_STOPPED=1 only after verifying all five workers stopped")
        validate_local_node(topology, profile_name, args.node_rank)

    uid = os.getuid()
    gid = os.getgid()
    username = host_username(uid)
    container_receipt_dir = "/training-receipts"
    command = [
        "docker",
        "run",
        "--rm",
        "--name",
        f"apodex-dflash2-{args.mode}-rank-{args.node_rank}",
        "--gpus",
        "all",
        "--network",
        "host",
        "--ipc",
        "host",
        "--uts",
        "host",
        "--user",
        f"{uid}:{gid}",
        "--ulimit",
        "memlock=-1:-1",
        "--security-opt",
        "no-new-privileges",
        "--env",
        "APODEX_TRAINING_MAINTENANCE=1",
        "--env",
        "APODEX_LIVE_WORKERS_VERIFIED_STOPPED=1",
        "--env",
        f"APODEX_NEMO_AUTOMODEL_REVISION={NEMO_AUTOMODEL_REVISION}",
        "--env",
        "APODEX_HARNESS_REVISION_FILE=/workspace/apodex-reference/APODEX_HARNESS_REVISION",
        "--env",
        "PYTHONPATH=/workspace/apodex-reference/deploy/training",
        "--env",
        "HOME=/tmp/apodex-home",
        "--env",
        f"USER={username}",
        "--env",
        f"LOGNAME={username}",
        "--env",
        f"TRITON_CACHE_DIR=/tmp/apodex-triton-rank-{args.node_rank}",
        "--tmpfs",
        "/tmp:rw,exec,nosuid,size=16g",
    ]
    for device_gid in device_groups():
        command.extend(["--group-add", str(device_gid)])
    mount(command, REPO_ROOT, "/workspace/apodex-reference", True)
    mount(command, runtime_receipt, "/runtime-receipt.json", True)
    mount(command, runtime_artifact, "/runtime-artifact.json", True)
    mount(command, collective_receipt.parent, container_receipt_dir, False)
    if args.mode != "benchmark":
        assert model_dir and train_data and validation_data and train_errors and validation_errors
        assert dataset_manifest and output_dir
        mount(command, model_dir, "/models/target", True)
        mount(command, train_data, "/training-data/train.jsonl", True)
        mount(command, validation_data, "/training-data/validation.jsonl", True)
        mount(command, train_errors, "/training-data/train-errors.jsonl", True)
        mount(command, validation_errors, "/training-data/validation-errors.jsonl", True)
        mount(command, dataset_manifest, "/training-data/APODEX_DFLASH2_DATASET.json", True)
        mount(command, output_dir, "/training-output/apodex-dflash2", False)
    command.extend(
        [
            "--entrypoint",
            "/opt/venv/bin/python",
            image_tag,
            "/workspace/apodex-reference/deploy/training/launch-dflash2-rank.py",
            "--mode",
            args.mode,
            "--node-rank",
            str(args.node_rank),
            "--topology",
            "/workspace/apodex-reference/deploy/training/native-mtp-topology-v1.json",
            "--network-profile",
            profile_name,
            "--harness-revision",
            actual_revision,
            "--runtime-image-id",
            args.runtime_image_id,
            "--runtime-receipt",
            "/runtime-receipt.json",
            "--runtime-artifact",
            "/runtime-artifact.json",
            "--contract",
            "/workspace/apodex-reference/training/apodex-dflash2-v1.json",
            "--adapter",
            "/workspace/apodex-reference/deploy/training/apodex_dflash2_recipe.py",
            "--collective-receipt",
            f"{container_receipt_dir}/{collective_receipt.name}",
        ]
    )
    if args.mode != "benchmark":
        command.extend(
            [
                "--config",
                "/workspace/apodex-reference/deploy/training/apodex-dflash2.yaml",
                "--model-dir",
                "/models/target",
                "--train-data",
                "/training-data/train.jsonl",
                "--validation-data",
                "/training-data/validation.jsonl",
                "--dataset-manifest",
                "/training-data/APODEX_DFLASH2_DATASET.json",
                "--output-dir",
                "/training-output/apodex-dflash2",
            ]
        )
    if args.iterations is not None:
        command.extend(["--iterations", str(args.iterations)])
    if args.resume:
        command.append("--resume")
    validation_command = None
    if args.mode != "benchmark":
        assert model_dir and train_data and validation_data and train_errors and validation_errors
        assert dataset_manifest and output_dir and checkpoint_receipt
        validation_command = [
            "docker",
            "run",
            "--rm",
            "--name",
            f"apodex-dflash2-validate-{args.mode}-rank-{args.node_rank}",
            "--gpus",
            "all",
            "--network",
            "host",
            "--ipc",
            "host",
            "--uts",
            "host",
            "--user",
            f"{uid}:{gid}",
            "--security-opt",
            "no-new-privileges",
            "--env",
            f"APODEX_NEMO_AUTOMODEL_REVISION={NEMO_AUTOMODEL_REVISION}",
            "--env",
            "APODEX_HARNESS_REVISION_FILE=/workspace/apodex-reference/APODEX_HARNESS_REVISION",
            "--env",
            "PYTHONPATH=/workspace/apodex-reference/deploy/training",
            "--env",
            "HOME=/tmp/apodex-home",
            "--env",
            f"USER={username}",
            "--env",
            f"LOGNAME={username}",
            "--tmpfs",
            "/tmp:rw,exec,nosuid,size=4g",
        ]
        for device_gid in device_groups():
            validation_command.extend(["--group-add", str(device_gid)])
        mount(validation_command, REPO_ROOT, "/workspace/apodex-reference", True)
        mount(validation_command, runtime_receipt, "/runtime-receipt.json", True)
        mount(validation_command, runtime_artifact, "/runtime-artifact.json", True)
        mount(validation_command, collective_receipt.parent, container_receipt_dir, True)
        mount(validation_command, model_dir, "/models/target", True)
        mount(validation_command, train_data, "/training-data/train.jsonl", True)
        mount(validation_command, validation_data, "/training-data/validation.jsonl", True)
        mount(validation_command, train_errors, "/training-data/train-errors.jsonl", True)
        mount(validation_command, validation_errors, "/training-data/validation-errors.jsonl", True)
        mount(validation_command, dataset_manifest, "/training-data/APODEX_DFLASH2_DATASET.json", True)
        mount(validation_command, output_dir, "/training-output/apodex-dflash2", True)
        mount(validation_command, checkpoint_receipt.parent, "/checkpoint-receipts", False)
        validation_command.extend(
            [
                "--entrypoint",
                "/opt/venv/bin/python",
                image_tag,
                "/workspace/apodex-reference/deploy/training/validate-dflash2-checkpoint.py",
                "--mode",
                args.mode,
                "--node-rank",
                str(args.node_rank),
                "--contract",
                "/workspace/apodex-reference/training/apodex-dflash2-v1.json",
                "--topology",
                "/workspace/apodex-reference/deploy/training/native-mtp-topology-v1.json",
                "--network-profile",
                profile_name,
                "--harness-revision",
                actual_revision,
                "--runtime-image-id",
                args.runtime_image_id,
                "--runtime-receipt",
                "/runtime-receipt.json",
                "--runtime-artifact",
                "/runtime-artifact.json",
                "--collective-receipt",
                f"{container_receipt_dir}/{collective_receipt.name}",
                "--dataset-manifest",
                "/training-data/APODEX_DFLASH2_DATASET.json",
                "--train-data",
                "/training-data/train.jsonl",
                "--validation-data",
                "/training-data/validation.jsonl",
                "--output-dir",
                "/training-output/apodex-dflash2",
                "--receipt",
                f"/checkpoint-receipts/{checkpoint_receipt.name}",
            ]
        )
    if args.print_command_only:
        command.append("--print-command-only")
        print(shlex.join(command))
        if validation_command is not None:
            print(shlex.join(validation_command))
        return
    completed = subprocess.run(command, check=False)
    if completed.returncode != 0:
        raise SystemExit(completed.returncode)
    if validation_command is not None:
        completed = subprocess.run(validation_command, check=False)
        if completed.returncode != 0:
            raise SystemExit(completed.returncode)


if __name__ == "__main__":
    main()
