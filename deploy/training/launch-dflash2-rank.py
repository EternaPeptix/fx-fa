#!/usr/bin/env python3
"""Launch one fail-closed five-Spark DFlash2 benchmark or training rank."""

from __future__ import annotations

import argparse
import os
import pathlib
import re
import shlex
import subprocess
import sys
from collections.abc import Mapping

from dflash2_contract import (
    NEMO_AUTOMODEL_REVISION,
    load_contract,
    validate_dataset_manifest,
    validate_harness_bundle,
    validate_runtime_receipt,
)
from training_cluster import (
    NETWORK_KEYS,
    WORLD_SIZE,
    load_topology,
    node_for_rank,
    resolve_harness_revision,
    sanitized_environment,
    validate_collective_receipt,
    validate_local_node,
)


SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
DEFAULT_CONTRACT = REPO_ROOT / "training/apodex-dflash2-v1.json"
DEFAULT_CONFIG = SCRIPT_DIR / "apodex-dflash2.yaml"
DEFAULT_ADAPTER = SCRIPT_DIR / "apodex_dflash2_recipe.py"
DEFAULT_TOPOLOGY = SCRIPT_DIR / "native-mtp-topology-v1.json"


def fail(message: str) -> None:
    raise SystemExit(f"launch-dflash2-rank: {message}")


def require_file(value: pathlib.Path | None, label: str) -> pathlib.Path:
    if value is None:
        fail(f"{label} is required")
    path = value.expanduser().resolve()
    if not path.is_file():
        fail(f"{label} must be a regular file: {path}")
    return path


def require_directory(value: pathlib.Path | None, label: str) -> pathlib.Path:
    if value is None:
        fail(f"{label} is required")
    path = value.expanduser().resolve()
    if not path.is_dir():
        fail(f"{label} must be a directory: {path}")
    return path


def require_idle_gpu() -> None:
    try:
        completed = subprocess.run(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,process_name",
                "--format=csv,noheader",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
    except (FileNotFoundError, subprocess.CalledProcessError) as exc:
        fail(f"cannot verify idle GPU: {exc}")
    active = [line.strip() for line in completed.stdout.splitlines() if line.strip()]
    if active:
        fail(f"GPU still has compute processes; refusing maintenance launch: {active[:3]}")


def torchrun_prefix(topology: dict, node_rank: int, python: pathlib.Path) -> list[str]:
    rendezvous = topology["rendezvous"]
    return [
        str(python),
        "-m",
        "torch.distributed.run",
        f"--nnodes={WORLD_SIZE}",
        "--nproc-per-node=1",
        f"--node-rank={node_rank}",
        f"--master-addr={rendezvous['master_address']}",
        f"--master-port={rendezvous['master_port']}",
        "--max-restarts=0",
        "--monitor-interval=5",
    ]


def validate_output_directory(path: pathlib.Path, resume: bool) -> None:
    entries = list(path.iterdir())
    if resume:
        checkpoint_dir = path / "checkpoints"
        if not checkpoint_dir.is_dir():
            fail("--resume requires an existing checkpoints directory")
        return
    if entries:
        fail(f"refusing a fresh run in non-empty output directory: {path}")


def append_override(command: list[str], name: str, value: object) -> None:
    if isinstance(value, bool):
        rendered = "true" if value else "false"
    else:
        rendered = str(value)
    command.extend([f"--{name}", rendered])


def require_user_environment(source: Mapping[str, str]) -> str:
    username = source.get("USER", "")
    logname = source.get("LOGNAME", "")
    if username != logname or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.-]{0,63}\$?", username):
        fail("USER and LOGNAME must contain the same valid host user name")
    return username


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("benchmark", "smoke", "train"), required=True)
    parser.add_argument("--node-rank", type=int, required=True)
    parser.add_argument("--topology", type=pathlib.Path, default=DEFAULT_TOPOLOGY)
    parser.add_argument("--network-profile")
    parser.add_argument("--harness-revision", required=True)
    parser.add_argument("--runtime-image-id", required=True)
    parser.add_argument("--runtime-receipt", type=pathlib.Path, required=True)
    parser.add_argument("--runtime-artifact", type=pathlib.Path, required=True)
    parser.add_argument("--contract", type=pathlib.Path, default=DEFAULT_CONTRACT)
    parser.add_argument("--config", type=pathlib.Path, default=DEFAULT_CONFIG)
    parser.add_argument("--adapter", type=pathlib.Path, default=DEFAULT_ADAPTER)
    parser.add_argument("--collective-receipt", type=pathlib.Path, required=True)
    parser.add_argument("--model-dir", type=pathlib.Path)
    parser.add_argument("--train-data", type=pathlib.Path)
    parser.add_argument("--validation-data", type=pathlib.Path)
    parser.add_argument("--dataset-manifest", type=pathlib.Path)
    parser.add_argument("--output-dir", type=pathlib.Path)
    parser.add_argument("--python", type=pathlib.Path, default=pathlib.Path(sys.executable))
    parser.add_argument("--iterations", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--print-command-only", action="store_true")
    args = parser.parse_args()

    topology_path = require_file(args.topology, "--topology")
    topology = load_topology(topology_path)
    if args.node_rank not in range(WORLD_SIZE):
        fail("--node-rank must be in [0, 4]")
    node = node_for_rank(topology, args.node_rank)
    profile_name = args.network_profile or topology["network"]["default_profile"]
    revision = resolve_harness_revision(REPO_ROOT)
    if args.harness_revision != revision:
        fail(f"harness revision drift: {args.harness_revision} != {revision}")
    validate_harness_bundle(REPO_ROOT, revision)
    contract_path = require_file(args.contract, "--contract")
    load_contract(contract_path)
    adapter_path = require_file(args.adapter, "--adapter")
    runtime_receipt_path = require_file(args.runtime_receipt, "--runtime-receipt")
    runtime_artifact_path = require_file(args.runtime_artifact, "--runtime-artifact")
    validate_runtime_receipt(
        runtime_receipt_path,
        contract_path,
        adapter_path,
        runtime_artifact_path,
        args.runtime_image_id,
        revision,
        expected_node_id=node["node_id"],
    )
    collective_receipt_path = args.collective_receipt.expanduser().resolve()
    python = args.python.expanduser().resolve()
    if not python.is_file() or not os.access(python, os.X_OK):
        fail(f"--python must be an executable regular file: {python}")
    if args.resume and args.mode != "train":
        fail("--resume is only valid for production training")

    username = require_user_environment(os.environ)
    environment = sanitized_environment(os.environ, topology, profile_name)
    environment.update(
        {
            "APODEX_NEMO_AUTOMODEL_REVISION": NEMO_AUTOMODEL_REVISION,
            "APODEX_TRAINING_MAINTENANCE": "1",
            "APODEX_LIVE_WORKERS_VERIFIED_STOPPED": "1",
            "APODEX_TRAINING_NODE_ID": node["node_id"],
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "PYTHONUNBUFFERED": "1",
            "USER": username,
            "LOGNAME": username,
        }
    )
    command = torchrun_prefix(topology, args.node_rank, python)

    if args.mode == "benchmark":
        if args.resume:
            fail("benchmark mode cannot resume")
        if collective_receipt_path.exists():
            fail(f"refusing to replace existing collective receipt: {collective_receipt_path}")
        collective_receipt_path.parent.mkdir(parents=True, exist_ok=True)
        command.extend(
            [
                str(SCRIPT_DIR / "bench-native-mtp-collective.py"),
                "--topology",
                str(topology_path),
                "--network-profile",
                profile_name,
                "--harness-revision",
                revision,
                "--receipt",
                str(collective_receipt_path),
            ]
        )
        if args.iterations is not None:
            command.extend(["--iterations", str(args.iterations)])
    else:
        config_path = require_file(args.config, "--config")
        model_dir = require_directory(args.model_dir, "--model-dir")
        train_data = require_file(args.train_data, "--train-data")
        validation_data = require_file(args.validation_data, "--validation-data")
        dataset_manifest = require_file(args.dataset_manifest, "--dataset-manifest")
        output_dir = require_directory(args.output_dir, "--output-dir")
        validate_output_directory(output_dir, args.resume)
        validate_dataset_manifest(
            dataset_manifest,
            contract_path,
            train_data,
            validation_data,
            require_production_size=args.mode == "train",
        )
        validate_collective_receipt(
            require_file(collective_receipt_path, "--collective-receipt"),
            topology_path,
            topology,
            profile_name,
            revision,
        )
        command.extend([str(adapter_path), "--config", str(config_path)])
        overrides: list[tuple[str, object]] = [
            ("recipe_args.apodex_contract", contract_path),
            ("recipe_args.target_model_name_or_path", model_dir),
            ("recipe_args.train_data_path", train_data),
            ("recipe_args.val_data_path", validation_data),
            ("recipe_args.output_dir", output_dir),
            ("checkpoint.checkpoint_dir", output_dir / "checkpoints"),
        ]
        if args.mode == "smoke":
            overrides.extend(
                [
                    ("recipe_args.seq_length", 512),
                    ("recipe_args.grad_accumulation_steps", 2),
                    ("recipe_args.num_workers", 0),
                    ("recipe_args.num_epochs", 1),
                    ("recipe_args.num_anchors", 8),
                    ("recipe_args.attention_backend", "sdpa"),
                    ("recipe_args.log_every_steps", 1),
                    ("recipe_args.ckpt_every_steps", 1),
                    ("recipe_args.save_checkpoint_every_epoch", False),
                ]
            )
        for name, value in overrides:
            append_override(command, name, value)

    if args.print_command_only:
        for key in sorted(NETWORK_KEYS | {
            "APODEX_NEMO_AUTOMODEL_REVISION",
            "APODEX_TRAINING_MAINTENANCE",
            "APODEX_LIVE_WORKERS_VERIFIED_STOPPED",
            "APODEX_TRAINING_NODE_ID",
            "HF_HUB_OFFLINE",
            "TRANSFORMERS_OFFLINE",
            "TOKENIZERS_PARALLELISM",
            "USER",
            "LOGNAME",
        }):
            print(f"{key}={shlex.quote(environment[key])}")
        print(shlex.join(command))
        return
    if os.environ.get("APODEX_TRAINING_MAINTENANCE") != "1":
        fail("set APODEX_TRAINING_MAINTENANCE=1 only for an approved maintenance window")
    if os.environ.get("APODEX_LIVE_WORKERS_VERIFIED_STOPPED") != "1":
        fail("set APODEX_LIVE_WORKERS_VERIFIED_STOPPED=1 only after verifying all five workers stopped")
    validate_local_node(topology, profile_name, args.node_rank)
    require_idle_gpu()
    os.execvpe(command[0], command, environment)


if __name__ == "__main__":
    main()
