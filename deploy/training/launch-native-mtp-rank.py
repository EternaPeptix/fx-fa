#!/usr/bin/env python3
"""Launch one reviewed five-Spark collective benchmark or training rank."""

from __future__ import annotations

import argparse
import os
import pathlib
import re
import shlex
import subprocess
import sys

from training_cluster import (
    NETWORK_KEYS,
    WORLD_SIZE,
    load_topology,
    node_for_rank,
    sanitized_environment,
    validate_collective_receipt,
    validate_local_node,
)


SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
DEFAULT_TOPOLOGY = SCRIPT_DIR / "native-mtp-topology-v1.json"


def fail(message: str) -> None:
    raise SystemExit(f"launch-native-mtp-rank: {message}")


def require_path(value: pathlib.Path | None, label: str) -> pathlib.Path:
    if value is None:
        fail(f"{label} is required")
    return value.expanduser().resolve()


def current_harness_revision() -> str:
    try:
        completed = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
    except (FileNotFoundError, subprocess.CalledProcessError) as exc:
        fail(f"cannot resolve harness revision: {exc}")
    revision = completed.stdout.strip()
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        fail("repository HEAD is not an exact Git revision")
    return revision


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


def torchrun_prefix(
    topology: dict, node_rank: int, python: pathlib.Path
) -> list[str]:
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("benchmark", "train"), required=True)
    parser.add_argument("--node-rank", type=int, required=True)
    parser.add_argument("--topology", type=pathlib.Path, default=DEFAULT_TOPOLOGY)
    parser.add_argument("--network-profile")
    parser.add_argument("--harness-revision", required=True)
    parser.add_argument("--python", type=pathlib.Path, default=pathlib.Path(sys.executable))
    parser.add_argument("--collective-receipt", type=pathlib.Path, required=True)
    parser.add_argument("--model-dir", type=pathlib.Path)
    parser.add_argument("--dataset-manifest", type=pathlib.Path)
    parser.add_argument("--output-dir", type=pathlib.Path)
    parser.add_argument("--iterations", type=int)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-optimizer-steps", type=int)
    parser.add_argument("--gradient-accumulation", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--logit-chunk-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=62583)
    parser.add_argument("--print-command-only", action="store_true")
    args = parser.parse_args()

    topology_path = args.topology.expanduser().resolve()
    topology = load_topology(topology_path)
    if args.node_rank not in range(WORLD_SIZE):
        fail("--node-rank must be in [0, 4]")
    node = node_for_rank(topology, args.node_rank)
    profile_name = args.network_profile or topology["network"]["default_profile"]
    revision = current_harness_revision()
    if args.harness_revision != revision:
        fail(
            f"--harness-revision must equal this checkout's HEAD: "
            f"{args.harness_revision} != {revision}"
        )
    python = args.python.expanduser().resolve()
    if not python.is_file() or not os.access(python, os.X_OK):
        fail(f"--python must be an executable regular file: {python}")
    receipt_path = require_path(args.collective_receipt, "--collective-receipt")
    environment = sanitized_environment(os.environ, topology, profile_name)
    environment["APODEX_TRAINING_MAINTENANCE"] = "1"
    environment["APODEX_LIVE_WORKERS_VERIFIED_STOPPED"] = "1"
    environment["APODEX_TRAINING_NODE_ID"] = node["node_id"]
    environment["PYTHONUNBUFFERED"] = "1"
    command = torchrun_prefix(topology, args.node_rank, python)

    if args.mode == "benchmark":
        if receipt_path.exists():
            fail(f"refusing to replace existing collective receipt: {receipt_path}")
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
                str(receipt_path),
            ]
        )
        if args.iterations is not None:
            command.extend(["--iterations", str(args.iterations)])
    else:
        model_dir = require_path(args.model_dir, "--model-dir")
        dataset_manifest = require_path(args.dataset_manifest, "--dataset-manifest")
        output_dir = require_path(args.output_dir, "--output-dir")
        validate_collective_receipt(
            receipt_path, topology_path, topology, profile_name, revision
        )
        command.extend(
            [
                str(SCRIPT_DIR / "train-native-mtp.py"),
                "--contract",
                str(REPO_ROOT / "training/apodex-native-mtp-v1.json"),
                "--model-dir",
                str(model_dir),
                "--dataset-manifest",
                str(dataset_manifest),
                "--output-dir",
                str(output_dir),
                "--harness-revision",
                revision,
                "--topology",
                str(topology_path),
                "--network-profile",
                profile_name,
                "--collective-receipt",
                str(receipt_path),
                "--epochs",
                str(args.epochs),
                "--gradient-accumulation",
                str(args.gradient_accumulation),
                "--learning-rate",
                str(args.learning_rate),
                "--weight-decay",
                str(args.weight_decay),
                "--max-grad-norm",
                str(args.max_grad_norm),
                "--logit-chunk-size",
                str(args.logit_chunk_size),
                "--seed",
                str(args.seed),
            ]
        )
        if args.max_optimizer_steps is not None:
            command.extend(["--max-optimizer-steps", str(args.max_optimizer_steps)])

    if args.print_command_only:
        for key in sorted(NETWORK_KEYS):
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
