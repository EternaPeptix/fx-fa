#!/usr/bin/env python3
"""Measure and functionally qualify a five-Spark NCCL socket profile."""

from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import re
import statistics
import tempfile
import time
from datetime import datetime, timezone
from typing import Any

from mtp_contract import MODEL_ID, REVISION, sha256_file
from training_cluster import (
    COLLECTIVE_SCHEMA,
    WORLD_SIZE,
    load_topology,
    validate_current_network_environment,
    validate_local_node,
)


def fail(message: str) -> None:
    raise SystemExit(f"bench-native-mtp-collective: {message}")


def atomic_write_json(path: pathlib.Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_value = tempfile.mkstemp(
        prefix=f".{path.name}.", dir=path.parent
    )
    temporary = pathlib.Path(temporary_value)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(value, handle, sort_keys=True, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def nccl_version(torch: Any) -> str:
    version = torch.cuda.nccl.version()
    if isinstance(version, tuple):
        return ".".join(str(component) for component in version)
    return str(version)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--topology", type=pathlib.Path, required=True)
    parser.add_argument("--network-profile", required=True)
    parser.add_argument("--harness-revision", required=True)
    parser.add_argument("--receipt", type=pathlib.Path, required=True)
    parser.add_argument("--iterations", type=int)
    args = parser.parse_args()

    topology_path = args.topology.expanduser().resolve()
    topology = load_topology(topology_path)
    receipt_path = args.receipt.expanduser().resolve()
    if not re.fullmatch(r"[0-9a-f]{40}", args.harness_revision):
        fail("--harness-revision must be an exact 40-character Git commit")
    if os.environ.get("APODEX_TRAINING_MAINTENANCE") != "1":
        fail("maintenance acknowledgement is required")
    if os.environ.get("APODEX_LIVE_WORKERS_VERIFIED_STOPPED") != "1":
        fail("verified-stopped live-worker acknowledgement is required")
    validate_current_network_environment(topology, args.network_profile)

    try:
        import torch
        import torch.distributed as dist
    except ImportError as exc:
        fail(f"the pinned Spark PyTorch runtime is required: {exc}")
    if not torch.cuda.is_available():
        fail("CUDA is required")
    rank = int(os.environ.get("RANK", "-1"))
    world_size = int(os.environ.get("WORLD_SIZE", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "-1"))
    if world_size != WORLD_SIZE or rank not in range(WORLD_SIZE) or local_rank != 0:
        fail("benchmark requires exactly one torchrun process on each of five Sparks")
    inventory = validate_local_node(topology, args.network_profile, rank)
    iterations = (
        args.iterations
        if args.iterations is not None
        else topology["collective_benchmark"]["minimum_iterations"]
    )
    if iterations < topology["collective_benchmark"]["minimum_iterations"]:
        fail("--iterations is below the topology minimum")
    if rank == 0 and receipt_path.exists():
        fail(f"refusing to replace existing receipt: {receipt_path}")

    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    dist.init_process_group(backend="nccl")
    started_wall = datetime.now(timezone.utc)
    started = time.monotonic()
    try:
        inventories: list[Any] = [None] * world_size
        dist.all_gather_object(inventories, inventory)
        measurements = []
        expected_value = world_size * (world_size + 1) / 2
        for message_bytes in topology["collective_benchmark"]["required_message_bytes"]:
            if message_bytes % 4:
                fail("collective message size must be divisible by float32 width")
            tensor = torch.empty(message_bytes // 4, dtype=torch.float32, device=device)
            for _ in range(topology["collective_benchmark"]["warmup_iterations"]):
                tensor.fill_(rank + 1)
                dist.all_reduce(tensor)
            torch.cuda.synchronize(device)
            samples = []
            correct = True
            for _ in range(iterations):
                tensor.fill_(rank + 1)
                torch.cuda.synchronize(device)
                dist.barrier()
                sample_started = time.perf_counter()
                dist.all_reduce(tensor)
                torch.cuda.synchronize(device)
                local_seconds = time.perf_counter() - sample_started
                max_seconds = torch.tensor(local_seconds, dtype=torch.float64, device=device)
                dist.all_reduce(max_seconds, op=dist.ReduceOp.MAX)
                samples.append(float(max_seconds.item()))
                observed = float(tensor[0].item())
                correct = correct and math.isclose(observed, expected_value, rel_tol=0, abs_tol=0)
            median_seconds = statistics.median(samples)
            algorithmic_gbps = message_bytes * 8 / median_seconds / 1_000_000_000
            bus_gbps = algorithmic_gbps * (2 * (world_size - 1) / world_size)
            measurements.append(
                {
                    "message_bytes": message_bytes,
                    "iterations": iterations,
                    "correct": correct,
                    "median_max_rank_seconds": median_seconds,
                    "algorithmic_bandwidth_gbps": algorithmic_gbps,
                    "bus_bandwidth_gbps": bus_gbps,
                    "samples_max_rank_seconds": samples,
                }
            )
        if not all(measurement["correct"] for measurement in measurements):
            fail("collective correctness check failed")
        dist.barrier()
        if rank == 0:
            receipt = {
                "schema_version": 1,
                "schema": COLLECTIVE_SCHEMA,
                "status": "pass_functional_measured",
                "target": {"model_id": MODEL_ID, "revision": REVISION},
                "harness_revision": args.harness_revision,
                "topology_sha256": sha256_file(topology_path),
                "network_profile": args.network_profile,
                "world_size": world_size,
                "started_at": started_wall.isoformat(),
                "elapsed_seconds": time.monotonic() - started,
                "runtime": {
                    "torch": torch.__version__,
                    "cuda": torch.version.cuda,
                    "nccl": nccl_version(torch),
                    "gpu": torch.cuda.get_device_name(device),
                },
                "ranks": sorted(inventories, key=lambda item: item["rank"]),
                "measurements": measurements,
            }
            atomic_write_json(receipt_path, receipt)
            print(
                f"bench-native-mtp-collective: profile={args.network_profile} "
                f"sizes={len(measurements)} receipt={receipt_path} "
                "status=PASS_FUNCTIONAL_MEASURED",
                flush=True,
            )
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
