#!/usr/bin/env python3
"""Dependency-free validation for five-Spark native-MTP training launches."""

from __future__ import annotations

import ipaddress
import json
import math
import os
import pathlib
import re
import socket
import subprocess
from typing import Any, Mapping

from mtp_contract import MODEL_ID, REVISION, load_json, sha256_file


TOPOLOGY_SCHEMA = "apodex-native-mtp-training-topology-v1"
COLLECTIVE_SCHEMA = "apodex-native-mtp-collective-v1"
WORLD_SIZE = 5
NETWORK_KEYS = {
    "NCCL_CROSS_NIC",
    "NCCL_IB_DISABLE",
    "NCCL_NET",
    "NCCL_SOCKET_FAMILY",
    "NCCL_SOCKET_IFNAME",
    "GLOO_SOCKET_IFNAME",
    "TORCH_NCCL_ASYNC_ERROR_HANDLING",
}


def fail(message: str) -> None:
    raise SystemExit(f"training-cluster: {message}")


def _positive_int(value: Any, label: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        fail(f"{label} must be a positive integer")
    return value


def _ipv4(value: Any, label: str) -> str:
    if not isinstance(value, str):
        fail(f"{label} must be an IPv4 address")
    try:
        parsed = ipaddress.ip_address(value)
    except ValueError:
        fail(f"{label} must be an IPv4 address")
    if parsed.version != 4 or parsed.is_loopback or parsed.is_unspecified:
        fail(f"{label} must be a non-loopback IPv4 address")
    return value


def validate_topology(topology: dict[str, Any]) -> None:
    if topology.get("schema_version") != 1 or topology.get("schema") != TOPOLOGY_SCHEMA:
        fail("wrong training topology identity")
    if topology.get("target") != {"model_id": MODEL_ID, "revision": REVISION}:
        fail("training topology target drift")
    if topology.get("world_size") != WORLD_SIZE or topology.get("processes_per_node") != 1:
        fail("training topology must use one rank on each of five Sparks")
    rendezvous = topology.get("rendezvous")
    if not isinstance(rendezvous, dict):
        fail("training topology omits rendezvous")
    _ipv4(rendezvous.get("master_address"), "rendezvous master_address")
    port = _positive_int(rendezvous.get("master_port"), "rendezvous master_port")
    if port > 65535:
        fail("rendezvous master_port is out of range")
    network = topology.get("network")
    if not isinstance(network, dict) or network.get("transport") != "nccl_socket":
        fail("training topology must use NCCL socket transport")
    profiles = network.get("profiles")
    if not isinstance(profiles, dict) or set(profiles) != {"rail-a", "rail-b", "dual-rail"}:
        fail("training topology must define the three reviewed rail profiles")
    if network.get("default_profile") not in profiles:
        fail("training topology has an invalid default network profile")
    allowed_interfaces = {"enp1s0f0np0", "enP2p1s0f0np0"}
    for profile_name, profile in profiles.items():
        if not isinstance(profile, dict) or profile.get("status") != "candidate_requires_functional_receipt":
            fail(f"network profile is not fail-closed: {profile_name}")
        interfaces = profile.get("interfaces")
        if (
            not isinstance(interfaces, list)
            or not interfaces
            or len(interfaces) != len(set(interfaces))
            or not set(interfaces).issubset(allowed_interfaces)
        ):
            fail(f"network profile has invalid interfaces: {profile_name}")
        if (
            not isinstance(profile.get("nccl_socket_ifname"), str)
            or not profile["nccl_socket_ifname"].startswith("=")
        ):
            fail(f"network profile must select exact NCCL interfaces: {profile_name}")
        if profile.get("gloo_socket_ifname") not in interfaces:
            fail(f"network profile has invalid Gloo interface: {profile_name}")
        if profile.get("nccl_cross_nic") != 0:
            fail(f"network profile must preserve rail identity: {profile_name}")
    benchmark = topology.get("collective_benchmark")
    if not isinstance(benchmark, dict):
        fail("training topology omits collective benchmark contract")
    sizes = benchmark.get("required_message_bytes")
    if not isinstance(sizes, list) or sizes != sorted(set(sizes)) or not all(
        isinstance(value, int) and not isinstance(value, bool) and value > 0 for value in sizes
    ):
        fail("collective benchmark sizes must be sorted unique positive integers")
    _positive_int(benchmark.get("minimum_iterations"), "collective minimum_iterations")
    _positive_int(benchmark.get("warmup_iterations"), "collective warmup_iterations")
    nodes = topology.get("nodes")
    if not isinstance(nodes, list) or len(nodes) != WORLD_SIZE:
        fail("training topology must define five nodes")
    ranks: set[int] = set()
    node_ids: set[str] = set()
    all_addresses: set[str] = set()
    for node in nodes:
        if not isinstance(node, dict):
            fail("training node entry must be an object")
        rank = node.get("rank")
        node_id = node.get("node_id")
        if not isinstance(rank, int) or isinstance(rank, bool) or rank < 0 or rank >= WORLD_SIZE:
            fail("training node rank is invalid")
        if not isinstance(node_id, str) or not node_id.startswith("spark-"):
            fail("training node id is invalid")
        if rank in ranks or node_id in node_ids:
            fail("training topology has duplicate rank or node id")
        ranks.add(rank)
        node_ids.add(node_id)
        interfaces = node.get("interfaces")
        if not isinstance(interfaces, dict) or set(interfaces) != allowed_interfaces:
            fail(f"training node has invalid interface map: {node_id}")
        for interface, address in interfaces.items():
            _ipv4(address, f"{node_id} {interface}")
            if address in all_addresses:
                fail(f"duplicate training address: {address}")
            all_addresses.add(address)
    if ranks != set(range(WORLD_SIZE)):
        fail("training topology ranks must be contiguous")
    master = node_for_rank(topology, 0)
    if rendezvous.get("master_node") != master["node_id"]:
        fail("training rendezvous must be owned by rank zero")
    if rendezvous.get("master_address") not in master["interfaces"].values():
        fail("training rendezvous address is not owned by rank zero")


def load_topology(path: pathlib.Path) -> dict[str, Any]:
    topology = load_json(path, "native MTP training topology")
    validate_topology(topology)
    return topology


def resolve_harness_revision(
    repo_root: pathlib.Path, environment: Mapping[str, str] | None = None
) -> str:
    source = os.environ if environment is None else environment
    try:
        completed = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
        revision = completed.stdout.strip()
        if re.fullmatch(r"[0-9a-f]{40}", revision):
            return revision
    except (FileNotFoundError, subprocess.CalledProcessError):
        pass
    configured = source.get("APODEX_HARNESS_REVISION_FILE")
    revision_path = (
        pathlib.Path(configured).expanduser().resolve()
        if configured
        else repo_root / "APODEX_HARNESS_REVISION"
    )
    try:
        revision = revision_path.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeDecodeError) as exc:
        fail(
            "cannot resolve harness revision from Git or deployment receipt "
            f"{revision_path}: {exc}"
        )
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        fail(f"invalid deployment harness revision receipt: {revision_path}")
    return revision


def node_for_rank(topology: dict[str, Any], rank: int) -> dict[str, Any]:
    for node in topology.get("nodes", []):
        if isinstance(node, dict) and node.get("rank") == rank:
            return node
    fail(f"training topology omits rank {rank}")


def profile_for_name(topology: dict[str, Any], profile_name: str) -> dict[str, Any]:
    profiles = topology["network"]["profiles"]
    profile = profiles.get(profile_name)
    if not isinstance(profile, dict):
        fail(f"unknown network profile: {profile_name}")
    return profile


def interface_ipv4_addresses(interface: str) -> list[str]:
    try:
        completed = subprocess.run(
            ["ip", "-j", "-4", "address", "show", "dev", interface],
            check=True,
            capture_output=True,
            text=True,
        )
        payload = json.loads(completed.stdout)
    except (FileNotFoundError, subprocess.CalledProcessError, json.JSONDecodeError) as exc:
        fail(f"cannot inspect interface {interface}: {exc}")
    addresses = []
    for entry in payload:
        for address in entry.get("addr_info", []):
            if address.get("family") == "inet" and isinstance(address.get("local"), str):
                addresses.append(address["local"])
    return addresses


def validate_local_node(
    topology: dict[str, Any], profile_name: str, rank: int
) -> dict[str, Any]:
    node = node_for_rank(topology, rank)
    hostname = socket.gethostname().split(".", 1)[0].lower()
    if hostname != node["node_id"].lower():
        fail(f"rank {rank} must run on {node['node_id']}, observed hostname {hostname}")
    profile = profile_for_name(topology, profile_name)
    selected = {}
    for interface in profile["interfaces"]:
        expected = node["interfaces"][interface]
        observed = interface_ipv4_addresses(interface)
        if expected not in observed:
            fail(
                f"{node['node_id']} {interface} address mismatch: "
                f"expected {expected}, observed {observed}"
            )
        selected[interface] = expected
    return {
        "rank": rank,
        "node_id": node["node_id"],
        "interfaces": selected,
        "hostname": socket.gethostname(),
    }


def network_environment(topology: dict[str, Any], profile_name: str) -> dict[str, str]:
    profile = profile_for_name(topology, profile_name)
    return {
        "NCCL_CROSS_NIC": str(profile["nccl_cross_nic"]),
        "NCCL_IB_DISABLE": "1",
        "NCCL_NET": "Socket",
        "NCCL_SOCKET_FAMILY": "AF_INET",
        "NCCL_SOCKET_IFNAME": profile["nccl_socket_ifname"],
        "GLOO_SOCKET_IFNAME": profile["gloo_socket_ifname"],
        "TORCH_NCCL_ASYNC_ERROR_HANDLING": "1",
    }


def sanitized_environment(
    source: Mapping[str, str], topology: dict[str, Any], profile_name: str
) -> dict[str, str]:
    clean = {
        key: value
        for key, value in source.items()
        if not key.startswith("NCCL_")
        and not key.startswith("TORCH_NCCL_")
        and key != "GLOO_SOCKET_IFNAME"
    }
    clean.update(network_environment(topology, profile_name))
    return clean


def validate_network_environment(
    environment: Mapping[str, str], topology: dict[str, Any], profile_name: str
) -> None:
    expected = network_environment(topology, profile_name)
    for key, value in expected.items():
        if environment.get(key) != value:
            fail(f"network environment mismatch for {key}")
    unexpected = sorted(
        key
        for key in environment
        if (
            key.startswith("NCCL_")
            or key.startswith("TORCH_NCCL_")
            or key == "GLOO_SOCKET_IFNAME"
        )
        and key not in NETWORK_KEYS
    )
    if unexpected:
        fail(f"unreviewed collective environment variables: {unexpected}")


def validate_collective_receipt(
    receipt_path: pathlib.Path,
    topology_path: pathlib.Path,
    topology: dict[str, Any],
    profile_name: str,
    harness_revision: str,
) -> dict[str, Any]:
    receipt = load_json(receipt_path, "collective benchmark receipt")
    if (
        receipt.get("schema_version") != 1
        or receipt.get("schema") != COLLECTIVE_SCHEMA
        or receipt.get("status") != "pass_functional_measured"
    ):
        fail("collective receipt is not a passing measured receipt")
    if receipt.get("target") != {"model_id": MODEL_ID, "revision": REVISION}:
        fail("collective receipt target drift")
    if receipt.get("topology_sha256") != sha256_file(topology_path):
        fail("collective receipt topology digest mismatch")
    if receipt.get("network_profile") != profile_name:
        fail("collective receipt network profile mismatch")
    if receipt.get("harness_revision") != harness_revision:
        fail("collective receipt harness revision mismatch")
    if receipt.get("world_size") != WORLD_SIZE:
        fail("collective receipt world size mismatch")
    ranks = receipt.get("ranks")
    profile = profile_for_name(topology, profile_name)
    expected_ranks = [
        {
            "rank": node["rank"],
            "node_id": node["node_id"],
            "interfaces": {
                interface: node["interfaces"][interface] for interface in profile["interfaces"]
            },
        }
        for node in sorted(topology["nodes"], key=lambda item: item["rank"])
    ]
    if not isinstance(ranks, list) or len(ranks) != WORLD_SIZE:
        fail("collective receipt rank inventory mismatch")
    normalized_ranks = []
    for rank in sorted(
        ranks, key=lambda item: item.get("rank", -1) if isinstance(item, dict) else -1
    ):
        if not isinstance(rank, dict):
            fail("collective receipt rank entry must be an object")
        normalized_ranks.append(
            {
                "rank": rank.get("rank"),
                "node_id": rank.get("node_id"),
                "interfaces": rank.get("interfaces"),
            }
        )
    if normalized_ranks != expected_ranks:
        fail("collective receipt rank identity mismatch")
    measurements = receipt.get("measurements")
    required_sizes = topology["collective_benchmark"]["required_message_bytes"]
    if (
        not isinstance(measurements, list)
        or [item.get("message_bytes") for item in measurements if isinstance(item, dict)]
        != required_sizes
    ):
        fail("collective receipt message-size coverage mismatch")
    for measurement in measurements:
        if not isinstance(measurement, dict) or measurement.get("correct") is not True:
            fail("collective receipt contains an incorrect measurement")
        if (
            measurement.get("iterations", 0)
            < topology["collective_benchmark"]["minimum_iterations"]
        ):
            fail("collective receipt has too few timed iterations")
        for field in (
            "median_max_rank_seconds",
            "algorithmic_bandwidth_gbps",
            "bus_bandwidth_gbps",
        ):
            value = measurement.get(field)
            if (
                not isinstance(value, (int, float))
                or isinstance(value, bool)
                or not math.isfinite(value)
                or value <= 0
            ):
                fail(f"collective receipt has invalid {field}")
    return receipt


def validate_current_network_environment(
    topology: dict[str, Any], profile_name: str
) -> None:
    validate_network_environment(os.environ, topology, profile_name)
