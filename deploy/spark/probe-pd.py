#!/usr/bin/env python3
import argparse
import concurrent.futures
import hashlib
import json
import pathlib
import re
import subprocess
import tempfile
import time
import urllib.error
import urllib.request


IPV4_HEADER_BYTES = 20
ICMP_HEADER_BYTES = 8
FABRIC_PACKET_COUNT = 3
INTERFACE_NAME = re.compile(r"^[A-Za-z0-9_.:-]+$")


def request_json(base_url: str, path: str, timeout: float) -> tuple[dict, str]:
    call = urllib.request.Request(base_url.rstrip("/") + path)
    try:
        with urllib.request.urlopen(call, timeout=timeout) as response:
            body = response.read()
            status = response.status
    except urllib.error.HTTPError as error:
        body = error.read()
        raise RuntimeError(f"{path} returned HTTP {error.code}: {body[:1000]!r}") from error
    if status != 200:
        raise RuntimeError(f"{path} returned HTTP {status}")
    return json.loads(body), hashlib.sha256(body).hexdigest()


def atomic_json(path: pathlib.Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=path.parent,
        prefix=path.name + ".",
        suffix=".tmp",
        delete=False,
    ) as output:
        json.dump(value, output, indent=2, sort_keys=True)
        output.write("\n")
        temporary = pathlib.Path(output.name)
    temporary.replace(path)


def fabric_targets(topology: dict) -> list[dict]:
    router_node = topology["router"]["node_id"]
    router_workers = [worker for worker in topology["workers"] if worker["node_id"] == router_node]
    if len(router_workers) != 1:
        raise RuntimeError(f"router node must identify exactly one worker: {router_node!r}")
    router_worker = router_workers[0]
    router_rails = router_worker["rail_addresses"]
    targets = []
    for worker in topology["workers"]:
        if worker["node_id"] == router_node:
            continue
        if len(worker["rail_addresses"]) != len(router_rails):
            raise RuntimeError(
                f"fabric rail-count mismatch: {router_node} has {len(router_rails)}, "
                f"{worker['node_id']} has {len(worker['rail_addresses'])}"
            )
        for rail_index, address in enumerate(worker["rail_addresses"]):
            targets.append(
                {
                    "node_id": worker["node_id"],
                    "rail_index": rail_index,
                    "address": address,
                    "expected_source_address": router_rails[rail_index],
                }
            )
    return targets


def route_for(address: str, timeout: float) -> dict:
    result = subprocess.run(
        ["ip", "-j", "route", "get", address],
        check=True,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    routes = json.loads(result.stdout)
    if len(routes) != 1 or not isinstance(routes[0], dict):
        raise RuntimeError(f"expected one route to {address}, received {routes!r}")
    return routes[0]


def route_mtu(route: dict, interface_mtu: int) -> int:
    candidates = [interface_mtu]
    direct_mtu = route.get("mtu")
    metrics_mtu = route.get("metrics", {}).get("mtu") if isinstance(route.get("metrics"), dict) else None
    for candidate in (direct_mtu, metrics_mtu):
        if candidate is not None:
            candidates.append(int(candidate))
    return min(candidates)


def probe_fabric_target(target: dict, minimum_mtu: int, timeout: float) -> dict:
    route = route_for(target["address"], min(timeout, 5.0))
    interface = route.get("dev")
    source_address = route.get("prefsrc") or route.get("src")
    if not isinstance(interface, str) or not INTERFACE_NAME.fullmatch(interface):
        raise RuntimeError(f"route to {target['address']} has invalid interface {interface!r}")
    if source_address != target["expected_source_address"]:
        raise RuntimeError(
            f"route to {target['address']} uses source {source_address!r}; "
            f"expected {target['expected_source_address']!r}"
        )
    mtu_path = pathlib.Path("/sys/class/net") / interface / "mtu"
    interface_mtu = int(mtu_path.read_text(encoding="utf-8").strip())
    effective_mtu = route_mtu(route, interface_mtu)
    if effective_mtu < minimum_mtu:
        raise RuntimeError(
            f"route to {target['address']} has effective MTU {effective_mtu}; "
            f"minimum is {minimum_mtu}"
        )
    payload_bytes = effective_mtu - IPV4_HEADER_BYTES - ICMP_HEADER_BYTES
    result = subprocess.run(
        [
            "ping",
            "-4",
            "-M",
            "do",
            "-c",
            str(FABRIC_PACKET_COUNT),
            "-W",
            "1",
            "-w",
            "5",
            "-s",
            str(payload_bytes),
            target["address"],
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=min(timeout, 8.0),
    )
    output = result.stdout.encode("utf-8") + b"\n" + result.stderr.encode("utf-8")
    if result.returncode != 0:
        raise RuntimeError(
            f"{target['node_id']} rail {target['rail_index'] + 1} ({target['address']}) "
            f"cannot carry the source route MTU {effective_mtu} on {interface}"
        )
    return {
        **target,
        "source_interface": interface,
        "source_address": source_address,
        "interface_mtu": interface_mtu,
        "effective_mtu": effective_mtu,
        "icmp_payload_bytes": payload_bytes,
        "packet_count": FABRIC_PACKET_COUNT,
        "output_sha256": hashlib.sha256(output).hexdigest(),
        "status": "pass",
    }


def probe_fabric(topology: dict, timeout: float) -> list[dict]:
    minimum_mtu = int(topology["minimum_transfer_mtu"])
    targets = fabric_targets(topology)
    checks = []
    failures = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, len(targets))) as executor:
        futures = {
            executor.submit(probe_fabric_target, target, minimum_mtu, timeout): target
            for target in targets
        }
        for future in concurrent.futures.as_completed(futures):
            target = futures[future]
            try:
                checks.append(future.result())
            except Exception as error:
                failures.append(f"{target['node_id']} rail {target['rail_index'] + 1}: {error}")
    if failures:
        raise RuntimeError("fabric MTU probe failed: " + "; ".join(sorted(failures)))
    return sorted(checks, key=lambda check: (check["node_id"], check["rail_index"]))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prove the five-Spark Apodex P/D path")
    parser.add_argument("--base-url", default="http://192.168.0.114:18089")
    parser.add_argument("--model", default="apodex-1.1-mini-62583b-pd")
    parser.add_argument("--topology", type=pathlib.Path, required=True)
    parser.add_argument("--timeout", type=float, default=900.0)
    parser.add_argument("--receipt", type=pathlib.Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    topology = json.loads(args.topology.resolve().read_text(encoding="utf-8"))
    started = time.monotonic()
    fabric_checks = probe_fabric(topology, args.timeout)
    expected_urls = {
        worker["role"]: {
            f"http://{candidate['api_address']}:{topology['worker_port']}"
            for candidate in topology["workers"]
            if candidate["role"] == worker["role"]
        }
        for worker in topology["workers"]
    }
    workers_before, workers_hash = request_json(args.base_url, "/workers", min(args.timeout, 30.0))
    observed = {"prefill": set(), "decode": set()}
    unhealthy = []
    for worker in workers_before.get("workers", []):
        role = worker.get("worker_type")
        if role in observed:
            observed[role].add(worker.get("url"))
            if worker.get("is_healthy") is not True:
                unhealthy.append(worker.get("url"))
    if observed != expected_urls:
        raise RuntimeError(f"router worker set mismatch: expected {expected_urls!r}, observed {observed!r}")
    if unhealthy:
        raise RuntimeError(f"router reports unhealthy workers: {unhealthy!r}")

    script_dir = pathlib.Path(__file__).resolve().parent
    with tempfile.TemporaryDirectory(prefix="apodex-pd-probe-") as temporary_value:
        reference_receipt = pathlib.Path(temporary_value) / "reference.json"
        subprocess.run(
            [
                str(script_dir / "probe-reference.py"),
                "--base-url",
                args.base_url,
                "--model",
                args.model,
                "--timeout",
                str(args.timeout),
                "--receipt",
                str(reference_receipt),
            ],
            check=True,
        )
        reference = json.loads(reference_receipt.read_text(encoding="utf-8"))

    workers_after, workers_after_hash = request_json(args.base_url, "/workers", min(args.timeout, 30.0))
    receipt = {
        "schema_version": 2,
        "status": "pass",
        "base_url": args.base_url,
        "model": args.model,
        "topology_sha256": hashlib.sha256(args.topology.resolve().read_bytes()).hexdigest(),
        "prefill_workers": sorted(expected_urls["prefill"]),
        "decode_workers": sorted(expected_urls["decode"]),
        "workers_before_sha256": workers_hash,
        "workers_after_sha256": workers_after_hash,
        "worker_count_after": len(workers_after.get("workers", [])),
        "seconds": time.monotonic() - started,
        "fabric_probe_source_node": topology["router"]["node_id"],
        "fabric_checks": fabric_checks,
        "endpoint_checks": reference["checks"],
    }
    atomic_json(args.receipt.resolve(), receipt)
    print(json.dumps(receipt, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
