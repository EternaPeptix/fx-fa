#!/usr/bin/env python3
import ctypes
import hashlib
import importlib.metadata
import json
import os
import pathlib
import platform
import subprocess
import sys


def fail(message: str) -> None:
    raise SystemExit(f"pd-runtime-preflight: {message}")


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


def package_root(distribution: str) -> pathlib.Path:
    try:
        return pathlib.Path(importlib.metadata.distribution(distribution).locate_file("")).resolve()
    except importlib.metadata.PackageNotFoundError:
        fail(f"missing package: {distribution}")


def system_package_version(package: str) -> str:
    result = subprocess.run(
        ["dpkg-query", "-W", "-f=${Version}", package],
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        fail(f"missing system package: {package}")
    return result.stdout.strip()


def normalized_rdma_state(value: str) -> str:
    return value.split(":", 1)[-1].strip().replace("_", "").lower()


def validate_network(topology_path: pathlib.Path, node_id: str) -> dict:
    topology = json.loads(topology_path.read_text(encoding="utf-8"))
    workers = [worker for worker in topology["workers"] if worker["node_id"] == node_id]
    if len(workers) != 1:
        fail(f"topology must contain exactly one worker for {node_id!r}")
    worker = workers[0]

    addresses_result = subprocess.run(
        ["ip", "-j", "address", "show"],
        check=True,
        capture_output=True,
        text=True,
    )
    observed_addresses = {
        info["local"]
        for interface in json.loads(addresses_result.stdout)
        for info in interface.get("addr_info", [])
        if info.get("family") == "inet"
    }
    for address in [worker["api_address"], *worker["rail_addresses"]]:
        if address not in observed_addresses:
            fail(f"node {node_id} is missing configured address {address}")
    if worker["transfer_address"] != worker["rail_addresses"][0]:
        fail(f"node {node_id} transfer address must use the first qualified rail")

    for device in worker["rdma_devices"]:
        port = pathlib.Path("/sys/class/infiniband") / device / "ports/1"
        if not port.is_dir():
            fail(f"missing RDMA device: {device}")
        state = (port / "state").read_text(encoding="utf-8").strip()
        physical = (port / "phys_state").read_text(encoding="utf-8").strip()
        if normalized_rdma_state(state) != "active":
            fail(f"RDMA device {device} is not ACTIVE: {state}")
        if normalized_rdma_state(physical) != "linkup":
            fail(f"RDMA device {device} is not LINK_UP: {physical}")
    return worker


def validate_transport_environment(contract: dict, worker: dict) -> None:
    transport = contract["transport"]
    if transport["backend"] != "mooncake":
        fail(f"unsupported transfer backend: {transport['backend']}")
    if transport["backend_cli"] != "mooncake_tcp":
        fail(f"unsupported transfer CLI backend: {transport['backend_cli']}")
    if transport["protocol"] != "tcp":
        fail(f"unsupported transfer protocol: {transport['protocol']}")
    if transport["gdr_supported"] is not False:
        fail("DGX Spark GB10 must be recorded as GDR-unsupported")
    if transport["required_kernel_module"] is not None:
        fail("host-mediated TCP must not require a GPU Direct kernel module")
    if os.environ.get("MOONCAKE_PROTOCOL") != "tcp":
        fail("MOONCAKE_PROTOCOL must be tcp")
    if os.environ.get("MC_FORCE_TCP") != "1":
        fail("MC_FORCE_TCP must be 1")
    if "WITH_NVIDIA_PEERMEM" in os.environ:
        fail("WITH_NVIDIA_PEERMEM must be absent on DGX Spark GB10")
    if os.environ.get("SGLANG_HOST_IP") != worker["transfer_address"]:
        fail("SGLANG_HOST_IP must match the selected TCP fabric address")
    if transport["tensor_parallel_size"] != 1:
        fail("the reference P/D candidate requires TP1")
    if transport["inherit_nccl_environment"] is not False:
        fail("the reference P/D candidate must reject inherited NCCL settings")
    if transport["nccl_ib_disabled"] is not True:
        fail("the reference P/D candidate must disable NCCL IB")
    if os.environ.get("NCCL_IB_DISABLE") != "1":
        fail("NCCL_IB_DISABLE must be 1 for TP1")
    collective_interface = transport["tp_collective_socket_interface"]
    if os.environ.get("NCCL_SOCKET_IFNAME") != collective_interface:
        fail(f"NCCL_SOCKET_IFNAME must be {collective_interface}")
    if os.environ.get("GLOO_SOCKET_IFNAME") != collective_interface:
        fail(f"GLOO_SOCKET_IFNAME must be {collective_interface}")
    allowed_nccl = {"NCCL_IB_DISABLE", "NCCL_SOCKET_IFNAME"}
    unexpected_nccl = sorted(
        name for name in os.environ if name.startswith("NCCL_") and name not in allowed_nccl
    )
    if unexpected_nccl:
        fail(f"unexpected inherited NCCL settings: {unexpected_nccl!r}")


def validate_mooncake_tcp_cuda(transfer_engine_type, worker: dict) -> None:
    import torch

    engine = transfer_engine_type()
    initialized = engine.initialize(
        worker["transfer_address"],
        "P2PHANDSHAKE",
        "tcp",
        "",
    )
    if initialized != 0:
        fail(f"Mooncake TCP initialization failed: {initialized}")

    buffer = torch.empty(4096, dtype=torch.uint8, device="cuda")
    pointer = buffer.data_ptr()
    registered = engine.register_memory(pointer, buffer.numel())
    if registered != 0:
        fail(f"Mooncake TCP CUDA registration failed: {registered}")
    unregistered = engine.unregister_memory(pointer)
    if unregistered != 0:
        fail(f"Mooncake TCP CUDA deregistration failed: {unregistered}")


def main() -> None:
    if len(sys.argv) not in (3, 5):
        fail("usage: pd-runtime-preflight.py <pd-runtime.json> <site-packages> [<topology.json> <node-id>]")

    contract_path = pathlib.Path(sys.argv[1]).resolve()
    site_packages = pathlib.Path(sys.argv[2]).resolve()
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    runtime_override = os.environ.get("APODEX_PD_RUNTIME_ROOT")
    runtime_root = (
        pathlib.Path(runtime_override).resolve()
        if runtime_override
        else pathlib.Path(contract["python"]["site_packages"]).resolve().parent
    )
    expected_site = (
        runtime_root / "site-packages"
        if runtime_override
        else pathlib.Path(contract["python"]["site_packages"]).resolve()
    )
    if site_packages != expected_site:
        fail(f"site-packages expected {expected_site}, observed {site_packages}")
    if not site_packages.is_dir():
        fail(f"missing P/D site-packages: {site_packages}")
    if pathlib.Path(sys.executable).resolve() != pathlib.Path(contract["python"]["executable"]).resolve():
        fail(f"wrong Python executable: {sys.executable}")
    if not platform.python_version().startswith(contract["python"]["version_prefix"]):
        fail(f"wrong Python version: {platform.python_version()}")
    if str(site_packages) not in sys.path:
        fail("P/D site-packages is absent from sys.path")

    observed_packages = {}
    for distribution, expected in contract["packages"].items():
        observed = package_version(distribution)
        observed_packages[distribution] = observed
        if observed != expected:
            fail(f"{distribution} expected {expected}, observed {observed}")
    for distribution in contract["overlay_distributions"]:
        try:
            package_root(distribution).relative_to(site_packages)
        except ValueError:
            fail(f"overlay distribution escaped pinned site-packages: {distribution}")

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

    for package, expected in contract["system_packages"].items():
        observed = system_package_version(package)
        if observed != expected:
            fail(f"system package {package} expected {expected}, observed {observed}")
    liburing = contract["vendored_debs"]["liburing2"]
    library_dir = runtime_root / liburing["library_dir"]
    if not library_dir.is_dir():
        fail(f"missing vendored liburing directory: {library_dir}")
    if os.environ.get("LD_LIBRARY_PATH") != str(library_dir):
        fail("LD_LIBRARY_PATH must contain only the pinned P/D runtime library directory")
    for library in contract["shared_libraries"]:
        try:
            ctypes.CDLL(library)
        except OSError as error:
            fail(f"cannot load {library}: {error}")

    import sglang
    from mooncake.engine import TransferEngine
    from sglang_router.sglang_router_rs import Router

    if not callable(TransferEngine):
        fail("Mooncake TransferEngine binding is unavailable")
    if not callable(Router):
        fail("SGLang Rust router binding is unavailable")

    sglang_root = pathlib.Path(sglang.__file__).resolve().parent
    for relative, expected in contract["sglang_source_sha256"].items():
        source_path = sglang_root / relative
        if not source_path.is_file():
            fail(f"missing SGLang P/D source: {relative}")
        observed = digest(source_path)
        if observed != expected:
            fail(f"SGLang P/D source digest mismatch: {relative}")

    worker = None
    if len(sys.argv) == 5:
        worker = validate_network(pathlib.Path(sys.argv[3]).resolve(), sys.argv[4])
        validate_transport_environment(contract, worker)
        validate_mooncake_tcp_cuda(TransferEngine, worker)

    print(
        "pd-runtime-preflight: "
        f"python={platform.python_version()} sglang={observed_packages['sglang']} "
        f"mooncake={observed_packages['mooncake-transfer-engine-cuda13']} "
        f"router={observed_packages['sglang-router']} "
        f"liburing={liburing['version']} "
        f"node={worker['node_id'] if worker else 'package-only'} "
        f"rails={len(worker['rdma_devices']) if worker else 0} "
        f"transport={'tcp-cuda-register' if worker else 'package-only'} status=OK"
    )


if __name__ == "__main__":
    main()
