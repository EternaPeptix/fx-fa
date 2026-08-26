#!/usr/bin/env python3
import argparse
import json
import os
import pathlib
import shlex
import subprocess


def fail(message: str) -> None:
    raise SystemExit(f"launch-pd-worker: {message}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Launch one pinned Apodex SGLang P/D worker")
    parser.add_argument("--node-id", required=True)
    parser.add_argument("--role", choices=("prefill", "decode"), required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    script_dir = pathlib.Path(__file__).resolve().parent
    repo_root = script_dir.parents[1]
    topology_path = pathlib.Path(
        os.environ.get("APODEX_PD_TOPOLOGY", str(script_dir / "pd-topology.json"))
    ).resolve()
    runtime_contract = pathlib.Path(
        os.environ.get("APODEX_RUNTIME_CONTRACT", str(script_dir / "reference-runtime.json"))
    ).resolve()
    pd_contract_path = pathlib.Path(
        os.environ.get("APODEX_PD_RUNTIME_CONTRACT", str(script_dir / "pd-runtime.json"))
    ).resolve()
    model_dir = pathlib.Path(os.environ.get("APODEX_MODEL_DIR", "")).resolve()
    if not os.environ.get("APODEX_MODEL_DIR"):
        fail("set APODEX_MODEL_DIR to the pinned checkpoint directory")

    topology = json.loads(topology_path.read_text(encoding="utf-8"))
    workers = [worker for worker in topology["workers"] if worker["node_id"] == args.node_id]
    if len(workers) != 1:
        fail(f"topology must contain exactly one worker for {args.node_id!r}")
    worker = workers[0]
    if worker["role"] != args.role:
        fail(f"topology assigns {args.node_id} role {worker['role']}, not {args.role}")
    pd_contract = json.loads(pd_contract_path.read_text(encoding="utf-8"))
    transport = pd_contract["transport"]
    if (
        topology["transfer_backend"] != transport["backend_cli"]
        or topology["transfer_protocol"] != transport["protocol"]
    ):
        fail("topology and P/D transport contract disagree")
    if transport["gdr_supported"] is not False or transport["required_kernel_module"] is not None:
        fail("DGX Spark P/D must not require GPU Direct")

    site_packages = pathlib.Path(pd_contract["python"]["site_packages"]).resolve()
    runtime_root = site_packages.parent
    library_dir = runtime_root / pd_contract["vendored_debs"]["liburing2"]["library_dir"]
    environment = os.environ.copy()
    environment["APODEX_MODEL_DIR"] = str(model_dir)
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    environment["PYTHONPATH"] = str(site_packages)
    environment["LD_LIBRARY_PATH"] = str(library_dir)
    ninja_path = pathlib.Path(pd_contract["build_tools"]["ninja"]["path"])
    environment["PATH"] = f"{ninja_path.parent}:{environment.get('PATH', '')}"
    environment["SGLANG_HOST_IP"] = worker["transfer_address"]
    environment["MOONCAKE_PROTOCOL"] = "tcp"
    environment["MC_FORCE_TCP"] = "1"
    environment["SGLANG_DISAGG_STAGING_BUFFER"] = "0"
    for name in tuple(environment):
        if name.startswith("NCCL_"):
            environment.pop(name)
    environment.pop("GLOO_SOCKET_IFNAME", None)
    environment["NCCL_IB_DISABLE"] = "1"
    environment["NCCL_SOCKET_IFNAME"] = transport["tp_collective_socket_interface"]
    environment["GLOO_SOCKET_IFNAME"] = transport["tp_collective_socket_interface"]
    environment.pop("HOST_IP", None)
    environment.pop("WITH_NVIDIA_PEERMEM", None)
    log_level = os.environ.get("APODEX_LOG_LEVEL", "info").strip().lower()
    if log_level not in {"debug", "info", "warning", "error"}:
        fail(
            "APODEX_LOG_LEVEL must be one of debug, info, warning, or error"
        )

    subprocess.run([str(script_dir / "checkpoint-preflight.sh")], check=True, env=environment)
    subprocess.run(
        ["/usr/bin/python3", str(script_dir / "runtime-preflight.py"), str(runtime_contract)],
        check=True,
        env=environment,
    )
    subprocess.run(
        [
            "/usr/bin/python3",
            str(script_dir / "pd-runtime-preflight.py"),
            str(pd_contract_path),
            str(site_packages),
            str(topology_path),
            args.node_id,
        ],
        check=True,
        env=environment,
    )

    command = [
        "/usr/bin/python3",
        "-m",
        "sglang.launch_server",
        "--model-path",
        str(model_dir),
        "--tokenizer-path",
        str(model_dir),
        "--served-model-name",
        topology["served_model_name"],
        "--host",
        worker["api_address"],
        "--port",
        str(topology["worker_port"]),
        "--load-format",
        "safetensors",
        "--dtype",
        "bfloat16",
        "--context-length",
        "262144",
        "--tp-size",
        str(transport["tensor_parallel_size"]),
        "--mem-fraction-static",
        "0.82",
        "--max-running-requests",
        "1",
        "--max-total-tokens",
        "262144",
        "--chunked-prefill-size",
        "8192",
        "--max-prefill-tokens",
        "16384",
        "--schedule-policy",
        "fcfs",
        "--disable-radix-cache",
        "--disable-overlap-schedule",
        "--attention-backend",
        "triton",
        "--mamba-backend",
        "triton",
        "--sampling-backend",
        "pytorch",
        "--reasoning-parser",
        "qwen3",
        "--tool-call-parser",
        "qwen3_coder",
        "--random-seed",
        "62583",
        "--cuda-graph-max-bs-decode",
        "1",
        "--disable-prefill-cuda-graph",
        "--enable-cache-report",
        "--enable-metrics",
        "--log-level",
        log_level,
        "--disaggregation-mode",
        args.role,
        "--disaggregation-transfer-backend",
        topology["transfer_backend"],
        "--disaggregation-bootstrap-port",
        str(topology["bootstrap_port"]),
        "--num-reserved-decode-tokens",
        "512",
    ]

    if os.environ.get("APODEX_PRINT_COMMAND_ONLY") == "1":
        print(f"SGLANG_HOST_IP={shlex.quote(environment['SGLANG_HOST_IP'])}")
        print(f"MOONCAKE_PROTOCOL={environment['MOONCAKE_PROTOCOL']}")
        print(f"MC_FORCE_TCP={environment['MC_FORCE_TCP']}")
        print(f"NCCL_IB_DISABLE={environment['NCCL_IB_DISABLE']}")
        print(f"NCCL_SOCKET_IFNAME={environment['NCCL_SOCKET_IFNAME']}")
        print(f"GLOO_SOCKET_IFNAME={environment['GLOO_SOCKET_IFNAME']}")
        print(shlex.join(command))
        return
    if os.environ.get("APODEX_ALLOW_PD_BIND") != "1":
        fail("refusing a LAN-bound P/D worker without APODEX_ALLOW_PD_BIND=1")

    os.chdir(repo_root)
    os.execvpe(command[0], command, environment)


if __name__ == "__main__":
    main()
