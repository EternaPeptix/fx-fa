#!/usr/bin/env python3
import json
import os
import pathlib
import shlex
import subprocess


def fail(message: str) -> None:
    raise SystemExit(f"launch-pd-router: {message}")


def main() -> None:
    script_dir = pathlib.Path(__file__).resolve().parent
    topology_path = pathlib.Path(
        os.environ.get("APODEX_PD_TOPOLOGY", str(script_dir / "pd-topology.json"))
    ).resolve()
    contract_path = pathlib.Path(
        os.environ.get("APODEX_PD_RUNTIME_CONTRACT", str(script_dir / "pd-runtime.json"))
    ).resolve()
    topology = json.loads(topology_path.read_text(encoding="utf-8"))
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    site_packages = pathlib.Path(contract["python"]["site_packages"]).resolve()
    runtime_root = site_packages.parent
    library_dir = runtime_root / contract["vendored_debs"]["liburing2"]["library_dir"]
    router = topology["router"]

    environment = os.environ.copy()
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    environment["PYTHONPATH"] = str(site_packages)
    environment["LD_LIBRARY_PATH"] = str(library_dir)
    subprocess.run(
        [
            "/usr/bin/python3",
            str(script_dir / "pd-runtime-preflight.py"),
            str(contract_path),
            str(site_packages),
            str(topology_path),
            router["node_id"],
        ],
        check=True,
        env=environment,
    )

    command = [
        "/usr/bin/python3",
        "-m",
        "sglang_router.launch_router",
        "--pd-disaggregation",
    ]
    for worker in topology["workers"]:
        url = f"http://{worker['api_address']}:{topology['worker_port']}"
        if worker["role"] == "prefill":
            command.extend(["--prefill", url, str(topology["bootstrap_port"])])
        elif worker["role"] == "decode":
            command.extend(["--decode", url])
        else:
            fail(f"unsupported worker role: {worker['role']}")
    command.extend(
        [
            "--host",
            router["bind_address"],
            "--port",
            str(router["port"]),
            "--policy",
            router["policy"],
            "--prefill-policy",
            router["prefill_policy"],
            "--decode-policy",
            router["decode_policy"],
            "--max-concurrent-requests",
            str(router["max_concurrent_requests"]),
            "--worker-startup-timeout-secs",
            "1800",
            "--worker-startup-check-interval",
            "5",
            "--log-level",
            "info",
            "--json-log",
        ]
    )

    if os.environ.get("APODEX_PRINT_COMMAND_ONLY") == "1":
        print(shlex.join(command))
        return
    if os.environ.get("APODEX_ALLOW_PD_BIND") != "1":
        fail("refusing a LAN-bound P/D router without APODEX_ALLOW_PD_BIND=1")
    os.execvpe(command[0], command, environment)


if __name__ == "__main__":
    main()
