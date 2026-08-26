#!/usr/bin/env python3
import argparse
import hashlib
import json
import pathlib
import subprocess
import tempfile
import time
import urllib.error
import urllib.request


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
    started = time.monotonic()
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
        "schema_version": 1,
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
        "endpoint_checks": reference["checks"],
    }
    atomic_json(args.receipt.resolve(), receipt)
    print(json.dumps(receipt, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
