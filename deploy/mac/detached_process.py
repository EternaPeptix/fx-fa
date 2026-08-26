#!/usr/bin/env python3
"""Run a headless macOS service with a verifiable PID identity and scoped log."""

import argparse
import datetime as dt
import json
import os
import pathlib
import signal
import subprocess
import sys
import tempfile
import time


SCHEMA_VERSION = 1


def fail(message: str) -> None:
    raise SystemExit(f"detached-process: {message}")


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
    temporary.chmod(0o600)
    temporary.replace(path)


def read_record(path: pathlib.Path) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        fail(f"PID record does not exist: {path}")
    except (OSError, json.JSONDecodeError) as error:
        fail(f"cannot read PID record {path}: {error}")
    if value.get("schema_version") != SCHEMA_VERSION or not isinstance(value.get("pid"), int):
        fail(f"invalid PID record: {path}")
    return value


def process_start(pid: int) -> str | None:
    try:
        result = subprocess.run(
            ["/bin/ps", "-p", str(pid), "-o", "lstart="],
            check=False,
            capture_output=True,
            text=True,
        )
    except OSError:
        return None
    if result.returncode != 0:
        return None
    value = result.stdout.strip()
    return value or None


def inspect_record(record: dict) -> dict:
    current_start = process_start(record["pid"])
    expected_start = record.get("process_start")
    live = current_start is not None and current_start == expected_start
    return {
        **record,
        "current_process_start": current_start,
        "status": "running" if live else "stale",
    }


def parse_environment(values: list[str]) -> tuple[dict[str, str], list[str]]:
    environment = dict(os.environ)
    selected: list[str] = []
    for value in values:
        key, separator, item = value.partition("=")
        if not separator or not key or "\x00" in key or "\x00" in item:
            fail(f"invalid environment assignment: {value!r}")
        environment[key] = item
        selected.append(key)
    return environment, sorted(set(selected))


def command_from_args(values: list[str]) -> list[str]:
    command = list(values)
    if command and command[0] == "--":
        command.pop(0)
    if not command:
        fail("start requires a command after --")
    executable = pathlib.Path(command[0])
    if executable.is_absolute() and (not executable.is_file() or not os.access(executable, os.X_OK)):
        fail(f"command is not executable: {executable}")
    return command


def start(args: argparse.Namespace) -> None:
    pid_file = args.pid_file.expanduser().resolve()
    log_file = args.log_file.expanduser().resolve()
    working_directory = args.working_directory.expanduser().resolve()
    if not working_directory.is_dir():
        fail(f"working directory does not exist: {working_directory}")

    if pid_file.exists():
        existing = inspect_record(read_record(pid_file))
        if existing["status"] == "running":
            fail(f"{args.name} is already running as PID {existing['pid']}")
        if not args.replace_stale:
            fail(f"stale PID record exists; inspect it or pass --replace-stale: {pid_file}")

    command = command_from_args(args.command)
    environment, environment_keys = parse_environment(args.env)
    log_file.parent.mkdir(parents=True, exist_ok=True)
    with log_file.open("a", encoding="utf-8") as log:
        log.write(
            f"\n[{dt.datetime.now(dt.timezone.utc).isoformat()}] "
            f"detached-process start name={args.name}\n"
        )
        log.flush()
        child = subprocess.Popen(
            command,
            cwd=working_directory,
            env=environment,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            close_fds=True,
        )

    deadline = time.monotonic() + args.startup_grace
    observed_start = None
    while time.monotonic() < deadline:
        if child.poll() is not None:
            fail(f"{args.name} exited during startup with code {child.returncode}; inspect {log_file}")
        observed_start = process_start(child.pid)
        if observed_start:
            break
        time.sleep(0.05)
    if observed_start is None:
        try:
            os.killpg(child.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        fail(f"could not capture process identity for PID {child.pid}")

    record = {
        "schema_version": SCHEMA_VERSION,
        "name": args.name,
        "pid": child.pid,
        "process_start": observed_start,
        "started_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "working_directory": str(working_directory),
        "log_file": str(log_file),
        "command": command,
        "environment_keys": environment_keys,
    }
    atomic_json(pid_file, record)
    print(json.dumps(inspect_record(record), indent=2, sort_keys=True))


def status(args: argparse.Namespace) -> None:
    record = inspect_record(read_record(args.pid_file.expanduser().resolve()))
    print(json.dumps(record, indent=2, sort_keys=True))
    if record["status"] != "running":
        raise SystemExit(3)


def stop(args: argparse.Namespace) -> None:
    pid_file = args.pid_file.expanduser().resolve()
    record = inspect_record(read_record(pid_file))
    if record["status"] != "running":
        fail(f"refusing to signal stale PID record for PID {record['pid']}")
    try:
        os.killpg(record["pid"], signal.SIGTERM)
    except ProcessLookupError:
        pass
    deadline = time.monotonic() + args.timeout
    while time.monotonic() < deadline and process_start(record["pid"]) == record["process_start"]:
        time.sleep(0.1)
    if process_start(record["pid"]) == record["process_start"]:
        fail(f"PID {record['pid']} did not stop within {args.timeout:.1f}s")
    stopped = {
        **record,
        "status": "stopped",
        "stopped_at": dt.datetime.now(dt.timezone.utc).isoformat(),
    }
    atomic_json(pid_file, stopped)
    print(json.dumps(stopped, indent=2, sort_keys=True))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="action", required=True)

    start_parser = subparsers.add_parser("start")
    start_parser.add_argument("--name", required=True)
    start_parser.add_argument("--pid-file", type=pathlib.Path, required=True)
    start_parser.add_argument("--log-file", type=pathlib.Path, required=True)
    start_parser.add_argument("--working-directory", type=pathlib.Path, required=True)
    start_parser.add_argument("--env", action="append", default=[])
    start_parser.add_argument("--startup-grace", type=float, default=2.0)
    start_parser.add_argument("--replace-stale", action="store_true")
    start_parser.add_argument("command", nargs=argparse.REMAINDER)
    start_parser.set_defaults(handler=start)

    status_parser = subparsers.add_parser("status")
    status_parser.add_argument("--pid-file", type=pathlib.Path, required=True)
    status_parser.set_defaults(handler=status)

    stop_parser = subparsers.add_parser("stop")
    stop_parser.add_argument("--pid-file", type=pathlib.Path, required=True)
    stop_parser.add_argument("--timeout", type=float, default=30.0)
    stop_parser.set_defaults(handler=stop)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if getattr(args, "startup_grace", 0.1) <= 0:
        fail("startup grace must be positive")
    if getattr(args, "timeout", 0.1) <= 0:
        fail("stop timeout must be positive")
    args.handler(args)


if __name__ == "__main__":
    main()
