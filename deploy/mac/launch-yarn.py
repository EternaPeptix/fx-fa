#!/usr/bin/env python3
import json
import os
import pathlib
import shlex
import subprocess
import sys


def fail(message: str) -> None:
    raise SystemExit(f"launch-yarn: {message}")


script_dir = pathlib.Path(__file__).resolve().parent
repo_root = script_dir.parents[1]
model_dir_value = os.environ.get("APODEX_MODEL_DIR")
profile_value = os.environ.get("APODEX_PROFILE_JSON")
if not model_dir_value:
    fail("set APODEX_MODEL_DIR to the pinned checkpoint directory")
if not profile_value:
    fail("set APODEX_PROFILE_JSON to an explicit checked-in YaRN profile")

model_dir = pathlib.Path(model_dir_value).resolve()
profile_path = pathlib.Path(profile_value).resolve()
profile = json.loads(profile_path.read_text(encoding="utf-8"))
profile_id = profile.get("id")
if profile.get("experimental") and os.environ.get("APODEX_ALLOW_EXPERIMENTAL_PROFILE") != "1":
    fail("experimental profile requires APODEX_ALLOW_EXPERIMENTAL_PROFILE=1")
if profile.get("status") not in ("candidate", "experimental"):
    fail("profile is not a YaRN candidate")

materialization_version = profile.get("materialization_version", 2)
if materialization_version not in (2, 3):
    fail("profile has an unsupported materialization version")
overlay_default = (
    model_dir.parent / "profiles" / model_dir.name / f"{profile_id}-v{materialization_version}"
)
overlay_dir = pathlib.Path(os.environ.get("APODEX_PROFILE_DIR", str(overlay_default))).resolve()
manifest_path = repo_root / "provenance/apodex-1.1-mini-62583b.sha256"
runtime_contract = pathlib.Path(
    os.environ.get("APODEX_RUNTIME_CONTRACT", str(script_dir / "reference-runtime.json"))
).resolve()

environment = dict(os.environ)
environment["APODEX_MODEL_DIR"] = str(model_dir)
subprocess.run([str(script_dir / "checkpoint-preflight.sh")], check=True, env=environment)
subprocess.run(
    [sys.executable, str(script_dir / "runtime-preflight.py"), str(runtime_contract), str(model_dir)],
    check=True,
    env=environment,
)
subprocess.run(
    [
        sys.executable,
        str(repo_root / "deploy/spark/materialize-profile.py"),
        "--source",
        str(model_dir),
        "--profile",
        str(profile_path),
        "--checkpoint-manifest",
        str(manifest_path),
        "--destination",
        str(overlay_dir),
    ],
    check=True,
    env=environment,
)
subprocess.run(
    [sys.executable, str(script_dir / "profile-runtime-preflight.py"), str(profile_path), str(overlay_dir)],
    check=True,
    env=environment,
)

bind_host = os.environ.get("APODEX_BIND_HOST", "127.0.0.1")
if bind_host != "127.0.0.1" and os.environ.get("APODEX_ALLOW_NONLOCAL_BIND") != "1":
    fail("refusing non-local bind without APODEX_ALLOW_NONLOCAL_BIND=1")
port = os.environ.get("APODEX_PORT", "18084")
command = [
    sys.executable,
    "-m",
    "mlx_lm.server",
    "--model",
    str(overlay_dir),
    "--host",
    bind_host,
    "--port",
    port,
    "--allowed-origins",
    "http://127.0.0.1,http://localhost",
    "--temp",
    "0",
    "--top-p",
    "1",
    "--top-k",
    "0",
    "--min-p",
    "0",
    "--max-tokens",
    "4096",
    "--chat-template-args",
    '{"enable_thinking":false,"identity_mode":"fallback"}',
    "--decode-concurrency",
    "1",
    "--prompt-concurrency",
    "1",
    "--prefill-step-size",
    "2048",
    "--prompt-cache-size",
    "0",
    "--log-level",
    "INFO",
]

if os.environ.get("APODEX_PRINT_COMMAND_ONLY") == "1":
    print(shlex.join(command))
    raise SystemExit(0)

os.chdir(repo_root)
environment["TOKENIZERS_PARALLELISM"] = "false"
os.execvpe(command[0], command, environment)
