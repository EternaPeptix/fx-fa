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
context_length = profile.get("advertised_max_tokens")
if not isinstance(context_length, int):
    fail("profile has no integer advertised context")
runtime_context = profile.get("text_config", {}).get("max_position_embeddings")
if not isinstance(runtime_context, int) or runtime_context < context_length:
    fail("profile model context is smaller than its advertised context")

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
    [sys.executable, str(script_dir / "runtime-preflight.py"), str(runtime_contract)],
    check=True,
    env=environment,
)
subprocess.run(
    [
        sys.executable,
        str(script_dir / "materialize-profile.py"),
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
resolved_config = json.loads((overlay_dir / "config.json").read_text(encoding="utf-8"))
resolved_tokenizer = json.loads((overlay_dir / "tokenizer_config.json").read_text(encoding="utf-8"))
if resolved_config.get("text_config", {}).get("max_position_embeddings") != runtime_context:
    fail("resolved model context differs from the selected profile")
if resolved_tokenizer.get("model_max_length") != context_length:
    fail("resolved tokenizer context differs from the selected profile")

bind_host = os.environ.get("APODEX_BIND_HOST", "127.0.0.1")
if bind_host != "127.0.0.1" and os.environ.get("APODEX_ALLOW_NONLOCAL_BIND") != "1":
    fail("refusing non-local bind without APODEX_ALLOW_NONLOCAL_BIND=1")
port = os.environ.get("APODEX_PORT", "18083")
served_model = f"apodex-1.1-mini-62583b-{profile_id}"
command = [
    sys.executable,
    "-m",
    "sglang.launch_server",
    "--model-path",
    str(overlay_dir),
    "--tokenizer-path",
    str(overlay_dir),
    "--served-model-name",
    served_model,
    "--host",
    bind_host,
    "--port",
    port,
    "--load-format",
    "safetensors",
    "--dtype",
    "bfloat16",
    "--context-length",
    str(context_length),
    "--tp-size",
    "1",
    "--mem-fraction-static",
    os.environ.get("APODEX_MEM_FRACTION_STATIC", "0.82"),
    "--max-running-requests",
    "1",
    "--max-total-tokens",
    str(context_length),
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
    "info",
]

if os.environ.get("APODEX_PRINT_COMMAND_ONLY") == "1":
    print(shlex.join(command))
    raise SystemExit(0)

os.chdir(repo_root)
os.execvpe(command[0], command, environment)
