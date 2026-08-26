#!/usr/bin/env python3
import json
import os
import pathlib
import runpy
import subprocess
import sys
import tempfile


ROOT = pathlib.Path(__file__).resolve().parents[1]
REVISION = "62583b464707ad58848bc2ab066747d8d5b02533"
MODEL_ID = "apodex/Apodex-1.1-mini"
NATIVE_CONTEXT = 262144


def fail(message: str) -> None:
    raise SystemExit(f"validate-deployment-contracts: {message}")


def load_json(relative: str) -> dict:
    return json.loads((ROOT / relative).read_text(encoding="utf-8"))


def require(condition: bool, message: str) -> None:
    if not condition:
        fail(message)


def require_text(relative: str, fragments: list[str]) -> None:
    text = (ROOT / relative).read_text(encoding="utf-8")
    for fragment in fragments:
        require(fragment in text, f"{relative} omits {fragment!r}")


spark = load_json("deploy/spark/reference-runtime.json")
mac = load_json("deploy/mac/reference-runtime.json")
for name, contract in (("spark", spark), ("mac", mac)):
    model = contract["model"]
    require(model["id"] == MODEL_ID, f"{name} model id drift")
    require(model["revision"] == REVISION, f"{name} model revision drift")
    require(model["native_context_tokens"] == NATIVE_CONTEXT, f"{name} native context drift")
    require(model["weight_tensor_count"] == 1811, f"{name} tensor count drift")
    require(model["native_mtp_tensor_count"] == 785, f"{name} MTP tensor count drift")

manifest_path = ROOT / "provenance/apodex-1.1-mini-62583b.sha256"
manifest_entries = {}
for line_number, raw_line in enumerate(manifest_path.read_text(encoding="utf-8").splitlines(), 1):
    parts = raw_line.split()
    require(len(parts) == 2, f"invalid checksum line {line_number}")
    digest, relative = parts
    require(len(digest) == 64 and all(c in "0123456789abcdef" for c in digest), f"invalid digest at line {line_number}")
    path = pathlib.PurePosixPath(relative)
    require(not path.is_absolute() and ".." not in path.parts, f"unsafe manifest path at line {line_number}")
    require(relative not in manifest_entries, f"duplicate manifest path: {relative}")
    manifest_entries[relative] = digest
require(len(manifest_entries) == 28, "checkpoint manifest must contain 28 unique files")
require("model-00015-of-00015.safetensors" in manifest_entries, "checkpoint manifest omits MTP shard")
require("tokenizer.json" in manifest_entries, "checkpoint manifest omits tokenizer")

lock = {}
for line_number, raw_line in enumerate((ROOT / mac["package_lock"]).read_text(encoding="utf-8").splitlines(), 1):
    line = raw_line.strip()
    if not line or line.startswith("#"):
        continue
    require(line.count("==") == 1, f"invalid Mac package lock line {line_number}")
    package, version = line.split("==", 1)
    require(package not in lock, f"duplicate Mac package: {package}")
    lock[package] = version
for package, version in mac["packages"].items():
    require(lock.get(package) == version, f"Mac package contract disagrees with lock: {package}")

require_text(
    "deploy/spark/launch-reference.sh",
    [
        "--context-length 262144",
        "--max-running-requests 1",
        "--disable-radix-cache",
        "--disable-overlap-schedule",
        "--tool-call-parser qwen3_coder",
    ],
)
mtp = spark["native_mtp_contract"]
require_text(
    "deploy/spark/launch-native-mtp.sh",
    [
        "--speculative-algorithm NEXTN",
        f"--speculative-num-steps {mtp['num_steps']}",
        f"--speculative-eagle-topk {mtp['eagle_topk']}",
        f"--speculative-num-draft-tokens {mtp['num_draft_tokens']}",
        "--disable-radix-cache",
        "--disable-overlap-schedule",
    ],
)
require_text(
    "deploy/mac/launch-reference.sh",
    [
        "--decode-concurrency 1",
        "--prompt-concurrency 1",
        "--prompt-cache-size 0",
        "--chat-template-args",
    ],
)
require_text(
    "deploy/spark/launch-yarn.py",
    [
        "APODEX_PROFILE_JSON",
        "APODEX_ALLOW_EXPERIMENTAL_PROFILE",
        'f"{profile_id}-v2"',
        'resolved_tokenizer.get("model_max_length")',
        "--context-length",
        "--max-total-tokens",
        "--disable-radix-cache",
        "--disable-overlap-schedule",
    ],
)
require_text(
    "deploy/mac/launch-yarn.py",
    [
        "APODEX_PROFILE_JSON",
        "APODEX_ALLOW_EXPERIMENTAL_PROFILE",
        'f"{profile_id}-v2"',
        "profile-runtime-preflight.py",
        "--prompt-cache-size",
        "mlx_lm.server",
    ],
)
require_text(
    "deploy/spark/fetch-checkpoint.sh",
    [
        "APODEX_SOURCE_BASE_URL",
        ".incomplete",
        "--continue-at -",
        "sha256sum",
    ],
)
require_text(
    "deploy/mac/serve-checkpoint.py",
    [
        "ThreadingHTTPServer",
        "Accept-Ranges",
        "Content-Range",
        "checkpoint manifest must contain exactly 28 files",
    ],
)
require_text(
    "deploy/mac/probe-context.py",
    [
        "target_prompt_tokens",
        "apply_chat_template",
        '"max_tokens": 1',
        'usage.get("prompt_tokens")',
    ],
)

benchmark = runpy.run_path(str(ROOT / "deploy/spark/bench-decode.py"))
prompts = benchmark["PROMPTS"]
require(benchmark["SUITE_VERSION"] == "apodex-decode-v1", "decode suite version drift")
require(len(prompts) == 8, "decode suite must contain exactly eight prompts")
require(len({prompt_id for prompt_id, _ in prompts}) == 8, "decode prompt ids must be unique")
require(all(prompt.strip() for _, prompt in prompts), "decode prompts cannot be empty")

profiles = sorted((ROOT / "profiles/apodex-1.1-mini").glob("*.json"))
require(len(profiles) == 5, "expected one native and four YaRN profiles")
for profile_path in profiles:
    profile = json.loads(profile_path.read_text(encoding="utf-8"))
    require(profile_path.stem == profile["id"], f"profile filename/id mismatch: {profile_path.name}")
    require(profile["advertised_max_tokens"] == profile["text_config"]["max_position_embeddings"], f"profile advertised/config mismatch: {profile['id']}")
    rope = profile["text_config"]["rope_parameters"]
    require(rope["mrope_section"] == [11, 11, 10], f"mRoPE section drift: {profile['id']}")
    require(rope["mrope_interleaved"] is True, f"mRoPE interleaving drift: {profile['id']}")
    if profile["id"] == "native-262k":
        require(rope["rope_type"] == "default", "native profile must use default RoPE")
        require(profile["advertised_max_tokens"] == NATIVE_CONTEXT, "native profile length drift")
    else:
        require(rope["rope_type"] == "yarn", f"YaRN profile type drift: {profile['id']}")
        require(rope["original_max_position_embeddings"] == NATIVE_CONTEXT, f"YaRN original context drift: {profile['id']}")
        require(profile["advertised_max_tokens"] <= NATIVE_CONTEXT * rope["factor"], f"YaRN profile exceeds scaled context: {profile['id']}")

sources = {entry["name"]: entry for entry in load_json("provenance/sources.json")["sources"]}
require(sources["Apodex-1.1-mini"]["revision"] == REVISION, "model provenance revision drift")
require(sources["mlx-lm"]["revision"] == "ed1fca4cef15a824c5f1702c80f70b4cffc8e4dd", "MLX-LM provenance drift")
require(sources["sglang"]["revision"] == "0b3bb0cbe31873994c9f989fddfe2f87ca839fdd", "SGLang provenance drift")

with tempfile.TemporaryDirectory(prefix="apodex-profile-test-") as temporary_value:
    temporary = pathlib.Path(temporary_value)
    source = temporary / REVISION
    source.mkdir()
    fixture_config = {
        "model_type": "qwen3_5_moe",
        "text_config": {
            "max_position_embeddings": NATIVE_CONTEXT,
            "preserved_fixture_field": "yes",
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 10000000,
                "mrope_interleaved": True,
                "mrope_section": [11, 11, 10],
            },
        },
    }
    for relative in manifest_entries:
        fixture_file = source / relative
        fixture_file.parent.mkdir(parents=True, exist_ok=True)
        if relative == "config.json":
            fixture_file.write_text(json.dumps(fixture_config), encoding="utf-8")
        elif relative == "tokenizer_config.json":
            fixture_file.write_text(
                json.dumps({"model_max_length": NATIVE_CONTEXT, "preserved_tokenizer_field": "yes"}),
                encoding="utf-8",
            )
        else:
            fixture_file.write_bytes(b"fixture")
    profile_path = ROOT / "profiles/apodex-1.1-mini/yarn-524k.json"
    destination = temporary / "overlay" / "yarn-524k"
    materialize_command = [
        sys.executable,
        str(ROOT / "deploy/spark/materialize-profile.py"),
        "--source",
        str(source),
        "--profile",
        str(profile_path),
        "--checkpoint-manifest",
        str(manifest_path),
        "--destination",
        str(destination),
    ]
    subprocess.run(materialize_command, check=True, capture_output=True, text=True)
    subprocess.run(materialize_command, check=True, capture_output=True, text=True)
    overlay_config = json.loads((destination / "config.json").read_text(encoding="utf-8"))
    overlay_text = overlay_config["text_config"]
    overlay_tokenizer = json.loads((destination / "tokenizer_config.json").read_text(encoding="utf-8"))
    overlay_receipt = json.loads((destination / "APODEX_PROFILE_RECEIPT.json").read_text(encoding="utf-8"))
    require(overlay_text["preserved_fixture_field"] == "yes", "YaRN overlay dropped base text config")
    require(overlay_text["max_position_embeddings"] == 524288, "YaRN overlay context mismatch")
    require(overlay_text["rope_parameters"]["factor"] == 2.0, "YaRN overlay factor mismatch")
    require(overlay_tokenizer["preserved_tokenizer_field"] == "yes", "YaRN overlay dropped tokenizer config")
    require(overlay_tokenizer["model_max_length"] == 524288, "YaRN tokenizer context mismatch")
    require(overlay_receipt["schema_version"] == 2, "YaRN overlay receipt schema drift")
    require(os.path.samefile(destination / "tokenizer.json", source / "tokenizer.json"), "YaRN overlay did not link checkpoint files")

executables = [
    "deploy/mac/checkpoint-preflight.sh",
    "deploy/mac/launch-reference.sh",
    "deploy/mac/launch-yarn.py",
    "deploy/mac/launch-yarn.sh",
    "deploy/mac/probe-context.py",
    "deploy/mac/profile-runtime-preflight.py",
    "deploy/mac/probe-reference.py",
    "deploy/mac/runtime-preflight.py",
    "deploy/mac/serve-checkpoint.py",
    "deploy/spark/bench-decode.py",
    "deploy/spark/checkpoint-preflight.sh",
    "deploy/spark/compare-decode.py",
    "deploy/spark/fetch-checkpoint.sh",
    "deploy/spark/launch-yarn.py",
    "deploy/spark/launch-native-mtp.sh",
    "deploy/spark/launch-reference.sh",
    "deploy/spark/materialize-profile.py",
    "deploy/spark/probe-reference.py",
    "deploy/spark/runtime-preflight.py",
]
for relative in executables:
    require(os.access(ROOT / relative, os.X_OK), f"deployment helper is not executable: {relative}")

print(
    "validate-deployment-contracts: "
    f"checkpoint_files={len(manifest_entries)} profiles={len(profiles)} "
    f"decode_prompts={len(prompts)} status=OK"
)
