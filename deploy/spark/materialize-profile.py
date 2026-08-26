#!/usr/bin/env python3
import argparse
import hashlib
import json
import os
import pathlib
import shutil
import tempfile


NATIVE_CONTEXT = 262144
REVISION = "62583b464707ad58848bc2ab066747d8d5b02533"


def fail(message: str) -> None:
    raise SystemExit(f"materialize-profile: {message}")


def digest_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def canonical_json(value: dict) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True) + "\n").encode("utf-8")


def manifest_files(path: pathlib.Path) -> list[str]:
    files = []
    for line_number, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        fields = raw_line.split()
        if len(fields) != 2:
            fail(f"invalid checkpoint manifest line {line_number}")
        relative = fields[1]
        candidate = pathlib.PurePosixPath(relative)
        if candidate.is_absolute() or ".." in candidate.parts:
            fail(f"unsafe checkpoint manifest path at line {line_number}")
        files.append(relative)
    if len(files) != 28 or len(set(files)) != 28:
        fail("checkpoint manifest must contain 28 unique paths")
    return files


def resolved_config(source: pathlib.Path, profile: dict) -> dict:
    config = json.loads((source / "config.json").read_text(encoding="utf-8"))
    text_config = config.get("text_config")
    if not isinstance(text_config, dict):
        fail("source config has no text_config")
    if text_config.get("max_position_embeddings") != NATIVE_CONTEXT:
        fail("source config is not the native 262,144-token checkpoint")
    source_rope = text_config.get("rope_parameters", {})
    if source_rope.get("rope_type") != "default":
        fail("source config does not use native RoPE")

    overlay = profile.get("text_config")
    if not isinstance(overlay, dict):
        fail("profile has no text_config overlay")
    patched_text = dict(text_config)
    patched_text.update(overlay)
    config["text_config"] = patched_text
    return config


def resolved_tokenizer_config(source: pathlib.Path, profile: dict) -> dict:
    tokenizer_config = json.loads((source / "tokenizer_config.json").read_text(encoding="utf-8"))
    if tokenizer_config.get("model_max_length") != NATIVE_CONTEXT:
        fail("source tokenizer config is not pinned to the native context")
    tokenizer_config["model_max_length"] = profile["advertised_max_tokens"]
    return tokenizer_config


def expected_receipt(
    source: pathlib.Path,
    profile_path: pathlib.Path,
    profile: dict,
    config_bytes: bytes,
    tokenizer_config_bytes: bytes,
) -> dict:
    return {
        "schema_version": 2,
        "source_model_dir": str(source),
        "source_revision": REVISION,
        "profile_id": profile["id"],
        "profile_sha256": digest_bytes(profile_path.read_bytes()),
        "base_config_sha256": digest_bytes((source / "config.json").read_bytes()),
        "resolved_config_sha256": digest_bytes(config_bytes),
        "base_tokenizer_config_sha256": digest_bytes((source / "tokenizer_config.json").read_bytes()),
        "resolved_tokenizer_config_sha256": digest_bytes(tokenizer_config_bytes),
        "advertised_max_tokens": profile["advertised_max_tokens"],
        "experimental": profile["experimental"],
    }


def validate_profile(profile_path: pathlib.Path, profile: dict) -> None:
    if profile_path.stem != profile.get("id"):
        fail("profile filename and id differ")
    if profile.get("status") not in ("candidate", "experimental"):
        fail("only candidate or experimental YaRN profiles may be materialized")
    if profile.get("experimental") != (profile.get("status") == "experimental"):
        fail("profile status and experimental flag disagree")
    advertised = profile.get("advertised_max_tokens")
    overlay = profile.get("text_config", {})
    runtime_max = overlay.get("max_position_embeddings")
    rope = overlay.get("rope_parameters", {})
    if not isinstance(advertised, int) or not isinstance(runtime_max, int):
        fail("profile context fields must be integers")
    if advertised <= NATIVE_CONTEXT:
        fail("YaRN profile must exceed native context")
    if rope.get("rope_type") != "yarn":
        fail("profile does not select YaRN")
    if rope.get("original_max_position_embeddings") != NATIVE_CONTEXT:
        fail("profile original context is not native context")
    factor = rope.get("factor")
    if not isinstance(factor, (int, float)) or factor <= 1:
        fail("profile has an invalid YaRN factor")
    scaled_max = NATIVE_CONTEXT * factor
    if not float(scaled_max).is_integer() or runtime_max != int(scaled_max):
        fail("profile model context must equal the exact YaRN scale")
    if advertised > runtime_max:
        fail("profile advertises beyond its YaRN scale")
    materialization_version = profile.get("materialization_version", 2)
    if materialization_version not in (2, 3):
        fail("profile has an unsupported materialization version")
    if rope.get("mrope_section") != [11, 11, 10] or rope.get("mrope_interleaved") is not True:
        fail("profile changes the checkpoint mRoPE topology")


def validate_existing(
    destination: pathlib.Path,
    source: pathlib.Path,
    expected_files: list[str],
    receipt: dict,
    config_bytes: bytes,
    tokenizer_config_bytes: bytes,
) -> None:
    receipt_path = destination / "APODEX_PROFILE_RECEIPT.json"
    if not receipt_path.is_file():
        fail(f"existing destination has no receipt: {destination}")
    observed_receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    if observed_receipt != receipt:
        fail(f"existing destination receipt differs: {destination}")
    if (destination / "config.json").read_bytes() != config_bytes:
        fail(f"existing destination config differs: {destination}")
    if (destination / "tokenizer_config.json").read_bytes() != tokenizer_config_bytes:
        fail(f"existing destination tokenizer config differs: {destination}")
    for relative in expected_files:
        if relative in ("config.json", "tokenizer_config.json"):
            continue
        destination_file = destination / relative
        source_file = source / relative
        if not destination_file.exists() or not os.path.samefile(destination_file, source_file):
            fail(f"existing overlay link differs: {relative}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Materialize an immutable Apodex YaRN config overlay")
    parser.add_argument("--source", type=pathlib.Path, required=True)
    parser.add_argument("--profile", type=pathlib.Path, required=True)
    parser.add_argument("--checkpoint-manifest", type=pathlib.Path, required=True)
    parser.add_argument("--destination", type=pathlib.Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source = args.source.resolve()
    profile_path = args.profile.resolve()
    manifest_path = args.checkpoint_manifest.resolve()
    destination = args.destination.resolve()
    if not source.is_dir():
        fail(f"source directory does not exist: {source}")
    if source.name != REVISION:
        fail("source directory basename is not the pinned revision")
    if destination == source or source in destination.parents:
        fail("destination cannot be the source or a child of the source")

    profile = json.loads(profile_path.read_text(encoding="utf-8"))
    validate_profile(profile_path, profile)
    expected_files = manifest_files(manifest_path)
    for relative in expected_files:
        if not (source / relative).is_file():
            fail(f"source checkpoint file is missing: {relative}")

    config = resolved_config(source, profile)
    config_bytes = canonical_json(config)
    tokenizer_config = resolved_tokenizer_config(source, profile)
    tokenizer_config_bytes = canonical_json(tokenizer_config)
    receipt = expected_receipt(
        source,
        profile_path,
        profile,
        config_bytes,
        tokenizer_config_bytes,
    )
    if destination.exists():
        validate_existing(
            destination,
            source,
            expected_files,
            receipt,
            config_bytes,
            tokenizer_config_bytes,
        )
        print(
            f"materialize-profile: profile={profile['id']} context={profile['advertised_max_tokens']} "
            f"destination={destination} status=REUSED"
        )
        return

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = pathlib.Path(tempfile.mkdtemp(prefix=destination.name + ".", dir=destination.parent))
    try:
        (temporary / "config.json").write_bytes(config_bytes)
        (temporary / "tokenizer_config.json").write_bytes(tokenizer_config_bytes)
        for relative in expected_files:
            if relative in ("config.json", "tokenizer_config.json"):
                continue
            source_file = source / relative
            destination_file = temporary / relative
            destination_file.parent.mkdir(parents=True, exist_ok=True)
            destination_file.symlink_to(os.path.relpath(source_file, destination_file.parent))
        (temporary / "APODEX_PROFILE_RECEIPT.json").write_bytes(canonical_json(receipt))
        temporary.replace(destination)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise

    validate_existing(
        destination,
        source,
        expected_files,
        receipt,
        config_bytes,
        tokenizer_config_bytes,
    )
    print(
        f"materialize-profile: profile={profile['id']} context={profile['advertised_max_tokens']} "
        f"destination={destination} status=CREATED"
    )


if __name__ == "__main__":
    main()
