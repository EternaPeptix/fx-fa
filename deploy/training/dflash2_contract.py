#!/usr/bin/env python3
"""Dependency-free contract validation for the Apodex DFlash2 lane."""

from __future__ import annotations

import hashlib
import json
import math
import pathlib
import re
from typing import Any


CONTRACT_ID = "apodex-dflash2-v1"
DATASET_SCHEMA = "apodex-dflash2-regenerated-v1"
DATASET_MANIFEST_SCHEMA = "apodex-dflash2-dataset-manifest-v1"
RUNTIME_RECEIPT_SCHEMA = "apodex-dflash2-runtime-probe-v2"
RUNTIME_ARTIFACT_SCHEMA = "apodex-dflash2-runtime-artifact-v1"
HARNESS_BUNDLE_SCHEMA = "apodex-dflash2-harness-bundle-v1"
MODEL_ID = "apodex/Apodex-1.1-mini"
MODEL_REVISION = "62583b464707ad58848bc2ab066747d8d5b02533"
MODEL_ARCHITECTURE = "Qwen3_5MoeForConditionalGeneration"
NEMO_AUTOMODEL_REVISION = "6a61cc4186fa75fecc3a59df0c8a268664ae64e0"
HARNESS_BUNDLE_FILES = (
    "deploy/training/Dockerfile.dflash2",
    "deploy/training/apodex-dflash2.yaml",
    "deploy/training/apodex_dflash2_recipe.py",
    "deploy/training/bench-native-mtp-collective.py",
    "deploy/training/build-dflash2-runtime.sh",
    "deploy/training/compare-dflash2-rank-receipts.py",
    "deploy/training/dflash2_contract.py",
    "deploy/training/dflash2_tokenization.py",
    "deploy/training/export-dflash2-runtime.py",
    "deploy/training/generate-dflash2-data.py",
    "deploy/training/import-dflash2-runtime.py",
    "deploy/training/launch-dflash2-rank.py",
    "deploy/training/mtp_contract.py",
    "deploy/training/native-mtp-topology-v1.json",
    "deploy/training/preflight-dflash2.py",
    "deploy/training/probe-dflash2-runtime.py",
    "deploy/training/run-dflash2-rank.py",
    "deploy/training/select-dflash2-prompts.py",
    "deploy/training/training_cluster.py",
    "deploy/training/validate-dflash2-checkpoint.py",
    "deploy/training/validate-dflash2-data.py",
    "training/apodex-dflash2-v1.json",
)


def fail(message: str) -> None:
    raise SystemExit(f"dflash2-contract: {message}")


def load_json(path: pathlib.Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        fail(f"cannot read {label} {path}: {exc}")
    if not isinstance(value, dict):
        fail(f"{label} must be a JSON object: {path}")
    return value


def sha256_file(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError as exc:
        fail(f"cannot hash {path}: {exc}")
    return digest.hexdigest()


def validate_contract(contract: dict[str, Any]) -> None:
    if contract.get("schema_version") != 1 or contract.get("id") != CONTRACT_ID:
        fail("wrong DFlash2 contract identity")
    if contract.get("status") != "production_training_approved":
        fail("DFlash2 production training is not approved")
    target = contract.get("target")
    if not isinstance(target, dict):
        fail("contract omits target")
    if target.get("model_id") != MODEL_ID or target.get("revision") != MODEL_REVISION:
        fail("target identity drift")
    if target.get("architecture") != MODEL_ARCHITECTURE:
        fail("target architecture drift")
    if target.get("hidden_size") != 2048 or target.get("vocab_size") != 248320:
        fail("target dimensions drift")
    implementation = contract.get("implementation")
    if not isinstance(implementation, dict):
        fail("contract omits implementation")
    if implementation.get("algorithm") != "DFlash2":
        fail("algorithm must be DFlash2")
    if implementation.get("source_revision") != NEMO_AUTOMODEL_REVISION:
        fail("NeMo AutoModel source revision drift")
    if not implementation.get("upstream_qwen_registry_workaround"):
        fail("Qwen registry workaround must remain explicit")
    draft = contract.get("draft")
    if not isinstance(draft, dict):
        fail("contract omits draft")
    expected = {
        "architecture": "Qwen3DFlash2DraftModel",
        "num_hidden_layers": 5,
        "hidden_size": 2048,
        "intermediate_size": 4096,
        "num_attention_heads": 16,
        "num_key_value_heads": 4,
        "head_dim": 128,
        "target_layer_ids": [1, 10, 19, 28, 37],
        "block_size": 8,
        "mask_token_id": 248070,
        "sliding_window": 2048,
        "is_causal": False,
        "conv_kernel_size": 2,
        "conv_group_size": 16,
        "selector_rank": 256,
        "selector_top_k": 16,
        "parameter_count": 337487104,
        "state_key_count": 81,
        "state_schema_sha256": "e6fedc82ada3837518afc1e84705dd59fa0a75a13050314543d6328b64e9a73f",
    }
    for key, value in expected.items():
        if draft.get(key) != value:
            fail(f"draft field drift: {key}")
    token_ids = target.get("token_ids")
    if not isinstance(token_ids, dict):
        fail("contract omits target token IDs")
    mask_id = draft["mask_token_id"]
    eos_ids = token_ids.get("eos")
    if mask_id in (token_ids.get("pad"), *(eos_ids if isinstance(eos_ids, list) else [])):
        fail("DFlash2 mask token collides with pad or EOS")
    if not token_ids.get("reserved_start") <= mask_id <= token_ids.get("reserved_end"):
        fail("DFlash2 mask token is outside the reserved range")
    dataset = contract.get("dataset")
    if not isinstance(dataset, dict) or dataset.get("schema") != DATASET_SCHEMA:
        fail("dataset contract drift")
    if dataset.get("prompt_source_file") != "data/train-00000-of-00006.parquet":
        fail("prompt source file drift")
    source_digest = dataset.get("prompt_source_file_sha256")
    if not isinstance(source_digest, str) or len(source_digest) != 64:
        fail("prompt source file digest drift")
    if not dataset.get("target_regenerated_responses") or dataset.get("thinking") is not False:
        fail("dataset must use non-thinking target-regenerated responses")
    if dataset.get("chat_template_kwargs") != {"enable_thinking": False}:
        fail("dataset must pin non-thinking chat templating")
    if dataset.get("maximum_target_response_tokens") != 512:
        fail("target response token bound drift")
    if dataset.get("response_template_overhead_tokens") != 16:
        fail("response template overhead drift")
    if dataset.get("maximum_sequence_tokens") != 2048 or dataset.get("reject_sequence_truncation") is not True:
        fail("dataset sequence truncation contract drift")
    training = contract.get("training")
    if not isinstance(training, dict) or training.get("world_size") != 5:
        fail("training must use exactly five Spark ranks")
    if training.get("strategy") != "one_frozen_target_replica_per_spark_ddp_drafter_only":
        fail("training strategy drift")
    if training.get("checkpoint_storage") != "complete_rank_local_copy_via_singleton_process_group":
        fail("checkpoint storage strategy drift")
    runtime = contract.get("runtime")
    if not isinstance(runtime, dict):
        fail("contract omits runtime")
    if runtime.get("image_identity") != "artifact_archive_and_canonical_config_rootfs_v1":
        fail("runtime image identity strategy drift")


def load_contract(path: pathlib.Path) -> dict[str, Any]:
    contract = load_json(path, "DFlash2 contract")
    validate_contract(contract)
    return contract


def validate_model_metadata(model_dir: pathlib.Path, contract: dict[str, Any]) -> dict[str, Any]:
    if not model_dir.is_dir():
        fail(f"model directory does not exist: {model_dir}")
    target = contract["target"]
    metadata = target.get("metadata_files")
    if not isinstance(metadata, dict) or not metadata:
        fail("contract omits target metadata hashes")
    for name, expected_digest in metadata.items():
        path = model_dir / name
        if not path.is_file():
            fail(f"model directory omits {name}")
        if sha256_file(path) != expected_digest:
            fail(f"target metadata digest mismatch: {name}")
    config = load_json(model_dir / "config.json", "target config")
    if config.get("architectures") != [MODEL_ARCHITECTURE]:
        fail("deployed target architecture mismatch")
    text = config.get("text_config")
    if not isinstance(text, dict):
        fail("target config omits text_config")
    dimension_checks = {
        "hidden_size": 2048,
        "vocab_size": 248320,
        "num_hidden_layers": 40,
        "num_experts": 256,
        "num_experts_per_tok": 8,
        "max_position_embeddings": 262144,
    }
    for key, expected in dimension_checks.items():
        if text.get(key) != expected:
            fail(f"deployed target config drift: text_config.{key}")
    tokenizer = load_json(model_dir / "tokenizer.json", "target tokenizer")
    model_vocab = tokenizer.get("model", {}).get("vocab")
    added_tokens = tokenizer.get("added_tokens")
    if not isinstance(model_vocab, dict) or not isinstance(added_tokens, list):
        fail("tokenizer vocabulary structure drift")
    occupied_ids = set(model_vocab.values())
    for row in added_tokens:
        if not isinstance(row, dict) or not isinstance(row.get("id"), int):
            fail("tokenizer added-token structure drift")
        occupied_ids.add(row["id"])
    mask_id = contract["draft"]["mask_token_id"]
    if mask_id in occupied_ids:
        fail("DFlash2 mask token is assigned by the deployed tokenizer")
    if max(occupied_ids) != target["token_ids"]["highest_assigned"]:
        fail("deployed tokenizer highest assigned ID drift")
    return config


def canonical_json_sha256(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def image_content_descriptor(image: dict[str, Any]) -> dict[str, Any]:
    """Return fields that are stable across Docker's classic and containerd stores."""
    config = image.get("Config")
    rootfs = image.get("RootFS")
    if not isinstance(config, dict):
        fail("Docker image omits Config")
    if not isinstance(rootfs, dict) or rootfs.get("Type") != "layers":
        fail("Docker image omits a layered RootFS")
    layers = rootfs.get("Layers")
    if (
        not isinstance(layers, list)
        or not layers
        or not all(isinstance(layer, str) and re.fullmatch(r"sha256:[0-9a-f]{64}", layer) for layer in layers)
    ):
        fail("Docker image RootFS layer inventory drift")
    created = image.get("Created")
    if not isinstance(created, str) or not created:
        fail("Docker image omits Created")
    if image.get("Architecture") != "arm64" or image.get("Os") != "linux":
        fail("Docker image platform drift")
    return {
        "architecture": image["Architecture"],
        "config": config,
        "created": created,
        "os": image["Os"],
        "rootfs": {"layers": layers, "type": rootfs["Type"]},
    }


def validate_runtime_image(
    image: dict[str, Any],
    artifact: dict[str, Any],
    contract: dict[str, Any],
) -> str:
    """Validate one engine-local image against a portable runtime artifact."""
    image_id = image.get("Id")
    if not isinstance(image_id, str) or not re.fullmatch(r"sha256:[0-9a-f]{64}", image_id):
        fail("Docker image omits an engine-local ID")
    artifact_image = artifact.get("image")
    if not isinstance(artifact_image, dict):
        fail("runtime artifact omits image identity")
    descriptor = image_content_descriptor(image)
    if descriptor != artifact_image.get("content"):
        fail("Docker image canonical content drift")
    if canonical_json_sha256(descriptor) != artifact_image.get("content_sha256"):
        fail("Docker image canonical content digest drift")
    labels = descriptor["config"].get("Labels")
    expected_labels = {
        "ai.apodex.nemo-automodel.revision": NEMO_AUTOMODEL_REVISION,
        "ai.apodex.base-image.id": contract["runtime"]["base_image_id"],
        "ai.apodex.harness.revision": artifact["build_harness_revision"],
    }
    if not isinstance(labels, dict):
        fail("Docker image omits provenance labels")
    for key, expected in expected_labels.items():
        if labels.get(key) != expected:
            fail(f"Docker image label drift: {key}")
    return image_id


def validate_runtime_artifact(
    path: pathlib.Path,
    contract_path: pathlib.Path,
    harness_revision: str,
    *,
    archive_path: pathlib.Path | None = None,
) -> dict[str, Any]:
    artifact = load_json(path, "DFlash2 runtime artifact")
    contract = load_contract(contract_path)
    if artifact.get("schema_version") != 1 or artifact.get("schema") != RUNTIME_ARTIFACT_SCHEMA:
        fail("runtime artifact identity drift")
    expected_content = artifact.get("content_sha256")
    content = dict(artifact)
    content.pop("content_sha256", None)
    if expected_content != canonical_json_sha256(content):
        fail("runtime artifact content digest drift")
    if artifact.get("harness_revision") != harness_revision or not re.fullmatch(
        r"[0-9a-f]{40}", harness_revision
    ):
        fail("runtime artifact operational harness revision drift")
    build_revision = artifact.get("build_harness_revision")
    if not isinstance(build_revision, str) or not re.fullmatch(r"[0-9a-f]{40}", build_revision):
        fail("runtime artifact build harness revision drift")
    expected_contract = {"id": contract["id"], "sha256": sha256_file(contract_path)}
    if artifact.get("contract") != expected_contract:
        fail("runtime artifact contract drift")
    image = artifact.get("image")
    if not isinstance(image, dict) or image.get("tag") != contract["runtime"]["image_tag"]:
        fail("runtime artifact image tag drift")
    source_id = image.get("source_engine_image_id")
    if not isinstance(source_id, str) or not re.fullmatch(r"sha256:[0-9a-f]{64}", source_id):
        fail("runtime artifact source engine image ID drift")
    archive_config_sha256 = image.get("archive_config_sha256")
    if not isinstance(archive_config_sha256, str) or not re.fullmatch(
        r"[0-9a-f]{64}", archive_config_sha256
    ):
        fail("runtime artifact archive config digest drift")
    descriptor = image.get("content")
    if not isinstance(descriptor, dict) or canonical_json_sha256(descriptor) != image.get("content_sha256"):
        fail("runtime artifact image content drift")
    descriptor_rootfs = descriptor.get("rootfs")
    source_image = {
        "Id": source_id,
        "Config": descriptor.get("config"),
        "RootFS": {
            "Type": descriptor_rootfs.get("type") if isinstance(descriptor_rootfs, dict) else None,
            "Layers": descriptor_rootfs.get("layers") if isinstance(descriptor_rootfs, dict) else None,
        },
        "Created": descriptor.get("created"),
        "Architecture": descriptor.get("architecture"),
        "Os": descriptor.get("os"),
    }
    validate_runtime_image(source_image, artifact, contract)
    archive = artifact.get("archive")
    if not isinstance(archive, dict):
        fail("runtime artifact omits archive identity")
    if not isinstance(archive.get("file"), str) or pathlib.PurePosixPath(archive["file"]).name != archive["file"]:
        fail("runtime artifact archive filename drift")
    if not isinstance(archive.get("bytes"), int) or isinstance(archive.get("bytes"), bool) or archive["bytes"] <= 0:
        fail("runtime artifact archive size drift")
    if not isinstance(archive.get("sha256"), str) or not re.fullmatch(r"[0-9a-f]{64}", archive["sha256"]):
        fail("runtime artifact archive digest drift")
    if archive_path is not None:
        archive_path = archive_path.expanduser().resolve()
        if (
            not archive_path.is_file()
            or archive_path.name != archive["file"]
            or archive_path.stat().st_size != archive["bytes"]
            or sha256_file(archive_path) != archive["sha256"]
        ):
            fail("runtime artifact archive file drift")
    return artifact


def validate_harness_bundle(repo_root: pathlib.Path, harness_revision: str) -> dict[str, Any] | None:
    """Validate a Git checkout or every file in a packaged deployment bundle."""
    repo_root = repo_root.expanduser().resolve()
    if (repo_root / ".git").exists():
        return None
    revision_path = repo_root / "APODEX_HARNESS_REVISION"
    try:
        deployed_revision = revision_path.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeDecodeError) as exc:
        fail(f"cannot read packaged harness revision: {exc}")
    if deployed_revision != harness_revision:
        fail("packaged harness revision drift")
    manifest_path = repo_root / "APODEX_DFLASH2_BUNDLE.json"
    manifest = load_json(manifest_path, "DFlash2 harness bundle manifest")
    if manifest.get("schema_version") != 1 or manifest.get("schema") != HARNESS_BUNDLE_SCHEMA:
        fail("harness bundle identity drift")
    expected_digest = manifest.get("content_sha256")
    content = dict(manifest)
    content.pop("content_sha256", None)
    if expected_digest != canonical_json_sha256(content):
        fail("harness bundle content digest drift")
    if manifest.get("harness_revision") != harness_revision:
        fail("harness bundle revision drift")
    files = manifest.get("files")
    if not isinstance(files, dict) or set(files) != set(HARNESS_BUNDLE_FILES):
        fail("harness bundle file inventory drift")
    if manifest.get("contract_sha256") != files.get("training/apodex-dflash2-v1.json"):
        fail("harness bundle contract digest drift")
    for relative, expected in files.items():
        pure = pathlib.PurePosixPath(relative)
        if pure.is_absolute() or ".." in pure.parts:
            fail(f"unsafe harness bundle path: {relative}")
        path = repo_root / pure
        if not path.is_file() or sha256_file(path) != expected:
            fail(f"harness bundle file digest drift: {relative}")
    return manifest


def validate_runtime_receipt(
    path: pathlib.Path,
    contract_path: pathlib.Path,
    adapter_path: pathlib.Path,
    runtime_artifact_path: pathlib.Path,
    image_id: str,
    harness_revision: str,
    *,
    expected_node_id: str | None = None,
) -> dict[str, Any]:
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", image_id):
        fail("expected runtime image ID is invalid")
    if not re.fullmatch(r"[0-9a-f]{40}", harness_revision):
        fail("expected harness revision is invalid")
    receipt = load_json(path, "DFlash2 runtime receipt")
    contract = load_contract(contract_path)
    artifact = validate_runtime_artifact(
        runtime_artifact_path,
        contract_path,
        harness_revision,
    )
    if receipt.get("schema_version") != 2 or receipt.get("schema") != RUNTIME_RECEIPT_SCHEMA:
        fail("runtime receipt identity drift")
    if receipt.get("status") != "pass_no_target_weight_allocation":
        fail("runtime receipt did not pass")
    if receipt.get("runtime_image_id") != image_id:
        fail("runtime receipt image ID drift")
    expected_artifact = {
        "sha256": sha256_file(runtime_artifact_path),
        "archive_sha256": artifact["archive"]["sha256"],
        "image_content_sha256": artifact["image"]["content_sha256"],
        "archive_config_sha256": artifact["image"]["archive_config_sha256"],
        "build_harness_revision": artifact["build_harness_revision"],
    }
    if receipt.get("runtime_artifact") != expected_artifact:
        fail("runtime receipt artifact identity drift")
    if receipt.get("harness_revision") != harness_revision:
        fail("runtime receipt harness revision drift")
    if receipt.get("nemo_automodel_revision") != NEMO_AUTOMODEL_REVISION:
        fail("runtime receipt AutoModel revision drift")
    expected_contract = {"id": contract["id"], "sha256": sha256_file(contract_path)}
    if receipt.get("contract") != expected_contract:
        fail("runtime receipt contract drift")
    if receipt.get("adapter_sha256") != sha256_file(adapter_path):
        fail("runtime receipt adapter drift")
    platform = receipt.get("platform")
    if (
        not isinstance(platform, dict)
        or platform.get("machine") != "aarch64"
        or not str(platform.get("python", "")).startswith("3.12.")
    ):
        fail("runtime receipt platform drift")
    if expected_node_id is not None and platform.get("node_id") != expected_node_id:
        fail("runtime receipt node identity drift")
    packages = receipt.get("packages")
    if not isinstance(packages, dict):
        fail("runtime receipt omits package inventory")
    expected_packages = {
        "torch": "2.12.0+cu132",
        "transformers": "5.12.1",
        "causal-conv1d": "1.6.0",
        "flash-linear-attention": "0.4.2",
        "quack-kernels": "0.5.0",
        "nvidia-cutlass-dsl-libs-cu13": "4.5.2",
    }
    for package, expected in expected_packages.items():
        if packages.get(package) != expected:
            fail(f"runtime receipt package drift: {package}")
    cuda = receipt.get("cuda")
    if (
        not isinstance(cuda, dict)
        or cuda.get("torch_cuda") != "13.2"
        or cuda.get("compute_capability") != [12, 1]
    ):
        fail("runtime receipt GB10 CUDA drift")
    draft_smoke = cuda.get("dflash2_draft_smoke")
    target_smoke = cuda.get("qwen35_target_smoke")
    automodel_target_smoke = cuda.get("qwen35_automodel_target_smoke")
    if (
        not isinstance(draft_smoke, dict)
        or draft_smoke.get("status") != "pass_forward_backward"
        or draft_smoke.get("attention_backend") != contract["draft"]["attention_backend"]
        or draft_smoke.get("output_shape") != [1, contract["draft"]["block_size"], contract["draft"]["hidden_size"]]
    ):
        fail("runtime receipt DFlash2 CUDA smoke drift")
    if (
        not isinstance(target_smoke, dict)
        or target_smoke.get("status") != "pass_forward_backward"
        or target_smoke.get("layer_type") != "linear_attention"
        or target_smoke.get("output_shape") != [2, 32, 128]
    ):
        fail("runtime receipt target CUDA smoke drift")
    if (
        not isinstance(automodel_target_smoke, dict)
        or automodel_target_smoke.get("status") != "pass_forward_backward"
        or automodel_target_smoke.get("model_class") != "Qwen3_5MoeForCausalLM"
        or automodel_target_smoke.get("backend")
        != {"attention": "sdpa", "experts": "torch_mm", "dispatcher": "torch"}
        or automodel_target_smoke.get("logits_shape") != [2, 32, 128]
        or not isinstance(automodel_target_smoke.get("gradient_tensors"), int)
        or automodel_target_smoke["gradient_tensors"] <= 0
    ):
        fail("runtime receipt native AutoModel target CUDA smoke drift")
    for value in (
        draft_smoke.get("conv_gradient_norm"),
        draft_smoke.get("selector_gradient_norm"),
        target_smoke.get("embedding_gradient_norm"),
        automodel_target_smoke.get("embedding_gradient_norm"),
        cuda.get("peak_memory_allocated"),
    ):
        if (
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not math.isfinite(value)
            or value <= 0
        ):
            fail("runtime receipt CUDA metric drift")
    draft = receipt.get("draft")
    expected_draft = {
        "class": contract["draft"]["architecture"],
        "parameter_count": contract["draft"]["parameter_count"],
        "state_key_count": contract["draft"]["state_key_count"],
        "state_schema_sha256": contract["draft"]["state_schema_sha256"],
    }
    if not isinstance(draft, dict) or any(draft.get(key) != value for key, value in expected_draft.items()):
        fail("runtime receipt draft schema drift")
    return receipt


def validate_dataset_manifest(
    path: pathlib.Path,
    contract_path: pathlib.Path,
    train_path: pathlib.Path,
    validation_path: pathlib.Path,
    *,
    require_production_size: bool,
) -> dict[str, Any]:
    manifest = load_json(path, "DFlash2 dataset manifest")
    contract = load_contract(contract_path)
    if manifest.get("schema_version") != 1 or manifest.get("schema") != DATASET_MANIFEST_SCHEMA:
        fail("dataset manifest identity drift")
    expected_content_digest = manifest.get("content_sha256")
    content = dict(manifest)
    content.pop("content_sha256", None)
    if expected_content_digest != canonical_json_sha256(content):
        fail("dataset manifest content digest drift")
    manifest_contract = manifest.get("contract")
    if (
        not isinstance(manifest_contract, dict)
        or manifest_contract.get("id") != contract["id"]
        or manifest_contract.get("sha256") != sha256_file(contract_path)
        or not isinstance(manifest_contract.get("path"), str)
    ):
        fail("dataset manifest contract drift")
    expected_target = {
        "model_id": contract["target"]["model_id"],
        "revision": contract["target"]["revision"],
    }
    if manifest.get("target") != expected_target:
        fail("dataset manifest target drift")
    tokenizer = manifest.get("tokenizer")
    if not isinstance(tokenizer, dict) or tokenizer.get("mode") != "enable_thinking_false_template_prefix":
        fail("dataset manifest tokenizer mode drift")
    for key in ("original_sha256", "effective_sha256", "probe_sha256"):
        digest = tokenizer.get(key)
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            fail(f"dataset manifest tokenizer digest drift: {key}")
    source = manifest.get("prompt_source")
    dataset = contract["dataset"]
    expected_source = {
        "dataset": dataset["prompt_source"],
        "revision": dataset["prompt_source_revision"],
        "license": dataset["prompt_source_license"],
        "file": dataset["prompt_source_file"],
        "file_sha256": dataset["prompt_source_file_sha256"],
    }
    if source != expected_source:
        fail("dataset manifest prompt source drift")
    splits = manifest.get("splits")
    if not isinstance(splits, dict):
        fail("dataset manifest omits splits")
    generation_errors = manifest.get("generation_errors")
    if not isinstance(generation_errors, dict):
        fail("dataset manifest omits generation error ledgers")
    total_rows = 0
    for name, split_path in (("train", train_path), ("validation", validation_path)):
        split_path = split_path.expanduser().resolve()
        if not split_path.is_file():
            fail(f"dataset split does not exist: {name}")
        split = splits.get(name)
        if not isinstance(split, dict) or split.get("sha256") != sha256_file(split_path):
            fail(f"dataset manifest split digest drift: {name}")
        rows = split.get("rows")
        if not isinstance(rows, int) or isinstance(rows, bool) or rows <= 0:
            fail(f"dataset manifest split row drift: {name}")
        actual_rows = 0
        with split_path.open("r", encoding="utf-8") as handle:
            for line_number, raw_line in enumerate(handle, 1):
                if not raw_line.strip():
                    fail(f"dataset split contains a blank row: {name}:{line_number}")
                actual_rows += 1
        if actual_rows != rows:
            fail(f"dataset manifest split row count mismatch: {name}")
        unique_responses = split.get("unique_responses")
        if (
            not isinstance(unique_responses, int)
            or isinstance(unique_responses, bool)
            or unique_responses <= 0
            or unique_responses > rows
        ):
            fail(f"dataset manifest response cardinality drift: {name}")
        token_audit = split.get("token_audit")
        if (
            not isinstance(token_audit, dict)
            or token_audit.get("rows") != rows
            or token_audit.get("truncated_rows") != 0
            or token_audit.get("rows_without_valid_anchor") != 0
        ):
            fail(f"dataset manifest token audit drift: {name}")
        sequence_tokens = token_audit.get("sequence_tokens")
        supervised_tokens = token_audit.get("supervised_tokens")
        if (
            not isinstance(sequence_tokens, dict)
            or not isinstance(sequence_tokens.get("maximum"), int)
            or sequence_tokens["maximum"] > dataset["maximum_sequence_tokens"]
            or not isinstance(supervised_tokens, dict)
            or not isinstance(supervised_tokens.get("minimum"), int)
            or supervised_tokens["minimum"] <= 0
        ):
            fail(f"dataset manifest token bounds drift: {name}")
        error_path = split_path.with_name(f"{name}-errors.jsonl")
        error_entry = generation_errors.get(name)
        if (
            not error_path.is_file()
            or not isinstance(error_entry, dict)
            or error_entry.get("file") != error_path.name
            or error_entry.get("rows") != 0
            or error_entry.get("sha256") != sha256_file(error_path)
            or error_path.stat().st_size != 0
        ):
            fail(f"dataset manifest unresolved generation errors: {name}")
        total_rows += rows
    if manifest.get("unique_prompt_count") != total_rows:
        fail("dataset manifest prompt count drift")
    if require_production_size:
        if splits["train"]["rows"] < dataset["minimum_train_rows"]:
            fail("dataset manifest train split is below production minimum")
        if splits["validation"]["rows"] < dataset["minimum_validation_rows"]:
            fail("dataset manifest validation split is below production minimum")
    return manifest
