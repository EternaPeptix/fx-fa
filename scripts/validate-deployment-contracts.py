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
pd_runtime = load_json("deploy/spark/pd-runtime.json")
pd_topology = load_json("deploy/spark/pd-topology.json")
mtp_training = load_json("training/apodex-native-mtp-v1.json")
mtp_topology = load_json("deploy/training/native-mtp-topology-v1.json")
dflash2_training = load_json("training/apodex-dflash2-v1.json")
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

rail_files = []
for relative in ("deploy/spark/transfer-rail-a.files", "deploy/spark/transfer-rail-b.files"):
    selected = [line.strip() for line in (ROOT / relative).read_text(encoding="utf-8").splitlines() if line.strip()]
    require(len(selected) == len(set(selected)), f"duplicate path inside {relative}")
    rail_files.extend(selected)
require(len(rail_files) == len(set(rail_files)), "dual-rail transfer lists overlap")
require(set(rail_files) == set(manifest_entries), "dual-rail transfer lists must cover the checkpoint exactly")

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
require_text(
    "deploy/spark/probe-reference.py",
    [
        '"chat_template_kwargs": {"enable_thinking": False}',
        '"tool_choice": "required"',
    ],
)
require(spark["launch_contract"]["chat_template_kwargs"] == {"enable_thinking": False}, "Spark thinking-mode contract drift")
mtp = spark["native_mtp_contract"]
require_text(
    "deploy/spark/launch-native-mtp.sh",
    [
        "preflight-materialized-native-mtp.py",
        "APODEX_MTP_TRAINING_CONTRACT",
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
        'f"{profile_id}-v{materialization_version}"',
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
        'f"{profile_id}-v{materialization_version}"',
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
    "deploy/spark/enable-gdr.sh",
    [
        "unsupported on DGX Spark GB10 unified memory",
        "mooncake_tcp",
        "no system changes were made",
    ],
)
require("modprobe" not in (ROOT / "deploy/spark/enable-gdr.sh").read_text(encoding="utf-8"), "GDR guard must not load kernel modules")
require_text(
    "deploy/spark/install-pd-runtime.sh",
    [
        "--require-hashes",
        "--only-binary=:all:",
        "--no-deps",
        "--no-index",
        "mktemp -d",
        "liburing2_2.5-1build1_arm64.deb",
        "eb386221b1c7a1480c0abdbc8ddb989297a362e3768e4fb541df06757b37929d",
        "dpkg-deb --extract",
        "pd-runtime-preflight.py",
    ],
)
require_text(
    "deploy/spark/replicate-reference-runtime.sh",
    [
        "APODEX_REPLICA_TARGET",
        "APODEX_REPLICA_TARGET_CONTROL",
        "refusing to replace existing target",
        "mktemp -d",
        "reference-stack-inventory.py",
        "runtime-preflight.py",
        "--no-same-owner",
        "python3 -m http.server",
        "sha256sum",
        "transferred archive digest mismatch",
        "transferred Ninja digest mismatch",
        "ninja_archive_name",
        "RekeyLimit=16G",
    ],
)
require_text(
    "deploy/spark/launch-pd-worker.py",
    [
        'environment["SGLANG_HOST_IP"] = worker["transfer_address"]',
        'environment["MOONCAKE_PROTOCOL"] = "tcp"',
        'environment["MC_FORCE_TCP"] = "1"',
        'if name.startswith("NCCL_"):',
        'environment["NCCL_IB_DISABLE"] = "1"',
        'environment["NCCL_SOCKET_IFNAME"] = transport["tp_collective_socket_interface"]',
        'environment["GLOO_SOCKET_IFNAME"] = transport["tp_collective_socket_interface"]',
        'environment.pop("WITH_NVIDIA_PEERMEM", None)',
        'environment["SGLANG_DISAGG_STAGING_BUFFER"] = "0"',
        'environment["LD_LIBRARY_PATH"] = str(library_dir)',
        'environment["PATH"] = f"{ninja_path.parent}:{environment.get(\'PATH\', \'\')}"',
        '"--disaggregation-mode"',
        '"--disaggregation-transfer-backend"',
        "APODEX_ALLOW_PD_BIND",
    ],
)
require('"--disaggregation-ib-device"' not in (ROOT / "deploy/spark/launch-pd-worker.py").read_text(encoding="utf-8"), "TCP launcher must not select RDMA HCAs")
require_text(
    "deploy/spark/launch-pd-router.py",
    [
        '"--pd-disaggregation"',
        '"--prefill"',
        '"--decode"',
        '"--prefill-policy"',
        '"--decode-policy"',
        "APODEX_ALLOW_PD_BIND",
    ],
)
router_source = (ROOT / "deploy/spark/launch-pd-router.py").read_text(encoding="utf-8")
require('str(topology_path),' not in router_source, "router must use package-only P/D preflight")
require('router["node_id"],' not in router_source, "router must not run a worker CUDA transport probe")
require('"--json-log"' not in (ROOT / "deploy/spark/launch-pd-router.py").read_text(encoding="utf-8"), "router 0.3.2 does not support --json-log")
require_text(
    "deploy/spark/probe-pd.py",
    [
        '["ip", "-j", "route", "get", address]',
        '"-M",',
        '"do",',
        'request_json(args.base_url, "/workers"',
        'str(script_dir / "probe-reference.py")',
        '"fabric_checks"',
        '"prefill_workers"',
        '"decode_workers"',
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
require_text(
    "deploy/mac/probe-long-context.py",
    [
        "target_prompt_tokens",
        "report_ledger",
        '"tool_choice": "required"',
        'usage.get("prompt_tokens")',
        "needle_offsets",
    ],
)
require_text(
    "deploy/cluster/bench-spec-tool.py",
    [
        "apodex-spec-tool-v1",
        "programmatic",
        "speculative_hit",
        '"tool_class": "pure_local"',
        '"chat_template_kwargs": {"enable_thinking": False}',
        '"harness_revision"',
        '"promotion_status"',
        '"target_padding_units"',
        '"tool_delay_ms"',
    ],
)
require_text(
    "deploy/training/prepare-native-mtp-data.py",
    [
        "secret_free=true",
        "tokenize_with_assistant_mask",
        "chat template rewrote an existing prefix",
        "tokenized sequence crosses",
        '"enable_thinking": False',
    ],
)
require_text(
    "deploy/training/train-native-mtp.py",
    [
        "APODEX_TRAINING_MAINTENANCE",
        "production training requires exactly one process on each of the five Sparks",
        "APODEX_LIVE_WORKERS_VERIFIED_STOPPED",
        "validate_collective_receipt",
        "target.requires_grad_(False)",
        "production training requires qualified causal-conv1d and flash-linear-attention target kernels",
        "input_ids[:, 1:-1]",
        "target_hidden[:, :-2]",
        "labels = input_ids[:, 2:]",
        "trainable_parameters",
    ],
)
require_text(
    "deploy/training/launch-native-mtp-rank.py",
    [
        "APODEX_LIVE_WORKERS_VERIFIED_STOPPED",
        "refusing maintenance launch",
        "sanitized_environment",
        "validate_collective_receipt",
        "torch.distributed.run",
        "--max-restarts=0",
    ],
)
require_text(
    "deploy/training/training_cluster.py",
    [
        "APODEX_HARNESS_REVISION_FILE",
        "APODEX_HARNESS_REVISION",
        "NCCL_IB_DISABLE",
        "NCCL_NET",
        "NCCL_SOCKET_IFNAME",
        "validate_collective_receipt",
    ],
)
require_text(
    "deploy/training/bench-native-mtp-collective.py",
    [
        "pass_functional_measured",
        "required_message_bytes",
        "dist.ReduceOp.MAX",
        "algorithmic_bandwidth_gbps",
        "bus_bandwidth_gbps",
    ],
)
require_text(
    "deploy/training/validate-native-mtp-overlay.py",
    [
        "candidate_validated_not_promoted",
        "validate_overlay",
        "tensor_schema_sha256",
    ],
)
require_text(
    "deploy/training/materialize-native-mtp.py",
    [
        "refusing to replace existing destination",
        "checkpoint manifest digest mismatch",
        'resolved_index["weight_map"][name] = artifact_name',
        "materialized_candidate_not_promoted",
    ],
)
require_text(
    "deploy/training/preflight-materialized-native-mtp.py",
    [
        "immutable base checkpoint mismatch",
        "materialized base link mismatch",
        "materialized candidate link mismatch",
        "exact base-plus-overlay mapping",
        "status=OK_CANDIDATE_NOT_PROMOTED",
    ],
)

benchmark = runpy.run_path(str(ROOT / "deploy/spark/bench-decode.py"))
prompts = benchmark["PROMPTS"]
require(benchmark["SUITE_VERSION"] == "apodex-decode-v1", "decode suite version drift")
require(len(prompts) == 8, "decode suite must contain exactly eight prompts")
require(len({prompt_id for prompt_id, _ in prompts}) == 8, "decode prompt ids must be unique")
require(all(prompt.strip() for _, prompt in prompts), "decode prompts cannot be empty")

pd_preflight = runpy.run_path(str(ROOT / "deploy/spark/pd-runtime-preflight.py"))
normalize_rdma = pd_preflight["normalized_rdma_state"]
require(normalize_rdma("4: ACTIVE") == "active", "RDMA active-state normalization drift")
require(normalize_rdma("5: LinkUp") == "linkup", "RDMA LinkUp normalization drift")
require(normalize_rdma("5: LINK_UP") == "linkup", "RDMA LINK_UP normalization drift")

profiles = sorted((ROOT / "profiles/apodex-1.1-mini").glob("*.json"))
require(len(profiles) == 5, "expected one native and four YaRN profiles")
for profile_path in profiles:
    profile = json.loads(profile_path.read_text(encoding="utf-8"))
    require(profile_path.stem == profile["id"], f"profile filename/id mismatch: {profile_path.name}")
    runtime_max = profile["text_config"]["max_position_embeddings"]
    rope = profile["text_config"]["rope_parameters"]
    require(rope["mrope_section"] == [11, 11, 10], f"mRoPE section drift: {profile['id']}")
    require(rope["mrope_interleaved"] is True, f"mRoPE interleaving drift: {profile['id']}")
    if profile["id"] == "native-262k":
        require(rope["rope_type"] == "default", "native profile must use default RoPE")
        require(profile["advertised_max_tokens"] == NATIVE_CONTEXT, "native profile length drift")
        require(runtime_max == NATIVE_CONTEXT, "native runtime context drift")
    else:
        require(rope["rope_type"] == "yarn", f"YaRN profile type drift: {profile['id']}")
        require(rope["original_max_position_embeddings"] == NATIVE_CONTEXT, f"YaRN original context drift: {profile['id']}")
        require(runtime_max == int(NATIVE_CONTEXT * rope["factor"]), f"YaRN runtime scale drift: {profile['id']}")
        require(profile["advertised_max_tokens"] <= runtime_max, f"YaRN profile exceeds scaled context: {profile['id']}")
        require(profile.get("materialization_version", 2) in (2, 3), f"YaRN materialization version drift: {profile['id']}")

sources = {entry["name"]: entry for entry in load_json("provenance/sources.json")["sources"]}
require(sources["Apodex-1.1-mini"]["revision"] == REVISION, "model provenance revision drift")
require(sources["mlx-lm"]["revision"] == "ed1fca4cef15a824c5f1702c80f70b4cffc8e4dd", "MLX-LM provenance drift")
require(sources["sglang"]["revision"] == "0b3bb0cbe31873994c9f989fddfe2f87ca839fdd", "SGLang provenance drift")
require(sources["DeepSpec"]["revision"] == "005e03b81cec38b7da6399833d609ee89a2587f2", "DeepSpec provenance drift")
require(sources["DeepSpec"]["copied_files"] == [], "DeepSpec code must not be copied implicitly")
require(
    sources["NVIDIA-NeMo-AutoModel"]["revision"] == "6a61cc4186fa75fecc3a59df0c8a268664ae64e0",
    "NeMo AutoModel provenance drift",
)
require(sources["NVIDIA-NeMo-AutoModel"]["copied_files"] == [], "AutoModel code must not be copied implicitly")
require(
    sources["Open-PerfectBlend"]["revision"] == "af60f3c18201652a83a93f46fcfee1b646ba3df7",
    "Open-PerfectBlend provenance drift",
)
require(sources["Open-PerfectBlend"]["license"] == "Apache-2.0", "DFlash2 prompt source license drift")
require(sources["Kimi-K3-MLX-experiment"]["revision"] == "509554d577a9de737d9904adec119ff9d8404adb", "Kimi K3 kernel provenance drift")
require(sources["Kimi-K3-MLX-experiment"]["copied_files"] == [], "incompatible Kimi K3 kernels must not be copied")

require(mtp_training["schema_version"] == 1, "MTP training schema drift")
require(mtp_training["target"]["model_id"] == MODEL_ID, "MTP training model id drift")
require(mtp_training["target"]["revision"] == REVISION, "MTP training revision drift")
require(mtp_training["target"]["hidden_size"] == 2048, "MTP hidden size drift")
require(mtp_training["target"]["vocab_size"] == 248320, "MTP vocabulary drift")
require(mtp_training["dataset"]["maximum_sequence_tokens"] == 4096, "MTP sequence bound drift")
require(
    mtp_training["distributed_training"]["collective_transport"] == "nccl_socket_receipt_required",
    "MTP collective receipt gate drift",
)
require(mtp_training["native_mtp"]["trainable_prefixes"] == ["mtp."], "MTP trainable surface drift")
require(mtp_training["native_mtp"]["tensor_count"] == 785, "MTP training tensor count drift")
require(mtp_training["native_mtp"]["supervision"]["label_offset"] == 2, "MTP label shift drift")
require(mtp_training["related_tracks"]["dspark2"]["status"] == "blocked_primary_source", "DSpark 2 must fail closed")
require(mtp_training["related_tracks"]["regular_dspark"]["status"] == "design_reference_only", "regular DSpark must remain a reference")
require(mtp_training["kernel_reuse"]["fused_expert_kernel"].startswith("not_compatible"), "Kimi fused kernel must fail closed")
require(mtp_training["kernel_reuse"]["cuda_target_training_fast_path"].startswith("requires_separate"), "CUDA training fast path must remain unqualified")
require(mtp_training["promotion"]["requires_exact_greedy_trajectory"] is True, "MTP trajectory gate drift")

require(dflash2_training["schema_version"] == 1, "DFlash2 training schema drift")
require(dflash2_training["id"] == "apodex-dflash2-v1", "DFlash2 contract identity drift")
require(dflash2_training["status"] == "production_training_approved", "DFlash2 approval status drift")
require(dflash2_training["target"]["model_id"] == MODEL_ID, "DFlash2 target model drift")
require(dflash2_training["target"]["revision"] == REVISION, "DFlash2 target revision drift")
require(dflash2_training["implementation"]["algorithm"] == "DFlash2", "DFlash2 algorithm drift")
require(
    dflash2_training["implementation"]["source_revision"] == "6a61cc4186fa75fecc3a59df0c8a268664ae64e0",
    "DFlash2 AutoModel source drift",
)
require(dflash2_training["implementation"]["upstream_qwen_registry_workaround"] is True, "DFlash2 registry seam must stay explicit")
require(dflash2_training["draft"]["mask_token_id"] == 248070, "DFlash2 mask token drift")
require(dflash2_training["target"]["token_ids"]["highest_assigned"] == 248069, "DFlash2 tokenizer occupancy drift")
require(dflash2_training["draft"]["target_layer_ids"] == [1, 10, 19, 28, 37], "DFlash2 target layers drift")
require(dflash2_training["draft"]["intermediate_size"] == 4096, "DFlash2 draft FFN drift")
require(dflash2_training["draft"]["block_size"] == 8, "DFlash2 block size drift")
require(dflash2_training["draft"]["parameter_count"] == 337487104, "DFlash2 parameter count drift")
require(dflash2_training["draft"]["state_key_count"] == 81, "DFlash2 state key count drift")
require(
    dflash2_training["draft"]["state_schema_sha256"]
    == "e6fedc82ada3837518afc1e84705dd59fa0a75a13050314543d6328b64e9a73f",
    "DFlash2 state schema drift",
)
require(
    dflash2_training["runtime"]["image_identity"]
    == "artifact_archive_and_canonical_config_rootfs_v1",
    "DFlash2 runtime image identity drift",
)
require(dflash2_training["training"]["world_size"] == 5, "DFlash2 world size drift")
require(
    dflash2_training["training"]["strategy"] == "one_frozen_target_replica_per_spark_ddp_drafter_only",
    "DFlash2 distributed strategy drift",
)
require(
    dflash2_training["training"]["checkpoint_storage"]
    == "complete_rank_local_copy_via_singleton_process_group",
    "DFlash2 checkpoint storage drift",
)
require(dflash2_training["dataset"]["prompt_source_license"] == "Apache-2.0", "DFlash2 dataset license drift")
require(
    dflash2_training["dataset"]["prompt_source_file"] == "data/train-00000-of-00006.parquet",
    "DFlash2 prompt source file drift",
)
require(
    dflash2_training["dataset"]["prompt_source_file_sha256"]
    == "06d223e493c9e3822c7862ae0705c1a0e4705fd21385276917fc8348e7ce7b0f",
    "DFlash2 prompt source file digest drift",
)
require(dflash2_training["dataset"]["target_regenerated_responses"] is True, "DFlash2 target regeneration required")
require(
    dflash2_training["dataset"]["chat_template_kwargs"] == {"enable_thinking": False},
    "DFlash2 non-thinking template drift",
)
require(dflash2_training["dataset"]["maximum_target_response_tokens"] == 512, "DFlash2 response bound drift")
require(dflash2_training["dataset"]["reject_sequence_truncation"] is True, "DFlash2 must reject truncation")
require(dflash2_training["promotion"]["requires_exact_greedy_trajectory"] is True, "DFlash2 trajectory gate drift")

require_text(
    "deploy/training/apodex_dflash2_recipe.py",
    [
        "_restore_tested_qwen_config_path",
        "dataclasses.replace(spec, build_draft_config=None)",
        "draft_intermediate_size",
        "Qwen3DFlash2DraftModel",
        "APODEX_NEMO_AUTOMODEL_REVISION",
        "use_local_synchronization=True",
        "checkpoint.save_consolidated=final",
        "force_non_thinking_chat_template",
        "ApodexTokenizerFactory",
        "_apodex_original_chat_template",
    ],
)
require_text(
    "deploy/training/generate-dflash2-data.py",
    [
        '"chat_template_kwargs": {"enable_thinking": False}',
        '"temperature": 0.0',
        '"generated_by_target": True',
        '"/v1/models"',
        '"/v1/chat/completions"',
    ],
)
require_text(
    "deploy/training/validate-dflash2-data.py",
    [
        "prompt overlap across splits",
        "target generation drift",
        "minimum_train_rows",
        "minimum_validation_rows",
        "audit_split_tokens",
        "do_not_truncate",
        "rows_without_valid_anchor",
    ],
)
require_text(
    "deploy/training/dflash2_tokenization.py",
    [
        "NON_THINKING_TEMPLATE_PREFIX",
        "enable_thinking = false",
        "load_training_tokenizer",
        "prompt_token_count",
    ],
)
require_text(
    "deploy/training/select-dflash2-prompts.py",
    [
        "maximum_prompt_tokens",
        "maximum_target_response_tokens",
        "response_template_overhead_tokens",
        "rejected_by_token_bound",
    ],
)
require_text(
    "deploy/training/preflight-dflash2.py",
    [
        "pass_no_weight_allocation",
        "build_draft_config=build_qwen3_dflash_draft_config",
        "validate_model_metadata",
    ],
)
require_text(
    "deploy/training/Dockerfile.dflash2",
    [
        "causal-conv1d==1.6.0",
        '"/opt/nemo-automodel"',
        "--no-cache-dir --no-deps",
        "m.version('nvidia-cutlass-dsl-libs-cu13') == '4.5.2'",
        "m.version('quack-kernels') == '0.5.0'",
        "APODEX_NEMO_AUTOMODEL_REVISION",
        "TORCH_CUDA_ARCH_LIST=12.0",
    ],
)
require_text(
    "deploy/training/probe-dflash2-runtime.py",
    [
        "--harness-revision",
        "resolve_harness_revision",
        '"node_id": socket.gethostname()',
        '"nemo_automodel_revision": NEMO_AUTOMODEL_REVISION',
        "run_dflash2_draft_kernel_smoke",
        "run_qwen35_target_kernel_smoke",
        "--runtime-artifact",
        "validate_runtime_artifact",
    ],
)
require_text(
    "deploy/training/launch-dflash2-rank.py",
    [
        "validate_runtime_receipt",
        "validate_dataset_manifest",
        "validate_collective_receipt",
        "require_idle_gpu",
        "APODEX_LIVE_WORKERS_VERIFIED_STOPPED",
        'choices=("benchmark", "smoke", "train")',
        "--runtime-artifact",
    ],
)
require_text(
    "deploy/training/run-dflash2-rank.py",
    [
        '["docker", "image", "inspect", tag]',
        "validate_runtime_image",
        '"--runtime-artifact"',
        '"--gpus"',
        '"--network"',
        '"no-new-privileges"',
        "validate-dflash2-checkpoint.py",
    ],
)
require_text(
    "deploy/training/validate-dflash2-checkpoint.py",
    [
        "pass_complete_rank_local_copy",
        "Qwen3DFlash2DraftModel",
        "state_schema_sha256",
        "LATEST",
        "optimizer_tree_sha256",
        '"runtime_artifact"',
    ],
)
require_text(
    "deploy/training/compare-dflash2-rank-receipts.py",
    [
        "pass_five_matching_rank_local_copies",
        "exactly {WORLD_SIZE} rank receipts are required",
        "consolidated_tree_sha256",
        "optimizer_tree_sha256",
        '"engine_local_image_id"',
    ],
)
require_text(
    "deploy/training/package-dflash2-harness.py",
    [
        "HARNESS_BUNDLE_FILES",
        '"status": "packaged"',
        'git(repo_root, "status", "--porcelain", "--untracked-files=no")',
        "APODEX_HARNESS_REVISION",
        "APODEX_DFLASH2_BUNDLE.json",
    ],
)
require_text(
    "deploy/training/build-dflash2-runtime.sh",
    [
        "APODEX_HARNESS_REVISION_FILE",
        "validate_harness_bundle",
        'ai.apodex.harness.revision=${harness_revision}',
        "refusing a dirty harness checkout",
    ],
)
require_text(
    "deploy/training/install-dflash2-harness.py",
    [
        "unsafe harness archive entry",
        "validate_harness_bundle",
        "refusing to replace existing destination",
    ],
)
require_text(
    "deploy/training/export-dflash2-runtime.py",
    [
        '"docker", "save"',
        '"zstd", "-T0"',
        '"ai.apodex.harness.revision"',
        "archive_sha256",
        "RUNTIME_ARTIFACT_SCHEMA",
        "--reuse-existing-output",
        "image_content_sha256",
        "archive_config_sha256",
        "inspect_docker_archive",
    ],
)
require_text(
    "deploy/training/import-dflash2-runtime.py",
    [
        '"docker", "load"',
        '"zstd", "-d"',
        "validate_runtime_artifact",
        "validate_runtime_image",
        '"already_present"',
    ],
)

require(
    mtp_topology["schema"] == "apodex-native-mtp-training-topology-v1",
    "MTP training topology schema drift",
)
require(mtp_topology["world_size"] == 5, "MTP topology world-size drift")
require(mtp_topology["processes_per_node"] == 1, "MTP topology process-count drift")
require(
    mtp_topology["network"]["transport"] == "nccl_socket",
    "MTP topology transport drift",
)
require(
    set(mtp_topology["network"]["profiles"]) == {"rail-a", "rail-b", "dual-rail"},
    "MTP topology rail-profile drift",
)
require(
    all(
        profile["status"] == "candidate_requires_functional_receipt"
        for profile in mtp_topology["network"]["profiles"].values()
    ),
    "MTP topology profile must fail closed",
)
require(
    [node["rank"] for node in mtp_topology["nodes"]] == list(range(5)),
    "MTP topology rank order drift",
)
require(
    len(
        {
            address
            for node in mtp_topology["nodes"]
            for address in node["interfaces"].values()
        }
    )
    == 10,
    "MTP topology interface addresses must be unique",
)

require(pd_runtime["status"] == "reference_candidate", "P/D runtime must remain a candidate")
require(pd_runtime["packages"]["sglang"] == spark["packages"]["sglang"], "P/D SGLang version drift")
require(pd_runtime["packages"]["mooncake-transfer-engine-cuda13"] == "0.3.12.post1", "Mooncake version drift")
require(pd_runtime["packages"]["sglang-router"] == "0.3.2", "SGLang router version drift")
require(pd_runtime["build_tools"] == spark["build_tools"], "P/D build-tool contract drift")
require(pd_runtime["build_tools"]["ninja"]["sha256"] == "abf714870db6db3de512100023d26db0b2750d6afffe96cdde5513564e3d910b", "Ninja digest drift")
require(pd_runtime["vendored_debs"]["liburing2"]["version"] == "2.5-1build1", "liburing2 version drift")
require(pd_runtime["vendored_debs"]["liburing2"]["sha256"] == "eb386221b1c7a1480c0abdbc8ddb989297a362e3768e4fb541df06757b37929d", "liburing2 digest drift")
require(pd_runtime["transport"]["backend"] == "mooncake", "P/D backend drift")
require(pd_runtime["transport"]["backend_cli"] == "mooncake_tcp", "P/D CLI backend drift")
require(pd_runtime["transport"]["protocol"] == "tcp", "P/D protocol drift")
require(pd_runtime["transport"]["gpu_memory_path"] == "host_mediated_cuda_tcp", "P/D GPU memory path drift")
require(pd_runtime["transport"]["host_mediated"] is True, "P/D transport must be host mediated")
require(pd_runtime["transport"]["gdr_supported"] is False, "GB10 GDR capability drift")
require(pd_runtime["transport"]["required_kernel_module"] is None, "P/D must not require a kernel module")
require(pd_runtime["transport"]["staging_buffer"] is False, "homogeneous TP1 must not stage")
require(pd_runtime["transport"]["tensor_parallel_size"] == 1, "P/D tensor-parallel size drift")
require(pd_runtime["transport"]["tp_collective_socket_interface"] == "lo", "P/D TP collective interface drift")
require(pd_runtime["transport"]["inherit_nccl_environment"] is False, "P/D must reject inherited NCCL settings")
require(pd_runtime["transport"]["nccl_ib_disabled"] is True, "P/D TP1 collectives must disable NCCL IB")
require(pd_runtime["transport"]["active_transfer_rails_per_worker"] == 1, "P/D active-rail count drift")
require(pd_runtime["transport"]["aggregate_fabric_rails"] is False, "unproven TCP rail aggregation must stay disabled")
require(pd_runtime["transport"]["tcp_fallback"] is False, "P/D TCP fallback must fail closed")
for digest_value in pd_runtime["sglang_source_sha256"].values():
    require(len(digest_value) == 64 and all(c in "0123456789abcdef" for c in digest_value), "invalid P/D source digest")

require(pd_topology["model_revision"] == REVISION, "P/D topology revision drift")
require(pd_topology["transfer_backend"] == "mooncake_tcp", "P/D topology backend drift")
require(pd_topology["transfer_protocol"] == "tcp", "P/D topology protocol drift")
require(pd_topology["minimum_transfer_mtu"] == 1500, "P/D minimum transfer MTU drift")
workers = pd_topology["workers"]
require(len(workers) == 5, "P/D topology must contain five Spark workers")
require(sum(worker["role"] == "prefill" for worker in workers) == 2, "P/D topology must contain two prefill workers")
require(sum(worker["role"] == "decode" for worker in workers) == 3, "P/D topology must contain three decode workers")
require(len({worker["node_id"] for worker in workers}) == 5, "P/D node ids must be unique")
require(len({worker["api_address"] for worker in workers}) == 5, "P/D API addresses must be unique")
require(len({address for worker in workers for address in worker["rail_addresses"]}) == 10, "P/D rail addresses must be unique")
for worker in workers:
    require(worker["transfer_address"] == worker["rail_addresses"][0], f"P/D transfer rail drift: {worker['node_id']}")
    require(worker["rdma_devices"] == ["rocep1s0f0", "roceP2p1s0f0"], f"P/D RDMA devices drift: {worker['node_id']}")
require(pd_topology["router"]["node_id"] == "spark-five", "P/D router host drift")

pd_probe = runpy.run_path(str(ROOT / "deploy/spark/probe-pd.py"))
fabric_targets = pd_probe["fabric_targets"](pd_topology)
require(len(fabric_targets) == 8, "P/D fabric probe must cover two rails to four remote workers")
require(
    {target["node_id"] for target in fabric_targets} == {worker["node_id"] for worker in workers if worker["node_id"] != "spark-five"},
    "P/D fabric probe target set drift",
)
require(all(target["expected_source_address"].endswith(".16") for target in fabric_targets), "P/D fabric probe source drift")
require(pd_probe["route_mtu"]({"metrics": {"mtu": 1500}}, 9000) == 1500, "P/D route MTU cap drift")

pd_lock = (ROOT / "deploy/spark/pd-requirements.lock").read_text(encoding="utf-8")
for package, version in (
    ("mooncake-transfer-engine-cuda13", "0.3.12.post1"),
    ("msgpack", "1.2.1"),
    ("sglang-router", "0.3.2"),
):
    require(f"{package}=={version}" in pd_lock, f"P/D lock omits {package}")
require(pd_lock.count("--hash=sha256:") == 3, "P/D lock must hash every wheel")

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

    guarded_profile_path = ROOT / "profiles/apodex-1.1-mini/yarn-1010k.json"
    guarded_destination = temporary / "overlay" / "yarn-1010k-v3"
    guarded_command = materialize_command.copy()
    guarded_command[guarded_command.index(str(profile_path))] = str(guarded_profile_path)
    guarded_command[guarded_command.index(str(destination))] = str(guarded_destination)
    subprocess.run(guarded_command, check=True, capture_output=True, text=True)
    guarded_config = json.loads((guarded_destination / "config.json").read_text(encoding="utf-8"))
    guarded_tokenizer = json.loads(
        (guarded_destination / "tokenizer_config.json").read_text(encoding="utf-8")
    )
    require(
        guarded_config["text_config"]["max_position_embeddings"] == 1048576,
        "guarded YaRN runtime context mismatch",
    )
    require(
        guarded_tokenizer["model_max_length"] == 1010000,
        "guarded YaRN advertised context mismatch",
    )

executables = [
    "deploy/cluster/bench-spec-tool.py",
    "deploy/mac/detached_process.py",
    "deploy/mac/checkpoint-preflight.sh",
    "deploy/mac/launch-reference.sh",
    "deploy/mac/launch-yarn.py",
    "deploy/mac/launch-yarn.sh",
    "deploy/mac/probe-context.py",
    "deploy/mac/probe-long-context.py",
    "deploy/mac/profile-runtime-preflight.py",
    "deploy/mac/probe-reference.py",
    "deploy/mac/runtime-preflight.py",
    "deploy/mac/serve-checkpoint.py",
    "deploy/training/materialize-native-mtp.py",
    "deploy/training/build-dflash2-runtime.sh",
    "deploy/training/generate-dflash2-data.py",
    "deploy/training/preflight-dflash2.py",
    "deploy/training/probe-dflash2-runtime.py",
    "deploy/training/select-dflash2-prompts.py",
    "deploy/training/validate-dflash2-data.py",
    "deploy/training/bench-native-mtp-collective.py",
    "deploy/training/launch-native-mtp-rank.py",
    "deploy/training/preflight-materialized-native-mtp.py",
    "deploy/training/prepare-native-mtp-data.py",
    "deploy/training/train-native-mtp.py",
    "deploy/training/validate-native-mtp-data.py",
    "deploy/training/validate-native-mtp-overlay.py",
    "deploy/spark/bench-decode.py",
    "deploy/spark/checkpoint-preflight.sh",
    "deploy/spark/compare-decode.py",
    "deploy/spark/enable-gdr.sh",
    "deploy/spark/fetch-checkpoint.sh",
    "deploy/spark/launch-yarn.py",
    "deploy/spark/install-pd-runtime.sh",
    "deploy/spark/launch-native-mtp.sh",
    "deploy/spark/launch-pd-router.py",
    "deploy/spark/launch-pd-worker.py",
    "deploy/spark/launch-reference.sh",
    "deploy/spark/materialize-profile.py",
    "deploy/spark/pd-runtime-preflight.py",
    "deploy/spark/probe-pd.py",
    "deploy/spark/probe-reference.py",
    "deploy/spark/reference-stack-inventory.py",
    "deploy/spark/replicate-reference-runtime.sh",
    "deploy/spark/runtime-preflight.py",
]
for relative in executables:
    require(os.access(ROOT / relative, os.X_OK), f"deployment helper is not executable: {relative}")

print(
    "validate-deployment-contracts: "
    f"checkpoint_files={len(manifest_entries)} profiles={len(profiles)} "
    f"decode_prompts={len(prompts)} status=OK"
)
