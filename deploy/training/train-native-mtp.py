#!/usr/bin/env python3
"""Train Apodex's native one-layer MTP head against a frozen pinned target."""

from __future__ import annotations

import argparse
import contextlib
import copy
import json
import math
import os
import pathlib
import random
import re
import shutil
import subprocess
import tempfile
import time
from typing import Any, Iterator

from mtp_contract import (
    CONTRACT_ID,
    MODEL_ID,
    MTP_PREFIX,
    MTP_TENSOR_COUNT,
    OVERLAY_SCHEMA,
    REVISION,
    base_mtp_schema,
    canonical_digest,
    load_json,
    read_safetensors_header,
    sha256_file,
    validate_contract,
    validate_dataset_files,
)
from training_cluster import (
    load_topology,
    validate_collective_receipt,
    validate_current_network_environment,
)


EXPERT_PATTERN = re.compile(
    r"^mtp\.layers\.0\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight$"
)


def fail(message: str) -> None:
    raise SystemExit(f"train-native-mtp: {message}")


def validate_harness_revision(trainer_path: pathlib.Path, supplied: str) -> None:
    repo_root = trainer_path.parents[2]
    try:
        completed = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
    except (FileNotFoundError, subprocess.CalledProcessError) as exc:
        fail(f"cannot resolve harness revision: {exc}")
    observed = completed.stdout.strip()
    if observed != supplied:
        fail(f"--harness-revision does not match checkout HEAD: {supplied} != {observed}")


def dataset_offsets(manifest_path: pathlib.Path, manifest: dict[str, Any], split: str) -> list[tuple[pathlib.Path, int]]:
    offsets: list[tuple[pathlib.Path, int]] = []
    root = manifest_path.parent
    for entry in manifest["files"]:
        if entry["split"] != split:
            continue
        path = root / entry["path"]
        with path.open("rb") as handle:
            while True:
                offset = handle.tell()
                line = handle.readline()
                if not line:
                    break
                offsets.append((path, offset))
    if not offsets:
        fail(f"dataset split is empty: {split}")
    return offsets


def read_dataset_row(location: tuple[pathlib.Path, int]) -> dict[str, Any]:
    path, offset = location
    with path.open("rb") as handle:
        handle.seek(offset)
        line = handle.readline()
    value = json.loads(line)
    if not isinstance(value, dict):
        fail(f"dataset row at {path}:{offset} is not an object")
    return value


def epoch_locations(
    offsets: list[tuple[pathlib.Path, int]],
    seed: int,
    epoch: int,
    rank: int,
    world_size: int,
) -> Iterator[tuple[pathlib.Path, int]]:
    shuffled = list(offsets)
    random.Random(seed + epoch).shuffle(shuffled)
    usable = len(shuffled) - (len(shuffled) % world_size)
    if usable == 0:
        fail(f"training split has fewer rows than world size {world_size}")
    yield from shuffled[:usable][rank::world_size]


def map_target_checkpoint_name(name: str) -> str | None:
    prefix = "model.language_model."
    if name.startswith(prefix):
        return "model." + name[len(prefix) :]
    if name == "lm_head.weight":
        return name
    return None


def map_mtp_checkpoint_name(name: str) -> str | None:
    match = EXPERT_PATTERN.match(name)
    if match:
        projection = match.group(2)
        return (
            "layers.0.mlp.experts.down_proj"
            if projection == "down_proj"
            else "layers.0.mlp.experts.gate_up_proj"
        )
    if name.startswith(MTP_PREFIX):
        return name[len(MTP_PREFIX) :]
    return None


def validate_head_parameter_mapping(head: Any, base_schema: dict[str, dict[str, Any]]) -> None:
    parameters = dict(head.named_parameters())
    mapped: set[str] = set()
    intermediate = head.config.moe_intermediate_size
    for checkpoint_name, schema_entry in base_schema.items():
        destination = map_mtp_checkpoint_name(checkpoint_name)
        if destination is None or destination not in parameters:
            fail(f"native MTP tensor has no training destination: {checkpoint_name}")
        match = EXPERT_PATTERN.match(checkpoint_name)
        if match and match.group(2) in {"gate_proj", "up_proj"}:
            expected_shape = list(parameters[destination].shape[1:])
            expected_shape[0] = intermediate
        elif match:
            expected_shape = list(parameters[destination].shape[1:])
        else:
            expected_shape = list(parameters[destination].shape)
        if schema_entry != {"dtype": "BF16", "shape": expected_shape}:
            fail(
                f"native MTP dtype/shape mismatch for {checkpoint_name}: "
                f"{schema_entry} != {{'dtype': 'BF16', 'shape': {expected_shape}}}"
            )
        mapped.add(destination)
    if mapped != set(parameters):
        missing = sorted(set(parameters) - mapped)
        fail(f"training head contains parameters absent from the native checkpoint: {missing[:5]}")


def build_target_skeleton(torch: Any, model_dir: pathlib.Path, device: Any) -> Any:
    from transformers import AutoConfig
    from transformers.initialization import no_init_weights
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeForCausalLM

    full_config = AutoConfig.from_pretrained(model_dir, local_files_only=True)
    text_config = copy.deepcopy(full_config.text_config)
    if (
        text_config.hidden_size != 2048
        or text_config.vocab_size != 248320
        or text_config.num_hidden_layers != 40
        or text_config.num_experts != 256
        or text_config.num_experts_per_tok != 8
    ):
        fail("target text topology does not match the training contract")
    previous_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        with torch.device(device), no_init_weights():
            target = Qwen3_5MoeForCausalLM(text_config)
    finally:
        torch.set_default_dtype(previous_dtype)
    return target


def torch_dtype_code(torch: Any, dtype: Any) -> str:
    mapping = {
        torch.bfloat16: "BF16",
        torch.float32: "F32",
        torch.float16: "F16",
        torch.int64: "I64",
        torch.int32: "I32",
    }
    code = mapping.get(dtype)
    if code is None:
        fail(f"unsupported target parameter dtype: {dtype}")
    return code


def validate_target_parameter_schema(torch: Any, target: Any, model_dir: pathlib.Path) -> int:
    destinations = target.state_dict(keep_vars=True)
    expected = set(destinations)
    index = load_json(model_dir / "model.safetensors.index.json", "target checkpoint index")
    by_shard: dict[str, list[tuple[str, str]]] = {}
    for checkpoint_name, shard_name in index["weight_map"].items():
        destination_name = map_target_checkpoint_name(checkpoint_name)
        if destination_name is None:
            continue
        if destination_name not in expected:
            fail(f"target checkpoint tensor has no text-model destination: {checkpoint_name}")
        by_shard.setdefault(shard_name, []).append((checkpoint_name, destination_name))
    mapped = {destination_name for entries in by_shard.values() for _, destination_name in entries}
    if mapped != expected:
        missing = sorted(expected - mapped)
        fail(f"target text checkpoint is incomplete: {missing[:5]}")
    for shard_name, entries in by_shard.items():
        header = read_safetensors_header(model_dir / shard_name)
        for checkpoint_name, destination_name in entries:
            destination = destinations[destination_name]
            expected_entry = {
                "dtype": torch_dtype_code(torch, destination.dtype),
                "shape": list(destination.shape),
            }
            if header.get(checkpoint_name) != expected_entry:
                fail(
                    f"target dtype/shape mismatch for {checkpoint_name}: "
                    f"{header.get(checkpoint_name)} != {expected_entry}"
                )
    return len(expected)


def load_frozen_target(torch: Any, model_dir: pathlib.Path, device: Any) -> Any:
    from safetensors import safe_open

    target = build_target_skeleton(torch, model_dir, device)
    validate_target_parameter_schema(torch, target, model_dir)
    destinations = target.state_dict(keep_vars=True)
    expected = set(destinations)
    loaded: set[str] = set()
    index = load_json(model_dir / "model.safetensors.index.json", "target checkpoint index")
    by_shard: dict[str, list[tuple[str, str]]] = {}
    for checkpoint_name, shard_name in index["weight_map"].items():
        destination_name = map_target_checkpoint_name(checkpoint_name)
        if destination_name is not None:
            by_shard.setdefault(shard_name, []).append((checkpoint_name, destination_name))
    with torch.no_grad():
        for shard_name in sorted(by_shard):
            with safe_open(model_dir / shard_name, framework="pt", device="cpu") as shard:
                for checkpoint_name, destination_name in by_shard[shard_name]:
                    tensor = shard.get_tensor(checkpoint_name)
                    destination = destinations[destination_name]
                    if tuple(tensor.shape) != tuple(destination.shape):
                        fail(f"target shape mismatch for {checkpoint_name}")
                    destination.copy_(tensor, non_blocking=False)
                    loaded.add(destination_name)
    if loaded != expected:
        fail("target text load did not consume the validated parameter set")
    target.requires_grad_(False)
    target.eval()
    target.config.use_cache = False
    return target


def build_mtp_head(torch: Any, nn: Any, text_config: Any, device: Any) -> Any:
    from transformers.masking_utils import create_causal_mask
    from transformers.initialization import no_init_weights
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import (
        Qwen3_5MoeDecoderLayer,
        Qwen3_5MoeRMSNorm,
        Qwen3_5MoeTextRotaryEmbedding,
    )

    class ApodexNativeMTPHead(nn.Module):
        def __init__(self, config: Any):
            super().__init__()
            self.config = copy.deepcopy(config)
            self.config.num_hidden_layers = 1
            self.config.full_attention_interval = 1
            self.config.layer_types = ["full_attention"]
            hidden_size = self.config.hidden_size
            self.fc = nn.Linear(2 * hidden_size, hidden_size, bias=False)
            self.pre_fc_norm_embedding = Qwen3_5MoeRMSNorm(hidden_size, eps=self.config.rms_norm_eps)
            self.pre_fc_norm_hidden = Qwen3_5MoeRMSNorm(hidden_size, eps=self.config.rms_norm_eps)
            self.layers = nn.ModuleList([Qwen3_5MoeDecoderLayer(self.config, 0)])
            self.norm = Qwen3_5MoeRMSNorm(hidden_size, eps=self.config.rms_norm_eps)
            self.rotary_emb = Qwen3_5MoeTextRotaryEmbedding(config=self.config)

        def forward(
            self,
            input_embeddings: Any,
            target_hidden: Any,
            attention_mask: Any,
            position_ids: Any,
        ) -> Any:
            embeddings = self.pre_fc_norm_embedding(input_embeddings)
            hidden = self.pre_fc_norm_hidden(target_hidden)
            hidden = self.fc(torch.cat((embeddings, hidden), dim=-1))
            rotary_position_ids = position_ids.unsqueeze(0).expand(3, -1, -1)
            position_embeddings = self.rotary_emb(hidden, rotary_position_ids)
            causal_mask = create_causal_mask(
                config=self.config,
                inputs_embeds=hidden,
                attention_mask=attention_mask,
                past_key_values=None,
                position_ids=position_ids,
            )
            hidden = self.layers[0](
                hidden,
                position_embeddings=position_embeddings,
                attention_mask=causal_mask,
                position_ids=position_ids,
                past_key_values=None,
                use_cache=False,
            )
            return self.norm(hidden)

    with torch.device(device), no_init_weights():
        return ApodexNativeMTPHead(text_config)


def load_native_mtp_weights(torch: Any, head: Any, model_dir: pathlib.Path) -> None:
    from safetensors import safe_open

    schema, mtp_map = base_mtp_schema(model_dir)
    validate_head_parameter_mapping(head, schema)
    if len(set(mtp_map.values())) != 1:
        fail("the pinned native MTP is expected in one checkpoint shard")
    shard_path = model_dir / next(iter(mtp_map.values()))
    parameters = dict(head.named_parameters())
    fused_gate_up = "layers.0.mlp.experts.gate_up_proj"
    fused_down = "layers.0.mlp.experts.down_proj"
    if fused_gate_up not in parameters or fused_down not in parameters:
        fail("Transformers MTP expert layout drift")
    loaded: set[str] = set()
    intermediate = head.config.moe_intermediate_size
    with torch.no_grad(), safe_open(shard_path, framework="pt", device="cpu") as shard:
        for expert in range(head.config.num_experts):
            gate_name = f"mtp.layers.0.mlp.experts.{expert}.gate_proj.weight"
            up_name = f"mtp.layers.0.mlp.experts.{expert}.up_proj.weight"
            down_name = f"mtp.layers.0.mlp.experts.{expert}.down_proj.weight"
            gate = shard.get_tensor(gate_name)
            up = shard.get_tensor(up_name)
            down = shard.get_tensor(down_name)
            parameters[fused_gate_up][expert, :intermediate].copy_(gate)
            parameters[fused_gate_up][expert, intermediate:].copy_(up)
            parameters[fused_down][expert].copy_(down)
            loaded.update((gate_name, up_name, down_name))
        for checkpoint_name in sorted(schema):
            if checkpoint_name in loaded:
                continue
            destination_name = checkpoint_name[len(MTP_PREFIX) :]
            destination = parameters.get(destination_name)
            if destination is None:
                fail(f"native MTP tensor has no training destination: {checkpoint_name}")
            tensor = shard.get_tensor(checkpoint_name)
            if tuple(tensor.shape) != tuple(destination.shape):
                fail(f"native MTP shape mismatch for {checkpoint_name}")
            destination.copy_(tensor)
            loaded.add(checkpoint_name)
    if loaded != set(schema):
        fail("native MTP initialization did not consume the exact base tensor set")


def chunked_cross_entropy(
    torch: Any,
    functional: Any,
    hidden: Any,
    lm_head: Any,
    labels: Any,
    loss_mask: Any,
    chunk_size: int,
) -> Any:
    denominator = loss_mask.sum()
    if denominator.item() <= 0:
        fail("training row has no shifted assistant supervision")
    numerator = hidden.new_zeros((), dtype=torch.float32)
    for start in range(0, hidden.shape[1], chunk_size):
        stop = min(start + chunk_size, hidden.shape[1])
        logits = lm_head(hidden[:, start:stop]).float()
        losses = functional.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            labels[:, start:stop].reshape(-1),
            reduction="none",
        ).reshape_as(labels[:, start:stop])
        numerator = numerator + (losses * loss_mask[:, start:stop]).sum()
    return numerator / denominator


def export_overlay(
    torch: Any,
    head: Any,
    base_schema: dict[str, dict[str, Any]],
    output_dir: pathlib.Path,
    contract_path: pathlib.Path,
    dataset_manifest_path: pathlib.Path,
    trainer_path: pathlib.Path,
    optimizer_steps: int,
    epochs_completed: int,
    seed: int,
    learning_rate: float,
    harness_revision: str,
    metrics_path: pathlib.Path,
    mode: str,
    world_size: int,
    gradient_accumulation: int,
    collective_receipt_path: pathlib.Path | None,
) -> None:
    from safetensors.torch import save_file

    if output_dir.exists():
        fail(f"refusing to replace existing output directory: {output_dir}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    temporary = pathlib.Path(tempfile.mkdtemp(prefix=f".{output_dir.name}.", dir=output_dir.parent))
    try:
        parameters = dict(head.named_parameters())
        intermediate = head.config.moe_intermediate_size
        tensors: dict[str, Any] = {}
        for checkpoint_name in sorted(base_schema):
            match = EXPERT_PATTERN.match(checkpoint_name)
            if match:
                expert = int(match.group(1))
                projection = match.group(2)
                if projection == "gate_proj":
                    tensor = parameters["layers.0.mlp.experts.gate_up_proj"][expert, :intermediate]
                elif projection == "up_proj":
                    tensor = parameters["layers.0.mlp.experts.gate_up_proj"][expert, intermediate:]
                else:
                    tensor = parameters["layers.0.mlp.experts.down_proj"][expert]
            else:
                tensor = parameters[checkpoint_name[len(MTP_PREFIX) :]]
            tensors[checkpoint_name] = tensor.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
        if len(tensors) != MTP_TENSOR_COUNT:
            fail("export did not produce the exact native MTP tensor count")
        artifact_path = temporary / "apodex-native-mtp.safetensors"
        save_file(
            tensors,
            artifact_path,
            metadata={
                "format": "pt",
                "model_id": MODEL_ID,
                "model_revision": REVISION,
                "contract_id": CONTRACT_ID,
            },
        )
        exported_schema = read_safetensors_header(artifact_path)
        if exported_schema != base_schema:
            fail("exported MTP tensor schema differs from the pinned base")
        metrics_destination = temporary / "training-metrics.jsonl"
        shutil.copyfile(metrics_path, metrics_destination)
        collective = None
        if collective_receipt_path is not None:
            collective_destination = temporary / "collective-receipt.json"
            shutil.copyfile(collective_receipt_path, collective_destination)
            collective_value = load_json(
                collective_destination, "copied collective benchmark receipt"
            )
            collective = {
                "path": collective_destination.name,
                "sha256": sha256_file(collective_destination),
                "bytes": collective_destination.stat().st_size,
                "topology_sha256": collective_value["topology_sha256"],
                "network_profile": collective_value["network_profile"],
            }
        manifest = {
            "schema_version": 1,
            "schema": OVERLAY_SCHEMA,
            "contract_id": CONTRACT_ID,
            "contract_sha256": sha256_file(contract_path),
            "target": {"model_id": MODEL_ID, "revision": REVISION},
            "trainable_prefixes": [MTP_PREFIX],
            "tensor_count": MTP_TENSOR_COUNT,
            "tensor_schema_sha256": canonical_digest(exported_schema),
            "training": {
                "mode": mode,
                "dataset_manifest_sha256": sha256_file(dataset_manifest_path),
                "trainer_sha256": sha256_file(trainer_path),
                "harness_revision": harness_revision,
                "optimizer_steps": optimizer_steps,
                "epochs_completed": epochs_completed,
                "seed": seed,
                "learning_rate": learning_rate,
                "world_size": world_size,
                "gradient_accumulation": gradient_accumulation,
                "collective": collective,
                "metrics": {
                    "path": metrics_destination.name,
                    "sha256": sha256_file(metrics_destination),
                    "bytes": metrics_destination.stat().st_size,
                },
            },
            "artifacts": [
                {
                    "path": artifact_path.name,
                    "sha256": sha256_file(artifact_path),
                    "bytes": artifact_path.stat().st_size,
                }
            ],
        }
        manifest_path = temporary / "APODEX_MTP_OVERLAY.json"
        manifest_path.write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n", encoding="utf-8")
        os.replace(temporary, output_dir)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", type=pathlib.Path, required=True)
    parser.add_argument("--model-dir", type=pathlib.Path, required=True)
    parser.add_argument("--dataset-manifest", type=pathlib.Path, required=True)
    parser.add_argument("--output-dir", type=pathlib.Path, required=True)
    parser.add_argument("--harness-revision", required=True)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-optimizer-steps", type=int)
    parser.add_argument("--gradient-accumulation", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--logit-chunk-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=62583)
    parser.add_argument("--topology", type=pathlib.Path)
    parser.add_argument("--network-profile")
    parser.add_argument("--collective-receipt", type=pathlib.Path)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--inspect-head-only", action="store_true")
    args = parser.parse_args()

    contract_path = args.contract.expanduser().resolve()
    model_dir = args.model_dir.expanduser().resolve()
    dataset_manifest_path = args.dataset_manifest.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    trainer_path = pathlib.Path(__file__).resolve()
    contract = load_json(contract_path, "training contract")
    dataset_manifest = load_json(dataset_manifest_path, "dataset manifest")
    validate_contract(contract)
    totals = validate_dataset_files(dataset_manifest_path, dataset_manifest, contract, contract_path)
    base_schema, _ = base_mtp_schema(model_dir)
    if not re.fullmatch(r"[0-9a-f]{40}", args.harness_revision):
        fail("--harness-revision must be an exact 40-character Git commit")
    validate_harness_revision(trainer_path, args.harness_revision)
    if args.epochs <= 0 or args.gradient_accumulation <= 0 or args.logit_chunk_size <= 0:
        fail("epochs, gradient accumulation, and logit chunk size must be positive")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        fail("learning rate must be finite and positive")
    if args.max_optimizer_steps is not None and args.max_optimizer_steps <= 0:
        fail("--max-optimizer-steps must be positive")
    if args.validate_only:
        print(
            f"train-native-mtp: validate-only rows={totals['rows']} tensors={len(base_schema)} "
            "status=READY_FOR_MAINTENANCE_WINDOW"
        )
        return
    if args.inspect_head_only:
        try:
            import torch
            import torch.nn as nn
        except ImportError as exc:
            fail(f"the pinned Spark training runtime is required: {exc}")
        target = build_target_skeleton(torch, model_dir, torch.device("meta"))
        target_tensors = validate_target_parameter_schema(torch, target, model_dir)
        head = build_mtp_head(torch, nn, target.config, torch.device("meta"))
        validate_head_parameter_mapping(head, base_schema)
        print(
            f"train-native-mtp: inspect-head-only tensors={len(base_schema)} "
            f"parameters={len(dict(head.named_parameters()))} target_tensors={target_tensors} status=OK"
        )
        return
    if os.environ.get("APODEX_TRAINING_MAINTENANCE") != "1":
        fail("set APODEX_TRAINING_MAINTENANCE=1 only after the live serving workers are stopped and verified")
    if os.environ.get("APODEX_LIVE_WORKERS_VERIFIED_STOPPED") != "1":
        fail("set APODEX_LIVE_WORKERS_VERIFIED_STOPPED=1 only after verifying every live worker stopped")

    collective_receipt_path: pathlib.Path | None = None
    if not args.smoke_test:
        if args.topology is None or not args.network_profile or args.collective_receipt is None:
            fail("production training requires --topology, --network-profile, and --collective-receipt")
        topology_path = args.topology.expanduser().resolve()
        topology = load_topology(topology_path)
        collective_receipt_path = args.collective_receipt.expanduser().resolve()
        validate_current_network_environment(topology, args.network_profile)
        validate_collective_receipt(
            collective_receipt_path,
            topology_path,
            topology,
            args.network_profile,
            args.harness_revision,
        )

    try:
        import torch
        import torch.distributed as dist
        import torch.nn as nn
        import torch.nn.functional as functional
        from torch.nn.parallel import DistributedDataParallel
        from transformers.utils.import_utils import (
            is_causal_conv1d_available,
            is_flash_linear_attention_available,
        )
    except ImportError as exc:
        fail(f"the pinned Spark PyTorch runtime is required: {exc}")
    if not torch.cuda.is_available():
        fail("CUDA is required for native MTP training")
    if not args.smoke_test and (
        not is_causal_conv1d_available() or not is_flash_linear_attention_available()
    ):
        fail("production training requires qualified causal-conv1d and flash-linear-attention target kernels")
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if args.smoke_test:
        if world_size != 1 or args.max_optimizer_steps != 1:
            fail("--smoke-test requires WORLD_SIZE=1 and --max-optimizer-steps=1")
    elif world_size != 5:
        fail("production training requires exactly one process on each of the five Sparks")
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    if world_size > 1:
        dist.init_process_group(backend="nccl")
    torch.manual_seed(args.seed + rank)
    torch.cuda.manual_seed_all(args.seed + rank)

    target = load_frozen_target(torch, model_dir, device)
    head = build_mtp_head(torch, nn, target.config, device)
    load_native_mtp_weights(torch, head, model_dir)
    head.train()
    trainable = sum(parameter.numel() for parameter in head.parameters())
    if rank == 0:
        print(f"train-native-mtp: trainable_parameters={trainable} world_size={world_size}", flush=True)
    wrapped = (
        DistributedDataParallel(head, device_ids=[local_rank], output_device=local_rank, broadcast_buffers=False)
        if world_size > 1
        else head
    )
    optimizer = torch.optim.AdamW(
        wrapped.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    optimizer.zero_grad(set_to_none=True)
    offsets = dataset_offsets(dataset_manifest_path, dataset_manifest, "train")
    metrics_path = output_dir.parent / f".{output_dir.name}.training-metrics.jsonl"
    if rank == 0 and metrics_path.exists():
        fail(f"refusing to append to existing metrics: {metrics_path}")
    optimizer_steps = 0
    micro_steps = 0
    epochs_completed = 0
    stop = False
    started = time.monotonic()
    for epoch in range(args.epochs):
        locations = list(epoch_locations(offsets, args.seed, epoch, rank, world_size))
        for group_start in range(0, len(locations), args.gradient_accumulation):
            group = locations[group_start : group_start + args.gradient_accumulation]
            group_loss = 0.0
            for group_index, location in enumerate(group):
                row = read_dataset_row(location)
                input_ids = torch.tensor(row["input_ids"], dtype=torch.long, device=device).unsqueeze(0)
                loss_mask = torch.tensor(row["loss_mask"], dtype=torch.float32, device=device).unsqueeze(0)
                attention_mask = torch.ones_like(input_ids)
                with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    target_hidden = target.model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        use_cache=False,
                    ).last_hidden_state
                    next_embeddings = target.model.embed_tokens(input_ids[:, 1:-1])
                positions = torch.arange(1, input_ids.shape[1] - 1, device=device).unsqueeze(0)
                draft_attention_mask = attention_mask[:, 1:-1]
                labels = input_ids[:, 2:]
                shifted_loss_mask = loss_mask[:, 2:]
                should_sync = group_index == len(group) - 1
                sync_context = contextlib.nullcontext()
                if world_size > 1 and not should_sync:
                    sync_context = wrapped.no_sync()
                with sync_context:
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        draft_hidden = wrapped(
                            next_embeddings.detach(),
                            target_hidden[:, :-2].detach(),
                            draft_attention_mask,
                            positions,
                        )
                        loss = chunked_cross_entropy(
                            torch,
                            functional,
                            draft_hidden,
                            target.lm_head,
                            labels,
                            shifted_loss_mask,
                            args.logit_chunk_size,
                        )
                        scaled_loss = loss / len(group)
                    scaled_loss.backward()
                group_loss += float(loss.detach().cpu())
                micro_steps += 1
            grad_norm = torch.nn.utils.clip_grad_norm_(wrapped.parameters(), args.max_grad_norm)
            mean_group_loss = group_loss / len(group)
            if world_size > 1:
                mean_group_loss_tensor = torch.tensor(
                    mean_group_loss, dtype=torch.float64, device=device
                )
                dist.all_reduce(mean_group_loss_tensor, op=dist.ReduceOp.SUM)
                mean_group_loss = float(mean_group_loss_tensor.item()) / world_size
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            optimizer_steps += 1
            if rank == 0:
                metric = {
                    "schema_version": 1,
                    "optimizer_step": optimizer_steps,
                    "micro_steps": micro_steps,
                    "epoch": epoch,
                    "loss": mean_group_loss,
                    "grad_norm": float(grad_norm.detach().cpu()),
                    "world_size": world_size,
                    "gradient_accumulation": len(group),
                    "elapsed_seconds": time.monotonic() - started,
                }
                with metrics_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(metric, sort_keys=True, separators=(",", ":")) + "\n")
            if args.max_optimizer_steps is not None and optimizer_steps >= args.max_optimizer_steps:
                stop = True
                break
        if stop:
            break
        epochs_completed = epoch + 1
    if optimizer_steps <= 0:
        fail("training completed without an optimizer step")
    if world_size > 1:
        dist.barrier()
    if rank == 0:
        unwrapped = wrapped.module if world_size > 1 else wrapped
        export_overlay(
            torch,
            unwrapped,
            base_schema,
            output_dir,
            contract_path,
            dataset_manifest_path,
            trainer_path,
            optimizer_steps,
            epochs_completed,
            args.seed,
            args.learning_rate,
            args.harness_revision,
            metrics_path,
            "smoke_test" if args.smoke_test else "production_five_spark",
            world_size,
            args.gradient_accumulation,
            collective_receipt_path,
        )
        print(
            f"train-native-mtp: optimizer_steps={optimizer_steps} output={output_dir} "
            "status=CANDIDATE_UNVALIDATED",
            flush=True,
        )
    if world_size > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
