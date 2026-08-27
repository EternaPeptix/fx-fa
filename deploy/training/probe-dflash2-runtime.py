#!/usr/bin/env python3
"""Probe the isolated DFlash2 Python/CUDA runtime without loading target weights."""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.metadata
import json
import os
import pathlib
import platform
import socket
import tempfile
from typing import Any

from dflash2_contract import (
    NEMO_AUTOMODEL_REVISION,
    load_contract,
    sha256_file,
    validate_harness_bundle,
    validate_runtime_artifact,
)
from training_cluster import resolve_harness_revision


KERNEL_SMOKE_SEED = 62583


def fail(message: str) -> None:
    raise SystemExit(f"probe-dflash2-runtime: {message}")


def distribution_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        fail(f"required distribution is missing: {name}")


def atomic_write_json(path: pathlib.Path, value: dict[str, Any]) -> None:
    if path.exists():
        fail(f"refusing to replace existing receipt: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = pathlib.Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def run_qwen35_target_kernel_smoke(torch) -> dict[str, Any]:
    """Exercise the target's FLA/causal-conv forward and backward on GB10."""
    from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeTextConfig
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeTextModel

    torch.manual_seed(KERNEL_SMOKE_SEED)
    config = Qwen3_5MoeTextConfig(
        vocab_size=128,
        hidden_size=128,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_num_key_heads=4,
        linear_num_value_heads=4,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
        num_experts_per_tok=2,
        num_experts=4,
        layer_types=["linear_attention"],
        max_position_embeddings=256,
        use_cache=False,
    )
    model = Qwen3_5MoeTextModel(config).to(device="cuda", dtype=torch.bfloat16).train()
    input_ids = torch.randint(0, config.vocab_size, (2, 32), device="cuda")
    output = model(input_ids=input_ids, use_cache=False).last_hidden_state
    loss = output.float().square().mean()
    loss.backward()
    torch.cuda.synchronize()
    gradient = model.embed_tokens.weight.grad
    if not bool(torch.isfinite(output).all()) or gradient is None or not bool(torch.isfinite(gradient).all()):
        fail("Qwen3.5 target FLA/causal-conv CUDA smoke produced non-finite output or gradient")
    result = {
        "status": "pass_forward_backward",
        "layer_type": "linear_attention",
        "output_shape": list(output.shape),
        "embedding_gradient_norm": float(gradient.float().norm().item()),
    }
    del gradient, loss, output, input_ids, model
    torch.cuda.empty_cache()
    return result


def run_qwen35_automodel_target_kernel_smoke(torch) -> dict[str, Any]:
    """Exercise the native AutoModel target backend used by production training."""
    from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import (
        Qwen3_5MoeTextConfig,
    )

    from nemo_automodel._transformers.model_init import local_torch_dtype
    from nemo_automodel.components.models.common.utils import BackendConfig
    from nemo_automodel.components.models.qwen3_5_moe.model import (
        Qwen3_5MoeForCausalLM,
    )

    torch.manual_seed(KERNEL_SMOKE_SEED)
    config = Qwen3_5MoeTextConfig(
        vocab_size=128,
        hidden_size=128,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_num_key_heads=4,
        linear_num_value_heads=4,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
        num_experts_per_tok=2,
        num_experts=4,
        layer_types=["linear_attention"],
        max_position_embeddings=256,
        use_cache=False,
        tie_word_embeddings=False,
        dtype=torch.bfloat16,
    )
    backend = BackendConfig(
        attn="sdpa",
        linear="torch",
        experts="torch_mm",
        dispatcher="torch",
        rope_fusion=False,
    )
    with local_torch_dtype(torch.bfloat16, Qwen3_5MoeForCausalLM.__name__):
        model = Qwen3_5MoeForCausalLM.from_config(config, backend=backend)
    model = model.to(device="cuda").train()
    input_ids = torch.randint(0, config.vocab_size, (2, 32), device="cuda")
    output = model(input_ids=input_ids, use_cache=False)
    loss = output.logits.float().square().mean()
    loss.backward()
    torch.cuda.synchronize()

    gradients = [
        parameter.grad
        for parameter in model.parameters()
        if parameter.requires_grad and parameter.grad is not None
    ]
    embedding_gradient = model.get_input_embeddings().weight.grad
    if not gradients:
        fail("native AutoModel Qwen3.5-MoE CUDA smoke produced no gradients")
    if not all(bool(torch.isfinite(gradient).all()) for gradient in gradients):
        fail("native AutoModel Qwen3.5-MoE CUDA smoke produced a non-finite gradient")
    if embedding_gradient is None:
        fail("native AutoModel Qwen3.5-MoE CUDA smoke omitted the embedding gradient")
    embedding_gradient_norm = float(embedding_gradient.float().norm().item())
    if embedding_gradient_norm <= 0:
        fail("native AutoModel Qwen3.5-MoE CUDA smoke produced a zero embedding gradient")
    if not bool(torch.isfinite(output.logits).all()):
        fail("native AutoModel Qwen3.5-MoE CUDA smoke produced non-finite logits")

    result = {
        "status": "pass_forward_backward",
        "model_class": type(model).__name__,
        "backend": {
            "attention": backend.attn,
            "experts": backend.experts,
            "dispatcher": backend.dispatcher,
        },
        "logits_shape": list(output.logits.shape),
        "gradient_tensors": len(gradients),
        "embedding_gradient_norm": embedding_gradient_norm,
    }
    del embedding_gradient, gradients, loss, output, input_ids, model
    torch.cuda.empty_cache()
    return result


def run_dflash2_draft_kernel_smoke(torch, draft_config, draft_cls, contract: dict[str, Any]) -> dict[str, Any]:
    """Exercise the exact production DFlash2 draft, FlexAttention, conv, and selector."""
    from nemo_automodel.components.attention.dflash_mask import create_dflash_block_mask

    torch.manual_seed(KERNEL_SMOKE_SEED)
    config = copy.deepcopy(draft_config)
    attention_backend = contract["draft"]["attention_backend"]
    config._attn_implementation = attention_backend
    draft = draft_cls(config).to(device="cuda", dtype=torch.bfloat16).train()

    context_length = 16
    block_size = int(contract["draft"]["block_size"])
    query_length = block_size
    target_width = int(contract["target"]["hidden_size"]) * len(contract["draft"]["target_layer_ids"])
    anchor_positions = torch.tensor([[context_length - 1]], device="cuda", dtype=torch.long)
    block_keep_mask = torch.ones_like(anchor_positions, dtype=torch.bool)
    attention_mask = create_dflash_block_mask(
        anchor_positions,
        block_keep_mask,
        ctx_len=context_length,
        block_size=block_size,
        device=torch.device("cuda"),
        use_compile=False,
        sliding_window=int(contract["draft"]["sliding_window"]),
    )
    position_ids = torch.arange(context_length + query_length, device="cuda").unsqueeze(0)
    target_hidden = torch.randn(1, context_length, target_width, device="cuda", dtype=torch.bfloat16)
    noise_embedding = torch.randn(
        1,
        query_length,
        int(contract["draft"]["hidden_size"]),
        device="cuda",
        dtype=torch.bfloat16,
    )
    output = draft(
        position_ids=position_ids,
        attention_mask=attention_mask,
        noise_embedding=noise_embedding,
        target_hidden=target_hidden,
        use_cache=False,
        conv_block_size=block_size,
    )
    selector = draft.candidate_selector
    selector_hidden = output[:, 1:, :]
    candidates = torch.randint(
        0,
        int(contract["target"]["vocab_size"]),
        (1, query_length - 1, int(contract["draft"]["selector_top_k"])),
        device="cuda",
    )
    predecessors = torch.randint(
        0,
        int(contract["target"]["vocab_size"]),
        (1, query_length - 1),
        device="cuda",
    )
    unary = torch.randn_like(candidates, dtype=torch.bfloat16)
    pair_scores = selector.pair_scores(selector_hidden, unary, candidates, predecessors)
    loss = output.float().square().mean() + pair_scores.float().square().mean()
    loss.backward()
    torch.cuda.synchronize()

    conv_gradient = draft.layers[0].attention_conv.kernel_projection.weight.grad
    selector_gradient = selector.successor_codebook.grad
    for name, value in (("dynamic convolution", conv_gradient), ("candidate selector", selector_gradient)):
        if value is None or not bool(torch.isfinite(value).all()) or float(value.float().norm().item()) <= 0:
            fail(f"DFlash2 {name} CUDA smoke produced a missing, non-finite, or zero gradient")
    if not bool(torch.isfinite(output).all()) or not bool(torch.isfinite(pair_scores).all()):
        fail("DFlash2 CUDA smoke produced non-finite output")

    result = {
        "status": "pass_forward_backward",
        "attention_backend": attention_backend,
        "output_shape": list(output.shape),
        "conv_gradient_norm": float(conv_gradient.float().norm().item()),
        "selector_gradient_norm": float(selector_gradient.float().norm().item()),
    }
    del draft, output, pair_scores, loss, target_hidden, noise_embedding
    torch.cuda.empty_cache()
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", type=pathlib.Path, required=True)
    parser.add_argument("--model-dir", type=pathlib.Path, required=True)
    parser.add_argument("--adapter", type=pathlib.Path, required=True)
    parser.add_argument("--image-id", required=True)
    parser.add_argument("--harness-revision", required=True)
    parser.add_argument("--runtime-artifact", type=pathlib.Path, required=True)
    parser.add_argument("--receipt", type=pathlib.Path)
    parser.add_argument("--require-cuda", action="store_true")
    args = parser.parse_args()

    contract_path = args.contract.expanduser().resolve()
    contract = load_contract(contract_path)
    if not args.image_id.startswith("sha256:") or len(args.image_id) != 71:
        fail("--image-id must be an exact sha256 Docker image ID")
    if os.environ.get("APODEX_NEMO_AUTOMODEL_REVISION") != NEMO_AUTOMODEL_REVISION:
        fail("runtime environment does not expose the pinned AutoModel revision")
    repo_root = pathlib.Path(__file__).resolve().parents[2]
    actual_harness_revision = resolve_harness_revision(repo_root)
    if args.harness_revision != actual_harness_revision:
        fail(
            f"--harness-revision must equal this checkout's revision: "
            f"{args.harness_revision} != {actual_harness_revision}"
        )
    validate_harness_bundle(repo_root, actual_harness_revision)
    artifact_path = args.runtime_artifact.expanduser().resolve()
    artifact = validate_runtime_artifact(
        artifact_path,
        contract_path,
        actual_harness_revision,
    )

    import torch
    import transformers
    from transformers import AutoConfig

    import causal_conv1d
    import fla
    import nemo_automodel
    from nemo_automodel.components.speculative.dflash.draft_qwen3_dflash2 import (
        Qwen3DFlash2DraftModel,
    )

    if transformers.__version__ != "5.12.1":
        fail(f"Transformers drift: {transformers.__version__} != 5.12.1")
    preserved_kernel_packages = {
        "quack-kernels": "0.5.0",
        "nvidia-cutlass-dsl": "4.5.2",
        "nvidia-cutlass-dsl-libs-base": "4.5.2",
        "nvidia-cutlass-dsl-libs-cu13": "4.5.2",
    }
    for package, expected in preserved_kernel_packages.items():
        actual = distribution_version(package)
        if actual != expected:
            fail(f"base CUDA 13 kernel stack drift: {package}={actual} != {expected}")
    if platform.machine() != "aarch64":
        fail(f"runtime architecture must be aarch64, got {platform.machine()}")
    if args.require_cuda and not torch.cuda.is_available():
        fail("CUDA is required but unavailable")

    model_dir = args.model_dir.expanduser().resolve()
    target_config = AutoConfig.from_pretrained(model_dir, trust_remote_code=False, local_files_only=True)
    target_text = target_config.get_text_config()
    if getattr(target_config, "architectures", None) != [contract["target"]["architecture"]]:
        fail("runtime AutoConfig architecture drift")

    import apodex_dflash2_recipe as adapter_module

    adapter_module._restore_tested_qwen_config_path()
    recipe = adapter_module.ApodexTrainDFlash2Recipe.__new__(adapter_module.ApodexTrainDFlash2Recipe)
    recipe.block_size = contract["draft"]["block_size"]
    recipe.mask_token_id = contract["draft"]["mask_token_id"]
    recipe.draft_sliding_window = contract["draft"]["sliding_window"]
    recipe_cfg = {
        "draft_intermediate_size": contract["draft"]["intermediate_size"],
        "draft_num_attention_heads": contract["draft"]["num_attention_heads"],
        "draft_num_key_value_heads": contract["draft"]["num_key_value_heads"],
        "draft_head_dim": contract["draft"]["head_dim"],
        "conv_kernel_size": contract["draft"]["conv_kernel_size"],
        "conv_group_size": contract["draft"]["conv_group_size"],
        "selector_rank": contract["draft"]["selector_rank"],
        "selector_top_k": contract["draft"]["selector_top_k"],
    }
    draft_config = recipe._build_qwen3_draft_config(
        recipe_cfg,
        target_text_config=target_text,
        draft_cls=Qwen3DFlash2DraftModel,
        draft_num_hidden_layers=contract["draft"]["num_hidden_layers"],
        num_target_layers=contract["target"]["num_hidden_layers"],
        target_layer_ids=contract["draft"]["target_layer_ids"],
        attention_backend=contract["draft"]["portable_attention_backend"],
    )
    with torch.device("meta"):
        draft = Qwen3DFlash2DraftModel(draft_config)
    parameter_count = sum(parameter.numel() for parameter in draft.parameters())
    state_keys = sorted(draft.state_dict())
    required_key_fragments = (
        "candidate_selector.predecessor_codebook",
        "candidate_selector.successor_codebook",
        "candidate_selector.hidden_projection.weight",
        "layers.0.attention_conv.base_kernel",
        "layers.0.mlp_conv.base_kernel",
    )
    for key in required_key_fragments:
        if key not in state_keys:
            fail(f"DFlash2 state schema omits {key}")

    cuda = None
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        index = torch.cuda.current_device()
        properties = torch.cuda.get_device_properties(index)
        cuda = {
            "torch_cuda": torch.version.cuda,
            "device_name": properties.name,
            "compute_capability": list(torch.cuda.get_device_capability(index)),
            "total_memory": properties.total_memory,
        }
        if args.require_cuda and cuda["compute_capability"] not in ([12, 0], [12, 1]):
            fail(f"unexpected GB10 compute capability: {cuda['compute_capability']}")
        if args.require_cuda:
            cuda["dflash2_draft_smoke"] = run_dflash2_draft_kernel_smoke(
                torch, draft_config, Qwen3DFlash2DraftModel, contract
            )
            cuda["qwen35_target_smoke"] = run_qwen35_target_kernel_smoke(torch)
            cuda["qwen35_automodel_target_smoke"] = run_qwen35_automodel_target_kernel_smoke(
                torch
            )
            cuda["peak_memory_allocated"] = torch.cuda.max_memory_allocated(index)

    receipt = {
        "schema_version": 2,
        "schema": "apodex-dflash2-runtime-probe-v2",
        "status": "pass_no_target_weight_allocation",
        "runtime_image_id": args.image_id,
        "runtime_artifact": {
            "sha256": sha256_file(artifact_path),
            "archive_sha256": artifact["archive"]["sha256"],
            "image_content_sha256": artifact["image"]["content_sha256"],
            "archive_config_sha256": artifact["image"]["archive_config_sha256"],
            "build_harness_revision": artifact["build_harness_revision"],
        },
        "harness_revision": actual_harness_revision,
        "nemo_automodel_revision": NEMO_AUTOMODEL_REVISION,
        "contract": {"id": contract["id"], "sha256": sha256_file(contract_path)},
        "platform": {
            "machine": platform.machine(),
            "python": platform.python_version(),
            "node_id": socket.gethostname().split(".", 1)[0].lower(),
        },
        "packages": {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "nemo-automodel": distribution_version("nemo-automodel"),
            "causal-conv1d": distribution_version("causal-conv1d"),
            "flash-linear-attention": distribution_version("flash-linear-attention"),
            "torchao": distribution_version("torchao"),
            "torchdata": distribution_version("torchdata"),
            **preserved_kernel_packages,
        },
        "modules": {
            "nemo_automodel": str(pathlib.Path(nemo_automodel.__file__).resolve()),
            "causal_conv1d": str(pathlib.Path(causal_conv1d.__file__).resolve()),
            "fla": str(pathlib.Path(fla.__file__).resolve()),
        },
        "cuda": cuda,
        "draft": {
            "class": type(draft).__name__,
            "parameter_count": parameter_count,
            "state_key_count": len(state_keys),
            "state_schema_sha256": hashlib.sha256("\n".join(state_keys).encode()).hexdigest(),
            "config": draft_config.to_dict(),
        },
        "adapter_sha256": sha256_file(args.adapter.expanduser().resolve()),
    }
    if args.receipt is not None:
        atomic_write_json(args.receipt.expanduser().resolve(), receipt)
    print(json.dumps(receipt, sort_keys=True))


if __name__ == "__main__":
    main()
