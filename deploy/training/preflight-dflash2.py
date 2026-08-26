#!/usr/bin/env python3
"""Fail-closed, no-weight preflight for Apodex DFlash2 source and target metadata."""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import subprocess
import tempfile
from typing import Any

from dflash2_contract import (
    NEMO_AUTOMODEL_REVISION,
    load_contract,
    sha256_file,
    validate_model_metadata,
)


REQUIRED_SOURCE_FRAGMENTS = {
    "nemo_automodel/components/speculative/dflash/draft_qwen3_dflash2.py": [
        "class Qwen3DFlash2DraftModel",
        "class CandidateSelector",
        "class GroupedDynamicCausalConv",
    ],
    "nemo_automodel/components/speculative/dflash/dflash2_core.py": [
        "class DFlash2TrainerModule",
        "selector_loss_weight",
    ],
    "nemo_automodel/recipes/llm/train_dflash2.py": [
        "class TrainDFlash2Recipe",
        "DFlash2TrainerModule",
    ],
    "nemo_automodel/components/speculative/dflash/registry.py": [
        '"Qwen3_5MoeForConditionalGeneration"',
        "draft2_cls=Qwen3DFlash2DraftModel",
        "build_draft_config=build_qwen3_dflash_draft_config",
    ],
}


def fail(message: str) -> None:
    raise SystemExit(f"preflight-dflash2: {message}")


def source_revision(source: pathlib.Path) -> str:
    try:
        completed = subprocess.run(
            ["git", "-C", str(source), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
        revision = completed.stdout.strip()
        if re.fullmatch(r"[0-9a-f]{40}", revision):
            return revision
    except (FileNotFoundError, subprocess.CalledProcessError):
        pass
    receipt = source / "APODEX_NEMO_AUTOMODEL_REVISION"
    try:
        revision = receipt.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeDecodeError) as exc:
        fail(f"cannot resolve AutoModel revision from Git or {receipt}: {exc}")
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        fail(f"invalid AutoModel revision receipt: {receipt}")
    return revision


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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", type=pathlib.Path, required=True)
    parser.add_argument("--model-dir", type=pathlib.Path, required=True)
    parser.add_argument("--nemo-source", type=pathlib.Path, required=True)
    parser.add_argument("--adapter", type=pathlib.Path)
    parser.add_argument("--receipt", type=pathlib.Path)
    args = parser.parse_args()

    contract_path = args.contract.expanduser().resolve()
    model_dir = args.model_dir.expanduser().resolve()
    source = args.nemo_source.expanduser().resolve()
    if not source.is_dir():
        fail(f"AutoModel source directory does not exist: {source}")
    contract = load_contract(contract_path)
    validate_model_metadata(model_dir, contract)
    revision = source_revision(source)
    if revision != NEMO_AUTOMODEL_REVISION:
        fail(f"AutoModel revision drift: {revision} != {NEMO_AUTOMODEL_REVISION}")
    source_files: dict[str, str] = {}
    for relative, fragments in REQUIRED_SOURCE_FRAGMENTS.items():
        path = source / relative
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            fail(f"cannot read required AutoModel source {path}: {exc}")
        for fragment in fragments:
            if fragment not in text:
                fail(f"pinned AutoModel source seam drift: {relative} omits {fragment!r}")
        source_files[relative] = sha256_file(path)
    adapter = (
        args.adapter.expanduser().resolve()
        if args.adapter is not None
        else pathlib.Path(__file__).resolve().with_name("apodex_dflash2_recipe.py")
    )
    if not adapter.is_file():
        fail(f"DFlash2 adapter does not exist: {adapter}")
    adapter_text = adapter.read_text(encoding="utf-8")
    for fragment in (
        "_restore_tested_qwen_config_path",
        "build_draft_config=None",
        "draft_intermediate_size",
        "Qwen3DFlash2DraftModel",
        "force_non_thinking_chat_template",
        "ApodexTokenizerFactory",
        "_apodex_original_chat_template",
        "use_local_synchronization=True",
    ):
        if fragment not in adapter_text:
            fail(f"DFlash2 adapter seam drift: missing {fragment!r}")
    receipt = {
        "schema_version": 1,
        "schema": "apodex-dflash2-source-preflight-v1",
        "status": "pass_no_weight_allocation",
        "contract": {"id": contract["id"], "sha256": sha256_file(contract_path)},
        "target": {
            "model_id": contract["target"]["model_id"],
            "revision": contract["target"]["revision"],
            "model_dir": str(model_dir),
        },
        "nemo_automodel": {
            "source": str(source),
            "revision": revision,
            "files": source_files,
        },
        "adapter": {"path": str(adapter), "sha256": sha256_file(adapter)},
        "mask_token_id": contract["draft"]["mask_token_id"],
        "draft_shape": {
            key: contract["draft"][key]
            for key in (
                "num_hidden_layers",
                "hidden_size",
                "intermediate_size",
                "num_attention_heads",
                "num_key_value_heads",
                "head_dim",
                "target_layer_ids",
                "block_size",
                "conv_kernel_size",
                "conv_group_size",
                "selector_rank",
                "selector_top_k",
            )
        },
    }
    if args.receipt is not None:
        atomic_write_json(args.receipt.expanduser().resolve(), receipt)
    print(json.dumps(receipt, sort_keys=True))


if __name__ == "__main__":
    main()
