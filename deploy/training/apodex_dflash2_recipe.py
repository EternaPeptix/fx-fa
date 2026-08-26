#!/usr/bin/env python3
"""Apodex-specific, fail-closed adapter for NVIDIA's DFlash2 recipe."""

from __future__ import annotations

import dataclasses
import os
import pathlib

from transformers import AutoConfig

from nemo_automodel.components.config._arg_parser import parse_args_and_load_config
from nemo_automodel.components.speculative.dflash.registry import (
    DFLASH_DRAFT_REGISTRY,
)
from nemo_automodel.recipes.llm.train_dflash2 import TrainDFlash2Recipe

from dflash2_contract import (
    MODEL_ARCHITECTURE,
    NEMO_AUTOMODEL_REVISION,
    load_contract,
    validate_model_metadata,
)


QWEN_DFLASH2_ARCHITECTURES = (
    "Qwen3ForCausalLM",
    "Qwen3MoeForCausalLM",
    "Qwen3_5ForCausalLM",
    "Qwen3_5ForConditionalGeneration",
    "Qwen3_5MoeForCausalLM",
    "Qwen3_5MoeForConditionalGeneration",
)


def _restore_tested_qwen_config_path() -> None:
    """Undo the current upstream registry bypass for Qwen-shaped drafts only.

    NVIDIA's Kimi-K3 DFlash refactor introduced per-family config builders but
    also assigned the legacy Qwen builder to Qwen targets. That bypasses the
    recipe's tested Qwen3.5 projection, including removal of hybrid-only RoPE
    fields. Kimi retains its own builder; only Qwen-shaped entries are changed.
    """
    for architecture in QWEN_DFLASH2_ARCHITECTURES:
        spec = DFLASH_DRAFT_REGISTRY.get(architecture)
        if spec is None or spec.draft2_cls is None:
            raise RuntimeError(f"pinned AutoModel omits DFlash2 support for {architecture}")
        if spec.draft2_cls.__name__ != "Qwen3DFlash2DraftModel":
            raise RuntimeError(f"unexpected DFlash2 class for {architecture}: {spec.draft2_cls}")
        DFLASH_DRAFT_REGISTRY[architecture] = dataclasses.replace(spec, build_draft_config=None)


class ApodexTrainDFlash2Recipe(TrainDFlash2Recipe):
    """DFlash2 with an explicit dense FFN width for the Qwen3.5-MoE target."""

    def _build_qwen3_draft_config(self, recipe_cfg, **kwargs):
        config = super()._build_qwen3_draft_config(recipe_cfg, **kwargs)
        intermediate_size = recipe_cfg.get("draft_intermediate_size", None)
        if intermediate_size is None:
            raise ValueError(
                "Apodex DFlash2 requires recipe_args.draft_intermediate_size; "
                "the MoE target has no dense intermediate_size to inherit safely."
            )
        intermediate_size = int(intermediate_size)
        if intermediate_size <= 0 or intermediate_size % 256 != 0:
            raise ValueError("draft_intermediate_size must be a positive multiple of 256")
        config.intermediate_size = intermediate_size
        forbidden = (
            "partial_rotary_factor",
            "attn_output_gate",
            "full_attention_interval",
            "linear_conv_kernel_dim",
            "mtp_num_hidden_layers",
        )
        serialized = config.to_dict()
        leaked = [key for key in forbidden if key in serialized]
        if leaked:
            raise ValueError(f"Qwen3.5 target-only fields leaked into DFlash2 draft: {leaked}")
        expected_shape = {
            "hidden_size": 2048,
            "intermediate_size": 4096,
            "num_hidden_layers": 5,
            "num_attention_heads": 16,
            "num_key_value_heads": 4,
            "head_dim": 128,
            "vocab_size": 248320,
            "is_causal": False,
        }
        for key, expected in expected_shape.items():
            if serialized.get(key) != expected:
                raise ValueError(f"Apodex DFlash2 shape drift: {key}={serialized.get(key)!r}, expected {expected!r}")
        return config

    def setup(self):
        recipe_cfg = self.cfg.recipe_args
        source_revision = os.environ.get("APODEX_NEMO_AUTOMODEL_REVISION")
        if source_revision != NEMO_AUTOMODEL_REVISION:
            raise RuntimeError(
                "APODEX_NEMO_AUTOMODEL_REVISION must bind the runtime to "
                f"{NEMO_AUTOMODEL_REVISION}; got {source_revision!r}"
            )
        contract_path = pathlib.Path(recipe_cfg.apodex_contract).expanduser().resolve()
        model_dir = pathlib.Path(recipe_cfg.target_model_name_or_path).expanduser().resolve()
        contract = load_contract(contract_path)
        validate_model_metadata(model_dir, contract)
        checkpoint_config = AutoConfig.from_pretrained(model_dir, trust_remote_code=False, local_files_only=True)
        if getattr(checkpoint_config, "architectures", None) != [MODEL_ARCHITECTURE]:
            raise RuntimeError("AutoConfig target architecture drift")
        _restore_tested_qwen_config_path()
        super().setup()


def main(config_path: str | None = None) -> None:
    cfg = parse_args_and_load_config(config_path)
    trainer = ApodexTrainDFlash2Recipe(cfg)
    trainer.setup()
    trainer.run_train_validation_loop()


if __name__ == "__main__":
    main()
