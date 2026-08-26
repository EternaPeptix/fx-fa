#!/usr/bin/env python3
"""Exact non-thinking tokenizer helpers shared by DFlash2 selection and training."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from typing import Any


NON_THINKING_TEMPLATE_PREFIX = "{%- set enable_thinking = false -%}\n"


def fail(message: str) -> None:
    raise RuntimeError(f"dflash2-tokenization: {message}")


def force_non_thinking_chat_template(tokenizer: Any) -> dict[str, str]:
    """Pin Qwen's template to non-thinking mode without changing tokenizer files."""
    template = getattr(tokenizer, "chat_template", None)
    if not isinstance(template, str) or not template:
        fail("target tokenizer does not expose one string chat template")
    if "enable_thinking" not in template:
        fail("target chat template omits the reviewed enable_thinking seam")
    original = template
    if not template.startswith(NON_THINKING_TEMPLATE_PREFIX):
        template = NON_THINKING_TEMPLATE_PREFIX + template
        tokenizer.chat_template = template
    probe = tokenizer.apply_chat_template(
        [{"role": "user", "content": "APODEX_TEMPLATE_PROBE"}],
        tokenize=False,
        add_generation_prompt=True,
    )
    if not isinstance(probe, str) or "APODEX_TEMPLATE_PROBE" not in probe:
        fail("target chat template probe did not render the user message")
    return {
        "mode": "enable_thinking_false_template_prefix",
        "original_sha256": hashlib.sha256(original.encode("utf-8")).hexdigest(),
        "effective_sha256": hashlib.sha256(template.encode("utf-8")).hexdigest(),
        "probe_sha256": hashlib.sha256(probe.encode("utf-8")).hexdigest(),
    }


def load_training_tokenizer(model_dir: str):
    from nemo_automodel._transformers.auto_tokenizer import NeMoAutoTokenizer

    tokenizer = NeMoAutoTokenizer.from_pretrained(
        model_dir,
        trust_remote_code=False,
        local_files_only=True,
    )
    metadata = force_non_thinking_chat_template(tokenizer)
    return tokenizer, metadata


def prompt_token_count(tokenizer: Any, prompt: str) -> int:
    token_ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=True,
        add_generation_prompt=True,
    )
    if isinstance(token_ids, Mapping):
        token_ids = token_ids.get("input_ids")
    if hasattr(token_ids, "tolist"):
        token_ids = token_ids.tolist()
    if isinstance(token_ids, list) and len(token_ids) == 1 and isinstance(token_ids[0], list):
        token_ids = token_ids[0]
    if not isinstance(token_ids, list) or not token_ids or not all(isinstance(token_id, int) for token_id in token_ids):
        fail("target chat template returned invalid prompt token IDs")
    return len(token_ids)
