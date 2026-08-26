#!/usr/bin/env python3
import json
import pathlib
import sys


def fail(message: str) -> None:
    raise SystemExit(f"profile-runtime-preflight: {message}")


if len(sys.argv) != 3:
    fail("usage: profile-runtime-preflight.py <profile.json> <overlay-model-dir>")

profile_path = pathlib.Path(sys.argv[1]).resolve()
model_dir = pathlib.Path(sys.argv[2]).resolve()
profile = json.loads(profile_path.read_text(encoding="utf-8"))
config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))

from mlx_lm.models.qwen3_5 import TextModelArgs
from mlx_lm.models.rope_utils import initialize_rope
from mlx_lm.tokenizer_utils import load as load_tokenizer
from mlx_lm.utils import _get_classes

model_class, model_args_class = _get_classes(config)
if model_class.__module__ != "mlx_lm.models.qwen3_5_moe":
    fail(f"wrong model class: {model_class.__module__}.{model_class.__name__}")
outer_args = model_args_class.from_dict(config)
text_args = TextModelArgs.from_dict(outer_args.text_config)
advertised_context = profile.get("advertised_max_tokens")
runtime_context = profile.get("text_config", {}).get("max_position_embeddings")
if text_args.max_position_embeddings != runtime_context:
    fail("resolved model context differs from profile")
if not isinstance(advertised_context, int) or advertised_context > runtime_context:
    fail("advertised context exceeds the resolved model context")
rope = text_args.rope_scaling or {}
if rope.get("type") != "yarn":
    fail(f"resolved RoPE is not YaRN: {rope.get('type')!r}")
profile_rope = profile.get("text_config", {}).get("rope_parameters", {})
for field in ("factor", "original_max_position_embeddings", "mrope_section", "mrope_interleaved"):
    if rope.get(field) != profile_rope.get(field):
        fail(f"resolved YaRN field differs: {field}")

rotary_dims = int(text_args.head_dim * text_args.partial_rotary_factor)
rotary = initialize_rope(
    rotary_dims,
    base=text_args.rope_theta,
    traditional=False,
    scaling_config=rope,
    max_position_embeddings=text_args.max_position_embeddings,
)
if type(rotary).__name__ != "YarnRoPE":
    fail(f"MLX did not construct YarnRoPE: {type(rotary).__name__}")

tokenizer = load_tokenizer(model_dir)
if tokenizer.model_max_length != advertised_context:
    fail(f"overlay tokenizer context differs: {tokenizer.model_max_length}")
if not tokenizer.has_tool_calling or tokenizer.tool_parser is None:
    fail("overlay tokenizer lost structured tool parsing")
if tokenizer.tool_parser.__module__ != "mlx_lm.tool_parsers.qwen3_coder":
    fail(f"wrong overlay tool parser: {tokenizer.tool_parser.__module__}")

print(
    "profile-runtime-preflight: "
    f"profile={profile['id']} runtime_context={text_args.max_position_embeddings} "
    f"advertised_context={advertised_context} "
    f"factor={rope['factor']} rope={type(rotary).__name__} "
    f"tokenizer_context={tokenizer.model_max_length} "
    f"tool_parser={tokenizer.tool_parser.__module__} status=OK"
)
