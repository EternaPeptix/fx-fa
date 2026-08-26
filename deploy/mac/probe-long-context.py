#!/usr/bin/env python3
"""Probe exact-token long-context retrieval through a required structured tool call."""

import argparse
import gc
import hashlib
import json
import pathlib
import tempfile
import time
import urllib.error
import urllib.request


NEEDLES = (
    ("atlas_key", "cobalt-417"),
    ("beacon_key", "juniper-862"),
    ("cedar_key", "saffron-305"),
)
SEGMENT_WEIGHTS = (1, 4, 4, 1)


def fail(message: str) -> None:
    raise SystemExit(f"probe-long-context: {message}")


def request(base_url: str, path: str, payload: dict | None, timeout: float):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"} if data is not None else {}
    call = urllib.request.Request(base_url + path, data=data, headers=headers)
    started = time.monotonic()
    try:
        with urllib.request.urlopen(call, timeout=timeout) as response:
            body = response.read()
            status = response.status
    except urllib.error.HTTPError as error:
        body = error.read()
        raise RuntimeError(f"{path} returned HTTP {error.code}: {body[:1000]!r}") from error
    elapsed = time.monotonic() - started
    if status != 200:
        raise RuntimeError(f"{path} returned HTTP {status}")
    return json.loads(body), elapsed, hashlib.sha256(body).hexdigest()


def atomic_json(path: pathlib.Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=path.parent,
        prefix=path.name + ".",
        suffix=".tmp",
        delete=False,
    ) as output:
        json.dump(value, output, indent=2, sort_keys=True)
        output.write("\n")
        temporary = pathlib.Path(output.name)
    temporary.replace(path)


def split_repetitions(total: int) -> tuple[int, int, int, int]:
    if total < 0:
        raise ValueError("total repetitions cannot be negative")
    weight_total = sum(SEGMENT_WEIGHTS)
    selected = [total * weight // weight_total for weight in SEGMENT_WEIGHTS]
    selected[-1] += total - sum(selected)
    return tuple(selected)  # type: ignore[return-value]


def build_content(repetitions: int, repeat_unit: str) -> str:
    segments = split_repetitions(repetitions)
    parts: list[str] = []
    for index, (name, value) in enumerate(NEEDLES):
        parts.append(repeat_unit * segments[index])
        parts.append(f"\nBEGIN_LEDGER_RECORD\n{name}={value}\nEND_LEDGER_RECORD\n")
    parts.append(repeat_unit * segments[-1])
    parts.append(
        "\nQUESTION: Call report_ledger exactly once with the recorded values for "
        "atlas_key, beacon_key, and cedar_key.\n"
    )
    return "".join(parts)


def tool_definition() -> dict:
    properties = {name: {"type": "string"} for name, _ in NEEDLES}
    return {
        "type": "function",
        "function": {
            "name": "report_ledger",
            "description": "Report the three values retrieved from the supplied ledger.",
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": [name for name, _ in NEEDLES],
                "additionalProperties": False,
            },
        },
    }


def expected_arguments() -> dict[str, str]:
    return dict(NEEDLES)


def parsed_arguments(response: dict) -> dict:
    choices = response.get("choices") or []
    if len(choices) != 1:
        fail(f"expected one completion choice, observed {len(choices)}")
    tool_calls = choices[0].get("message", {}).get("tool_calls") or []
    if len(tool_calls) != 1:
        fail(f"expected one parsed tool call, observed {len(tool_calls)}")
    function = tool_calls[0].get("function") or {}
    if function.get("name") != "report_ledger":
        fail(f"unexpected tool name: {function.get('name')!r}")
    try:
        arguments = json.loads(function.get("arguments") or "{}")
    except json.JSONDecodeError as error:
        fail(f"tool arguments are not JSON: {error}")
    if arguments != expected_arguments():
        fail(f"retrieved ledger values differ: {arguments!r}")
    return arguments


def exact_render(tokenizer, target: int, repeat_unit: str, messages_prefix: list[dict], tools: list[dict]):
    template_args = {"enable_thinking": False, "identity_mode": "fallback"}

    def render(repetitions: int):
        content = build_content(repetitions, repeat_unit)
        messages = [*messages_prefix, {"role": "user", "content": content}]
        tokens = tokenizer.apply_chat_template(
            messages,
            tools=tools,
            add_generation_prompt=True,
            **template_args,
        )
        return content, tokens

    empty_content, empty_tokens = render(0)
    base = len(empty_tokens)
    del empty_content, empty_tokens
    if base > target:
        fail(f"target {target} is smaller than the fixed tool prompt ({base} tokens)")

    guess = target - base
    seen: set[int] = set()
    for _ in range(16):
        if guess in seen:
            break
        seen.add(guess)
        content, tokens = render(guess)
        observed = len(tokens)
        if observed == target:
            return content, tokens
        adjustment = target - observed
        del content, tokens
        gc.collect()
        guess = max(0, guess + adjustment)

    low = 0
    high = max(target, guess + 1)
    while low <= high:
        midpoint = (low + high) // 2
        content, tokens = render(midpoint)
        observed = len(tokens)
        if observed == target:
            return content, tokens
        del content, tokens
        gc.collect()
        if observed < target:
            low = midpoint + 1
        else:
            high = midpoint - 1
    fail(f"repeat unit cannot produce exactly {target} tool-prompt tokens")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:18084")
    parser.add_argument("--model-dir", type=pathlib.Path, required=True)
    parser.add_argument("--target-prompt-tokens", type=int, required=True)
    parser.add_argument("--repeat-unit", default=" x")
    parser.add_argument("--timeout", type=float, default=7200.0)
    parser.add_argument("--receipt", type=pathlib.Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.target_prompt_tokens < 512:
        fail("target prompt must contain at least 512 tokens")
    if not args.repeat_unit or len(args.repeat_unit.encode("utf-8")) > 64:
        fail("repeat unit must contain 1-64 UTF-8 bytes")

    from mlx_lm.tokenizer_utils import load as load_tokenizer

    model_dir = args.model_dir.resolve()
    tokenizer = load_tokenizer(model_dir)
    tools = [tool_definition()]
    messages_prefix = [
        {
            "role": "system",
            "content": (
                "Retrieve ledger values from the full user context. Do not infer missing values. "
                "Use the supplied tool exactly once and emit no prose."
            ),
        }
    ]
    content, prompt_tokens = exact_render(
        tokenizer,
        args.target_prompt_tokens,
        args.repeat_unit,
        messages_prefix,
        tools,
    )

    base_url = args.base_url.rstrip("/")
    model_id = str(model_dir)
    health, _, _ = request(base_url, "/health", None, min(args.timeout, 30.0))
    if health != {"status": "ok"}:
        fail(f"unexpected health response: {health!r}")
    models, _, _ = request(base_url, "/v1/models", None, min(args.timeout, 30.0))
    if model_id not in [entry.get("id") for entry in models.get("data", [])]:
        fail("endpoint does not advertise the exact requested model directory")

    payload = {
        "model": model_id,
        "messages": [*messages_prefix, {"role": "user", "content": content}],
        "tools": tools,
        "tool_choice": "required",
        "temperature": 0,
        "max_tokens": 192,
        "seed": 62583,
    }
    response, elapsed, response_hash = request(
        base_url,
        "/v1/chat/completions",
        payload,
        args.timeout,
    )
    arguments = parsed_arguments(response)
    usage = response.get("usage") or {}
    if usage.get("prompt_tokens") != args.target_prompt_tokens:
        fail(
            f"server reported {usage.get('prompt_tokens')!r} prompt tokens, "
            f"expected {args.target_prompt_tokens}"
        )

    needle_offsets = {}
    for name, value in NEEDLES:
        character_offset = content.index(value)
        needle_offsets[name] = {
            "content_byte_offset": len(content[:character_offset].encode("utf-8")),
            "content_token_offset": len(tokenizer.encode(content[:character_offset])),
        }
    canonical_arguments = json.dumps(arguments, sort_keys=True, separators=(",", ":")).encode("utf-8")
    receipt = {
        "schema_version": 1,
        "backend": "mlx-lm-long-context-retrieval",
        "base_url": base_url,
        "model": model_id,
        "target_prompt_tokens": args.target_prompt_tokens,
        "tokenized_prompt_tokens": len(prompt_tokens),
        "request_content_bytes": len(content.encode("utf-8")),
        "repeat_unit_sha256": hashlib.sha256(args.repeat_unit.encode("utf-8")).hexdigest(),
        "needle_offsets": needle_offsets,
        "expected_arguments_sha256": hashlib.sha256(canonical_arguments).hexdigest(),
        "response_sha256": response_hash,
        "seconds": elapsed,
        "usage": usage,
        "status": "pass",
    }
    if args.receipt:
        atomic_json(args.receipt.resolve(), receipt)
    print(json.dumps(receipt, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
