#!/usr/bin/env python3
import argparse
import hashlib
import json
import pathlib
import tempfile
import time
import urllib.error
import urllib.request


def fail(message: str) -> None:
    raise SystemExit(f"probe-context: {message}")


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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run an exact-token MLX context-capacity probe")
    parser.add_argument("--base-url", default="http://127.0.0.1:18084")
    parser.add_argument("--model-dir", type=pathlib.Path, required=True)
    parser.add_argument("--target-prompt-tokens", type=int, required=True)
    parser.add_argument("--repeat-unit", default=" x")
    parser.add_argument("--timeout", type=float, default=7200.0)
    parser.add_argument("--receipt", type=pathlib.Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.target_prompt_tokens < 32:
        fail("target prompt must contain at least 32 tokens")
    if not args.repeat_unit or len(args.repeat_unit.encode("utf-8")) > 64:
        fail("repeat unit must contain 1-64 UTF-8 bytes")

    from mlx_lm.tokenizer_utils import load as load_tokenizer

    model_dir = args.model_dir.resolve()
    tokenizer = load_tokenizer(model_dir)
    template_args = {"enable_thinking": False, "identity_mode": "fallback"}
    system_message = "Emit one concise continuation token."

    cache: dict[int, tuple[str, list[int]]] = {}

    def render(repetitions: int) -> tuple[str, list[int]]:
        if repetitions not in cache:
            content = args.repeat_unit * repetitions
            messages = [
                {"role": "system", "content": system_message},
                {"role": "user", "content": content},
            ]
            tokens = tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=True,
                **template_args,
            )
            cache[repetitions] = content, tokens
        return cache[repetitions]

    low = 0
    high = max(1, args.target_prompt_tokens)
    while len(render(high)[1]) < args.target_prompt_tokens:
        high *= 2
        if high > args.target_prompt_tokens * 64:
            fail("repeat unit cannot reach the requested token count within the safety bound")
    while low <= high:
        midpoint = (low + high) // 2
        observed = len(render(midpoint)[1])
        if observed < args.target_prompt_tokens:
            low = midpoint + 1
        elif observed > args.target_prompt_tokens:
            high = midpoint - 1
        else:
            low = midpoint
            high = midpoint
            break

    content, prompt_tokens = render(low)
    if len(prompt_tokens) != args.target_prompt_tokens:
        fail(
            f"repeat unit could not produce exactly {args.target_prompt_tokens} tokens; "
            f"nearest observed count is {len(prompt_tokens)}"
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
        "messages": [
            {"role": "system", "content": system_message},
            {"role": "user", "content": content},
        ],
        "temperature": 0,
        "max_tokens": 1,
        "seed": 62583,
    }
    response, elapsed, response_hash = request(
        base_url, "/v1/chat/completions", payload, args.timeout
    )
    usage = response.get("usage") or {}
    if usage.get("prompt_tokens") != args.target_prompt_tokens:
        fail(
            f"server reported {usage.get('prompt_tokens')!r} prompt tokens, "
            f"expected {args.target_prompt_tokens}"
        )
    if not response.get("choices"):
        fail("context probe returned no completion choice")

    receipt = {
        "schema_version": 1,
        "backend": "mlx-lm-context-capacity",
        "base_url": base_url,
        "model": model_id,
        "target_prompt_tokens": args.target_prompt_tokens,
        "tokenized_prompt_tokens": len(prompt_tokens),
        "repeat_unit_sha256": hashlib.sha256(args.repeat_unit.encode("utf-8")).hexdigest(),
        "request_content_bytes": len(content.encode("utf-8")),
        "seconds": elapsed,
        "response_sha256": response_hash,
        "usage": usage,
        "status": "pass",
    }
    if args.receipt:
        atomic_json(args.receipt.resolve(), receipt)
    print(json.dumps(receipt, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
