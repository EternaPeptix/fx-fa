#!/usr/bin/env python3
import argparse
import hashlib
import json
import pathlib
import tempfile
import time
import urllib.error
import urllib.request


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
    if not body:
        return None, elapsed, hashlib.sha256(body).hexdigest()
    try:
        parsed = json.loads(body)
    except json.JSONDecodeError:
        parsed = body.decode("utf-8", errors="replace")
    return parsed, elapsed, hashlib.sha256(body).hexdigest()


def canonical_message(response: dict) -> str:
    message = response["choices"][0]["message"]
    selected = {
        "content": message.get("content"),
        "reasoning_content": message.get("reasoning_content"),
        "tool_calls": message.get("tool_calls"),
    }
    return json.dumps(selected, sort_keys=True, separators=(",", ":"))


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
    parser = argparse.ArgumentParser(description="Probe the pinned Apodex Spark reference endpoint")
    parser.add_argument("--base-url", default="http://127.0.0.1:18080")
    parser.add_argument("--model", default="apodex-1.1-mini-62583b")
    parser.add_argument("--timeout", type=float, default=900.0)
    parser.add_argument("--receipt", type=pathlib.Path)
    parser.add_argument(
        "--context-tokens",
        "--native-context-tokens",
        dest="context_tokens",
        type=int,
        default=0,
    )
    parser.add_argument("--max-context-tokens", type=int, default=262144)
    parser.add_argument("--model-dir", type=pathlib.Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    base_url = args.base_url.rstrip("/")
    receipt = {
        "schema_version": 1,
        "base_url": base_url,
        "model": args.model,
        "checks": {},
    }

    _, elapsed, response_hash = request(base_url, "/health", None, min(args.timeout, 30.0))
    receipt["checks"]["health"] = {
        "status": "pass",
        "seconds": elapsed,
        "response_sha256": response_hash,
    }

    models, elapsed, response_hash = request(base_url, "/v1/models", None, min(args.timeout, 30.0))
    model_ids = [entry["id"] for entry in models.get("data", [])]
    if args.model not in model_ids:
        raise RuntimeError(f"served model {args.model!r} is absent from /v1/models: {model_ids!r}")
    receipt["checks"]["model_identity"] = {
        "status": "pass",
        "seconds": elapsed,
        "response_sha256": response_hash,
        "served_models": model_ids,
    }

    serial_payload = {
        "model": args.model,
        "messages": [
            {"role": "system", "content": "Return a concise answer."},
            {"role": "user", "content": "What is 19 multiplied by 23?"},
        ],
        "temperature": 0,
        "max_tokens": 128,
        "seed": 62583,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    first, first_seconds, first_hash = request(
        base_url, "/v1/chat/completions", serial_payload, args.timeout
    )
    second, second_seconds, second_hash = request(
        base_url, "/v1/chat/completions", serial_payload, args.timeout
    )
    first_message = canonical_message(first)
    second_message = canonical_message(second)
    if first_message != second_message:
        raise RuntimeError("two pinned serial requests produced different assistant messages")
    if not first["choices"][0]["message"].get("content"):
        raise RuntimeError("serial request returned no assistant content")
    receipt["checks"]["serial_exact_repeat"] = {
        "status": "pass",
        "first_seconds": first_seconds,
        "second_seconds": second_seconds,
        "first_response_sha256": first_hash,
        "second_response_sha256": second_hash,
        "assistant_message_sha256": hashlib.sha256(first_message.encode("utf-8")).hexdigest(),
        "usage": first.get("usage"),
    }

    nonce = "apodex-reference-62583b"
    tool_payload = {
        "model": args.model,
        "messages": [
            {"role": "system", "content": "Use the supplied tool exactly once."},
            {"role": "user", "content": f"Call echo_nonce with nonce {nonce}."},
        ],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "echo_nonce",
                    "description": "Echo a validation nonce.",
                    "parameters": {
                        "type": "object",
                        "properties": {"nonce": {"type": "string"}},
                        "required": ["nonce"],
                        "additionalProperties": False,
                    },
                },
            }
        ],
        "tool_choice": "required",
        "temperature": 0,
        "max_tokens": 256,
        "seed": 62583,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    tool_response, elapsed, response_hash = request(
        base_url, "/v1/chat/completions", tool_payload, args.timeout
    )
    tool_calls = tool_response["choices"][0]["message"].get("tool_calls") or []
    if len(tool_calls) != 1:
        raise RuntimeError(f"expected one parsed tool call, observed {len(tool_calls)}")
    function = tool_calls[0].get("function", {})
    arguments = json.loads(function.get("arguments") or "{}")
    if function.get("name") != "echo_nonce" or arguments != {"nonce": nonce}:
        raise RuntimeError(f"unexpected parsed tool call: {function!r}")
    receipt["checks"]["structured_tool_call"] = {
        "status": "pass",
        "seconds": elapsed,
        "response_sha256": response_hash,
        "usage": tool_response.get("usage"),
    }

    if args.context_tokens:
        if args.model_dir is None:
            raise RuntimeError("--model-dir is required with --context-tokens")
        if not 1 <= args.context_tokens < args.max_context_tokens:
            raise RuntimeError(
                "context probe must be positive and smaller than --max-context-tokens"
            )
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
        candidate = tokenizer.encode("x", add_special_tokens=False)
        if len(candidate) != 1:
            raise RuntimeError(f"expected a one-token probe string, observed {candidate!r}")
        native_payload = {
            "input_ids": [candidate[0]] * args.context_tokens,
            "sampling_params": {"temperature": 0, "max_new_tokens": 1},
        }
        native_response, elapsed, response_hash = request(
            base_url, "/generate", native_payload, args.timeout
        )
        prompt_tokens = native_response.get("meta_info", {}).get("prompt_tokens")
        if prompt_tokens != args.context_tokens:
            raise RuntimeError(
                f"context probe expected {args.context_tokens} prompt tokens, "
                f"server reported {prompt_tokens!r}"
            )
        receipt["checks"]["context_capacity"] = {
            "status": "pass",
            "tokens": args.context_tokens,
            "max_context_tokens": args.max_context_tokens,
            "seconds": elapsed,
            "response_sha256": response_hash,
        }

    receipt["status"] = "pass"
    if args.receipt:
        atomic_json(args.receipt.resolve(), receipt)
    print(json.dumps(receipt, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
