#!/usr/bin/env python3
"""Benchmark fail-closed speculative execution of a pure structured tool."""

import argparse
import concurrent.futures
import hashlib
import json
import pathlib
import re
import statistics
import tempfile
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone


TOOL_NAME = "checksum_lookup"


def fail(message: str) -> None:
    raise SystemExit(f"bench-spec-tool: {message}")


def request(
    base_url: str,
    path: str,
    payload: dict | None,
    timeout: float,
    parse_json: bool = True,
):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"} if data is not None else {}
    call = urllib.request.Request(base_url.rstrip("/") + path, data=data, headers=headers)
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
    if parse_json:
        try:
            parsed = json.loads(body)
        except json.JSONDecodeError as error:
            raise RuntimeError(f"{path} returned a non-JSON success body: {body[:200]!r}") from error
    else:
        parsed = body.decode("utf-8", errors="replace")
    return parsed, elapsed, hashlib.sha256(body).hexdigest()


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


def tool_definition() -> dict:
    return {
        "type": "function",
        "function": {
            "name": TOOL_NAME,
            "description": "Return the SHA-256 digest of a non-secret payload.",
            "parameters": {
                "type": "object",
                "properties": {"payload": {"type": "string"}},
                "required": ["payload"],
                "additionalProperties": False,
            },
        },
    }


def target_messages(payload: str, padding_units: int) -> list[dict]:
    padding = " archival context." * padding_units
    return [
        {
            "role": "system",
            "content": (
                "Call checksum_lookup exactly once with the user's PAYLOAD. After receiving the "
                "tool result, reply with only its 64 lowercase hexadecimal SHA-256 characters."
            ),
        },
        {"role": "user", "content": f"{padding}\nPAYLOAD: {payload}"},
    ]


def shadow_messages(payload: str) -> list[dict]:
    return [
        {
            "role": "system",
            "content": "Predict the required checksum_lookup call. Emit one tool call and no prose.",
        },
        {"role": "user", "content": f"PAYLOAD: {payload}"},
    ]


def tool_payload(model: str, messages: list[dict], seed: int) -> dict:
    return {
        "model": model,
        "messages": messages,
        "tools": [tool_definition()],
        "tool_choice": "required",
        "chat_template_kwargs": {"enable_thinking": False},
        "temperature": 0,
        "max_tokens": 512,
        "seed": seed,
    }


def parsed_call(
    response: dict, expected_payload: str, label: str = "completion"
) -> dict:
    choices = response.get("choices") or []
    if len(choices) != 1:
        fail(f"{label}: expected one completion choice, observed {len(choices)}")
    message = choices[0].get("message") or {}
    calls = message.get("tool_calls") or []
    if len(calls) != 1:
        content = message.get("content")
        content_bytes = content.encode("utf-8") if isinstance(content, str) else b""
        fail(
            f"{label}: expected one parsed tool call, observed {len(calls)}; "
            f"finish_reason={choices[0].get('finish_reason')!r} "
            f"content_bytes={len(content_bytes)} "
            f"content_sha256={hashlib.sha256(content_bytes).hexdigest()}"
        )
    call = calls[0]
    function = call.get("function") or {}
    if function.get("name") != TOOL_NAME:
        fail(f"{label}: unexpected tool name: {function.get('name')!r}")
    try:
        arguments = json.loads(function.get("arguments") or "{}")
    except json.JSONDecodeError as error:
        fail(f"{label}: tool arguments are not JSON: {error}")
    if arguments != {"payload": expected_payload}:
        fail(f"{label}: tool arguments differ from the requested payload: {arguments!r}")
    call_id = call.get("id")
    if not isinstance(call_id, str) or not call_id:
        fail(f"{label}: tool call has no id")
    canonical = json.dumps(arguments, sort_keys=True, separators=(",", ":"))
    return {
        "id": call_id,
        "message": {
            "role": "assistant",
            "content": message.get("content"),
            "tool_calls": calls,
        },
        "arguments": arguments,
        "key": hashlib.sha256(f"{TOOL_NAME}\0{canonical}".encode("utf-8")).hexdigest(),
    }


def execute_tool(payload: str, delay_ms: int) -> dict:
    if delay_ms:
        time.sleep(delay_ms / 1000.0)
    return {"sha256": hashlib.sha256(payload.encode("utf-8")).hexdigest()}


def final_payload(model: str, messages: list[dict], call: dict, result: dict, seed: int) -> dict:
    return {
        "model": model,
        "messages": [
            *messages,
            call["message"],
            {
                "role": "tool",
                "tool_call_id": call["id"],
                "name": TOOL_NAME,
                "content": json.dumps(result, sort_keys=True, separators=(",", ":")),
            },
        ],
        "chat_template_kwargs": {"enable_thinking": False},
        "temperature": 0,
        "max_tokens": 128,
        "seed": seed,
    }


def final_content(
    response: dict, expected_digest: str, label: str = "final completion"
) -> str:
    choices = response.get("choices") or []
    if len(choices) != 1:
        fail(f"{label}: expected one final completion choice, observed {len(choices)}")
    content = choices[0].get("message", {}).get("content")
    if not isinstance(content, str) or content.strip() != expected_digest:
        fail(f"{label}: final answer did not equal the exact tool digest: {content!r}")
    return content.strip()


def discover_model(base_url: str, requested: str | None, timeout: float) -> str:
    health, _, _ = request(base_url, "/health", None, min(timeout, 30.0), False)
    if health.strip().lower() not in ("ok", '{"status": "ok"}'):
        fail(f"unexpected health response from {base_url}: {health!r}")
    models, _, _ = request(base_url, "/v1/models", None, min(timeout, 30.0))
    model_ids = [entry.get("id") for entry in models.get("data", []) if entry.get("id")]
    if requested:
        if requested not in model_ids:
            fail(f"requested model {requested!r} is absent from {base_url}: {model_ids!r}")
        return requested
    if len(model_ids) != 1:
        fail(f"endpoint must advertise exactly one model when --model is omitted: {model_ids!r}")
    return model_ids[0]


def run_baseline(
    base_url: str,
    model: str,
    messages: list[dict],
    payload: str,
    delay_ms: int,
    timeout: float,
    seed: int,
) -> dict:
    started = time.monotonic()
    tool_response, tool_call_seconds, tool_call_hash = request(
        base_url,
        "/v1/chat/completions",
        tool_payload(model, messages, seed),
        timeout,
    )
    call = parsed_call(tool_response, payload, "baseline target tool call")
    tool_started = time.monotonic()
    result = execute_tool(payload, delay_ms)
    tool_seconds = time.monotonic() - tool_started
    final_response, final_seconds, final_hash = request(
        base_url,
        "/v1/chat/completions",
        final_payload(model, messages, call, result, seed),
        timeout,
    )
    expected_digest = result["sha256"]
    content = final_content(final_response, expected_digest, "baseline target final")
    return {
        "seconds": time.monotonic() - started,
        "tool_call_seconds": tool_call_seconds,
        "tool_seconds": tool_seconds,
        "final_seconds": final_seconds,
        "tool_call_response_sha256": tool_call_hash,
        "final_response_sha256": final_hash,
        "final_content_sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(),
        "target_call_key": call["key"],
        "target_usage": tool_response.get("usage"),
        "final_usage": final_response.get("usage"),
    }


def run_speculative(
    target_base_url: str,
    shadow_base_url: str,
    target_model: str,
    shadow_model: str,
    messages: list[dict],
    projected_messages: list[dict],
    payload: str,
    delay_ms: int,
    timeout: float,
    seed: int,
) -> dict:
    started = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
        target_future = executor.submit(
            request,
            target_base_url,
            "/v1/chat/completions",
            tool_payload(target_model, messages, seed),
            timeout,
        )
        shadow_future = executor.submit(
            request,
            shadow_base_url,
            "/v1/chat/completions",
            tool_payload(shadow_model, projected_messages, seed),
            timeout,
        )
        shadow_response, shadow_seconds, shadow_hash = shadow_future.result()
        shadow_ready_offset = time.monotonic() - started
        shadow_call = parsed_call(shadow_response, payload, "speculative shadow tool call")
        tool_future = executor.submit(execute_tool, payload, delay_ms)

        target_response, target_seconds, target_hash = target_future.result()
        target_ready_offset = time.monotonic() - started
        target_call = parsed_call(target_response, payload, "speculative target tool call")
        speculative_hit = shadow_call["key"] == target_call["key"]
        if speculative_hit:
            result = tool_future.result()
        else:
            tool_future.cancel()
            result = execute_tool(payload, delay_ms)
        tool_ready_offset = time.monotonic() - started

    final_response, final_seconds, final_hash = request(
        target_base_url,
        "/v1/chat/completions",
        final_payload(target_model, messages, target_call, result, seed),
        timeout,
    )
    expected_digest = result["sha256"]
    content = final_content(final_response, expected_digest, "speculative target final")
    return {
        "seconds": time.monotonic() - started,
        "target_tool_call_seconds": target_seconds,
        "shadow_tool_call_seconds": shadow_seconds,
        "shadow_ready_offset_seconds": shadow_ready_offset,
        "target_ready_offset_seconds": target_ready_offset,
        "tool_ready_offset_seconds": tool_ready_offset,
        "final_seconds": final_seconds,
        "speculative_hit": speculative_hit,
        "target_call_key": target_call["key"],
        "shadow_call_key": shadow_call["key"],
        "target_response_sha256": target_hash,
        "shadow_response_sha256": shadow_hash,
        "final_response_sha256": final_hash,
        "final_content_sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(),
        "target_usage": target_response.get("usage"),
        "shadow_usage": shadow_response.get("usage"),
        "final_usage": final_response.get("usage"),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-base-url", default="http://127.0.0.1:18089")
    parser.add_argument("--shadow-base-url")
    parser.add_argument("--model")
    parser.add_argument("--shadow-model")
    parser.add_argument("--harness-revision", required=True)
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--tool-delay-ms", type=int, default=1000)
    parser.add_argument("--target-padding-units", type=int, default=2048)
    parser.add_argument("--minimum-speedup", type=float, default=1.05)
    parser.add_argument("--timeout", type=float, default=900.0)
    parser.add_argument("--receipt", type=pathlib.Path)
    parser.add_argument("--require-promotion", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.iterations < 1 or args.iterations > 32:
        fail("iterations must be between 1 and 32")
    if args.tool_delay_ms < 0 or args.tool_delay_ms > 60000:
        fail("tool delay must be between 0 and 60000 ms")
    if args.target_padding_units < 0 or args.target_padding_units > 1000000:
        fail("target padding units must be between 0 and 1000000")
    if args.minimum_speedup <= 0:
        fail("minimum speedup must be positive")
    if not re.fullmatch(r"[0-9a-f]{40}", args.harness_revision):
        fail("--harness-revision must be an exact 40-character Git commit")

    target_base_url = args.target_base_url.rstrip("/")
    shadow_base_url = (args.shadow_base_url or target_base_url).rstrip("/")
    target_model = discover_model(target_base_url, args.model, args.timeout)
    shadow_model = discover_model(
        shadow_base_url,
        args.shadow_model or (target_model if shadow_base_url == target_base_url else None),
        args.timeout,
    )

    iterations = []
    for index in range(args.iterations):
        payload = f"apodex-spec-tool-62583b-{index:03d}"
        messages = target_messages(payload, args.target_padding_units)
        projected = shadow_messages(payload)
        seed = 62583 + index
        baseline = run_baseline(
            target_base_url,
            target_model,
            messages,
            payload,
            args.tool_delay_ms,
            args.timeout,
            seed,
        )
        speculative = run_speculative(
            target_base_url,
            shadow_base_url,
            target_model,
            shadow_model,
            messages,
            projected,
            payload,
            args.tool_delay_ms,
            args.timeout,
            seed,
        )
        if baseline["target_call_key"] != speculative["target_call_key"]:
            fail("baseline and speculative target calls differ")
        if baseline["final_content_sha256"] != speculative["final_content_sha256"]:
            fail("baseline and speculative final answers differ")
        if not speculative["speculative_hit"]:
            fail("shadow prediction did not match the target call")
        iterations.append(
            {
                "index": index,
                "payload_sha256": hashlib.sha256(payload.encode("utf-8")).hexdigest(),
                "baseline": baseline,
                "speculative": speculative,
                "speedup": baseline["seconds"] / speculative["seconds"],
            }
        )

    baseline_median = statistics.median(item["baseline"]["seconds"] for item in iterations)
    speculative_median = statistics.median(item["speculative"]["seconds"] for item in iterations)
    median_speedup = baseline_median / speculative_median
    promoted = median_speedup >= args.minimum_speedup
    receipt = {
        "schema_version": 1,
        "suite": "apodex-spec-tool-v1",
        "recorded_at": datetime.now(timezone.utc).isoformat(),
        "harness_revision": args.harness_revision,
        "target_base_url": target_base_url,
        "shadow_base_url": shadow_base_url,
        "target_model": target_model,
        "shadow_model": shadow_model,
        "shadow_mode": "programmatic_projection",
        "shared_endpoint": target_base_url == shadow_base_url,
        "iterations_requested": args.iterations,
        "tool_delay_ms": args.tool_delay_ms,
        "target_padding_units": args.target_padding_units,
        "policy": {
            "tool_class": "pure_local",
            "pure": True,
            "deterministic": True,
            "cancelable": True,
            "secret_input": False,
            "secret_result": False,
        },
        "iterations": iterations,
        "baseline_median_seconds": baseline_median,
        "speculative_median_seconds": speculative_median,
        "median_speedup": median_speedup,
        "minimum_speedup": args.minimum_speedup,
        "semantic_status": "pass",
        "promotion_status": "pass" if promoted else "hold",
        "status": "pass",
    }
    if args.receipt:
        atomic_json(args.receipt.resolve(), receipt)
    print(json.dumps(receipt, indent=2, sort_keys=True))
    if args.require_promotion and not promoted:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
