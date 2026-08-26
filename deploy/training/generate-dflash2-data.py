#!/usr/bin/env python3
"""Regenerate DFlash2 assistant responses through the pinned live Apodex target."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import pathlib
import socket
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

from dflash2_contract import DATASET_SCHEMA, load_contract


def fail(message: str) -> None:
    raise SystemExit(f"generate-dflash2-data: {message}")


def request_json(base_url: str, path: str, payload: dict[str, Any] | None, timeout: float) -> dict[str, Any]:
    url = urllib.parse.urljoin(base_url.rstrip("/") + "/", path.lstrip("/"))
    data = None
    headers = {"Accept": "application/json"}
    method = "GET"
    if payload is not None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json"
        method = "POST"
    request = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read()
    except (urllib.error.URLError, TimeoutError, socket.timeout) as exc:
        raise RuntimeError(f"request failed for {url}: {exc}") from exc
    try:
        value = json.loads(body)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"non-JSON response from {url}: {exc}") from exc
    if not isinstance(value, dict):
        raise RuntimeError(f"response from {url} is not a JSON object")
    return value


def load_prompt_rows(path: pathlib.Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    with path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, 1):
            try:
                row = json.loads(raw_line)
            except json.JSONDecodeError as exc:
                fail(f"invalid prompt JSON at {path}:{line_number}: {exc}")
            if not isinstance(row, dict):
                fail(f"prompt row must be an object at {path}:{line_number}")
            prompt_id = row.get("prompt_id")
            prompt = row.get("prompt")
            prompt_sha256 = row.get("prompt_sha256")
            tokenization = row.get("tokenization")
            if not isinstance(prompt_id, str) or not prompt_id or prompt_id in seen:
                fail(f"invalid or duplicate prompt_id at {path}:{line_number}")
            if not isinstance(prompt, str) or not prompt.strip():
                fail(f"empty prompt at {path}:{line_number}")
            if hashlib.sha256(prompt.encode("utf-8")).hexdigest() != prompt_sha256:
                fail(f"prompt digest mismatch at {path}:{line_number}")
            if (
                not isinstance(tokenization, dict)
                or not isinstance(tokenization.get("prompt_tokens"), int)
                or tokenization["prompt_tokens"] <= 0
            ):
                fail(f"prompt tokenization metadata drift at {path}:{line_number}")
            seen.add(prompt_id)
            rows.append(row)
    if not rows:
        fail(f"prompt input is empty: {path}")
    return rows


def existing_ids(path: pathlib.Path) -> set[str]:
    if not path.exists():
        return set()
    result: set[str] = set()
    with path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, 1):
            try:
                row = json.loads(raw_line)
            except json.JSONDecodeError as exc:
                fail(f"cannot resume from invalid JSON at {path}:{line_number}: {exc}")
            sample_id = row.get("sample_id") if isinstance(row, dict) else None
            if not isinstance(sample_id, str) or not sample_id or sample_id in result:
                fail(f"cannot resume from invalid or duplicate sample_id at {path}:{line_number}")
            result.add(sample_id)
    return result


def generate_one(
    row: dict[str, Any],
    *,
    base_url: str,
    served_model_id: str,
    contract: dict[str, Any],
    split: str,
    max_tokens: int,
    timeout: float,
    retries: int,
) -> dict[str, Any]:
    prompt = row["prompt"]
    body = {
        "model": served_model_id,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    last_error: BaseException | None = None
    started = time.time()
    for attempt in range(retries + 1):
        try:
            response = request_json(base_url, "/v1/chat/completions", body, timeout)
            choices = response.get("choices")
            if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
                raise RuntimeError("target response must contain exactly one choice")
            message = choices[0].get("message")
            if not isinstance(message, dict):
                raise RuntimeError("target response choice omits message")
            content = message.get("content")
            if not isinstance(content, str) or not content.strip():
                raise RuntimeError("target returned an empty assistant response")
            reasoning = message.get("reasoning_content")
            if isinstance(reasoning, str) and reasoning.strip():
                raise RuntimeError("target emitted reasoning despite enable_thinking=false")
            generated_at = time.time()
            response_sha256 = hashlib.sha256(content.encode("utf-8")).hexdigest()
            return {
                "schema": DATASET_SCHEMA,
                "sample_id": row["prompt_id"],
                "group_id": row["prompt_id"],
                "split": split,
                "secret_free": True,
                "messages": [
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": content},
                ],
                "prompt": {
                    "sha256": row["prompt_sha256"],
                    "tokenization": row["tokenization"],
                    "source": row.get("source"),
                    "selection": row.get("selection"),
                },
                "target_generation": {
                    "model_id": contract["target"]["model_id"],
                    "served_model_id": served_model_id,
                    "revision": contract["target"]["revision"],
                    "thinking": False,
                    "generated_by_target": True,
                    "temperature": 0.0,
                    "max_tokens": max_tokens,
                    "finish_reason": choices[0].get("finish_reason"),
                    "response_id": response.get("id"),
                    "usage": response.get("usage"),
                    "response_sha256": response_sha256,
                    "attempts": attempt + 1,
                    "latency_seconds": generated_at - started,
                    "generated_at_unix": generated_at,
                },
            }
        except (RuntimeError, urllib.error.HTTPError) as exc:
            last_error = exc
            if attempt < retries:
                time.sleep(min(2**attempt, 8))
    raise RuntimeError(f"{row['prompt_id']}: {last_error}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", type=pathlib.Path, required=True)
    parser.add_argument("--prompts", type=pathlib.Path, required=True)
    parser.add_argument("--output", type=pathlib.Path, required=True)
    parser.add_argument("--errors", type=pathlib.Path, required=True)
    parser.add_argument("--split", choices=("train", "validation"), required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--concurrency", type=int, default=3)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.concurrency <= 0 or args.max_tokens <= 0 or args.timeout <= 0 or args.retries < 0:
        fail("concurrency, max tokens, and timeout must be positive; retries cannot be negative")

    contract = load_contract(args.contract.expanduser().resolve())
    if args.max_tokens != contract["dataset"]["maximum_target_response_tokens"]:
        fail(
            f"--max-tokens must equal the contract: {args.max_tokens} != "
            f"{contract['dataset']['maximum_target_response_tokens']}"
        )
    served_model_id = contract["target"]["served_model_id"]
    model_list = request_json(args.base_url, "/v1/models", None, min(args.timeout, 30.0))
    advertised = {
        row.get("id")
        for row in model_list.get("data", [])
        if isinstance(row, dict) and isinstance(row.get("id"), str)
    }
    if served_model_id not in advertised:
        fail(f"live endpoint does not advertise pinned served model {served_model_id!r}: {sorted(advertised)}")

    prompts = load_prompt_rows(args.prompts.expanduser().resolve())
    output_path = args.output.expanduser().resolve()
    errors_path = args.errors.expanduser().resolve()
    if not args.resume and (output_path.exists() or errors_path.exists()):
        fail("output or errors file already exists; use --resume or choose fresh paths")
    completed = existing_ids(output_path) if args.resume else set()
    prompt_ids = {row["prompt_id"] for row in prompts}
    unknown_completed = sorted(completed - prompt_ids)
    if unknown_completed:
        fail(f"resume output contains IDs outside the selected prompt set: {unknown_completed[:3]}")
    pending = [row for row in prompts if row["prompt_id"] not in completed]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    errors_path.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if args.resume else "x"
    lock = threading.Lock()
    success = 0
    errors = 0
    with output_path.open(mode, encoding="utf-8") as output_handle, errors_path.open(mode, encoding="utf-8") as error_handle:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as executor:
            futures = {
                executor.submit(
                    generate_one,
                    row,
                    base_url=args.base_url,
                    served_model_id=served_model_id,
                    contract=contract,
                    split=args.split,
                    max_tokens=args.max_tokens,
                    timeout=args.timeout,
                    retries=args.retries,
                ): row
                for row in pending
            }
            for completed_count, future in enumerate(concurrent.futures.as_completed(futures), 1):
                source = futures[future]
                try:
                    result = future.result()
                except BaseException as exc:
                    result = {"sample_id": source["prompt_id"], "split": args.split, "error": str(exc)}
                    with lock:
                        error_handle.write(json.dumps(result, ensure_ascii=False, sort_keys=True) + "\n")
                        error_handle.flush()
                    errors += 1
                else:
                    with lock:
                        output_handle.write(json.dumps(result, ensure_ascii=False, sort_keys=True) + "\n")
                        output_handle.flush()
                    success += 1
                if completed_count % 25 == 0 or completed_count == len(pending):
                    print(
                        json.dumps(
                            {
                                "completed_this_run": completed_count,
                                "pending_at_start": len(pending),
                                "success_this_run": success,
                                "errors_this_run": errors,
                                "resumed_rows": len(completed),
                            },
                            sort_keys=True,
                        ),
                        flush=True,
                    )
        os.fsync(output_handle.fileno())
        os.fsync(error_handle.fileno())
    if errors:
        fail(f"target regeneration completed with {errors} errors; inspect {errors_path} and resume")


if __name__ == "__main__":
    main()
