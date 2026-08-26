#!/usr/bin/env python3
import argparse
import hashlib
import importlib.metadata
import json
import pathlib
import socket
import statistics
import tempfile
import time
import urllib.error
import urllib.request


SUITE_VERSION = "apodex-decode-v1"
PROMPTS = [
    (
        "b-tree",
        "Explain how a B-tree splits a full node during insertion. Use a concrete order-5 example and finish with two invariants.",
    ),
    (
        "rust-parser",
        "Write a compact Rust function that parses a comma-separated list of signed 64-bit integers without panicking. Explain the error type after the code.",
    ),
    (
        "incident",
        "Draft a concise incident timeline for a service that became slow at 09:14, exhausted its connection pool at 09:18, recovered at 09:27, and received a permanent fix at 11:05.",
    ),
    (
        "probability",
        "A fair coin is flipped until either HHT or THH appears. Derive which pattern is expected to appear first and explain the state transitions.",
    ),
    (
        "json-schema",
        "Describe a JSON schema for a job queue item with an id, priority from 0 through 9, an RFC 3339 creation time, and exactly one of shell_command or http_request.",
    ),
    (
        "memory-model",
        "Compare acquire-release ordering with sequential consistency using a two-thread message-passing example. State what each ordering guarantees.",
    ),
    (
        "editorial",
        "Write a short editorial arguing for local-first observability in a small private compute cluster. Include one serious counterargument and rebut it.",
    ),
    (
        "algorithm",
        "Give pseudocode for finding all strongly connected components with Tarjan's algorithm, then explain why each vertex is pushed and popped at most once.",
    ),
]


def request(base_url: str, payload: dict, timeout: float):
    data = json.dumps(payload).encode("utf-8")
    call = urllib.request.Request(
        base_url.rstrip("/") + "/generate",
        data=data,
        headers={"Content-Type": "application/json"},
    )
    started = time.monotonic()
    try:
        with urllib.request.urlopen(call, timeout=timeout) as response:
            body = response.read()
            status = response.status
    except urllib.error.HTTPError as error:
        body = error.read()
        raise RuntimeError(f"/generate returned HTTP {error.code}: {body[:1000]!r}") from error
    elapsed = time.monotonic() - started
    if status != 200:
        raise RuntimeError(f"/generate returned HTTP {status}")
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
    parser = argparse.ArgumentParser(description="Run the fixed Apodex serial/native-MTP decode suite")
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model-dir", type=pathlib.Path, required=True)
    parser.add_argument("--mode", choices=("serial", "native_mtp"), required=True)
    parser.add_argument("--receipt", type=pathlib.Path, required=True)
    parser.add_argument("--timeout", type=float, default=900.0)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--cooldown-seconds", type=float, default=5.0)
    return parser.parse_args()


def selected_meta(meta: dict) -> dict:
    names = (
        "prompt_tokens",
        "completion_tokens",
        "finish_reason",
        "spec_accept_rate",
        "spec_accept_length",
        "spec_num_correct_drafts",
        "spec_num_proposed_drafts",
        "spec_verify_ct",
        "spec_correct_drafts_histogram",
    )
    return {name: meta[name] for name in names if name in meta}


def main() -> None:
    args = parse_args()
    if args.max_new_tokens < 32:
        raise SystemExit("--max-new-tokens must be at least 32")
    if args.cooldown_seconds < 0:
        raise SystemExit("--cooldown-seconds cannot be negative")

    from transformers import AutoTokenizer

    model_dir = args.model_dir.resolve()
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)

    def encode(user_prompt: str) -> list[int]:
        return tokenizer.apply_chat_template(
            [
                {"role": "system", "content": "Answer directly and precisely."},
                {"role": "user", "content": user_prompt},
            ],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
            identity_mode="fallback",
        )

    sampling = {
        "temperature": 0,
        "max_new_tokens": args.max_new_tokens,
        "ignore_eos": True,
        "skip_special_tokens": True,
    }

    warmup_ids = encode("List four distinct prime numbers, one per line.")
    request(
        args.base_url,
        {
            "input_ids": warmup_ids,
            "sampling_params": {**sampling, "max_new_tokens": 32},
        },
        args.timeout,
    )

    samples = []
    for index, (prompt_id, prompt) in enumerate(PROMPTS):
        if index and args.cooldown_seconds:
            time.sleep(args.cooldown_seconds)
        input_ids = encode(prompt)
        response, elapsed, response_hash = request(
            args.base_url,
            {"input_ids": input_ids, "sampling_params": sampling},
            args.timeout,
        )
        if isinstance(response, list):
            if len(response) != 1:
                raise RuntimeError(f"expected one generation result, observed {len(response)}")
            response = response[0]
        text = response.get("text")
        meta = response.get("meta_info") or {}
        completion_tokens = meta.get("completion_tokens")
        if not isinstance(text, str) or not text:
            raise RuntimeError(f"{prompt_id}: empty generated text")
        if not isinstance(completion_tokens, int) or completion_tokens <= 0:
            raise RuntimeError(f"{prompt_id}: invalid completion token count {completion_tokens!r}")
        has_spec_metrics = "spec_accept_rate" in meta and "spec_accept_length" in meta
        if args.mode == "native_mtp" and not has_spec_metrics:
            raise RuntimeError(f"{prompt_id}: native MTP response omitted acceptance metrics")
        if args.mode == "serial" and has_spec_metrics:
            raise RuntimeError(f"{prompt_id}: serial response unexpectedly contains speculative metrics")
        samples.append(
            {
                "prompt_id": prompt_id,
                "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
                "input_tokens": len(input_ids),
                "output_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                "response_sha256": response_hash,
                "seconds": elapsed,
                "completion_tokens": completion_tokens,
                "tokens_per_second": completion_tokens / elapsed,
                "meta": selected_meta(meta),
            }
        )

    receipt = {
        "schema_version": 1,
        "suite": SUITE_VERSION,
        "mode": args.mode,
        "status": "pass",
        "host": socket.gethostname(),
        "model_dir": str(model_dir),
        "model_revision": model_dir.name,
        "sglang": importlib.metadata.version("sglang"),
        "transformers": importlib.metadata.version("transformers"),
        "sampling": sampling,
        "cooldown_seconds": args.cooldown_seconds,
        "samples": samples,
        "summary": {
            "median_tokens_per_second": statistics.median(
                sample["tokens_per_second"] for sample in samples
            ),
            "median_seconds": statistics.median(sample["seconds"] for sample in samples),
            "total_completion_tokens": sum(sample["completion_tokens"] for sample in samples),
        },
    }
    if args.mode == "native_mtp":
        correct = sum(sample["meta"]["spec_num_correct_drafts"] for sample in samples)
        proposed = sum(sample["meta"]["spec_num_proposed_drafts"] for sample in samples)
        receipt["summary"]["weighted_spec_accept_rate"] = correct / proposed
        receipt["summary"]["median_spec_accept_length"] = statistics.median(
            sample["meta"]["spec_accept_length"] for sample in samples
        )

    atomic_json(args.receipt.resolve(), receipt)
    print(json.dumps(receipt, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
