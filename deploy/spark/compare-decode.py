#!/usr/bin/env python3
import argparse
import json
import pathlib
import statistics
import tempfile


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare Apodex serial and native-MTP decode receipts")
    parser.add_argument("--serial", type=pathlib.Path, required=True)
    parser.add_argument("--candidate", type=pathlib.Path, required=True)
    parser.add_argument("--output", type=pathlib.Path, required=True)
    parser.add_argument("--minimum-median-speedup", type=float, default=1.05)
    parser.add_argument("--minimum-weighted-accept-rate", type=float, default=0.50)
    parser.add_argument("--require-promotion", action="store_true")
    return parser.parse_args()


def load(path: pathlib.Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if value.get("status") != "pass":
        raise RuntimeError(f"receipt did not pass: {path}")
    return value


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


def main() -> None:
    args = parse_args()
    serial = load(args.serial)
    candidate = load(args.candidate)
    if serial.get("mode") != "serial" or candidate.get("mode") != "native_mtp":
        raise RuntimeError("expected serial and native_mtp receipts")
    for field in ("suite", "model_revision", "sglang", "transformers", "sampling"):
        if serial.get(field) != candidate.get(field):
            raise RuntimeError(f"receipt identity mismatch: {field}")

    serial_samples = {sample["prompt_id"]: sample for sample in serial["samples"]}
    candidate_samples = {sample["prompt_id"]: sample for sample in candidate["samples"]}
    if serial_samples.keys() != candidate_samples.keys():
        raise RuntimeError("prompt suites differ")

    comparisons = []
    for prompt_id in serial_samples:
        baseline = serial_samples[prompt_id]
        trial = candidate_samples[prompt_id]
        if baseline["prompt_sha256"] != trial["prompt_sha256"]:
            raise RuntimeError(f"{prompt_id}: prompt digest mismatch")
        if baseline["output_sha256"] != trial["output_sha256"]:
            raise RuntimeError(f"{prompt_id}: greedy target trajectory mismatch")
        comparisons.append(
            {
                "prompt_id": prompt_id,
                "serial_tokens_per_second": baseline["tokens_per_second"],
                "candidate_tokens_per_second": trial["tokens_per_second"],
                "speedup": trial["tokens_per_second"] / baseline["tokens_per_second"],
                "spec_accept_rate": trial["meta"]["spec_accept_rate"],
                "spec_accept_length": trial["meta"]["spec_accept_length"],
            }
        )

    median_speedup = statistics.median(item["speedup"] for item in comparisons)
    weighted_accept_rate = candidate["summary"]["weighted_spec_accept_rate"]
    trajectory_exact = True
    promotion_eligible = (
        trajectory_exact
        and median_speedup >= args.minimum_median_speedup
        and weighted_accept_rate >= args.minimum_weighted_accept_rate
    )
    result = {
        "schema_version": 1,
        "status": "pass",
        "suite": serial["suite"],
        "model_revision": serial["model_revision"],
        "trajectory_exact": trajectory_exact,
        "median_speedup": median_speedup,
        "weighted_spec_accept_rate": weighted_accept_rate,
        "minimum_median_speedup": args.minimum_median_speedup,
        "minimum_weighted_accept_rate": args.minimum_weighted_accept_rate,
        "promotion_eligible": promotion_eligible,
        "samples": comparisons,
    }
    atomic_json(args.output.resolve(), result)
    print(json.dumps(result, indent=2, sort_keys=True))
    if args.require_promotion and not promotion_eligible:
        raise SystemExit("native MTP did not meet the promotion gates")


if __name__ == "__main__":
    main()
