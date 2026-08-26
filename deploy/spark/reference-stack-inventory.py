#!/usr/bin/env python3
import argparse
import hashlib
import importlib.metadata
import json
import pathlib
import re


def canonical_name(value: str) -> str:
    return re.sub(r"[-_.]+", "-", value).lower()


def fail(message: str) -> None:
    raise SystemExit(f"reference-stack-inventory: {message}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inventory one Spark Python package snapshot")
    parser.add_argument("site_packages", type=pathlib.Path)
    parser.add_argument("--contract", type=pathlib.Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    site_packages = args.site_packages.resolve()
    if not site_packages.is_dir():
        fail(f"missing site-packages directory: {site_packages}")

    packages = []
    seen = set()
    for distribution in importlib.metadata.distributions(path=[str(site_packages)]):
        raw_name = distribution.metadata.get("Name")
        if not raw_name:
            fail(f"distribution without a name: {distribution._path}")
        name = canonical_name(raw_name)
        if name in seen:
            fail(f"duplicate distribution: {name}")
        seen.add(name)
        packages.append({"name": name, "version": distribution.version})
    packages.sort(key=lambda package: package["name"])

    contract = json.loads(args.contract.resolve().read_text(encoding="utf-8"))
    distribution_names = {
        "sglang": "sglang",
        "torch": "torch",
        "transformers": "transformers",
        "flashinfer": "flashinfer-python",
        "safetensors": "safetensors",
    }
    observed = {package["name"]: package["version"] for package in packages}
    for contract_name, distribution_name in distribution_names.items():
        expected = contract["packages"][contract_name]
        if distribution_name == "torch":
            expected = expected.split("+", 1)[0]
        actual = observed.get(distribution_name)
        if actual != expected:
            fail(f"{distribution_name} expected {expected}, observed {actual}")

    inventory_lines = [f"{package['name']}=={package['version']}\n" for package in packages]
    inventory_sha256 = hashlib.sha256("".join(inventory_lines).encode("utf-8")).hexdigest()
    print(
        json.dumps(
            {
                "schema_version": 1,
                "distribution_count": len(packages),
                "inventory_sha256": inventory_sha256,
                "packages": packages,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
    )


if __name__ == "__main__":
    main()
