# Apodex Cluster Harness provenance

This repository is an Apache-2.0 derivative of `vercel-labs/fx`. The fork keeps
upstream history intact and records every selectively reused implementation or
design source below. Concepts are reimplemented unless a copied file is listed
explicitly.

| Source | License | Pinned revision | Use in this fork |
|---|---|---|---|
| https://github.com/vercel-labs/fx | Apache-2.0 | `cca8be575bf1f860ed138cfabbd85f5363b24d42` | Fork base: Zig agent loop, tools, permissions, sessions, MCP, ACP, and UI. |
| https://github.com/ApodexAI/FrontierAgent | Apache-2.0 | `aaebe3ee7892088bdc31847b1f5cd1c12f96cd03` | Design reference for task boards, bounded teams, checkpoints, intervention, and evaluation artifacts. No Python files copied. |
| https://github.com/alexzhang13/spec-ptc | MIT | `9b78b7d6ceeaf8afd1557c4e3a999ce653fc0e17` | Design reference for speculative pure-tool lifecycle. No files copied. |
| https://github.com/Layr-Labs/qwen-3.8-mtp-challenge | repository license | `0863b06ac16e26e48fc06e97444095b00feb66d4` | Benchmark methodology reference for target-verified MTP and paired serial controls. No files copied. |
| https://huggingface.co/apodex/Apodex-1.1-mini | model terms | `62583b464707ad58848bc2ab066747d8d5b02533` | Model/config reference. Weights are not vendored into this repository. |

The machine-readable ledger is in `provenance/sources.json`. Any future copied
code must name the exact source path, destination path, revision, license, and
local modifications in both ledgers before merge.

DSpark 2 is intentionally represented only as an unimplemented drafter ABI
kind until a primary architecture, checkpoint, code revision, and license are
pinned here. Regular DSpark must not be relabeled as DSpark 2.
