# Apodex DFlash2 production-training runbook

This is a separate lane from the native-MTP runbook. DFlash2 trains a new
Qwen3-shaped block-parallel drafter with in-block convolution and a path
selector. The Apodex target is frozen. Nothing in this runbook promotes the
candidate automatically or changes the live P/D service implicitly.

## 1. Verify the contract and deployed target

The machine-readable contract is `training/apodex-dflash2-v1.json`. Its target
metadata hashes must match the deployed revision before a runtime may allocate
weights. In particular, token ID 248070 must remain unassigned and distinct
from pad and EOS.

```bash
python3 deploy/training/preflight-dflash2.py \
  --contract training/apodex-dflash2-v1.json \
  --model-dir /home/jeweled/apodex-models/Apodex-1.1-mini/62583b464707ad58848bc2ab066747d8d5b02533 \
  --nemo-source /home/jeweled/apodex-training/vendor/nemo-automodel
```

The preflight also requires the exact AutoModel revision, confirms its native
DFlash2 class and Qwen3.5-MoE registry entry, and checks the local adapter's
expected workaround seam. Drift fails before target allocation.

## 2. Select public prompts and regenerate target responses

Use the first Open-PerfectBlend Parquet shard at the revision and SHA-256 pinned
in the contract. The selector streams only the first 65,536 rows, ignores every
source assistant response, and writes an exact deterministic subset:

```bash
docker run --rm --user "$(id -u):$(id -g)" \
  -v /home/jeweled/apodex-reference:/workspace/apodex-reference:ro \
  -v /home/jeweled/apodex-training/sources/open-perfectblend-af60f3c18201652a83a93f46fcfee1b646ba3df7:/source:ro \
  -v /home/jeweled/apodex-training/data/apodex-dflash2/prompts:/prompts \
  -e PYTHONPATH=/workspace/apodex-reference/deploy/training \
  --entrypoint /opt/venv/bin/python \
  apodex-dflash2:automodel-6a61cc4-cu132 \
  /workspace/apodex-reference/deploy/training/select-dflash2-prompts.py \
  --contract /workspace/apodex-reference/training/apodex-dflash2-v1.json \
  --input /source/data/train-00000-of-00006.parquet \
  --train-output /prompts/train.jsonl \
  --validation-output /prompts/validation.jsonl \
  --scan-rows 65536 \
  --train-rows 4096 \
  --validation-rows 256
```

Source assistant responses are never selected. Regenerate fresh responses
through the still-live target endpoint, with modest concurrency so ordinary
serving remains responsive. Both commands are resumable and fail if the router
does not advertise the exact served-model ID:

```bash
python3 deploy/training/generate-dflash2-data.py \
  --contract training/apodex-dflash2-v1.json \
  --prompts /path/to/prompts/train.jsonl \
  --output /path/to/apodex-dflash2/train.jsonl \
  --errors /path/to/apodex-dflash2/train-errors.jsonl \
  --split train \
  --base-url http://192.168.0.114:18089 \
  --concurrency 3 \
  --max-tokens 512 \
  --resume

python3 deploy/training/generate-dflash2-data.py \
  --contract training/apodex-dflash2-v1.json \
  --prompts /path/to/prompts/validation.jsonl \
  --output /path/to/apodex-dflash2/validation.jsonl \
  --errors /path/to/apodex-dflash2/validation-errors.jsonl \
  --split validation \
  --base-url http://192.168.0.114:18089 \
  --concurrency 3 \
  --max-tokens 512 \
  --resume
```

Validate the final files and create an immutable manifest. Production mode
requires at least 4096 train rows, 256 validation rows, and no prompt overlap:

```bash
python3 deploy/training/validate-dflash2-data.py \
  --contract training/apodex-dflash2-v1.json \
  --train /path/to/apodex-dflash2/train.jsonl \
  --validation /path/to/apodex-dflash2/validation.jsonl \
  --manifest /path/to/apodex-dflash2/APODEX_DFLASH2_DATASET.json
```

## 3. Qualify the isolated Spark runtime

The host Python is not the production training environment: it has no CUDA
compiler and no qualified Flash Linear Attention stack. Build the pinned
container runtime on one Spark while P/D remains live, then run the no-target-
weight preflight and CUDA qualification probe. The probe binds the exact image
ID and exercises forward/backward through the production FlexAttention draft,
dynamic convolution, pairwise selector, and a tiny Qwen3.5 linear-attention
target path. It records the base image ID, AutoModel revision, adapter digest,
Python package inventory, GPU architecture, DFlash2 class/config schema,
gradient norms, and peak allocation.

Only after those pass may a one-Spark maintenance smoke allocate the target.
The smoke uses SDPA, sequence length 512, eight anchors, one optimizer step,
and a tiny validated dataset. It must prove target freezing, draft-only
gradients, finite base/selector losses, a checkpoint, and complete GPU cleanup.

## 4. Five-Spark maintenance window

Announce the API interruption. Stop only the P/D router and five workers, then
verify their ports, processes, restart counts, and GPU allocations are gone.
The training launcher never performs these service operations itself.

Run the rail-A, rail-B, and dual-rail all-reduce benchmarks from the exact
training image and harness revision. Select the measured winner; do not infer a
winner from link rate. Production training requires that same five-rank
receipt. Each rank holds one frozen target replica; only DFlash2 gradients are
all-reduced.

The reviewed production config is `deploy/training/apodex-dflash2.yaml`:
sequence length 2048, microbatch one, gradient accumulation eight, block size
eight, 64 anchors, and two epochs. Save every 50 optimizer steps and at epoch
boundaries. Keep validation metrics, DFlash2 base/selector metrics, acceptance
lengths, candidate recall, peak memory, rank logs, package inventory, source
and data manifests, rail receipt, and final artifact hashes.

## 5. Materialization and promotion

A completed training job is only a candidate. The checkpoint validator must
rebuild its config and exact state-dict schema, reject target tensors, and bind
all artifacts and metrics to the target, data, runtime, source, harness, and
collective receipts.

Promotion additionally requires an inference runtime that explicitly supports
`Qwen3DFlash2DraftModel`, its dynamic convolutions, and pairwise selector. Run
paired serial/DFlash2 greedy decoding with identical sampling and target RNG.
The candidate must preserve every target output hash, reach at least 1.05x
median speedup, 50% weighted acceptance, and mean acceptance length 2.0. It
must also pass structured tool calls and fresh native-262k, YaRN-524k, and
YaRN-1010k probes. Otherwise keep DFlash2 disabled.

## 6. Restore serving

Whether training succeeds or fails, remove all training processes, verify GPU
cleanup, restart the original P/D workers and router, and independently check
worker registration, zero restarts, warmup, local and LAN generation, tool
calling, and settled GPU telemetry. Retain the outage and restoration receipt
with the training artifacts.
