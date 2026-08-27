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
source assistant response, forces the target tokenizer's non-thinking template,
and rejects prompts that cannot leave 512 response tokens plus template overhead
inside the 2,048-token training window:

```bash
docker run --rm --user "$(id -u):$(id -g)" \
  -v /home/jeweled/apodex-reference:/workspace/apodex-reference:ro \
  -v /home/jeweled/apodex-training/sources/open-perfectblend-af60f3c18201652a83a93f46fcfee1b646ba3df7:/source:ro \
  -v /home/jeweled/apodex-models/Apodex-1.1-mini/62583b464707ad58848bc2ab066747d8d5b02533:/models/Apodex-1.1-mini/62583b464707ad58848bc2ab066747d8d5b02533:ro \
  -v /home/jeweled/apodex-training/data/apodex-dflash2/prompts:/prompts \
  -e PYTHONPATH=/workspace/apodex-reference/deploy/training \
  --entrypoint /opt/venv/bin/python \
  apodex-dflash2:automodel-6a61cc4-cu132 \
  /workspace/apodex-reference/deploy/training/select-dflash2-prompts.py \
  --contract /workspace/apodex-reference/training/apodex-dflash2-v1.json \
  --model-dir /models/Apodex-1.1-mini/62583b464707ad58848bc2ab066747d8d5b02533 \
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

Validate the final files inside the qualified image and create an immutable
manifest. The exact training tokenizer renders every row without truncation,
checks a contiguous assistant-only loss mask and at least one valid DFlash2
anchor, and records token distributions. Production mode requires at least
4096 train rows, 256 validation rows, and no prompt overlap:

```bash
python3 deploy/training/validate-dflash2-data.py \
  --contract training/apodex-dflash2-v1.json \
  --model-dir /home/jeweled/apodex-models/Apodex-1.1-mini/62583b464707ad58848bc2ab066747d8d5b02533 \
  --train /path/to/apodex-dflash2/train.jsonl \
  --validation /path/to/apodex-dflash2/validation.jsonl \
  --manifest /path/to/apodex-dflash2/APODEX_DFLASH2_DATASET.json
```

## 3. Qualify the isolated Spark runtime

The host Python is not the production training environment: it has no CUDA
compiler and no qualified Flash Linear Attention stack. Build the pinned
container runtime on one Spark while P/D remains live, then run the no-target-
weight preflight and CUDA qualification probe. The probe binds the portable
runtime artifact, the engine-local image ID, committed harness revision, and
physical Spark node. It exercises
forward/backward through the production FlexAttention draft,
dynamic convolution, pairwise selector, and a tiny Qwen3.5 linear-attention
target path. It separately exercises the native AutoModel Qwen3.5-MoE target
backend used by production (`torch_mm` experts and the Torch dispatcher), so an
optional `grouped_gemm` import warning cannot mask backend drift. It records the
base image ID, AutoModel revision, adapter digest,
Python package inventory, GPU architecture, DFlash2 class/config schema,
gradient norms, and peak allocation. Each CUDA subtest resets its deterministic
seed. The production-native backend runs first because the generic Transformers
linear-attention compatibility path changes process-global CUDA kernel state.

Package only the reviewed runtime files from a clean commit. The deterministic
tar carries a revision file and a digest for every bundled source file; install
refuses an existing destination and validates the full bundle before its atomic
rename:

```bash
python3 deploy/training/package-dflash2-harness.py \
  --output /path/to/apodex-dflash2-harness.tar

python3 deploy/training/install-dflash2-harness.py \
  --archive /path/to/apodex-dflash2-harness.tar \
  --archive-sha256 "$HARNESS_ARCHIVE_SHA256" \
  --harness-revision "$HARNESS_REVISION" \
  --destination "/home/jeweled/apodex-training/harness/$HARNESS_REVISION"
```

Build from that installed bundle. The build script validates the packaged
manifest and revision before assigning the harness label:

```bash
APODEX_NEMO_SOURCE=/home/jeweled/apodex-training/vendor/nemo-automodel \
APODEX_HARNESS_REVISION_FILE="/home/jeweled/apodex-training/harness/$HARNESS_REVISION/APODEX_HARNESS_REVISION" \
"/home/jeweled/apodex-training/harness/$HARNESS_REVISION/deploy/training/build-dflash2-runtime.sh"
```

Build the runtime once, export it once, and import that same compressed Docker
archive on the other Sparks. Docker's classic and containerd image stores may
show different engine-local IDs for identical content, so the artifact manifest
binds the archive SHA-256 and a canonical fingerprint of the image config,
labels, and RootFS layers. Import refuses a conflicting content fingerprint and
checks the base-image ID, AutoModel revision, and build-harness label:

```bash
python3 deploy/training/export-dflash2-runtime.py \
  --contract training/apodex-dflash2-v1.json \
  --harness-revision "$HARNESS_REVISION" \
  --build-harness-revision "$BUILD_HARNESS_REVISION" \
  --output /path/to/apodex-dflash2-runtime.tar.zst \
  --manifest /path/to/APODEX_DFLASH2_RUNTIME_ARTIFACT.json

python3 deploy/training/import-dflash2-runtime.py \
  --contract training/apodex-dflash2-v1.json \
  --harness-revision "$HARNESS_REVISION" \
  --artifact-manifest /path/to/APODEX_DFLASH2_RUNTIME_ARTIFACT.json \
  --archive /path/to/apodex-dflash2-runtime.tar.zst
```

Run the CUDA qualification independently on every Spark. Runtime receipts are
node-specific and cannot be reused across hosts.

Only after those pass may a maintenance smoke allocate the target. The
five-rank smoke uses SDPA, sequence length 512, eight anchors, two microbatches
per optimizer step, one optimizer step,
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
all-reduced. Because the Sparks do not share a filesystem, checkpoint DCP uses
a singleton process group per rank: every Spark writes one complete local copy
of the synchronized draft and optimizer. Global barriers keep checkpoint steps
aligned, and final model hashes must match across all five copies.

Each host runs `run-dflash2-rank.py` with its reviewed rank, its engine-local
image ID, its own node-bound runtime receipt, and common artifact/data/collective receipts. The
host wrapper independently inspects the Docker image and labels, requires a
clean committed harness, mounts the target and data read-only, and starts the
inner `torchrun` rank with host networking/UTS/IPC. It resolves the host account
for the numeric UID and propagates matching `USER`/`LOGNAME` values, so Python
runtime discovery remains valid even when that UID has no entry in the image's
`/etc/passwd`. It refuses to execute until both maintenance-window environment
gates are explicitly set. Example shape:

```bash
APODEX_TRAINING_MAINTENANCE=1 \
APODEX_LIVE_WORKERS_VERIFIED_STOPPED=1 \
python3 deploy/training/run-dflash2-rank.py \
  --mode smoke \
  --node-rank 0 \
  --network-profile rail-a \
  --harness-revision "$HARNESS_REVISION" \
  --runtime-image-id "$RUNTIME_IMAGE_ID" \
  --runtime-receipt /path/to/runtime-spark-one.json \
  --runtime-artifact /path/to/APODEX_DFLASH2_RUNTIME_ARTIFACT.json \
  --collective-receipt /path/to/rail-a.json \
  --model-dir /home/jeweled/apodex-models/Apodex-1.1-mini/62583b464707ad58848bc2ab066747d8d5b02533 \
  --train-data /path/to/smoke-data/train.jsonl \
  --validation-data /path/to/smoke-data/validation.jsonl \
  --dataset-manifest /path/to/smoke-data/APODEX_DFLASH2_DATASET.json \
  --output-dir /path/to/runs/smoke-rank-0 \
  --checkpoint-receipt /path/to/receipts/smoke-rank-0.json
```

Use `--mode train` with the production manifest and a fresh rank-local output
directory. `--resume` is accepted only for production and only when that same
output directory already has a checkpoint. The wrapper automatically runs the
rank-local checkpoint validator after a successful training process.

The reviewed production config is `deploy/training/apodex-dflash2.yaml`:
sequence length 2048, microbatch one, gradient accumulation eight, block size
eight, 64 anchors, and two epochs. Save every 50 optimizer steps and at epoch
boundaries. Keep validation metrics, DFlash2 base/selector metrics, acceptance
lengths, candidate recall, peak memory, rank logs, package inventory, source
and data manifests, rail receipt, and final artifact hashes.

Collect the five rank receipts and require byte-identical consolidated drafter
and optimizer trees:

```bash
python3 deploy/training/compare-dflash2-rank-receipts.py \
  --receipt /path/to/spark-one.json \
  --receipt /path/to/spark-two.json \
  --receipt /path/to/spark-three.json \
  --receipt /path/to/spark-four.json \
  --receipt /path/to/spark-five.json \
  --output /path/to/APODEX_DFLASH2_CLUSTER_CHECKPOINT.json
```

The comparison fails unless ranks 0-4 are all present and agree on contract,
harness, portable runtime artifact, data, collective, optimizer step, config,
state schema, consolidated model bytes, and optimizer bytes. Engine-local image
IDs remain node-specific evidence and need not match across Docker stores.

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
