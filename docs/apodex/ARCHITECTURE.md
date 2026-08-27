# Apodex Cluster Harness architecture

The harness presents one logical service over two homogeneous execution
islands: five DGX Sparks for CUDA backends and two Mac Studios for MLX/EXO.
Sessions are sticky to an exact model representation and context profile.
Cross-backend state handoff is disabled unless a separately measured parity
gate enables it.

The first implementation boundary consists of:

- immutable context-profile manifests and profile-aware request routing;
- backend capability negotiation instead of backend-name assumptions;
- a durable session pin covering model, tokenizer, template, target, backend,
  context profile, drafter, sampling mode, and RNG stream;
- `PrefillCapsule v1`, a logical state envelope with per-frame and whole-body
  integrity plus transactional import;
- a target-owned drafter ABI for serial, native MTP, fine-tuned MTP, DSpark 2,
  EAGLE, and n-gram proposal engines;
- a fail-closed speculative-tool policy and claim-once result ledger.

The fx runtime also carries the selected FrontierAgent coordination behaviors
as native Zig projections over its existing durable subagent tree. Coordinated
creates can opt into atomic depth, parallelism, and task-count limits; a
read-only board command returns task resolutions, a checkpoint digest, and an
evaluation summary. The exact mapping and deliberate omissions are documented
in [FRONTIER_AGENT_PORT.md](FRONTIER_AGENT_PORT.md).

The `apodex-harness` binary exposes the first control-plane surface. `inspect`
validates a manifest and reports every disabled node and deployment gate;
`profile` resolves the smallest admissible context profile and requires an
explicit flag before it can select an experimental profile. Neither command
starts, stops, or mutates a backend.

## Observed cluster baseline (2026-08-25)

- Sparks 1-5 each expose two active RoCE links on `10.20.1.0/24` and
  `10.20.2.0/24`.
- 512S1 and 512S2 expose three direct Thunderbolt IPv4 link-local paths on
  `en3`, `en4`, and `en5`.
- Sparks 1-5 are booted on kernel `6.17.0-1031-nvidia` with matching NVIDIA
  driver and kernel module `580.173.02`, container toolkit `1.20.0`, no pending
  distribution upgrades, and no reboot-required marker.
- Every Spark reports a healthy GB10, active Docker, two RDMA links in
  `ACTIVE/LINK_UP`, and successful reachability to every peer over both RoCE
  rails. No inference container restarted during maintenance.
- Host `libnccl2` `2.31.2` is installed on Sparks 3-5 and absent on Sparks 1-2.
  A containerized backend must pin its own NCCL; a host-native backend must
  resolve this package contract before deployment.
- Serving remains disabled until immutable model/runtime identities and healthy
  reference endpoints pass startup, warmup, local generation, and LAN
  generation gates.

## Safety invariants

1. A drafter may propose tokens; only the pinned target verifier may commit
   emitted tokens.
2. A state capsule is imported into staging state. The live decode cache is
   untouched until all frames, identities, lengths, and digests validate.
3. A session cannot silently cross a model, tokenizer, chat template, target
   dtype/quantization, context profile, drafter checkpoint, or RNG boundary.
4. Experimental YaRN profiles are opt-in and never selected for ordinary
   short-context requests.
5. Tools are non-speculative unless explicitly declared pure, deterministic,
   bounded, cancelable, and free of secret-bearing inputs/results.

The full implementation and promotion plan is maintained outside this fork as
the cluster deployment design record. This file documents only behavior that
the checked-in foundations enforce or explicitly gate.

## Spark reference endpoint

`deploy/spark/reference-runtime.json` records the first observed host-native
Spark runtime, including package versions and hashes of the installed SGLang
Qwen3.5 implementation. It is a reference-only runtime: those host packages
are mutable and cannot satisfy the distributed-runtime identity gate.

`deploy/spark/launch-reference.sh` is intentionally serial. Before allocating
the model it checks every checkpoint file against the pinned model revision,
validates the Qwen3.5 hybrid topology, verifies the Python/CUDA package and
source identities, and rejects a non-local bind unless it is explicitly
authorized. The initial launch fixes BF16 target weights, native 262,144-token
RoPE, Triton attention and Mamba backends, PyTorch sampling, one request, no
radix cache, no overlap scheduler, no fused QK-normalization/RoPE kernel, no
YaRN, and no speculative decoder.

Hugging Face's local-directory downloader leaves zero-byte advisory `.lock`
files under `.cache/huggingface/download` after a completed transfer. The
checkpoint preflight therefore rejects only partial `*.incomplete` payloads;
completeness and integrity are established by hashing all 28 pinned manifest
files, including every weight shard.

Cross-island staging uses `deploy/mac/serve-checkpoint.py`, which exposes only
those 28 manifest paths and implements HTTP byte ranges without directory
listing. `deploy/spark/fetch-checkpoint.sh` writes each transfer to an
`*.incomplete` path, resumes from its exact byte offset, checks the individual
SHA-256 digest, and only then promotes it to the final filename. Multiple
disjoint file lists may run concurrently. The checked-in `transfer-rail-a.files`
and `transfer-rail-b.files` cover all 28 paths exactly once and balance the
weight bytes across both RoCE links; the complete Spark preflight remains
mandatory after every transfer.

The checkpoint index contains 1,811 tensors, including 785 tensors under the
native `mtp.*` namespace in shard 15. Checkpoint preflight binds those counts,
their shard placement, and the MTP projection/layer anchors. The serial
reference still disables speculation: native MTP is promoted only after it is
measured against the exact serial trajectory with full hybrid-cache rollback.

`deploy/spark/probe-reference.py` owns the endpoint acceptance checks. It
requires health and served-model identity, two byte-equivalent serial assistant
messages from identical greedy requests, and one correctly parsed forced tool
call. Both chat probes explicitly disable the checkpoint's default thinking
mode through the supported request-level template arguments; otherwise a short
validation budget can end with reasoning but no committed assistant content.
Its optional native-context probe sends an exact token-ID count through
SGLang's native generation endpoint and verifies the server-reported prompt
length. Receipts contain timings, usage, and response hashes rather than model
reasoning text.

The full conditional checkpoint is loaded for this first reference. SGLang's
`--language-only` flag is an encoder-disaggregation mode in the observed
runtime, not merely a promise to omit vision weights, so it remains outside the
reference contract until separately qualified.

## Mac reference endpoint

`deploy/mac/reference-runtime.json` pins an isolated CPython 3.12.14 runtime,
the complete transitive package lock, MLX 0.32.2, MLX-LM 0.31.3, the Apple M3
Ultra/Metal identity, and hashes of the loader, hybrid-cache, server,
tokenizer, and Qwen3 Coder tool-parser sources. The runtime is rooted under
`/Users/Shared/Apodex/runtimes`; it neither upgrades nor imports packages from
the system Python environment.

The patch-level MLX-LM pin is deliberate. Version 0.31.2 creates its Metal
generation stream on the import thread and fails on the first server request
once MLX enforces thread-local streams. Version 0.31.3 is the upstream patch
release for that compatibility boundary, and preflight now hashes
`generate.py` in addition to the server and model-loader sources.

`deploy/mac/runtime-preflight.py` resolves the Apodex config to
`mlx_lm.models.qwen3_5_moe.Model` without allocating weights. It validates the
40-layer 256-expert topology, native 262,144-token context, tokenizer chat
template, and inferred structured-tool parser. It also fails on any package,
source, Python, macOS, SoC, Metal, or working-set drift.

`deploy/mac/launch-reference.sh` is a target-only BF16 control. It binds to
loopback by default, disables the cross-request prompt cache, fixes prefill and
decode concurrency to one, disables thinking through the checkpoint's own chat
template, and provides neither a draft model nor YaRN overrides. The pinned
MLX-LM Qwen3.5 sanitizer loads the language target while deliberately dropping
vision and `mtp.*` tensors. Native MTP therefore remains a Spark-side
qualification until a separately implemented MLX hybrid-state drafter can
preserve and roll back every recurrent cache component.

`deploy/mac/probe-reference.py` requires health, exact local model-path
identity, two byte-equivalent greedy assistant messages, and a correctly
parsed forced tool call. Its receipt stores hashes, timings, and usage rather
than model reasoning text.

## Native MTP qualification

`deploy/spark/launch-native-mtp.sh` is a candidate, not a promoted default. It
uses the checkpoint itself as the NEXTN draft source; the pinned SGLang runtime
resolves NEXTN to EAGLE and maps the Qwen3.5 conditional architecture to its
single-layer `Qwen3_5ForCausalLMMTP` loader. The launch fixes the fallback tuple
to three draft steps, top-k one, and four verify tokens. Radix caching and the
overlap scheduler remain disabled during qualification so the first comparison
does not mix MTP gains with unrelated scheduling state.

`deploy/spark/bench-decode.py` applies one immutable eight-prompt suite to the
serial and native-MTP endpoints on the same Spark. Every prompt uses greedy
target verification and a fixed 256-token decode. The receipt records wall
throughput and SGLang's per-request accepted/proposed draft counts, acceptance
rate, acceptance length, and verify count. `deploy/spark/compare-decode.py`
requires every candidate output hash to match the serial target trajectory,
then reports per-prompt and median speedup. Its provisional promotion gates are
at least 1.05x median speedup and 50% weighted draft acceptance; neither gate is
a performance claim until fresh receipts pass on the staged checkpoint.

## Native MTP training boundary

`training/apodex-native-mtp-v1.json` pins the first trainable candidate to the
same target revision and to the checkpoint's exact 785-tensor `mtp.*` surface.
The target text model, embedding table, and LM head are frozen. Supervision is
the native next-next-token shift: target hidden state at position `t` and the
embedding at `t+1` train the MTP head to predict the target token at `t+2`.
Only target-regenerated, non-thinking assistant spans contribute loss.

`deploy/training/prepare-native-mtp-data.py` converts attested OpenAI-format
conversations into token IDs and assistant masks using the pinned tokenizer.
The generated cache omits raw conversation text, rejects template prefix
rewrites, split-group leakage, cross-split duplicate token sequences,
overlength rows, and rows with too little shifted supervision. Its manifest
binds every source and output by digest. `validate-native-mtp-data.py` repeats
that validation without loading Transformers or model weights.

`deploy/training/train-native-mtp.py` is a maintenance-window trainer. It
loads the Qwen3.5 text target without the vision tower, freezes it, initializes
the one-layer full-attention MTP module from the checkpoint, and trains only
that module. Production mode requires one process on each of the five Sparks
and an explicit maintenance acknowledgement; a one-step single-Spark mode is
reserved for a controlled smoke test. The initial collective strategy is
drafter-only DDP and remains unqualified until a maintenance-window transport
microbenchmark. The live P/D workers must never be stopped implicitly.

The five-rank topology and launcher make that boundary executable. Three
socket-only candidates (rail A, rail B, and dual rail) are explicit; inherited
NCCL and Torch-NCCL settings are removed, IB/RoCE is disabled, and exact
interfaces are selected. Production training requires a functional all-reduce
receipt from the same target, topology, rail profile, five-rank world, and
harness revision. The launcher verifies both operator acknowledgements, live
interface addresses, and an idle GPU, but it has no service-stop operation.
Git checkouts bind the revision directly to HEAD. Rsynced deployments must
carry an exact APODEX_HARNESS_REVISION deployment receipt generated from the
source checkout, so the same gate works without copying repository metadata.

Training exports an MTP-only safetensors artifact. The validator requires the
candidate to contain all and only the 785 original MTP tensor names with exact
base dtypes and shapes. `materialize-native-mtp.py` then builds a full model
view by keeping every immutable target shard and changing only the index
entries for `mtp.*`; it does not rewrite the 72 GB base checkpoint. A valid
overlay is still a candidate. The native-MTP launcher detects that view and
runs its dedicated preflight, which rehashes the original 28-file checkpoint,
validates every base and candidate symlink, reconstructs the one allowed index
delta, and rejects any extra file. Serial trajectory, acceptance, speed, context,
and tool-call gates remain mandatory before promotion.

The pinned DeepSpec revision informs the regular DSpark and EAGLE3 training
shape, but its implementations support Qwen3 and Gemma4 rather than Apodex's
Qwen3.5 hybrid MoE target. EAGLE3 therefore still needs a Qwen3.5 adapter.
DSpark 2 remains blocked on its distinct primary architecture and checkpoint;
regular DSpark is never relabeled as DSpark 2.

The Kimi K3 kernel branch was audited before reuse. Its transactional rollback
across recurrent and attention caches already informs the target-owned drafter
ABI. Its fused expert and packed MoE-front kernels deliberately fail closed
outside Kimi's quantized decode layouts (including affine-8/group-64 and a
different hidden width), so they are not numerically or structurally
compatible with Apodex's BF16 2048-by-512 native MTP layer. They remain
uncopied. A future MLX Apodex drafter may reuse the lifecycle pattern only
after exact-shape tests, full hybrid-cache rollback, deterministic output, and
end-to-end speed gates. The Spark target trainer separately requires a pinned
CUDA linear-attention fast path; the stock Transformers fallback is a
correctness bring-up path, not a production-speed claim.

## DFlash2 training boundary

`training/apodex-dflash2-v1.json` defines DFlash2 as a distinct candidate, not
an alias for native MTP, regular DSpark, or the still-unimplemented DSpark 2 ABI
kind. The target remains the exact frozen Apodex revision. NVIDIA NeMo
AutoModel supplies the one-pass block-parallel DFlash2 backbone, two-tap
in-block dynamic convolutions, pairwise top-k path selector, decay-weighted
block loss, and selector loss. The source revision and the revision that first
introduced DFlash2 are both pinned.

Apodex is a Qwen3.5-MoE target whose config does not declare the dense
`intermediate_size` expected by a Qwen3-shaped drafter. The harness therefore
uses a narrow adapter rather than inheriting a library default: five draft
layers at hidden width 2048, dense FFN width 4096, 16 query heads, four KV
heads, and head dimension 128. Target layers `[1, 10, 19, 28, 37]` are captured
as draft context. Eight tokens are proposed per block, and the draft reads at
most 2048 target-context tokens.

The deployed embedding table has 248,320 rows, but the pinned tokenizer only
assigns IDs through 248069. ID 248070 is therefore reserved as the DFlash2 mask
row. It is neither the target's EOS token (248046) nor its pad/end-of-text token
(248044). Every model preflight rehashes the five target metadata files,
reconstructs the occupied tokenizer ID set, and rejects the run if that mask ID
becomes assigned.

The current pinned AutoModel tree contains a later Kimi-K3 registry refactor
that assigns a legacy per-family config builder to Qwen targets. That bypasses
AutoModel's own tested Qwen3.5 projection path. The local adapter restores the
Qwen path only; Kimi retains its MLA-specific builder. It also rejects leaked
hybrid target fields and asserts the complete saved draft shape before any
target allocation. This workaround is bound by the harness revision and must
be removed, not silently retained, once the pinned upstream source fixes the
registry path.

Training rows use only public Apache-2.0 Open-PerfectBlend prompts at a pinned
revision. Source assistant responses are discarded. The live pinned Apodex
endpoint regenerates one non-thinking, temperature-zero assistant response per
prompt, and every row records prompt, response, source, target, and generation
digests. Train and validation prompts are disjoint. The five-Spark production
shape is pure data parallelism for the drafter: each Spark holds one frozen
target replica, while only draft gradients participate in DDP. It reuses the
same measured socket-collective rail gate as native MTP and never stops a live
worker implicitly.

Kimi-specific Metal MLA and quantized expert kernels do not match this BF16
Qwen3-shaped CUDA draft. The architecture-neutral pieces do carry over:
transactional target-cache snapshot/commit/rollback, batched target
verification, and paired serial benchmarking. Those lifecycle rules remain
mandatory for the eventual serving adapter. A trained checkpoint stays
unpromoted until an exact serving runtime rebuilds DFlash2, preserves every
Qwen3.5 hybrid cache component, and passes greedy trajectory, acceptance,
speed, structured-tool, native-context, and YaRN-context gates.

## YaRN profile overlays

The files under `profiles/apodex-1.1-mini` are declarative and never replace
the pinned checkpoint config in place. `deploy/spark/materialize-profile.py`
first requires the native revision directory and all 28 manifest paths. It
then creates a new, receipt-bound directory containing resolved `config.json`
and `tokenizer_config.json` files and relative links to the other immutable
checkpoint files. The v2 receipt binds both native and resolved metadata
hashes. For guarded profiles, the resolved model config carries the exact
integer YaRN span (native context multiplied by the factor), while the
tokenizer and router advertise the lower qualified ceiling. This keeps RoPE
factor math exact without exposing unqualified headroom.
Existing overlays are reused only when every receipt field and linked file
still matches; a mismatch fails without rewriting either tree.

`deploy/spark/launch-yarn.py` requires an explicit `APODEX_PROFILE_JSON`. It
runs the complete checkpoint and runtime preflights before materialization and
serves the resolved overlay with a context/KV ceiling equal to the profile's
advertised limit even when the model config retains a larger exact scaled span.
Experimental 1.5M and 2M profiles additionally require
`APODEX_ALLOW_EXPERIMENTAL_PROFILE=1`. All YaRN launches remain serial, local,
single-request candidates with radix caching and overlap disabled.

`deploy/mac/launch-yarn.sh` applies the same immutable overlay and opt-in rule
to the pinned MLX runtime. Before allocating target weights it resolves the
overlay through the Qwen3.5 MoE class, constructs MLX's `YarnRoPE`, rechecks the
factor/original-context/mRoPE fields, requires the tokenizer's advertised
context limit to fit inside the exact model span, and revalidates structured
tool parsing. It remains a target-only,
cache-free serial endpoint.

`deploy/mac/probe-context.py` constructs a non-secret synthetic chat prompt and
uses the pinned tokenizer and exact server chat-template arguments to reach a
requested input-token count. The request emits at most one token and passes
only if endpoint usage reports the exact precomputed prompt length. Its receipt
stores counts, timing, usage, and hashes, never the repeated prompt or model
response text.

`deploy/mac/probe-long-context.py` is the separate retrieval-quality gate. It
places three deterministic ledger values near 10%, 50%, and 90% of an
exact-token synthetic context, requests them through a required structured tool
call, and accepts only the exact parsed arguments. Receipts retain token/byte
positions and hashes rather than the generated haystack or response text.

## Speculative tool-call qualification

`src/core/cluster/spec_tool.zig` is the fail-closed ledger and policy boundary:
only pure, deterministic, cancelable, non-secret tools are eligible by default;
mutations, nondeterministic reads, secret-bearing calls, expired results, and
argument mismatches fall back to ordinary execution. Speculative results are
claimed by a digest over session generation, tool/version identity, canonical
arguments, and multiplicity, so a shadow call cannot satisfy a different real
call.

`deploy/cluster/bench-spec-tool.py` is the end-to-end acceptance harness. It
runs a normal target tool round trip, then races the same target against a
short programmatic shadow projection on separately configurable capacity. The
only benchmark tool is a delayed local SHA-256 operation. A run passes semantic
acceptance only when the shadow and target calls match, both final answers equal
the exact tool result, and speculative and baseline trajectories are identical.
Promotion additionally requires at least 1.05x median end-to-end speedup; a
semantically correct but slower run is retained as `promotion_status=hold`.

Promotion proceeds in order: 524,288; 1,010,000; then the explicitly gated
1.5M and 2M probes. Successful config parsing or KV allocation is not a pass.
Each profile must finish warmup, local and LAN generation, an exact near-limit
input-token probe, and separate long-context retrieval/quality tests. A failed
larger profile does not alter the native reference or a previously qualified
smaller overlay.

## Five-Spark prefill/decode candidate

`deploy/spark/pd-runtime.json` pins the host-reference P/D extension boundary:
SGLang 0.5.15.post1, the CUDA 13 Mooncake 0.3.12.post1 wheel, the Rust SGLang
router 0.3.2 wheel, their system libraries, and the source hashes of every
SGLang hybrid-state and transfer path relied on by this model. The three
overlay wheels are independently hash-locked in `pd-requirements.lock` and are
installed under a new user-owned directory. The installer never adds packages
to the mutable host environment and never rewrites an existing runtime. Ubuntu
does not currently install Mooncake's `liburing2` dependency on these hosts,
and sudo is interactive, so the installer also verifies Ubuntu's signed
2.5-1build1 package digest and extracts that library inside the same immutable
overlay. The launch environment exposes only that pinned library directory.

`pd-topology.json` assigns Sparks one and two to prefill and Sparks three
through five to decode. Each worker serves HTTP only on its management address,
but `launch-pd-worker.py` explicitly sets `SGLANG_HOST_IP` to that node's first
RoCE address. This is mandatory: SGLang's automatic host-IP selection follows
the default route and would otherwise advertise the Wi-Fi management path.

DGX Spark's GB10 unified-memory platform does not expose GPUDirect RDMA.
Although the matching `nvidia_peermem` module is installed, loading it returns
`Invalid argument`; the first Mooncake RDMA P/D request consequently failed GPU
memory registration with `Bad address [14]`. The checked-in `enable-gdr.sh` is
therefore a compatibility guard that makes no system changes. The candidate now
selects SGLang's explicit `mooncake_tcp` backend, pins `MC_FORCE_TCP=1` and
`MOONCAKE_PROTOCOL=tcp`, removes peer-memory and HCA requirements, and performs
a live 4 KiB CUDA registration probe before model allocation. An isolated
4 MiB GPU-to-GPU transfer from Spark one to Spark three completed over this
path at 0.14 GB/s; this proves functionality, not production performance.

The homogeneous TP1 topology keeps SGLang's heterogeneous GPU staging buffer
disabled. Mooncake's TCP transport is host-mediated and currently uses one
RoCE IP rail per worker. Dual-rail host-mediated striping is a separate harness
milestone and must not be claimed by this reference candidate.

The launcher also makes TP1 process collectives independent of ambient cluster
settings. It removes every inherited `NCCL_*` variable, disables NCCL IB, and
pins both NCCL and Gloo socket discovery to loopback. Mooncake retains the
separate `SGLANG_HOST_IP` fabric address. This matters for structured tool
requests: grammar sampling performs a token-ID collective even at TP1, which
can lazily initialize NCCL after an ordinary chat request has already passed.
A stale interface inherited from another cluster service is therefore removed
before preflight and cannot crash the decoder during the tool-call gate.

The acceptance probe runs on the router host and fail-closes on a hidden path
MTU mismatch before contacting the model endpoint. For every remote worker and
both configured rails, it resolves the live route and source interface, reads
that interface's current MTU, and sends unfragmented IPv4 echo packets at the
same frame size. The topology requires at least a 1500-byte route. This catches
links which advertise MTU 9000 locally while an intermediate switch path drops
jumbo frames. Lowering a source interface to 1500 is a valid temporary TCP
workaround because new connections negotiate the matching MSS; restoring MTU
9000 remains blocked until the complete path carries 9000-byte frames.

The first live gate deliberately keeps target decoding serial, native context,
one request per worker, radix caching off, and overlap scheduling off. The
SGLang model gateway binds to Spark five's management address and registers all
two prefill and three decode endpoints, with the explicit prefill bootstrap
port. `probe-pd.py` first proves the router host's live MTU on both rails to
every remote worker, requires the router to report exactly those five healthy
workers, then reuses the exact-repeat and structured-tool endpoint checks. A
successful routed completion is the first proof that Qwen3.5's full-attention
KV tensors and recurrent hybrid state crossed the Mooncake path; it does not
promote YaRN or speculative decode, which remain separate gates.

The two MLX Macs remain full-session workers in the same logical service. They
are not allowed to import CUDA/Mooncake cache state: MLX and SGLang use
different cache representations, and the Mac-to-Spark management path is not a
qualified accelerator-state fabric. Cross-island routing is therefore at the
request/session boundary until an explicit cache-layout parity and transfer
benchmark proves a safe state capsule implementation.
