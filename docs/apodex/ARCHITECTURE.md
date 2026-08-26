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
- All inference containers were stopped during inventory. No services were
  restarted or replaced.
- Sparks 1-4 have NVIDIA `580.173.02` userspace and kernel `6.17.0-1031`
  installed, but are still booted on `6.17.0-1026`. NVML reports a
  driver/library mismatch until each host completes a staged reboot.
- Spark 5 is healthy on the older `6.17.0-1026` package set, but still has the
  `6.17.0-1031` kernel, NCCL `2.31.2`, container toolkit `1.20.0`, and the rest
  of the reviewed fleet update pending.
- Serving remains disabled until Spark 5 reaches package parity and every
  Spark passes post-reboot GPU, Docker, RoCE, and generation checks.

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
