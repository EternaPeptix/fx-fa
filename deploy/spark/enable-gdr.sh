#!/usr/bin/env bash
set -euo pipefail

printf '%s\n' \
  'enable-gdr: unsupported on DGX Spark GB10 unified memory' \
  'enable-gdr: nvidia_peermem cannot provide GPUDirect RDMA on this platform' \
  'enable-gdr: use the explicit mooncake_tcp host-mediated transport' \
  'enable-gdr: no system changes were made' >&2
exit 2
