#!/usr/bin/env bash
set -euo pipefail

configuration="/etc/modules-load.d/apodex-nvidia-peermem.conf"
module="nvidia_peermem"

if [[ "$(id -u)" != "0" ]]; then
  printf 'enable-gdr: run this helper with sudo\n' >&2
  exit 1
fi

module_path="$(modinfo -n "${module}")"
case "${module_path}" in
  "/lib/modules/$(uname -r)/"*) ;;
  *)
    printf 'enable-gdr: module does not match the running kernel: %s\n' "${module_path}" >&2
    exit 1
    ;;
esac

modprobe "${module}"
if [[ ! -d "/sys/module/${module}" ]]; then
  printf 'enable-gdr: module did not become active\n' >&2
  exit 1
fi

install -d -m 755 -- "$(dirname -- "${configuration}")"
if [[ -e "${configuration}" ]]; then
  observed="$(tr -d '[:space:]' < "${configuration}")"
  if [[ "${observed}" != "${module}" ]]; then
    printf 'enable-gdr: refusing to replace unexpected configuration: %s\n' "${configuration}" >&2
    exit 1
  fi
else
  temporary="$(mktemp "${configuration}.incomplete.XXXXXX")"
  cleanup() {
    if [[ -n "${temporary:-}" && -f "${temporary}" ]]; then
      rm -- "${temporary}"
    fi
  }
  trap cleanup EXIT
  printf '%s\n' "${module}" > "${temporary}"
  chown root:root "${temporary}"
  chmod 644 "${temporary}"
  mv -- "${temporary}" "${configuration}"
  temporary=""
fi

printf 'enable-gdr: kernel=%s module=%s persistence=%s status=OK\n' \
  "$(uname -r)" \
  "${module_path}" \
  "${configuration}"
