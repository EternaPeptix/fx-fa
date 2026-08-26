#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
contract="${APODEX_PD_RUNTIME_CONTRACT:-${script_dir}/pd-runtime.json}"
requirements="${APODEX_PD_REQUIREMENTS:-${script_dir}/pd-requirements.lock}"
runtime_root="${APODEX_PD_RUNTIME_ROOT:-/home/jeweled/apodex-runtimes/pd-mooncake-0.3.12.post1-router-0.3.2}"
site_packages="${runtime_root}/site-packages"
wheel_dir="${APODEX_PD_WHEEL_DIR:-/home/jeweled/apodex-packages/pd-0.3.12.post1}"
liburing_name="liburing2_2.5-1build1_arm64.deb"
liburing_url="http://ports.ubuntu.com/ubuntu-ports/pool/main/libu/liburing/liburing2_2.5-1build1_arm64.deb"
liburing_sha256="eb386221b1c7a1480c0abdbc8ddb989297a362e3768e4fb541df06757b37929d"
liburing_deb="${wheel_dir}/${liburing_name}"

if [[ "$(id -u)" == "0" ]]; then
  printf 'install-pd-runtime: refusing to install a user runtime as root\n' >&2
  exit 1
fi

mkdir -p -- "$(dirname -- "${runtime_root}")" "${wheel_dir}"

if [[ ! -f "${liburing_deb}" ]]; then
  curl \
    --fail \
    --silent \
    --show-error \
    --location \
    --retry 5 \
    --retry-all-errors \
    --output "${liburing_deb}.incomplete" \
    "${liburing_url}"
  observed_liburing="$(sha256sum -- "${liburing_deb}.incomplete" | awk '{ print $1 }')"
  [[ "${observed_liburing}" == "${liburing_sha256}" ]] || {
    printf 'install-pd-runtime: liburing2 digest mismatch\n' >&2
    exit 1
  }
  mv -- "${liburing_deb}.incomplete" "${liburing_deb}"
fi
observed_liburing="$(sha256sum -- "${liburing_deb}" | awk '{ print $1 }')"
[[ "${observed_liburing}" == "${liburing_sha256}" ]] || {
  printf 'install-pd-runtime: cached liburing2 digest mismatch\n' >&2
  exit 1
}

python3 -m pip download \
  --disable-pip-version-check \
  --require-hashes \
  --only-binary=:all: \
  --no-deps \
  --dest "${wheel_dir}" \
  --requirement "${requirements}"

if [[ -d "${runtime_root}" ]]; then
  PYTHONDONTWRITEBYTECODE=1 \
  PYTHONPATH="${site_packages}" \
  LD_LIBRARY_PATH="${runtime_root}/rootfs/usr/lib/aarch64-linux-gnu" \
    /usr/bin/python3 "${script_dir}/pd-runtime-preflight.py" "${contract}" "${site_packages}"
  printf 'install-pd-runtime: runtime=%s status=REUSED\n' "${runtime_root}"
  exit 0
fi

temporary="$(mktemp -d "${runtime_root}.incomplete.XXXXXX")"
cleanup() {
  if [[ -n "${temporary:-}" && -d "${temporary}" ]]; then
    rm -rf -- "${temporary}"
  fi
}
trap cleanup EXIT
mkdir -p -- "${temporary}/site-packages"
dpkg-deb --extract "${liburing_deb}" "${temporary}/rootfs"

python3 -m pip install \
  --disable-pip-version-check \
  --require-hashes \
  --only-binary=:all: \
  --no-deps \
  --no-index \
  --find-links "${wheel_dir}" \
  --target "${temporary}/site-packages" \
  --requirement "${requirements}"

PYTHONDONTWRITEBYTECODE=1 \
PYTHONPATH="${temporary}/site-packages" \
LD_LIBRARY_PATH="${temporary}/rootfs/usr/lib/aarch64-linux-gnu" \
APODEX_PD_RUNTIME_ROOT="${temporary}" \
  /usr/bin/python3 "${script_dir}/pd-runtime-preflight.py" \
    "${contract}" "${temporary}/site-packages"

chmod -R a-w -- "${temporary}"
mv -- "${temporary}" "${runtime_root}"
temporary=""
printf 'install-pd-runtime: runtime=%s status=INSTALLED\n' "${runtime_root}"
