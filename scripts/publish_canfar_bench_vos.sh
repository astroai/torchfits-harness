#!/usr/bin/env bash
# Upload torchfits CANFAR bench artifacts to VOSpace via vcp.
# vos/CADC CLI is preinstalled in astroai/base images (outside the default
# PATH) — never pip-install into $HOME here (concurrent sessions corrupt
# shared user-site packages).
set -euo pipefail

bench_out="${1:?usage: $0 <benchmarks_results/run-id-dir>}"
vos_dest="${2:?usage: $0 <bench-out> <vos:user/path/run-id>}"

if ! command -v vcp >/dev/null; then
  # astroai/base installs vos under its venv/bins, just not on PATH.
  for d in /opt/astroai/venv/cadc/bin /opt/canfar/bin /opt/astroai/bin /opt/conda/bin /usr/local/bin; do
    if [[ -x "${d}/vcp" ]]; then
      export PATH="${d}:${PATH}"
      break
    fi
  done
fi
if ! command -v vcp >/dev/null; then
  echo "vcp not on PATH and not under the standard image locations; refusing to pip-install into \$HOME" >&2
  exit 1
fi

# vcp retries a 503 for many minutes: bound it, so a VOSpace outage does not
# stall the session (lane runs are also copied to /arc).
bound=()
command -v timeout >/dev/null && bound=(timeout "${TORCHFITS_VCP_TIMEOUT:-600}")

if command -v vmkdir >/dev/null; then
  ${bound[@]+"${bound[@]}"} vmkdir -p "${vos_dest}" 2>/dev/null || true
fi

# ponytail: copy directory *contents* (not the directory name) into vos_dest
${bound[@]+"${bound[@]}"} vcp "${bench_out}/." "${vos_dest}/"
echo "TORCHFITS_VOS_URI=${vos_dest}"
