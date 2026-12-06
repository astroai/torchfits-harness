#!/usr/bin/env bash
# Remote lane on CANFAR against real endpoints. Recipe stub: run it
# inside a CANFAR session (headless or notebook terminal); it launches nothing
# by itself and is never run by CI.
#
# What it measures, per source, torchfits versus the alternative workflows
# (time to first header/batch, steady-state MB/s and samples/s, cold and warm
# cache epochs):
#   - CANFAR/Arbutus object storage (S3 API): s5cmd, aws s3 cp, rclone, s3fs,
#     obstore, astropy+fsspec, fitsio on a staged copy;
#   - VOSpace (vos:): vcp and the vos Python client;
#   - the shared /arc filesystem -> session-local /scratch: cp, rsync;
#   - an HTTPS archive URL serving the same tier (optional).
#
# Prerequisites (once):
#   scripts/remote_lane_upload.sh ci   with TFH_UPLOAD_S3 / TFH_UPLOAD_VOS /
#                                      TFH_UPLOAD_FS=/arc/projects/<proj>/tfh-bench
#   cadc-get-cert -u <user>            (VOSpace)
#   object-storage keys in the env or an AWS profile (never in this file)
#
# Environment:
#   TORCHFITS_WHEEL            wheel or pip spec to test (default: torchfits)
#   TFH_TIER                   ci | full (default ci)
#   TFH_REMOTE_S3_BUCKET       bucket holding <tier>/ (e.g. tfh-bench)
#   TFH_REMOTE_S3_PREFIX       key prefix (default: the tier)
#   TFH_REMOTE_S3_ENDPOINT     e.g. https://object-arbutus.alliancecan.ca
#   TFH_REMOTE_VOS             e.g. vos:<user>/tfh-bench/ci
#   TFH_REMOTE_HTTP            optional HTTPS base URL serving the tier
#   TFH_REMOTE_PUBLIC=1        also time public open data (STScI on AWS, anonymous)
#   TFH_FS_SOURCE              /arc/projects/<proj>/tfh-bench/ci (staging cases)
#   TFH_SCRATCH                session-local disk (default /scratch)
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
TIER="${TFH_TIER:-ci}"
SCRATCH="${TFH_SCRATCH:-/scratch}"
RUN_ID="${TFH_RUN_ID:-remote_canfar_${TIER}_$(date -u +%Y%m%d_%H%M%S)}"

export TFH_REMOTE_S3_PREFIX="${TFH_REMOTE_S3_PREFIX:-${TIER}}"
# Worker scratch (fetch destinations, caches, staged copies) on local disk.
export TMPDIR="${SCRATCH}/tfh-tmp"
mkdir -p "${TMPDIR}"

pixi install -e remote
pixi run -e remote subject "${TORCHFITS_WHEEL:-torchfits}"
# vcp/vos are on PyPI only (vostools); install into the remote env's venv.
pixi run -e remote pip install --quiet vos || echo "vos not installed: VOSpace arms will be SKIPPED" >&2

# The dataset manifest must be local; the staging cases read the files from
# TFH_FS_SOURCE when it is set (the /arc copy), else from the local build.
if [[ -n "${TFH_FS_SOURCE:-}" ]]; then
  DATA_PARENT="$(dirname "${TFH_FS_SOURCE}")"
else
  pixi run -e remote python -m benchmarks.remote.datasets --tier "${TIER}" --out benchmarks_data/remote
  DATA_PARENT="benchmarks_data/remote"
fi

pixi run bench-remote --external --tier "${TIER}" --data-dir "${DATA_PARENT}" \
  --run-id "${RUN_ID}" "$@"

echo "results: benchmarks_results/${RUN_ID}/remote.md"
echo "publish: vcp -r benchmarks_results/${RUN_ID} vos:<user>/torchfits-bench/  (optional)"
