#!/usr/bin/env bash
# Put the remote-lane dataset where a real-endpoint run reads it.
#
# Builds the tier locally (benchmarks_data/remote/<tier>, with its manifest),
# then copies it to every target named in the environment:
#
#   TFH_UPLOAD_S3=s3://bucket/prefix   object storage (aws s3 sync; set
#                                      AWS_ENDPOINT_URL for CANFAR/Arbutus,
#                                      e.g. https://object-arbutus.alliancecan.ca)
#   TFH_UPLOAD_VOS=vos:user/tfh-bench  CANFAR VOSpace (vcp, needs a cert:
#                                      cadc-get-cert -u <user>)
#   TFH_UPLOAD_FS=/project/def-x/tfh   a shared filesystem ($PROJECT)
#
# Usage: scripts/remote_lane_upload.sh [ci|full]
# Credentials come from the standard chains (AWS env/profile, ~/.ssl/cadcproxy.pem);
# nothing here prints them. This is a recipe stub: it is not run by CI.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
TIER="${1:-ci}"
DATA="benchmarks_data/remote/${TIER}"

pixi run -e remote python -m benchmarks.remote.datasets --tier "${TIER}" --out benchmarks_data/remote

if [[ -n "${TFH_UPLOAD_S3:-}" ]]; then
  echo "[upload] ${DATA} -> ${TFH_UPLOAD_S3}/${TIER}"
  pixi run -e remote aws s3 sync --only-show-errors "${DATA}" "${TFH_UPLOAD_S3%/}/${TIER}"
fi
if [[ -n "${TFH_UPLOAD_VOS:-}" ]]; then
  echo "[upload] ${DATA} -> ${TFH_UPLOAD_VOS}/${TIER}"
  command -v vcp >/dev/null || { echo "vcp not found: pip install vos" >&2; exit 1; }
  base="${TFH_UPLOAD_VOS%/}/${TIER}"
  vmkdir -p "${base}/small" || true
  # Name the files: vcp copies a source directory into the destination one,
  # which would nest small/ inside small/.
  vcp "${DATA}"/*.fits "${DATA}/manifest.json" "${base}/"
  vcp "${DATA}"/small/*.fits "${base}/small/"
  # vcp can exit 0 against a degraded vault and leave empty nodes behind:
  # every node must hold its local file's bytes.
  python - "${DATA}" "${base}" <<'PY'
import sys
from pathlib import Path

import vos

data, base = Path(sys.argv[1]), sys.argv[2]
client = vos.Client()
bad = []
for f in sorted(p for p in data.rglob("*") if p.is_file()):
    rel = f.relative_to(data).as_posix()
    try:
        got = int(client.get_node(f"{base}/{rel}", force=True).props.get("length") or 0)
    except Exception as exc:  # a missing node is a failed upload too
        bad.append(f"{rel}: {type(exc).__name__}: {exc}")
        continue
    if got != f.stat().st_size:
        bad.append(f"{rel}: {got} bytes in VOSpace, {f.stat().st_size} local")
if bad:
    sys.exit("VOSpace upload incomplete:\n  " + "\n  ".join(bad))
print(f"[upload] verified {base}")
PY
fi
if [[ -n "${TFH_UPLOAD_FS:-}" ]]; then
  echo "[upload] ${DATA} -> ${TFH_UPLOAD_FS}/${TIER}"
  mkdir -p "${TFH_UPLOAD_FS%/}/${TIER}"
  rsync -a "${DATA}/" "${TFH_UPLOAD_FS%/}/${TIER}/"
fi
if [[ -z "${TFH_UPLOAD_S3:-}${TFH_UPLOAD_VOS:-}${TFH_UPLOAD_FS:-}" ]]; then
  echo "built ${DATA}; set TFH_UPLOAD_S3 / TFH_UPLOAD_VOS / TFH_UPLOAD_FS to copy it" >&2
fi
