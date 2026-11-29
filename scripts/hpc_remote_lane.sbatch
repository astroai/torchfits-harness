#!/usr/bin/env bash
# Remote lane on an HPC cluster (plan H10, RC-2): $PROJECT -> $SLURM_TMPDIR.
# Recipe stub for Alliance/Compute Canada-style clusters; submit it yourself
# (`sbatch scripts/hpc_remote_lane.sbatch`), CI never does.
#
# Measures staging a dataset directory from the shared filesystem to the
# node-local disk (torchfits.stage once RC-6 lands, versus cp, rsync and
# shutil), and optionally the object-store cases against the site's S3
# endpoint (set TFH_REMOTE_S3_BUCKET/ENDPOINT and the AWS keys in the job env).
#
#SBATCH --job-name=tfh-remote-lane
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --output=tfh-remote-lane-%j.out
set -euo pipefail

: "${PROJECT:?set PROJECT (e.g. /project/def-<pi>)}"
: "${SLURM_TMPDIR:?run under SLURM (sbatch), which sets SLURM_TMPDIR}"
TIER="${TFH_TIER:-ci}"
SRC_PARENT="${TFH_FS_PARENT:-${PROJECT}/tfh-bench}"   # holds <tier>/ (remote_lane_upload.sh)
HARNESS="${TFH_HARNESS_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"

cd "${HARNESS}"
# Worker scratch (destinations, caches) on the node-local disk.
export TMPDIR="${SLURM_TMPDIR}/tfh-tmp"
mkdir -p "${TMPDIR}"

pixi install -e remote
pixi run -e remote subject "${TORCHFITS_WHEEL:-torchfits}"

# The fs_* cases stage TFH_REMOTE_DATA (on $PROJECT) into TMPDIR; the S3
# cases run when TFH_REMOTE_S3_BUCKET is set, else they are SKIPPED.
pixi run bench-remote --external --tier "${TIER}" --data-dir "${SRC_PARENT}" \
  --filter "${TFH_FILTER:-^(fs_|s3_)}" \
  --run-id "${TFH_RUN_ID:-remote_hpc_${TIER}_${SLURM_JOB_ID}}" "$@"
