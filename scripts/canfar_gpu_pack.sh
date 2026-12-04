#!/usr/bin/env bash
# Every GPU workload of a release, packed into one CANFAR GPU session.
#
# GPU slices are scarce (a few 40 GB MIG instances), so one session does all
# the GPU work instead of one session per benchmark. Run by
# canfar_gpu_bench_incontainer.sh in mode "pack", after it has installed the
# pixi env, CUDA torch and the subject wheel.
#
# Order:
#   1. GPU correctness, untimed: the torchfits test files that touch CUDA (from
#      the checkout at TORCHFITS_REF, against the installed wheel) and the
#      harness device smoke. The real-data download (~8 GB) runs meanwhile.
#   2. Timed benchmarks, strictly one at a time and only once the download
#      has finished: two workloads on one slice, or a download writing to the
#      same disk, would corrupt each other's timings. Most important first, so
#      a session cut short still leaves the evidence that matters.
# Every step's output is copied to ARC_DEST (or, without one, published to
# TORCHFITS_VOS_DEST) as soon as the step ends, and the
# GPU is sampled every 10 s (gpu_samples.csv) for the utilisation timeline.
#
# Usage: canfar_gpu_pack.sh OUT_DIR [ARC_DEST]
# Env:   TORCHFITS_REF        torchfits tag/branch for tests and examples [main]
#        TORCHFITS_DATA_ROOT  persistent data                [/scratch/torchfits-data]
#        TORCHFITS_PACK_STEPS comma list to run a subset              [all steps]
set -uo pipefail

OUT="$(mkdir -p "$1" && cd "$1" && pwd)"
ARC="${2:-}"
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
REF="${TORCHFITS_REF:-main}"
DATA_ROOT="${TORCHFITS_DATA_ROOT:-${TMP_SCRATCH_DIR:-/scratch}/torchfits-data}"
RUN_ID="$(basename "$OUT")"
SUMMARY="${OUT}/pack_summary.txt"
mkdir -p "${OUT}/logs" "${DATA_ROOT}/src"
: > "$SUMMARY"
cd "$REPO_ROOT"

# The harness env's interpreter, resolved once here: a pixi run from inside the
# torchfits checkout would pick up that project instead. --as-is keeps the
# CUDA torch and the subject wheel installed over the lock.
ENV_PY="$(pixi run --as-is python -c 'import sys; print(sys.executable)' | tail -1)"
py() { "$ENV_PY" "$@"; }

persist() {
  if [[ -n "$ARC" ]]; then
    mkdir -p "$ARC" && cp -a "${OUT}/." "${ARC}/"
  elif [[ -n "${TORCHFITS_VOS_DEST:-}" ]]; then
    # Headless sessions may have no /arc home: VOSpace, with the session cert.
    bash "${REPO_ROOT}/scripts/publish_canfar_bench_vos.sh" "$OUT" "$TORCHFITS_VOS_DEST" \
      > "${OUT}.publish.log" 2>&1 || echo "WARN: could not publish ${OUT} to ${TORCHFITS_VOS_DEST}"
  fi
}

fail=0
wanted() {
  [[ -z "${TORCHFITS_PACK_STEPS:-}" ]] && return 0
  [[ ",${TORCHFITS_PACK_STEPS}," == *",$1,"* ]]
}

step() {
  local name="$1"
  shift
  wanted "$name" || return 0
  local start rc secs
  start=$(date +%s)
  echo "--- ${name} start $(date -u +%H:%M:%S)"
  "$@" > "${OUT}/logs/${name}.log" 2>&1
  rc=$?
  secs=$(( $(date +%s) - start ))
  if [[ "$rc" -eq 0 ]]; then
    echo "[ OK ] ${name} ${secs}s"
  else
    echo "[FAIL] ${name} rc=${rc} after ${secs}s; tail of logs/${name}.log"
    tail -20 "${OUT}/logs/${name}.log"
    fail=1
  fi
  echo "step=${name} status=${rc} secs=${secs}" >> "$SUMMARY"
  persist
}

# --- torchfits checkout at the tag under test --------------------------------
# One directory per commit: a checkout left by an earlier session at another
# commit (another ref, or a tag since moved) must never supply this run's
# tests. TORCHFITS_REPO_URL points at a fork (a pre-tag build tagged there).
TF_URL="${TORCHFITS_REPO_URL:-https://github.com/astroai/torchfits.git}"
TF_SHA="$(git ls-remote "$TF_URL" "$REF" "${REF}^{}" | awk 'NR==1{f=$1} /\^\{\}$/{p=$1} END{print (p ? p : f)}')"
[[ -n "$TF_SHA" ]] || { echo "FAIL: ${REF} not found at ${TF_URL}"; exit 1; }
TF_DIR="${DATA_ROOT}/src/torchfits-${TF_SHA:0:12}"
if [[ ! -f "${TF_DIR}/pyproject.toml" ]]; then
  git clone --depth 1 --branch "$REF" "$TF_URL" "$TF_DIR" \
    > "${OUT}/logs/clone-torchfits.log" 2>&1 || {
    tail -10 "${OUT}/logs/clone-torchfits.log"
    echo "FAIL: clone torchfits ${REF}"
    exit 1
  }
fi
echo "torchfits checkout ${TF_DIR} at $(git -C "$TF_DIR" rev-parse --short HEAD)"

# Both repositories read benchmarks_data/ under their own root.
SHARED_DATA="${DATA_ROOT}/benchmarks_data"
mkdir -p "$SHARED_DATA"
for root in "$REPO_ROOT" "$TF_DIR"; do
  [[ -e "${root}/benchmarks_data" || -L "${root}/benchmarks_data" ]] \
    || ln -sfn "$SHARED_DATA" "${root}/benchmarks_data"
done

# --- background: GPU sampler and the real-data download ----------------------
nvidia-smi -L > "${OUT}/gpu.txt" 2>&1
# MIG instances may report utilization.gpu as [N/A]; memory.used still moves.
nvidia-smi --query-gpu=timestamp,name,utilization.gpu,memory.used,memory.total \
  --format=csv -l 10 > "${OUT}/gpu_samples.csv" 2>/dev/null &
SAMPLER=$!
trap 'kill "$SAMPLER" 2>/dev/null' EXIT

fetch_real_data() {
  local sample
  # The denoise bench needs the calibration frames (two darks) as well.
  for sample in fetch_cfht_megacam_sample fetch_cfht_megapipe_sample fetch_cfht_calib_frames; do
    bash "${TF_DIR}/scripts/${sample}.sh" || return 1
  done
}
REAL_STEPS="real-megacam-cutouts real-median-stack real-science-pipeline real-denoise"
need_real=0
for name in $REAL_STEPS; do wanted "$name" && need_real=1; done
FETCH=""
if [[ "$need_real" -eq 1 ]]; then
  fetch_real_data > "${OUT}/logs/fetch-real-data.log" 2>&1 &
  FETCH=$!
fi

# --- 1. GPU correctness (untimed; overlaps the download) ---------------------
cuda_tests() (
  # torchfits' conftest puts <checkout>/src first on sys.path, which would test
  # the uncompiled source instead of the wheel. Run a copy of tests/ (a copy:
  # conftest resolves symlinks) in a mirror with no src/.
  local mirror="${OUT}/torchfits-tests"
  rm -rf "$mirror" && mkdir -p "$mirror" || exit 1
  cp -R "${TF_DIR}/tests" "${mirror}/tests" || exit 1
  for item in docs examples extern scripts pyproject.toml; do
    [[ -e "${TF_DIR}/${item}" ]] && ln -s "${TF_DIR}/${item}" "${mirror}/${item}"
  done
  cd "$mirror" || exit 1
  # The files that exercise CUDA, found at run time so a new one is not missed.
  # test_docs_* only mention CUDA in prose and check the source tree, which
  # the wheel's CI already covers.
  local files
  files=$(grep -l "cuda" tests/test_*.py | grep -v "^tests/test_docs_") || exit 1
  echo "$files"
  # shellcheck disable=SC2086 # one test file per word
  py -m pytest -q -p no:cacheprovider -rs $files
  local rc=$?
  rm -rf "$mirror"
  exit "$rc"
)
step torchfits-cuda-tests cuda_tests
step harness-device-smoke py -m pytest -q tests/test_scale_on_device.py

# --- 2. timed benchmarks, one at a time --------------------------------------
fetch_ok=0
if [[ -n "$FETCH" ]]; then
  echo "--- waiting for the real-data download"
  fetch_ok=1
fi
if [[ -n "$FETCH" ]] && ! wait "$FETCH"; then
  fetch_ok=0
  echo "[FAIL] fetch-real-data; tail of logs/fetch-real-data.log"
  tail -20 "${OUT}/logs/fetch-real-data.log"
  echo "step=fetch-real-data status=1 secs=0" >> "$SUMMARY"
  fail=1
fi

step gpu-transports py benchmarks/bench_gpu_transports.py --device cuda \
  --run-id "$RUN_ID" --output "${OUT}/gpu_transports.csv"
step training-loop py "${TF_DIR}/examples/bench_training_loop.py" --device cuda \
  --size gpu --json "${OUT}/training_loop.json" \
  --data-dir "${DATA_ROOT}/training-loop"
step exhaustive-cuda py benchmarks/bench_all.py --profile lab --suite release \
  --mmap-matrix --run-id "$RUN_ID"
# 200 files of 2048x2048 float32 (3.2 GB) in batches of 16: a working set a
# 40 GB slice holds many times over, so the loader, not the GPU, is measured.
step ml-loader py benchmarks/bench_ml_loader.py --device cuda --n-files 200 \
  --batch-size 16 --num-workers 8 --run-id "$RUN_ID" \
  --output "${OUT}/ml_results.csv"
if [[ "$fetch_ok" -eq 1 ]]; then
  data="${SHARED_DATA}/cfht_megacam"
  for bench in megacam_cutouts median_stack science_pipeline denoise; do
    step "real-${bench//_/-}" py "benchmarks/bench_${bench}.py" --profile lab \
      --data-dir "$data" --run-id "$RUN_ID" --output-dir "${OUT}/real"
  done
fi
step gpu-memory py benchmarks/bench_gpu_memory.py

kill "$SAMPLER" 2>/dev/null
persist
echo "=== pack summary"
cat "$SUMMARY"
exit "$fail"
