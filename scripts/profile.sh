#!/usr/bin/env bash
set -euo pipefail

SRC=$1                 # 例如 reduction/v0_naive.cu
KNAME=${2:-""}         # 要采集的 kernel 名正则，例如 reduce_v0_naive
EXTRA_NVCC=${3:-""}    # 可选编译参数，例如 "-lcublas"
EXTRA_RUN=${4:-""}     # 可选运行参数，例如 "--uncoalesced"

CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1 | tr -d '.')
ARCH="sm_${CC}"

DIR_TAG=$(basename "$(dirname "${SRC}")")
FILE_TAG=$(basename "${SRC%.cu}")
BIN="build/${DIR_TAG}_${FILE_TAG}"

mkdir -p build reports
echo "=== Compiling ${SRC} for ${ARCH} ==="
nvcc -O3 -arch="${ARCH}" -lineinfo -Icommon "${SRC}" ${EXTRA_NVCC} -o "${BIN}"

echo "=== 1. Correctness & Timing ==="
"./${BIN}" ${EXTRA_RUN}

if [[ -n "${KNAME}" ]]; then
  REP="reports/${KNAME}"
  NCU_BIN=$(which ncu)
  NCU_CMD=(sudo env "PATH=$PATH" "LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-}" "${NCU_BIN}")

  METRICS="sm__throughput.avg.pct_of_peak_sustained_elapsed"
  METRICS+=",gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed"
  METRICS+=",sm__warps_active.avg.pct_of_peak_sustained_active"
  METRICS+=",l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum"
  METRICS+=",smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct"
  METRICS+=",dram__bytes_read.sum"
  METRICS+=",dram__bytes_write.sum"

  echo "=== 2. NCU Quick Summary (${KNAME}) ==="
  "${NCU_CMD[@]}" --metrics "${METRICS}" \
    -k "${KNAME}" -c 1 "./${BIN}" ${EXTRA_RUN} --profile

  echo "=== 3. Export Full Report -> ${REP}.ncu-rep ==="
  "${NCU_CMD[@]}" --set full -k "${KNAME}" -c 1 -f -o "${REP}" "./${BIN}" ${EXTRA_RUN} --profile

  sudo chown "$(id -u):$(id -g)" "${REP}.ncu-rep"
fi