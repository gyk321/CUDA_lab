#!/usr/bin/env bash
set -euo pipefail

SCRIPT=$1       # Python 脚本路径，例如 triton_lab/01_online_softmax.py
KREGEX=$2       # 目标 Triton Kernel 名称或正则，例如 softmax_online_2pass_kernel
shift 2
EXTRA_ARGS=("$@")

PY_BIN=$(which python)
mkdir -p reports
OUT_NAME="${KREGEX}"

# 1. 运行正确性对拍与 CUDA Event 计时
echo "=== 1. Correctness & Timing (${SCRIPT} ${EXTRA_ARGS[*]}) ==="
"${PY_BIN}" "${SCRIPT}" "${EXTRA_ARGS[@]}"

# 2. 拼接 NCU 采集指标（7 项原有瓶颈指标 + 3 项 Triton 编译器/Spill 审计指标）
METRICS="dram__bytes_read.sum"
METRICS+=",dram__bytes_write.sum"
METRICS+=",gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed"
METRICS+=",sm__throughput.avg.pct_of_peak_sustained_elapsed"
METRICS+=",sm__warps_active.avg.pct_of_peak_sustained_active"
METRICS+=",l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum"
METRICS+=",smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct"
METRICS+=",launch__registers_per_thread"
METRICS+=",l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum"
METRICS+=",l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum"

# 3. 轻量采集上述 10 项核心指标并直接打印到终端
echo "=== 2. NCU Compiler Audit (${KREGEX}) ==="
sudo env "PATH=$PATH" "LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-}" \
  ncu --metrics "${METRICS}" \
  -k "regex:${KREGEX}" -c 1 \
  "${PY_BIN}" "${SCRIPT}" --profile "${EXTRA_ARGS[@]}"

# 4. 导出完整 .ncu-rep 报告并把文件归属权改回当前用户
echo "=== 3. Export Full Report -> reports/${OUT_NAME}.ncu-rep ==="
sudo env "PATH=$PATH" "LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-}" \
  ncu --set full -f -o "reports/${OUT_NAME}" \
  -k "regex:${KREGEX}" -c 1 \
  "${PY_BIN}" "${SCRIPT}" --profile "${EXTRA_ARGS[@]}"

sudo chown "$(id -u):$(id -g)" "reports/${OUT_NAME}.ncu-rep"