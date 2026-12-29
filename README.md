# CUDA Lab

手写原生 CUDA 算子渐进式优化实验，涵盖 **Reduction**、**Online Softmax**（访存密集型）与 **FP32 SGEMM**（计算密集型）三条完整优化路线，并结合 **Nsight Compute (`ncu`)** 记录各版本的硬件指标演进与瓶颈拆解。

## 核心成果一览（NVIDIA RTX A4000, SM 8.6）

> 硬件规格：48 SMs / 16 GB GDDR6 / 4.0 MB L2 / 理论 DRAM 带宽 448.1 GB/s / cuBLAS FP32 参考 ~9.25 TFLOPS。完整逐版指标见 [`benchmark.md`](./benchmark.md)。

| 算子与规模                                   | 朴素基线（v0）                                               | 最终优化版                                                   | 核心优化与 NCU 指标变化                                      |
| -------------------------------------------- | ------------------------------------------------------------ | ------------------------------------------------------------ | ------------------------------------------------------------ |
| **Reduction**<br>($N = 2^{26}$, 256 MB)      | `2.470 ms`<br>109.1 GB/s (DRAM 25.85%)                       | `0.662 ms` (**3.73x**)<br>405.7 GB/s (DRAM **97.51%**)       | 顺序寻址 + `float4` 向量化 + 两级 Warp Shuffle；`SM SOL` 由 70.03% 压至 **10.45%**，Bank Conflict 归 **0** |
| **Softmax**<br>($4096 \times 16384$, 256 MB) | `2.699 ms`<br>Eff BW 198.9 GB/s (读 805.0 MB)                | `2.057 ms` (**1.31x**)<br>Eff BW **261.0 GB/s** (读 536.9 MB) | Online Softmax `(m, d)` 在线融合归约；DRAM 读取流量精准降低 **33.3%**，保持 94.41% DRAM 吞吐 |
| **FP32 SGEMM**<br>($M=N=K=4096$)             | `120.844 ms`（非合并 `781.2 ms`）<br>1.14 TFLOPS (12.4% cuBLAS) | `13.365 ms` (**9.04x**)<br>**10.28 TFLOPS (111.2% cuBLAS)**  | `128×128` Block + `8×8` 外积 + `float4` + `As` 转置消冲突 + 双缓冲；Bank Conflict 归 **0**，`Long Scoreboard` 降至 **0.24%** |

## 目录结构

- `common/bench_utils.cuh`：CUDA 错误检查、GPU 硬件峰值查询、`cudaEvent` 预热计时与通用精度校验工具
- `reduction/`：全局归约求和优化路线（$N = 2^{26}$，打穿 L2 缓存）
  - `v0_naive.cu`：交错寻址（`%` 取模），展示分支发散与软件除法拖垮带宽
  - `v1_sequential.cu`：顺序寻址，消除取模与高轮次分支发散，暴露 LSU/SMEM 管理开销
  - `v2_vec4.cu`：`float4`（`LDG.128`）向量化读取与寄存器预累加，打满 DRAM 带宽
  - `v3_warp_shuffle.cu`：两级 `__shfl_down_sync` 归约，全块同步由 9 次砍至 1 次，零 Bank Conflict
- `softmax/`：行级 Softmax 算子融合路线（$4096 \times 16384$，1 Block 负责 1 行）
  - `v0_safe_3pass.cu`：传统 3-pass Safe Softmax（`float4` + 两级 Warp Shuffle 基线）
  - `v1_online_2pass.cu`：2-pass Online Softmax，寄存器与 Warp Shuffle 在线合并 `(m, d)` 状态，砍掉一整遍全局读
- `sgemm/`：FP32 矩阵乘法优化路线（$4096^3$，与 `cublasSgemm` 对拍）
  - `v0_naive.cu`：二维线程块映射的朴素 SGEMM（1 线程算 1 元素），内置 `--uncoalesced` 非合并访存对照实验
  - `v1_smem_tiling.cu`：`32×32` Shared Memory 分块，暴露片上 `2 LDS : 1 FMA` 瓶颈
  - `v2_register_tiling.cu`：`128×128×8` Block Tile + `8×8` 单线程外积，验证低 Occupancy 换高算术强度
  - `v3_vec4_transpose.cu`：全局与共享内存全面 `float4` 向量化 + `As` 转置加 `+4` Padding + `Bs` 拆分读，将 2.68 亿次 Bank Conflict 清零并反超 cuBLAS
  - `v4_double_buffer.cu`：Ping-Pong 双缓冲与寄存器预取软件流水线，隐藏 Global Memory 长延迟
- `scripts/profile.sh`：自动识别 `sm_XX` 架构、编译运行对拍与计时，并调用 `ncu` 采集核心指标及导出完整报告
- `benchmark.md`：在 NVIDIA RTX A4000 上的全版本实测数据与 NCU 指标记录

## 构建与运行

依赖：CUDA Toolkit、支持 CUDA 的 NVIDIA GPU（`sgemm/` 需链接 cuBLAS）。

```bash
mkdir -p build

# 1. Reduction（v0 ~ v3）
nvcc -O3 -arch=sm_86 -lineinfo -Icommon reduction/v3_warp_shuffle.cu -o build/reduction_v3_warp_shuffle
./build/reduction_v3_warp_shuffle

# 2. Softmax（v0_safe_3pass / v1_online_2pass）
nvcc -O3 -arch=sm_86 -lineinfo -Icommon softmax/v1_online_2pass.cu -o build/softmax_v1_online_2pass
./build/softmax_v1_online_2pass

# 3. SGEMM（v0 ~ v4，需链接 -lcublas）
nvcc -O3 -arch=sm_86 -lineinfo -Icommon sgemm/v0_naive.cu -lcublas -o build/sgemm_v0_naive
./build/sgemm_v0_naive
./build/sgemm_v0_naive --uncoalesced  # 非合并访存对照实验

nvcc -O3 -arch=sm_86 -lineinfo -Icommon sgemm/v4_double_buffer.cu -lcublas -o build/sgemm_v4_double_buffer
./build/sgemm_v4_double_buffer
```

- `-arch=sm_86` 对应 RTX A4000（Ampere）；其他 GPU 请替换为对应计算能力架构。
- 所有可执行文件均支持 `--profile` 参数，跳过预热、循环计时与结果对拍，仅单次启动目标 Kernel 供 `ncu` 快速采集。

## Nsight Compute 分析

`scripts/profile.sh` 会自动读取 `nvidia-smi` 计算能力设置 `-arch`，以 `--profile` 模式采集核心硬件指标（含 DRAM 读写字节数、Compute/Memory SOL、Occupancy、Shared Memory Bank Conflict 与 `Long Scoreboard` 停顿），并导出完整 `.ncu-rep` 报告供本地 Nsight Compute GUI 查看 Roofline 与源码热点：

```bash
# Reduction
bash scripts/profile.sh reduction/v0_naive.cu "reduce_v0_naive"
bash scripts/profile.sh reduction/v1_sequential.cu "reduce_v1_sequential"
bash scripts/profile.sh reduction/v2_vec4.cu "reduce_v2_vec4"
bash scripts/profile.sh reduction/v3_warp_shuffle.cu "reduce_v3_warp_shuffle"

# Softmax
bash scripts/profile.sh softmax/v0_safe_3pass.cu "softmax_v0_safe_3pass"
bash scripts/profile.sh softmax/v1_online_2pass.cu "softmax_v1_online_2pass"

# SGEMM
bash scripts/profile.sh sgemm/v0_naive.cu "sgemm_v0_naive" "-lcublas"
bash scripts/profile.sh sgemm/v0_naive.cu "sgemm_v0_uncoalesced" "-lcublas" "--uncoalesced"
bash scripts/profile.sh sgemm/v1_smem_tiling.cu "sgemm_v1_smem_tiling" "-lcublas"
bash scripts/profile.sh sgemm/v2_register_tiling.cu "sgemm_v2_register_tiling" "-lcublas"
bash scripts/profile.sh sgemm/v3_vec4_transpose.cu "sgemm_v3_vec4_transpose" "-lcublas"
bash scripts/profile.sh sgemm/v4_double_buffer.cu "sgemm_v4_double_buffer" "-lcublas"
```

查看已导出报告的离线计算管线与 Warp 停顿明细示例：

```bash
ncu -i reports/sgemm_v4_double_buffer.ncu-rep --page details \
  --section ComputeWorkloadAnalysis --section WarpStateStats
```

> 说明：在默认限制性能计数器的 Linux 环境下，`scripts/profile.sh` 通过 `sudo env` 提权调用 `ncu` 并将导出的 `.ncu-rep` 归属权恢复给当前用户。生成的 `build/` 二进制与 `reports/*.ncu-rep` 属于本地产物，不纳入版本控制。