# CUDA Hand-Written Optimization Benchmark

## 一、表格中 7 个指标的逐项含义

| 指标名称 | 对应 `ncu` 底层概念 | 通俗含义 | 归约算子的优化目标 |
| :--- | :--- | :--- | :--- |
| **耗时 (ms)** | Kernel Duration | 核函数在 GPU 上跑完一次的实际时间 | **越低越好** |
| **带宽 (GB/s)** | Effective Bandwidth | 有效显存带宽（总读写字节数 ÷ 耗时），括号内是占该显卡理论峰值带宽的百分比 | **越高越好**（越接近峰值越强） |
| **Compute SOL (`sm__`)** | Compute (SM) Speed of Light | SM 计算/发射流水线（含 ALU、LSU、共享内存管线等）的吞吐利用率，衡量“计算单元有多忙” | 对归约这类访存算子，**过高反而是坏事**（说明指令开销太重，拖累了访存） |
| **Memory SOL (`dram__`)** | DRAM Speed of Light | 物理显存（DRAM）总线的真实吞吐利用率，衡量“显存通道有没有吃满” | **越高越好**（理想状态冲到 80%–90%+） |
| **Occupancy** | Achieved Occupancy | 活跃占有率：SM 上实际同时驻留的 Warp 数 ÷ 硬件上限，反映隐藏访存延迟的能力 | 通常 **> 50%–60%** 就够用，无需强求 100% |
| **Bank Conflict** | Shared Memory Bank Conflicts | 整个 Kernel 运行期间，共享内存发生 Bank 冲突被迫串行排队的累计总次数 | **越接近 0 越好** |
| **Long Scoreboard** | Stall Long Scoreboard | Warp 停顿原因占比之一：线程因**苦等高延迟显存（DRAM / L2）数据返回**而被卡住的周期比例 | 访存受限算子优化到位后，该占比通常会**升高**[cite: 1] |

> 注：**SOL** 是 **Speed of Light（光速极限）** 的缩写，是 NVIDIA 用来衡量某个硬件子系统距离其理论最高吞吐上限有多近的统一口径。

- **GPU**: NVIDIA RTX A4000 (SM 8.6, 48 SMs, L2: 4.0 MB)
- **实测参考天花板**: cuBLAS FP32 ~9.20 TFLOPS | 理论 DRAM 带宽 448.1 GB/s

## 1. Reduction (N = 2^26, 256 MB)

| 版本 | 优化策略 | 耗时 (ms) | 带宽 (GB/s) | Compute SOL (`sm__`) | Memory SOL (`dram__`) | Occupancy | Bank Conflict | Long Scoreboard |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **`v0_naive`** | 交错寻址 `%` | 2.470 | 109.1 (24.3%) | 70.03% | 25.85% | 93.77% | 2184 | 12.82% |
| **`v1_sequential`** | 顺序寻址消 `%` | 1.704 | 158.2 (35.3%) | 89.68% | 38.27% | 90.34% | 2007 | 19.70% |
| **`v2_vec4`** | `float4` 读 8 数 + 寄存器累加 | 0.663 | 405.2 (90.4%) | 29.90% | 97.39% | 96.96% | 13 | 78.61% |
| **`v3_warp_shuffle`** | 两级 Warp Shuffle（仅 1 次同步） | **0.662** | **405.7 (90.5%)** | **10.45%** | **97.51%** | **95.49%** | **0** | **88.30%** |

可以直接把这两行记进 `benchmark.md` 作为 Softmax 阶段的战绩归档：

| 版本 | 耗时 (ms) | 算法有效带宽 (`Eff BW`) | DRAM 读取 (`Mbyte`) | DRAM 写入 (`Mbyte`) | Compute SOL (`sm__`) | Memory SOL (`dram__`) | Occupancy | Long Scoreboard |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **`v0_safe_3pass`** | 2.699 | 198.9 GB/s | **805.00** | 268.02 | 7.11% | 95.62% | 95.67% | 92.29% |
| **`v1_online_2pass`** | **2.057** | **261.0 GB/s** | **536.94** | 268.05 | **10.89%** | **94.41%** | 93.84% | **89.86%** |


## 2. SGEMM (M=N=K=4096, cuBLAS = 9.20 TFLOPS)
| 版本 | 耗时 (ms) | TFLOPS | % cuBLAS | DRAM 读取 | Compute SOL (`sm__`) | Memory SOL (`dram__`) | Occupancy | Bank Conflict | Long Scoreboard |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **`v0_naive`** | 120.844 | 1.14 | 12.4% | — | 91.28% | 16.85% | 66.66% | 0 | 11.46% |
| **`v1_smem_tiling`** | **85.712** | **1.60** | **17.3%** | **8.82 GB** | **80.52%** | **21.80%** | 66.66% | **0** | 14.85% |