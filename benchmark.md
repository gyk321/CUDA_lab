# CUDA Hand-Written Optimization Benchmark

- **GPU**: NVIDIA RTX A4000 (SM 8.6, 48 SMs, L2: 4.0 MB)
- **实测参考天花板**: cuBLAS FP32 ~9.20 TFLOPS | 理论 DRAM 带宽 448.1 GB/s

## 1. Reduction (N = 2^26, 256 MB)
| 版本 | 耗时 (ms) | 带宽 (GB/s) | Compute SOL (`sm__`) | Memory SOL (`dram__`) | Occupancy | Bank Conflict | Long Scoreboard |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **`v0_naive`** | 2.470 | 109.1 (24.3%) | 70.03% | 25.85% | 93.77% | 2184 | 12.82% |
| **`v1_sequential`** | 1.704 | 158.2 (35.3%) | 89.68% | 38.27% | 90.34% | 2007 | 19.70% |
| **`v2_vec4`** | **0.663** | **405.2 (90.4%)** | **29.90%** | **97.39%** | **96.96%** | **13** | **78.61%** |


## 2. SGEMM (M=N=K=4096, cuBLAS = 9.20 TFLOPS)
| 版本 | 改动点 | 耗时(ms) | TFLOPS | % cuBLAS | Compute SOL | Memory SOL | Occupancy | Long Scoreboard |
|---|---|---|---|---|---|---|---|---|
| v0_uncoal | 交换 x/y 非合并 | 781.199 | 0.18 | 2.0% | 11.99% | 2.25% | 65.54% | 3.83% |
| v0_naive | 1 thread = 1 elem | 120.844 | 1.14 | 12.4% | 91.28% | 16.85% | 66.66% | 11.46% |



