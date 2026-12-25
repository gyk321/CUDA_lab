# CUDA Lab

手写 CUDA 算子优化实验，包含 SGEMM 与 Reduction 的多个实现版本，以及基于 Nsight Compute 的性能分析记录。

## 目录

- `common/bench_utils.cuh`：CUDA 错误检查、设备信息、计时与数值校验工具
- `sgemm/v0_naive.cu`：一维线程映射的朴素 SGEMM，并提供非合并访存对照实验
- `reduction/v0_naive.cu`：交错寻址的朴素 Reduction
- `reduction/v1_sequential.cu`：顺序寻址的 Reduction
- `scripts/profile.sh`：编译、运行正确性与性能测试，并调用 Nsight Compute 采集指标
- `benchmark.md`：在 NVIDIA RTX A4000 上的实测结果与 NCU 指标

## 构建与运行

需要 CUDA Toolkit、支持 CUDA 的 NVIDIA GPU，以及 SGEMM 所需的 cuBLAS。

```bash
mkdir -p build

# SGEMM（正确性与性能测试）
nvcc -O3 -arch=sm_86 -lineinfo -Icommon sgemm/v0_naive.cu -lcublas -o build/sgemm_v0_naive
./build/sgemm_v0_naive

# SGEMM 非合并访存对照实验
./build/sgemm_v0_naive --uncoalesced

# Reduction
nvcc -O3 -arch=sm_86 -lineinfo -Icommon reduction/v0_naive.cu -o build/reduction_v0_naive
nvcc -O3 -arch=sm_86 -lineinfo -Icommon reduction/v1_sequential.cu -o build/reduction_v1_sequential
./build/reduction_v0_naive
./build/reduction_v1_sequential
```

`-arch=sm_86` 对应 RTX A4000；其他 GPU 请替换为对应的计算能力架构。

## Nsight Compute 分析

`scripts/profile.sh` 会根据 `nvidia-smi` 输出的计算能力自动选择编译架构，采集摘要指标并导出完整报告：

```bash
bash scripts/profile.sh reduction/v0_naive.cu reduce_v0_naive
bash scripts/profile.sh sgemm/v0_naive.cu sgemm_v0_naive "-lcublas"
```

脚本生成的 `build/` 二进制与 `reports/*.ncu-rep` 属于本地产物，不纳入版本控制。
