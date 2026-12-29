#include "bench_utils.cuh"
#include <cublas_v2.h>
#include <cstring>
#include <vector>

#define CUBLAS_CHECK(call)                                                     \
  do {                                                                         \
    cublasStatus_t st = (call);                                                \
    if (st != CUBLAS_STATUS_SUCCESS) {                                         \
      fprintf(stderr, "cuBLAS Error at %s:%d -> code %d\n", __FILE__,          \
              __LINE__, static_cast<int>(st));                                 \
      exit(EXIT_FAILURE);                                                      \
    }                                                                          \
  } while (0)

constexpr int TILE_SIZE = 32;

// 共享内存分块 SGEMM：每个 32x32 Block 计算 C 中一块 32x32 的子矩阵
__global__ void sgemm_v1_smem_tiling(const float* __restrict__ A,
                              const float* __restrict__ B,
                              float* __restrict__ C, int M, int N, int K) {
  // 1. 声明两块共享内存 Tile，并记录线程局部坐标与输出全局坐标
  __shared__ float As[TILE_SIZE][TILE_SIZE];
  __shared__ float Bs[TILE_SIZE][TILE_SIZE];

  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  const int col = blockIdx.x * TILE_SIZE + tx;
  const int row = blockIdx.y * TILE_SIZE + ty;

  float acc = 0.0f;

  // 2. 沿 K 维度分阶段滑动（向上取整以支持任意 K）
  const int num_phases = (K + TILE_SIZE - 1) / TILE_SIZE;
  for (int ph = 0; ph < num_phases; ++ph) {
    // 3.1 Load：协作搬运 A、B 对应分块，越界自动补 0.0f
    const int a_col = ph * TILE_SIZE + tx;
    const int b_row = ph * TILE_SIZE + ty;

    As[ty][tx] = (row < M && a_col < K) ? A[row * K + a_col] : 0.0f;
    Bs[ty][tx] = (b_row < K && col < N) ? B[b_row * N + col] : 0.0f;

    // 3.2 Sync 1：等待全块 1024 个线程完成本阶段共享内存填充
    __syncthreads();

    // 3.3 Compute：片上乘加累加
#pragma unroll
    for (int k = 0; k < TILE_SIZE; ++k) {
      acc += As[ty][k] * Bs[k][tx];
    }

    // 3.4 Sync 2：确保所有 Warp 用完当前 Tile 后，再进入下一阶段覆写
    __syncthreads();
  }

  // 4. 写回结果（此时再做输出边界保护）
  if (row < M && col < N) {
    C[row * N + col] = acc;
  }
}

int main(int argc, char** argv) {
  bool profile_mode = false;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--profile") == 0) profile_mode = true;
  }

  constexpr int M = 4096, N = 4096, K = 4096;
  const size_t size_A = static_cast<size_t>(M) * K;
  const size_t size_B = static_cast<size_t>(K) * N;
  const size_t size_C = static_cast<size_t>(M) * N;

  std::vector<float> h_A(size_A), h_B(size_B);
  for (size_t i = 0; i < size_A; ++i) h_A[i] = ((i * 31u + 7u) % 200u) * 0.01f - 1.0f;
  for (size_t i = 0; i < size_B; ++i) h_B[i] = ((i * 19u + 3u) % 200u) * 0.01f - 1.0f;

  float *d_A = nullptr, *d_B = nullptr, *d_C = nullptr;
  CUDA_CHECK(cudaMalloc(&d_A, sizeof(float) * size_A));
  CUDA_CHECK(cudaMalloc(&d_B, sizeof(float) * size_B));
  CUDA_CHECK(cudaMalloc(&d_C, sizeof(float) * size_C));
  CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), sizeof(float) * size_A, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), sizeof(float) * size_B, cudaMemcpyHostToDevice));

  dim3 block(TILE_SIZE, TILE_SIZE);
  dim3 grid((N + block.x - 1) / block.x, (M + block.y - 1) / block.y);

  auto launch = [&]() {
    sgemm_v1_smem_tiling<<<grid, block>>>(d_A, d_B, d_C, M, N, K);
  };

  if (profile_mode) {
    launch();
    CUDA_CHECK(cudaDeviceSynchronize());
  } else {
    print_device_info();
    float* d_C_ref = nullptr;
    CUDA_CHECK(cudaMalloc(&d_C_ref, sizeof(float) * size_C));

    cublasHandle_t handle;
    CUBLAS_CHECK(cublasCreate(&handle));
    const float alpha = 1.0f, beta = 0.0f;
    // 行主序 C = A * B 等价于列主序 C^T = B^T * A^T
    auto launch_cublas = [&]() {
      CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                               N, M, K, &alpha, d_B, N, d_A, K, &beta, d_C_ref, N));
    };

    launch_cublas();
    launch();
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> h_C(size_C), h_C_ref(size_C);
    CUDA_CHECK(cudaMemcpy(h_C.data(), d_C, sizeof(float) * size_C, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_C_ref.data(), d_C_ref, sizeof(float) * size_C, cudaMemcpyDeviceToHost));
    verify_allclose(h_C.data(), h_C_ref.data(), size_C, 1e-3f, 1e-3f);

    double flops = 2.0 * M * N * K;
    float cublas_ms = benchmark_ms(launch_cublas, 5, 20);
    double cublas_tflops = flops / (cublas_ms * 1e-3) / 1e12;

    float my_ms = benchmark_ms(launch, 3, 10);
    double my_tflops = flops / (my_ms * 1e-3) / 1e12;

    printf("cuBLAS FP32        : %.3f ms | %.2f TFLOPS\n", cublas_ms, cublas_tflops);
    printf("sgemm_v1_smem_tiling : %.3f ms | %.2f TFLOPS (%.1f%% of cuBLAS)\n",
           my_ms, my_tflops, my_tflops / cublas_tflops * 100.0);

    CUBLAS_CHECK(cublasDestroy(handle));
    CUDA_CHECK(cudaFree(d_C_ref));
  }

  CUDA_CHECK(cudaFree(d_A));
  CUDA_CHECK(cudaFree(d_B));
  CUDA_CHECK(cudaFree(d_C));
  return 0;
}