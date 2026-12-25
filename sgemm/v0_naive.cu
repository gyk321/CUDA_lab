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

// 正确映射：threadIdx.x 沿列方向（连续内存），访问 B 与写入 C 均为合并访存
__global__ void sgemm_v0_naive(const float* __restrict__ A,
                               const float* __restrict__ B,
                               float* __restrict__ C, int M, int N, int K) {
  int col = blockIdx.x * blockDim.x + threadIdx.x;
  int row = blockIdx.y * blockDim.y + threadIdx.y;
  if (row < M && col < N) {
    float acc = 0.0f;
    for (int k = 0; k < K; ++k) {
      acc += A[row * K + k] * B[k * N + col];
    }
    C[row * N + col] = acc;
  }
}

// 对照实验：交换 x/y 映射，导致同 Warp 跨行读取 A 与写入 C（严重非合并）
__global__ void sgemm_v0_uncoalesced(const float* __restrict__ A,
                                     const float* __restrict__ B,
                                     float* __restrict__ C, int M, int N, int K) {
  int row = blockIdx.x * blockDim.x + threadIdx.x;
  int col = blockIdx.y * blockDim.y + threadIdx.y;
  if (row < M && col < N) {
    float acc = 0.0f;
    for (int k = 0; k < K; ++k) {
      acc += A[row * K + k] * B[k * N + col];
    }
    C[row * N + col] = acc;
  }
}

int main(int argc, char** argv) {
  bool profile_mode = false;
  bool uncoalesced = false;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--profile") == 0) profile_mode = true;
    if (std::strcmp(argv[i], "--uncoalesced") == 0) uncoalesced = true;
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

  dim3 block(32, 32);
  dim3 grid_coal((N + block.x - 1) / block.x, (M + block.y - 1) / block.y);
  dim3 grid_uncoal((M + block.x - 1) / block.x, (N + block.y - 1) / block.y);

  auto launch = [&]() {
    if (uncoalesced) {
      sgemm_v0_uncoalesced<<<grid_uncoal, block>>>(d_A, d_B, d_C, M, N, K);
    } else {
      sgemm_v0_naive<<<grid_coal, block>>>(d_A, d_B, d_C, M, N, K);
    }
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

    float my_ms = uncoalesced ? benchmark_ms(launch, 1, 3) : benchmark_ms(launch, 2, 10);
    double my_tflops = flops / (my_ms * 1e-3) / 1e12;

    printf("cuBLAS FP32        : %.3f ms | %.2f TFLOPS\n", cublas_ms, cublas_tflops);
    printf("%-19s: %.3f ms | %.2f TFLOPS (%.1f%% of cuBLAS)\n",
           uncoalesced ? "sgemm_v0_uncoal" : "sgemm_v0_naive",
           my_ms, my_tflops, my_tflops / cublas_tflops * 100.0);

    CUBLAS_CHECK(cublasDestroy(handle));
    CUDA_CHECK(cudaFree(d_C_ref));
  }

  CUDA_CHECK(cudaFree(d_A));
  CUDA_CHECK(cudaFree(d_B));
  CUDA_CHECK(cudaFree(d_C));
  return 0;
}