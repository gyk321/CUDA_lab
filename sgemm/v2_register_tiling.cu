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

// 编译期常量：保证所有寄存器数组索引在编译期完全展开，杜绝 Register Spilling
constexpr int BM = 128;
constexpr int BN = 128;
constexpr int BK = 8;
constexpr int TM = 8;
constexpr int TN = 8;

constexpr int NUM_THREADS = (BM / TM) * (BN / TN);  // 16 * 16 = 256
constexpr int STRIDE_A = NUM_THREADS / BK;          // 256 / 8 = 32
constexpr int STRIDE_B = NUM_THREADS / BN;          // 256 / 128 = 2

static_assert(BM % TM == 0 && BN % TN == 0, "Block tile must be divisible by thread tile");
static_assert(NUM_THREADS % BK == 0 && NUM_THREADS % BN == 0, "Threads must evenly cover load rows");

// 2D 寄存器分块 SGEMM：256 线程协作计算 C 中一块 128x128 的子矩阵，每线程负责 8x8 外积
__global__ void sgemm_v2_register_tiling(const float* __restrict__ A,
                                         const float* __restrict__ B,
                                         float* __restrict__ C,
                                         int M, int N, int K) {
  // 共享内存总量：(128*8 + 8*128) * 4B = 8 KB，与 v1 持平
  __shared__ float As[BM][BK];
  __shared__ float Bs[BK][BN];

  const int tid = threadIdx.x;  // 0..255
  const int block_row = blockIdx.y * BM;
  const int block_col = blockIdx.x * BN;

  // 解耦坐标 1：搬运阶段坐标（As 按 32 行步长搬 4 次，Bs 按 2 行步长搬 4 次）
  const int a_row = tid / BK;   // 0..31
  const int a_col = tid % BK;   // 0..7
  const int b_row = tid / BN;   // 0..1
  const int b_col = tid % BN;   // 0..127

  // 解耦坐标 2：计算阶段坐标（16x16 网格，每线程负责 8x8 微块左上角）
  const int tx = tid % (BN / TN);  // 0..15
  const int ty = tid / (BN / TN);  // 0..15
  const int c_row = ty * TM;       // 0, 8, ..., 120
  const int c_col = tx * TN;       // 0, 8, ..., 120

  // 线程私有寄存器：64 个累加器 + 8 + 8 个操作数缓存
  float reg_c[TM][TN] = {0.0f};
  float reg_a[TM];
  float reg_b[TN];

  // 沿 K 维度按 BK=8 分阶段滑动
  for (int k_base = 0; k_base < K; k_base += BK) {
    // 1. 协作搬运：256 线程各搬 4 个 A 元素 + 4 个 B 元素，越界补 0.0f
#pragma unroll
    for (int step = 0; step < BM; step += STRIDE_A) {
      const int g_row = block_row + a_row + step;
      const int g_col = k_base + a_col;
      As[a_row + step][a_col] =
          (g_row < M && g_col < K) ? A[g_row * K + g_col] : 0.0f;
    }

#pragma unroll
    for (int step = 0; step < BK; step += STRIDE_B) {
      const int g_row = k_base + b_row + step;
      const int g_col = block_col + b_col;
      Bs[b_row + step][b_col] =
          (g_row < K && g_col < N) ? B[g_row * N + g_col] : 0.0f;
    }

    // Sync 1：等待全块完成 As、Bs 加载
    __syncthreads();

    // 2. 外积计算：每轮 k 用 16 次 LDS 喂饱 64 次 FFMA（LDS:FMA = 0.25:1）
#pragma unroll
    for (int k = 0; k < BK; ++k) {
#pragma unroll
      for (int m = 0; m < TM; ++m) {
        reg_a[m] = As[c_row + m][k];
      }
#pragma unroll
      for (int n = 0; n < TN; ++n) {
        reg_b[n] = Bs[k][c_col + n];
      }
#pragma unroll
      for (int m = 0; m < TM; ++m) {
#pragma unroll
        for (int n = 0; n < TN; ++n) {
          reg_c[m][n] += reg_a[m] * reg_b[n];
        }
      }
    }

    // Sync 2：确保所有 Warp 用完当前 Tile 后再进入下一阶段覆写
    __syncthreads();
  }

  // 3. 写回结果：将 8x8 寄存器微块写回全局矩阵 C
#pragma unroll
  for (int m = 0; m < TM; ++m) {
    const int g_row = block_row + c_row + m;
    if (g_row < M) {
#pragma unroll
      for (int n = 0; n < TN; ++n) {
        const int g_col = block_col + c_col + n;
        if (g_col < N) {
          C[g_row * N + g_col] = reg_c[m][n];
        }
      }
    }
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

  dim3 block(NUM_THREADS);
  dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);

  auto launch = [&]() {
    sgemm_v2_register_tiling<<<grid, block>>>(d_A, d_B, d_C, M, N, K);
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
    printf("sgemm_v2_reg_tile  : %.3f ms | %.2f TFLOPS (%.1f%% of cuBLAS)\n",
           my_ms, my_tflops, my_tflops / cublas_tflops * 100.0);

    CUBLAS_CHECK(cublasDestroy(handle));
    CUDA_CHECK(cudaFree(d_C_ref));
  }

  CUDA_CHECK(cudaFree(d_A));
  CUDA_CHECK(cudaFree(d_B));
  CUDA_CHECK(cudaFree(d_C));
  return 0;
}