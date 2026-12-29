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

constexpr int BM = 128;
constexpr int BN = 128;
constexpr int BK = 8;
constexpr int TM = 8;
constexpr int TN = 8;
constexpr int AS_PAD = 4;  // 行宽 128 + 4 = 132：消除转置写冲突，且保持 16 字节对齐

constexpr int NUM_THREADS = (BM / TM) * (BN / TN);  // 256

static_assert(BM * BK == NUM_THREADS * 4, "Each thread loads exactly 1 float4 of A");
static_assert(BK * BN == NUM_THREADS * 4, "Each thread loads exactly 1 float4 of B");

// v3: float4 向量化访存 + As 转置(+4 Padding) + Bs 左右半块拆分（零 Bank Conflict）
// 约定：K 和 N 需为 4 的倍数以满足全局内存 16 字节对齐要求
__global__ void sgemm_v3_vec4_transpose(const float* __restrict__ A,
                                        const float* __restrict__ B,
                                        float* __restrict__ C,
                                        int M, int N, int K) {
  // 显式 16 字节对齐，确保 STS.128 / LDS.128 安全发射
  __shared__ alignas(16) float As[BK][BM + AS_PAD];  // 8 x 132
  __shared__ alignas(16) float Bs[BK][BN];           // 8 x 128

  const int tid = threadIdx.x;  // 0..255
  const int block_row = blockIdx.y * BM;
  const int block_col = blockIdx.x * BN;

  // 改造 1：Global -> SMEM 搬运坐标（每线程各 1 次 float4，无需循环）
  const int a_row = tid / 2;         // 0..127
  const int a_col = (tid % 2) * 4;   // 0 或 4
  const int b_row = tid / 32;        // 0..7
  const int b_col = (tid % 32) * 4;  // 0, 4, ..., 124

  // 改造 3：计算坐标（行连续 8 行，列拆成左右两半各 4 列以消除 Bs LDS.128 冲突）
  const int tx = tid % (BN / TN);  // 0..15
  const int ty = tid / (BN / TN);  // 0..15
  const int c_row = ty * TM;       // 0, 8, ..., 120
  const int c_col1 = tx * 4;       // 左半块 0..63
  const int c_col2 = tx * 4 + 64;  // 右半块 64..127

  float reg_c[TM][TN] = {0.0f};
  float reg_a[TM];
  float reg_b[TN];

  const int g_a_row = block_row + a_row;
  const int g_b_col = block_col + b_col;

  for (int k_base = 0; k_base < K; k_base += BK) {
    // 1.1 向量化加载 A（1 条 LDG.128）并转置写入 As（4 条零冲突 STS.32）
    const int g_a_col = k_base + a_col;
    float4 tmp_a = (g_a_row < M && g_a_col + 3 < K)
                       ? reinterpret_cast<const float4*>(&A[g_a_row * K + g_a_col])[0]
                       : make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    As[a_col + 0][a_row] = tmp_a.x;
    As[a_col + 1][a_row] = tmp_a.y;
    As[a_col + 2][a_row] = tmp_a.z;
    As[a_col + 3][a_row] = tmp_a.w;

    // 1.2 向量化加载 B（1 条 LDG.128）并整体写入 Bs（1 条零冲突 STS.128）
    const int g_b_row = k_base + b_row;
    float4 tmp_b = (g_b_row < K && g_b_col + 3 < N)
                       ? reinterpret_cast<const float4*>(&B[g_b_row * N + g_b_col])[0]
                       : make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    reinterpret_cast<float4*>(&Bs[b_row][b_col])[0] = tmp_b;

    __syncthreads();

    // 2. 外积计算：As、Bs 均用 2 条 LDS.128 读入寄存器，全程 0 Bank Conflict
#pragma unroll
    for (int k = 0; k < BK; ++k) {
      float4 a0 = reinterpret_cast<const float4*>(&As[k][c_row + 0])[0];
      float4 a1 = reinterpret_cast<const float4*>(&As[k][c_row + 4])[0];
      reg_a[0] = a0.x;
      reg_a[1] = a0.y;
      reg_a[2] = a0.z;
      reg_a[3] = a0.w;
      reg_a[4] = a1.x;
      reg_a[5] = a1.y;
      reg_a[6] = a1.z;
      reg_a[7] = a1.w;

      float4 b0 = reinterpret_cast<const float4*>(&Bs[k][c_col1])[0];
      float4 b1 = reinterpret_cast<const float4*>(&Bs[k][c_col2])[0];
      reg_b[0] = b0.x;
      reg_b[1] = b0.y;
      reg_b[2] = b0.z;
      reg_b[3] = b0.w;
      reg_b[4] = b1.x;
      reg_b[5] = b1.y;
      reg_b[6] = b1.z;
      reg_b[7] = b1.w;

#pragma unroll
      for (int m = 0; m < TM; ++m) {
#pragma unroll
        for (int n = 0; n < TN; ++n) {
          reg_c[m][n] += reg_a[m] * reg_b[n];
        }
      }
    }

    __syncthreads();
  }

  // 3. 向量化写回结果 C（按左右半块对应列号，全程 STG.128 合并写）
#pragma unroll
  for (int m = 0; m < TM; ++m) {
    const int g_row = block_row + c_row + m;
    if (g_row < M) {
      if (block_col + c_col1 + 3 < N) {
        reinterpret_cast<float4*>(&C[g_row * N + block_col + c_col1])[0] =
            make_float4(reg_c[m][0], reg_c[m][1], reg_c[m][2], reg_c[m][3]);
      }
      if (block_col + c_col2 + 3 < N) {
        reinterpret_cast<float4*>(&C[g_row * N + block_col + c_col2])[0] =
            make_float4(reg_c[m][4], reg_c[m][5], reg_c[m][6], reg_c[m][7]);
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
  static_assert(K % 4 == 0 && N % 4 == 0, "float4 vectorization requires K and N divisible by 4");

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
    sgemm_v3_vec4_transpose<<<grid, block>>>(d_A, d_B, d_C, M, N, K);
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
    printf("sgemm_v3_vec4_tr   : %.3f ms | %.2f TFLOPS (%.1f%% of cuBLAS)\n",
           my_ms, my_tflops, my_tflops / cublas_tflops * 100.0);

    CUBLAS_CHECK(cublasDestroy(handle));
    CUDA_CHECK(cudaFree(d_C_ref));
  }

  CUDA_CHECK(cudaFree(d_A));
  CUDA_CHECK(cudaFree(d_B));
  CUDA_CHECK(cudaFree(d_C));
  return 0;
}