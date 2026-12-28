#include "bench_utils.cuh"
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

__device__ __forceinline__ float warp_reduce_max(float val) {
  #pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    val = fmaxf(val, __shfl_down_sync(0xffffffff, val, offset));
  }
  return val;
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
  #pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    val += __shfl_down_sync(0xffffffff, val, offset);
  }
  return val;
}

// 1 个 Block (256 线程) 负责 1 行 (N = 16384 floats = 4096 float4)
__global__ void softmax_v0_safe_3pass(const float* __restrict__ X,
                                      float* __restrict__ Y, int N) {
  __shared__ float warp_buf[32];
  __shared__ float row_max;
  __shared__ float row_inv_sum;

  const unsigned int tid = threadIdx.x;
  const unsigned int lane = tid & 31;
  const unsigned int warp_id = tid >> 5;
  const int num_warps = blockDim.x >> 5;

  const size_t row_offset = static_cast<size_t>(blockIdx.x) * N;
  const float4* row_in = reinterpret_cast<const float4*>(X + row_offset);
  float4* row_out = reinterpret_cast<float4*>(Y + row_offset);
  const int n_vec = N / 4;

  // ---------------- Pass 1: 求整行最大值 m ----------------
  float local_max = -FLT_MAX;
  for (int col = tid; col < n_vec; col += blockDim.x) {
    float4 v = row_in[col];
    local_max = fmaxf(local_max, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)));
  }

  local_max = warp_reduce_max(local_max);
  if (lane == 0) warp_buf[warp_id] = local_max;
  __syncthreads();

  if (warp_id == 0) {
    float val = (lane < static_cast<unsigned int>(num_warps)) ? warp_buf[lane] : -FLT_MAX;
    val = warp_reduce_max(val);
    if (tid == 0) row_max = val;
  }
  __syncthreads();
  const float m = row_max;

  // ---------------- Pass 2: 求整行分母 d = sum(exp(x - m)) ----------------
  float local_sum = 0.0f;
  for (int col = tid; col < n_vec; col += blockDim.x) {
    float4 v = row_in[col];
    local_sum += expf(v.x - m) + expf(v.y - m) + expf(v.z - m) + expf(v.w - m);
  }

  local_sum = warp_reduce_sum(local_sum);
  if (lane == 0) warp_buf[warp_id] = local_sum;
  __syncthreads();

  if (warp_id == 0) {
    float val = (lane < static_cast<unsigned int>(num_warps)) ? warp_buf[lane] : 0.0f;
    val = warp_reduce_sum(val);
    if (tid == 0) row_inv_sum = 1.0f / val;
  }
  __syncthreads();
  const float inv_d = row_inv_sum;

  // ---------------- Pass 3: 归一化写回 Y 数值稳定版 Softmax ----------------
  for (int col = tid; col < n_vec; col += blockDim.x) {
    float4 v = row_in[col];
    float4 out;
    out.x = expf(v.x - m) * inv_d;
    out.y = expf(v.y - m) * inv_d;
    out.z = expf(v.z - m) * inv_d;
    out.w = expf(v.w - m) * inv_d;
    row_out[col] = out;
  }
}

static void verify_cpu(const std::vector<float>& h_in,
                       const std::vector<float>& h_out, int M, int N) {
  std::vector<double> tmp_exp(N);
  double max_abs_err = 0.0;
  double max_row_sum_err = 0.0;

  for (int r = 0; r < M; ++r) {
    const float* x_row = h_in.data() + static_cast<size_t>(r) * N;
    const float* y_row = h_out.data() + static_cast<size_t>(r) * N;

    double m = -FLT_MAX;
    for (int c = 0; c < N; ++c) {
      if (x_row[c] > m) m = x_row[c];
    }

    double d = 0.0;
    for (int c = 0; c < N; ++c) {
      double e = std::exp(static_cast<double>(x_row[c]) - m);
      tmp_exp[c] = e;
      d += e;
    }

    double inv_d = 1.0 / d;
    double gpu_row_sum = 0.0;
    for (int c = 0; c < N; ++c) {
      double ref_y = tmp_exp[c] * inv_d;
      double got_y = static_cast<double>(y_row[c]);
      gpu_row_sum += got_y;
      double err = std::fabs(got_y - ref_y);
      if (err > max_abs_err) max_abs_err = err;
    }
    double sum_err = std::fabs(gpu_row_sum - 1.0);
    if (sum_err > max_row_sum_err) max_row_sum_err = sum_err;
  }

  bool pass = (max_abs_err < 1e-6) && (max_row_sum_err < 1e-5);
  printf("[%s] max_abs_err=%.3e, max_row_sum_err=%.3e\n",
         pass ? "PASS" : "FAIL", max_abs_err, max_row_sum_err);
}

int main(int argc, char** argv) {
  bool profile_mode = false;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--profile") == 0) profile_mode = true;
  }

  constexpr int M = 4096;
  constexpr int N = 16384;
  constexpr int BLOCK = 256;
  constexpr int GRID = M;
  constexpr size_t TOTAL = static_cast<size_t>(M) * N;  // 2^26 floats = 256 MB
  constexpr size_t BYTES_MAT = TOTAL * sizeof(float);

  // 构造带行偏移的测试数据（最大值可达 +104，用来顺手验证数值稳定性，普通 Softmax 会直接 NaN）
  std::vector<float> h_in(TOTAL);
  for (size_t i = 0; i < TOTAL; ++i) {
    float base = static_cast<float>((i * 17u + 13u) % 1000u) * 0.01f - 5.0f;
    float row_shift = static_cast<float>((i / N) % 100) * 1.0f;
    h_in[i] = base + row_shift;
  }

  float *d_in = nullptr, *d_out = nullptr;
  CUDA_CHECK(cudaMalloc(&d_in, BYTES_MAT));
  CUDA_CHECK(cudaMalloc(&d_out, BYTES_MAT));
  CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), BYTES_MAT, cudaMemcpyHostToDevice));

  auto launch = [&]() {
    softmax_v0_safe_3pass<<<GRID, BLOCK>>>(d_in, d_out, N);
  };

  if (profile_mode) {
    launch();
    CUDA_CHECK(cudaDeviceSynchronize());
  } else {
    double peak_bw = print_device_info();

    launch();
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> h_out(TOTAL);
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, BYTES_MAT, cudaMemcpyDeviceToHost));
    verify_cpu(h_in, h_out, M, N);

    float ms = benchmark_ms(launch, 10, 50);
    double algo_bw = (2.0 * BYTES_MAT) / (ms * 1e-3) / 1e9;   // 1读+1写 (512 MB 端到端有效吞吐)
    double dram_bw = (4.0 * BYTES_MAT) / (ms * 1e-3) / 1e9;   // 3读+1写 (1024 MB 实际理论DRAM流量)
    printf("v0_safe_3pass: %.3f ms | Eff BW: %.1f GB/s | Est DRAM BW: %.1f GB/s (%.1f%% of Peak)\n",
           ms, algo_bw, dram_bw, dram_bw / peak_bw * 100.0);
  }

  CUDA_CHECK(cudaFree(d_in));
  CUDA_CHECK(cudaFree(d_out));
  return 0;
}
