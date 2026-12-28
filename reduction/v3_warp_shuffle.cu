#include "bench_utils.cuh"
#include <cstring>
#include <vector>

__device__ __forceinline__ float warp_reduce_sum(float val) {
  #pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    val += __shfl_down_sync(0xffffffff, val, offset);
  }
  return val;
}

__global__ void reduce_v3_warp_shuffle(const float* __restrict__ g_idata,
                                float* __restrict__ g_odata, int n) {
  __shared__ float warp_sums[32];  // 每个 block 最多有 32 个 warp
  unsigned int tid = threadIdx.x;
  unsigned int lane = tid & 31;  // 每个 warp 内的线程索引
  unsigned int warp_id = tid >> 5;  // 每个 warp 包含 32 个线程

  const float4* vec_in = reinterpret_cast<const float4*>(g_idata);
  int n_vec = n / 4;  // 每个 float4 包含 4 个 float 元素

  unsigned int i = blockIdx.x * (blockDim.x * 2) + threadIdx.x;

  float sum = 0.0f;
  if (i < static_cast<unsigned int>(n_vec)) {
    float4 val1 = vec_in[i];
    sum += val1.x + val1.y + val1.z + val1.w;
  }
  // 处理相邻的 float4 元素
  if (i + blockDim.x < static_cast<unsigned int>(n_vec)) {
    float4 val2 = vec_in[i + blockDim.x];
    sum += val2.x + val2.y + val2.z + val2.w;
  }

  sum = warp_reduce_sum(sum);

  if(lane == 0) {
    warp_sums[warp_id] = sum;
  }

  __syncthreads();

  if(warp_id == 0) {
    sum = (lane < (blockDim.x >> 5)) ? warp_sums[lane] : 0.0f;
    sum = warp_reduce_sum(sum);
    if(tid == 0) g_odata[blockIdx.x] = sum;
  }
}

int main(int argc, char** argv) {
  bool profile_mode = false;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--profile") == 0) profile_mode = true;
  }

  constexpr int N = 1 << 26;  // 67,108,864 floats = 256 MB
  constexpr int BLOCK = 256;
  constexpr int GRID = (N / 8 + BLOCK - 1) / BLOCK;

  std::vector<float> h_in(N);
  for (int i = 0; i < N; ++i) {
    h_in[i] = static_cast<float>((i * 17u + 13u) % 100u) * 0.01f;
  }

  float *d_in = nullptr, *d_out = nullptr;
  CUDA_CHECK(cudaMalloc(&d_in, sizeof(float) * N));
  CUDA_CHECK(cudaMalloc(&d_out, sizeof(float) * GRID));
  CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), sizeof(float) * N, cudaMemcpyHostToDevice));

  auto launch = [&]() {
    reduce_v3_warp_shuffle<<<GRID, BLOCK>>>(d_in, d_out, N);
  };

  if (profile_mode) {
    launch();
    CUDA_CHECK(cudaDeviceSynchronize());
  } else {
    double peak_bw = print_device_info();

    // 精度对拍（CPU 与部分和汇总均使用 double 防止大数组累加漂移）
    launch();
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> h_out(GRID);
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, sizeof(float) * GRID, cudaMemcpyDeviceToHost));

    double ref = 0.0, got = 0.0;
    for (int i = 0; i < N; ++i) ref += h_in[i];
    for (int i = 0; i < GRID; ++i) got += h_out[i];
    double rel_err = std::fabs(got - ref) / std::fabs(ref);
    printf("[%s] got=%.2f, ref=%.2f, rel_err=%.3e\n",
           rel_err < 1e-4 ? "PASS" : "FAIL", got, ref, rel_err);

    float ms = benchmark_ms(launch, 10, 50);
    double bytes = (static_cast<double>(N) + GRID) * sizeof(float);
    double bw_gbs = bytes / (ms * 1e-3) / 1e9;
    printf("reduce_v3_warp_shuffle: %.3f ms | %.1f GB/s (%.1f%% of Peak DRAM BW)\n",
           ms, bw_gbs, bw_gbs / peak_bw * 100.0);
  }

  CUDA_CHECK(cudaFree(d_in));
  CUDA_CHECK(cudaFree(d_out));
  return 0;
}