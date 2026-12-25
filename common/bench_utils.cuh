#pragma once
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>

#define CUDA_CHECK(call)                                                       \
  do {                                                                         \
    cudaError_t err = (call);                                                  \
    if (err != cudaSuccess) {                                                  \
      fprintf(stderr, "CUDA Error at %s:%d -> %s\n", __FILE__, __LINE__,       \
              cudaGetErrorString(err));                                        \
      exit(EXIT_FAILURE);                                                      \
    }                                                                          \
  } while (0)

inline double print_device_info() {
  int dev = 0;
  cudaDeviceProp prop;
  CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
  int mem_clock_khz = 0, bus_width_bits = 0;
  CUDA_CHECK(cudaDeviceGetAttribute(&mem_clock_khz, cudaDevAttrMemoryClockRate, dev));
  CUDA_CHECK(cudaDeviceGetAttribute(&bus_width_bits, cudaDevAttrGlobalMemoryBusWidth, dev));
  double peak_bw_gbs = 2.0 * mem_clock_khz * (bus_width_bits / 8.0) / 1e6;
  printf("GPU: %s (SM %d.%d, %d SMs, L2: %.1f MB, Peak DRAM BW: %.1f GB/s)\n",
         prop.name, prop.major, prop.minor, prop.multiProcessorCount,
         prop.l2CacheSize / (1024.0 * 1024.0), peak_bw_gbs);
  return peak_bw_gbs;
}

inline float benchmark_ms(const std::function<void()>& fn, int warmup = 10, int iters = 50) {
  for (int i = 0; i < warmup; ++i) fn();
  CUDA_CHECK(cudaDeviceSynchronize());

  cudaEvent_t start, stop;
  CUDA_CHECK(cudaEventCreate(&start));
  CUDA_CHECK(cudaEventCreate(&stop));

  CUDA_CHECK(cudaEventRecord(start));
  for (int i = 0; i < iters; ++i) fn();
  CUDA_CHECK(cudaEventRecord(stop));
  CUDA_CHECK(cudaEventSynchronize(stop));

  float ms = 0.0f;
  CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
  CUDA_CHECK(cudaEventDestroy(start));
  CUDA_CHECK(cudaEventDestroy(stop));
  return ms / iters;
}

inline bool verify_allclose(const float* got, const float* ref, size_t n,
                            float rtol = 1e-3f, float atol = 1e-3f) {
  float max_abs = 0.0f;
  size_t bad_idx = 0, bad_cnt = 0;
  for (size_t i = 0; i < n; ++i) {
    float diff = std::fabs(got[i] - ref[i]);
    if (diff > max_abs) max_abs = diff;
    if (diff > atol + rtol * std::fabs(ref[i])) {
      if (bad_cnt == 0) bad_idx = i;
      ++bad_cnt;
    }
  }
  if (bad_cnt > 0) {
    printf("[FAIL] %zu mismatches (first at %zu: got=%f, ref=%f, max_abs=%e)\n",
           bad_cnt, bad_idx, got[bad_idx], ref[bad_idx], max_abs);
    return false;
  }
  printf("[PASS] max_abs_err = %.3e\n", max_abs);
  return true;
}