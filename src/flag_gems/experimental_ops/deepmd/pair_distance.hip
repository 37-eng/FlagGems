#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>
#include <type_traits>

template <typename T>
__global__ void distance3(
    const T* local, const T* extended, T* output,
    int64_t count, int64_t nloc, int64_t nall) {
  const int64_t row = blockIdx.y;
  const int64_t pair = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (pair >= count) return;
  const T* a = local + 3 * (row * nloc + pair / nall);
  const T* b = extended + 3 * (row * nall + pair % nall);
  const T dx = b[0] - a[0];
  const T dy = b[1] - a[1];
  const T dz = b[2] - a[2];
  if constexpr (std::is_same_v<T, float>) {
    // Match the reduction order observed in ATen for three FP32 components
    // on this HIP build. Compile without FP contraction.
    output[row * count + pair] = sqrtf((dx * dx + dz * dz) + dy * dy);
  } else {
    output[row * count + pair] = sqrt(dx * dx + dy * dy + dz * dz);
  }
}

extern "C" int launch_distance3(
    const void* local, const void* extended, void* output,
    int64_t batch, int64_t nloc, int64_t nall, bool fp64, hipStream_t stream) {
  constexpr int threads = 256;
  const int64_t count = nloc * nall;
  const dim3 grid((count + threads - 1) / threads, batch);
  if (fp64) {
    hipLaunchKernelGGL(distance3<double>, grid, dim3(threads), 0, stream,
                       static_cast<const double*>(local), static_cast<const double*>(extended),
                       static_cast<double*>(output), count, nloc, nall);
  } else {
    hipLaunchKernelGGL(distance3<float>, grid, dim3(threads), 0, stream,
                       static_cast<const float*>(local), static_cast<const float*>(extended),
                       static_cast<float*>(output), count, nloc, nall);
  }
  return hipGetLastError();
}
