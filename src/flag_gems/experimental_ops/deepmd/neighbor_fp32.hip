#include <hip/hip_runtime.h>

#include <cfloat>
#include <cmath>
#include <cstdint>

constexpr int kCapacity = 128;
constexpr int kOverflow = 1;
constexpr int kTie = 2;
constexpr int kCutoff = 4;
constexpr int kNonFinite = 8;

__global__ void select_neighbors(const float* xyz, const bool* virtuals,
                                 int nall, int nsel, float cutoff, float band,
                                 int64_t* output, int* flags) {
  __shared__ int count;
  __shared__ int exceptions;
  __shared__ float distances[kCapacity];
  __shared__ int indices[kCapacity];

  const int center = blockIdx.x;
  const int lane = threadIdx.x;
  int64_t* row = output + static_cast<int64_t>(center) * nsel;
  if (virtuals[center]) {
    if (lane < nsel) row[lane] = -1;
    return;
  }
  if (lane == 0) {
    count = 0;
    exceptions = 0;
  }
  distances[lane] = INFINITY;
  indices[lane] = -1;
  __syncthreads();

  const float cx = xyz[center * 3LL];
  const float cy = xyz[center * 3LL + 1];
  const float cz = xyz[center * 3LL + 2];
  const float outer = cutoff + band;
  for (int candidate = lane; candidate < nall; candidate += kCapacity) {
    if (candidate == center || virtuals[candidate]) continue;
    const float dx = xyz[candidate * 3LL] - cx;
    const float dy = xyz[candidate * 3LL + 1] - cy;
    const float dz = xyz[candidate * 3LL + 2] - cz;
    // Match the ATen FP32 three-component reduction on this build.
    const float squared = (dx * dx + dz * dz) + dy * dy;
    if (!isfinite(squared)) {
      atomicOr(&exceptions, kNonFinite);
      continue;
    }
    if (squared > outer * outer) continue;
    const float distance = sqrtf(squared);
    if (fabsf(distance - cutoff) <= band) atomicOr(&exceptions, kCutoff);
    if (distance <= cutoff) {
      const int slot = atomicAdd(&count, 1);
      if (slot < kCapacity) {
        distances[slot] = distance;
        indices[slot] = candidate;
      }
    }
  }
  __syncthreads();
  if (count > kCapacity || exceptions) {
    if (lane == 0) flags[center] = exceptions | (count > kCapacity ? kOverflow : 0);
    return;
  }
  for (int width = 2; width <= kCapacity; width <<= 1) {
    for (int stride = width >> 1; stride > 0; stride >>= 1) {
      const int other = lane ^ stride;
      if (lane < other) {
        const float a = distances[lane], b = distances[other];
        if ((lane & width) == 0 ? a > b : a < b) {
          distances[lane] = b;
          distances[other] = a;
          const int index = indices[lane];
          indices[lane] = indices[other];
          indices[other] = index;
        }
      }
      __syncthreads();
    }
  }
  if (lane < nsel && lane + 1 < count && distances[lane] == distances[lane + 1]) {
    atomicOr(flags + center, kTie);
  }
  if (lane < nsel) row[lane] = indices[lane];
}

extern "C" int launch_select_neighbors(const float* xyz, const bool* virtuals,
                                       int nall, int nloc, int nsel, float cutoff,
                                       int64_t* output, int* flags, hipStream_t stream) {
  const float band = 8.0f * FLT_EPSILON * fmaxf(1.0f, cutoff);
  hipLaunchKernelGGL(select_neighbors, dim3(nloc), dim3(kCapacity), 0, stream,
                     xyz, virtuals, nall, nsel, cutoff, band, output, flags);
  return hipGetLastError();
}
