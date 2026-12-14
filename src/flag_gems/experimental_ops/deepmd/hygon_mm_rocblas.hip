// Pure C-ABI rocBLAS FP32 SGEMM bridge for FlagGems Hygon backend.
// Copyright 2026 FlagOS Contributors

#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>

#include <mutex>

namespace {

constexpr int kMaxDevices = 32;
rocblas_handle g_handles[kMaxDevices] = {nullptr};
std::mutex g_handle_mutex;

rocblas_status get_handle(int dev, hipStream_t stream, rocblas_handle* out_handle) {
  if (dev < 0 || dev >= kMaxDevices) {
    return rocblas_status_invalid_value;
  }
  rocblas_handle h = g_handles[dev];
  if (h != nullptr) {
    *out_handle = h;
    return rocblas_status_success;
  }
  hipStreamCaptureStatus cap_status = hipStreamCaptureStatusNone;
  if (hipStreamIsCapturing(stream, &cap_status) == hipSuccess &&
      cap_status != hipStreamCaptureStatusNone) {
    return rocblas_status_internal_error;
  }
  std::lock_guard<std::mutex> lock(g_handle_mutex);
  if (g_handles[dev] == nullptr) {
    rocblas_handle created = nullptr;
    rocblas_status st = rocblas_create_handle(&created);
    if (st != rocblas_status_success) {
      return st;
    }
    rocblas_set_pointer_mode(created, rocblas_pointer_mode_host);
    g_handles[dev] = created;
  }
  *out_handle = g_handles[dev];
  return rocblas_status_success;
}

}  // namespace

extern "C" int hygon_rocblas_sgemm(
    void* stream_ptr,
    int trans_a,
    int trans_b,
    int M,
    int N,
    int K,
    const float* A,
    int lda,
    const float* B,
    int ldb,
    float* C,
    int ldc) {
  int dev = 0;
  if (hipGetDevice(&dev) != hipSuccess) {
    return -1;
  }
  hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
  rocblas_handle handle = nullptr;
  rocblas_status st = get_handle(dev, stream, &handle);
  if (st != rocblas_status_success) {
    return static_cast<int>(st);
  }
  st = rocblas_set_stream(handle, stream);
  if (st != rocblas_status_success) {
    return static_cast<int>(st);
  }

  const rocblas_operation op_b =
      trans_b ? rocblas_operation_transpose : rocblas_operation_none;
  const rocblas_operation op_a =
      trans_a ? rocblas_operation_transpose : rocblas_operation_none;
  const float alpha = 1.0f;
  const float beta = 0.0f;

  // Compute row-major C(M, N) = A(M, K) @ B(K, N) via col-major C^T = B^T @ A^T.
  st = rocblas_sgemm(
      handle,
      op_b,
      op_a,
      N,
      M,
      K,
      &alpha,
      B,
      ldb,
      A,
      lda,
      &beta,
      C,
      ldc);
  return (st == rocblas_status_success) ? 0 : static_cast<int>(st);
}
