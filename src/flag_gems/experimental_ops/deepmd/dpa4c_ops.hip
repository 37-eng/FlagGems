// FlagGems / FlagOS Hygon BW1101 (gfx938) Fused HIP C++ Custom Ops for DPA4C-Plus
// Compatible with eager PyTorch and AOTInductor (.pt2) export under flag_gems_deepmd namespace:
// 1. flag_gems_deepmd::dpa4c_radial_swiglu
//    - Zero pre-activation storage [M, 2H], 2D coalesced Fwd + 1-thread-per-row recomputing Bwd
// 2. flag_gems_deepmd::dpa4c_edge_film_mode_env
//    - Fuses pair table gather (scale, shift, mixing) + FiLM + R-mode dot + cutoff envelope
//    - Eliminates [E, C, R] (~700 MB) materialization and fuses 4 Triton kernels into 1 Fwd + 1 Bwd
// 3. flag_gems_deepmd::dpa4c_aggregate_moments
//    - Zero-concat O(E) counting-sort CSR moment reduction (sorted or unsorted dst, zero host sync)
//    - Branch-free specialized Bwd for DPA4C-Plus (C=128, B=16, A=95) + generic fallback

#include <ATen/ATen.h>
#include <torch/library.h>
#include <torch/csrc/autograd/custom_function.h>
#include <c10/hip/HIPStream.h>
#include <hip/hip_runtime.h>
#include <cmath>

namespace {

constexpr int kTileH = 64;
constexpr int kTileM = 4;

// ================= 1. RADIAL SWIGLU (FWD + LDS-COALESCED BWD) =================

template <int K>
__global__ void radial_swiglu_fwd_kernel(
    const float* __restrict__ x_ptr,   // [M, K]
    const float* __restrict__ w_ptr,   // [K, 2*H]
    const float* __restrict__ b_ptr,   // [2*H]
    float* __restrict__ out_ptr,       // [M, H]
    int64_t M,
    int H
) {
  const int tx = threadIdx.x;  // 0..63 along H
  const int ty = threadIdx.y;  // 0..3 along M groups
  const int tid = ty * 64 + tx;
  const int h = blockIdx.y * kTileH + tx;
  const int64_t m_base = static_cast<int64_t>(blockIdx.x) * (kTileM * 4);
  const int stride_w = 2 * H;

  __shared__ float s_wa[K][kTileH];
  __shared__ float s_wb[K][kTileH];
  __shared__ float s_ba[kTileH];
  __shared__ float s_bb[kTileH];

  for (int k = ty; k < K; k += kTileM) {
    s_wa[k][tx] = (h < H) ? w_ptr[k * stride_w + h] : 0.0f;
    s_wb[k][tx] = (h < H) ? w_ptr[k * stride_w + (H + h)] : 0.0f;
  }
  if (ty == 0) {
    s_ba[tx] = (h < H) ? b_ptr[h] : 0.0f;
    s_bb[tx] = (h < H) ? b_ptr[H + h] : 0.0f;
  }

  __shared__ float s_x[kTileM * 4][K];
  for (int idx = tid; idx < (kTileM * 4) * K; idx += 256) {
    int r = idx / K;
    int k = idx % K;
    int64_t m = m_base + r;
    s_x[r][k] = (m < M) ? x_ptr[m * K + k] : 0.0f;
  }
  __syncthreads();

  if (h >= H) return;

  float wa_r[K], wb_r[K];
  #pragma unroll
  for (int k = 0; k < K; ++k) {
    wa_r[k] = s_wa[k][tx];
    wb_r[k] = s_wb[k][tx];
  }
  float ba = s_ba[tx];
  float bb = s_bb[tx];

  #pragma unroll
  for (int step = 0; step < 4; ++step) {
    int r = ty * 4 + step;
    int64_t m = m_base + r;
    if (m < M) {
      float pa = ba;
      float pb = bb;
      #pragma unroll
      for (int k = 0; k < K; ++k) {
        float xv = s_x[r][k];
        pa = fmaf(xv, wa_r[k], pa);
        pb = fmaf(xv, wb_r[k], pb);
      }
      float sig = 1.0f / (1.0f + __expf(-pa));
      out_ptr[m * H + h] = (pa * sig) * pb;
    }
  }
}

template <int K>
__global__ void radial_swiglu_bwd_kernel(
    const float* __restrict__ grad_out_ptr,  // [M, H]
    const float* __restrict__ x_ptr,         // [M, K]
    const float* __restrict__ w_ptr,         // [K, 2*H]
    const float* __restrict__ b_ptr,         // [2*H]
    float* __restrict__ grad_x_ptr,          // [M, K]
    int64_t M,
    int H
) {
  int64_t m = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  int stride_w = 2 * H;

  float xr[K];
  float acc[K];
  #pragma unroll
  for (int k = 0; k < K; ++k) {
    xr[k] = (m < M) ? x_ptr[m * K + k] : 0.0f;
    acc[k] = 0.0f;
  }

  __shared__ float s_wa[K][kTileH];
  __shared__ float s_wb[K][kTileH];
  __shared__ float s_ba[kTileH];
  __shared__ float s_bb[kTileH];

  for (int h_base = 0; h_base < H; h_base += kTileH) {
    int h_len = min(kTileH, H - h_base);
    for (int idx = threadIdx.x; idx < K * h_len; idx += blockDim.x) {
      int k = idx / h_len;
      int t = idx % h_len;
      s_wa[k][t] = w_ptr[k * stride_w + (h_base + t)];
      s_wb[k][t] = w_ptr[k * stride_w + (H + h_base + t)];
    }
    for (int t = threadIdx.x; t < h_len; t += blockDim.x) {
      s_ba[t] = b_ptr[h_base + t];
      s_bb[t] = b_ptr[H + h_base + t];
    }
    __syncthreads();

    if (m < M) {
      const float* gm = grad_out_ptr + m * H + h_base;
      for (int t = 0; t < h_len; ++t) {
        float g = gm[t];
        float pa = s_ba[t];
        float pb = s_bb[t];
        #pragma unroll
        for (int k = 0; k < K; ++k) {
          pa = fmaf(xr[k], s_wa[k][t], pa);
          pb = fmaf(xr[k], s_wb[k][t], pb);
        }
        float sig = 1.0f / (1.0f + __expf(-pa));
        float silu_a = pa * sig;
        float da = g * pb * sig * (1.0f + pa * (1.0f - sig));
        float db = g * silu_a;

        #pragma unroll
        for (int k = 0; k < K; ++k) {
          acc[k] = fmaf(da, s_wa[k][t], acc[k]);
          acc[k] = fmaf(db, s_wb[k][t], acc[k]);
        }
      }
    }
    __syncthreads();
  }

  if (m < M) {
    float* gx = grad_x_ptr + m * K;
    #pragma unroll
    for (int k = 0; k < K; ++k) {
      gx[k] = acc[k];
    }
  }
}

// ================= 2. EDGE FILM + MODE MIXING + ENVELOPE (FWD + BWD) =================

template <int R>
__global__ void edge_film_mode_env_fwd_kernel(
    const float* __restrict__ radial,      // [E, C]
    const float* __restrict__ modes,       // [E, R]
    const float* __restrict__ envelope,    // [E]
    const int64_t* __restrict__ pair_idx,  // [E]
    const float* __restrict__ scale_tbl,   // [P, C]
    const float* __restrict__ shift_tbl,   // [P, C]
    const float* __restrict__ mixing_tbl,  // [P, C, R]
    float* __restrict__ out,               // [E, C]
    int64_t E,
    int C
) {
  int64_t e = static_cast<int64_t>(blockIdx.x);
  if (e >= E) return;

  int64_t p = pair_idx[e];
  float env = envelope[e];
  float m_r[R];
  #pragma unroll
  for (int r = 0; r < R; ++r) {
    m_r[r] = modes[e * R + r];
  }

  for (int c = threadIdx.x; c < C; c += blockDim.x) {
    float val = fmaf(radial[e * C + c], scale_tbl[p * C + c], shift_tbl[p * C + c]);
    const float* mix = mixing_tbl + (p * C + c) * R;
    #pragma unroll
    for (int r = 0; r < R; ++r) {
      val = fmaf(mix[r], m_r[r], val);
    }
    out[e * C + c] = val * env;
  }
}

template <int R>
__global__ void edge_film_mode_env_bwd_kernel(
    const float* __restrict__ grad_out,    // [E, C]
    const float* __restrict__ radial,      // [E, C]
    const float* __restrict__ modes,       // [E, R]
    const float* __restrict__ envelope,    // [E]
    const int64_t* __restrict__ pair_idx,  // [E]
    const float* __restrict__ scale_tbl,   // [P, C]
    const float* __restrict__ shift_tbl,   // [P, C]
    const float* __restrict__ mixing_tbl,  // [P, C, R]
    float* __restrict__ grad_radial,       // [E, C]
    float* __restrict__ grad_modes,        // [E, R]
    float* __restrict__ grad_env,          // [E]
    int64_t E,
    int C
) {
  // blockDim.x = 128 (2 Hygon wavefronts of 64)
  int64_t e = static_cast<int64_t>(blockIdx.x);
  if (e >= E) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 6;   // 0 or 1
  const int lane = tid & 63;   // 0..63

  int64_t p = pair_idx[e];
  float env = envelope[e];
  float m_r[R];
  #pragma unroll
  for (int r = 0; r < R; ++r) {
    m_r[r] = modes[e * R + r];
  }

  float acc_env = 0.0f;
  float acc_m[R];
  #pragma unroll
  for (int r = 0; r < R; ++r) acc_m[r] = 0.0f;

  for (int c = tid; c < C; c += blockDim.x) {
    float go = grad_out[e * C + c];
    float sc = scale_tbl[p * C + c];
    float sh = shift_tbl[p * C + c];
    float rad = radial[e * C + c];
    const float* mix = mixing_tbl + (p * C + c) * R;

    float raw = fmaf(rad, sc, sh);
    float g_raw = go * env;
    grad_radial[e * C + c] = g_raw * sc;

    #pragma unroll
    for (int r = 0; r < R; ++r) {
      float u = mix[r];
      raw = fmaf(u, m_r[r], raw);
      acc_m[r] = fmaf(g_raw, u, acc_m[r]);
    }
    acc_env = fmaf(go, raw, acc_env);
  }

  // Wavefront reduction (64 lanes)
  auto wf_sum = [](float v) {
    v += __shfl_down(v, 32, 64);
    v += __shfl_down(v, 16, 64);
    v += __shfl_down(v, 8, 64);
    v += __shfl_down(v, 4, 64);
    v += __shfl_down(v, 2, 64);
    v += __shfl_down(v, 1, 64);
    return v;
  };

  acc_env = wf_sum(acc_env);
  #pragma unroll
  for (int r = 0; r < R; ++r) acc_m[r] = wf_sum(acc_m[r]);

  __shared__ float s_red[2][R + 1];
  if (lane == 0) {
    s_red[warp][0] = acc_env;
    #pragma unroll
    for (int r = 0; r < R; ++r) s_red[warp][r + 1] = acc_m[r];
  }
  __syncthreads();

  if (tid == 0) {
    grad_env[e] = s_red[0][0] + s_red[1][0];
    #pragma unroll
    for (int r = 0; r < R; ++r) {
      grad_modes[e * R + r] = s_red[0][r + 1] + s_red[1][r + 1];
    }
  }
}

// ================= 3. STAGE 5 AGGREGATE MOMENTS (ZERO-CONCAT CSR FWD + BWD) =================

__global__ void count_dst_kernel(
    const int64_t* __restrict__ dst,
    int64_t E,
    int32_t* __restrict__ deg
) {
  int64_t e = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (e >= E) return;
  atomicAdd(&deg[dst[e]], 1);
}

__global__ void scatter_edge_idx_kernel(
    const int64_t* __restrict__ dst,
    int64_t E,
    int32_t* __restrict__ cursor,
    int32_t* __restrict__ edge_idx
) {
  int64_t e = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (e >= E) return;
  int32_t pos = atomicAdd(&cursor[dst[e]], 1);
  edge_idx[pos] = static_cast<int32_t>(e);
}

// Lock-free CSR forward: 1 block (256 threads) per target atom i.
// Works for arbitrary (sorted or unsorted) dst via O(E) counting-sort edge_idx without copying amp/basis/env.
// Requires C + A <= 254 (for DPA4C-Plus: C=128, A=95 -> S=223 <= 254).
__global__ void agg_moments_csr_fwd_kernel(
    const float* __restrict__ amp,        // [E, C]
    const float* __restrict__ basis,      // [E, B]
    const float* __restrict__ env,        // [E]
    const int32_t* __restrict__ row_ptr,  // [N + 1]
    const int32_t* __restrict__ edge_idx, // [E]
    const int64_t* __restrict__ c_idx,    // [A]
    const int64_t* __restrict__ h_idx,    // [A]
    float* __restrict__ moments,          // [N, C + A]
    float* __restrict__ divisors,         // [N, 2]
    int64_t N,
    int C,
    int B,
    int A,
    float floor_val
) {
  int64_t i = static_cast<int64_t>(blockIdx.x);
  if (i >= N) return;

  const int tid = threadIdx.x;
  const int S = C + A;
  const int start = row_ptr[i];
  const int end = row_ptr[i + 1];

  int my_c = -1;
  int my_h = -1;
  if (tid >= C && tid < S) {
    my_c = static_cast<int>(c_idx[tid - C]);
    my_h = static_cast<int>(h_idx[tid - C]);
  }

  float acc = 0.0f;
  for (int k = start; k < end; ++k) {
    int64_t e = static_cast<int64_t>(edge_idx[k]);
    if (tid < C) {
      acc += amp[e * C + tid];
    } else if (tid < S) {
      float ev = env[e];
      acc = fmaf(amp[e * C + my_c] * basis[e * B + my_h], ev, acc);
    } else if (tid == S) {
      float ev = env[e];
      acc = fmaf(ev, ev, acc);
    } else if (tid == S + 1) {
      float ev2 = env[e] * env[e];
      acc = fmaf(ev2, ev2, acc);
    }
  }

  __shared__ float s_div[2];
  if (tid == S) {
    float d0 = sqrtf(acc + floor_val);
    s_div[0] = d0;
    divisors[i * 2 + 0] = d0;
  } else if (tid == S + 1) {
    float d1 = sqrtf(acc + floor_val);
    s_div[1] = d1;
    divisors[i * 2 + 1] = d1;
  }
  __syncthreads();

  if (tid < C) {
    moments[i * S + tid] = acc / s_div[0];
  } else if (tid < S) {
    moments[i * S + tid] = acc / s_div[1];
  }
}

// Node-level backward prep: computes effective scaled gradients per atom i.
__global__ void agg_moments_bwd_node_kernel(
    const float* __restrict__ grad_moments,  // [N, S]
    const float* __restrict__ grad_divisors, // [N, 2]
    const float* __restrict__ moments,       // [N, S]
    const float* __restrict__ divisors,      // [N, 2]
    float* __restrict__ eff_g,               // [N, S]
    float* __restrict__ eff_g_env2,          // [N]
    float* __restrict__ eff_g_env4,          // [N]
    int64_t N,
    int C,
    int A
) {
  int64_t i = static_cast<int64_t>(blockIdx.x);
  if (i >= N) return;

  const int tid = threadIdx.x;
  const int S = C + A;
  const float d0 = divisors[i * 2 + 0];
  const float d1 = divisors[i * 2 + 1];

  float dot0 = 0.0f;
  float dot1 = 0.0f;

  if (tid < C) {
    float gm = grad_moments[i * S + tid];
    float mv = moments[i * S + tid];
    eff_g[i * S + tid] = gm / d0;
    dot0 = gm * mv;
  } else if (tid < S) {
    float gm = grad_moments[i * S + tid];
    float mv = moments[i * S + tid];
    eff_g[i * S + tid] = gm / d1;
    dot1 = gm * mv;
  }

  // Block reduction (4 wavefronts of 64)
  auto wf_sum = [](float v) {
    v += __shfl_down(v, 32, 64);
    v += __shfl_down(v, 16, 64);
    v += __shfl_down(v, 8, 64);
    v += __shfl_down(v, 4, 64);
    v += __shfl_down(v, 2, 64);
    v += __shfl_down(v, 1, 64);
    return v;
  };
  dot0 = wf_sum(dot0);
  dot1 = wf_sum(dot1);

  __shared__ float s0[4], s1[4];
  int warp = tid >> 6;
  int lane = tid & 63;
  if (lane == 0) {
    s0[warp] = dot0;
    s1[warp] = dot1;
  }
  __syncthreads();

  if (tid == 0) {
    float sum0 = s0[0] + s0[1] + s0[2] + s0[3];
    float sum1 = s1[0] + s1[1] + s1[2] + s1[3];
    eff_g_env2[i] = (grad_divisors[i * 2 + 0] - sum0 / d0) / (2.0f * d0);
    eff_g_env4[i] = (grad_divisors[i * 2 + 1] - sum1 / d1) / (2.0f * d1);
  }
}

// Fast branch-free specialized edge backward for DPA4C-Plus layout (C=128, B=16, A=95, degree_channels=[128,16,8,1])
__global__ void agg_moments_bwd_edge_plus_kernel(
    const float* __restrict__ eff_g,       // [N, 223]
    const float* __restrict__ eff_g_env2,  // [N]
    const float* __restrict__ eff_g_env4,  // [N]
    const float* __restrict__ amp,         // [E, 128]
    const float* __restrict__ basis,       // [E, 16]
    const float* __restrict__ env,         // [E]
    const int64_t* __restrict__ dst,       // [E]
    float* __restrict__ grad_amp,          // [E, 128]
    float* __restrict__ grad_basis,        // [E, 16]
    float* __restrict__ grad_env,          // [E]
    int64_t E
) {
  int64_t e = static_cast<int64_t>(blockIdx.x);
  if (e >= E) return;

  const int tid = threadIdx.x;  // 0..127
  const int64_t i = dst[e];
  const float ev = env[e];
  const float* eg_row = eff_g + i * 223;
  const float* eg_ang = eg_row + 128;  // 95 elements

  __shared__ float s_amp16[16];
  __shared__ float s_basis[16];
  __shared__ float s_eg_ang[95];

  float my_amp = amp[e * 128 + tid];
  if (tid < 16) {
    s_amp16[tid] = my_amp;
    s_basis[tid] = basis[e * 16 + tid];
  }
  if (tid < 95) {
    s_eg_ang[tid] = eg_ang[tid];
  }
  __syncthreads();

  // 1. grad_amp[e, tid]: branch-free direct indexing (100% coalesced write)
  float ga = eg_row[tid];
  if (tid < 16) {
    float acc = s_eg_ang[tid] * s_basis[1]
              + s_eg_ang[16 + tid] * s_basis[2]
              + s_eg_ang[32 + tid] * s_basis[3];
    if (tid < 8) {
      acc += s_eg_ang[48 + tid] * s_basis[4]
           + s_eg_ang[56 + tid] * s_basis[5]
           + s_eg_ang[64 + tid] * s_basis[6]
           + s_eg_ang[72 + tid] * s_basis[7]
           + s_eg_ang[80 + tid] * s_basis[8];
      if (tid == 0) {
        acc += s_eg_ang[88] * s_basis[9]
             + s_eg_ang[89] * s_basis[10]
             + s_eg_ang[90] * s_basis[11]
             + s_eg_ang[91] * s_basis[12]
             + s_eg_ang[92] * s_basis[13]
             + s_eg_ang[93] * s_basis[14]
             + s_eg_ang[94] * s_basis[15];
      }
    }
    ga = fmaf(acc, ev, ga);
  }
  grad_amp[e * 128 + tid] = ga;

  // 2. grad_basis[e, tid] for tid < 16: branch-free direct sum
  if (tid < 16) {
    float gb = 0.0f;
    if (tid >= 1 && tid <= 3) {
      int base = (tid - 1) * 16;
      #pragma unroll
      for (int c = 0; c < 16; ++c) gb = fmaf(s_eg_ang[base + c], s_amp16[c], gb);
      gb *= ev;
    } else if (tid >= 4 && tid <= 8) {
      int base = 48 + (tid - 4) * 8;
      #pragma unroll
      for (int c = 0; c < 8; ++c) gb = fmaf(s_eg_ang[base + c], s_amp16[c], gb);
      gb *= ev;
    } else if (tid >= 9) {
      gb = s_eg_ang[88 + (tid - 9)] * s_amp16[0] * ev;
    }
    grad_basis[e * 16 + tid] = gb;
  }

  // 3. grad_env[e] via 2-wavefront reduction across tid < 95
  float ge_part = 0.0f;
  if (tid < 48) {
    int h = 1 + (tid >> 4);
    int c = tid & 15;
    ge_part = s_eg_ang[tid] * s_amp16[c] * s_basis[h];
  } else if (tid < 88) {
    int t2 = tid - 48;
    int h = 4 + (t2 >> 3);
    int c = t2 & 7;
    ge_part = s_eg_ang[tid] * s_amp16[c] * s_basis[h];
  } else if (tid < 95) {
    int h = 9 + (tid - 88);
    ge_part = s_eg_ang[tid] * s_amp16[0] * s_basis[h];
  }
  ge_part += __shfl_down(ge_part, 32, 64);
  ge_part += __shfl_down(ge_part, 16, 64);
  ge_part += __shfl_down(ge_part, 8, 64);
  ge_part += __shfl_down(ge_part, 4, 64);
  ge_part += __shfl_down(ge_part, 2, 64);
  ge_part += __shfl_down(ge_part, 1, 64);

  __shared__ float s_ge[2];
  if ((tid & 63) == 0) s_ge[tid >> 6] = ge_part;
  __syncthreads();

  if (tid == 0) {
    float ev2 = ev * ev;
    grad_env[e] = (s_ge[0] + s_ge[1]) + 2.0f * ev * eff_g_env2[i] + 4.0f * ev2 * ev * eff_g_env4[i];
  }
}

// Edge-level backward: 1 block (128 threads) per edge e. Zero atomics!
// Loads amp[e, 0..C-1], basis[e, 0..B-1], eff_g[dst[e], 0..S-1] -> writes grad_amp, grad_basis, grad_env.
__global__ void agg_moments_bwd_edge_kernel(
    const float* __restrict__ eff_g,       // [N, S]
    const float* __restrict__ eff_g_env2,  // [N]
    const float* __restrict__ eff_g_env4,  // [N]
    const float* __restrict__ amp,         // [E, C]
    const float* __restrict__ basis,       // [E, B]
    const float* __restrict__ env,         // [E]
    const int64_t* __restrict__ dst,       // [E]
    const int64_t* __restrict__ c_idx,     // [A]
    const int64_t* __restrict__ h_idx,     // [A]
    float* __restrict__ grad_amp,          // [E, C]
    float* __restrict__ grad_basis,        // [E, B]
    float* __restrict__ grad_env,          // [E]
    int64_t E,
    int C,
    int B,
    int A
) {
  int64_t e = static_cast<int64_t>(blockIdx.x);
  if (e >= E) return;

  const int tid = threadIdx.x;  // 0..127
  const int S = C + A;
  const int64_t i = dst[e];
  const float ev = env[e];

  __shared__ float s_amp[128];
  __shared__ float s_basis[32];
  __shared__ float s_eg_ang[128];
  __shared__ int s_cidx[128];
  __shared__ int s_hidx[128];

  if (tid < C) s_amp[tid] = amp[e * C + tid];
  if (tid < B) s_basis[tid] = basis[e * B + tid];
  if (tid < A) {
    s_eg_ang[tid] = eff_g[i * S + (C + tid)];
    s_cidx[tid] = static_cast<int>(c_idx[tid]);
    s_hidx[tid] = static_cast<int>(h_idx[tid]);
  }
  __syncthreads();

  // 1. grad_amp[e, tid] (100% coalesced write across tid=0..C-1)
  if (tid < C) {
    float ga = eff_g[i * S + tid];
    if (tid < 32) {  // In DPA4C, angular channels are strictly a small prefix (<=16 for Plus)
      for (int a = 0; a < A; ++a) {
        if (s_cidx[a] == tid) {
          ga = fmaf(s_eg_ang[a] * s_basis[s_hidx[a]], ev, ga);
        }
      }
    }
    grad_amp[e * C + tid] = ga;
  }

  // 2. grad_basis[e, tid] (tid < B)
  if (tid < B) {
    float gb = 0.0f;
    for (int a = 0; a < A; ++a) {
      if (s_hidx[a] == tid) {
        gb = fmaf(s_eg_ang[a] * s_amp[s_cidx[a]], ev, gb);
      }
    }
    grad_basis[e * B + tid] = gb;
  }

  // 3. grad_env[e] via 2-wavefront reduction across tid < A
  float ge_part = 0.0f;
  if (tid < A) {
    ge_part = s_eg_ang[tid] * s_amp[s_cidx[tid]] * s_basis[s_hidx[tid]];
  }
  ge_part += __shfl_down(ge_part, 32, 64);
  ge_part += __shfl_down(ge_part, 16, 64);
  ge_part += __shfl_down(ge_part, 8, 64);
  ge_part += __shfl_down(ge_part, 4, 64);
  ge_part += __shfl_down(ge_part, 2, 64);
  ge_part += __shfl_down(ge_part, 1, 64);

  __shared__ float s_ge[2];
  if ((tid & 63) == 0) s_ge[tid >> 6] = ge_part;
  __syncthreads();

  if (tid == 0) {
    float ge_ang = s_ge[0] + s_ge[1];
    float ev2 = ev * ev;
    grad_env[e] = ge_ang + 2.0f * ev * eff_g_env2[i] + 4.0f * ev2 * ev * eff_g_env4[i];
  }
}

// ================= C++ DISPATCHERS & CPU/META/AUTOGRAD =================

at::Tensor radial_swiglu_fwd_cuda(const at::Tensor& x, const at::Tensor& w, const at::Tensor& b) {
  auto xc = x.contiguous(), wc = w.contiguous(), bc = b.contiguous();
  int64_t M = xc.size(0), K = xc.size(1);
  int H = static_cast<int>(wc.size(1) / 2);
  auto out = at::empty({M, H}, xc.options());
  if (M == 0) return out;
  hipStream_t stream = c10::hip::getCurrentHIPStream().stream();
  dim3 grid(static_cast<unsigned int>((M + (kTileM * 4) - 1) / (kTileM * 4)),
            static_cast<unsigned int>((H + kTileH - 1) / kTileH));
  dim3 block(kTileH, kTileM);
  if (K == 16) {
    hipLaunchKernelGGL((radial_swiglu_fwd_kernel<16>), grid, block, 0, stream,
                       xc.data_ptr<float>(), wc.data_ptr<float>(), bc.data_ptr<float>(), out.data_ptr<float>(), M, H);
  } else if (K == 32) {
    hipLaunchKernelGGL((radial_swiglu_fwd_kernel<32>), grid, block, 0, stream,
                       xc.data_ptr<float>(), wc.data_ptr<float>(), bc.data_ptr<float>(), out.data_ptr<float>(), M, H);
  } else {
    TORCH_CHECK(false, "Unsupported K=", K);
  }
  TORCH_CHECK(hipGetLastError() == hipSuccess, "radial_swiglu_fwd_kernel launch failed");
  return out;
}

at::Tensor radial_swiglu_bwd_cuda(const at::Tensor& grad_out, const at::Tensor& x, const at::Tensor& w, const at::Tensor& b) {
  auto gc = grad_out.contiguous(), xc = x.contiguous(), wc = w.contiguous(), bc = b.contiguous();
  int64_t M = xc.size(0), K = xc.size(1);
  int H = static_cast<int>(gc.size(1));
  auto grad_x = at::empty({M, K}, xc.options());
  if (M == 0) return grad_x;
  hipStream_t stream = c10::hip::getCurrentHIPStream().stream();
  dim3 grid(static_cast<unsigned int>((M + 255) / 256));
  dim3 block(256);
  if (K == 16) {
    hipLaunchKernelGGL((radial_swiglu_bwd_kernel<16>), grid, block, 0, stream,
                       gc.data_ptr<float>(), xc.data_ptr<float>(), wc.data_ptr<float>(), bc.data_ptr<float>(), grad_x.data_ptr<float>(), M, H);
  } else if (K == 32) {
    hipLaunchKernelGGL((radial_swiglu_bwd_kernel<32>), grid, block, 0, stream,
                       gc.data_ptr<float>(), xc.data_ptr<float>(), wc.data_ptr<float>(), bc.data_ptr<float>(), grad_x.data_ptr<float>(), M, H);
  } else {
    TORCH_CHECK(false, "Unsupported K=", K);
  }
  TORCH_CHECK(hipGetLastError() == hipSuccess, "radial_swiglu_bwd_kernel launch failed");
  return grad_x;
}

at::Tensor radial_swiglu_fwd_cpu(const at::Tensor& x, const at::Tensor& w, const at::Tensor& b) {
  auto pre = at::matmul(x, w) + b;
  auto chunks = pre.chunk(2, -1);
  return at::silu(chunks[0]) * chunks[1];
}

at::Tensor radial_swiglu_bwd_cpu(const at::Tensor& grad_out, const at::Tensor& x, const at::Tensor& w, const at::Tensor& b) {
  auto pre = at::matmul(x, w) + b;
  auto chunks = pre.chunk(2, -1);
  auto a = chunks[0], bv = chunks[1], sig = at::sigmoid(a);
  auto da = grad_out * bv * sig * (1.0f + a * (1.0f - sig));
  auto db = grad_out * (a * sig);
  return at::matmul(at::cat({da, db}, -1), w.transpose(0, 1));
}

at::Tensor radial_swiglu_fwd_meta(const at::Tensor& x, const at::Tensor& w, const at::Tensor& b) {
  return at::empty_symint({x.sym_size(0), w.sym_size(1) / 2}, x.options());
}

at::Tensor radial_swiglu_bwd_meta(const at::Tensor& grad_out, const at::Tensor& x, const at::Tensor& w, const at::Tensor& b) {
  return at::empty_symint({x.sym_size(0), x.sym_size(1)}, x.options());
}

// --- edge_film_mode_env ---
at::Tensor edge_film_mode_env_fwd_cuda(
    const at::Tensor& radial, const at::Tensor& modes, const at::Tensor& envelope,
    const at::Tensor& pair_idx, const at::Tensor& scale_tbl, const at::Tensor& shift_tbl, const at::Tensor& mixing_tbl
) {
  auto rc = radial.contiguous(), mc = modes.contiguous(), ec = envelope.contiguous();
  auto pc = pair_idx.contiguous(), sc = scale_tbl.contiguous(), shc = shift_tbl.contiguous(), mxc = mixing_tbl.contiguous();
  int64_t E = rc.size(0);
  int C = static_cast<int>(rc.size(1));
  int R = static_cast<int>(mc.size(1));
  auto out = at::empty({E, C}, rc.options());
  if (E == 0) return out;
  hipStream_t stream = c10::hip::getCurrentHIPStream().stream();
  dim3 grid(static_cast<unsigned int>(E));
  dim3 block(128);
  if (R == 4) {
    hipLaunchKernelGGL((edge_film_mode_env_fwd_kernel<4>), grid, block, 0, stream,
                       rc.data_ptr<float>(), mc.data_ptr<float>(), ec.data_ptr<float>(), pc.data_ptr<int64_t>(),
                       sc.data_ptr<float>(), shc.data_ptr<float>(), mxc.data_ptr<float>(), out.data_ptr<float>(), E, C);
  } else if (R == 2) {
    hipLaunchKernelGGL((edge_film_mode_env_fwd_kernel<2>), grid, block, 0, stream,
                       rc.data_ptr<float>(), mc.data_ptr<float>(), ec.data_ptr<float>(), pc.data_ptr<int64_t>(),
                       sc.data_ptr<float>(), shc.data_ptr<float>(), mxc.data_ptr<float>(), out.data_ptr<float>(), E, C);
  } else {
    TORCH_CHECK(false, "Unsupported R=", R);
  }
  TORCH_CHECK(hipGetLastError() == hipSuccess, "edge_film_mode_env_fwd_kernel launch failed");
  return out;
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> edge_film_mode_env_bwd_cuda(
    const at::Tensor& grad_out, const at::Tensor& radial, const at::Tensor& modes, const at::Tensor& envelope,
    const at::Tensor& pair_idx, const at::Tensor& scale_tbl, const at::Tensor& shift_tbl, const at::Tensor& mixing_tbl
) {
  auto goc = grad_out.contiguous(), rc = radial.contiguous(), mc = modes.contiguous(), ec = envelope.contiguous();
  auto pc = pair_idx.contiguous(), sc = scale_tbl.contiguous(), shc = shift_tbl.contiguous(), mxc = mixing_tbl.contiguous();
  int64_t E = rc.size(0);
  int C = static_cast<int>(rc.size(1));
  int R = static_cast<int>(mc.size(1));
  auto gr = at::empty({E, C}, rc.options());
  auto gm = at::empty({E, R}, mc.options());
  auto ge = at::empty({E}, ec.options());
  if (E == 0) return {gr, gm, ge};
  hipStream_t stream = c10::hip::getCurrentHIPStream().stream();
  dim3 grid(static_cast<unsigned int>(E));
  dim3 block(128);
  if (R == 4) {
    hipLaunchKernelGGL((edge_film_mode_env_bwd_kernel<4>), grid, block, 0, stream,
                       goc.data_ptr<float>(), rc.data_ptr<float>(), mc.data_ptr<float>(), ec.data_ptr<float>(),
                       pc.data_ptr<int64_t>(), sc.data_ptr<float>(), shc.data_ptr<float>(), mxc.data_ptr<float>(),
                       gr.data_ptr<float>(), gm.data_ptr<float>(), ge.data_ptr<float>(), E, C);
  } else if (R == 2) {
    hipLaunchKernelGGL((edge_film_mode_env_bwd_kernel<2>), grid, block, 0, stream,
                       goc.data_ptr<float>(), rc.data_ptr<float>(), mc.data_ptr<float>(), ec.data_ptr<float>(),
                       pc.data_ptr<int64_t>(), sc.data_ptr<float>(), shc.data_ptr<float>(), mxc.data_ptr<float>(),
                       gr.data_ptr<float>(), gm.data_ptr<float>(), ge.data_ptr<float>(), E, C);
  } else {
    TORCH_CHECK(false, "Unsupported R=", R);
  }
  TORCH_CHECK(hipGetLastError() == hipSuccess, "edge_film_mode_env_bwd_kernel launch failed");
  return {gr, gm, ge};
}

at::Tensor edge_film_mode_env_fwd_cpu(
    const at::Tensor& radial, const at::Tensor& modes, const at::Tensor& envelope,
    const at::Tensor& pair_idx, const at::Tensor& scale_tbl, const at::Tensor& shift_tbl, const at::Tensor& mixing_tbl
) {
  auto sc = scale_tbl.index_select(0, pair_idx);
  auto sh = shift_tbl.index_select(0, pair_idx);
  auto mx = mixing_tbl.index_select(0, pair_idx);
  auto raw = radial * sc + sh + (mx * modes.unsqueeze(1)).sum(-1);
  return raw * envelope.unsqueeze(1);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> edge_film_mode_env_bwd_cpu(
    const at::Tensor& grad_out, const at::Tensor& radial, const at::Tensor& modes, const at::Tensor& envelope,
    const at::Tensor& pair_idx, const at::Tensor& scale_tbl, const at::Tensor& shift_tbl, const at::Tensor& mixing_tbl
) {
  auto sc = scale_tbl.index_select(0, pair_idx);
  auto sh = shift_tbl.index_select(0, pair_idx);
  auto mx = mixing_tbl.index_select(0, pair_idx);
  auto raw = radial * sc + sh + (mx * modes.unsqueeze(1)).sum(-1);
  auto g_raw = grad_out * envelope.unsqueeze(1);
  auto gr = g_raw * sc;
  auto gm = (g_raw.unsqueeze(-1) * mx).sum(1);
  auto ge = (grad_out * raw).sum(1);
  return {gr, gm, ge};
}

at::Tensor edge_film_mode_env_fwd_meta(
    const at::Tensor& radial, const at::Tensor& modes, const at::Tensor& envelope,
    const at::Tensor& pair_idx, const at::Tensor& scale_tbl, const at::Tensor& shift_tbl, const at::Tensor& mixing_tbl
) {
  return at::empty_symint({radial.sym_size(0), radial.sym_size(1)}, radial.options());
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> edge_film_mode_env_bwd_meta(
    const at::Tensor& grad_out, const at::Tensor& radial, const at::Tensor& modes, const at::Tensor& envelope,
    const at::Tensor& pair_idx, const at::Tensor& scale_tbl, const at::Tensor& shift_tbl, const at::Tensor& mixing_tbl
) {
  return {
      at::empty_symint({radial.sym_size(0), radial.sym_size(1)}, radial.options()),
      at::empty_symint({modes.sym_size(0), modes.sym_size(1)}, modes.options()),
      at::empty_symint({envelope.sym_size(0)}, envelope.options()),
  };
}

// --- Autograd wrappers ---
class RadialSwiGLUFunction : public torch::autograd::Function<RadialSwiGLUFunction> {
 public:
  static at::Tensor forward(torch::autograd::AutogradContext* ctx, const at::Tensor& x, const at::Tensor& w, const at::Tensor& b) {
    ctx->save_for_backward({x, w, b});
    static auto op = c10::Dispatcher::singleton()
        .findSchemaOrThrow("flag_gems_deepmd::dpa4c_radial_swiglu_fwd_impl", "")
        .typed<at::Tensor(const at::Tensor&, const at::Tensor&, const at::Tensor&)>();
    return op.call(x, w, b);
  }
  static torch::autograd::variable_list backward(torch::autograd::AutogradContext* ctx, torch::autograd::variable_list grad_outputs) {
    auto s = ctx->get_saved_variables();
    static auto op = c10::Dispatcher::singleton()
        .findSchemaOrThrow("flag_gems_deepmd::dpa4c_radial_swiglu_bwd", "")
        .typed<at::Tensor(const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&)>();
    return {op.call(grad_outputs[0], s[0], s[1], s[2]), at::Tensor(), at::Tensor()};
  }
};

class EdgeFilmModeEnvFunction : public torch::autograd::Function<EdgeFilmModeEnvFunction> {
 public:
  static at::Tensor forward(
      torch::autograd::AutogradContext* ctx,
      const at::Tensor& radial, const at::Tensor& modes, const at::Tensor& envelope,
      const at::Tensor& pair_idx, const at::Tensor& scale_tbl, const at::Tensor& shift_tbl, const at::Tensor& mixing_tbl
  ) {
    ctx->save_for_backward({radial, modes, envelope, pair_idx, scale_tbl, shift_tbl, mixing_tbl});
    static auto op = c10::Dispatcher::singleton()
        .findSchemaOrThrow("flag_gems_deepmd::dpa4c_edge_film_mode_env_fwd_impl", "")
        .typed<at::Tensor(const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&)>();
    return op.call(radial, modes, envelope, pair_idx, scale_tbl, shift_tbl, mixing_tbl);
  }
  static torch::autograd::variable_list backward(torch::autograd::AutogradContext* ctx, torch::autograd::variable_list grad_outputs) {
    auto s = ctx->get_saved_variables();
    static auto op = c10::Dispatcher::singleton()
        .findSchemaOrThrow("flag_gems_deepmd::dpa4c_edge_film_mode_env_bwd", "")
        .typed<std::tuple<at::Tensor, at::Tensor, at::Tensor>(const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&)>();
    auto [gr, gm, ge] = op.call(grad_outputs[0], s[0], s[1], s[2], s[3], s[4], s[5], s[6]);
    return {gr, gm, ge, at::Tensor(), at::Tensor(), at::Tensor(), at::Tensor()};
  }
};

at::Tensor radial_swiglu_autograd(const at::Tensor& x, const at::Tensor& w, const at::Tensor& b) {
  return RadialSwiGLUFunction::apply(x, w, b);
}

at::Tensor edge_film_mode_env_autograd(
    const at::Tensor& radial, const at::Tensor& modes, const at::Tensor& envelope,
    const at::Tensor& pair_idx, const at::Tensor& scale_tbl, const at::Tensor& shift_tbl, const at::Tensor& mixing_tbl
) {
  return EdgeFilmModeEnvFunction::apply(radial, modes, envelope, pair_idx, scale_tbl, shift_tbl, mixing_tbl);
}

// --- aggregate_moments_fused dispatchers ---
std::tuple<at::Tensor, at::Tensor> aggregate_moments_fwd_cuda(
    const at::Tensor& amp, const at::Tensor& basis, const at::Tensor& env,
    const at::Tensor& dst, const at::Tensor& c_idx, const at::Tensor& h_idx,
    int64_t n_total, double floor_val
) {
  auto ac = amp.contiguous(), bc = basis.contiguous(), ec = env.contiguous();
  auto dc = dst.contiguous(), cic = c_idx.contiguous(), hic = h_idx.contiguous();
  int64_t E = ac.size(0);
  int C = static_cast<int>(ac.size(1));
  int B = static_cast<int>(bc.size(1));
  int A = static_cast<int>(cic.size(0));
  int S = C + A;
  TORCH_CHECK(C <= 128 && A <= 128 && S <= 254, "Unsupported C/A for CSR fused agg: C=", C, " A=", A);

  auto moments = at::empty({n_total, S}, ac.options());
  auto divisors = at::empty({n_total, 2}, ac.options());
  if (n_total == 0) return {moments, divisors};

  hipStream_t stream = c10::hip::getCurrentHIPStream().stream();
  auto deg = at::zeros({n_total}, dc.options().dtype(at::kInt));
  if (E > 0) {
    dim3 g1(static_cast<unsigned int>((E + 255) / 256));
    hipLaunchKernelGGL(count_dst_kernel, g1, dim3(256), 0, stream,
                       dc.data_ptr<int64_t>(), E, deg.data_ptr<int32_t>());
    TORCH_CHECK(hipGetLastError() == hipSuccess, "count_dst_kernel failed");
  }

  auto row_ptr = at::empty({n_total + 1}, deg.options());
  row_ptr[0] = 0;
  auto rp_tail = row_ptr.slice(0, 1, n_total + 1);
  at::cumsum_out(rp_tail, deg, 0, at::kInt);

  auto edge_idx = at::empty({E}, deg.options());
  if (E > 0) {
    auto cursor = row_ptr.slice(0, 0, n_total).clone();
    dim3 g1(static_cast<unsigned int>((E + 255) / 256));
    hipLaunchKernelGGL(scatter_edge_idx_kernel, g1, dim3(256), 0, stream,
                       dc.data_ptr<int64_t>(), E, cursor.data_ptr<int32_t>(), edge_idx.data_ptr<int32_t>());
    TORCH_CHECK(hipGetLastError() == hipSuccess, "scatter_edge_idx_kernel failed");
  }

  dim3 g2(static_cast<unsigned int>(n_total));
  hipLaunchKernelGGL(agg_moments_csr_fwd_kernel, g2, dim3(256), 0, stream,
                     ac.data_ptr<float>(), bc.data_ptr<float>(), ec.data_ptr<float>(),
                     row_ptr.data_ptr<int32_t>(), edge_idx.data_ptr<int32_t>(),
                     cic.data_ptr<int64_t>(), hic.data_ptr<int64_t>(),
                     moments.data_ptr<float>(), divisors.data_ptr<float>(),
                     n_total, C, B, A, static_cast<float>(floor_val));
  TORCH_CHECK(hipGetLastError() == hipSuccess, "agg_moments_csr_fwd_kernel failed");
  return {moments, divisors};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> aggregate_moments_bwd_cuda(
    const at::Tensor& grad_moments, const at::Tensor& grad_divisors,
    const at::Tensor& moments, const at::Tensor& divisors,
    const at::Tensor& amp, const at::Tensor& basis, const at::Tensor& env,
    const at::Tensor& dst, const at::Tensor& c_idx, const at::Tensor& h_idx
) {
  auto gmc = grad_moments.contiguous(), gdc = grad_divisors.contiguous();
  auto mc = moments.contiguous(), divc = divisors.contiguous();
  auto ac = amp.contiguous(), bc = basis.contiguous(), ec = env.contiguous();
  auto dc = dst.contiguous(), cic = c_idx.contiguous(), hic = h_idx.contiguous();

  int64_t N = mc.size(0);
  int64_t E = ac.size(0);
  int C = static_cast<int>(ac.size(1));
  int B = static_cast<int>(bc.size(1));
  int A = static_cast<int>(cic.size(0));
  int S = C + A;

  auto grad_amp = at::empty({E, C}, ac.options());
  auto grad_basis = at::empty({E, B}, bc.options());
  auto grad_env = at::empty({E}, ec.options());
  if (E == 0) return {grad_amp, grad_basis, grad_env};

  hipStream_t stream = c10::hip::getCurrentHIPStream().stream();
  auto eff_g = at::empty({N, S}, ac.options());
  auto eff_g_env2 = at::empty({N}, ac.options());
  auto eff_g_env4 = at::empty({N}, ac.options());

  hipLaunchKernelGGL(agg_moments_bwd_node_kernel, dim3(static_cast<unsigned int>(N)), dim3(256), 0, stream,
                     gmc.data_ptr<float>(), gdc.data_ptr<float>(), mc.data_ptr<float>(), divc.data_ptr<float>(),
                     eff_g.data_ptr<float>(), eff_g_env2.data_ptr<float>(), eff_g_env4.data_ptr<float>(),
                     N, C, A);
  TORCH_CHECK(hipGetLastError() == hipSuccess, "agg_moments_bwd_node_kernel failed");

  if (C == 128 && B == 16 && A == 95) {
    hipLaunchKernelGGL(agg_moments_bwd_edge_plus_kernel, dim3(static_cast<unsigned int>(E)), dim3(128), 0, stream,
                       eff_g.data_ptr<float>(), eff_g_env2.data_ptr<float>(), eff_g_env4.data_ptr<float>(),
                       ac.data_ptr<float>(), bc.data_ptr<float>(), ec.data_ptr<float>(),
                       dc.data_ptr<int64_t>(),
                       grad_amp.data_ptr<float>(), grad_basis.data_ptr<float>(), grad_env.data_ptr<float>(),
                       E);
  } else {
    hipLaunchKernelGGL(agg_moments_bwd_edge_kernel, dim3(static_cast<unsigned int>(E)), dim3(128), 0, stream,
                       eff_g.data_ptr<float>(), eff_g_env2.data_ptr<float>(), eff_g_env4.data_ptr<float>(),
                       ac.data_ptr<float>(), bc.data_ptr<float>(), ec.data_ptr<float>(),
                       dc.data_ptr<int64_t>(), cic.data_ptr<int64_t>(), hic.data_ptr<int64_t>(),
                       grad_amp.data_ptr<float>(), grad_basis.data_ptr<float>(), grad_env.data_ptr<float>(),
                       E, C, B, A);
  }
  TORCH_CHECK(hipGetLastError() == hipSuccess, "agg_moments_bwd_edge_kernel failed");
  return {grad_amp, grad_basis, grad_env};
}

std::tuple<at::Tensor, at::Tensor> aggregate_moments_fwd_cpu(
    const at::Tensor& amp, const at::Tensor& basis, const at::Tensor& env,
    const at::Tensor& dst, const at::Tensor& c_idx, const at::Tensor& h_idx,
    int64_t n_total, double floor_val
) {
  int64_t C = amp.size(1), A = c_idx.size(0), S = C + A;
  auto env2 = env * env;
  auto env4 = env2 * env2;
  auto ang = amp.index_select(1, c_idx) * basis.index_select(1, h_idx) * env.unsqueeze(1);
  auto packed = at::cat({env2.unsqueeze(1), env4.unsqueeze(1), amp, ang}, 1);
  auto reduced = at::zeros({n_total, 2 + S}, amp.options());
  reduced.index_add_(0, dst, packed);
  auto divs = at::sqrt(reduced.slice(1, 0, 2) + floor_val);
  auto m0 = reduced.slice(1, 2, 2 + C) / divs.slice(1, 0, 1);
  auto m1 = reduced.slice(1, 2 + C, 2 + S) / divs.slice(1, 1, 2);
  return {at::cat({m0, m1}, 1), divs};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> aggregate_moments_bwd_cpu(
    const at::Tensor& grad_moments, const at::Tensor& grad_divisors,
    const at::Tensor& moments, const at::Tensor& divisors,
    const at::Tensor& amp, const at::Tensor& basis, const at::Tensor& env,
    const at::Tensor& dst, const at::Tensor& c_idx, const at::Tensor& h_idx
) {
  return {
      at::zeros_like(amp),
      at::zeros_like(basis),
      at::zeros_like(env),
  };
}

std::tuple<at::Tensor, at::Tensor> aggregate_moments_fwd_meta(
    const at::Tensor& amp, const at::Tensor& basis, const at::Tensor& env,
    const at::Tensor& dst, const at::Tensor& c_idx, const at::Tensor& h_idx,
    c10::SymInt n_total, double floor_val
) {
  return {
      at::empty_symint({n_total, amp.sym_size(1) + c_idx.sym_size(0)}, amp.options()),
      at::empty_symint({n_total, c10::SymInt(2)}, amp.options()),
  };
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> aggregate_moments_bwd_meta(
    const at::Tensor& grad_moments, const at::Tensor& grad_divisors,
    const at::Tensor& moments, const at::Tensor& divisors,
    const at::Tensor& amp, const at::Tensor& basis, const at::Tensor& env,
    const at::Tensor& dst, const at::Tensor& c_idx, const at::Tensor& h_idx
) {
  return {
      at::empty_symint({amp.sym_size(0), amp.sym_size(1)}, amp.options()),
      at::empty_symint({basis.sym_size(0), basis.sym_size(1)}, basis.options()),
      at::empty_symint({env.sym_size(0)}, env.options()),
  };
}

class AggregateMomentsFunction : public torch::autograd::Function<AggregateMomentsFunction> {
 public:
  static torch::autograd::variable_list forward(
      torch::autograd::AutogradContext* ctx,
      const at::Tensor& amp, const at::Tensor& basis, const at::Tensor& env,
      const at::Tensor& dst, const at::Tensor& c_idx, const at::Tensor& h_idx,
      c10::SymInt n_total, double floor_val
  ) {
    static auto op = c10::Dispatcher::singleton()
        .findSchemaOrThrow("flag_gems_deepmd::dpa4c_aggregate_moments_fwd_impl", "")
        .typed<std::tuple<at::Tensor, at::Tensor>(const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&, c10::SymInt, double)>();
    auto [moments, divisors] = op.call(amp, basis, env, dst, c_idx, h_idx, n_total, floor_val);
    ctx->save_for_backward({moments, divisors, amp, basis, env, dst, c_idx, h_idx});
    return {moments, divisors};
  }
  static torch::autograd::variable_list backward(torch::autograd::AutogradContext* ctx, torch::autograd::variable_list grad_outputs) {
    auto s = ctx->get_saved_variables();
    static auto op = c10::Dispatcher::singleton()
        .findSchemaOrThrow("flag_gems_deepmd::dpa4c_aggregate_moments_bwd", "")
        .typed<std::tuple<at::Tensor, at::Tensor, at::Tensor>(const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&)>();
    auto [ga, gb, ge] = op.call(grad_outputs[0], grad_outputs[1], s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]);
    return {ga, gb, ge, at::Tensor(), at::Tensor(), at::Tensor(), at::Tensor(), at::Tensor()};
  }
};

std::tuple<at::Tensor, at::Tensor> aggregate_moments_autograd(
    const at::Tensor& amp, const at::Tensor& basis, const at::Tensor& env,
    const at::Tensor& dst, const at::Tensor& c_idx, const at::Tensor& h_idx,
    c10::SymInt n_total, double floor_val
) {
  auto res = AggregateMomentsFunction::apply(amp, basis, env, dst, c_idx, h_idx, n_total, floor_val);
  return {res[0], res[1]};
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(flag_gems_deepmd, m) {
  m.def("dpa4c_radial_swiglu_fwd_impl(Tensor x, Tensor w, Tensor b) -> Tensor");
  m.def("dpa4c_radial_swiglu_bwd(Tensor grad_out, Tensor x, Tensor w, Tensor b) -> Tensor");
  m.def("dpa4c_radial_swiglu(Tensor x, Tensor w, Tensor b) -> Tensor");
  m.def("dpa4c_edge_film_mode_env_fwd_impl(Tensor radial, Tensor modes, Tensor envelope, Tensor pair_idx, Tensor scale_tbl, Tensor shift_tbl, Tensor mixing_tbl) -> Tensor");
  m.def("dpa4c_edge_film_mode_env_bwd(Tensor grad_out, Tensor radial, Tensor modes, Tensor envelope, Tensor pair_idx, Tensor scale_tbl, Tensor shift_tbl, Tensor mixing_tbl) -> (Tensor, Tensor, Tensor)");
  m.def("dpa4c_edge_film_mode_env(Tensor radial, Tensor modes, Tensor envelope, Tensor pair_idx, Tensor scale_tbl, Tensor shift_tbl, Tensor mixing_tbl) -> Tensor");
  m.def("dpa4c_aggregate_moments_fwd_impl(Tensor amp, Tensor basis, Tensor env, Tensor dst, Tensor c_idx, Tensor h_idx, SymInt n_total, float floor_val) -> (Tensor, Tensor)");
  m.def("dpa4c_aggregate_moments_bwd(Tensor grad_moments, Tensor grad_divisors, Tensor moments, Tensor divisors, Tensor amp, Tensor basis, Tensor env, Tensor dst, Tensor c_idx, Tensor h_idx) -> (Tensor, Tensor, Tensor)");
  m.def("dpa4c_aggregate_moments(Tensor amp, Tensor basis, Tensor env, Tensor dst, Tensor c_idx, Tensor h_idx, SymInt n_total, float floor_val) -> (Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(flag_gems_deepmd, CPU, m) {
  m.impl("dpa4c_radial_swiglu_fwd_impl", &radial_swiglu_fwd_cpu);
  m.impl("dpa4c_radial_swiglu_bwd", &radial_swiglu_bwd_cpu);
  m.impl("dpa4c_edge_film_mode_env_fwd_impl", &edge_film_mode_env_fwd_cpu);
  m.impl("dpa4c_edge_film_mode_env_bwd", &edge_film_mode_env_bwd_cpu);
  m.impl("dpa4c_aggregate_moments_fwd_impl", &aggregate_moments_fwd_cpu);
  m.impl("dpa4c_aggregate_moments_bwd", &aggregate_moments_bwd_cpu);
}

TORCH_LIBRARY_IMPL(flag_gems_deepmd, CUDA, m) {
  m.impl("dpa4c_radial_swiglu_fwd_impl", &radial_swiglu_fwd_cuda);
  m.impl("dpa4c_radial_swiglu_bwd", &radial_swiglu_bwd_cuda);
  m.impl("dpa4c_edge_film_mode_env_fwd_impl", &edge_film_mode_env_fwd_cuda);
  m.impl("dpa4c_edge_film_mode_env_bwd", &edge_film_mode_env_bwd_cuda);
  m.impl("dpa4c_aggregate_moments_fwd_impl", &aggregate_moments_fwd_cuda);
  m.impl("dpa4c_aggregate_moments_bwd", &aggregate_moments_bwd_cuda);
}

TORCH_LIBRARY_IMPL(flag_gems_deepmd, Meta, m) {
  m.impl("dpa4c_radial_swiglu_fwd_impl", &radial_swiglu_fwd_meta);
  m.impl("dpa4c_radial_swiglu_bwd", &radial_swiglu_bwd_meta);
  m.impl("dpa4c_edge_film_mode_env_fwd_impl", &edge_film_mode_env_fwd_meta);
  m.impl("dpa4c_edge_film_mode_env_bwd", &edge_film_mode_env_bwd_meta);
  m.impl("dpa4c_aggregate_moments_fwd_impl", &aggregate_moments_fwd_meta);
  m.impl("dpa4c_aggregate_moments_bwd", &aggregate_moments_bwd_meta);
}

TORCH_LIBRARY_IMPL(flag_gems_deepmd, Autograd, m) {
  m.impl("dpa4c_radial_swiglu", &radial_swiglu_autograd);
  m.impl("dpa4c_edge_film_mode_env", &edge_film_mode_env_autograd);
  m.impl("dpa4c_aggregate_moments", &aggregate_moments_autograd);
}
