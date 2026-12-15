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

// ================= 4. COUNTING-SORT CSR (EXACT STABLE EDGE SORT) =================

template <typename idx_t>
__global__ void csr_count_kernel(
    const idx_t* __restrict__ keys,
    const bool* __restrict__ mask,
    int32_t* __restrict__ counts,
    int64_t E,
    int64_t n_nodes
) {
  int64_t e = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (e >= E) return;
  int64_t k = mask[e] ? static_cast<int64_t>(keys[e]) : n_nodes;
  if (k < 0) k = 0;
  else if (k > n_nodes) k = n_nodes;
  atomicAdd(&counts[k], 1);
}

__global__ void csr_block_scan_kernel(
    const int32_t* __restrict__ counts,
    int64_t* __restrict__ row_ptr_full,
    int64_t* __restrict__ block_sums,
    int64_t M
) {
  __shared__ int64_t s[2][256];
  int tid = threadIdx.x;
  int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + tid;
  int64_t val = (idx < M) ? static_cast<int64_t>(counts[idx]) : 0;
  s[0][tid] = val;
  __syncthreads();

  int cur = 0;
  for (int offset = 1; offset < 256; offset <<= 1) {
    int nxt = 1 - cur;
    int64_t v = s[cur][tid];
    if (tid >= offset) v += s[cur][tid - offset];
    s[nxt][tid] = v;
    __syncthreads();
    cur = nxt;
  }
  int64_t incl = s[cur][tid];
  if (idx < M) {
    row_ptr_full[idx] = incl - val;  // local exclusive
  }
  if (tid == 255) {
    block_sums[blockIdx.x] = incl;
  }
}

__global__ __launch_bounds__(1024) void csr_scan_block_sums_kernel(
    int64_t* __restrict__ block_sums,
    int nblk
) {
  __shared__ int64_t s[2][1024];
  int tid = threadIdx.x;
  int64_t val = (tid < nblk) ? block_sums[tid] : 0;
  s[0][tid] = val;
  __syncthreads();

  int cur = 0;
  for (int offset = 1; offset < 1024; offset <<= 1) {
    int nxt = 1 - cur;
    int64_t v = s[cur][tid];
    if (tid >= offset) v += s[cur][tid - offset];
    s[nxt][tid] = v;
    __syncthreads();
    cur = nxt;
  }
  if (tid < nblk) {
    block_sums[tid] = s[cur][tid] - val;  // exclusive block offset
  }
}

__global__ void csr_add_offsets_kernel(
    const int32_t* __restrict__ counts,
    const int64_t* __restrict__ block_offsets,
    int64_t* __restrict__ row_ptr_full,
    int32_t* __restrict__ cursor,
    int64_t M
) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  if (idx >= M) return;
  int64_t ex = row_ptr_full[idx] + block_offsets[blockIdx.x];
  row_ptr_full[idx] = ex;
  cursor[idx] = static_cast<int32_t>(ex);
  if (idx == M - 1) {
    row_ptr_full[M] = ex + static_cast<int64_t>(counts[M - 1]);
  }
}

template <typename idx_t>
__global__ void csr_scatter_kernel(
    const idx_t* __restrict__ keys,
    const bool* __restrict__ mask,
    int32_t* __restrict__ cursor,
    idx_t* __restrict__ order,
    int64_t E,
    int64_t n_nodes
) {
  int64_t e = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (e >= E) return;
  int64_t k = mask[e] ? static_cast<int64_t>(keys[e]) : n_nodes;
  if (k < 0) k = 0;
  else if (k > n_nodes) k = n_nodes;
  int pos = atomicAdd(&cursor[k], 1);
  order[pos] = static_cast<idx_t>(e);
}

template <typename idx_t>
__device__ __forceinline__ void shell_sort_range(idx_t* __restrict__ arr, int64_t start, int64_t end) {
  int64_t len = end - start;
  if (len <= 1) return;
  static constexpr int64_t kCiura[8] = {1, 4, 10, 23, 57, 132, 301, 701};
  if (len <= 16) {
    for (int64_t i = start + 1; i < end; ++i) {
      idx_t v = arr[i];
      int64_t j = i - 1;
      while (j >= start && arr[j] > v) {
        arr[j + 1] = arr[j];
        --j;
      }
      arr[j + 1] = v;
    }
    return;
  }
  int64_t gaps[24];
  int ng = 0;
  for (int i = 0; i < 8; ++i) {
    if (kCiura[i] < len) gaps[ng++] = kCiura[i];
  }
  while (ng > 0 && gaps[ng - 1] * 2 < len && ng < 24) {
    int64_t next_gap = (gaps[ng - 1] * 9) / 4;
    if (next_gap >= len) break;
    gaps[ng++] = next_gap;
  }
  for (int g = ng - 1; g >= 0; --g) {
    int64_t gap = gaps[g];
    for (int64_t i = start + gap; i < end; ++i) {
      idx_t v = arr[i];
      int64_t j = i;
      while (j >= start + gap && arr[j - gap] > v) {
        arr[j] = arr[j - gap];
        j -= gap;
      }
      arr[j] = v;
    }
  }
}

template <typename idx_t>
__global__ void csr_stabilize_rows_kernel(
    const int64_t* __restrict__ row_ptr_full,
    idx_t* __restrict__ order,
    int64_t n_nodes
) {
  int64_t v = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (v >= n_nodes) return;  // real nodes only; bin n_nodes handled in parallel below
  int64_t start = row_ptr_full[v];
  int64_t end = row_ptr_full[v + 1];
  int64_t len = end - start;
  if (len <= 1) return;
  if (len <= 128) {
    idx_t buf[128];
    bool sorted = true;
    idx_t prev = order[start];
    buf[0] = prev;
    for (int64_t i = 1; i < len; ++i) {
      idx_t val = order[start + i];
      buf[i] = val;
      if (val < prev) sorted = false;
      prev = val;
    }
    if (sorted) return;
    shell_sort_range(buf, 0, len);
    for (int64_t i = 0; i < len; ++i) {
      order[start + i] = buf[i];
    }
    return;
  }
  shell_sort_range(order, start, end);
}

template <typename idx_t>
__global__ void csr_stabilize_tail_kernel(
    const int64_t* __restrict__ row_ptr_full,
    idx_t* __restrict__ order,
    idx_t* __restrict__ temp,
    int64_t n_nodes,
    int64_t E
) {
  // Single 64-thread block deterministic stable 4-bit radix sort for the tail bin (n_nodes).
  int64_t start = row_ptr_full[n_nodes];
  int64_t end = row_ptr_full[n_nodes + 1];
  int64_t len = end - start;
  int tid = threadIdx.x;  // 0..63
  if (len <= 1) return;
  if (len <= 512) {
    if (tid == 0) shell_sort_range(order, start, end);
    return;
  }

  int npasses = 0;
  uint64_t span = static_cast<uint64_t>(E > 1 ? E - 1 : 1);
  while (span > 0 && npasses < 8) {
    span >>= 4;
    npasses += 1;
  }
  if (npasses < 2) npasses = 2;
  if (npasses & 1) npasses += 1;  // even passes land back in `order`

  __shared__ int32_t s_counts[16 * 64];
  __shared__ int32_t s_bucket_tot[16];

  int64_t s_i = start + (len * tid) / 64;
  int64_t e_i = start + (len * (tid + 1)) / 64;

  idx_t* src = order;
  idx_t* dst = temp;
  for (int pass = 0; pass < npasses; ++pass) {
    int shift = pass * 4;
    int32_t loc[16];
    #pragma unroll
    for (int b = 0; b < 16; ++b) loc[b] = 0;

    for (int64_t p = s_i; p < e_i; ++p) {
      int b = static_cast<int>((static_cast<uint64_t>(src[p]) >> shift) & 0xFULL);
      loc[b] += 1;
    }
    #pragma unroll
    for (int b = 0; b < 16; ++b) {
      s_counts[b * 64 + tid] = loc[b];
    }
    __syncthreads();

    if (tid < 16) {
      int b = tid;
      int32_t sum = 0;
      for (int t = 0; t < 64; ++t) {
        int32_t c = s_counts[b * 64 + t];
        s_counts[b * 64 + t] = sum;
        sum += c;
      }
      s_bucket_tot[b] = sum;
    }
    __syncthreads();

    if (tid == 0) {
      int32_t run = 0;
      for (int b = 0; b < 16; ++b) {
        int32_t tot = s_bucket_tot[b];
        s_bucket_tot[b] = run;
        run += tot;
      }
    }
    __syncthreads();

    int64_t loc_pos[16];
    #pragma unroll
    for (int b = 0; b < 16; ++b) {
      loc_pos[b] = start + s_bucket_tot[b] + s_counts[b * 64 + tid];
    }
    for (int64_t p = s_i; p < e_i; ++p) {
      idx_t val = src[p];
      int b = static_cast<int>((static_cast<uint64_t>(val) >> shift) & 0xFULL);
      dst[loc_pos[b]++] = val;
    }
    __syncthreads();
    idx_t* tmp_ptr = src;
    src = dst;
    dst = tmp_ptr;
  }
}

std::tuple<at::Tensor, at::Tensor> counting_sort_csr_cuda(
    const at::Tensor& keys,
    const at::Tensor& mask,
    int64_t n_nodes
) {
  TORCH_CHECK(keys.is_cuda() && mask.is_cuda(), "dpa4c_counting_sort_csr inputs must be CUDA tensors");
  TORCH_CHECK(keys.dim() == 1 && mask.dim() == 1 && keys.numel() == mask.numel(),
              "dpa4c_counting_sort_csr expects matching 1D keys and mask");
  TORCH_CHECK(n_nodes >= 0 && n_nodes < 262144, "Unsupported n_nodes=", n_nodes);
  auto kc = keys.contiguous();
  auto mc = mask.to(at::kBool).contiguous();
  int64_t E = kc.numel();

  auto order = at::empty({E}, kc.options());
  if (E == 0) {
    auto row_ptr = at::zeros({n_nodes + 1}, kc.options().dtype(at::kLong));
    return {order, row_ptr};
  }

  hipStream_t stream = c10::hip::getCurrentHIPStream().stream();
  int64_t M = n_nodes + 1;
  auto counts = at::empty({M}, kc.options().dtype(at::kInt));
  TORCH_CHECK(hipMemsetAsync(counts.data_ptr<int32_t>(), 0, M * sizeof(int32_t), stream) == hipSuccess,
              "hipMemsetAsync counts failed");

  int nblk_e = static_cast<int>((E + 255) / 256);
  int nblk_m = static_cast<int>((M + 255) / 256);
  auto row_ptr_full = at::empty({M + 1}, kc.options().dtype(at::kLong));
  auto block_sums = at::empty({nblk_m}, kc.options().dtype(at::kLong));
  auto cursor = at::empty({M}, kc.options().dtype(at::kInt));
  auto temp = at::empty({E}, kc.options());

  AT_DISPATCH_INTEGRAL_TYPES(kc.scalar_type(), "counting_sort_csr_cuda", [&] {
    hipLaunchKernelGGL(
        csr_count_kernel<scalar_t>, dim3(nblk_e), dim3(256), 0, stream,
        kc.data_ptr<scalar_t>(), mc.data_ptr<bool>(), counts.data_ptr<int32_t>(), E, n_nodes);
    TORCH_CHECK(hipGetLastError() == hipSuccess, "csr_count_kernel failed");

    hipLaunchKernelGGL(
        csr_block_scan_kernel, dim3(nblk_m), dim3(256), 0, stream,
        counts.data_ptr<int32_t>(), row_ptr_full.data_ptr<int64_t>(), block_sums.data_ptr<int64_t>(), M);
    hipLaunchKernelGGL(
        csr_scan_block_sums_kernel, dim3(1), dim3(1024), 0, stream,
        block_sums.data_ptr<int64_t>(), nblk_m);
    hipLaunchKernelGGL(
        csr_add_offsets_kernel, dim3(nblk_m), dim3(256), 0, stream,
        counts.data_ptr<int32_t>(), block_sums.data_ptr<int64_t>(),
        row_ptr_full.data_ptr<int64_t>(), cursor.data_ptr<int32_t>(), M);
    TORCH_CHECK(hipGetLastError() == hipSuccess, "csr scan kernels failed");

    hipLaunchKernelGGL(
        csr_scatter_kernel<scalar_t>, dim3(nblk_e), dim3(256), 0, stream,
        kc.data_ptr<scalar_t>(), mc.data_ptr<bool>(), cursor.data_ptr<int32_t>(),
        order.data_ptr<scalar_t>(), E, n_nodes);
    TORCH_CHECK(hipGetLastError() == hipSuccess, "csr_scatter_kernel failed");

    if (n_nodes > 0) {
      int nblk_v = static_cast<int>((n_nodes + 255) / 256);
      hipLaunchKernelGGL(
          csr_stabilize_rows_kernel<scalar_t>, dim3(nblk_v), dim3(256), 0, stream,
          row_ptr_full.data_ptr<int64_t>(), order.data_ptr<scalar_t>(), n_nodes);
    }
    hipLaunchKernelGGL(
        csr_stabilize_tail_kernel<scalar_t>, dim3(1), dim3(64), 0, stream,
        row_ptr_full.data_ptr<int64_t>(), order.data_ptr<scalar_t>(), temp.data_ptr<scalar_t>(), n_nodes, E);
    TORCH_CHECK(hipGetLastError() == hipSuccess, "csr_stabilize kernels failed");
  });

  return {order, row_ptr_full.narrow(0, 0, n_nodes + 1)};
}

std::tuple<at::Tensor, at::Tensor> counting_sort_csr_cpu(
    const at::Tensor& keys,
    const at::Tensor& mask,
    int64_t n_nodes
) {
  auto pad = at::scalar_tensor(n_nodes, keys.options());
  auto eff = at::where(mask, keys, pad);
  auto order = std::get<1>(at::sort(eff, /*stable=*/true, /*dim=*/0, /*descending=*/false)).to(keys.scalar_type());
  auto ordered = eff.index_select(0, order);
  auto bounds = at::arange(n_nodes + 1, keys.options());
  auto row_ptr = at::searchsorted(ordered, bounds, /*out_int32=*/false, /*right=*/false).to(at::kLong);
  return {order, row_ptr};
}

std::tuple<at::Tensor, at::Tensor> counting_sort_csr_meta(
    const at::Tensor& keys,
    const at::Tensor& mask,
    c10::SymInt n_nodes
) {
  return {
      at::empty_like(keys),
      at::empty_symint({n_nodes + 1}, keys.options().dtype(at::kLong)),
  };
}

// ================= 5. FUSED REAL CARTESIAN ANGULAR BASIS (FWD + BWD) =================

__global__ void angular_basis_fwd_kernel(
    const float* __restrict__ dir_ptr,  // [E, 3]
    float* __restrict__ out_ptr,        // [E, K]
    int64_t E,
    int lmax
) {
  int64_t e = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (e >= E) return;

  const float* d = dir_ptr + e * 3;
  int K = (lmax + 1) * (lmax + 1);
  float* o = out_ptr + e * K;

  float x = d[0], y = d[1], z = d[2];
  float r2 = x * x + y * y + z * z;
  o[0] = 1.0f;
  if (lmax >= 1) {
    o[1] = x;
    o[2] = y;
    o[3] = z;
  }
  if (lmax >= 2) {
    constexpr float c3 = 1.7320508075688772935f;   // sqrt(3)
    o[4] = c3 * x * y;
    o[5] = c3 * y * z;
    o[6] = 0.5f * (3.0f * z * z - r2);
    o[7] = c3 * x * z;
    o[8] = 0.5f * c3 * (x * x - y * y);
  }
  if (lmax >= 3) {
    constexpr float c58 = 0.7905694150420948330f;  // sqrt(5/8)
    constexpr float c15 = 3.8729833462074168852f;  // sqrt(15)
    constexpr float c38 = 0.6123724356957945245f;  // sqrt(3/8)
    float xx = x * x, yy = y * y, zz = z * z;
    o[9] = c58 * y * (3.0f * xx - yy);
    o[10] = c15 * x * y * z;
    o[11] = c38 * y * (5.0f * zz - r2);
    o[12] = 0.5f * z * (5.0f * zz - 3.0f * r2);
    o[13] = c38 * x * (5.0f * zz - r2);
    o[14] = 0.5f * c15 * z * (xx - yy);
    o[15] = c58 * x * (xx - 3.0f * yy);
  }
  if (lmax >= 4) {
    constexpr float c35 = 5.9160797830996160426f;  // sqrt(35)
    constexpr float c70 = 8.3666002653407554798f;  // sqrt(70)
    constexpr float c5 = 2.2360679774997896964f;   // sqrt(5)
    constexpr float c10 = 3.1622776601683793320f;  // sqrt(10)
    float xx = x * x, yy = y * y, zz = z * z;
    float u = xx - yy;
    o[16] = 0.5f * c35 * x * y * u;
    o[17] = 0.25f * c70 * y * z * (3.0f * xx - yy);
    o[18] = 0.5f * c5 * x * y * (7.0f * zz - r2);
    o[19] = 0.25f * c10 * y * z * (7.0f * zz - 3.0f * r2);
    o[20] = 0.125f * (35.0f * zz * zz - 30.0f * zz * r2 + 3.0f * r2 * r2);
    o[21] = 0.25f * c10 * x * z * (7.0f * zz - 3.0f * r2);
    o[22] = 0.25f * c5 * u * (7.0f * zz - r2);
    o[23] = 0.25f * c70 * x * z * (xx - 3.0f * yy);
    o[24] = 0.125f * c35 * (xx * xx - 6.0f * xx * yy + yy * yy);
  }
}

__global__ void angular_basis_bwd_kernel(
    const float* __restrict__ grad_out,  // [E, K]
    const float* __restrict__ dir_ptr,   // [E, 3]
    float* __restrict__ grad_dir,        // [E, 3]
    int64_t E,
    int lmax
) {
  int64_t e = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (e >= E) return;

  const float* d = dir_ptr + e * 3;
  int K = (lmax + 1) * (lmax + 1);
  const float* g = grad_out + e * K;

  float x = d[0], y = d[1], z = d[2];
  float gx = 0.0f, gy = 0.0f, gz = 0.0f;

  if (lmax >= 1) {
    gx += g[1];
    gy += g[2];
    gz += g[3];
  }
  if (lmax >= 2) {
    constexpr float c3 = 1.7320508075688772935f;
    float g4 = g[4], g5 = g[5], g6 = g[6], g7 = g[7], g8 = g[8];
    gx += g4 * (c3 * y) - g6 * x + g7 * (c3 * z) + g8 * (c3 * x);
    gy += g4 * (c3 * x) + g5 * (c3 * z) - g6 * y - g8 * (c3 * y);
    gz += g5 * (c3 * y) + g6 * (2.0f * z) + g7 * (c3 * x);
  }
  if (lmax >= 3) {
    constexpr float c58 = 0.7905694150420948330f;
    constexpr float c15 = 3.8729833462074168852f;
    constexpr float c38 = 0.6123724356957945245f;
    float xx = x * x, yy = y * y, zz = z * z;
    float g9 = g[9], g10 = g[10], g11 = g[11], g12 = g[12], g13 = g[13], g14 = g[14], g15 = g[15];
    gx += g9 * (6.0f * c58 * x * y)
        + g10 * (c15 * y * z)
        - g11 * (2.0f * c38 * x * y)
        - g12 * (3.0f * x * z)
        + g13 * (c38 * (4.0f * zz - 3.0f * xx - yy))
        + g14 * (c15 * x * z)
        + g15 * (3.0f * c58 * (xx - yy));
    gy += g9 * (3.0f * c58 * (xx - yy))
        + g10 * (c15 * x * z)
        + g11 * (c38 * (4.0f * zz - xx - 3.0f * yy))
        - g12 * (3.0f * y * z)
        - g13 * (2.0f * c38 * x * y)
        - g14 * (c15 * y * z)
        - g15 * (6.0f * c58 * x * y);
    gz += g10 * (c15 * x * y)
        + g11 * (8.0f * c38 * y * z)
        + g12 * (3.0f * zz - 1.5f * (xx + yy))
        + g13 * (8.0f * c38 * x * z)
        + g14 * (0.5f * c15 * (xx - yy));
  }
  if (lmax >= 4) {
    constexpr float c35 = 5.9160797830996160426f;
    constexpr float c70 = 8.3666002653407554798f;
    constexpr float c5 = 2.2360679774997896964f;
    constexpr float c10 = 3.1622776601683793320f;
    float xx = x * x, yy = y * y, zz = z * z;
    float r2 = xx + yy + zz;
    float g16 = g[16], g17 = g[17], g18 = g[18], g19 = g[19], g20 = g[20];
    float g21 = g[21], g22 = g[22], g23 = g[23], g24 = g[24];
    gx += g16 * (0.5f * c35 * y * (3.0f * xx - yy))
        + g17 * (1.5f * c70 * x * y * z)
        + g18 * (0.5f * c5 * y * (6.0f * zz - 3.0f * xx - yy))
        - g19 * (1.5f * c10 * x * y * z)
        + g20 * (1.5f * x * (r2 - 5.0f * zz))
        + g21 * (0.25f * c10 * z * (4.0f * zz - 9.0f * xx - 3.0f * yy))
        + g22 * (c5 * x * (3.0f * zz - xx))
        + g23 * (0.75f * c70 * z * (xx - yy))
        + g24 * (0.5f * c35 * x * (xx - 3.0f * yy));
    gy += g16 * (0.5f * c35 * x * (xx - 3.0f * yy))
        + g17 * (0.75f * c70 * z * (xx - yy))
        + g18 * (0.5f * c5 * x * (6.0f * zz - xx - 3.0f * yy))
        + g19 * (0.25f * c10 * z * (4.0f * zz - 3.0f * xx - 9.0f * yy))
        + g20 * (1.5f * y * (r2 - 5.0f * zz))
        - g21 * (1.5f * c10 * x * y * z)
        + g22 * (c5 * y * (yy - 3.0f * zz))
        - g23 * (1.5f * c70 * x * y * z)
        + g24 * (0.5f * c35 * y * (yy - 3.0f * xx));
    gz += g17 * (0.25f * c70 * y * (3.0f * xx - yy))
        + g18 * (6.0f * c5 * x * y * z)
        + g19 * (0.75f * c10 * y * (4.0f * zz - xx - yy))
        + g20 * (10.0f * zz * z - 6.0f * z * r2)
        + g21 * (0.75f * c10 * x * (4.0f * zz - xx - yy))
        + g22 * (3.0f * c5 * z * (xx - yy))
        + g23 * (0.25f * c70 * x * (xx - 3.0f * yy));
  }

  float* gd = grad_dir + e * 3;
  gd[0] = gx;
  gd[1] = gy;
  gd[2] = gz;
}

at::Tensor angular_basis_fwd_cuda(const at::Tensor& direction, int64_t lmax) {
  TORCH_CHECK(direction.is_cuda() && direction.scalar_type() == at::kFloat,
              "dpa4c_angular_basis expects CUDA float32 direction");
  TORCH_CHECK(direction.dim() == 2 && direction.size(1) == 3, "direction must be [E, 3]");
  TORCH_CHECK(lmax >= 0 && lmax <= 4, "lmax must be in [0, 4], got ", lmax);
  auto dc = direction.contiguous();
  int64_t E = dc.size(0);
  int64_t K = (lmax + 1) * (lmax + 1);
  auto out = at::empty({E, K}, dc.options());
  if (E == 0) return out;
  hipStream_t stream = c10::hip::getCurrentHIPStream().stream();
  dim3 grid(static_cast<unsigned int>((E + 255) / 256));
  hipLaunchKernelGGL(angular_basis_fwd_kernel, grid, dim3(256), 0, stream,
                     dc.data_ptr<float>(), out.data_ptr<float>(), E, static_cast<int>(lmax));
  TORCH_CHECK(hipGetLastError() == hipSuccess, "angular_basis_fwd_kernel failed");
  return out;
}

at::Tensor angular_basis_bwd_cuda(const at::Tensor& grad_out, const at::Tensor& direction, int64_t lmax) {
  auto gc = grad_out.contiguous();
  auto dc = direction.contiguous();
  int64_t E = dc.size(0);
  auto grad_dir = at::empty({E, 3}, dc.options());
  if (E == 0) return grad_dir;
  hipStream_t stream = c10::hip::getCurrentHIPStream().stream();
  dim3 grid(static_cast<unsigned int>((E + 255) / 256));
  hipLaunchKernelGGL(angular_basis_bwd_kernel, grid, dim3(256), 0, stream,
                     gc.data_ptr<float>(), dc.data_ptr<float>(), grad_dir.data_ptr<float>(),
                     E, static_cast<int>(lmax));
  TORCH_CHECK(hipGetLastError() == hipSuccess, "angular_basis_bwd_kernel failed");
  return grad_dir;
}

at::Tensor angular_basis_cpu_eval(const at::Tensor& direction, int64_t lmax) {
  auto x = direction.select(1, 0), y = direction.select(1, 1), z = direction.select(1, 2);
  auto r2 = x * x + y * y + z * z;
  std::vector<at::Tensor> blocks = {at::ones_like(x).unsqueeze(-1)};
  if (lmax >= 1) blocks.push_back(at::stack({x, y, z}, -1));
  if (lmax >= 2) {
    double c3 = std::sqrt(3.0);
    blocks.push_back(at::stack({
        c3 * x * y, c3 * y * z, 0.5 * (3.0 * z * z - r2), c3 * x * z, 0.5 * c3 * (x * x - y * y)
    }, -1));
  }
  if (lmax >= 3) {
    double c58 = std::sqrt(5.0 / 8.0), c15 = std::sqrt(15.0), c38 = std::sqrt(3.0 / 8.0);
    blocks.push_back(at::stack({
        c58 * y * (3.0 * x * x - y * y), c15 * x * y * z, c38 * y * (5.0 * z * z - r2),
        0.5 * z * (5.0 * z * z - 3.0 * r2), c38 * x * (5.0 * z * z - r2),
        0.5 * c15 * z * (x * x - y * y), c58 * x * (x * x - 3.0f * y * y)
    }, -1));
  }
  if (lmax >= 4) {
    double c35 = std::sqrt(35.0), c70 = std::sqrt(70.0), c5 = std::sqrt(5.0), c10 = std::sqrt(10.0);
    auto zz = z * z, u = x * x - y * y;
    blocks.push_back(at::stack({
        0.5 * c35 * x * y * u, 0.25 * c70 * y * z * (3.0 * x * x - y * y),
        0.5 * c5 * x * y * (7.0 * zz - r2), 0.25 * c10 * y * z * (7.0 * zz - 3.0 * r2),
        0.125 * (35.0 * zz * zz - 30.0 * zz * r2 + 3.0 * r2 * r2),
        0.25 * c10 * x * z * (7.0 * zz - 3.0 * r2), 0.25 * c5 * u * (7.0 * zz - r2),
        0.25 * c70 * x * z * (x * x - 3.0 * y * y),
        0.125 * c35 * (x * x * x * x - 6.0 * x * x * y * y + y * y * y * y)
    }, -1));
  }
  return at::cat(blocks, -1);
}

at::Tensor angular_basis_fwd_cpu(const at::Tensor& direction, int64_t lmax) {
  return angular_basis_cpu_eval(direction, lmax);
}

at::Tensor angular_basis_bwd_cpu(const at::Tensor& grad_out, const at::Tensor& direction, int64_t lmax) {
  auto d = direction.detach().requires_grad_(true);
  auto out = angular_basis_cpu_eval(d, lmax);
  out.backward(grad_out);
  return d.grad();
}

at::Tensor angular_basis_fwd_meta(const at::Tensor& direction, int64_t lmax) {
  return at::empty_symint({direction.sym_size(0), c10::SymInt((lmax + 1) * (lmax + 1))}, direction.options());
}

at::Tensor angular_basis_bwd_meta(const at::Tensor& grad_out, const at::Tensor& direction, int64_t lmax) {
  return at::empty_symint({direction.sym_size(0), c10::SymInt(3)}, direction.options());
}

class AngularBasisFunction : public torch::autograd::Function<AngularBasisFunction> {
 public:
  static at::Tensor forward(torch::autograd::AutogradContext* ctx, const at::Tensor& direction, int64_t lmax) {
    ctx->saved_data["lmax"] = lmax;
    ctx->save_for_backward({direction});
    static auto op = c10::Dispatcher::singleton()
        .findSchemaOrThrow("flag_gems_deepmd::dpa4c_angular_basis_fwd_impl", "")
        .typed<at::Tensor(const at::Tensor&, int64_t)>();
    return op.call(direction, lmax);
  }
  static torch::autograd::variable_list backward(torch::autograd::AutogradContext* ctx, torch::autograd::variable_list grad_outputs) {
    auto s = ctx->get_saved_variables();
    int64_t lmax = ctx->saved_data["lmax"].toInt();
    static auto op = c10::Dispatcher::singleton()
        .findSchemaOrThrow("flag_gems_deepmd::dpa4c_angular_basis_bwd", "")
        .typed<at::Tensor(const at::Tensor&, const at::Tensor&, int64_t)>();
    return {op.call(grad_outputs[0], s[0], lmax), at::Tensor()};
  }
};

at::Tensor angular_basis_autograd(const at::Tensor& direction, int64_t lmax) {
  return AngularBasisFunction::apply(direction, lmax);
}

// ================= 6. FUSED C3 CUTOFF ENVELOPE (FWD + BWD) =================

__global__ void cutoff_envelope_fwd_kernel(
    const float* __restrict__ d_ptr,
    float* __restrict__ out_ptr,
    int64_t N,
    float rcut,
    float inv_rcut
) {
  int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= N) return;
  float raw = (rcut - d_ptr[i]) * inv_rcut;
  float u = fminf(fmaxf(raw, 0.0f), 1.0f);
  float x = 1.0f - u;
  float u2 = u * u;
  float series = 1.0f + x * (4.0f + x * (10.0f + x * (20.0f + x * 35.0f)));
  out_ptr[i] = (u2 * u2) * series;
}

__global__ void cutoff_envelope_bwd_kernel(
    const float* __restrict__ g_ptr,
    const float* __restrict__ d_ptr,
    float* __restrict__ gd_ptr,
    int64_t N,
    float rcut,
    float inv_rcut
) {
  int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= N) return;
  float u = (rcut - d_ptr[i]) * inv_rcut;
  if (u > 0.0f && u < 1.0f) {
    float x = 1.0f - u;
    float x2 = x * x;
    float deriv = -280.0f * inv_rcut * (u * u * u) * (x2 * x2);
    gd_ptr[i] = g_ptr[i] * deriv;
  } else {
    gd_ptr[i] = 0.0f;
  }
}

at::Tensor cutoff_envelope_fwd_cuda(const at::Tensor& distance, double rcut) {
  TORCH_CHECK(distance.is_cuda() && distance.scalar_type() == at::kFloat,
              "dpa4c_cutoff_envelope expects CUDA float32 tensor");
  auto dc = distance.contiguous();
  int64_t N = dc.numel();
  auto out = at::empty_like(dc);
  if (N == 0) return out;
  float rf = static_cast<float>(rcut);
  float inv_rf = 1.0f / rf;
  hipStream_t stream = c10::hip::getCurrentHIPStream().stream();
  dim3 grid(static_cast<unsigned int>((N + 255) / 256));
  hipLaunchKernelGGL(cutoff_envelope_fwd_kernel, grid, dim3(256), 0, stream,
                     dc.data_ptr<float>(), out.data_ptr<float>(), N, rf, inv_rf);
  TORCH_CHECK(hipGetLastError() == hipSuccess, "cutoff_envelope_fwd_kernel failed");
  return out;
}

at::Tensor cutoff_envelope_bwd_cuda(const at::Tensor& grad_out, const at::Tensor& distance, double rcut) {
  auto gc = grad_out.contiguous();
  auto dc = distance.contiguous();
  int64_t N = dc.numel();
  auto gd = at::empty_like(dc);
  if (N == 0) return gd;
  float rf = static_cast<float>(rcut);
  float inv_rf = 1.0f / rf;
  hipStream_t stream = c10::hip::getCurrentHIPStream().stream();
  dim3 grid(static_cast<unsigned int>((N + 255) / 256));
  hipLaunchKernelGGL(cutoff_envelope_bwd_kernel, grid, dim3(256), 0, stream,
                     gc.data_ptr<float>(), dc.data_ptr<float>(), gd.data_ptr<float>(), N, rf, inv_rf);
  TORCH_CHECK(hipGetLastError() == hipSuccess, "cutoff_envelope_bwd_kernel failed");
  return gd;
}

at::Tensor cutoff_envelope_fwd_cpu(const at::Tensor& distance, double rcut) {
  auto u = at::clamp((rcut - distance) / rcut, 0.0, 1.0);
  auto x = 1.0 - u;
  auto series = 1.0 + x * (4.0 + x * (10.0 + x * (20.0 + x * 35.0)));
  return u.pow(4) * series;
}

at::Tensor cutoff_envelope_bwd_cpu(const at::Tensor& grad_out, const at::Tensor& distance, double rcut) {
  auto u = (rcut - distance) / rcut;
  auto mask = (u > 0.0) & (u < 1.0);
  auto x = 1.0 - u;
  auto deriv = (-280.0 / rcut) * u.pow(3) * x.pow(4);
  return at::where(mask, grad_out * deriv, at::zeros_like(distance));
}

at::Tensor cutoff_envelope_fwd_meta(const at::Tensor& distance, double rcut) {
  return at::empty_like(distance);
}

at::Tensor cutoff_envelope_bwd_meta(const at::Tensor& grad_out, const at::Tensor& distance, double rcut) {
  return at::empty_like(distance);
}

class CutoffEnvelopeFunction : public torch::autograd::Function<CutoffEnvelopeFunction> {
 public:
  static at::Tensor forward(torch::autograd::AutogradContext* ctx, const at::Tensor& distance, double rcut) {
    ctx->saved_data["rcut"] = rcut;
    ctx->save_for_backward({distance});
    static auto op = c10::Dispatcher::singleton()
        .findSchemaOrThrow("flag_gems_deepmd::dpa4c_cutoff_envelope_fwd_impl", "")
        .typed<at::Tensor(const at::Tensor&, double)>();
    return op.call(distance, rcut);
  }
  static torch::autograd::variable_list backward(torch::autograd::AutogradContext* ctx, torch::autograd::variable_list grad_outputs) {
    auto s = ctx->get_saved_variables();
    double rcut = ctx->saved_data["rcut"].toDouble();
    static auto op = c10::Dispatcher::singleton()
        .findSchemaOrThrow("flag_gems_deepmd::dpa4c_cutoff_envelope_bwd", "")
        .typed<at::Tensor(const at::Tensor&, const at::Tensor&, double)>();
    return {op.call(grad_outputs[0], s[0], rcut), at::Tensor()};
  }
};

at::Tensor cutoff_envelope_autograd(const at::Tensor& distance, double rcut) {
  return CutoffEnvelopeFunction::apply(distance, rcut);
}

// ================= 7. PACKED L2 TO STF MATRICES (FWD + BWD) =================

__global__ void packed_l2_to_stf_fwd_kernel(
    const float* __restrict__ in_ptr,   // [M, 5]
    float* __restrict__ out_ptr,        // [M, 9]
    int64_t M
) {
  int64_t m = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (m >= M) return;
  constexpr float c2 = 0.7071067811865475244f;  // 1/sqrt(2)
  constexpr float c6 = 0.4082482904638630164f;  // 1/sqrt(6)
  const float* p = in_ptr + m * 5;
  float q0 = p[0], q1 = p[1], q2 = p[2], q3 = p[3], q4 = p[4];
  float qxy = q0 * c2;
  float qyz = q1 * c2;
  float qxz = q3 * c2;
  float qxx = -q2 * c6 + q4 * c2;
  float qyy = -q2 * c6 - q4 * c2;
  float qzz = 2.0f * q2 * c6;
  float* o = out_ptr + m * 9;
  o[0] = qxx; o[1] = qxy; o[2] = qxz;
  o[3] = qxy; o[4] = qyy; o[5] = qyz;
  o[6] = qxz; o[7] = qyz; o[8] = qzz;
}

__global__ void packed_l2_to_stf_bwd_kernel(
    const float* __restrict__ go_ptr,   // [M, 9]
    float* __restrict__ gi_ptr,         // [M, 5]
    int64_t M
) {
  int64_t m = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (m >= M) return;
  constexpr float c2 = 0.7071067811865475244f;
  constexpr float c6 = 0.4082482904638630164f;
  const float* g = go_ptr + m * 9;
  float* gi = gi_ptr + m * 5;
  gi[0] = (g[1] + g[3]) * c2;
  gi[1] = (g[5] + g[7]) * c2;
  gi[2] = (-g[0] - g[4] + 2.0f * g[8]) * c6;
  gi[3] = (g[2] + g[6]) * c2;
  gi[4] = (g[0] - g[4]) * c2;
}

at::Tensor packed_l2_to_stf_fwd_cuda(const at::Tensor& packed) {
  TORCH_CHECK(packed.is_cuda() && packed.scalar_type() == at::kFloat,
              "dpa4c_packed_l2_to_stf expects CUDA float32 input");
  TORCH_CHECK(packed.dim() >= 1 && packed.size(-1) == 5, "packed last dim must be 5");
  auto pc = packed.contiguous();
  int64_t M = pc.numel() / 5;
  std::vector<int64_t> out_shape(pc.sizes().begin(), pc.sizes().end() - 1);
  out_shape.push_back(3);
  out_shape.push_back(3);
  auto out = at::empty(out_shape, pc.options());
  if (M == 0) return out;
  hipStream_t stream = c10::hip::getCurrentHIPStream().stream();
  dim3 grid(static_cast<unsigned int>((M + 255) / 256));
  hipLaunchKernelGGL(packed_l2_to_stf_fwd_kernel, grid, dim3(256), 0, stream,
                     pc.data_ptr<float>(), out.data_ptr<float>(), M);
  TORCH_CHECK(hipGetLastError() == hipSuccess, "packed_l2_to_stf_fwd_kernel failed");
  return out;
}

at::Tensor packed_l2_to_stf_bwd_cuda(const at::Tensor& grad_out) {
  auto gc = grad_out.contiguous();
  int64_t M = gc.numel() / 9;
  std::vector<int64_t> in_shape(gc.sizes().begin(), gc.sizes().end() - 2);
  in_shape.push_back(5);
  auto gi = at::empty(in_shape, gc.options());
  if (M == 0) return gi;
  hipStream_t stream = c10::hip::getCurrentHIPStream().stream();
  dim3 grid(static_cast<unsigned int>((M + 255) / 256));
  hipLaunchKernelGGL(packed_l2_to_stf_bwd_kernel, grid, dim3(256), 0, stream,
                     gc.data_ptr<float>(), gi.data_ptr<float>(), M);
  TORCH_CHECK(hipGetLastError() == hipSuccess, "packed_l2_to_stf_bwd_kernel failed");
  return gi;
}

at::Tensor packed_l2_to_stf_fwd_cpu(const at::Tensor& packed) {
  double c2 = 1.0 / std::sqrt(2.0), c6 = 1.0 / std::sqrt(6.0);
  auto q0 = packed.select(-1, 0), q1 = packed.select(-1, 1), q2 = packed.select(-1, 2);
  auto q3 = packed.select(-1, 3), q4 = packed.select(-1, 4);
  auto qxy = q0 * c2, qyz = q1 * c2, qxz = q3 * c2;
  auto qxx = -q2 * c6 + q4 * c2;
  auto qyy = -q2 * c6 - q4 * c2;
  auto qzz = 2.0 * q2 * c6;
  return at::stack({
      at::stack({qxx, qxy, qxz}, -1),
      at::stack({qxy, qyy, qyz}, -1),
      at::stack({qxz, qyz, qzz}, -1)
  }, -2);
}

at::Tensor packed_l2_to_stf_bwd_cpu(const at::Tensor& grad_out) {
  double c2 = 1.0 / std::sqrt(2.0), c6 = 1.0 / std::sqrt(6.0);
  auto g00 = grad_out.select(-2, 0).select(-1, 0);
  auto g01 = grad_out.select(-2, 0).select(-1, 1);
  auto g02 = grad_out.select(-2, 0).select(-1, 2);
  auto g10 = grad_out.select(-2, 1).select(-1, 0);
  auto g11 = grad_out.select(-2, 1).select(-1, 1);
  auto g12 = grad_out.select(-2, 1).select(-1, 2);
  auto g20 = grad_out.select(-2, 2).select(-1, 0);
  auto g21 = grad_out.select(-2, 2).select(-1, 1);
  auto g22 = grad_out.select(-2, 2).select(-1, 2);
  return at::stack({
      (g01 + g10) * c2,
      (g12 + g21) * c2,
      (-g00 - g11 + 2.0 * g22) * c6,
      (g02 + g20) * c2,
      (g00 - g11) * c2
  }, -1);
}

at::Tensor packed_l2_to_stf_fwd_meta(const at::Tensor& packed) {
  auto s = packed.sym_sizes();
  c10::SymDimVector out_shape(s.begin(), s.end() - 1);
  out_shape.push_back(c10::SymInt(3));
  out_shape.push_back(c10::SymInt(3));
  return at::empty_symint(out_shape, packed.options());
}

at::Tensor packed_l2_to_stf_bwd_meta(const at::Tensor& grad_out) {
  auto s = grad_out.sym_sizes();
  c10::SymDimVector in_shape(s.begin(), s.end() - 2);
  in_shape.push_back(c10::SymInt(5));
  return at::empty_symint(in_shape, grad_out.options());
}

class PackedL2ToStfFunction : public torch::autograd::Function<PackedL2ToStfFunction> {
 public:
  static at::Tensor forward(torch::autograd::AutogradContext* ctx, const at::Tensor& packed) {
    static auto op = c10::Dispatcher::singleton()
        .findSchemaOrThrow("flag_gems_deepmd::dpa4c_packed_l2_to_stf_fwd_impl", "")
        .typed<at::Tensor(const at::Tensor&)>();
    return op.call(packed);
  }
  static torch::autograd::variable_list backward(torch::autograd::AutogradContext* ctx, torch::autograd::variable_list grad_outputs) {
    static auto op = c10::Dispatcher::singleton()
        .findSchemaOrThrow("flag_gems_deepmd::dpa4c_packed_l2_to_stf_bwd", "")
        .typed<at::Tensor(const at::Tensor&)>();
    return {op.call(grad_outputs[0])};
  }
};

at::Tensor packed_l2_to_stf_autograd(const at::Tensor& packed) {
  return PackedL2ToStfFunction::apply(packed);
}

// ================= 8. FUSED EDGE-VECTOR & PADDED GRAPH BUILDER =================

template <typename scalar_t>
__global__ __launch_bounds__(256) void build_edge_graph_kernel(
    const int64_t* __restrict__ i_idx,
    const int64_t* __restrict__ j_idx,
    const int64_t* __restrict__ shifts,
    const int64_t* __restrict__ nf_id,
    const scalar_t* __restrict__ coord,
    const scalar_t* __restrict__ box,
    const int64_t* __restrict__ frame_offsets,
    int64_t* __restrict__ edge_index,
    scalar_t* __restrict__ edge_vec,
    bool* __restrict__ edge_mask,
    int64_t e_real,
    int64_t e_cap
) {
  int64_t e = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (e >= e_cap) return;

  if (e >= e_real) {
    edge_index[e] = 0;
    edge_index[e_cap + e] = 0;
    int64_t base3 = e * 3;
    edge_vec[base3] = static_cast<scalar_t>(0);
    edge_vec[base3 + 1] = static_cast<scalar_t>(0);
    edge_vec[base3 + 2] = static_cast<scalar_t>(0);
    edge_mask[e] = false;
    return;
  }

  int64_t f = nf_id ? nf_id[e] : 0;
  int64_t off = frame_offsets ? frame_offsets[f] : 0;
  int64_t ii = i_idx[e] + off;
  int64_t jj = j_idx[e] + off;

  edge_index[e] = jj;
  edge_index[e_cap + e] = ii;

  const scalar_t* ri = coord + ii * 3;
  const scalar_t* rj = coord + jj * 3;
  scalar_t vx = rj[0] - ri[0];
  scalar_t vy = rj[1] - ri[1];
  scalar_t vz = rj[2] - ri[2];

  if (box != nullptr) {
    const int64_t* se = shifts + e * 3;
    scalar_t s0 = static_cast<scalar_t>(se[0]);
    scalar_t s1 = static_cast<scalar_t>(se[1]);
    scalar_t s2 = static_cast<scalar_t>(se[2]);
    const scalar_t* bf = box + f * 9;
    vx += s0 * bf[0] + s1 * bf[3] + s2 * bf[6];
    vy += s0 * bf[1] + s1 * bf[4] + s2 * bf[7];
    vz += s0 * bf[2] + s1 * bf[5] + s2 * bf[8];
  }

  int64_t base3 = e * 3;
  edge_vec[base3] = vx;
  edge_vec[base3 + 1] = vy;
  edge_vec[base3 + 2] = vz;
  edge_mask[e] = true;
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> build_edge_graph_cuda(
    const at::Tensor& i_idx,
    const at::Tensor& j_idx,
    const at::Tensor& shifts,
    const at::Tensor& nf_id,
    const at::Tensor& coord,
    const c10::optional<at::Tensor>& box_opt,
    const at::Tensor& frame_offsets,
    int64_t edge_capacity
) {
  TORCH_CHECK(i_idx.is_cuda() && j_idx.is_cuda() && shifts.is_cuda() && coord.is_cuda(),
              "dpa4c_build_edge_graph inputs must be CUDA tensors");
  TORCH_CHECK(coord.dim() == 2 && coord.size(1) == 3, "coord must be [N, 3]");
  int64_t e_real = i_idx.numel();
  TORCH_CHECK(j_idx.numel() == e_real, "i_idx and j_idx length mismatch");
  TORCH_CHECK(shifts.dim() == 2 && shifts.size(0) == e_real && shifts.size(1) == 3,
              "shifts must be [E, 3]");
  TORCH_CHECK(edge_capacity >= e_real, "edge overflow: ", e_real, " > ", edge_capacity);

  auto ic = i_idx.to(at::kLong).contiguous();
  auto jc = j_idx.to(at::kLong).contiguous();
  auto sc = shifts.to(at::kLong).contiguous();
  auto cc = coord.contiguous();

  at::Tensor nfc;
  const int64_t* nfc_ptr = nullptr;
  if (nf_id.numel() > 0) {
    TORCH_CHECK(nf_id.numel() == e_real, "nf_id length mismatch");
    nfc = nf_id.to(at::kLong).contiguous();
    nfc_ptr = nfc.data_ptr<int64_t>();
  }

  at::Tensor offc;
  const int64_t* off_ptr = nullptr;
  if (frame_offsets.numel() > 0) {
    offc = frame_offsets.to(at::kLong).contiguous();
    off_ptr = offc.data_ptr<int64_t>();
  }

  auto edge_index = at::empty({2, edge_capacity}, ic.options());
  auto edge_vec = at::empty({edge_capacity, 3}, cc.options());
  auto edge_mask = at::empty({edge_capacity}, ic.options().dtype(at::kBool));
  if (edge_capacity == 0) {
    return {edge_index, edge_vec, edge_mask};
  }

  at::Tensor bc;
  bool has_box = box_opt.has_value() && box_opt.value().defined();
  if (has_box) {
    bc = box_opt.value().to(cc.device(), cc.scalar_type()).reshape({-1, 3, 3}).contiguous();
  }

  hipStream_t stream = c10::hip::getCurrentHIPStream().stream();
  dim3 grid(static_cast<unsigned int>((edge_capacity + 255) / 256));
  AT_DISPATCH_FLOATING_TYPES(cc.scalar_type(), "build_edge_graph_cuda", [&] {
    const scalar_t* box_ptr = has_box ? bc.data_ptr<scalar_t>() : nullptr;
    hipLaunchKernelGGL(
        build_edge_graph_kernel<scalar_t>,
        grid,
        dim3(256),
        0,
        stream,
        ic.data_ptr<int64_t>(),
        jc.data_ptr<int64_t>(),
        sc.data_ptr<int64_t>(),
        nfc_ptr,
        cc.data_ptr<scalar_t>(),
        box_ptr,
        off_ptr,
        edge_index.data_ptr<int64_t>(),
        edge_vec.data_ptr<scalar_t>(),
        edge_mask.data_ptr<bool>(),
        e_real,
        edge_capacity);
  });
  TORCH_CHECK(hipGetLastError() == hipSuccess, "build_edge_graph_kernel failed");
  return {edge_index, edge_vec, edge_mask};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> build_edge_graph_cpu(
    const at::Tensor& i_idx,
    const at::Tensor& j_idx,
    const at::Tensor& shifts,
    const at::Tensor& nf_id,
    const at::Tensor& coord,
    const c10::optional<at::Tensor>& box_opt,
    const at::Tensor& frame_offsets,
    int64_t edge_capacity
) {
  int64_t e_real = i_idx.numel();
  TORCH_CHECK(edge_capacity >= e_real, "edge overflow: ", e_real, " > ", edge_capacity);
  auto ic = i_idx.to(at::kLong);
  auto jc = j_idx.to(at::kLong);
  at::Tensor nf_use = (nf_id.numel() > 0)
      ? nf_id.to(at::kLong)
      : at::zeros({e_real}, ic.options());
  at::Tensor off = (frame_offsets.numel() > 0)
      ? frame_offsets.to(at::kLong).index_select(0, nf_use)
      : at::zeros({e_real}, ic.options());
  auto i_flat = ic + off;
  auto j_flat = jc + off;
  auto ev_real = coord.index_select(0, j_flat) - coord.index_select(0, i_flat);
  if (box_opt.has_value() && box_opt.value().defined()) {
    auto b3 = box_opt.value().to(coord.scalar_type()).reshape({-1, 3, 3});
    auto b_e = b3.index_select(0, nf_use);
    auto s_f = shifts.to(coord.scalar_type()).unsqueeze(1);
    ev_real = ev_real + at::bmm(s_f, b_e).squeeze(1);
  }
  auto ei_real = at::stack({j_flat, i_flat}, 0);
  int64_t n_pad = edge_capacity - e_real;
  auto ei = (n_pad > 0)
      ? at::cat({ei_real, at::zeros({2, n_pad}, ei_real.options())}, 1)
      : ei_real;
  auto ev = (n_pad > 0)
      ? at::cat({ev_real, at::zeros({n_pad, 3}, ev_real.options())}, 0)
      : ev_real;
  auto mask = at::arange(edge_capacity, ic.options()) < e_real;
  return {ei, ev, mask};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> build_edge_graph_meta(
    const at::Tensor& i_idx,
    const at::Tensor& j_idx,
    const at::Tensor& shifts,
    const at::Tensor& nf_id,
    const at::Tensor& coord,
    const c10::optional<at::Tensor>& box_opt,
    const at::Tensor& frame_offsets,
    c10::SymInt edge_capacity
) {
  return {
      at::empty_symint({c10::SymInt(2), edge_capacity}, i_idx.options().dtype(at::kLong)),
      at::empty_symint({edge_capacity, c10::SymInt(3)}, coord.options()),
      at::empty_symint({edge_capacity}, i_idx.options().dtype(at::kBool)),
  };
}

// ================= 9. UNFOLDED EDGE-AXIS PAIR FILM PROLOGUE & DENSE MODE ENV =================

__global__ __launch_bounds__(256) void pair_film_prologue_kernel(
    const float* __restrict__ pre_act_tbl,   // [P, 2*H]
    const int64_t* __restrict__ pair_idx,    // [E]
    const float* __restrict__ bias,          // [nf or E, 2*H]
    const int64_t* __restrict__ edge_frame,  // [E] or nullptr
    float* __restrict__ out_hidden,          // [E, H]
    int64_t E,
    int64_t bias_rows,
    int H
) {
  int64_t e = static_cast<int64_t>(blockIdx.x);
  if (e >= E) return;

  int64_t p = pair_idx[e];
  int64_t b_row = edge_frame ? edge_frame[e] : (bias_rows == 1 ? 0 : e);
  int stride2 = 2 * H;
  const float* pa = pre_act_tbl + p * stride2;
  const float* bi = bias + b_row * stride2;
  float* out = out_hidden + e * H;

  for (int c = threadIdx.x; c < H; c += blockDim.x) {
    float a = pa[c] + bi[c];
    float b = pa[H + c] + bi[H + c];
    float silu_a = a / (1.0f + expf(-a));
    out[c] = silu_a * b;
  }
}

at::Tensor pair_film_prologue_cuda(
    const at::Tensor& pre_act_tbl,
    const at::Tensor& pair_idx,
    const at::Tensor& bias,
    const at::Tensor& edge_frame_idx
) {
  TORCH_CHECK(pre_act_tbl.is_cuda() && pair_idx.is_cuda() && bias.is_cuda(),
              "dpa4c_pair_film_prologue inputs must be CUDA tensors");
  TORCH_CHECK(pre_act_tbl.scalar_type() == at::kFloat && bias.scalar_type() == at::kFloat,
              "dpa4c_pair_film_prologue expects float32 tensors");
  auto pac = pre_act_tbl.contiguous();
  auto pc = pair_idx.to(at::kLong).contiguous();
  auto bc = bias.contiguous();
  int64_t E = pc.numel();
  int two_h = static_cast<int>(pac.size(1));
  TORCH_CHECK(two_h % 2 == 0, "pre_act_tbl width must be even, got ", two_h);
  int H = two_h / 2;
  int64_t bias_rows = bc.size(0);
  TORCH_CHECK(bc.dim() == 2 && bc.size(1) == two_h, "bias shape mismatch");

  at::Tensor efc;
  const int64_t* ef_ptr = nullptr;
  if (edge_frame_idx.numel() > 0) {
    TORCH_CHECK(edge_frame_idx.is_cuda() && edge_frame_idx.numel() == E, "edge_frame_idx length mismatch");
    efc = edge_frame_idx.to(at::kLong).contiguous();
    ef_ptr = efc.data_ptr<int64_t>();
  } else {
    TORCH_CHECK(bias_rows == 1 || bias_rows == E,
                "When edge_frame_idx is empty, bias must have 1 or E rows, got ", bias_rows, " vs E=", E);
  }

  auto out = at::empty({E, H}, pac.options());
  if (E == 0) return out;
  hipStream_t stream = c10::hip::getCurrentHIPStream().stream();
  hipLaunchKernelGGL(
      pair_film_prologue_kernel,
      dim3(static_cast<unsigned int>(E)),
      dim3(256),
      0,
      stream,
      pac.data_ptr<float>(),
      pc.data_ptr<int64_t>(),
      bc.data_ptr<float>(),
      ef_ptr,
      out.data_ptr<float>(),
      E,
      bias_rows,
      H);
  TORCH_CHECK(hipGetLastError() == hipSuccess, "pair_film_prologue_kernel failed");
  return out;
}

at::Tensor pair_film_prologue_cpu(
    const at::Tensor& pre_act_tbl,
    const at::Tensor& pair_idx,
    const at::Tensor& bias,
    const at::Tensor& edge_frame_idx
) {
  int64_t H = pre_act_tbl.size(1) / 2;
  auto gathered = pre_act_tbl.index_select(0, pair_idx);
  at::Tensor bi = (edge_frame_idx.numel() > 0) ? bias.index_select(0, edge_frame_idx) : bias;
  auto pre = gathered + bi;
  auto a = pre.slice(1, 0, H);
  auto b = pre.slice(1, H, 2 * H);
  return at::silu(a) * b;
}

at::Tensor pair_film_prologue_meta(
    const at::Tensor& pre_act_tbl,
    const at::Tensor& pair_idx,
    const at::Tensor& bias,
    const at::Tensor& edge_frame_idx
) {
  return at::empty_symint({pair_idx.sym_size(0), pre_act_tbl.sym_size(1) / 2}, pre_act_tbl.options());
}

template <int R>
__global__ __launch_bounds__(128) void edge_film_dense_mode_env_fwd_kernel(
    const float* __restrict__ radial,          // [E, C]
    const float* __restrict__ modes,           // [E, R]
    const float* __restrict__ envelope,        // [E]
    const int64_t* __restrict__ pair_idx,      // [E]
    const float* __restrict__ raw_logits,      // [E, C*(2+R)]
    const float* __restrict__ base_shift_tbl,  // [P, C]
    float* __restrict__ out,                   // [E, C]
    int64_t E,
    int C,
    float output_scale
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
  const float* rl = raw_logits + e * (C * (2 + R));
  const float* bs = base_shift_tbl + p * C;

  for (int c = threadIdx.x; c < C; c += blockDim.x) {
    float sc = 1.0f + tanhf(output_scale * rl[c]);
    float sh = bs[c] + tanhf(output_scale * rl[C + c]);
    float val = fmaf(radial[e * C + c], sc, sh);
    const float* rl_mix = rl + 2 * C + c * R;
    #pragma unroll
    for (int r = 0; r < R; ++r) {
      float mix_r = tanhf(output_scale * rl_mix[r]);
      val = fmaf(mix_r, m_r[r], val);
    }
    out[e * C + c] = val * env;
  }
}

template <int R>
__global__ __launch_bounds__(128) void edge_film_dense_mode_env_bwd_kernel(
    const float* __restrict__ grad_out,        // [E, C]
    const float* __restrict__ radial,          // [E, C]
    const float* __restrict__ modes,           // [E, R]
    const float* __restrict__ envelope,        // [E]
    const int64_t* __restrict__ pair_idx,      // [E]
    const float* __restrict__ raw_logits,      // [E, C*(2+R)]
    const float* __restrict__ base_shift_tbl,  // [P, C]
    float* __restrict__ grad_radial,           // [E, C]
    float* __restrict__ grad_modes,            // [E, R]
    float* __restrict__ grad_env,              // [E]
    int64_t E,
    int C,
    float output_scale
) {
  int64_t e = static_cast<int64_t>(blockIdx.x);
  if (e >= E) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 6;
  const int lane = tid & 63;

  int64_t p = pair_idx[e];
  float env = envelope[e];
  float m_r[R];
  #pragma unroll
  for (int r = 0; r < R; ++r) {
    m_r[r] = modes[e * R + r];
  }
  const float* rl = raw_logits + e * (C * (2 + R));
  const float* bs = base_shift_tbl + p * C;

  float acc_env = 0.0f;
  float acc_m[R];
  #pragma unroll
  for (int r = 0; r < R; ++r) acc_m[r] = 0.0f;

  for (int c = tid; c < C; c += blockDim.x) {
    float go = grad_out[e * C + c];
    float sc = 1.0f + tanhf(output_scale * rl[c]);
    float sh = bs[c] + tanhf(output_scale * rl[C + c]);
    float rad = radial[e * C + c];
    float raw = fmaf(rad, sc, sh);
    float g_raw = go * env;
    grad_radial[e * C + c] = g_raw * sc;

    const float* rl_mix = rl + 2 * C + c * R;
    #pragma unroll
    for (int r = 0; r < R; ++r) {
      float u = tanhf(output_scale * rl_mix[r]);
      raw = fmaf(u, m_r[r], raw);
      acc_m[r] = fmaf(g_raw, u, acc_m[r]);
    }
    acc_env = fmaf(go, raw, acc_env);
  }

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

at::Tensor edge_film_dense_mode_env_fwd_cuda(
    const at::Tensor& radial,
    const at::Tensor& modes,
    const at::Tensor& envelope,
    const at::Tensor& pair_idx,
    const at::Tensor& raw_logits,
    const at::Tensor& base_shift_tbl,
    double output_scale
) {
  auto rc = radial.contiguous(), mc = modes.contiguous(), ec = envelope.contiguous();
  auto pc = pair_idx.to(at::kLong).contiguous();
  auto rlc = raw_logits.contiguous(), bsc = base_shift_tbl.contiguous();
  int64_t E = rc.size(0);
  int C = static_cast<int>(rc.size(1));
  int R = static_cast<int>(mc.size(1));
  TORCH_CHECK(rlc.dim() == 2 && rlc.size(0) == E && rlc.size(1) == C * (2 + R),
              "raw_logits shape mismatch");
  auto out = at::empty({E, C}, rc.options());
  if (E == 0) return out;
  hipStream_t stream = c10::hip::getCurrentHIPStream().stream();
  dim3 grid(static_cast<unsigned int>(E));
  dim3 block(128);
  float osf = static_cast<float>(output_scale);
  if (R == 4) {
    hipLaunchKernelGGL((edge_film_dense_mode_env_fwd_kernel<4>), grid, block, 0, stream,
                       rc.data_ptr<float>(), mc.data_ptr<float>(), ec.data_ptr<float>(),
                       pc.data_ptr<int64_t>(), rlc.data_ptr<float>(), bsc.data_ptr<float>(),
                       out.data_ptr<float>(), E, C, osf);
  } else if (R == 2) {
    hipLaunchKernelGGL((edge_film_dense_mode_env_fwd_kernel<2>), grid, block, 0, stream,
                       rc.data_ptr<float>(), mc.data_ptr<float>(), ec.data_ptr<float>(),
                       pc.data_ptr<int64_t>(), rlc.data_ptr<float>(), bsc.data_ptr<float>(),
                       out.data_ptr<float>(), E, C, osf);
  } else {
    TORCH_CHECK(false, "Unsupported R=", R);
  }
  TORCH_CHECK(hipGetLastError() == hipSuccess, "edge_film_dense_mode_env_fwd_kernel failed");
  return out;
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> edge_film_dense_mode_env_bwd_cuda(
    const at::Tensor& grad_out,
    const at::Tensor& radial,
    const at::Tensor& modes,
    const at::Tensor& envelope,
    const at::Tensor& pair_idx,
    const at::Tensor& raw_logits,
    const at::Tensor& base_shift_tbl,
    double output_scale
) {
  auto goc = grad_out.contiguous(), rc = radial.contiguous(), mc = modes.contiguous(), ec = envelope.contiguous();
  auto pc = pair_idx.to(at::kLong).contiguous();
  auto rlc = raw_logits.contiguous(), bsc = base_shift_tbl.contiguous();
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
  float osf = static_cast<float>(output_scale);
  if (R == 4) {
    hipLaunchKernelGGL((edge_film_dense_mode_env_bwd_kernel<4>), grid, block, 0, stream,
                       goc.data_ptr<float>(), rc.data_ptr<float>(), mc.data_ptr<float>(), ec.data_ptr<float>(),
                       pc.data_ptr<int64_t>(), rlc.data_ptr<float>(), bsc.data_ptr<float>(),
                       gr.data_ptr<float>(), gm.data_ptr<float>(), ge.data_ptr<float>(), E, C, osf);
  } else if (R == 2) {
    hipLaunchKernelGGL((edge_film_dense_mode_env_bwd_kernel<2>), grid, block, 0, stream,
                       goc.data_ptr<float>(), rc.data_ptr<float>(), mc.data_ptr<float>(), ec.data_ptr<float>(),
                       pc.data_ptr<int64_t>(), rlc.data_ptr<float>(), bsc.data_ptr<float>(),
                       gr.data_ptr<float>(), gm.data_ptr<float>(), ge.data_ptr<float>(), E, C, osf);
  } else {
    TORCH_CHECK(false, "Unsupported R=", R);
  }
  TORCH_CHECK(hipGetLastError() == hipSuccess, "edge_film_dense_mode_env_bwd_kernel failed");
  return {gr, gm, ge};
}

at::Tensor edge_film_dense_mode_env_fwd_cpu(
    const at::Tensor& radial,
    const at::Tensor& modes,
    const at::Tensor& envelope,
    const at::Tensor& pair_idx,
    const at::Tensor& raw_logits,
    const at::Tensor& base_shift_tbl,
    double output_scale
) {
  int64_t C = radial.size(1), R = modes.size(1);
  auto logits = raw_logits * output_scale;
  auto sc = 1.0 + at::tanh(logits.slice(1, 0, C));
  auto sh = base_shift_tbl.index_select(0, pair_idx) + at::tanh(logits.slice(1, C, 2 * C));
  auto mx = at::tanh(logits.slice(1, 2 * C, 2 * C + C * R)).reshape({-1, C, R});
  auto raw = radial * sc + sh + (mx * modes.unsqueeze(1)).sum(-1);
  return raw * envelope.unsqueeze(1);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> edge_film_dense_mode_env_bwd_cpu(
    const at::Tensor& grad_out,
    const at::Tensor& radial,
    const at::Tensor& modes,
    const at::Tensor& envelope,
    const at::Tensor& pair_idx,
    const at::Tensor& raw_logits,
    const at::Tensor& base_shift_tbl,
    double output_scale
) {
  int64_t C = radial.size(1), R = modes.size(1);
  auto logits = raw_logits * output_scale;
  auto sc = 1.0 + at::tanh(logits.slice(1, 0, C));
  auto sh = base_shift_tbl.index_select(0, pair_idx) + at::tanh(logits.slice(1, C, 2 * C));
  auto mx = at::tanh(logits.slice(1, 2 * C, 2 * C + C * R)).reshape({-1, C, R});
  auto raw = radial * sc + sh + (mx * modes.unsqueeze(1)).sum(-1);
  auto g_raw = grad_out * envelope.unsqueeze(1);
  auto gr = g_raw * sc;
  auto gm = (g_raw.unsqueeze(-1) * mx).sum(1);
  auto ge = (grad_out * raw).sum(1);
  return {gr, gm, ge};
}

at::Tensor edge_film_dense_mode_env_fwd_meta(
    const at::Tensor& radial,
    const at::Tensor& modes,
    const at::Tensor& envelope,
    const at::Tensor& pair_idx,
    const at::Tensor& raw_logits,
    const at::Tensor& base_shift_tbl,
    double output_scale
) {
  return at::empty_symint({radial.sym_size(0), radial.sym_size(1)}, radial.options());
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> edge_film_dense_mode_env_bwd_meta(
    const at::Tensor& grad_out,
    const at::Tensor& radial,
    const at::Tensor& modes,
    const at::Tensor& envelope,
    const at::Tensor& pair_idx,
    const at::Tensor& raw_logits,
    const at::Tensor& base_shift_tbl,
    double output_scale
) {
  return {
      at::empty_symint({radial.sym_size(0), radial.sym_size(1)}, radial.options()),
      at::empty_symint({modes.sym_size(0), modes.sym_size(1)}, modes.options()),
      at::empty_symint({envelope.sym_size(0)}, envelope.options()),
  };
}

class EdgeFilmDenseModeEnvFunction : public torch::autograd::Function<EdgeFilmDenseModeEnvFunction> {
 public:
  static at::Tensor forward(
      torch::autograd::AutogradContext* ctx,
      const at::Tensor& radial, const at::Tensor& modes, const at::Tensor& envelope,
      const at::Tensor& pair_idx, const at::Tensor& raw_logits, const at::Tensor& base_shift_tbl,
      double output_scale
  ) {
    ctx->saved_data["output_scale"] = output_scale;
    ctx->save_for_backward({radial, modes, envelope, pair_idx, raw_logits, base_shift_tbl});
    static auto op = c10::Dispatcher::singleton()
        .findSchemaOrThrow("flag_gems_deepmd::dpa4c_edge_film_dense_mode_env_fwd_impl", "")
        .typed<at::Tensor(const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&, double)>();
    return op.call(radial, modes, envelope, pair_idx, raw_logits, base_shift_tbl, output_scale);
  }
  static torch::autograd::variable_list backward(torch::autograd::AutogradContext* ctx, torch::autograd::variable_list grad_outputs) {
    auto s = ctx->get_saved_variables();
    double output_scale = ctx->saved_data["output_scale"].toDouble();
    static auto op = c10::Dispatcher::singleton()
        .findSchemaOrThrow("flag_gems_deepmd::dpa4c_edge_film_dense_mode_env_bwd", "")
        .typed<std::tuple<at::Tensor, at::Tensor, at::Tensor>(const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&, double)>();
    auto [gr, gm, ge] = op.call(grad_outputs[0], s[0], s[1], s[2], s[3], s[4], s[5], output_scale);
    return {gr, gm, ge, at::Tensor(), at::Tensor(), at::Tensor(), at::Tensor()};
  }
};

at::Tensor edge_film_dense_mode_env_autograd(
    const at::Tensor& radial, const at::Tensor& modes, const at::Tensor& envelope,
    const at::Tensor& pair_idx, const at::Tensor& raw_logits, const at::Tensor& base_shift_tbl,
    double output_scale
) {
  return EdgeFilmDenseModeEnvFunction::apply(
      radial, modes, envelope, pair_idx, raw_logits, base_shift_tbl, output_scale);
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
  m.def("dpa4c_counting_sort_csr(Tensor keys, Tensor mask, SymInt n_nodes) -> (Tensor, Tensor)");
  m.def("dpa4c_angular_basis_fwd_impl(Tensor direction, int lmax) -> Tensor");
  m.def("dpa4c_angular_basis_bwd(Tensor grad_out, Tensor direction, int lmax) -> Tensor");
  m.def("dpa4c_angular_basis(Tensor direction, int lmax) -> Tensor");
  m.def("dpa4c_cutoff_envelope_fwd_impl(Tensor distance, float rcut) -> Tensor");
  m.def("dpa4c_cutoff_envelope_bwd(Tensor grad_out, Tensor distance, float rcut) -> Tensor");
  m.def("dpa4c_cutoff_envelope(Tensor distance, float rcut) -> Tensor");
  m.def("dpa4c_packed_l2_to_stf_fwd_impl(Tensor packed) -> Tensor");
  m.def("dpa4c_packed_l2_to_stf_bwd(Tensor grad_out) -> Tensor");
  m.def("dpa4c_packed_l2_to_stf(Tensor packed) -> Tensor");
  m.def("dpa4c_build_edge_graph(Tensor i_idx, Tensor j_idx, Tensor shifts, Tensor nf_id, Tensor coord, Tensor? box, Tensor frame_offsets, SymInt edge_capacity) -> (Tensor, Tensor, Tensor)");
  m.def("dpa4c_pair_film_prologue(Tensor pre_act_tbl, Tensor pair_idx, Tensor bias, Tensor edge_frame_idx) -> Tensor");
  m.def("dpa4c_edge_film_dense_mode_env_fwd_impl(Tensor radial, Tensor modes, Tensor envelope, Tensor pair_idx, Tensor raw_logits, Tensor base_shift_tbl, float output_scale) -> Tensor");
  m.def("dpa4c_edge_film_dense_mode_env_bwd(Tensor grad_out, Tensor radial, Tensor modes, Tensor envelope, Tensor pair_idx, Tensor raw_logits, Tensor base_shift_tbl, float output_scale) -> (Tensor, Tensor, Tensor)");
  m.def("dpa4c_edge_film_dense_mode_env(Tensor radial, Tensor modes, Tensor envelope, Tensor pair_idx, Tensor raw_logits, Tensor base_shift_tbl, float output_scale) -> Tensor");
}

TORCH_LIBRARY_IMPL(flag_gems_deepmd, CPU, m) {
  m.impl("dpa4c_radial_swiglu_fwd_impl", &radial_swiglu_fwd_cpu);
  m.impl("dpa4c_radial_swiglu_bwd", &radial_swiglu_bwd_cpu);
  m.impl("dpa4c_edge_film_mode_env_fwd_impl", &edge_film_mode_env_fwd_cpu);
  m.impl("dpa4c_edge_film_mode_env_bwd", &edge_film_mode_env_bwd_cpu);
  m.impl("dpa4c_aggregate_moments_fwd_impl", &aggregate_moments_fwd_cpu);
  m.impl("dpa4c_aggregate_moments_bwd", &aggregate_moments_bwd_cpu);
  m.impl("dpa4c_counting_sort_csr", &counting_sort_csr_cpu);
  m.impl("dpa4c_angular_basis_fwd_impl", &angular_basis_fwd_cpu);
  m.impl("dpa4c_angular_basis_bwd", &angular_basis_bwd_cpu);
  m.impl("dpa4c_cutoff_envelope_fwd_impl", &cutoff_envelope_fwd_cpu);
  m.impl("dpa4c_cutoff_envelope_bwd", &cutoff_envelope_bwd_cpu);
  m.impl("dpa4c_packed_l2_to_stf_fwd_impl", &packed_l2_to_stf_fwd_cpu);
  m.impl("dpa4c_packed_l2_to_stf_bwd", &packed_l2_to_stf_bwd_cpu);
  m.impl("dpa4c_build_edge_graph", &build_edge_graph_cpu);
  m.impl("dpa4c_pair_film_prologue", &pair_film_prologue_cpu);
  m.impl("dpa4c_edge_film_dense_mode_env_fwd_impl", &edge_film_dense_mode_env_fwd_cpu);
  m.impl("dpa4c_edge_film_dense_mode_env_bwd", &edge_film_dense_mode_env_bwd_cpu);
}

TORCH_LIBRARY_IMPL(flag_gems_deepmd, CUDA, m) {
  m.impl("dpa4c_radial_swiglu_fwd_impl", &radial_swiglu_fwd_cuda);
  m.impl("dpa4c_radial_swiglu_bwd", &radial_swiglu_bwd_cuda);
  m.impl("dpa4c_edge_film_mode_env_fwd_impl", &edge_film_mode_env_fwd_cuda);
  m.impl("dpa4c_edge_film_mode_env_bwd", &edge_film_mode_env_bwd_cuda);
  m.impl("dpa4c_aggregate_moments_fwd_impl", &aggregate_moments_fwd_cuda);
  m.impl("dpa4c_aggregate_moments_bwd", &aggregate_moments_bwd_cuda);
  m.impl("dpa4c_counting_sort_csr", &counting_sort_csr_cuda);
  m.impl("dpa4c_angular_basis_fwd_impl", &angular_basis_fwd_cuda);
  m.impl("dpa4c_angular_basis_bwd", &angular_basis_bwd_cuda);
  m.impl("dpa4c_cutoff_envelope_fwd_impl", &cutoff_envelope_fwd_cuda);
  m.impl("dpa4c_cutoff_envelope_bwd", &cutoff_envelope_bwd_cuda);
  m.impl("dpa4c_packed_l2_to_stf_fwd_impl", &packed_l2_to_stf_fwd_cuda);
  m.impl("dpa4c_packed_l2_to_stf_bwd", &packed_l2_to_stf_bwd_cuda);
  m.impl("dpa4c_build_edge_graph", &build_edge_graph_cuda);
  m.impl("dpa4c_pair_film_prologue", &pair_film_prologue_cuda);
  m.impl("dpa4c_edge_film_dense_mode_env_fwd_impl", &edge_film_dense_mode_env_fwd_cuda);
  m.impl("dpa4c_edge_film_dense_mode_env_bwd", &edge_film_dense_mode_env_bwd_cuda);
}

TORCH_LIBRARY_IMPL(flag_gems_deepmd, Meta, m) {
  m.impl("dpa4c_radial_swiglu_fwd_impl", &radial_swiglu_fwd_meta);
  m.impl("dpa4c_radial_swiglu_bwd", &radial_swiglu_bwd_meta);
  m.impl("dpa4c_edge_film_mode_env_fwd_impl", &edge_film_mode_env_fwd_meta);
  m.impl("dpa4c_edge_film_mode_env_bwd", &edge_film_mode_env_bwd_meta);
  m.impl("dpa4c_aggregate_moments_fwd_impl", &aggregate_moments_fwd_meta);
  m.impl("dpa4c_aggregate_moments_bwd", &aggregate_moments_bwd_meta);
  m.impl("dpa4c_counting_sort_csr", &counting_sort_csr_meta);
  m.impl("dpa4c_angular_basis_fwd_impl", &angular_basis_fwd_meta);
  m.impl("dpa4c_angular_basis_bwd", &angular_basis_bwd_meta);
  m.impl("dpa4c_cutoff_envelope_fwd_impl", &cutoff_envelope_fwd_meta);
  m.impl("dpa4c_cutoff_envelope_bwd", &cutoff_envelope_bwd_meta);
  m.impl("dpa4c_packed_l2_to_stf_fwd_impl", &packed_l2_to_stf_fwd_meta);
  m.impl("dpa4c_packed_l2_to_stf_bwd", &packed_l2_to_stf_bwd_meta);
  m.impl("dpa4c_build_edge_graph", &build_edge_graph_meta);
  m.impl("dpa4c_pair_film_prologue", &pair_film_prologue_meta);
  m.impl("dpa4c_edge_film_dense_mode_env_fwd_impl", &edge_film_dense_mode_env_fwd_meta);
  m.impl("dpa4c_edge_film_dense_mode_env_bwd", &edge_film_dense_mode_env_bwd_meta);
}

TORCH_LIBRARY_IMPL(flag_gems_deepmd, Autograd, m) {
  m.impl("dpa4c_radial_swiglu", &radial_swiglu_autograd);
  m.impl("dpa4c_edge_film_mode_env", &edge_film_mode_env_autograd);
  m.impl("dpa4c_aggregate_moments", &aggregate_moments_autograd);
  m.impl("dpa4c_angular_basis", &angular_basis_autograd);
  m.impl("dpa4c_cutoff_envelope", &cutoff_envelope_autograd);
  m.impl("dpa4c_packed_l2_to_stf", &packed_l2_to_stf_autograd);
  m.impl("dpa4c_edge_film_dense_mode_env", &edge_film_dense_mode_env_autograd);
}
