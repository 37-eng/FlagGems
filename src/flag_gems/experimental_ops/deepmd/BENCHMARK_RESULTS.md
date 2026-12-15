# Hygon BW1101 DPA4C-Plus Strict-FP32 Benchmark Results (FlagGems)

All measurements below were run on **Hygon BW1101 (`haiguang-3`, `gfx938:sramecc+:xnack-`)** with strict FP32 enforcement (`DP_INTERFACE_PREC=high`, `DP_TF32_INFER=0`, `DP_AMP_INFER=0`, `torch.set_float32_matmul_precision("highest")`), checkpoint `DPA4C-Plus-OMol25-100M-v20260820.pt`, and ternary `AlMgCu` dynamic supercells (`2,048–8,192` atoms).

Hardware / FLOPs references used for MFU:
- BW1101 measured strict-FP32 SGEMM peak: **`40.71 TFLOPS`** (`40,710 GFLOP/s`)
- H100 Native Eager `.pt` (`6,912` atoms): **`76.19 ms`**
- `6,912`-atom FLOPs: native `F_ref = 485.018 GFLOPs`, pair-table folded `F_fold = 120.153 GFLOPs`

---

## 1. Optimization Progression (`6,912` Atoms `(6,6,6)`)

| Configuration | Median Latency | Speedup vs BW1101 `.pt` | vs H100 `.pt` | Peak VRAM | Equiv MFU | Actual Folded MFU | Pure ATen Cov |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| BW1101 Native Eager `.pt` (`vesin-cpu`) | 163.85 ms | 1.00x | 0.47x | 11.82 GiB | 7.27% | — | — |
| BW1101 Native Eager `.pt` (`gpu_neighbor`) | 146.81–147.29 ms | 1.11–1.12x | 0.52x | 12.40 GiB | 8.11% | — | — |
| H100 Native Eager `.pt` | 76.19 ms | 2.15x | 1.00x | — | — | — | — |
| BW1101 `.pt2` (`vesin-cpu`) | 77.55 ms | 2.11x | 0.98x | 5.37 GiB | — | — | — |
| BW1101 FlagGems Eager (before Item 1/2, No Graph) | 60.46 ms | 2.71x | 1.26x | 3.32 GiB | 19.71% | 4.88% | 92.48% (`443/479`) |
| **BW1101 FlagGems Eager Final (`enable_hip_graph=False`)** | **54.84 ms** *(standalone 52.51 ms)* | **2.99x** *(2.69x vs GPU-nbor)* | **1.39x** *(1.45x)* | **2.61 GiB** | **21.72%** *(22.69%)* | **5.38%** *(5.62%)* | **91.10%** (`399/438`) |
| **BW1101 FlagGems Eager Final (`enable_hip_graph=True`)** | **29.53 ms** (`min 29.39`) | **5.55x** *(4.97x vs GPU-nbor)* | **2.58x** | **2.05 GiB** | **40.35%** | **10.00%** | **91.10%** (`399/438`) |
| BW1101 FlagGems `.pt2` (`infer_frozen`) | 28.95 ms | 5.66x | 2.63x | 0.97 GiB | 41.15% | 10.20% | N/A (AOTI) |

---

## 2. Five-Scale Dynamic Sweep: No-HIP-Graph vs HIP-Graph

All 5 scales ran sequentially in strict FP32 (`DEFAULT_EAGER_EXCLUDE` excluding `div`) with `dpa4c_build_edge_graph`, fast single-frame `build_neighbor_graph_vesin`, `hygon_rocblas_sgemm`, Plan 2 HIP fusions, `add_bias_last_dim_kernel`, `bmm_small_strided_dynk_kernel`, and `linalg_inv_ex`.

| Supercell | Atoms | Native GPU-nbor (ms) | Final Eager No-Graph (ms) | Final Eager + HIP Graph (ms) | No-Graph VRAM (GiB) | HIP-Graph VRAM (GiB) | Pure ATen Cov | Force `rel_l2` (No-Graph / HIP-Graph) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `(4, 4, 4)` | 2,048 | 40.33 | **48.25** (`min 47.90`) | **17.73** (`min 17.67`) | 1.38 | 1.23 | 91.10% (`399/438`) | `7.40e-06` / `7.43e-06` |
| `(8, 4, 4)` | 4,096 | 78.11 | **51.38** (`min 48.80`) | **23.74** (`min 23.63`) | 1.90 | 1.58 | 91.10% (`399/438`) | `7.48e-06` / `7.45e-06` |
| `(8, 5, 4)` | 5,120 | 99.21 | **51.27** (`min 50.76`) | **26.77** (`min 26.65`) | 2.16 | 1.75 | 91.10% (`399/438`) | `7.54e-06` / `7.52e-06` |
| `(6, 6, 6)` | 6,912 | 147.29 | **54.84** (`min 54.50`) | **29.53** (`min 29.39`) | 2.61 | 2.05 | 91.10% (`399/438`) | `7.36e-06` / `7.38e-06` |
| `(8, 8, 4)` | 8,192 | 182.01 | **56.56** (`min 56.13`) | **35.62** (`min 35.51`) | 2.94 | 2.28 | 91.10% (`399/438`) | `7.47e-06` / `7.46e-06` |

- Standalone fresh-process `(6,6,6)` check for **Final Eager No-Graph (`enable_hip_graph=False`)**: **`52.51 ms`** median (`min 52.23 ms`).
- All 5 scales pass strict FP32 accuracy (`energy rel_l2 <= 2.84e-11`, `force rel_l2 <= 7.54e-06`, `virial rel_l2 <= 5.02e-07`, threshold `< 1e-5`) and Pure ATen coverage `91.10%` (`total_coverage_pct = 91.39%` including 15 custom `flag_gems_deepmd` ops).

---

## 3. `6,912`-Atom PyTorch Profiler Breakdown (`enable_hip_graph=False`)

Captured on standalone `(6,6,6)` steady-state Eager execution (`52.51 ms` median):

- **Self CPU time total**: **`55.089 ms`** (down from `64.85 ms`)
- **Self CUDA time total**: **`26.832 ms`** (down from `31.42 ms` — pure GPU compute is already **< 27 ms**; the gap between `52.51 ms` and `29.53 ms` is Eager Python/CPU launch overhead eliminated by HIP Graph replay)

| Operator / Kernel | Calls | Self CUDA (ms) | Self CUDA % | Self CPU (ms) |
| --- | ---: | ---: | ---: | ---: |
| `aten::mm` (`hygon_rocblas_sgemm` + Triton fallback) | 22 | 4.559 | 16.99% | 1.415 |
| `flag_gems_deepmd::dpa4c_radial_swiglu_bwd` | 1 | 3.236 | 12.06% | 0.005 |
| `flag_gems_deepmd::dpa4c_radial_swiglu_fwd_impl` | 1 | 2.441 | 9.10% | 0.005 |
| `flag_gems_deepmd::dpa4c_edge_film_mode_env_bwd` | 1 | 1.721 | 6.41% | 0.011 |
| `flag_gems_deepmd::dpa4c_aggregate_moments_bwd` | 1 | 1.664 | 6.20% | 0.016 |
| `aten::add` | 56 | 1.495 | 5.57% | 4.383 |
| `flag_gems_deepmd::dpa4c_edge_film_mode_env_fwd_impl` | 1 | 1.336 | 4.98% | 0.012 |
| `aten::zeros` | 20 | 1.194 | 4.45% | 0.868 |
| `aten::mul` | 49 | 1.150 | 4.28% | 5.096 |
| `aten::copy_` | 58 | 1.073 | 4.00% | 4.281 |
| `flag_gems_deepmd::dpa4c_counting_sort_csr` | 2 | 1.042 | 3.88% | 0.031 |

---

## 4. MD Edge-Jitter Bucket-Hit Verification (`6,912` Atoms, `edge_bucket_size=4096`)

Perturbed atomic coordinates across 5 frames ($\sigma = 0.05\ \text{\AA}$ Gaussian noise) under `dpa4c_eager_context(..., enable_hip_graph=True, edge_bucket_size=4096)`:

- Real edge count fluctuated across **`344,304–346,154`**, all aligned into unified bucket capacity **`348,160`** with `edge_mask=False` on padded slots.
- **Total HIP Graph captures across all 5 perturbed frames: `1`** (`0` re-captures).
- **Accuracy vs GPU-neighbor native `.pt`**: `max rel_E = 1.28e-09`, `max rel_F = 2.33e-06`, `max rel_V = 5.11e-07`.
