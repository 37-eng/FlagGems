# 海光 BW1101 DPA4C-Plus 严格 FP32 基准测试与优化结果（FlagGems）

以下全部实测数据均在 **海光 BW1101（`haiguang-3`，`gfx938:sramecc+:xnack-`）** 上采集，全程强制严格 FP32 精度（`DP_INTERFACE_PREC=high`、`DP_TF32_INFER=0`、`DP_AMP_INFER=0`、`torch.set_float32_matmul_precision("highest")`），测试模型为 `DPA4C-Plus-OMol25-100M-v20260820.pt`，数据集为三元合金 `AlMgCu` 动态扩胞体系（`2,048–8,192` 原子）。

用于 MFU 计算的硬件与计算量基准（6,912 原子）：
- BW1101 实测严格 FP32 SGEMM 峰值算力：**`40.71 TFLOPS`**（`40,710 GFLOP/s`）
- H100 原生 Eager `.pt` 端到端耗时（6,912 原子）：**`76.19 ms`**
- 6,912 原子单帧计算量：原生未折叠 `F_ref = 485.018 GFLOPs`，Pair Table 折叠后实际计算量 `F_fold = 120.153 GFLOPs`

---

## 1. 优化演进总览（`6,912` 原子 `(6,6,6)`）

| 优化配置 | 中位耗时 | 相对 BW1101 `.pt` | 相对 H100 `.pt` | 峰值显存 | 等效 MFU | 实际折叠后 MFU | 纯 ATen 覆盖率 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| BW1101 原生 Eager `.pt` (`vesin-cpu`) | 163.85 ms | 1.00x | 0.47x | 11.82 GiB | 7.27% | — | — |
| BW1101 原生 Eager `.pt` (`gpu_neighbor`) | 146.81–147.29 ms | 1.11–1.12x | 0.52x | 12.40 GiB | 8.11% | — | — |
| H100 原生 Eager `.pt` | 76.19 ms | 2.15x | 1.00x | — | — | — | — |
| BW1101 `.pt2` (`vesin-cpu`) | 77.55 ms | 2.11x | 0.98x | 5.37 GiB | — | — | — |
| BW1101 FlagGems Eager（第 1/2 项前，无录图） | 60.46 ms | 2.71x | 1.26x | 3.32 GiB | 19.71% | 4.88% | 92.48% (`443/479`) |
| **BW1101 FlagGems Eager 最终版（`enable_hip_graph=False`，无录图）** | **54.84 ms** *（独立进程 52.51 ms）* | **2.99x** *（2.69x vs GPU 邻域）* | **1.39x** *（1.45x）* | **2.61 GiB** | **21.72%** *（22.69%）* | **5.38%** *（5.62%）* | **91.10%** (`399/438`) |
| **BW1101 FlagGems Eager 最终版（`enable_hip_graph=True`，开录图）** | **29.53 ms** (`min 29.39`) | **5.55x** *（4.97x vs GPU 邻域）* | **2.58x** | **2.05 GiB** | **40.35%** | **10.00%** | **91.10%** (`399/438`) |
| BW1101 FlagGems `.pt2` (`infer_frozen`) | 28.95 ms | 5.66x | 2.63x | 0.97 GiB | 41.15% | 10.20% | N/A (AOTI 静态编译) |

---

## 2. 五档动态原子规模连续扫表：无录图 vs 开录图

五档连续扫表在严格 FP32 下运行（`DEFAULT_EAGER_EXCLUDE` 仅排除 `div`），完整启用 `dpa4c_build_edge_graph`、单帧快速 `build_neighbor_graph_vesin`、`hygon_rocblas_sgemm`、Plan 2 融合算子、`add_bias_last_dim_kernel`、`bmm_small_strided_dynk_kernel` 与 `linalg_inv_ex`：

| 超胞 | 原子数 | BW1101 原生 (GPU 邻域, ms) | 最终版·无录图 (ms) | 最终版·开录图 (ms) | 无录图峰值显存 | 开录图峰值显存 | 纯 ATen 覆盖率 | Force `rel_l2`（无录图 / 开录图） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `(4, 4, 4)` | 2,048 | 40.33 | **48.25** (`min 47.90`) | **17.73** (`min 17.67`) | 1.38 GiB | 1.23 GiB | 91.10% (`399/438`) | `7.40e-06` / `7.43e-06` |
| `(8, 4, 4)` | 4,096 | 78.11 | **51.38** (`min 48.80`) | **23.74** (`min 23.63`) | 1.90 GiB | 1.58 GiB | 91.10% (`399/438`) | `7.48e-06` / `7.45e-06` |
| `(8, 5, 4)` | 5,120 | 99.21 | **51.27** (`min 50.76`) | **26.77** (`min 26.65`) | 2.16 GiB | 1.75 GiB | 91.10% (`399/438`) | `7.54e-06` / `7.52e-06` |
| `(6, 6, 6)` | 6,912 | 147.29 | **54.84** (`min 54.50`) | **29.53** (`min 29.39`) | 2.61 GiB | 2.05 GiB | 91.10% (`399/438`) | `7.36e-06` / `7.38e-06` |
| `(8, 8, 4)` | 8,192 | 182.01 | **56.56** (`min 56.13`) | **35.62** (`min 35.51`) | 2.94 GiB | 2.28 GiB | 91.10% (`399/438`) | `7.47e-06` / `7.46e-06` |

- **最终版无录图（`enable_hip_graph=False`）** 在 6,912 原子独立进程下中位耗时为 **`52.51 ms`**（`min 52.23 ms`）。
- 全部五档均满足严格 FP32 误差门限（能量 `rel_l2 <= 2.84e-11`、力 `rel_l2 <= 7.54e-06`、维里 `rel_l2 <= 5.02e-07`，全部 `< 1e-5`），且纯 ATen CUDA 算子覆盖率稳定保持 **`91.10%`**（计入 15 次 `flag_gems_deepmd` 自定义融合算子后总覆盖率为 **`91.39%`**）。

---

## 3. `6,912` 原子 PyTorch Profiler 算子拆解（`enable_hip_graph=False`）

在 6,912 原子 `(6,6,6)` 稳态独立进程（中位耗时 `52.51 ms`）下采集：

- **Self CPU 总耗时**：**`55.089 ms`**（优化前为 `64.85 ms`）
- **Self CUDA 总耗时**：**`26.832 ms`**（优化前为 `31.42 ms`；GPU 纯算子计算耗时已低于 `27 ms`，无录图 `52.51 ms` 与开录图 `29.53 ms` 之间的差额主要来自 Eager 模式逐算子的 Python/CPU 发射开销）

| 算子 / 内核 | 调用次数 | Self CUDA (ms) | Self CUDA 占比 | Self CPU (ms) |
| --- | ---: | ---: | ---: | ---: |
| `aten::mm`（`hygon_rocblas_sgemm` + Triton 回退） | 22 | 4.559 | 16.99% | 1.415 |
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

## 4. MD 边数抖动单次录图命中验证（`6,912` 原子，`edge_bucket_size=4096`）

在 `dpa4c_eager_context(..., enable_hip_graph=True, edge_bucket_size=4096)` 下，对 6,912 原子体系连续 5 帧施加 $\sigma = 0.05\ \text{\AA}$ 的随机高斯坐标微扰：

- 真实边数在 **`344,304–346,154`** 范围内随帧动态变化，全部对齐填充至统一边桶容量 **`348,160`**（填充槽置 `edge_mask=False`）。
- **全部 5 帧仅触发 `1` 次 HIP Graph 录图（`captures = 1`，0 次重录）**。
- **相对 GPU 邻域原生 `.pt` 精度**：`max rel_E = 1.28e-09`、`max rel_F = 2.33e-06`、`max rel_V = 5.11e-07`。
