# 海光 BW1101 上的 DeePMD 推理优化（FlagOS / FlagGems）

FlagOS 仍作为应用层入口。当 FlagGems 接管 `aten::bmm`、`aten::addmm`、`aten::mm` 等标准算子入口时，会根据形状与步长在 `gfx938` 上自动调度满足严格 FP32 精度约束的内核。

实验扩展命名空间 `flag_gems_deepmd` 同时提供 **DPA-2**（TorchScript `.pt`）与 **DPA4C-Plus**（`pt_expt` Eager `.pt` 及 AOTInductor `.pt2`）融合算子。

## 算子目录（`flag_gems_deepmd`）

### DPA-2 算子

| 算子 | 功能说明 |
| --- | --- |
| `distance3` | 在不显式保存 XYZ 位移张量的情况下计算成对 L2 距离；可微路径基于 PyTorch 原语实现。 |
| `select` | 单帧 FP32 邻域筛选；返回 `None` 时回退至 DeePMD 参考路径，稀疏歧义行会按参考顺序修复。 |
| `three_body` | 面向压缩 `strip` 推理（40 邻近原子、32 输出通道），融合查表插值、类型索引、平滑权重与归约。 |
| `concat_first` | 面向 40 邻近原子与 32 输出通道，融合 DPA-2.4-7M `concat` 嵌入首层仿射变换与 tanh。 |

### DPA4C-Plus 算子（支持动态 `N` / `E`、严格 FP32、兼容 Eager 与 AOTInductor `.pt2`）

| 算子 / API | 实现文件 | 作用说明 |
| --- | --- | --- |
| `dpa4c_neighbor_search` / `gpu_neighbor_search` | `gpu_neighbor_graph.hip` (`libgpu_neighbor_graph.so`) | GPU 单元网格链表邻域搜索，产出与 `vesin` 边逐条 100% 一致的 `(ii, jj, ss)`（支持周期三斜晶胞与非周期体系）。 |
| `dpa4c_pair_table_folding` | `dpa4c_gemm_fusion.py` | 单电荷态 `OrderedPairFiLM` 查表折叠：将 `[E, 688]×[688, 768]` 及边 SwiGLU/tanh 从 $O(E)$ 边级前移至 $O(T^2)$ 元素对级。 |
| `dpa4c_radial_swiglu` | `dpa4c_ops.hip` (`libdpa4c_ops.so`) | 零预激活融合线性层 + SwiGLU 前向/反向（支持 `CPU`/`CUDA`/`Meta`/`Autograd`），消除 `[E, 2H]` 预激活显存落盘。 |
| `dpa4c_edge_film_mode_env` | `dpa4c_ops.hip` (`libdpa4c_ops.so`) | 融合元素对查表 + FiLM + 径向模态点积 + 截断包络前向/反向，配合 `[H, C+R]` 联合投影消除 `[E, C, R]` 中间张量与 `N=4/K=4` 极窄矩阵乘。 |
| `dpa4c_pair_film_prologue` / `dpa4c_edge_film_dense_mode_env` | `dpa4c_ops.hip` (`libdpa4c_ops.so`) | 去掉查表折叠（`enable_pair_table_folding=False`，保留完整 `485.018 GFLOPs`）时的边轴 `OrderedPairFiLM` 前置查表偏置 SwiGLU 与后置有界 FiLM/模态/包络融合算子（6,912 原子实际 MFU `25.24%`，`47.21 ms` / `4.50 GiB`）。 |
| `dpa4c_aggregate_moments` | `dpa4c_ops.hip` (`libdpa4c_ops.so`) | 零拼接 $O(E)$ 计数排序 CSR 矩聚合（支持任意有序/无序 `dst` 且零主机同步）+ `(C=128, B=16, A=95)` 无分支专用反向（含通用回退）。 |
| `dpa4c_build_edge_graph` | `dpa4c_ops.hip` (`libdpa4c_ops.so`) | 单核融合边矢量计算（`r_j - r_i + S @ box`，支持 FP32/FP64、多帧与单帧无偏移快路径）+ 边桶对齐填充（`edge_bucket_size`）。 |

## 编译 HIP 动态库（`gfx938`）

```bash
bash src/flag_gems/experimental_ops/deepmd/build_hip.sh /path/to/lib
```

以上命令会在 `/path/to/lib` 中编译生成 `libdistance3.so`、`libneighbor_fp32.so`、`libgpu_neighbor_graph.so`、`libdpa4c_ops.so`，以及（当检测到 DTK rocBLAS 时）`libhygon_mm_rocblas.so`。可通过 `OFFLOAD_ARCH`、`DTK_DIR` 或 `PYTHON` 环境变量指定编译目标与 Python。

## DPA4C-Plus 导出与 FlagOS `.pt2` 运行方式

### 1. 将 `.pt` 冻结为优化后的 AOTInductor `.pt2`

```bash
TORCHINDUCTOR_COMPILE_THREADS=1 \
DP_INTERFACE_PREC=high DP_TF32_INFER=0 DP_AMP_INFER=0 \
python3 -m flag_gems.experimental_ops.deepmd.dpa4c freeze \
  --lib-dir /path/to/lib \
  -c DPA4C-Plus-OMol25-100M.pt \
  -o graph_flaggems.pt2
```

### 2. 在 FlagOS / DeePMD-kit 中运行推理

```python
import torch
from deepmd.infer import DeepPot
from flag_gems.experimental_ops.deepmd import dpa4c_inference_context

torch.set_float32_matmul_precision("highest")
torch.backends.cuda.matmul.allow_tf32 = False

with dpa4c_inference_context("/path/to/lib"):
    model = DeepPot("graph_flaggems.pt2", auto_batch_size=False, neighbor_graph_method="vesin")
    energy, force, virial = model.eval(coord, cell, atype)
```

也可以直接运行内置的 FlagOS 冻结模型推理与校验命令行工具（同时支持 `.pt2` 与 `.pth`，输出 `result.json` 与 `outputs.npz`）：

```bash
python3 -m flag_gems.experimental_ops.deepmd.infer_frozen \
  --model graph_flaggems.pt2 \
  --input dpa4c-6912.npz \
  --output runs/dpa4c-flaggems \
  --deepmd-ops /path/to/lib \
  --trace
```

### BW1101 严格 FP32 `.pt2` 实测性能（DPA4C-Plus-OMol25-100M，AlMgCu 6,912 原子）

| 配置方案 | 中位耗时 | 峰值显存 | 相对 BW1101 原生 `.pt` | 相对 H100 `.pt2` |
| --- | ---: | ---: | ---: | ---: |
| BW1101 原生 `.pt` (`vesin-cpu`) | 163.85 ms | 11.82 GiB | 1.00x | 0.32x |
| BW1101 原生 `.pt2` (`vesin-cpu`) | 77.55 ms | 5.37 GiB | 2.11x | 0.68x |
| H100 原生 `.pt2` (`vesin-cpu`) | 52.64 ms | 5.37 GiB | 3.11x | 1.00x |
| **BW1101 FlagGems `.pt2` (`infer_frozen`)** | **28.95 ms** | **0.965 GiB** | **5.66x** | **1.82x** |

全部五档动态原子规模（2,048 / 4,096 / 5,120 / 6,912 / 8,192 原子）均通过严格 FP32 精度验证（能量/力/维里 `rel_L2 < 7.5e-6`）。

## DPA-2 导出与运行方式

```bash
python src/flag_gems/experimental_ops/deepmd/prepare_deepmd.py /path/to/deepmd /path/to/adapters
```

```python
from flag_gems.experimental_ops.deepmd import register_ops

deepmd_ops = register_ops("/path/to/lib")
```

## DPA4C-Plus Eager 模式（`dpa4c_eager_context`，ATen 覆盖率 ≥ 80%）

面向要求直接运行 `.pt` Eager 模式且由 FlagGems 运行时接管 ATen 算子（`flag_gems.use_gems()`）的场景，可使用 `dpa4c_eager_context` 与 `audit_aten_coverage`（默认通过 `enable_hip_graph=True` 开启 HIP Graph 录图重放，亦可设为 `False` 关闭录图；在运行 `TorchDispatchMode` 审计时会自动穿透以统计真实 ATen 覆盖率）：

```python
from deepmd.infer import DeepPot
from flag_gems.experimental_ops.deepmd import audit_aten_coverage, dpa4c_eager_context

model = DeepPot("DPA4C-Plus-OMol25-100M-v20260820.pt", auto_batch_size=False)

with dpa4c_eager_context("/path/to/flaggems-lib"):  # 默认 enable_hip_graph=True
    cov = audit_aten_coverage(lambda: model.eval(*inputs))
    print(f"纯 ATen CUDA 计算算子覆盖率: {cov['aten_coverage_pct']:.2f}%")
    energy, force, virial = model.eval(*inputs)
```

本分支包含针对海光 BW1101 (`gfx938:sramecc+:xnack-`) Eager 模式的核心优化：
- `ops/sum.py`：新增二维网格 `sum_dim_kernel_small_inner`（`K=1, N<=64`，`tl.int64` 偏移防溢出且 `grid_x <= 65535`）与 `sum_dim_kernel_non_inner_tiled`。
- `ops/index_select.py`：合并访存 `index_select_dim0_kernel` 与 `index_select_last_dim_kernel`，消除 `dim_compress` 与额外转置拷贝。
- `runtime/backend/_hygon/ops/index_add.py`：静态化 `_index_add_last_dim_kernel`、`FLAGGEMS_SKIP_INDEX_SYNC` 以及支持流捕获状态的 `_assert_index_in_bounds`，在保留内核边界掩码安全性的同时消除主机同步以支持 `torch.cuda.CUDAGraph` 录图。
- `dpa4c_eager.py`：在 `exported_module` 外围构建有界多签名 `_HipGraphDispatcher`（`enable_hip_graph=True`, `max_graph_signatures=8`），并在 `TorchDispatchMode` 下自动穿透；同时提供 `dpa4c_build_edge_graph` 单帧快速 GPU 邻接图构造与动态边桶对齐（`edge_bucket_size=4096`）。
- `runtime/backend/_hygon/ops/sqrt.py`：采用 IEEE 就近舍入 `tl.sqrt_rn` 内核替代近似 `v_sqrt_f32`，避免原子力梯度累积误差超标。
- `runtime/backend/_hygon/ops/mul.py` 与 `ops/add.py`：新增 `mul_1d_contig_kernel`、`add_1d_contig_kernel` 及通用尾维广播 `add_bias_last_dim_kernel`（将 `aten::add` Self CUDA 由 `2.74 ms` 降至 `1.55 ms`）。
- `runtime/backend/_hygon/ops/mm.py` 与 `ops/bmm.py`：在 FlagGems `mm` / `mm_out` 中接入通用 FP32 `hygon_rocblas_sgemm`（`libhygon_mm_rocblas.so`）快路径（$M \cdot N \cdot K \ge 4{,}194{,}304$ 时零拷贝直支持行主序与转置连续步长，并在加载前调用 `_cuda_getCurrentBlasHandle()` 解决冷启动 Tensile 路径查找，支持 HIP Graph 录图，小矩阵/FP64 回退 Triton `(64, 64, 32)`）；补充 `other=0.0` peel/mask 越界保护；新增通用小矩阵分块 `bmm_small_strided_kernel` / `bmm_small_strided_dynk_kernel`（`batch >= 64, K <= 64, M*N <= 256`，将 `aten::bmm` Self CUDA 由 `3.19 ms` 降至 `0.74 ms`）。
- `ops/linalg_inv_ex.py`：通用闭式 `[..., 3, 3]` Triton 矩阵求逆内核（内部采用 FP64 精密运算，其余尺寸回退 LU），使 `aten.linalg_inv_ex.default` 纳入 FlagGems 覆盖。
- `runtime/backend/_hygon/__init__.py`：通过 `CUSTOMIZED_UNUSED_OPS = ("concat", "concatenate")` 让拼接经由 `aten::cat` 保持反向求导连通。
- `dpa4c_ops.hip` 图外及子模块融合自定义算子（`flag_gems_deepmd::*`）：
  - `dpa4c_counting_sort_csr`：确定性 $O(E)$ GPU 计数排序 + 三阶段排他前缀和 + 桶内稳定化，替代 `build_edge_csr` 中的 `aten::sort(stable=True)` + `searchsorted`。
  - `dpa4c_build_edge_graph`：单核融合边矢量计算与守卫填充，替代 `neighbor_graph_from_ijs` 中的零散 ATen 索引、广播求和与拼接算子。
  - `dpa4c_angular_basis`：融合实数笛卡尔球谐基（`lmax <= 4`）及其闭式解析反向。
  - `dpa4c_cutoff_envelope`：融合 $C^3$ 五次多项式截断包络及其精确导数反向。
  - `dpa4c_packed_l2_to_stf`：融合 2 阶压缩表示到对称无迹 `3x3` 张量（STF）的转换及反向。

### 五档动态原子规模实测结果（BW1101 严格 FP32，AlMgCu）

完整的各阶段对比、PyTorch Profiler 算子拆解表与 MFU 数据请参见 [BENCHMARK_RESULTS.md](./BENCHMARK_RESULTS.md)。

6,912 原子 `(6,6,6)` 独立进程实测（关闭录图 `enable_hip_graph=False`）：
- 原生 Eager `.pt`（接入 GPU 邻域）：中位耗时 `146.36–147.29 ms`，峰值显存 `11.82–12.40 GiB`
- **最终版 FlagGems Eager（`enable_hip_graph=False`，无录图）**：独立进程中位 **`52.51 ms`**（`min 52.23 ms`；五档连续扫表同项为 `54.84 ms`），相比海光原生 GPU 邻域 `.pt` 加速 **`2.69x–2.79x`**，比 H100 原生 Eager `.pt`（`76.19 ms`）快 **`1.39x–1.45x`**；**`Self CUDA = 26.83 ms`**、`Self CPU = 55.09 ms`，纯 ATen CUDA 计算算子覆盖率 **`399/438 = 91.10%`**

五档动态原子规模连续扫表对比（启用 `dpa4c_build_edge_graph`、`edge_bucket_size=4096`、`hygon_rocblas_sgemm`、`exclude=DEFAULT_EAGER_EXCLUDE`、`max_graph_signatures=8`）：

| 超胞 | 原子数 | BW1101 原生 (GPU 邻域, ms) | 最终版·无录图 (`enable_hip_graph=False`, ms) | 最终版·开录图 (`enable_hip_graph=True`, ms) | 峰值显存（无录图 / 开录图, GiB） | 纯 ATen 覆盖率 | Force `rel_l2` vs 原生 |
| --- | ---: | ---: | ---: | ---: | :---: | :---: | ---: |
| `(4, 4, 4)` | 2,048 | 40.33 | 48.25 (`min 47.90`) | **17.73** (`min 17.67`) | 1.38 / 1.23 | 91.10% (`399/438`) | `7.40e-06` / `7.43e-06` |
| `(8, 4, 4)` | 4,096 | 78.11 | 51.38 (`min 48.80`) | **23.74** (`min 23.63`) | 1.90 / 1.58 | 91.10% (`399/438`) | `7.48e-06` / `7.45e-06` |
| `(8, 5, 4)` | 5,120 | 99.21 | 51.27 (`min 50.76`) | **26.77** (`min 26.65`) | 2.16 / 1.75 | 91.10% (`399/438`) | `7.54e-06` / `7.52e-06` |
| `(6, 6, 6)` | 6,912 | 147.29 | 54.84 (`min 54.50`) | **29.53** (`min 29.39`) | 2.61 / 2.05 | 91.10% (`399/438`) | `7.36e-06` / `7.38e-06` |
| `(8, 8, 4)` | 8,192 | 182.01 | 56.56 (`min 56.13`) | **35.62** (`min 35.51`) | 2.94 / 2.28 | 91.10% (`399/438`) | `7.47e-06` / `7.46e-06` |

- **6,912 原子 MFU**（按 BW1101 严格 FP32 SGEMM 实测峰值 `40.71 TFLOPS`、原生计算量 `F_ref = 485.018 GFLOPs`、表折叠后计算量 `F_fold = 120.153 GFLOPs` 计）：
  - **去掉录图（`54.84 ms` / 独立 `52.51 ms`）**：等效 MFU **`21.72%`**（`22.69%`），实际折叠后 MFU **`5.38%`**（`5.62%`）。
  - **开启 HIP Graph 录图（`29.53 ms`）**：等效 MFU **`40.35%`**，实际折叠后 MFU **`10.00%`**（相比 BW1101 原生 GPU 邻域 `.pt` 加速 **`4.97x`**，相比 H100 原生 Eager `.pt` `76.19 ms` 快 **`2.58x`**）。
- **MD 边数抖动桶命中验证**（6,912 原子坐标施加 $\sigma = 0.05\ \text{\AA}$ 高斯微扰共 5 帧）：真实边数在 `344,304–346,154` 间波动，经 `edge_bucket_size=4096` 自动对齐至统一桶容量 `348,160` 后，**全程仅录图 `1` 次（`captures = 1`，0 次重录）**，精度相对原生 GPU 邻域 `.pt` 满足 `max rel_E = 1.28e-09`、`max rel_F = 2.33e-06`、`max rel_V = 5.11e-07`。
