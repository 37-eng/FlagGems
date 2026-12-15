# DeePMD inference on Hygon BW1101 (FlagOS / FlagGems)

FlagOS remains the application entry point. Once FlagGems is active for
`aten::bmm` and `aten::addmm`, their regular operator entry points select
the qualified FP32 kernels for the matching shapes and strides on `gfx938`.

The experimental `flag_gems_deepmd` namespace provides both DPA-2 (TorchScript `.pt`)
and DPA4C-Plus (`pt_expt` AOTInductor `.pt2`) fused operators.

## Operator Catalog (`flag_gems_deepmd`)

### DPA-2 Operators

| Operator | Interface |
| --- | --- |
| `distance3` | Compute pairwise L2 distance without storing the XYZ displacement tensor. The differentiable path uses PyTorch operations. |
| `select` | Screen FP32 neighbors for one frame. A return value of `None` requests the DeePMD reference path. Sparse ambiguous rows are repaired using the reference ordering. |
| `three_body` | Fuse table interpolation, type lookup, smooth weights and reduction for compressed `strip` inference with 40 neighbors and 32 output channels. |
| `concat_first` | Fuse the DPA-2.4-7M `concat` embedding's first affine layer and tanh for 40 neighbors and 32 output channels. |

### DPA4C-Plus Operators (Dynamic `N` / `E`, Strict FP32, AOTInductor `.pt2` Ready)

| Operator / API | Implementation | Purpose |
| --- | --- | --- |
| `dpa4c_neighbor_search` / `gpu_neighbor_search` | `gpu_neighbor_graph.hip` (`libgpu_neighbor_graph.so`) | GPU cell-list neighbor graph `(ii, jj, ss)` matching `vesin` 100% edge-for-edge (periodic triclinic & non-periodic). |
| `dpa4c_pair_table_folding` | `dpa4c_gemm_fusion.py` | Single-charge-state `OrderedPairFiLM` table folding: moves `[E, 688]×[688, 768]` + edge SwiGLU/tanh from `O(E)` edges to `O(T²)` species pairs. |
| `dpa4c_radial_swiglu` | `dpa4c_ops.hip` (`libdpa4c_ops.so`) | Zero-preactivation fused linear + SwiGLU Fwd/Bwd (`CPU`/`CUDA`/`Meta`/`Autograd`), eliminating `[E, 2H]` pre-activation storage. |
| `dpa4c_edge_film_mode_env` | `dpa4c_ops.hip` (`libdpa4c_ops.so`) | Fused pair-table gather + FiLM + radial mode dot + cutoff envelope Fwd/Bwd, paired with joint `[H, C+R]` projection to eliminate `[E, C, R]` materialization and narrow `N=4/K=4` GEMMs. |
| `dpa4c_aggregate_moments` | `dpa4c_ops.hip` (`libdpa4c_ops.so`) | Zero-concat O(E) counting-sort CSR moment reduction (arbitrary `dst`, zero host sync) + branch-free specialized Bwd for `(C=128, B=16, A=95)` with generic fallback. |
| `dpa4c_build_edge_graph` | `dpa4c_ops.hip` (`libdpa4c_ops.so`) | Single-kernel edge-vector calculation (`r_j - r_i + S @ box`, FP32/FP64, multi-frame & single-frame fast path) + bucketed guard padding (`edge_bucket_size`). |

## Build HIP Libraries (`gfx938`)

```bash
bash src/flag_gems/experimental_ops/deepmd/build_hip.sh /path/to/lib
```

This builds `libdistance3.so`, `libneighbor_fp32.so`, `libgpu_neighbor_graph.so`,
`libdpa4c_ops.so`, and (when DTK rocBLAS is available) `libhygon_mm_rocblas.so`
into `/path/to/lib`. Set `OFFLOAD_ARCH`, `DTK_DIR`, or `PYTHON` if needed.

## DPA4C-Plus Export & FlagOS Runtime Usage

### 1. Freeze `.pt` to Optimized AOTInductor `.pt2`

```bash
TORCHINDUCTOR_COMPILE_THREADS=1 \
DP_INTERFACE_PREC=high DP_TF32_INFER=0 DP_AMP_INFER=0 \
python3 -m flag_gems.experimental_ops.deepmd.dpa4c freeze \
  --lib-dir /path/to/lib \
  -c DPA4C-Plus-OMol25-100M.pt \
  -o graph_flaggems.pt2
```

### 2. Run Inference in FlagOS / DeePMD-kit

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

Or run the bundled FlagOS frozen-model benchmark/validation CLI (supports both `.pt2` and `.pth`, outputting `result.json` and `outputs.npz`):

```bash
python3 -m flag_gems.experimental_ops.deepmd.infer_frozen \
  --model graph_flaggems.pt2 \
  --input dpa4c-6912.npz \
  --output runs/dpa4c-flaggems \
  --deepmd-ops /path/to/lib \
  --trace
```

### Verified BW1101 Strict-FP32 Performance (DPA4C-Plus-OMol25-100M, AlMgCu 6,912 atoms)

| Configuration | Median Latency | Peak VRAM | vs BW1101 `.pt` | vs H100 `.pt2` |
| --- | ---: | ---: | ---: | ---: |
| BW1101 native `.pt` (`vesin-cpu`) | 163.85 ms | 11.82 GiB | 1.00x | 0.32x |
| BW1101 native `.pt2` (`vesin-cpu`) | 77.55 ms | 5.37 GiB | 2.11x | 0.68x |
| H100 native `.pt2` (`vesin-cpu`) | 52.64 ms | 5.37 GiB | 3.11x | 1.00x |
| **BW1101 FlagGems `.pt2` (`infer_frozen`)** | **28.95 ms** | **0.965 GiB** | **5.66x** | **1.82x** |

All 5 dynamic scales (2,048 / 4,096 / 5,120 / 6,912 / 8,192 atoms) pass strict FP32 accuracy (`rel_L2 < 7.5e-6` for E/F/V).

## DPA-2 Export & Runtime Usage

```bash
python src/flag_gems/experimental_ops/deepmd/prepare_deepmd.py /path/to/deepmd /path/to/adapters
```

```python
from flag_gems.experimental_ops.deepmd import register_ops

deepmd_ops = register_ops("/path/to/lib")
```


## DPA4C-Plus Eager Mode (`dpa4c_eager_context`, ≥ 80% ATen Coverage)

For strict Eager `.pt` inference where FlagGems overrides ATen kernels at runtime (`flag_gems.use_gems()`), use `dpa4c_eager_context` together with `audit_aten_coverage` (HIP Graph capture & replay is enabled by default via `enable_hip_graph=True`, while dispatch-mode audits pass through transparently to verify live ATen op coverage):

```python
from deepmd.infer import DeepPot
from flag_gems.experimental_ops.deepmd import audit_aten_coverage, dpa4c_eager_context

model = DeepPot("DPA4C-Plus-OMol25-100M-v20260820.pt", auto_batch_size=False)

with dpa4c_eager_context("/path/to/flaggems-lib"):  # enable_hip_graph=True by default
    cov = audit_aten_coverage(lambda: model.eval(*inputs))
    print(f"Pure ATen CUDA compute coverage: {cov['aten_coverage_pct']:.2f}%")
    energy, force, virial = model.eval(*inputs)
```

Key Hygon BW1101 (`gfx938:sramecc+:xnack-`) Eager optimizations included in this branch:
- `ops/sum.py`: 2D-grid `sum_dim_kernel_small_inner` (`K=1, N<=64`, `tl.int64` offsets, `grid_x <= 65535`) and `sum_dim_kernel_non_inner_tiled`.
- `ops/index_select.py`: coalesced `index_select_dim0_kernel` and `index_select_last_dim_kernel` avoiding `dim_compress` + transpose copies.
- `runtime/backend/_hygon/ops/index_add.py`: static `_index_add_last_dim_kernel`, `FLAGGEMS_SKIP_INDEX_SYNC`, and stream-capture-safe `_assert_index_in_bounds` across all paths enabling zero-sync `torch.cuda.CUDAGraph` capture while preserving in-kernel bounds masks.
- `dpa4c_eager.py`: bounded multi-signature `_HipGraphDispatcher` around `exported_module` (`enable_hip_graph=True`, `max_graph_signatures=8`), fast single-frame GPU `build_neighbor_graph_vesin` path with `dpa4c_build_edge_graph` + dynamic edge bucket alignment (`edge_bucket_size=4096`), bypassing HIP Graph replay automatically under `TorchDispatchMode` (`audit_aten_coverage`).
- `runtime/backend/_hygon/ops/sqrt.py`: IEEE round-to-nearest `tl.sqrt_rn` kernel avoiding approximate `v_sqrt_f32` drift.
- `runtime/backend/_hygon/ops/mul.py` & `ops/add.py`: `mul_1d_contig_kernel`, `add_1d_contig_kernel`, and generic tail-dim broadcast `add_bias_last_dim_kernel` (cutting `aten::add` Self CUDA from `2.74 ms` to `1.55 ms`).
- `runtime/backend/_hygon/ops/mm.py` & `ops/bmm.py`: general FP32 `hygon_rocblas_sgemm` (`libhygon_mm_rocblas.so`) fast path inside FlagGems `mm` / `mm_out` (`M * N * K >= 4,194,304`, supporting both row-major and transposed contiguous strides without extra copies + `_cuda_getCurrentBlasHandle()` cold-start BLAS initialization + HIP Graph capture-safe, with Triton `(64, 64, 32)` fallback), `other=0.0` peel/mask guards, and generic `bmm_small_strided_kernel` / `bmm_small_strided_dynk_kernel` (`batch >= 64, K <= 64, M*N <= 256`, cutting `aten::bmm` Self CUDA from `3.19 ms` to `0.74 ms`).
- `ops/linalg_inv_ex.py`: generic closed-form `[..., 3, 3]` Triton matrix inverse (internal FP64 arithmetic, LU fallback otherwise), covering `aten.linalg_inv_ex.default`.
- `runtime/backend/_hygon/__init__.py`: `CUSTOMIZED_UNUSED_OPS = ("concat", "concatenate")` so autograd flows through `aten::cat`.
- `dpa4c_ops.hip` Eager & neighbor-graph custom ops (`flag_gems_deepmd::*`):
  - `dpa4c_counting_sort_csr`: deterministic $O(E)$ GPU counting-sort + 3-kernel exclusive scan + bin stabilization replacing `aten::sort(stable=True)` + `searchsorted` in `build_edge_csr`.
  - `dpa4c_build_edge_graph`: fused single-kernel `edge_vec` + guard padding replacing ATen index/broadcast/concat ops in `neighbor_graph_from_ijs`.
  - `dpa4c_angular_basis`: fused real Cartesian spherical harmonics (`lmax <= 4`) with closed-form backward.
  - `dpa4c_cutoff_envelope`: fused $C^3$ quintic cutoff envelope and exact derivative.
  - `dpa4c_packed_l2_to_stf`: fused degree-2 packed-to-STF `3x3` conversion and backward.

### Verified 5-Scale Dynamic Results (AlMgCu Strict FP32 on BW1101)

Full breakdown, profiler tables, and MFU comparisons (with and without HIP Graph) are archived in [BENCHMARK_RESULTS.md](./BENCHMARK_RESULTS.md).

Standalone 6,912-atom `(6,6,6)` profile (`enable_hip_graph=False`, isolated fresh process):
- Native Eager `.pt` (GPU neighbor): `146.36–147.29 ms` median, `11.82–12.40 GiB` peak VRAM
- **Final FlagGems Eager (`enable_hip_graph=False`)**: **`52.51 ms`** standalone (`min 52.23 ms`; `54.84 ms` in 5-scale sweep, **`2.69x–2.79x`** vs BW1101 native GPU-nbor `.pt`, **`1.39x–1.45x`** faster than H100 native Eager `.pt`), **`Self CUDA = 26.83 ms`**, `Self CPU = 55.09 ms`, Pure ATen coverage **`399/438 = 91.10%`**

Sequential 5-scale dynamic sweep (`dpa4c_build_edge_graph`, `edge_bucket_size=4096`, `hygon_rocblas_sgemm`, `exclude=DEFAULT_EAGER_EXCLUDE`, `max_graph_signatures=8`):

| Supercell | Atoms | Native GPU-nbor `.pt` (ms) | Final Eager (`enable_hip_graph=False`, ms) | Final Eager + HIP Graph (`enable_hip_graph=True`, ms) | Peak VRAM No-Graph / Graph (GiB) | Pure ATen Cov | Force `rel_l2` vs Nat |
| --- | ---: | ---: | ---: | ---: | :---: | :---: | ---: |
| `(4, 4, 4)` | 2,048 | 40.33 | 48.25 (`min 47.90`) | **17.73** (`min 17.67`) | 1.38 / 1.23 | 91.10% (`399/438`) | `7.40e-06` / `7.43e-06` |
| `(8, 4, 4)` | 4,096 | 78.11 | 51.38 (`min 48.80`) | **23.74** (`min 23.63`) | 1.90 / 1.58 | 91.10% (`399/438`) | `7.48e-06` / `7.45e-06` |
| `(8, 5, 4)` | 5,120 | 99.21 | 51.27 (`min 50.76`) | **26.77** (`min 26.65`) | 2.16 / 1.75 | 91.10% (`399/438`) | `7.54e-06` / `7.52e-06` |
| `(6, 6, 6)` | 6,912 | 147.29 | 54.84 (`min 54.50`) | **29.53** (`min 29.39`) | 2.61 / 2.05 | 91.10% (`399/438`) | `7.36e-06` / `7.38e-06` |
| `(8, 8, 4)` | 8,192 | 182.01 | 56.56 (`min 56.13`) | **35.62** (`min 35.51`) | 2.94 / 2.28 | 91.10% (`399/438`) | `7.47e-06` / `7.46e-06` |

- **6,912-atom MFU** (`BW1101` strict FP32 SGEMM peak `40.71 TFLOPS`, native `F_ref = 485.018 GFLOPs`, folded `F_fold = 120.153 GFLOPs`):
  - **Without HIP Graph (`54.84 ms` / standalone `52.51 ms`)**: Equivalent MFU **`21.72%`** (`22.69%`), Actual Folded MFU **`5.38%`** (`5.62%`).
  - **With HIP Graph (`29.53 ms`)**: Equivalent MFU **`40.35%`**, Actual Folded MFU **`10.00%`** (**`4.97x`** speedup vs BW1101 native GPU-nbor `.pt`, **`2.58x`** faster than H100 native Eager `.pt` `76.19 ms`).
- **MD Edge-Jitter Bucket-Hit Verification** (`sigma = 0.05 A` coordinate perturbation across 5 frames on 6,912 atoms): real edge count fluctuates across `344,304–346,154`, all padded into bucket `348,160` (`edge_bucket_size=4096`) with **only 1 HIP Graph capture** (`captures = 1`, zero re-captures) and strict FP32 accuracy (`max rel_E = 1.28e-09`, `max rel_F = 2.33e-06`, `max rel_V = 5.11e-07` vs GPU-nbor native `.pt`).
