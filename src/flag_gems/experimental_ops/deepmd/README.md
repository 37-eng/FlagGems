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

## Build HIP Libraries (`gfx938`)

```bash
bash src/flag_gems/experimental_ops/deepmd/build_hip.sh /path/to/lib
```

This builds `libdistance3.so`, `libneighbor_fp32.so`, `libgpu_neighbor_graph.so`, and
`libdpa4c_ops.so` into `/path/to/lib`. Set `OFFLOAD_ARCH` or `PYTHON` if needed.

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
