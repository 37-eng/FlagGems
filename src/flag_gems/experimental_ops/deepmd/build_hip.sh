#!/usr/bin/env bash
set -euo pipefail

sources=$(cd -- "$(dirname -- "$0")" && pwd)
out=${1:?usage: bash build_hip.sh OUTPUT_DIRECTORY}
arch=${OFFLOAD_ARCH:-gfx938}
python_bin=${PYTHON:-python3}

mkdir -p -- "$out"

# 1. DPA-2 standalone HIP kernels
hipcc -x hip -std=c++17 --offload-arch="$arch" -O3 -ffp-contract=off -shared -fPIC \
  "$sources/pair_distance.hip" -o "$out/libdistance3.so"
hipcc -x hip -std=c++17 --offload-arch="$arch" -O3 -ffp-contract=off -shared -fPIC \
  "$sources/neighbor_fp32.hip" -o "$out/libneighbor_fp32.so"

# 2. DPA4C GPU cell-list neighbor graph kernel
hipcc -x hip -std=c++17 --offload-arch="$arch" -O3 -shared -fPIC \
  "$sources/gpu_neighbor_graph.hip" -o "$out/libgpu_neighbor_graph.so"

# 3. DPA4C PyTorch C++ custom ops (flag_gems_deepmd::dpa4c_*)
py_inc=$("$python_bin" -c 'import sysconfig; print(sysconfig.get_path("include"))')
torch_dir=$("$python_bin" -c 'import os, torch; print(os.path.dirname(torch.__file__))')
cxx11_abi=$("$python_bin" -c 'import torch; print(int(torch._C._GLIBCXX_USE_CXX11_ABI))')

hipcc -x hip -std=c++17 --offload-arch="$arch" -O3 -shared -fPIC \
  -I"${torch_dir}/include" \
  -I"${torch_dir}/include/torch/csrc/api/include" \
  -I"${py_inc}" \
  -L"${torch_dir}/lib" \
  -Wl,-rpath,"${torch_dir}/lib" \
  -ltorch -ltorch_cpu -ltorch_hip -lc10 -lc10_hip \
  -D_GLIBCXX_USE_CXX11_ABI="${cxx11_abi}" \
  "$sources/dpa4c_ops.hip" -o "$out/libdpa4c_ops.so"

# 4. Hygon rocBLAS FP32 SGEMM bridge for FlagGems _hygon/ops/mm.py
dtk_dir=${DTK_DIR:-/opt/dtk}
if [ -f "${dtk_dir}/include/rocblas/rocblas.h" ] || [ -f "${dtk_dir}/rocblas/include/rocblas.h" ]; then
  rocblas_inc="${dtk_dir}/include"
  rocblas_lib="${dtk_dir}/lib"
  hipcc -x hip -std=c++17 --offload-arch="$arch" -O3 -shared -fPIC \
    -I"${rocblas_inc}" \
    -L"${rocblas_lib}" \
    -Wl,-rpath,"${rocblas_lib}" \
    -lrocblas \
    "$sources/hygon_mm_rocblas.hip" -o "$out/libhygon_mm_rocblas.so"
fi
