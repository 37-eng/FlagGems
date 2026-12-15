# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import ctypes
import logging
import os
from pathlib import Path

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils import triton_lang_extension as ext

logger = logging.getLogger(__name__)


@triton.jit
def prev_multiple_of(a, b):
    # the largest x<a that x%b ==0
    return tl.cdiv(a, b) * b - b


@libentry()
@triton.jit(do_not_specialize=["M", "N", "K"])
def mm_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    IS_FP64: tl.constexpr = False,
):
    pid = ext.program_id(0)

    # --------------------------
    # match naming: num_pid_m, num_pid_n
    # --------------------------
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)

    # reorder for L2
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    group_size_m = min(num_pid_m - group_id * GROUP_M, GROUP_M)

    pid_m = group_id * GROUP_M + (pid % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    # --------------------------
    # match naming: offs_am, offs_bn, offs_k
    # --------------------------
    offs_am = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_bn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    # contiguous aligned offsets (ram/rbn → offs_am/offs_bn)
    offs_am_cont = tl.max_contiguous(tl.multiple_of(offs_am % M, BLOCK_M), BLOCK_M)
    offs_bn_cont = tl.max_contiguous(tl.multiple_of(offs_bn % N, BLOCK_N), BLOCK_N)

    # previous K multiple
    # prev_k_mult = prev_multiple_of(K, BLOCK_K)
    prev_k_mult = tl.cdiv(K, BLOCK_K) * BLOCK_K - BLOCK_K

    # accumulator
    if IS_FP64:
        accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float64)
    else:
        accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    # --------------------------
    # main K loop
    # --------------------------
    for start_k in range(0, prev_k_mult, BLOCK_K):
        rk = start_k + offs_k

        a = tl.load(
            a_ptr + (offs_am_cont[:, None] * stride_am + rk[None, :] * stride_ak)
        )
        b = tl.load(
            b_ptr + (rk[:, None] * stride_bk + offs_bn_cont[None, :] * stride_bn)
        )

        if a.dtype != b.dtype:
            a = a.to(c_ptr.dtype.element_ty)
            b = b.to(c_ptr.dtype.element_ty)

        if IS_FP64:
            accumulator += tl.dot(a, b, out_dtype=tl.float64, allow_tf32=False)
        else:
            accumulator += tl.dot(a, b, out_dtype=tl.float32, allow_tf32=False)

    # --------------------------
    # loop peel
    # --------------------------
    rk = prev_k_mult + offs_k
    mask_k = rk < K

    if IS_FP64:
        a = tl.load(
            a_ptr + (offs_am_cont[:, None] * stride_am + rk[None, :] * stride_ak),
            mask=mask_k[None, :],
            other=0.0,
        )
        b = tl.load(
            b_ptr + (rk[:, None] * stride_bk + offs_bn_cont[None, :] * stride_bn),
            mask=mask_k[:, None],
            other=0.0,
        )
    else:
        a = tl.load(
            a_ptr + (offs_am_cont[:, None] * stride_am + rk[None, :] * stride_ak),
            mask=mask_k[None, :],
            other=0.0,
        )
        b = tl.load(
            b_ptr + (rk[:, None] * stride_bk + offs_bn_cont[None, :] * stride_bn),
            mask=mask_k[:, None],
            other=0.0,
        )

    if a.dtype != b.dtype:
        a = a.to(c_ptr.dtype.element_ty)
        b = b.to(c_ptr.dtype.element_ty)

    if IS_FP64:
        accumulator += tl.dot(a, b, out_dtype=tl.float64, allow_tf32=False)
    else:
        accumulator += tl.dot(a, b, out_dtype=tl.float32, allow_tf32=False)

    # cast to output dtype
    accumulator = accumulator.to(c_ptr.dtype.element_ty)

    # --------------------------
    # rematerialize offsets for store
    # (match naming: offs_cm, offs_cn)
    # --------------------------
    offs_cm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_cn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    c_ptr = c_ptr + (offs_cm[:, None] * stride_cm + offs_cn[None, :] * stride_cn)
    mask_store = (offs_cm < M)[:, None] & (offs_cn < N)[None, :]

    tl.store(c_ptr, accumulator, mask=mask_store)


_ordered_datatypes = [torch.float16, torch.bfloat16, torch.float32, torch.float64]


def get_higher_dtype(a, b):
    if a is b:
        return a

    assert a in _ordered_datatypes
    assert b in _ordered_datatypes

    for d in _ordered_datatypes:
        if a is d:
            return b
        if b is d:
            return a


_ROCBLAS_LIB = None


def _load_hygon_rocblas():
    global _ROCBLAS_LIB
    if _ROCBLAS_LIB is not None:
        return None if _ROCBLAS_LIB is False else _ROCBLAS_LIB
    if os.environ.get("FLAGGEMS_DISABLE_ROCBLAS_MM") == "1":
        _ROCBLAS_LIB = False
        return None
    candidates = []
    env_lib = os.environ.get("FLAGGEMS_HYGON_MM_LIB")
    if env_lib:
        candidates.append(Path(env_lib))
    dpa4c_lib = os.environ.get("FLAGGEMS_DPA4C_LIB")
    if dpa4c_lib:
        candidates.append(Path(dpa4c_lib).parent / "libhygon_mm_rocblas.so")
    candidates.append(
        Path(__file__).resolve().parents[3]
        / "experimental_ops"
        / "deepmd"
        / "libhygon_mm_rocblas.so"
    )
    for path in candidates:
        if path.is_file():
            try:
                # Ensure PyTorch's DTK/rocBLAS Tensile library lookup is initialized before
                # loading libhygon_mm_rocblas.so from outside /opt/dtk/lib.
                if torch.cuda.is_available():
                    torch.cuda.init()
                    if hasattr(torch._C, "_cuda_getCurrentBlasHandle"):
                        torch._C._cuda_getCurrentBlasHandle()
                lib = ctypes.CDLL(str(path))
                c_vp = ctypes.c_void_p
                c_i = ctypes.c_int
                lib.hygon_rocblas_sgemm.argtypes = [
                    c_vp, c_i, c_i, c_i, c_i, c_i, c_vp, c_i, c_vp, c_i, c_vp, c_i
                ]
                lib.hygon_rocblas_sgemm.restype = c_i
                _ROCBLAS_LIB = lib
                return lib
            except OSError:
                continue
    _ROCBLAS_LIB = False
    return None


def _try_rocblas_sgemm(a, b, out):
    if (
        a.dtype is not torch.float32
        or b.dtype is not torch.float32
        or out.dtype is not torch.float32
        or not (a.is_cuda and b.is_cuda and out.is_cuda)
    ):
        return False
    M, K = a.shape
    _, N = b.shape
    if M <= 0 or N <= 0 or K <= 0 or (M * N * K) < 4194304:
        return False
    if out.stride(1) != 1 or out.stride(0) < N:
        return False
    if a.stride(1) == 1 and a.stride(0) >= K:
        trans_a, lda = 0, a.stride(0)
    elif a.stride(0) == 1 and a.stride(1) >= M:
        trans_a, lda = 1, a.stride(1)
    else:
        return False
    if b.stride(1) == 1 and b.stride(0) >= N:
        trans_b, ldb = 0, b.stride(0)
    elif b.stride(0) == 1 and b.stride(1) >= K:
        trans_b, ldb = 1, b.stride(1)
    else:
        return False
    lib = _load_hygon_rocblas()
    if lib is None:
        return False
    with torch_device_fn.device(a.device):
        stream_ptr = torch.cuda.current_stream(a.device).cuda_stream
        rc = lib.hygon_rocblas_sgemm(
            ctypes.c_void_p(stream_ptr),
            trans_a,
            trans_b,
            M,
            N,
            K,
            ctypes.c_void_p(a.data_ptr()),
            lda,
            ctypes.c_void_p(b.data_ptr()),
            ldb,
            ctypes.c_void_p(out.data_ptr()),
            out.stride(0),
        )
    return rc == 0


def _mm_tile_config(M, N, K):
    block_k = 16 if K <= 16 else 32
    return (64, 64, block_k, 8, 1, 4)


def mm(a, b):
    logger.debug("GEMS_HYGON MM")
    device = a.device
    # handle non-contiguous inputs if necessary
    if a.stride(0) > 1 and a.stride(1) > 1:
        a = a.contiguous()
    if b.stride(0) > 1 and b.stride(1) > 1:
        b = b.contiguous()
    # checks constraints
    assert a.shape[1] == b.shape[0], "incompatible dimensions"
    M, K = a.shape
    _, N = b.shape
    # allocates output
    c_dtype = get_higher_dtype(a.dtype, b.dtype)
    c = torch.empty((M, N), device=device, dtype=c_dtype)
    if _try_rocblas_sgemm(a, b, c):
        return c
    bm, bn, bk, gm, stages, warps = _mm_tile_config(M, N, K)
    # launch kernel
    grid = lambda META: (
        triton.cdiv(M, META["BLOCK_M"]) * triton.cdiv(N, META["BLOCK_N"]),
    )
    with torch_device_fn.device(a.device):
        mm_kernel[grid](
            a,
            b,
            c,
            M,
            N,
            K,
            a.stride(0),
            a.stride(1),
            b.stride(0),
            b.stride(1),
            c.stride(0),
            c.stride(1),
            BLOCK_M=bm,
            BLOCK_N=bn,
            BLOCK_K=bk,
            GROUP_M=gm,
            num_stages=stages,
            num_warps=warps,
            num_ldmatrixes=0,
            IS_FP64=a.dtype == torch.float64,
        )
    return c


def mm_out(a, b, *, out):
    logger.debug("GEMS_HYGON MM_OUT")
    # handle non-contiguous inputs if necessary
    if a.stride(0) > 1 and a.stride(1) > 1:
        a = a.contiguous()
    if b.stride(0) > 1 and b.stride(1) > 1:
        b = b.contiguous()
    # checks constraints
    assert a.shape[1] == b.shape[0], "incompatible dimensions"
    M, K = a.shape
    _, N = b.shape
    # allocates output
    c = out
    if _try_rocblas_sgemm(a, b, c):
        return c
    bm, bn, bk, gm, stages, warps = _mm_tile_config(M, N, K)
    # launch kernel
    grid = lambda META: (
        triton.cdiv(M, META["BLOCK_M"]) * triton.cdiv(N, META["BLOCK_N"]),
    )
    with torch_device_fn.device(a.device):
        mm_kernel[grid](
            a,
            b,
            c,
            M,
            N,
            K,
            a.stride(0),
            a.stride(1),
            b.stride(0),
            b.stride(1),
            c.stride(0),
            c.stride(1),
            BLOCK_M=bm,
            BLOCK_N=bn,
            BLOCK_K=bk,
            GROUP_M=gm,
            num_stages=stages,
            num_warps=warps,
            num_ldmatrixes=0,
            IS_FP64=a.dtype == torch.float64,
        )
    return c
