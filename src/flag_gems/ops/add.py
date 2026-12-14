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

import logging

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry, pointwise_dynamic
from flag_gems.utils import triton_lang_extension as ext
from flag_gems.utils.pointwise_dynamic import ComplexMode

logger = logging.getLogger(__name__)


@libentry()
@triton.jit
def add_1d_contig_kernel(
    a_ptr,
    b_ptr,
    out_ptr,
    N,
    alpha,
    GRID_X,
    HAS_ALPHA: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    block_id = ext.program_id(1).to(tl.int64) * GRID_X + ext.program_id(0).to(tl.int64)
    offsets = block_id * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE).to(tl.int64)
    mask = offsets < N
    a = tl.load(a_ptr + offsets, mask=mask, other=0)
    b = tl.load(b_ptr + offsets, mask=mask, other=0)
    res = (a + b * alpha) if HAS_ALPHA else (a + b)
    tl.store(out_ptr + offsets, res, mask=mask)


@libentry()
@triton.jit
def add_bias_last_dim_kernel(
    a_ptr,
    b_ptr,
    out_ptr,
    M,
    N,
    alpha,
    GRID_X,
    HAS_ALPHA: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row_block = ext.program_id(1).to(tl.int64) * GRID_X + ext.program_id(0).to(tl.int64)
    offs_m = row_block * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
    offs_n = tl.arange(0, BLOCK_N).to(tl.int64)
    mask_n = offs_n < N
    b = tl.load(b_ptr + offs_n, mask=mask_n, other=0)
    if HAS_ALPHA:
        b = b * alpha
    mask = (offs_m[:, None] < M) & mask_n[None, :]
    ptrs = offs_m[:, None] * N + offs_n[None, :]
    a = tl.load(a_ptr + ptrs, mask=mask, other=0)
    tl.store(out_ptr + ptrs, a + b[None, :], mask=mask)


def _can_use_add_bias_last_dim(A, B):
    return (
        isinstance(A, torch.Tensor)
        and isinstance(B, torch.Tensor)
        and A.device == B.device
        and A.dtype == B.dtype
        and A.dtype in (torch.float32, torch.float16, torch.bfloat16)
        and A.is_contiguous()
        and B.is_contiguous()
        and A.ndim >= 2
        and B.ndim == 1
        and A.shape[-1] == B.shape[0]
        and 1 < B.shape[0] <= 2048
        and A.numel() >= 4096
    )


def _launch_add_bias_last_dim(A, B, out, alpha):
    D = A.shape[-1]
    M = A.numel() // D
    block_n = max(32, triton.next_power_of_2(D))
    block_m = 8 if block_n <= 256 else (4 if block_n <= 512 else 2)
    num_warps = 8 if (block_m * block_n) >= 1024 else 4
    num_blocks = triton.cdiv(M, block_m)
    grid_x = min(num_blocks, 65535)
    grid_y = triton.cdiv(num_blocks, grid_x)
    with torch_device_fn.device(A.device):
        add_bias_last_dim_kernel[(grid_x, grid_y, 1)](
            A,
            B,
            out,
            M,
            D,
            alpha,
            grid_x,
            HAS_ALPHA=(alpha != 1),
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            num_warps=num_warps,
        )


def _can_use_add_1d_contig(A, B):
    return (
        isinstance(A, torch.Tensor)
        and isinstance(B, torch.Tensor)
        and A.device == B.device
        and A.shape == B.shape
        and A.dtype == B.dtype
        and A.dtype in (torch.float32, torch.float16, torch.bfloat16)
        and A.is_contiguous()
        and B.is_contiguous()
        and A.numel() >= 4096
    )


@pointwise_dynamic(is_tensor=[True, True, False], promotion_methods=[(0, 1, "DEFAULT")])
@triton.jit
def add_func(x, y, alpha):
    return x + y * alpha


@pointwise_dynamic(
    is_tensor=[True, False, False], promotion_methods=[(0, 1, "DEFAULT")]
)
@triton.jit
def add_func_tensor_scalar(x, y, alpha):
    return x + y * alpha


@pointwise_dynamic(
    is_tensor=[False, True, False], promotion_methods=[(0, 1, "DEFAULT")]
)
@triton.jit
def add_func_scalar_tensor(x, y, alpha):
    return x + y * alpha


# Register complex support (elementwise)
add_func.register_complex(mode=ComplexMode.ELEMENTWISE)
add_func_tensor_scalar.register_complex(
    mode=ComplexMode.ELEMENTWISE, tensorize_scalars=True, fallback_target=add_func
)
add_func_scalar_tensor.register_complex(
    mode=ComplexMode.ELEMENTWISE, tensorize_scalars=True, fallback_target=add_func
)


def add(A, B, *, alpha=1):
    logger.debug("GEMS ADD")
    A_is_complex = (isinstance(A, torch.Tensor) and A.is_complex()) or isinstance(
        A, complex
    )
    B_is_complex = (isinstance(B, torch.Tensor) and B.is_complex()) or isinstance(
        B, complex
    )
    if A_is_complex or B_is_complex:
        if A_is_complex and B_is_complex:
            Ar = torch.view_as_real(A)
            Br = torch.view_as_real(B)
            common_dtype = torch.promote_types(Ar.dtype, Br.dtype)
            Ar, Br = Ar.to(common_dtype), Br.to(common_dtype)
            out_real = add_func(Ar, Br, alpha)
            return torch.view_as_complex(out_real).to(torch.result_type(A, B))
        elif A_is_complex and not B_is_complex:
            Ar = torch.view_as_real(A)
            if isinstance(B, torch.Tensor):
                Br = torch.view_as_real(B.to(A.dtype))
            else:
                # B is a real scalar; construct its real view directly to avoid
                # creating a complex-dtype tensor (unsupported by Triton kernels)
                scalar_real = torch.tensor(
                    [float(B), 0.0], dtype=Ar.dtype, device=Ar.device
                )
                Br = scalar_real.broadcast_to(Ar.shape)
            common_dtype = torch.promote_types(Ar.dtype, Br.dtype)
            Ar, Br = Ar.to(common_dtype), Br.to(common_dtype)
            out_real = add_func(Ar, Br, alpha)
            return torch.view_as_complex(out_real).to(torch.result_type(A, B))
        else:
            Br = torch.view_as_real(B)
            if isinstance(A, torch.Tensor):
                Ar = torch.view_as_real(A.to(B.dtype))
            else:
                # A is a real scalar; construct its real view directly to avoid
                # creating a complex-dtype tensor (unsupported by Triton kernels)
                scalar_real = torch.tensor(
                    [float(A), 0.0], dtype=Br.dtype, device=Br.device
                )
                Ar = scalar_real.broadcast_to(Br.shape)
            common_dtype = torch.promote_types(Ar.dtype, Br.dtype)
            Ar, Br = Ar.to(common_dtype), Br.to(common_dtype)
            out_real = add_func(Ar, Br, alpha)
            return torch.view_as_complex(out_real).to(torch.result_type(A, B))
    elif isinstance(A, torch.Tensor) and isinstance(B, torch.Tensor):
        if B.device != A.device:
            B = B.to(A.device)
        if _can_use_add_1d_contig(A, B):
            out = torch.empty_like(A)
            N = A.numel()
            block = 1024
            num_blocks = triton.cdiv(N, block)
            grid_x = min(num_blocks, 65535)
            grid_y = triton.cdiv(num_blocks, grid_x)
            with torch_device_fn.device(A.device):
                add_1d_contig_kernel[(grid_x, grid_y, 1)](
                    A,
                    B,
                    out,
                    N,
                    alpha,
                    grid_x,
                    HAS_ALPHA=(alpha != 1),
                    BLOCK_SIZE=block,
                    num_warps=8,
                )
            return out
        if _can_use_add_bias_last_dim(A, B):
            out = torch.empty_like(A)
            _launch_add_bias_last_dim(A, B, out, alpha)
            return out
        return add_func(A, B, alpha)
    elif isinstance(A, torch.Tensor):
        return add_func_tensor_scalar(A, B, alpha)
    elif isinstance(B, torch.Tensor):
        return add_func_scalar_tensor(A, B, alpha)
    else:
        return torch.tensor(A + B * alpha)


def add_(A, B, *, alpha=1):
    logger.debug("GEMS ADD_")
    if isinstance(A, torch.Tensor) and isinstance(B, torch.Tensor):
        if B.device != A.device:
            B = B.to(A.device)
        if _can_use_add_1d_contig(A, B):
            N = A.numel()
            block = 1024
            num_blocks = triton.cdiv(N, block)
            grid_x = min(num_blocks, 65535)
            grid_y = triton.cdiv(num_blocks, grid_x)
            with torch_device_fn.device(A.device):
                add_1d_contig_kernel[(grid_x, grid_y, 1)](
                    A,
                    B,
                    A,
                    N,
                    alpha,
                    grid_x,
                    HAS_ALPHA=(alpha != 1),
                    BLOCK_SIZE=block,
                    num_warps=8,
                )
            return A
        if _can_use_add_bias_last_dim(A, B):
            _launch_add_bias_last_dim(A, B, A, alpha)
            return A
        return add_func(A, B, alpha, out0=A)
    elif isinstance(A, torch.Tensor):
        return add_func_tensor_scalar(A, B, alpha, out0=A)
    # elif isinstance(B, torch.Tensor):
    #     return add_func_scalar_tensor(A, B, alpha, out0=A)
    else:
        raise ValueError("Unreachable.")
