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
def mul_1d_contig_kernel(
    a_ptr,
    b_ptr,
    out_ptr,
    N,
    GRID_X,
    BLOCK_SIZE: tl.constexpr,
):
    block_id = ext.program_id(1).to(tl.int64) * GRID_X + ext.program_id(0).to(tl.int64)
    offsets = block_id * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE).to(tl.int64)
    mask = offsets < N
    a = tl.load(a_ptr + offsets, mask=mask, other=0)
    b = tl.load(b_ptr + offsets, mask=mask, other=0)
    tl.store(out_ptr + offsets, a * b, mask=mask)


def _can_use_mul_1d_contig(A, B):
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


@pointwise_dynamic(promotion_methods=[(0, 1, "DEFAULT")])
@triton.jit
def mul_func(x, y):
    return x * y


@pointwise_dynamic(is_tensor=[True, False], promotion_methods=[(0, 1, "DEFAULT")])
@triton.jit
def mul_func_scalar(x, y):
    return x * y


@pointwise_dynamic(
    is_tensor=[True, True, True, True],  # ar, ai, br, bi
    num_outputs=2,
    promotion_methods=[(0, 1, 2, 3, "DEFAULT"), (0, 1, 2, 3, "DEFAULT")],
)
@triton.jit
def mul_complex_kernel(ar, ai, br, bi):
    ar = ar.to(tl.float32)
    ai = ai.to(tl.float32)
    br = br.to(tl.float32)
    bi = bi.to(tl.float32)
    real = ar * br - ai * bi
    imag = ar * bi + ai * br
    return real, imag


# Register complex support
mul_func.register_complex(mode=ComplexMode.CROSS, cross_kernel=mul_complex_kernel)
mul_func_scalar.register_complex(
    mode=ComplexMode.CROSS, tensorize_scalars=True, fallback_target=mul_func
)


def mul(A, B):
    logger.debug("GEMS_HYGON MUL")
    if _can_use_mul_1d_contig(A, B):
        out = torch.empty_like(A)
        N = A.numel()
        block = 1024
        num_blocks = triton.cdiv(N, block)
        grid_x = min(num_blocks, 65535)
        grid_y = triton.cdiv(num_blocks, grid_x)
        with torch_device_fn.device(A.device):
            mul_1d_contig_kernel[(grid_x, grid_y, 1)](
                A, B, out, N, grid_x, BLOCK_SIZE=block, num_warps=8
            )
        return out
    if isinstance(A, torch.Tensor) and isinstance(B, torch.Tensor):
        return mul_func(A, B)
    elif isinstance(A, torch.Tensor):
        return mul_func_scalar(A, B)
    elif isinstance(B, torch.Tensor):
        return mul_func_scalar(B, A)
    else:
        # Both scalar
        return torch.tensor(A * B)


def mul_(A, B):
    logger.debug("GEMS_HYGON MUL_")
    if isinstance(B, torch.Tensor):
        return mul_func(A, B, out0=A)
    else:
        return mul_func_scalar(A, B, out0=A)
