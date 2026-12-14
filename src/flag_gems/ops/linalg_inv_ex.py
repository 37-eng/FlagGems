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
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)


@libentry()
@triton.jit
def linalg_inv_ex_3x3_kernel(
    input_ptr,
    output_ptr,
    info_ptr,
    batch_size,
    BLOCK_SIZE: tl.constexpr,
    IS_FP32: tl.constexpr,
):
    batch_offset = tl.program_id(0).to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = batch_offset < batch_size
    matrix_offset = batch_offset * 9

    a00 = tl.load(input_ptr + matrix_offset + 0, mask=mask, other=0.0).to(tl.float64)
    a01 = tl.load(input_ptr + matrix_offset + 1, mask=mask, other=0.0).to(tl.float64)
    a02 = tl.load(input_ptr + matrix_offset + 2, mask=mask, other=0.0).to(tl.float64)
    a10 = tl.load(input_ptr + matrix_offset + 3, mask=mask, other=0.0).to(tl.float64)
    a11 = tl.load(input_ptr + matrix_offset + 4, mask=mask, other=0.0).to(tl.float64)
    a12 = tl.load(input_ptr + matrix_offset + 5, mask=mask, other=0.0).to(tl.float64)
    a20 = tl.load(input_ptr + matrix_offset + 6, mask=mask, other=0.0).to(tl.float64)
    a21 = tl.load(input_ptr + matrix_offset + 7, mask=mask, other=0.0).to(tl.float64)
    a22 = tl.load(input_ptr + matrix_offset + 8, mask=mask, other=0.0).to(tl.float64)

    adj00 = a11 * a22 - a12 * a21
    adj01 = a02 * a21 - a01 * a22
    adj02 = a01 * a12 - a02 * a11
    adj10 = a12 * a20 - a10 * a22
    adj11 = a00 * a22 - a02 * a20
    adj12 = a02 * a10 - a00 * a12
    adj20 = a10 * a21 - a11 * a20
    adj21 = a01 * a20 - a00 * a21
    adj22 = a00 * a11 - a01 * a10

    determinant = a00 * adj00 + a01 * adj10 + a02 * adj20
    inv_det = 1.0 / determinant
    out_dtype = tl.float32 if IS_FP32 else tl.float64

    tl.store(output_ptr + matrix_offset + 0, (adj00 * inv_det).to(out_dtype), mask=mask)
    tl.store(output_ptr + matrix_offset + 1, (adj01 * inv_det).to(out_dtype), mask=mask)
    tl.store(output_ptr + matrix_offset + 2, (adj02 * inv_det).to(out_dtype), mask=mask)
    tl.store(output_ptr + matrix_offset + 3, (adj10 * inv_det).to(out_dtype), mask=mask)
    tl.store(output_ptr + matrix_offset + 4, (adj11 * inv_det).to(out_dtype), mask=mask)
    tl.store(output_ptr + matrix_offset + 5, (adj12 * inv_det).to(out_dtype), mask=mask)
    tl.store(output_ptr + matrix_offset + 6, (adj20 * inv_det).to(out_dtype), mask=mask)
    tl.store(output_ptr + matrix_offset + 7, (adj21 * inv_det).to(out_dtype), mask=mask)
    tl.store(output_ptr + matrix_offset + 8, (adj22 * inv_det).to(out_dtype), mask=mask)

    tl.store(info_ptr + batch_offset, tl.where(determinant == 0.0, 1, 0).to(tl.int32), mask=mask)


def _linalg_inv_ex_fallback(A, check_errors):
    lu, pivots, info = torch.linalg.lu_factor_ex(A, check_errors=check_errors)
    matrix_size = A.shape[-1]
    identity = torch.eye(matrix_size, dtype=A.dtype, device=A.device)
    identity = identity.expand(A.shape[:-2] + (matrix_size, matrix_size))
    inverse = torch.linalg.lu_solve(lu, pivots, identity)
    return inverse, info


def linalg_inv_ex(A, *, check_errors=False):
    logger.debug("GEMS LINALG_INV_EX")

    use_3x3_kernel = (
        A.ndim >= 2
        and A.shape[-2:] == (3, 3)
        and A.dtype in (torch.float32, torch.float64)
        and not check_errors
    )
    if not use_3x3_kernel:
        return _linalg_inv_ex_fallback(A, check_errors)

    inp = A.contiguous()
    out = torch.empty_like(inp)
    info = torch.empty(A.shape[:-2], dtype=torch.int32, device=A.device)
    batch_size = A.numel() // 9
    if batch_size == 0:
        return out, info

    grid = (triton.cdiv(batch_size, 64),)
    with torch_device_fn.device(A.device):
        linalg_inv_ex_3x3_kernel[grid](
            inp,
            out,
            info,
            batch_size,
            BLOCK_SIZE=64,
            IS_FP32=A.dtype == torch.float32,
            num_warps=4,
        )
    return out, info
