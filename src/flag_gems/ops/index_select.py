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

from flag_gems import runtime
from flag_gems.utils import dim_compress, libentry
from flag_gems.utils import triton_lang_extension as ext

logger = logging.getLogger(__name__)


@libentry()
@triton.heuristics(runtime.get_heuristic_config("index_select"))
@triton.jit
def index_select_kernel(
    inp, out, M, N, index, index_len, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr
):
    pid_x = ext.program_id(axis=0).to(tl.int64)
    pid_y = ext.program_id(axis=1).to(tl.int64)
    rows_offsets = pid_x * BLOCK_M + tl.arange(0, BLOCK_M)[:, None].to(tl.int64)
    rows_mask = rows_offsets < M
    cols_offsets = pid_y * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)

    out_mask = rows_mask & (cols_offsets < index_len)

    indices = tl.load(index + cols_offsets, mask=(cols_offsets < index_len), other=0).to(tl.int64)
    valid_lower_bound = indices >= 0
    valid_upper_bound = indices < N
    index_valid_mask = valid_lower_bound & valid_upper_bound

    inp_off = rows_offsets * N + indices[None, :]
    out_off = rows_offsets * index_len + cols_offsets[None, :]

    final_mask = out_mask & index_valid_mask
    selected = tl.load(inp + inp_off, mask=final_mask, other=0.0)
    tl.store(out + out_off, selected, mask=final_mask)


@libentry()
@triton.jit
def index_select_dim0_kernel(
    inp,
    out,
    index,
    index_len,
    N,
    D,
    GRID_X,
    GRID_D,
    BLOCK_M: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    block_id = ext.program_id(1).to(tl.int64) * GRID_X + ext.program_id(0).to(tl.int64)
    pid_m = block_id // GRID_D
    pid_d = block_id % GRID_D

    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
    row_mask = rows < index_len
    cols = pid_d * BLOCK_D + tl.arange(0, BLOCK_D).to(tl.int64)
    col_mask = cols < D

    idx = tl.load(index + rows, mask=row_mask, other=0).to(tl.int64)
    valid = row_mask & (idx >= 0) & (idx < N)
    mask = valid[:, None] & col_mask[None, :]

    inp_off = idx[:, None] * D + cols[None, :]
    out_off = rows[:, None] * D + cols[None, :]
    vals = tl.load(inp + inp_off, mask=mask, other=0.0)
    tl.store(out + out_off, vals, mask=row_mask[:, None] & col_mask[None, :])


@libentry()
@triton.jit
def index_select_last_dim_kernel(
    inp,
    out,
    M,
    N,
    index,
    index_len,
    GRID_X,
    GRID_N,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    block_id = ext.program_id(1).to(tl.int64) * GRID_X + ext.program_id(0).to(tl.int64)
    pid_m = block_id // GRID_N
    pid_n = block_id % GRID_N

    rows_offsets = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)[:, None].to(tl.int64)
    rows_mask = rows_offsets < M
    cols_offsets = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
    cols_mask = cols_offsets < index_len

    indices = tl.load(index + cols_offsets, mask=cols_mask, other=0).to(tl.int64)
    index_valid_mask = (indices >= 0) & (indices < N)
    final_mask = rows_mask & cols_mask[None, :] & index_valid_mask[None, :]

    inp_off = rows_offsets * N + indices[None, :]
    out_off = rows_offsets * index_len + cols_offsets[None, :]
    selected = tl.load(inp + inp_off, mask=final_mask, other=0.0)
    tl.store(out + out_off, selected, mask=final_mask)


def index_select(inp, dim, index):
    logger.debug("GEMS INDEX SELECT")
    assert dim >= -inp.ndim and dim < inp.ndim, "Invalid dim"
    assert index.ndim <= 1, "Index should have dimension 1 or 0"

    if index.ndim == 0:
        index = index.unsqueeze(0)
    dim = dim % inp.ndim
    inp_shape = list(inp.shape)
    index_len = index.numel()

    if dim == 0:
        inp_c = inp.contiguous()
        N = inp_shape[0]
        D = inp_c.numel() // max(N, 1)
        out_shape = [index_len] + inp_shape[1:]
        out = torch.empty(out_shape, dtype=inp.dtype, device=inp.device)
        if index_len == 0 or D == 0:
            return out
        index_c = index.contiguous()
        block_d = min(256, max(16, triton.next_power_of_2(D)))
        block_m = 32 if block_d <= 16 else (16 if block_d <= 64 else 8)
        grid_m = triton.cdiv(index_len, block_m)
        grid_d = triton.cdiv(D, block_d)
        total_blocks = grid_m * grid_d
        grid_x = min(total_blocks, 65535)
        grid_y = triton.cdiv(total_blocks, grid_x)
        index_select_dim0_kernel[(grid_x, grid_y, 1)](
            inp_c,
            out,
            index_c,
            index_len,
            N,
            D,
            grid_x,
            grid_d,
            BLOCK_M=block_m,
            BLOCK_D=block_d,
        )
        return out

    # with dim_compress
    inp = dim_compress(inp, dim)
    N = inp_shape[dim]
    M = inp.numel() // N
    out_shape = list(inp.shape)
    out_shape[inp.ndim - 1] = index_len
    out = torch.empty(out_shape, dtype=inp.dtype, device=inp.device)

    if dim == inp.ndim - 1 and index_len > 0 and M > 0:
        index_c = index.contiguous()
        block_n = min(128, max(16, triton.next_power_of_2(index_len)))
        block_m = 32 if block_n <= 64 else 16
        grid_m = triton.cdiv(M, block_m)
        grid_n = triton.cdiv(index_len, block_n)
        total_blocks = grid_m * grid_n
        grid_x = min(total_blocks, 65535)
        grid_y = triton.cdiv(total_blocks, grid_x)
        index_select_last_dim_kernel[(grid_x, grid_y, 1)](
            inp,
            out,
            M,
            N,
            index_c,
            index_len,
            grid_x,
            grid_n,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
        )
        return out

    grid = lambda meta: (
        triton.cdiv(M, meta["BLOCK_M"]),
        triton.cdiv(index_len, meta["BLOCK_N"]),
    )
    index_select_kernel[grid](inp, out, M, N, index, index_len)
    if dim != out.ndim - 1:
        order = [i for i in range(out.ndim - 1)]
        order.insert(dim, out.ndim - 1)
        out = out.permute(order).contiguous()
        return out.reshape(out.shape)
    else:
        return out
