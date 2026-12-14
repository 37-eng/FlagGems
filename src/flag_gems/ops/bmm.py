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
from flag_gems.ops._hygon_deepmd import bmm_config, is_gfx938
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry, libtuner
from flag_gems.utils import triton_lang_extension as ext

logger = logging.getLogger(__name__)


@triton.jit
def bmm_kernel(
    A,
    B,
    O,
    M,
    N,
    K,
    stride_ab,
    stride_am,
    stride_ak,
    stride_bb,
    stride_bk,
    stride_bn,
    stride_ob,
    stride_om,
    stride_on,
    TILE_M: tl.constexpr,
    TILE_N: tl.constexpr,
    TILE_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    DIVISIBLE_M: tl.constexpr,
    DIVISIBLE_N: tl.constexpr,
    DIVISIBLE_K: tl.constexpr,
    IS_FP64: tl.constexpr = False,
):
    # batch offsets
    pid_b = ext.program_id(2)
    A += pid_b * stride_ab
    B += pid_b * stride_bb
    O += pid_b * stride_ob

    pidx = ext.program_id(0)
    pidy = ext.program_id(1)

    if GROUP_M == 1:
        pid_m, pid_n = pidx, pidy
    else:
        # reorder CTAs
        gridx = ext.num_programs(0)
        gridy = ext.num_programs(1)
        pid = pidx + pidy * gridx

        num_CTA_per_group = gridy * GROUP_M

        group_id = pid // num_CTA_per_group
        inner_group_id = pid % num_CTA_per_group
        GROUP_SIZE = tl.where(
            (group_id * GROUP_M + GROUP_M) > gridx, gridx % GROUP_M, GROUP_M
        )
        pid_m = group_id * GROUP_M + inner_group_id % GROUP_SIZE
        pid_n = inner_group_id // GROUP_SIZE

    offs_m = pid_m * TILE_M + tl.arange(0, TILE_M)
    offs_n = pid_n * TILE_N + tl.arange(0, TILE_N)
    offs_k = tl.arange(0, TILE_K)

    if not DIVISIBLE_M:
        mask_m = offs_m < M
    if not DIVISIBLE_N:
        mask_n = offs_n < N

    a_ptrs = A + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = B + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn
    o_ptrs = O + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on

    num_iters = tl.cdiv(K, TILE_K)
    if IS_FP64:
        o = tl.zeros((TILE_M, TILE_N), dtype=tl.float64)
    else:
        o = tl.zeros((TILE_M, TILE_N), dtype=tl.float32)
    for _ in range(num_iters):
        if DIVISIBLE_K:
            if DIVISIBLE_M:
                mask_a = None
            else:
                mask_a = mask_m[:, None]
            if DIVISIBLE_N:
                mask_b = None
            else:
                mask_b = mask_n[None, :]
        else:
            mask_k = offs_k < K
            if DIVISIBLE_M:
                mask_a = mask_k[None, :]
            else:
                mask_a = mask_m[:, None] & mask_k[None, :]
            if DIVISIBLE_N:
                mask_b = mask_k[:, None]
            else:
                mask_b = mask_k[:, None] & mask_n[None, :]

        a = (
            tl.load(a_ptrs)
            if (DIVISIBLE_K and DIVISIBLE_M)
            else tl.load(a_ptrs, mask_a, other=0.0)
        )
        b = (
            tl.load(b_ptrs)
            if (DIVISIBLE_K and DIVISIBLE_N)
            else tl.load(b_ptrs, mask_b, other=0.0)
        )

        offs_k += TILE_K
        a_ptrs += TILE_K * stride_ak
        b_ptrs += TILE_K * stride_bk

        o += tl.dot(a, b, allow_tf32=False)

    if DIVISIBLE_M and DIVISIBLE_N:
        mask_c = None
    elif DIVISIBLE_M and not DIVISIBLE_N:
        mask_c = mask_n[None, :]
    elif not DIVISIBLE_M and DIVISIBLE_N:
        mask_c = mask_m[:, None]
    else:
        mask_c = mask_m[:, None] & mask_n[None, :]
    tl.store(o_ptrs, o, mask_c)


_fixed_bmm_kernel = bmm_kernel
bmm_kernel = libentry()(libtuner(
    configs=runtime.get_tuned_config("bmm"),
    key=["M", "N", "K", "stride_am", "stride_bk"],
    strategy=["log", "log", "log", "align32", "align32"],
    flagtune_op_name="bmm",
    flagtune_expand_op_name="bmm",
    flagtune_pre_hook=None,
)(triton.heuristics(runtime.get_heuristic_config("bmm"))(_fixed_bmm_kernel)))


@libentry()
@triton.jit
def bmm_small_strided_kernel(
    A,
    B,
    O,
    total,
    mn,
    N,
    K: tl.constexpr,
    stride_ab,
    stride_am,
    stride_ak,
    stride_bb,
    stride_bk,
    stride_bn,
    stride_ob,
    stride_om,
    stride_on,
    BLOCK_SIZE: tl.constexpr,
    IS_FP64: tl.constexpr,
):
    offs = tl.program_id(0).to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total

    b_idx = offs // mn
    rem = offs - b_idx * mn
    m_idx = rem // N
    n_idx = rem - m_idx * N

    a_base = b_idx * stride_ab + m_idx * stride_am
    b_base = b_idx * stride_bb + n_idx * stride_bn

    acc_dtype = tl.float64 if IS_FP64 else tl.float32
    acc = tl.zeros((BLOCK_SIZE,), dtype=acc_dtype)
    for k in tl.static_range(K):
        a_val = tl.load(A + a_base + k * stride_ak, mask=mask, other=0.0)
        b_val = tl.load(B + b_base + k * stride_bk, mask=mask, other=0.0)
        acc += a_val.to(acc_dtype) * b_val.to(acc_dtype)

    o_ptrs = O + b_idx * stride_ob + m_idx * stride_om + n_idx * stride_on
    tl.store(o_ptrs, acc.to(O.dtype.element_ty), mask=mask)


@libentry()
@triton.jit
def bmm_small_strided_dynk_kernel(
    A,
    B,
    O,
    total,
    mn,
    N,
    K,
    stride_ab,
    stride_am,
    stride_ak,
    stride_bb,
    stride_bk,
    stride_bn,
    stride_ob,
    stride_om,
    stride_on,
    BLOCK_SIZE: tl.constexpr,
    IS_FP64: tl.constexpr,
):
    offs = tl.program_id(0).to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total

    b_idx = offs // mn
    rem = offs - b_idx * mn
    m_idx = rem // N
    n_idx = rem - m_idx * N

    a_base = b_idx * stride_ab + m_idx * stride_am
    b_base = b_idx * stride_bb + n_idx * stride_bn

    acc_dtype = tl.float64 if IS_FP64 else tl.float32
    acc = tl.zeros((BLOCK_SIZE,), dtype=acc_dtype)
    for k in range(K):
        a_val = tl.load(A + a_base + k * stride_ak, mask=mask, other=0.0)
        b_val = tl.load(B + b_base + k * stride_bk, mask=mask, other=0.0)
        acc += a_val.to(acc_dtype) * b_val.to(acc_dtype)

    o_ptrs = O + b_idx * stride_ob + m_idx * stride_om + n_idx * stride_on
    tl.store(o_ptrs, acc.to(O.dtype.element_ty), mask=mask)


def _can_use_small_bmm(A, B):
    batch, M, K = A.shape
    _, _, N = B.shape
    return (
        batch >= 64
        and 0 < K <= 64
        and 0 < M * N <= 256
        and A.dtype == B.dtype
        and A.dtype in (torch.float32, torch.float64, torch.float16, torch.bfloat16)
        and A.device == B.device
    )


def _launch_small_bmm(A, B, out):
    batch, M, K = A.shape
    _, _, N = B.shape
    mn = M * N
    total = batch * mn
    grid = (triton.cdiv(total, 256),)
    with torch_device_fn.device(A.device):
        if K <= 32:
            bmm_small_strided_kernel[grid](
                A,
                B,
                out,
                total,
                mn,
                N,
                K=K,
                stride_ab=A.stride(0),
                stride_am=A.stride(1),
                stride_ak=A.stride(2),
                stride_bb=B.stride(0),
                stride_bk=B.stride(1),
                stride_bn=B.stride(2),
                stride_ob=out.stride(0),
                stride_om=out.stride(1),
                stride_on=out.stride(2),
                BLOCK_SIZE=256,
                IS_FP64=A.dtype == torch.float64,
                num_warps=4,
            )
        else:
            bmm_small_strided_dynk_kernel[grid](
                A,
                B,
                out,
                total,
                mn,
                N,
                K,
                stride_ab=A.stride(0),
                stride_am=A.stride(1),
                stride_ak=A.stride(2),
                stride_bb=B.stride(0),
                stride_bk=B.stride(1),
                stride_bn=B.stride(2),
                stride_ob=out.stride(0),
                stride_om=out.stride(1),
                stride_on=out.stride(2),
                BLOCK_SIZE=256,
                IS_FP64=A.dtype == torch.float64,
                num_warps=4,
            )


def bmm(A, B):
    logger.debug("GEMS BMM")
    assert A.shape[0] == B.shape[0], "Batch dim mismatch"
    assert A.shape[2] == B.shape[1], "K dim mismatch"
    batch, M, K = A.shape
    _, _, N = B.shape
    out = torch.empty((batch, M, N), dtype=A.dtype, device=A.device)
    if batch == 0 or M == 0 or N == 0:
        return out
    if K == 0:
        out.zero_()
        return out
    if _can_use_small_bmm(A, B):
        _launch_small_bmm(A, B, out)
        return out

    grid_fn = lambda meta: (
        triton.cdiv(meta["M"], meta["TILE_M"]),
        triton.cdiv(meta["N"], meta["TILE_N"]),
        batch,
    )
    config = bmm_config(A, B) if A.dtype == B.dtype == torch.float32 and A.device == B.device else None
    args = (A, B, out, M, N, K, *A.stride(), *B.stride(), *out.stride())
    with torch_device_fn.device(A.device):
        if config and is_gfx938(A.device):
            bm, bn, bk, stages = config
            logger.debug("GEMS BMM HYGON DEEPMD tile=%s", config)
            options = {} if stages is None else {"num_stages": stages}
            _fixed_bmm_kernel[(triton.cdiv(M, bm), triton.cdiv(N, bn), batch)](
                *args, TILE_M=bm, TILE_N=bn, TILE_K=bk, GROUP_M=1,
                DIVISIBLE_M=M % bm == 0, DIVISIBLE_N=N % bn == 0,
                DIVISIBLE_K=K % bk == 0, IS_FP64=False, num_warps=4, **options,
            )
        else:
            bmm_kernel[grid_fn](*args, IS_FP64=A.dtype == torch.float64)
    return out


def bmm_out(A, B, out):
    logger.debug("GEMS BMM_OUT")
    assert A.shape[0] == B.shape[0] == out.shape[0], "Batch dim mismatch"
    assert A.shape[2] == B.shape[1], "K dim mismatch"
    batch, M, K = A.shape
    _, _, N = B.shape
    if batch == 0 or M == 0 or N == 0:
        return out
    if K == 0:
        out.zero_()
        return out
    if _can_use_small_bmm(A, B) and out.dtype == A.dtype:
        _launch_small_bmm(A, B, out)
        return out

    grid_fn = lambda meta: (
        triton.cdiv(meta["M"], meta["TILE_M"]),
        triton.cdiv(meta["N"], meta["TILE_N"]),
        batch,
    )
    with torch_device_fn.device(A.device):
        bmm_kernel[grid_fn](
            A,
            B,
            out,
            M,
            N,
            K,
            A.stride(0),
            A.stride(1),
            A.stride(2),
            B.stride(0),
            B.stride(1),
            B.stride(2),
            out.stride(0),
            out.stride(1),
            out.stride(2),
            IS_FP64=A.dtype == torch.float64,
        )
    return out
