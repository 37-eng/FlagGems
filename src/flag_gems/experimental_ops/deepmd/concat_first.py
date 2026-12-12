"""Fused first layer of the DPA-2.4-7M concat three-body embedding."""

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from flag_gems.ops._hygon_deepmd import is_gfx938


@triton.jit
def concat_three_body_first(ANGLE, LEFT, RIGHT, WEIGHT, BIAS, OUTPUT,
                            COUNT, NEIGHBORS: tl.constexpr, BLOCK: tl.constexpr):
    pair = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    channel = tl.arange(0, 32)
    left_row = pair // NEIGHBORS
    right_row = (left_row // NEIGHBORS) * NEIGHBORS + pair % NEIGHBORS
    mask = pair < COUNT
    angle = tl.load(ANGLE + pair, mask, 0)
    left = tl.load(LEFT + left_row[:, None] * 32 + channel[None, :], mask[:, None], 0)
    right = tl.load(RIGHT + right_row[:, None] * 32 + channel[None, :], mask[:, None], 0)
    w = tl.load(WEIGHT + channel)
    bias = tl.load(BIAS + channel)
    y = tl.extra.libdevice.tanh(angle[:, None] * w[None, :] + left + right + bias[None, :])
    tl.store(OUTPUT + pair[:, None] * 32 + channel[None, :], y, mask[:, None])


@triton.jit
def concat_three_body_first_backward(OUTPUT, GRAD, WEIGHT, DX, COUNT, BLOCK: tl.constexpr):
    pair = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    channel = tl.arange(0, 32)
    offset = pair[:, None] * 32 + channel[None, :]
    mask = pair < COUNT
    y = tl.load(OUTPUT + offset, mask[:, None], 0)
    grad = tl.load(GRAD + offset, mask[:, None], 0)
    w = tl.load(WEIGHT + channel)
    dx = tl.sum(grad * (1.0 - y * y) * w[None, :], axis=1)
    tl.store(DX + pair, dx, mask)


class ConcatFirst(torch.autograd.Function):
    @staticmethod
    def forward(ctx, angle, left, right, weight, bias):
        out = angle.new_empty((*angle.shape, 32))
        count = angle.numel()
        with torch.cuda.device(angle.device):
            concat_three_body_first[(triton.cdiv(count, 32),)](
                angle.contiguous(), left.contiguous(), right.contiguous(),
                weight.contiguous(), bias.contiguous(), out, count, angle.shape[-1], 32,
                num_warps=4, enable_fp_fusion=False,
            )
        ctx.save_for_backward(out, weight)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        out, weight = ctx.saved_tensors
        dx = out.new_empty(out.shape[:-1])
        count = dx.numel()
        with torch.cuda.device(out.device):
            concat_three_body_first_backward[(triton.cdiv(count, 32),)](
                out, grad.contiguous(), weight.contiguous(), dx, count, 32,
                num_warps=4, enable_fp_fusion=False,
            )
        return dx, None, None, None, None


def apply(angle, embedding, matrix, bias):
    # A shared affine transformation distributes over the original concatenation.
    width = embedding.shape[-1]
    w = matrix[0]
    left = embedding @ matrix[1:1 + width]
    right = embedding @ matrix[1 + width:]
    if (
        angle.ndim == 3
        and angle.shape[1:] == (40, 40)
        and angle.shape[0] > 0
        and left.shape == right.shape == (*angle.shape[:2], 32)
        and bias.shape == (32,)
        and angle.dtype == left.dtype == right.dtype == w.dtype == bias.dtype == torch.float32
        and angle.device == left.device == right.device == w.device == bias.device
        and is_gfx938(angle.device)
        and not any(t.requires_grad for t in (embedding, matrix, bias))
    ):
        return ConcatFirst.apply(angle, left, right, w, bias)
    return torch.tanh(
        angle.unsqueeze(-1) * w + left.unsqueeze(2) + right.unsqueeze(1) + bias
    )
