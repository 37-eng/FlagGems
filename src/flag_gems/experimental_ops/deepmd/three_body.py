import math

import numpy as np
import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from flag_gems.ops._hygon_deepmd import is_gfx938


@triton.jit
def interpolate(TABLE, x, channels, valid, LOWER: tl.constexpr, UPPER: tl.constexpr,
                MAX: tl.constexpr, FINE: tl.constexpr, COARSE: tl.constexpr,
                LEFT: tl.constexpr, MID_END: tl.constexpr, LAST: tl.constexpr,
                NROWS: tl.constexpr):
    bounded = tl.maximum(-MAX, tl.minimum(MAX, x))
    left_id = ((bounded + MAX) / COARSE).to(tl.int32)
    mid_id = ((bounded - LOWER) / FINE).to(tl.int32)
    right_id = ((bounded - UPPER) / COARSE).to(tl.int32)
    idx = tl.where(bounded < LOWER, left_id, tl.where(bounded < UPPER, LEFT + mid_id,
                   tl.where(x < MAX, MID_END + right_id, LAST)))
    offset = tl.where(bounded < LOWER, left_id*COARSE - MAX,
                      tl.where(bounded < UPPER, mid_id*FINE + LOWER,
                               (idx - MID_END)*COARSE + UPPER))
    z = bounded - offset
    ptr = TABLE + (idx[:, None]*32 + channels[None, :])*6
    mask = valid & (idx >= 0) & (idx < NROWS)
    a0 = tl.load(ptr, mask[:, None], 0.)
    a1 = tl.load(ptr+1, mask[:, None], 0.)
    a2 = tl.load(ptr+2, mask[:, None], 0.)
    a3 = tl.load(ptr+3, mask[:, None], 0.)
    a4 = tl.load(ptr+4, mask[:, None], 0.)
    a5 = tl.load(ptr+5, mask[:, None], 0.)
    h = z[:, None]
    p = a0 + h*(a1 + h*(a2 + h*(a3 + h*(a4 + h*a5))))
    dp = a1 + h*(2*a2 + h*(3*a3 + h*(4*a4 + h*5*a5)))
    return p + (x-bounded)[:, None]*dp, dp


@triton.jit
def triple_kernel(X, TYPES, SW, TYPE_TABLE, TABLE, GRAD, OUT, CONTRIBUTION,
                  TYPES_COUNT: tl.constexpr, LOWER: tl.constexpr, UPPER: tl.constexpr,
                  MAX: tl.constexpr, FINE: tl.constexpr, COARSE: tl.constexpr,
                  LEFT: tl.constexpr, MID_END: tl.constexpr, LAST: tl.constexpr,
                  NROWS: tl.constexpr, PAIRS: tl.constexpr, REVERSE: tl.constexpr):
    center = tl.program_id(0)
    tile = tl.program_id(1)
    pair = tile*PAIRS + tl.arange(0, PAIRS)
    channels = tl.arange(0, 32)
    valid = pair < 1600
    i = pair // 40
    j = pair % 40
    ix = center*1600 + pair
    base = center*40
    x = tl.load(X+ix, valid, 0.)
    wi = tl.load(SW+base+i, valid, 0.)
    wj = tl.load(SW+base+j, valid, 0.)
    ti = tl.load(TYPES+base+i, valid, 0).to(tl.int32)
    tj = tl.load(TYPES+base+j, valid, 0).to(tl.int32)
    c = tl.load(TYPE_TABLE + (ti*TYPES_COUNT+tj)[:, None]*32 + channels[None, :],
                valid[:, None], 0.)
    p, dp = interpolate(TABLE, x, channels, valid, LOWER, UPPER, MAX, FINE, COARSE,
                        LEFT, MID_END, LAST, NROWS)
    weighted = c*wi[:, None]*wj[:, None]
    g = p*weighted + p
    if REVERSE:
        incoming = tl.load(GRAD+center*32+channels)
        dx = (g + x[:, None]*(dp*weighted+dp))*incoming[None, :]
        du = x[:, None]*p*c*incoming[None, :]
        tl.store(OUT+ix, tl.sum(dx, 1), valid)
        tl.store(CONTRIBUTION+ix, tl.sum(du, 1), valid)
    else:
        value = tl.sum(tl.where(valid[:, None], x[:, None]*g, 0.), 0)
        tl.store(OUT+(center*tl.cdiv(1600, PAIRS)+tile)*32+channels, value)


def reference(x, types, sw, lookup, coefficients, info):
    p = torch.ops.deepmd.tabulate_fusion_se_t_tebd(
        coefficients, info, x.reshape(-1, 1), x, 32)[0]
    ntypes = math.isqrt(lookup.shape[0])
    index = types.unsqueeze(2)*ntypes + types.unsqueeze(1)
    weighted = lookup[index]*sw[:, :, None, None]*sw[:, None, :, None]
    return torch.einsum("ijk,ijkm->im", x, p*weighted+p)


def metadata(info, coeff, lookup):
    lower, upper, maximum, fine, coarse = map(np.float32, info.tolist()[:5])
    left = int((lower + maximum) / coarse)
    mid_end = left + int((upper - lower) / fine)
    last = mid_end + int((np.nextafter(maximum, -maximum) - upper) / coarse)
    assert 0 <= left <= mid_end <= last < coeff.shape[0]
    return (math.isqrt(lookup.shape[0]), float(lower), float(upper), float(maximum),
            float(fine), float(coarse), left, mid_end, last, coeff.shape[0])


class Triple(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, types, sw, lookup, coefficients, info):
        x, types, sw = x.contiguous(), types.contiguous(), sw.contiguous()
        lookup, coefficients = lookup.contiguous(), coefficients.contiguous()
        meta = metadata(info, coefficients, lookup)
        pairs = 64
        tiles = triton.cdiv(1600, pairs)
        partial = x.new_empty((x.shape[0], tiles, 32))
        triple_kernel[(x.shape[0], tiles)](x, types, sw, lookup, coefficients, x,
                                           partial, x, *meta, pairs, False,
                                           num_warps=4, enable_fp_fusion=False)
        ctx.save_for_backward(x, types, sw, lookup, coefficients)
        ctx.meta = meta
        return partial.sum(dim=1)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        x, types, sw, lookup, coefficients = ctx.saved_tensors
        dx, du = torch.empty_like(x), torch.empty_like(x)
        pairs = 64
        triple_kernel[(x.shape[0], triton.cdiv(1600, pairs))](
            x, types, sw, lookup, coefficients, grad.contiguous(), dx, du, *ctx.meta,
            pairs, True, num_warps=4, enable_fp_fusion=False)
        ds = (du*sw[:, None, :]).sum(dim=2) + (du*sw[:, :, None]).sum(dim=1)
        return dx, None, ds, None, None, None


def apply(x, types, sw, lookup, coefficients, info):
    if (x.dtype == torch.float32 and x.ndim == 3 and x.shape[0] > 0
            and x.shape[1:] == (40, 40) and is_gfx938(x.device)
            and lookup.ndim == 2 and lookup.shape[1] == 32
            and coefficients.ndim == 2 and coefficients.shape[1] == 192
            and sw.shape == types.shape == (x.shape[0], 40)
            and all(v.dtype == x.dtype and v.device == x.device for v in (sw, lookup, coefficients))
            and types.dtype == torch.int64 and types.device == x.device
            and info.device.type == "cpu"
            and not lookup.requires_grad and not coefficients.requires_grad):
        return Triple.apply(x, types, sw, lookup, coefficients, info)
    return reference(x, types, sw, lookup, coefficients, info)
