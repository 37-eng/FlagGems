"""FP32 configurations qualified on the BW1101 DeepMD workloads."""

from functools import lru_cache

import torch
import triton
import triton.language as tl


@lru_cache(maxsize=16)
def is_gfx938(device):
    if device.type != "cuda" or not torch.version.hip:
        return False
    props = torch.cuda.get_device_properties(device)
    return getattr(props, "gcnArchName", "").split(":")[0] == "gfx938"


def bmm_config(a, b):
    if a.shape == (27648, 40, 40) and b.shape == (27648, 40, 96):
        if a.stride() in ((1600, 40, 1), (1600, 1, 40)) and b.stride() == (3840, 96, 1):
            return (64, 64, 16, None)
    if a.shape == (27648, 40, 96) and b.shape == (27648, 96, 40):
        if a.stride() == (3840, 96, 1) and b.stride() == (3840, 1, 96):
            return (64, 64, 32, 1)
    return None


def addmm_variant(a, b, bias, alpha, beta):
    if not (alpha == beta == 1 and a.dtype == b.dtype == bias.dtype == torch.float32
            and a.device == b.device == bias.device and a.is_contiguous()
            and b.is_contiguous() and bias.shape == (b.shape[1],)
            and bias.stride() == (1,)):
        return None
    if a.shape[0] == 11059200 and a.shape[1] in (32, 129) and b.shape[1] == 32:
        return "narrow" if is_gfx938(a.device) else None
    if a.shape == (276480, 384) and b.shape == (384, 96):
        return "fixed" if is_gfx938(a.device) else None
    return None


@triton.jit
def narrow_addmm(A, B, Bias, Out, K: tl.constexpr):
    rows = tl.program_id(0) * 64 + tl.arange(0, 64)
    cols = tl.arange(0, 32)
    ks = tl.arange(0, 32)
    core: tl.constexpr = 128 if K == 129 else 32
    acc = tl.zeros((64, 32), dtype=tl.float32)
    for block in range(core // 32):
        k = block * 32 + ks
        a = tl.load(A + rows[:, None]*K + k[None, :])
        b = tl.load(B + k[:, None]*32 + cols[None, :])
        acc += tl.dot(a, b, allow_tf32=False)
    if K == 129:
        last_a = tl.load(A + rows*K + 128)
        last_b = tl.load(B + 128*32 + cols)
        acc += last_a[:, None]*last_b[None, :]
    bias = tl.load(Bias + cols)
    tl.store(Out + rows[:, None]*32 + cols[None, :], acc + bias[None, :])
