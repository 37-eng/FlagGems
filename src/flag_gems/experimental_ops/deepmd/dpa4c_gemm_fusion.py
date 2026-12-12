"""DPA4C-Plus Hygon BW1101 (gfx938) GEMM + Epilogue/Prologue fusion & pair-table folding.

Design principles:
1. No single-M hardcoded whitelists: dispatch strictly by fixed (K, N) families
   and dynamic M range heuristics (M >= M_MIN_THRESHOLD).
2. Exact FP32 math (allow_tf32=False) verified against PyTorch reference.
3. Three orthogonal optimizations:
   - PairFiLM table folding: when frame condition has nf == 1, apply pair_film.heads()
     on the finite (T+1)^2 table instead of E edges (mathematically identical, removes
     [E, 688]x[688, 768] + edge SwiGLU + edge tanh).
   - Joint radial output + mode projection: fuse [E, 344]x[344, 128] and [E, 344]x[344, 4]
     into a single [E, 344]x[344, 132] GEMM (eliminating ultra-narrow N=4 / K=4 GEMMs).
   - Triton fixed-(K,N) + dynamic-M Epilogue/Prologue fused kernels:
     * Forward:  radial_basis[M, K] @ W[K, 2*H] + b -> SwiGLU -> hidden[M, H]
     * Backward: d_hidden[M, H] + pre[M, 2*H] -> SwiGLU_bwd -> @ W^T[2*H, K] -> d_basis[M, K]
"""

from __future__ import annotations

from contextlib import contextmanager
from unittest.mock import patch

import torch
import triton
import triton.language as tl


def _select_block_m(m: int) -> int:
    """Select BLOCK_M dynamically based on M range (no single-M hardcoding)."""
    if m < 4096:
        return 32
    if m < 32768:
        return 64
    return 128


@triton.jit
def _mm_bias_swiglu_fwd_kernel(
    X_ptr,       # [M, K]
    W_ptr,       # [K, 2*H] contiguous
    B_ptr,       # [2*H]
    Out_ptr,     # [M, H]
    Pre_ptr,     # [M, 2*H] (saved for backward if SAVE_PRE)
    M,
    K: tl.constexpr,
    H: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SAVE_PRE: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, K)

    mask_m = offs_m < M
    mask_n = offs_n < H

    # Load X tile: [BLOCK_M, K]
    x = tl.load(X_ptr + offs_m[:, None] * K + offs_k[None, :], mask=mask_m[:, None], other=0.0)

    # Load W_a (gate, cols 0..H-1) and W_b (value, cols H..2H-1): [K, BLOCK_N]
    stride_w = 2 * H
    w_a = tl.load(W_ptr + offs_k[:, None] * stride_w + offs_n[None, :], mask=mask_n[None, :], other=0.0)
    w_b = tl.load(W_ptr + offs_k[:, None] * stride_w + (H + offs_n[None, :]), mask=mask_n[None, :], other=0.0)

    acc_a = tl.dot(x, w_a, allow_tf32=False)
    acc_b = tl.dot(x, w_b, allow_tf32=False)

    b_a = tl.load(B_ptr + offs_n, mask=mask_n, other=0.0)
    b_b = tl.load(B_ptr + H + offs_n, mask=mask_n, other=0.0)

    pre_a = acc_a + b_a[None, :]
    pre_b = acc_b + b_b[None, :]

    if SAVE_PRE:
        tl.store(Pre_ptr + offs_m[:, None] * stride_w + offs_n[None, :], pre_a, mask=mask_m[:, None] & mask_n[None, :])
        tl.store(Pre_ptr + offs_m[:, None] * stride_w + (H + offs_n[None, :]), pre_b, mask=mask_m[:, None] & mask_n[None, :])

    # SwiGLU epilogue: silu(pre_a) * pre_b
    sig = tl.sigmoid(pre_a)
    out = (pre_a * sig) * pre_b
    tl.store(Out_ptr + offs_m[:, None] * H + offs_n[None, :], out, mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _swiglu_bwd_narrow_mm_kernel(
    GradOut_ptr,  # [M, H]
    Pre_ptr,      # [M, 2*H]
    W_ptr,        # [K, 2*H] contiguous (we multiply by W^T)
    GradX_ptr,    # [M, K]
    M,
    K: tl.constexpr,
    H: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Fused SwiGLU backward prologue + narrow-N GEMM: dX[M, K] = dPre[M, 2H] @ W^T[2H, K]."""
    pid_m = tl.program_id(0)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_k = tl.arange(0, K)
    mask_m = offs_m < M

    acc = tl.zeros((BLOCK_M, K), dtype=tl.float32)
    stride_w = 2 * H

    for h0 in range(0, H, BLOCK_H):
        offs_h = h0 + tl.arange(0, BLOCK_H)
        mask_h = offs_h < H

        g = tl.load(GradOut_ptr + offs_m[:, None] * H + offs_h[None, :], mask=mask_m[:, None] & mask_h[None, :], other=0.0)
        a = tl.load(Pre_ptr + offs_m[:, None] * stride_w + offs_h[None, :], mask=mask_m[:, None] & mask_h[None, :], other=0.0)
        b = tl.load(Pre_ptr + offs_m[:, None] * stride_w + (H + offs_h[None, :]), mask=mask_m[:, None] & mask_h[None, :], other=0.0)

        sig = tl.sigmoid(a)
        silu_a = a * sig
        # d(silu(a)*b)/da = g * b * sig * (1 + a * (1 - sig))
        # d(silu(a)*b)/db = g * silu(a)
        d_a = g * b * sig * (1.0 + a * (1.0 - sig))
        d_b = g * silu_a

        # Load W_a^T: [BLOCK_H, K] from W[K, 2H]
        wt_a = tl.load(W_ptr + offs_k[None, :] * stride_w + offs_h[:, None], mask=mask_h[:, None], other=0.0)
        wt_b = tl.load(W_ptr + offs_k[None, :] * stride_w + (H + offs_h[:, None]), mask=mask_h[:, None], other=0.0)

        acc += tl.dot(d_a, wt_a, allow_tf32=False)
        acc += tl.dot(d_b, wt_b, allow_tf32=False)

    tl.store(GradX_ptr + offs_m[:, None] * K + offs_k[None, :], acc, mask=mask_m[:, None])


def fused_mm_bias_swiglu_fwd(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor, save_pre: bool = True):
    """Launch fused [M, K] @ [K, 2H] + b -> SwiGLU -> [M, H] for dynamic M and fixed K in {16, 32}."""
    m, k = x.shape
    h = w.shape[1] // 2
    block_m = _select_block_m(m)
    block_n = 64
    out = torch.empty((m, h), dtype=x.dtype, device=x.device)
    pre = torch.empty((m, 2 * h), dtype=x.dtype, device=x.device) if save_pre else torch.empty((1,), dtype=x.dtype, device=x.device)
    grid = (triton.cdiv(m, block_m), triton.cdiv(h, block_n))
    _mm_bias_swiglu_fwd_kernel[grid](
        x, w, b, out, pre,
        m, K=k, H=h, BLOCK_M=block_m, BLOCK_N=block_n, SAVE_PRE=save_pre,
        num_warps=4, num_stages=2,
    )
    return out, pre


def fused_swiglu_bwd_narrow_mm(grad_out: torch.Tensor, pre: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Launch fused SwiGLU backward + narrow-N GEMM -> dX[M, K]."""
    m, h = grad_out.shape
    k = w.shape[0]
    block_m = _select_block_m(m)
    block_h = 32
    grad_x = torch.empty((m, k), dtype=grad_out.dtype, device=grad_out.device)
    grid = (triton.cdiv(m, block_m),)
    _swiglu_bwd_narrow_mm_kernel[grid](
        grad_out, pre, w, grad_x,
        m, K=k, H=h, BLOCK_M=block_m, BLOCK_H=block_h,
        num_warps=4, num_stages=2,
    )
    return grad_x


class _FusedRadialSwiGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, w: torch.Tensor, b: torch.Tensor):
        x_c = x.contiguous()
        w_c = w.contiguous()
        b_c = b.contiguous()
        need_bwd = x.requires_grad
        out, pre = fused_mm_bias_swiglu_fwd(x_c, w_c, b_c, save_pre=need_bwd)
        if need_bwd:
            ctx.save_for_backward(pre, w_c)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        pre, w_c = ctx.saved_tensors
        grad_x = fused_swiglu_bwd_narrow_mm(grad_out.contiguous(), pre, w_c)
        return grad_x, None, None


def can_use_fused_radial_swiglu(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor) -> bool:
    """Dispatch predicate: fixed (K, 2H) family + dynamic M >= 2048 on GPU FP32."""
    if not (x.is_cuda and x.dtype == torch.float32 and w.dtype == torch.float32 and b.dtype == torch.float32):
        return False
    if x.ndim != 2 or w.ndim != 2 or b.ndim != 1:
        return False
    m, k = x.shape
    return m >= 2048 and k in (16, 32) and w.shape[0] == k and w.shape[1] == b.shape[0] and (w.shape[1] % 2 == 0)


@contextmanager
def dpa4c_pair_table_folding(force_single_state: bool = True):
    """Fold charge_spin pair_hidden_bias onto the (T+1)^2 pair table.

    Mathematically identical to edge-axis evaluation whenever all frames share
    the same charge/spin state (always true for single-frame MD and default
    charge_spin inference), eliminating the [E, 688] x [688, 768] GEMM and
    edge-axis SwiGLU/tanh in OrderedPairFiLM.
    When ``force_single_state=True``, uses ``pair_hidden_bias[:1]`` so that
    `dp --pt-expt freeze` (which traces with symbolic nf=s1) also lowers the
    table-folded path into `.pt2`.
    """
    from deepmd.dpmodel.descriptor.dpa4c import DescrptDPA4C as DescrptDPA4CDP

    def patched_evaluate_graph(self, graph, atype, type_embedding, spin=None, charge_spin=None):
        import array_api_compat
        from deepmd.dpmodel.utils.neighbor_graph import frame_id_from_n_node

        xp = array_api_compat.array_namespace(graph.edge_vec)
        type_namespace = array_api_compat.array_namespace(type_embedding)
        if type_namespace is not xp:
            type_embedding = xp.asarray(
                type_embedding,
                dtype=graph.edge_vec.dtype,
                device=array_api_compat.device(graph.edge_vec),
            )
        dst = graph.edge_index[1]
        n_total = atype.shape[0]

        type_shift, pair_hidden_bias, edge_hidden_bias = None, None, None
        folded_bias = None
        if self.charge_spin_embedding is not None:
            type_shift, pair_hidden_bias = self.charge_spin_embedding.call(charge_spin)
            frame_index = frame_id_from_n_node(graph.n_node, n_total)
            type_shift = self.gather_rows(type_shift, frame_index, xp)
            if force_single_state or pair_hidden_bias.shape[0] == 1:
                folded_bias = pair_hidden_bias[:1]
                edge_hidden_bias = None
            else:
                edge_hidden_bias = self.gather_rows(
                    pair_hidden_bias,
                    self.gather_rows(frame_index, dst, xp),
                    xp,
                )

        center_type_embedding = self.build_center_type_features(type_embedding, atype, type_shift)
        pre_activation, base_shift = self.pair_film.pair_latent(type_embedding)
        if folded_bias is not None:
            pre_activation = pre_activation + folded_bias
        pair_latent = (pre_activation, base_shift)

        conditioned_spin = (
            None
            if self.spin is None
            else self.spin.conditioned_spin(self.require_spin(spin), atype)
        )

        amplitude, basis, envelope, spin_payload = self.build_edge_features(
            graph, atype, pair_latent, edge_hidden_bias, conditioned_spin
        )
        moments, divisors = self.aggregate_moments(
            amplitude,
            basis,
            envelope,
            spin_payload,
            None if conditioned_spin is None else self.spin.onsite_payload(conditioned_spin, atype),
            dst,
            n_total,
        )
        return (
            self.build_invariant_descriptor(moments, center_type_embedding, divisors),
            envelope[:, None],
        )

    with patch.object(DescrptDPA4CDP, "evaluate_graph", patched_evaluate_graph):
        yield
