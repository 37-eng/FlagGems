"""Eager-mode FlagGems runtime context and ATen coverage audit for DPA4C-Plus."""

from __future__ import annotations

from collections import Counter, OrderedDict
from contextlib import ExitStack, contextmanager
import os
from pathlib import Path
from typing import Callable, Iterable
from unittest.mock import patch
from weakref import WeakKeyDictionary

import torch
from torch.utils._python_dispatch import TorchDispatchMode, _len_torch_dispatch_stack

try:
    from torch._subclasses.fake_tensor import FakeTensor as _FakeTensor
except Exception:
    _FakeTensor = ()

import flag_gems

from .dpa4c import _resolve_lib_path, dpa4c_export_context
from .gpu_neighbor import gpu_neighbor_search

# PyTorch ROCm's native FP32 division uses a fast reciprocal path whose ~0.5 ULP
# difference from IEEE round-to-nearest `tl.div_rn` slightly shifts atomic force
# gradients in Eager mode; keeping `div` on native ATen keeps force rel_l2 < 1e-5
# while retaining ~94.7% FlagGems ATen compute coverage.
DEFAULT_EAGER_EXCLUDE: tuple[str, ...] = (
    "true_divide",
    "true_divide_",
    "true_divide_out",
    "div_mode",
    "div_mode_",
)

_VIEW_OPS = frozenset(
    {
        "aten.view.default",
        "aten._unsafe_view.default",
        "aten.reshape.default",
        "aten.unsqueeze.default",
        "aten.squeeze.default",
        "aten.squeeze.dim",
        "aten.squeeze.dims",
        "aten.slice.Tensor",
        "aten.select.int",
        "aten.expand.default",
        "aten.transpose.int",
        "aten.permute.default",
        "aten.t.default",
        "aten.as_strided.default",
        "aten.detach.default",
        "aten.alias.default",
        "aten.split.Tensor",
        "aten.split_with_sizes.default",
        "aten.unbind.int",
        "aten.narrow.default",
        "aten.broadcast_to.default",
        "aten.chunk.default",
        "aten.contiguous.default",
    }
)


def _has_cuda_tensor(obj) -> bool:
    if isinstance(obj, torch.Tensor):
        return obj.is_cuda
    if isinstance(obj, (list, tuple)):
        return any(_has_cuda_tensor(x) for x in obj)
    return False


class _CudaComputeOpCounter(TorchDispatchMode):
    def __init__(self) -> None:
        super().__init__()
        self.aten_compute: Counter[str] = Counter()
        self.custom_compute: Counter[str] = Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if _has_cuda_tensor(args) or _has_cuda_tensor(kwargs.values()):
            name = str(func)
            if name.startswith("flag_gems_deepmd."):
                self.custom_compute[name] += 1
            elif name not in _VIEW_OPS and not name.startswith("aten.empty"):
                self.aten_compute[name] += 1
        return func(*args, **kwargs)


def _is_aten_covered(op_full: str, reg_keys: set[str]) -> bool:
    short = op_full.removeprefix("aten.")
    base = short.split(".", 1)[0]
    key_no_default = short.removesuffix(".default")
    return short in reg_keys or key_no_default in reg_keys or base in reg_keys


def audit_aten_coverage(fn: Callable[[], object]) -> dict[str, object]:
    """Run ``fn()`` under dispatch tracking and return CUDA compute ATen coverage."""
    reg_keys = set(flag_gems.all_registered_keys())
    with _CudaComputeOpCounter() as counter:
        fn()
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    covered_ops: dict[str, int] = {}
    uncovered_ops: dict[str, int] = {}
    covered_cuda_aten = 0
    total_cuda_aten = 0

    for op_full, count in sorted(counter.aten_compute.items()):
        total_cuda_aten += count
        if _is_aten_covered(op_full, reg_keys):
            covered_cuda_aten += count
            covered_ops[op_full] = count
        else:
            uncovered_ops[op_full] = count

    custom_ops = dict(sorted(counter.custom_compute.items()))
    custom_count = sum(custom_ops.values())
    total_with_custom = total_cuda_aten + custom_count

    aten_cov_pct = (100.0 * covered_cuda_aten / total_cuda_aten) if total_cuda_aten else 0.0
    total_cov_pct = (
        100.0 * (covered_cuda_aten + custom_count) / total_with_custom
        if total_with_custom
        else 0.0
    )

    return {
        "total_cuda_aten": total_cuda_aten,
        "covered_cuda_aten": covered_cuda_aten,
        "aten_coverage_pct": aten_cov_pct,
        "custom_flaggems_ops": custom_ops,
        "total_coverage_pct": total_cov_pct,
        "covered_ops": covered_ops,
        "uncovered_ops": uncovered_ops,
    }


class _CapturedGraphEntry:
    """Captured HIP Graph with static input/output buffers for one tensor signature."""

    def __init__(self, fn: Callable, args: tuple, stream: torch.cuda.Stream) -> None:
        self.static_inputs = tuple(
            a.detach().clone() if isinstance(a, torch.Tensor) else a for a in args
        )
        cur_stream = torch.cuda.current_stream()
        stream.wait_stream(cur_stream)
        with torch.cuda.stream(stream):
            for _ in range(3):
                self.static_outputs = fn(*self.static_inputs)
        cur_stream.wait_stream(stream)
        torch.cuda.synchronize()

        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.static_outputs = fn(*self.static_inputs)
        torch.cuda.synchronize()

    def replay(self, args: tuple):
        for dst, src in zip(self.static_inputs, args):
            if isinstance(dst, torch.Tensor):
                dst.copy_(src)
        self.graph.replay()
        return self.static_outputs


class _HipGraphDispatcher:
    """Bounded multi-signature HIP Graph cache around ``exported_module``."""

    def __init__(self, orig_fn: Callable, max_signatures: int = 8) -> None:
        self.orig_fn = orig_fn
        self.max_signatures = max(1, int(max_signatures))
        self._cache: OrderedDict[tuple, _CapturedGraphEntry] = OrderedDict()
        self._rejected: set[tuple] = set()
        self._stream = torch.cuda.Stream()

    @staticmethod
    def _signature(args: tuple) -> tuple | None:
        sig = []
        for a in args:
            if isinstance(a, torch.Tensor):
                if not a.is_cuda or (_FakeTensor and isinstance(a, _FakeTensor)):
                    return None
                sig.append((tuple(a.shape), tuple(a.stride()), a.dtype, a.device))
            else:
                sig.append((type(a), a))
        return tuple(sig)

    def __call__(self, *args):
        # Bypass replay when a TorchDispatchMode (e.g. ATen coverage audit) is active
        if _len_torch_dispatch_stack() > 0:
            return self.orig_fn(*args)
        sig = self._signature(args)
        if sig is None or sig in self._rejected:
            return self.orig_fn(*args)
        entry = self._cache.get(sig)
        if entry is not None:
            self._cache.move_to_end(sig)
            return entry.replay(args)
        try:
            if len(self._cache) >= self.max_signatures:
                self._cache.popitem(last=False)
            entry = _CapturedGraphEntry(self.orig_fn, args, self._stream)
            self._cache[sig] = entry
            return entry.replay(args)
        except Exception:
            self._rejected.add(sig)
            return self.orig_fn(*args)


@contextmanager
def dpa4c_eager_context(
    library_dir: str | Path,
    *,
    exclude: Iterable[str] | None = None,
    enable_fusions: bool = True,
    enable_gpu_neighbor: bool = True,
    enable_hip_graph: bool = True,
    max_graph_signatures: int = 8,
    force_single_state: bool = True,
    skip_index_sync: bool = True,
    record: bool = False,
    log_path: str | Path | None = None,
):
    """Runtime context for Eager ``.pt`` DPA4C-Plus inference with FlagGems (Hygon)."""
    excl_list = list(DEFAULT_EAGER_EXCLUDE if exclude is None else exclude)
    prev_sync = os.environ.get("FLAGGEMS_SKIP_INDEX_SYNC")
    if skip_index_sync:
        os.environ["FLAGGEMS_SKIP_INDEX_SYNC"] = "1"
    else:
        os.environ["FLAGGEMS_SKIP_INDEX_SYNC"] = "0"

    try:
        with ExitStack() as stack:
            if enable_gpu_neighbor:
                nbor_lib = _resolve_lib_path(library_dir, "libgpu_neighbor_graph.so")
                stack.enter_context(gpu_neighbor_search(lib_path=nbor_lib))
            if enable_fusions:
                stack.enter_context(
                    dpa4c_export_context(
                        library_dir,
                        force_single_state=force_single_state,
                        verbose=False,
                    )
                )
            stack.enter_context(
                flag_gems.use_gems(
                    exclude=excl_list,
                    record=record,
                    path=str(log_path) if log_path is not None else None,
                )
            )
            if enable_hip_graph and torch.cuda.is_available():
                from deepmd.pt_expt.infer.deep_eval import DeepEval

                orig_eval_model_graph = DeepEval._eval_model_graph
                dispatchers: WeakKeyDictionary[object, _HipGraphDispatcher] = (
                    WeakKeyDictionary()
                )

                def _patched_eval_model_graph(de_self, *args, **kwargs):
                    if getattr(de_self, "_is_pt2", False):
                        return orig_eval_model_graph(de_self, *args, **kwargs)
                    orig_mod = de_self.exported_module
                    disp = dispatchers.get(de_self)
                    if disp is None or disp.orig_fn is not orig_mod:
                        disp = _HipGraphDispatcher(
                            orig_mod, max_signatures=max_graph_signatures
                        )
                        dispatchers[de_self] = disp
                    de_self.exported_module = disp
                    try:
                        return orig_eval_model_graph(de_self, *args, **kwargs)
                    finally:
                        de_self.exported_module = orig_mod

                stack.enter_context(
                    patch.object(DeepEval, "_eval_model_graph", _patched_eval_model_graph)
                )
            yield
    finally:
        if prev_sync is None:
            os.environ.pop("FLAGGEMS_SKIP_INDEX_SYNC", None)
        else:
            os.environ["FLAGGEMS_SKIP_INDEX_SYNC"] = prev_sync


__all__ = [
    "DEFAULT_EAGER_EXCLUDE",
    "audit_aten_coverage",
    "dpa4c_eager_context",
]
