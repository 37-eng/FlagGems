"""FlagGems / FlagOS operators and DeePMD-kit integration for DPA4C-Plus on Hygon BW1101.

Operators registered under the ``flag_gems_deepmd`` namespace (from ``libdpa4c_ops.so``):
  - ``flag_gems_deepmd::dpa4c_radial_swiglu``
  - ``flag_gems_deepmd::dpa4c_edge_film_mode_env``
  - ``flag_gems_deepmd::dpa4c_aggregate_moments``

Plus GPU cell-list neighbor graph construction (``libgpu_neighbor_graph.so``) and
``OrderedPairFiLM`` single-charge-state table folding (``dpa4c_pair_table_folding``).
All operators support dynamic atom/edge counts (no single-M whitelists), strict FP32
precision, eager execution, and ``torch.export`` / AOTInductor ``.pt2`` compilation.
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

import torch

from .dpa4c_gemm_fusion import dpa4c_pair_table_folding
from .gpu_neighbor import gpu_neighbor_search, gpu_search_ijs

_LOADED_OPS_LIBS: set[str] = set()
_DEFAULT_LIB_DIR: Path | None = None


def _resolve_lib_path(library_dir: str | Path, filename: str) -> Path:
    base = Path(library_dir)
    path = base if base.is_file() else base / filename
    if not path.is_file():
        raise FileNotFoundError(
            f"Required FlagGems DeepMD library not found: {path}. "
            f"Build it first with: bash src/flag_gems/experimental_ops/deepmd/build_hip.sh {base}"
        )
    return path


def register_dpa4c_ops(library_dir: str | Path) -> Path:
    """Load ``libdpa4c_ops.so`` into ``torch.ops.flag_gems_deepmd`` and record ``library_dir``."""
    global _DEFAULT_LIB_DIR
    lib_path = _resolve_lib_path(library_dir, "libdpa4c_ops.so")
    key = str(lib_path.resolve())
    if key not in _LOADED_OPS_LIBS:
        torch.ops.load_library(key)
        _LOADED_OPS_LIBS.add(key)
    _DEFAULT_LIB_DIR = lib_path.parent
    return lib_path


def dpa4c_radial_swiglu(
    x: torch.Tensor,
    w: torch.Tensor,
    b: torch.Tensor,
) -> torch.Tensor:
    """Zero-preactivation fused linear + SwiGLU for DPA4C radial embedding."""
    return torch.ops.flag_gems_deepmd.dpa4c_radial_swiglu(x, w, b)


def dpa4c_edge_film_mode_env(
    radial: torch.Tensor,
    modes: torch.Tensor,
    envelope: torch.Tensor,
    pair_idx: torch.Tensor,
    scale_tbl: torch.Tensor,
    shift_tbl: torch.Tensor,
    mixing_tbl: torch.Tensor,
) -> torch.Tensor:
    """Fused pair-table FiLM + radial mode mixing + cutoff envelope multiplication."""
    return torch.ops.flag_gems_deepmd.dpa4c_edge_film_mode_env(
        radial, modes, envelope, pair_idx, scale_tbl, shift_tbl, mixing_tbl
    )


def dpa4c_aggregate_moments(
    amp: torch.Tensor,
    basis: torch.Tensor,
    env: torch.Tensor,
    dst: torch.Tensor,
    c_idx: torch.Tensor,
    h_idx: torch.Tensor,
    n_total: int,
    floor_val: float = 0.25,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-concat O(E) counting-sort CSR moment aggregation with specialized DPA4C-Plus backward."""
    return torch.ops.flag_gems_deepmd.dpa4c_aggregate_moments(
        amp, basis, env, dst, c_idx, h_idx, n_total, float(floor_val)
    )


def dpa4c_neighbor_search(
    positions: torch.Tensor,
    cell: torch.Tensor | None,
    periodic: bool,
    rcut: float,
    device: torch.device,
    lib_path: str | Path | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """GPU cell-list neighbor graph search returning exact ``(ii, jj, ss)`` matching vesin."""
    if lib_path is None and _DEFAULT_LIB_DIR is not None:
        candidate = _DEFAULT_LIB_DIR / "libgpu_neighbor_graph.so"
        if candidate.is_file():
            lib_path = candidate
    return gpu_search_ijs(positions, cell, periodic, rcut, device, lib_path=lib_path)


try:
    from torch._subclasses.fake_tensor import FakeTensor as _FakeTensor
except Exception:
    _FakeTensor = ()

_TENSOR_CACHE: dict[tuple[int, int, torch.device, torch.dtype], torch.Tensor] = {}


def _to_cached_tensor(arr, ref: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    if isinstance(arr, torch.Tensor):
        return arr.to(device=ref.device, dtype=dtype)
    if _FakeTensor and isinstance(ref, _FakeTensor):
        return torch.as_tensor(arr[...], device=ref.device, dtype=dtype)
    key = (id(arr), getattr(arr, "nbytes", -1), ref.device, dtype)
    cached = _TENSOR_CACHE.get(key)
    if cached is not None:
        return cached
    t = torch.as_tensor(arr[...], device=ref.device, dtype=dtype)
    _TENSOR_CACHE[key] = t
    return t


def _to_tensor(arr, ref: torch.Tensor) -> torch.Tensor:
    return _to_cached_tensor(arr, ref, ref.dtype)


def _to_index_tensor(arr, ref: torch.Tensor, dtype: torch.dtype = torch.int64) -> torch.Tensor:
    return _to_cached_tensor(arr, ref, dtype)


@contextmanager
def dpa4c_export_context(
    library_dir: str | Path,
    *,
    force_single_state: bool = True,
    verbose: bool = False,
):
    """Enable all FlagGems DPA4C-Plus operator fusions during ``dp --pt-expt freeze`` or eager runs."""
    from deepmd.dpmodel.descriptor.dpa4c import DescrptDPA4C as DescrptDPA4CDP
    from deepmd.dpmodel.descriptor.dpa4c import SwiGLUMLP

    register_dpa4c_ops(library_dir)

    orig_call_hidden = SwiGLUMLP.call_hidden
    orig_build_edge = DescrptDPA4CDP.build_edge_features
    orig_agg_moments = DescrptDPA4CDP.aggregate_moments

    def _patched_call_hidden(self, inputs):
        if (
            isinstance(inputs, torch.Tensor)
            and inputs.dtype == torch.float32
            and inputs.ndim == 2
        ):
            output = inputs
            for layer in self.layers[:-1]:
                w_raw = layer.w
                if (
                    w_raw is not None
                    and w_raw.shape[0] in (16, 32)
                    and w_raw.shape[1] % 2 == 0
                    and not layer.resnet
                    and layer.idt is None
                ):
                    w_t = _to_tensor(w_raw, output)
                    b_t = (
                        _to_tensor(layer.b, output)
                        if layer.b is not None
                        else torch.zeros(
                            (w_t.shape[1],), device=output.device, dtype=output.dtype
                        )
                    )
                    if verbose:
                        print(
                            f"[FlagGems][HIT-1] flag_gems_deepmd::dpa4c_radial_swiglu "
                            f"x={tuple(output.shape)} w={tuple(w_t.shape)}",
                            flush=True,
                        )
                    output = dpa4c_radial_swiglu(output, w_t, b_t)
                else:
                    output = self.activation(layer(output))
            return output
        return orig_call_hidden(self, inputs)

    def _patched_build_edge_features(
        self, graph, atype, pair_latent, edge_hidden_bias=None, conditioned_spin=None
    ):
        if (
            isinstance(graph.edge_vec, torch.Tensor)
            and graph.edge_vec.dtype == torch.float32
            and edge_hidden_bias is None
            and conditioned_spin is None
            and self.radial_mode_head is not None
            and self.radial_modes in (2, 4)
        ):
            import array_api_compat
            from deepmd.dpmodel.utils.neighbor_graph import apply_pair_exclusion

            graph = apply_pair_exclusion(graph, atype, self.emask)
            xp = array_api_compat.array_namespace(graph.edge_vec)
            src, dst = graph.edge_index[0], graph.edge_index[1]
            center_type = self.gather_rows(atype, dst, xp)
            neighbor_type = self.gather_rows(atype, src, xp)
            distance_squared = xp.sum(
                graph.edge_vec * graph.edge_vec, axis=-1, keepdims=True
            )
            distance = xp.sqrt(distance_squared + self._EPS * self._EPS)
            direction = graph.edge_vec / distance
            real_type = (center_type < self.ntypes) & (neighbor_type < self.ntypes)
            edge_mask = graph.edge_mask & real_type
            mask = xp.astype(edge_mask[:, None], graph.edge_vec.dtype)
            envelope = self.evaluate_cutoff_envelope(distance) * mask
            radial_basis = self.radial_basis.call(distance)
            radial_hidden = self.radial_embedding.call_hidden(radial_basis)

            # Joint [E, H] @ [H, C + R] projection (eliminates narrow N=4 / K=4 GEMMs)
            out_layer = self.radial_embedding.layers[-1]
            mode_layer = self.radial_mode_head
            w_out = _to_tensor(out_layer.w, radial_hidden)
            w_mode = _to_tensor(mode_layer.w, radial_hidden)
            w_joint = torch.cat([w_out, w_mode], dim=1)
            b_out = (
                _to_tensor(out_layer.b, radial_hidden)
                if out_layer.b is not None
                else torch.zeros(
                    (w_out.shape[1],),
                    device=radial_hidden.device,
                    dtype=radial_hidden.dtype,
                )
            )
            b_mode = (
                _to_tensor(mode_layer.b, radial_hidden)
                if mode_layer.b is not None
                else torch.zeros(
                    (w_mode.shape[1],),
                    device=radial_hidden.device,
                    dtype=radial_hidden.dtype,
                )
            )
            b_joint = torch.cat([b_out, b_mode], dim=0)
            joint = torch.matmul(radial_hidden, w_joint) + b_joint
            c_dim = w_out.shape[1]
            radial = joint[:, :c_dim]
            modes = joint[:, c_dim:]
            if verbose:
                print(
                    f"[FlagGems][HIT-2] joint_radial_mode_proj "
                    f"hidden={tuple(radial_hidden.shape)} w_joint={tuple(w_joint.shape)}",
                    flush=True,
                )

            pair_index = (center_type * (self.ntypes + 1) + neighbor_type).to(
                torch.int64
            )
            pre_activation, base_shift = pair_latent
            scale_tbl, shift_tbl, mixing_tbl, _, _ = self.pair_film.heads(
                pre_activation, base_shift
            )
            if verbose:
                print(
                    f"[FlagGems][HIT-3] flag_gems_deepmd::dpa4c_edge_film_mode_env "
                    f"rad={tuple(radial.shape)} modes={tuple(modes.shape)} tbl={tuple(mixing_tbl.shape)}",
                    flush=True,
                )
            enveloped_amp = dpa4c_edge_film_mode_env(
                radial, modes, envelope[:, 0], pair_index, scale_tbl, shift_tbl, mixing_tbl
            )
            return (
                enveloped_amp,
                self.build_angular_basis(direction) * mask,
                envelope[:, 0],
                None,
            )
        return orig_build_edge(
            self, graph, atype, pair_latent, edge_hidden_bias, conditioned_spin
        )

    def _patched_aggregate_moments(
        self, amplitude, basis, envelope, spin_payload, spin_onsite, dst, n_total
    ):
        if (
            isinstance(amplitude, torch.Tensor)
            and amplitude.dtype == torch.float32
            and spin_payload is None
            and spin_onsite is None
        ):
            c_idx = _to_index_tensor(self.angular_channel_index, amplitude, torch.int64)
            h_idx = _to_index_tensor(self.angular_harmonic_index, amplitude, torch.int64)
            dst_i64 = dst.to(torch.int64)
            if verbose:
                print(
                    f"[FlagGems][HIT-4] flag_gems_deepmd::dpa4c_aggregate_moments "
                    f"amp={tuple(amplitude.shape)} basis={tuple(basis.shape)} n_total={n_total}",
                    flush=True,
                )
            return dpa4c_aggregate_moments(
                amplitude,
                basis,
                envelope,
                dst_i64,
                c_idx,
                h_idx,
                n_total,
                float(self._DEGREE_NORM_FLOOR),
            )
        return orig_agg_moments(
            self, amplitude, basis, envelope, spin_payload, spin_onsite, dst, n_total
        )

    with (
        dpa4c_pair_table_folding(force_single_state=force_single_state),
        patch.object(SwiGLUMLP, "call_hidden", _patched_call_hidden),
        patch.object(DescrptDPA4CDP, "build_edge_features", _patched_build_edge_features),
        patch.object(DescrptDPA4CDP, "aggregate_moments", _patched_aggregate_moments),
    ):
        yield


@contextmanager
def dpa4c_inference_context(
    library_dir: str | Path,
    *,
    enable_gpu_neighbor: bool = True,
):
    """Runtime context manager for FlagOS / DeePMD-kit DPA4C-Plus ``.pt2`` inference."""
    register_dpa4c_ops(library_dir)
    with ExitStack() as stack:
        if enable_gpu_neighbor:
            nbor_lib = _resolve_lib_path(library_dir, "libgpu_neighbor_graph.so")
            stack.enter_context(gpu_neighbor_search(lib_path=nbor_lib))
        yield


def _cli(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m flag_gems.experimental_ops.deepmd.dpa4c",
        description="Freeze a DPA4C-Plus model into an AOTInductor .pt2 with FlagGems Hygon ops.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_freeze = sub.add_parser("freeze", help="Export .pt checkpoint to optimized .pt2")
    p_freeze.add_argument("--lib-dir", type=Path, required=True, help="Directory with libdpa4c_ops.so")
    p_freeze.add_argument("-c", "--checkpoint", required=True, help="Input .pt checkpoint path")
    p_freeze.add_argument("-o", "--output", required=True, help="Output .pt2 package path")
    p_freeze.add_argument("--lower-kind", default="graph", help="DeePMD pt_expt lower-kind (default: graph)")
    p_freeze.add_argument("--multi-state", action="store_true", help="Disable single-charge-state table folding")
    p_freeze.add_argument("--quiet", action="store_true", help="Suppress [FlagGems][HIT-*] trace logs")

    args = parser.parse_args(argv)
    if args.cmd == "freeze":
        from deepmd.main import main as dp_main

        with dpa4c_export_context(
            args.lib_dir,
            force_single_state=not args.multi_state,
            verbose=not args.quiet,
        ):
            sys.argv = [
                "dp",
                "--pt-expt",
                "freeze",
                "-c",
                args.checkpoint,
                "-o",
                args.output,
                "--lower-kind",
                args.lower_kind,
            ]
            dp_main()


if __name__ == "__main__":
    _cli()
