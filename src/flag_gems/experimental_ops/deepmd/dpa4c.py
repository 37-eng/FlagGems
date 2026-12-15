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


def dpa4c_counting_sort_csr(
    keys: torch.Tensor,
    mask: torch.Tensor,
    n_nodes: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """O(E) stable GPU counting-sort CSR replacing aten::sort + searchsorted."""
    return torch.ops.flag_gems_deepmd.dpa4c_counting_sort_csr(keys, mask, int(n_nodes))


def dpa4c_angular_basis(direction: torch.Tensor, lmax: int) -> torch.Tensor:
    """Fused real Cartesian spherical harmonics (lmax <= 4) with closed-form backward."""
    return torch.ops.flag_gems_deepmd.dpa4c_angular_basis(direction, int(lmax))


def dpa4c_cutoff_envelope(distance: torch.Tensor, rcut: float) -> torch.Tensor:
    """Fused C3 quintic cutoff envelope with closed-form polynomial backward."""
    return torch.ops.flag_gems_deepmd.dpa4c_cutoff_envelope(distance, float(rcut))


def dpa4c_packed_l2_to_stf(packed: torch.Tensor) -> torch.Tensor:
    """Fused degree-2 packed-to-STF 3x3 conversion with closed-form backward."""
    return torch.ops.flag_gems_deepmd.dpa4c_packed_l2_to_stf(packed)


def dpa4c_build_edge_graph(
    i_idx: torch.Tensor,
    j_idx: torch.Tensor,
    shifts: torch.Tensor,
    nf_id: torch.Tensor,
    coord: torch.Tensor,
    box: torch.Tensor | None,
    frame_offsets: torch.Tensor,
    edge_capacity: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused single-kernel edge-vector computation and guard padding."""
    return torch.ops.flag_gems_deepmd.dpa4c_build_edge_graph(
        i_idx, j_idx, shifts, nf_id, coord, box, frame_offsets, int(edge_capacity)
    )


def dpa4c_pair_film_prologue(
    pre_act_tbl: torch.Tensor,
    pair_idx: torch.Tensor,
    bias: torch.Tensor,
    edge_frame_idx: torch.Tensor,
) -> torch.Tensor:
    """Fused pair_latent gather + frame bias addition + SwiGLU for unfolded OrderedPairFiLM."""
    return torch.ops.flag_gems_deepmd.dpa4c_pair_film_prologue(
        pre_act_tbl, pair_idx, bias, edge_frame_idx
    )


def dpa4c_edge_film_dense_mode_env(
    radial: torch.Tensor,
    modes: torch.Tensor,
    envelope: torch.Tensor,
    pair_idx: torch.Tensor,
    raw_logits: torch.Tensor,
    base_shift_tbl: torch.Tensor,
    output_scale: float = 0.1,
) -> torch.Tensor:
    """Fused scaled tanh heads + base_shift gather + FiLM + radial mode dot + envelope."""
    return torch.ops.flag_gems_deepmd.dpa4c_edge_film_dense_mode_env(
        radial, modes, envelope, pair_idx, raw_logits, base_shift_tbl, float(output_scale)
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
    enable_pair_table_folding: bool = True,
    verbose: bool = False,
):
    """Enable all FlagGems DPA4C-Plus operator fusions during ``dp --pt-expt freeze`` or eager runs."""
    from deepmd.dpmodel.descriptor.dpa4c import DescrptDPA4C as DescrptDPA4CDP
    from deepmd.dpmodel.descriptor.dpa4c import SwiGLUMLP
    import deepmd.dpmodel.descriptor.dpa4c_nn.geometry as dpa4c_geometry
    import deepmd.dpmodel.descriptor.dpa4c_nn.readout as dpa4c_readout
    import deepmd.dpmodel.utils.neighbor_graph.builder as nbor_builder
    import deepmd.dpmodel.utils.neighbor_graph.csr as nbor_csr
    import deepmd.dpmodel.utils.neighbor_graph.from_ijs as nbor_from_ijs
    from deepmd.pt_expt.descriptor.dpa4c import DescrptDPA4C as DescrptDPA4CPT

    register_dpa4c_ops(library_dir)

    orig_evaluate_graph = DescrptDPA4CDP.evaluate_graph
    orig_call_hidden = SwiGLUMLP.call_hidden
    orig_build_edge = DescrptDPA4CDP.build_edge_features
    orig_agg_moments = DescrptDPA4CDP.aggregate_moments
    orig_build_edge_csr = nbor_csr.build_edge_csr
    orig_build_angular_basis = DescrptDPA4CDP.build_angular_basis
    orig_cutoff_envelope = DescrptDPA4CPT.evaluate_cutoff_envelope
    orig_packed_l2_to_stf = dpa4c_geometry.packed_l2_to_stf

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
        is_compact_bias = (
            isinstance(edge_hidden_bias, tuple) and len(edge_hidden_bias) == 2
        )
        can_joint = (
            isinstance(graph.edge_vec, torch.Tensor)
            and graph.edge_vec.dtype == torch.float32
            and conditioned_spin is None
            and self.radial_mode_head is not None
            and self.radial_modes in (2, 4)
        )
        if can_joint and edge_hidden_bias is not None:
            bias_t, edge_frame_idx = (
                edge_hidden_bias
                if is_compact_bias
                else (
                    edge_hidden_bias,
                    graph.edge_index[1].new_empty((0,), dtype=torch.int64),
                )
            )
            can_joint = (
                self.pair_film.spin_channels == 0
                and len(self.pair_film.network.layers) == 2
                and isinstance(pair_latent[0], torch.Tensor)
                and pair_latent[0].dtype == torch.float32
                and isinstance(bias_t, torch.Tensor)
                and bias_t.is_cuda
                and bias_t.dtype == torch.float32
            )
            if not can_joint:
                if is_compact_bias:
                    edge_hidden_bias = (
                        bias_t.index_select(0, edge_frame_idx)
                        if edge_frame_idx.numel() > 0
                        else bias_t.expand(graph.edge_index.shape[1], -1)
                    )
                return orig_build_edge(
                    self, graph, atype, pair_latent, edge_hidden_bias, conditioned_spin
                )
        if can_joint:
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
            if edge_hidden_bias is None:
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
            else:
                h_pair = dpa4c_pair_film_prologue(
                    pre_activation.detach(),
                    pair_index,
                    bias_t.detach(),
                    edge_frame_idx,
                )
                w_pair_out = _to_tensor(
                    self.pair_film.network.layers[-1].w, h_pair
                ).detach()
                raw_logits = torch.matmul(h_pair, w_pair_out)
                if verbose:
                    print(
                        f"[FlagGems][HIT-3B] unfolded_pair_film_fused "
                        f"h_pair={tuple(h_pair.shape)} w_out={tuple(w_pair_out.shape)}",
                        flush=True,
                    )
                enveloped_amp = dpa4c_edge_film_dense_mode_env(
                    radial,
                    modes,
                    envelope[:, 0],
                    pair_index,
                    raw_logits,
                    base_shift.detach(),
                    float(self.pair_film.network.output_scale),
                )
            return (
                enveloped_amp,
                self.build_angular_basis(direction) * mask,
                envelope[:, 0],
                None,
            )
        if is_compact_bias:
            bias_t, edge_frame_idx = edge_hidden_bias
            edge_hidden_bias = (
                bias_t.index_select(0, edge_frame_idx)
                if edge_frame_idx.numel() > 0
                else bias_t.expand(graph.edge_index.shape[1], -1)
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

    def _patched_build_edge_csr(
        edge_index, edge_vec, edge_mask, n_nodes, canonicalize=False
    ):
        if (
            isinstance(edge_index, torch.Tensor)
            and isinstance(edge_mask, torch.Tensor)
            and edge_index.is_cuda
            and edge_mask.is_cuda
            and not (_FakeTensor and isinstance(edge_index, _FakeTensor))
            and edge_index.dim() == 2
            and edge_index.dtype in (torch.int32, torch.int64)
            and isinstance(n_nodes, int)
            and 0 <= n_nodes < 262144
        ):
            dst_order, dst_row_ptr = dpa4c_counting_sort_csr(
                edge_index[1], edge_mask, n_nodes
            )
            if canonicalize:
                edge_index = torch.index_select(edge_index, 1, dst_order)
                edge_vec = torch.index_select(edge_vec, 0, dst_order)
                edge_mask = torch.index_select(edge_mask, 0, dst_order)
                dst_order = torch.arange(
                    edge_index.shape[1],
                    dtype=edge_index.dtype,
                    device=edge_index.device,
                )
            src_order, src_row_ptr = dpa4c_counting_sort_csr(
                edge_index[0], edge_mask, n_nodes
            )
            if verbose:
                print(
                    f"[FlagGems][HIT-5] flag_gems_deepmd::dpa4c_counting_sort_csr "
                    f"E={edge_index.shape[1]} n_nodes={n_nodes}",
                    flush=True,
                )
            return (
                edge_index,
                edge_vec,
                edge_mask,
                dst_order,
                dst_row_ptr,
                src_order,
                src_row_ptr,
            )
        return orig_build_edge_csr(
            edge_index, edge_vec, edge_mask, n_nodes, canonicalize=canonicalize
        )

    def _patched_build_angular_basis(self, direction):
        if (
            isinstance(direction, torch.Tensor)
            and direction.is_cuda
            and direction.dtype == torch.float32
            and direction.ndim == 2
            and direction.shape[1] == 3
            and 0 <= int(self.lmax) <= 4
        ):
            if verbose:
                print(
                    f"[FlagGems][HIT-6] flag_gems_deepmd::dpa4c_angular_basis "
                    f"dir={tuple(direction.shape)} lmax={self.lmax}",
                    flush=True,
                )
            return dpa4c_angular_basis(direction, int(self.lmax))
        return orig_build_angular_basis(self, direction)

    def _patched_cutoff_envelope(self, distance):
        if (
            isinstance(distance, torch.Tensor)
            and distance.is_cuda
            and distance.dtype == torch.float32
        ):
            if verbose:
                print(
                    f"[FlagGems][HIT-7] flag_gems_deepmd::dpa4c_cutoff_envelope "
                    f"dist={tuple(distance.shape)} rcut={self.rcut}",
                    flush=True,
                )
            return dpa4c_cutoff_envelope(distance, float(self.rcut))
        return orig_cutoff_envelope(self, distance)

    def _patched_packed_l2_to_stf(packed):
        if (
            isinstance(packed, torch.Tensor)
            and packed.is_cuda
            and packed.dtype == torch.float32
            and packed.ndim >= 1
            and packed.shape[-1] == 5
        ):
            if verbose:
                print(
                    f"[FlagGems][HIT-8] flag_gems_deepmd::dpa4c_packed_l2_to_stf "
                    f"packed={tuple(packed.shape)}",
                    flush=True,
                )
            return dpa4c_packed_l2_to_stf(packed)
        return orig_packed_l2_to_stf(packed)

    def _patched_evaluate_graph_unfolded(
        self, graph, atype, type_embedding, spin=None, charge_spin=None
    ):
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
        if self.charge_spin_embedding is not None:
            type_shift, pair_hidden_bias = self.charge_spin_embedding.call(charge_spin)
            frame_index = frame_id_from_n_node(graph.n_node, n_total)
            type_shift = self.gather_rows(type_shift, frame_index, xp)
            if (
                isinstance(graph.edge_vec, torch.Tensor)
                and graph.edge_vec.is_cuda
                and graph.edge_vec.dtype == torch.float32
                and self.pair_film.spin_channels == 0
                and len(self.pair_film.network.layers) == 2
            ):
                if graph.n_node.shape[0] == 1:
                    edge_frame_idx = dst.new_empty((0,), dtype=torch.int64)
                else:
                    edge_frame_idx = self.gather_rows(frame_index, dst, xp)
                edge_hidden_bias = (pair_hidden_bias, edge_frame_idx)
            else:
                edge_hidden_bias = self.gather_rows(
                    pair_hidden_bias,
                    self.gather_rows(frame_index, dst, xp),
                    xp,
                )

        center_type_embedding = self.build_center_type_features(
            type_embedding, atype, type_shift
        )
        pair_latent = self.pair_film.pair_latent(type_embedding)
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
            None
            if conditioned_spin is None
            else self.spin.onsite_payload(conditioned_spin, atype),
            dst,
            n_total,
        )
        return (
            self.build_invariant_descriptor(moments, center_type_embedding, divisors),
            envelope[:, None],
        )

    pair_ctx = (
        dpa4c_pair_table_folding(force_single_state=force_single_state)
        if enable_pair_table_folding
        else patch.object(DescrptDPA4CDP, "evaluate_graph", _patched_evaluate_graph_unfolded)
    )

    with (
        pair_ctx,
        patch.object(SwiGLUMLP, "call_hidden", _patched_call_hidden),
        patch.object(DescrptDPA4CDP, "build_edge_features", _patched_build_edge_features),
        patch.object(DescrptDPA4CDP, "aggregate_moments", _patched_aggregate_moments),
        patch.object(nbor_csr, "build_edge_csr", _patched_build_edge_csr),
        patch.object(nbor_from_ijs, "build_edge_csr", _patched_build_edge_csr),
        patch.object(nbor_builder, "build_edge_csr", _patched_build_edge_csr),
        patch.object(DescrptDPA4CDP, "build_angular_basis", _patched_build_angular_basis),
        patch.object(DescrptDPA4CPT, "evaluate_cutoff_envelope", _patched_cutoff_envelope),
        patch.object(dpa4c_geometry, "packed_l2_to_stf", _patched_packed_l2_to_stf),
        patch.object(dpa4c_readout, "packed_l2_to_stf", _patched_packed_l2_to_stf),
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
