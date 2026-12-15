"""Explicit FlagGems / FlagOS operators for DeepMD inference on Hygon BW1101."""

from pathlib import Path

import torch

from .concat_first import apply as concat_first
from .dpa4c import (
    dpa4c_aggregate_moments,
    dpa4c_angular_basis,
    dpa4c_build_edge_graph,
    dpa4c_counting_sort_csr,
    dpa4c_cutoff_envelope,
    dpa4c_edge_film_dense_mode_env,
    dpa4c_edge_film_mode_env,
    dpa4c_export_context,
    dpa4c_inference_context,
    dpa4c_neighbor_search,
    dpa4c_packed_l2_to_stf,
    dpa4c_pair_film_prologue,
    dpa4c_radial_swiglu,
    register_dpa4c_ops,
)
from .dpa4c_eager import (
    DEFAULT_EAGER_EXCLUDE,
    audit_aten_coverage,
    dpa4c_eager_context,
)
from .dpa4c_gemm_fusion import dpa4c_pair_table_folding
from .gpu_neighbor import gpu_neighbor_search, gpu_search_ijs
from .neighbors import HygonNeighbors
from .three_body import apply


def register_ops(library_dir):
    """Register the DeepMD schemas under ``flag_gems_deepmd``.

    Keep the returned library handle alive while using TorchScript DPA2 ops.
    If ``libdpa4c_ops.so`` is present in ``library_dir``, the DPA4C-Plus C++ custom ops
    are also loaded into the same ``flag_gems_deepmd`` namespace.
    """
    lib_dir = Path(library_dir)
    neighbors = HygonNeighbors(lib_dir)
    lib = torch.library.Library("flag_gems_deepmd", "FRAGMENT")
    lib.define("distance3(Tensor local, Tensor extended) -> Tensor")
    lib.define("select(Tensor coords, Tensor virtuals, int nloc, float cutoff, int nsel) -> Tensor?")
    lib.define(
        "three_body(Tensor x, Tensor types, Tensor sw, Tensor lookup, "
        "Tensor coefficients, Tensor info) -> Tensor"
    )
    lib.define("concat_first(Tensor angle, Tensor embedding, Tensor matrix, Tensor bias) -> Tensor")
    lib.impl("distance3", neighbors.distance, "CompositeImplicitAutograd")
    lib.impl("select", neighbors.select, "CompositeImplicitAutograd")
    lib.impl("three_body", apply, "CompositeImplicitAutograd")
    lib.impl("concat_first", concat_first, "CompositeImplicitAutograd")
    if (lib_dir / "libdpa4c_ops.so").is_file():
        register_dpa4c_ops(lib_dir)
    return lib


__all__ = [
    "register_ops",
    "register_dpa4c_ops",
    "dpa4c_export_context",
    "dpa4c_inference_context",
    "dpa4c_radial_swiglu",
    "dpa4c_edge_film_mode_env",
    "dpa4c_edge_film_dense_mode_env",
    "dpa4c_pair_film_prologue",
    "dpa4c_aggregate_moments",
    "dpa4c_counting_sort_csr",
    "dpa4c_angular_basis",
    "dpa4c_cutoff_envelope",
    "dpa4c_packed_l2_to_stf",
    "dpa4c_build_edge_graph",
    "dpa4c_neighbor_search",
    "dpa4c_pair_table_folding",
    "dpa4c_eager_context",
    "audit_aten_coverage",
    "DEFAULT_EAGER_EXCLUDE",
    "gpu_neighbor_search",
    "gpu_search_ijs",
]
