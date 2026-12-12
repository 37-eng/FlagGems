"""Pure-GPU O(N) cell-list neighbor graph builder for Hygon BW1101 (HIP).

Drop-in replacement for ``vesin_search_ijs`` in ``deepmd.pt_expt.utils.vesin_graph_builder``,
eliminating CPU cell-list search and Host-to-Device edge transfers.
"""

from __future__ import annotations

from contextlib import contextmanager
import ctypes
import math
import os
from pathlib import Path
from unittest.mock import patch

import torch

_LIB: ctypes.CDLL | None = None


def _load_lib(lib_path: str | Path | None = None) -> ctypes.CDLL:
    global _LIB
    if _LIB is not None and lib_path is None:
        return _LIB
    if lib_path is None:
        env_path = os.environ.get("HYGON_GPU_NEIGHBOR_LIB")
        if env_path:
            lib_path = Path(env_path)
        else:
            lib_path = Path(__file__).resolve().parent / "libgpu_neighbor_graph.so"
    lib = ctypes.CDLL(str(lib_path))

    c_vp = ctypes.c_void_p
    c_i = ctypes.c_int
    c_d = ctypes.c_double

    lib.hip_assign_cells_periodic.argtypes = [
        c_vp, c_vp, c_vp, c_i, c_i, c_i, c_i, c_vp, c_vp, c_vp, c_vp, c_vp
    ]
    lib.hip_assign_cells_periodic.restype = c_i

    lib.hip_assign_cells_nonperiodic.argtypes = [
        c_vp, c_d, c_d, c_d, c_d, c_d, c_d, c_i, c_i, c_i, c_i, c_vp, c_vp, c_vp, c_vp, c_vp
    ]
    lib.hip_assign_cells_nonperiodic.restype = c_i

    lib.hip_scatter_atoms.argtypes = [
        c_vp, c_vp, c_vp, c_vp, c_i, c_vp, c_vp, c_vp, c_vp, c_vp
    ]
    lib.hip_scatter_atoms.restype = c_i

    lib.hip_count_edges.argtypes = [
        c_vp, c_vp, c_vp, c_vp, c_vp, c_i, c_i, c_i, c_i, c_i, c_i, c_i, c_i, c_d, c_vp, c_vp
    ]
    lib.hip_count_edges.restype = c_i

    lib.hip_emit_edges.argtypes = [
        c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
        c_i, c_i, c_i, c_i, c_i, c_i, c_i, c_i, c_d,
        c_vp, c_vp, c_vp, c_vp
    ]
    lib.hip_emit_edges.restype = c_i

    if lib_path is None or _LIB is None:
        _LIB = lib
    return lib


def _check(rc: int, name: str) -> None:
    if rc != 0:
        raise RuntimeError(f"{name} failed with HIP error code {rc}")


def gpu_search_ijs(
    positions: torch.Tensor,
    cell: torch.Tensor | None,
    periodic: bool,
    rcut: float,
    device: torch.device,
    lib_path: str | Path | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """GPU cell-list neighbor search returning (ii, jj, ss) as int64 on ``device``."""
    lib = _load_lib(lib_path)
    pos64 = positions.detach().to(device=device, dtype=torch.float64).contiguous()
    n = int(pos64.shape[0])
    if n == 0:
        empty_i = torch.zeros((0,), dtype=torch.int64, device=device)
        empty_s = torch.zeros((0, 3), dtype=torch.int64, device=device)
        return empty_i, empty_i, empty_s

    stream = ctypes.c_void_p(torch.cuda.current_stream(device).cuda_stream)
    rcut_f = float(rcut)
    rcut2 = rcut_f * rcut_f

    max_cells_per_axis = 64

    if periodic:
        cell64 = cell.detach().to(device=device, dtype=torch.float64).reshape(3, 3).contiguous()
        inv_cell64 = torch.linalg.inv(cell64).contiguous()
        # Perpendicular heights of the triclinic cell: h_k = 1 / ||inv_cell[:, k]||
        heights = (1.0 / torch.linalg.norm(inv_cell64, dim=0)).cpu().tolist()
        dims = [max(1, min(max_cells_per_axis, int(math.floor(h / rcut_f)))) for h in heights]
        nx, ny, nz = dims
        rx = max(1, int(math.ceil(rcut_f / (heights[0] / nx))))
        ry = max(1, int(math.ceil(rcut_f / (heights[1] / ny))))
        rz = max(1, int(math.ceil(rcut_f / (heights[2] / nz))))
    else:
        cell64 = None
        inv_cell64 = None
        p_min = pos64.min(dim=0).values.cpu().tolist()
        p_max = pos64.max(dim=0).values.cpu().tolist()
        spans = [max(p_max[k] - p_min[k], 1e-6) for k in range(3)]
        dims = [max(1, min(max_cells_per_axis, int(math.floor(s / rcut_f)))) for s in spans]
        nx, ny, nz = dims
        dx = spans[0] / nx
        dy = spans[1] / ny
        dz = spans[2] / nz
        rx = max(1, int(math.ceil(rcut_f / dx)))
        ry = max(1, int(math.ceil(rcut_f / dy)))
        rz = max(1, int(math.ceil(rcut_f / dz)))

    n_cells = nx * ny * nz

    pos_wrap = torch.empty((n, 3), dtype=torch.float64, device=device)
    wrap_img = torch.empty((n, 3), dtype=torch.int32, device=device)
    atom_cell = torch.empty((n,), dtype=torch.int32, device=device)
    cell_count = torch.zeros((n_cells,), dtype=torch.int32, device=device)

    if periodic:
        _check(
            lib.hip_assign_cells_periodic(
                ctypes.c_void_p(pos64.data_ptr()),
                ctypes.c_void_p(inv_cell64.data_ptr()),
                ctypes.c_void_p(cell64.data_ptr()),
                n, nx, ny, nz,
                ctypes.c_void_p(pos_wrap.data_ptr()),
                ctypes.c_void_p(wrap_img.data_ptr()),
                ctypes.c_void_p(atom_cell.data_ptr()),
                ctypes.c_void_p(cell_count.data_ptr()),
                stream,
            ),
            "hip_assign_cells_periodic",
        )
    else:
        _check(
            lib.hip_assign_cells_nonperiodic(
                ctypes.c_void_p(pos64.data_ptr()),
                p_min[0], p_min[1], p_min[2],
                1.0 / dx, 1.0 / dy, 1.0 / dz,
                n, nx, ny, nz,
                ctypes.c_void_p(pos_wrap.data_ptr()),
                ctypes.c_void_p(wrap_img.data_ptr()),
                ctypes.c_void_p(atom_cell.data_ptr()),
                ctypes.c_void_p(cell_count.data_ptr()),
                stream,
            ),
            "hip_assign_cells_nonperiodic",
        )

    cell_offset = torch.empty((n_cells + 1,), dtype=torch.int32, device=device)
    cell_offset[0] = 0
    torch.cumsum(cell_count, dim=0, dtype=torch.int32, out=cell_offset[1:])
    cell_cursor = cell_offset[:-1].clone()

    sorted_atoms = torch.empty((n,), dtype=torch.int32, device=device)
    sorted_pos = torch.empty((n, 3), dtype=torch.float64, device=device)
    sorted_wrap = torch.empty((n, 3), dtype=torch.int32, device=device)
    sorted_cell = torch.empty((n,), dtype=torch.int32, device=device)

    _check(
        lib.hip_scatter_atoms(
            ctypes.c_void_p(pos_wrap.data_ptr()),
            ctypes.c_void_p(wrap_img.data_ptr()),
            ctypes.c_void_p(atom_cell.data_ptr()),
            ctypes.c_void_p(cell_cursor.data_ptr()),
            n,
            ctypes.c_void_p(sorted_atoms.data_ptr()),
            ctypes.c_void_p(sorted_pos.data_ptr()),
            ctypes.c_void_p(sorted_wrap.data_ptr()),
            ctypes.c_void_p(sorted_cell.data_ptr()),
            stream,
        ),
        "hip_scatter_atoms",
    )

    edge_count = torch.empty((n,), dtype=torch.int32, device=device)
    cell_ptr = ctypes.c_void_p(cell64.data_ptr()) if periodic else ctypes.c_void_p(0)

    _check(
        lib.hip_count_edges(
            ctypes.c_void_p(sorted_atoms.data_ptr()),
            ctypes.c_void_p(sorted_pos.data_ptr()),
            ctypes.c_void_p(sorted_cell.data_ptr()),
            ctypes.c_void_p(cell_offset.data_ptr()),
            cell_ptr,
            n, nx, ny, nz, rx, ry, rz, 1 if periodic else 0, rcut2,
            ctypes.c_void_p(edge_count.data_ptr()),
            stream,
        ),
        "hip_count_edges",
    )

    edge_offset = torch.empty((n + 1,), dtype=torch.int32, device=device)
    edge_offset[0] = 0
    torch.cumsum(edge_count, dim=0, dtype=torch.int32, out=edge_offset[1:])
    total_edges = int(edge_offset[-1].item())

    out_ii = torch.empty((total_edges,), dtype=torch.int64, device=device)
    out_jj = torch.empty((total_edges,), dtype=torch.int64, device=device)
    out_ss = torch.empty((total_edges, 3), dtype=torch.int64, device=device)

    if total_edges > 0:
        _check(
            lib.hip_emit_edges(
                ctypes.c_void_p(sorted_atoms.data_ptr()),
                ctypes.c_void_p(sorted_pos.data_ptr()),
                ctypes.c_void_p(sorted_wrap.data_ptr()),
                ctypes.c_void_p(sorted_cell.data_ptr()),
                ctypes.c_void_p(cell_offset.data_ptr()),
                ctypes.c_void_p(edge_offset.data_ptr()),
                cell_ptr,
                n, nx, ny, nz, rx, ry, rz, 1 if periodic else 0, rcut2,
                ctypes.c_void_p(out_ii.data_ptr()),
                ctypes.c_void_p(out_jj.data_ptr()),
                ctypes.c_void_p(out_ss.data_ptr()),
                stream,
            ),
            "hip_emit_edges",
        )

    return out_ii, out_jj, out_ss


@contextmanager
def gpu_neighbor_search(lib_path: str | Path | None = None):
    """Patch DeePMD pt_expt's vesin graph builder to use the Hygon GPU cell list."""
    from deepmd.pt_expt.utils import vesin_graph_builder, vesin_neighbor_list

    _load_lib(lib_path)

    def _search(positions, cell, periodic, rcut, device):
        return gpu_search_ijs(positions, cell, periodic, rcut, device, lib_path=lib_path)

    with (
        patch.object(vesin_graph_builder, "is_vesin_torch_available", return_value=True),
        patch.object(vesin_neighbor_list, "is_vesin_torch_available", return_value=True),
        patch.object(vesin_graph_builder, "vesin_search_ijs", _search),
    ):
        yield
