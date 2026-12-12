import ctypes
from pathlib import Path

import torch

from flag_gems.ops._hygon_deepmd import is_gfx938


class HygonNeighbors:
    def __init__(self, library_dir):
        path = Path(library_dir)
        self.distance_lib = ctypes.CDLL(str(path / "libdistance3.so"))
        self.neighbor_lib = ctypes.CDLL(str(path / "libneighbor_fp32.so"))
        ptr = ctypes.c_void_p
        self.distance_kernel = self.distance_lib.launch_distance3
        self.distance_kernel.argtypes = [ptr]*3 + [ctypes.c_int64]*3 + [ctypes.c_bool, ptr]
        self.distance_kernel.restype = ctypes.c_int
        self.neighbor_kernel = self.neighbor_lib.launch_select_neighbors
        self.neighbor_kernel.argtypes = [ptr]*2 + [ctypes.c_int]*3 + [ctypes.c_float] + [ptr]*3
        self.neighbor_kernel.restype = ctypes.c_int

    def distance(self, local, extended):
        same_batch = local.ndim == extended.ndim == 3 and local.shape[0] == extended.shape[0]
        if (not same_batch or local.shape[2] != 3 or extended.shape[2] != 3
                or not 0 < local.shape[0] <= 65535 or local.shape[1] == 0 or extended.shape[1] == 0
                or local.dtype != extended.dtype or local.dtype != torch.float32
                or local.device != extended.device or not is_gfx938(local.device)
                or local.requires_grad or extended.requires_grad):
            return torch.linalg.vector_norm(extended.unsqueeze(1) - local.unsqueeze(2), dim=-1)
        local, extended = local.contiguous(), extended.contiguous()
        batch, nloc, _ = local.shape
        nall = extended.shape[1]
        out = local.new_empty((batch, nloc, nall))
        with torch.cuda.device(local.device):
            stream = torch.cuda.current_stream(local.device).cuda_stream
            status = self.distance_kernel(local.data_ptr(), extended.data_ptr(), out.data_ptr(),
                                          batch, nloc, nall, False, stream)
        if status:
            raise RuntimeError(f"HIP distance3 launch failed with status {status}")
        return out

    def select(self, coordinates, virtuals, nloc, cutoff, nsel):
        if (coordinates.ndim != 3 or coordinates.shape[0] != 1 or coordinates.shape[2] != 3
                or virtuals.shape != coordinates.shape[:2] or virtuals.dtype != torch.bool
                or virtuals.device != coordinates.device or coordinates.dtype != torch.float32
                or coordinates.requires_grad or not is_gfx938(coordinates.device)
                or not 0 < nloc <= coordinates.shape[1] < (1 << 30)
                or not 0 < nsel <= 128 or not 0 < cutoff < 1e10):
            return None
        coordinates, virtuals = coordinates.contiguous(), virtuals.contiguous()
        out = coordinates.new_empty((1, nloc, nsel), dtype=torch.int64)
        flags = coordinates.new_zeros(nloc, dtype=torch.int32)
        with torch.cuda.device(coordinates.device):
            stream = torch.cuda.current_stream(coordinates.device).cuda_stream
            status = self.neighbor_kernel(coordinates.data_ptr(), virtuals.data_ptr(),
                                          coordinates.shape[1], nloc, nsel, cutoff,
                                          out.data_ptr(), flags.data_ptr(), stream)
        if status:
            raise RuntimeError(f"HIP neighbor launch failed with status {status}")
        rows = torch.nonzero(flags).flatten()
        if rows.numel() > 256:
            return None
        if rows.numel():
            masked = torch.where(virtuals.unsqueeze(-1),
                                 coordinates.max() + 2.0 * cutoff, coordinates)
            rr = self.distance(masked.index_select(1, rows), masked)
            rr[:, torch.arange(rows.numel(), device=rr.device), rows] -= 1
            values, indices = torch.topk(rr, min(nsel+1, rr.shape[-1]), largest=False)
            indices = indices[:, :, 1:].masked_fill(values[:, :, 1:] > cutoff, -1)
            if indices.shape[-1] < nsel:
                indices = torch.nn.functional.pad(indices, (0, nsel-indices.shape[-1]), value=-1)
            out.index_copy_(1, rows, indices)
        return out
