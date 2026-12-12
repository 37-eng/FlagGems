#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>

namespace {

__device__ __forceinline__ int wrap_cell(int idx, int n, int* img_shift) {
  int q = 0;
  if (idx < 0) {
    q = (idx - n + 1) / n;
  } else if (idx >= n) {
    q = idx / n;
  }
  *img_shift = q;
  return idx - q * n;
}

__global__ void assign_cells_periodic_kernel(
    const double* __restrict__ pos,       // [N, 3]
    const double* __restrict__ inv_cell,  // [9] row-major inv(cell)
    const double* __restrict__ cell,      // [9] row-major cell
    int n,
    int nx, int ny, int nz,
    double* __restrict__ pos_wrap,        // [N, 3]
    int32_t* __restrict__ wrap_img,       // [N, 3]
    int32_t* __restrict__ atom_cell,      // [N]
    int32_t* __restrict__ cell_count      // [nx*ny*nz]
) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;

  double x = pos[3 * i + 0];
  double y = pos[3 * i + 1];
  double z = pos[3 * i + 2];

  // frac = pos @ inv_cell
  double fx = x * inv_cell[0] + y * inv_cell[3] + z * inv_cell[6];
  double fy = x * inv_cell[1] + y * inv_cell[4] + z * inv_cell[7];
  double fz = x * inv_cell[2] + y * inv_cell[5] + z * inv_cell[8];

  int32_t wx = static_cast<int32_t>(floor(fx));
  int32_t wy = static_cast<int32_t>(floor(fy));
  int32_t wz = static_cast<int32_t>(floor(fz));

  double rfx = fx - static_cast<double>(wx);
  double rfy = fy - static_cast<double>(wy);
  double rfz = fz - static_cast<double>(wz);

  // Guard tiny floating-point edge where rfx == 1.0
  if (rfx >= 1.0) { rfx -= 1.0; wx += 1; } else if (rfx < 0.0) { rfx += 1.0; wx -= 1; }
  if (rfy >= 1.0) { rfy -= 1.0; wy += 1; } else if (rfy < 0.0) { rfy += 1.0; wy -= 1; }
  if (rfz >= 1.0) { rfz -= 1.0; wz += 1; } else if (rfz < 0.0) { rfz += 1.0; wz -= 1; }

  // pos_wrap = [rfx, rfy, rfz] @ cell
  pos_wrap[3 * i + 0] = rfx * cell[0] + rfy * cell[3] + rfz * cell[6];
  pos_wrap[3 * i + 1] = rfx * cell[1] + rfy * cell[4] + rfz * cell[7];
  pos_wrap[3 * i + 2] = rfx * cell[2] + rfy * cell[5] + rfz * cell[8];

  wrap_img[3 * i + 0] = wx;
  wrap_img[3 * i + 1] = wy;
  wrap_img[3 * i + 2] = wz;

  int cx = static_cast<int>(rfx * nx);
  int cy = static_cast<int>(rfy * ny);
  int cz = static_cast<int>(rfz * nz);
  if (cx < 0) cx = 0; else if (cx >= nx) cx = nx - 1;
  if (cy < 0) cy = 0; else if (cy >= ny) cy = ny - 1;
  if (cz < 0) cz = 0; else if (cz >= nz) cz = nz - 1;

  int cid = (cx * ny + cy) * nz + cz;
  atom_cell[i] = cid;
  atomicAdd(&cell_count[cid], 1);
}

__global__ void assign_cells_nonperiodic_kernel(
    const double* __restrict__ pos,       // [N, 3]
    double min_x, double min_y, double min_z,
    double inv_dx, double inv_dy, double inv_dz,
    int n,
    int nx, int ny, int nz,
    double* __restrict__ pos_wrap,        // [N, 3]
    int32_t* __restrict__ wrap_img,       // [N, 3]
    int32_t* __restrict__ atom_cell,      // [N]
    int32_t* __restrict__ cell_count      // [nx*ny*nz]
) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;

  double x = pos[3 * i + 0];
  double y = pos[3 * i + 1];
  double z = pos[3 * i + 2];

  pos_wrap[3 * i + 0] = x;
  pos_wrap[3 * i + 1] = y;
  pos_wrap[3 * i + 2] = z;
  wrap_img[3 * i + 0] = 0;
  wrap_img[3 * i + 1] = 0;
  wrap_img[3 * i + 2] = 0;

  int cx = static_cast<int>((x - min_x) * inv_dx);
  int cy = static_cast<int>((y - min_y) * inv_dy);
  int cz = static_cast<int>((z - min_z) * inv_dz);
  if (cx < 0) cx = 0; else if (cx >= nx) cx = nx - 1;
  if (cy < 0) cy = 0; else if (cy >= ny) cy = ny - 1;
  if (cz < 0) cz = 0; else if (cz >= nz) cz = nz - 1;

  int cid = (cx * ny + cy) * nz + cz;
  atom_cell[i] = cid;
  atomicAdd(&cell_count[cid], 1);
}

__global__ void scatter_atoms_kernel(
    const double* __restrict__ pos_wrap,     // [N, 3]
    const int32_t* __restrict__ wrap_img,    // [N, 3]
    const int32_t* __restrict__ atom_cell,   // [N]
    int32_t* __restrict__ cell_cursor,       // [n_cells]
    int n,
    int32_t* __restrict__ sorted_atoms,      // [N]
    double* __restrict__ sorted_pos,         // [N, 3]
    int32_t* __restrict__ sorted_wrap,       // [N, 3]
    int32_t* __restrict__ sorted_cell        // [N]
) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  int cid = atom_cell[i];
  int dst = atomicAdd(&cell_cursor[cid], 1);
  sorted_atoms[dst] = i;
  sorted_cell[dst] = cid;
  sorted_pos[3 * dst + 0] = pos_wrap[3 * i + 0];
  sorted_pos[3 * dst + 1] = pos_wrap[3 * i + 1];
  sorted_pos[3 * dst + 2] = pos_wrap[3 * i + 2];
  sorted_wrap[3 * dst + 0] = wrap_img[3 * i + 0];
  sorted_wrap[3 * dst + 1] = wrap_img[3 * i + 1];
  sorted_wrap[3 * dst + 2] = wrap_img[3 * i + 2];
}

__global__ void count_edges_kernel(
    const int32_t* __restrict__ sorted_atoms,
    const double* __restrict__ sorted_pos,
    const int32_t* __restrict__ sorted_cell,
    const int32_t* __restrict__ cell_offset,
    const double* __restrict__ cell,  // [9] or nullptr
    int n,
    int nx, int ny, int nz,
    int rx, int ry, int rz,
    int periodic,
    double rcut2,
    int32_t* __restrict__ edge_count  // indexed by original atom i
) {
  int s_i = blockIdx.x * blockDim.x + threadIdx.x;
  if (s_i >= n) return;

  int atom_i = sorted_atoms[s_i];
  int cid = sorted_cell[s_i];
  int cz = cid % nz;
  int tmp = cid / nz;
  int cy = tmp % ny;
  int cx = tmp / ny;

  double xi = sorted_pos[3 * s_i + 0];
  double yi = sorted_pos[3 * s_i + 1];
  double zi = sorted_pos[3 * s_i + 2];

  double c0 = 0.0, c1 = 0.0, c2 = 0.0;
  double c3 = 0.0, c4 = 0.0, c5 = 0.0;
  double c6 = 0.0, c7 = 0.0, c8 = 0.0;
  if (periodic) {
    c0 = cell[0]; c1 = cell[1]; c2 = cell[2];
    c3 = cell[3]; c4 = cell[4]; c5 = cell[5];
    c6 = cell[6]; c7 = cell[7]; c8 = cell[8];
  }

  int32_t count = 0;

  for (int dx = -rx; dx <= rx; ++dx) {
    int sx = 0, ncx = cx + dx;
    if (periodic) {
      ncx = wrap_cell(ncx, nx, &sx);
    } else if (ncx < 0 || ncx >= nx) {
      continue;
    }
    for (int dy = -ry; dy <= ry; ++dy) {
      int sy = 0, ncy = cy + dy;
      if (periodic) {
        ncy = wrap_cell(ncy, ny, &sy);
      } else if (ncy < 0 || ncy >= ny) {
        continue;
      }
      for (int dz = -rz; dz <= rz; ++dz) {
        int sz = 0, ncz = cz + dz;
        if (periodic) {
          ncz = wrap_cell(ncz, nz, &sz);
        } else if (ncz < 0 || ncz >= nz) {
          continue;
        }

        double shift_x = sx * c0 + sy * c3 + sz * c6;
        double shift_y = sx * c1 + sy * c4 + sz * c7;
        double shift_z = sx * c2 + sy * c5 + sz * c8;

        int ncid = (ncx * ny + ncy) * nz + ncz;
        int start = cell_offset[ncid];
        int end = cell_offset[ncid + 1];
        bool zero_shift = (sx == 0 && sy == 0 && sz == 0);

        for (int s_j = start; s_j < end; ++s_j) {
          if (zero_shift && s_j == s_i) continue;
          double rx_ij = (sorted_pos[3 * s_j + 0] - xi) + shift_x;
          double ry_ij = (sorted_pos[3 * s_j + 1] - yi) + shift_y;
          double rz_ij = (sorted_pos[3 * s_j + 2] - zi) + shift_z;
          double d2 = rx_ij * rx_ij + ry_ij * ry_ij + rz_ij * rz_ij;
          if (d2 < rcut2) {
            count += 1;
          }
        }
      }
    }
  }
  edge_count[atom_i] = count;
}

__global__ void emit_edges_kernel(
    const int32_t* __restrict__ sorted_atoms,
    const double* __restrict__ sorted_pos,
    const int32_t* __restrict__ sorted_wrap,
    const int32_t* __restrict__ sorted_cell,
    const int32_t* __restrict__ cell_offset,
    const int32_t* __restrict__ edge_offset,  // indexed by original atom i
    const double* __restrict__ cell,          // [9] or nullptr
    int n,
    int nx, int ny, int nz,
    int rx, int ry, int rz,
    int periodic,
    double rcut2,
    int64_t* __restrict__ out_ii,
    int64_t* __restrict__ out_jj,
    int64_t* __restrict__ out_ss
) {
  int s_i = blockIdx.x * blockDim.x + threadIdx.x;
  if (s_i >= n) return;

  int atom_i = sorted_atoms[s_i];
  int cid = sorted_cell[s_i];
  int cz = cid % nz;
  int tmp = cid / nz;
  int cy = tmp % ny;
  int cx = tmp / ny;

  double xi = sorted_pos[3 * s_i + 0];
  double yi = sorted_pos[3 * s_i + 1];
  double zi = sorted_pos[3 * s_i + 2];
  int32_t wxi = sorted_wrap[3 * s_i + 0];
  int32_t wyi = sorted_wrap[3 * s_i + 1];
  int32_t wzi = sorted_wrap[3 * s_i + 2];

  double c0 = 0.0, c1 = 0.0, c2 = 0.0;
  double c3 = 0.0, c4 = 0.0, c5 = 0.0;
  double c6 = 0.0, c7 = 0.0, c8 = 0.0;
  if (periodic) {
    c0 = cell[0]; c1 = cell[1]; c2 = cell[2];
    c3 = cell[3]; c4 = cell[4]; c5 = cell[5];
    c6 = cell[6]; c7 = cell[7]; c8 = cell[8];
  }

  int64_t write_pos = static_cast<int64_t>(edge_offset[atom_i]);

  for (int dx = -rx; dx <= rx; ++dx) {
    int sx = 0, ncx = cx + dx;
    if (periodic) {
      ncx = wrap_cell(ncx, nx, &sx);
    } else if (ncx < 0 || ncx >= nx) {
      continue;
    }
    for (int dy = -ry; dy <= ry; ++dy) {
      int sy = 0, ncy = cy + dy;
      if (periodic) {
        ncy = wrap_cell(ncy, ny, &sy);
      } else if (ncy < 0 || ncy >= ny) {
        continue;
      }
      for (int dz = -rz; dz <= rz; ++dz) {
        int sz = 0, ncz = cz + dz;
        if (periodic) {
          ncz = wrap_cell(ncz, nz, &sz);
        } else if (ncz < 0 || ncz >= nz) {
          continue;
        }

        double shift_x = sx * c0 + sy * c3 + sz * c6;
        double shift_y = sx * c1 + sy * c4 + sz * c7;
        double shift_z = sx * c2 + sy * c5 + sz * c8;

        int ncid = (ncx * ny + ncy) * nz + ncz;
        int start = cell_offset[ncid];
        int end = cell_offset[ncid + 1];
        bool zero_shift = (sx == 0 && sy == 0 && sz == 0);

        for (int s_j = start; s_j < end; ++s_j) {
          if (zero_shift && s_j == s_i) continue;
          double rx_ij = (sorted_pos[3 * s_j + 0] - xi) + shift_x;
          double ry_ij = (sorted_pos[3 * s_j + 1] - yi) + shift_y;
          double rz_ij = (sorted_pos[3 * s_j + 2] - zi) + shift_z;
          double d2 = rx_ij * rx_ij + ry_ij * ry_ij + rz_ij * rz_ij;
          if (d2 < rcut2) {
            out_ii[write_pos] = static_cast<int64_t>(atom_i);
            out_jj[write_pos] = static_cast<int64_t>(sorted_atoms[s_j]);
            if (periodic) {
              out_ss[3 * write_pos + 0] = static_cast<int64_t>(sx + wxi - sorted_wrap[3 * s_j + 0]);
              out_ss[3 * write_pos + 1] = static_cast<int64_t>(sy + wyi - sorted_wrap[3 * s_j + 1]);
              out_ss[3 * write_pos + 2] = static_cast<int64_t>(sz + wzi - sorted_wrap[3 * s_j + 2]);
            } else {
              out_ss[3 * write_pos + 0] = 0;
              out_ss[3 * write_pos + 1] = 0;
              out_ss[3 * write_pos + 2] = 0;
            }
            write_pos += 1;
          }
        }
      }
    }
  }
}

}  // namespace

extern "C" {

int hip_assign_cells_periodic(
    const double* pos, const double* inv_cell, const double* cell,
    int n, int nx, int ny, int nz,
    double* pos_wrap, int32_t* wrap_img, int32_t* atom_cell, int32_t* cell_count,
    hipStream_t stream
) {
  if (n <= 0) return 0;
  constexpr int kThreads = 256;
  int blocks = (n + kThreads - 1) / kThreads;
  hipLaunchKernelGGL(
      assign_cells_periodic_kernel, dim3(blocks), dim3(kThreads), 0, stream,
      pos, inv_cell, cell, n, nx, ny, nz, pos_wrap, wrap_img, atom_cell, cell_count);
  return static_cast<int>(hipGetLastError());
}

int hip_assign_cells_nonperiodic(
    const double* pos,
    double min_x, double min_y, double min_z,
    double inv_dx, double inv_dy, double inv_dz,
    int n, int nx, int ny, int nz,
    double* pos_wrap, int32_t* wrap_img, int32_t* atom_cell, int32_t* cell_count,
    hipStream_t stream
) {
  if (n <= 0) return 0;
  constexpr int kThreads = 256;
  int blocks = (n + kThreads - 1) / kThreads;
  hipLaunchKernelGGL(
      assign_cells_nonperiodic_kernel, dim3(blocks), dim3(kThreads), 0, stream,
      pos, min_x, min_y, min_z, inv_dx, inv_dy, inv_dz, n, nx, ny, nz,
      pos_wrap, wrap_img, atom_cell, cell_count);
  return static_cast<int>(hipGetLastError());
}

int hip_scatter_atoms(
    const double* pos_wrap, const int32_t* wrap_img, const int32_t* atom_cell,
    int32_t* cell_cursor, int n,
    int32_t* sorted_atoms, double* sorted_pos, int32_t* sorted_wrap, int32_t* sorted_cell,
    hipStream_t stream
) {
  if (n <= 0) return 0;
  constexpr int kThreads = 256;
  int blocks = (n + kThreads - 1) / kThreads;
  hipLaunchKernelGGL(
      scatter_atoms_kernel, dim3(blocks), dim3(kThreads), 0, stream,
      pos_wrap, wrap_img, atom_cell, cell_cursor, n,
      sorted_atoms, sorted_pos, sorted_wrap, sorted_cell);
  return static_cast<int>(hipGetLastError());
}

int hip_count_edges(
    const int32_t* sorted_atoms, const double* sorted_pos, const int32_t* sorted_cell,
    const int32_t* cell_offset, const double* cell,
    int n, int nx, int ny, int nz, int rx, int ry, int rz, int periodic, double rcut2,
    int32_t* edge_count, hipStream_t stream
) {
  if (n <= 0) return 0;
  constexpr int kThreads = 256;
  int blocks = (n + kThreads - 1) / kThreads;
  hipLaunchKernelGGL(
      count_edges_kernel, dim3(blocks), dim3(kThreads), 0, stream,
      sorted_atoms, sorted_pos, sorted_cell, cell_offset, cell,
      n, nx, ny, nz, rx, ry, rz, periodic, rcut2, edge_count);
  return static_cast<int>(hipGetLastError());
}

int hip_emit_edges(
    const int32_t* sorted_atoms, const double* sorted_pos, const int32_t* sorted_wrap,
    const int32_t* sorted_cell, const int32_t* cell_offset, const int32_t* edge_offset,
    const double* cell,
    int n, int nx, int ny, int nz, int rx, int ry, int rz, int periodic, double rcut2,
    int64_t* out_ii, int64_t* out_jj, int64_t* out_ss, hipStream_t stream
) {
  if (n <= 0) return 0;
  constexpr int kThreads = 256;
  int blocks = (n + kThreads - 1) / kThreads;
  hipLaunchKernelGGL(
      emit_edges_kernel, dim3(blocks), dim3(kThreads), 0, stream,
      sorted_atoms, sorted_pos, sorted_wrap, sorted_cell, cell_offset, edge_offset,
      cell, n, nx, ny, nz, rx, ry, rz, periodic, rcut2, out_ii, out_jj, out_ss);
  return static_cast<int>(hipGetLastError());
}

}  // extern "C"
