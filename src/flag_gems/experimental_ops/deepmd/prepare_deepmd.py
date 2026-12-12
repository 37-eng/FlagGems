"""Prepare isolated DeePMD 3.2.0 adapters for freezing an experimental model."""

import argparse
from pathlib import Path


NEIGHBOR_DISPATCH = """    if cap_neighbors and not distinguish_types:
        selected = torch.ops.flag_gems_deepmd.select(
            coord.view(batch_size, nall, 3).detach(), atype < 0, nloc, rcut, sum(sel)
        )
        if selected is not None:
            return selected

"""

DISTANCE_REFERENCE = """    # Calculate displacement vectors.
    diff = vcoord_xyz.unsqueeze(1) - vcoord_local_xyz.unsqueeze(2)
    assert diff.shape == (batch_size, nloc, nall, 3)
    # nloc x nall
    rr = torch.linalg.norm(diff, dim=-1)
"""

DISTANCE_DISPATCH = """    # Neighbor selection uses integer indices and does not differentiate distance.
    rr = torch.ops.flag_gems_deepmd.distance3(
        vcoord_local_xyz.detach(), vcoord_xyz.detach()
    )
"""

THREE_BODY_DISPATCH = (
    '        if self.compress and self.tebd_input_mode == "strip" and self.smooth'
    " and nnei == 40 and self.filter_neuron[-1] == 32:\n"
    """\
            assert type_embedding is not None
            nei_type = torch.gather(extended_atype, 1, nlist.reshape(nb, nloc * nnei))
            nei_type = nei_type.reshape(nfnl, nnei)
            nei_type = torch.where(nei_type >= 0, nei_type,
                                   torch.full_like(nei_type, type_embedding.shape[0] - 1))
            res = torch.ops.flag_gems_deepmd.three_body(
                env_ij.contiguous(), nei_type, sw.reshape(nfnl, nnei),
                self.type_embd_data.detach(), self.compress_data[0].detach(),
                self.compress_info[0].cpu())
            res = res * (1.0 / float(self.nnei) / float(self.nnei))
            return res.view(nframes, nloc, 32), None, None, None, sw
"""
)


def replace_once(source, before, after, filename):
    if source.count(before) != 1:
        raise ValueError(f"Unexpected DeePMD source in {filename}: {before.strip()}")
    return source.replace(before, after, 1)


def prepare(deepmd, output):
    nlist_path = deepmd / "pt/utils/nlist.py"
    descriptor_path = deepmd / "pt/model/descriptor/se_t_tebd.py"
    nlist = nlist_path.read_text(encoding="utf-8")
    descriptor = descriptor_path.read_text(encoding="utf-8")
    start = nlist.index("def build_neighbor_list(")
    end = nlist.index("def _trim_mask_distinguish_nlist(", start)
    neighbor_builder = nlist[start:end]
    normalize = "    if isinstance(sel, int):\n        sel = [sel]\n"
    marker = "    # fill virtual atoms with large coords so they are not neighbors of any\n"
    neighbor_builder = replace_once(neighbor_builder, normalize, "", nlist_path)
    neighbor_builder = replace_once(
        neighbor_builder, marker, normalize + "\n" + NEIGHBOR_DISPATCH + marker, nlist_path
    )
    neighbor_builder = replace_once(
        neighbor_builder, DISTANCE_REFERENCE, DISTANCE_DISPATCH, nlist_path
    )
    marker = "        ss = env_ij.unsqueeze(-1)\n"
    descriptor = replace_once(
        descriptor, marker, THREE_BODY_DISPATCH + marker, descriptor_path
    )
    output.mkdir(parents=True, exist_ok=True)
    (output / "nlist.py").write_text(
        nlist[:start] + neighbor_builder + nlist[end:], encoding="utf-8"
    )
    (output / "se_t_tebd.py").write_text(descriptor, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("deepmd", type=Path, help="DeePMD package source directory")
    parser.add_argument("output", type=Path, help="directory for adapter files")
    args = parser.parse_args()
    prepare(args.deepmd, args.output)
