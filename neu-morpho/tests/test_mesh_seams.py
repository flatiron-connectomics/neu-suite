"""Block fragments partition the whole-volume mesh and weld without a seam.

Each block is meshed with a halo of its neighbours' voxels and keeps only the triangles
whose marching-cubes cell lies in its own voxel range, so adjacent fragments share their
face vertices bitwise — with smoothing (given a halo of one more voxel per pass) and
through border-preserving decimation and the lossless fragment format.
"""

import numpy as np
import pytest

pytest.importorskip("vol2mesh")

from neu_morpho.config import MeshConfig  # noqa: E402
from neu_morpho.halo import halo_region  # noqa: E402
from neu_morpho.mesh import assemble_body, count_components, mesh_block  # noqa: E402

VS = (8.0, 8.0, 8.0)


def _bent_tube(length=48, r=5, pad=3):
    s = (length + 2 * pad, 2 * (r + pad) + length // 2, 2 * (r + pad))
    zz, yy, xx = np.indices(s)
    off = np.clip(zz - pad, 0, None) // 2
    m = (zz >= pad) & (zz < pad + length) & ((yy - r - pad - off) ** 2 + (xx - r - pad) ** 2 <= r * r)
    return m.astype(np.uint64) * 7


def _triangles(mesh) -> set:
    """The mesh as a set of triangles, each a sorted tuple of its vertex positions."""
    v = np.asarray(mesh.vertices_zyx, np.float64)
    return {tuple(sorted(map(tuple, v[f]))) for f in np.asarray(mesh.faces)}


def _fragments(vol, cfg, blocks):
    """Mesh ``vol`` block by block, each read with its halo, as the stage does."""
    out = []
    for region in blocks:
        read, lo, hi = halo_region(region, vol.shape, cfg.halo_voxels())
        m = mesh_block(vol[read], cfg, start_vox_zyx=[s.start for s in region],
                       halo=(lo, hi), voxel_size_zyx=VS)
        if 7 in m:
            out.append(m[7])
    return out


def _blocks(shape, cut_z):
    full = (slice(0, shape[1]), slice(0, shape[2]))
    return [(slice(0, cut_z), *full), (slice(cut_z, shape[0]), *full)]


def test_halo_region_clips_at_the_volume_edge():
    region = (slice(0, 16), slice(16, 32), slice(30, 40))
    read, lo, hi = halo_region(region, (40, 40, 40), 2)
    assert read == (slice(0, 18), slice(14, 34), slice(28, 40))
    assert lo == (0, 2, 2) and hi == (2, 2, 0)      # 0 marks the volume's edge
    with pytest.raises(ValueError):
        halo_region(region, (40, 40, 40), -1)


@pytest.mark.parametrize("smoothing", [0, 2])
def test_fragments_partition_the_whole_volume_mesh(smoothing):
    """Undecimated fragments are exactly the whole-volume mesh's triangles, each in one
    fragment — with smoothing too, bitwise, given the halo it needs."""
    vol = _bent_tube()
    cfg = MeshConfig(decimation_fraction=1.0, smoothing_iterations=smoothing)
    whole = mesh_block(vol, cfg, voxel_size_zyx=VS)[7]
    a, b = _fragments(vol, cfg, _blocks(vol.shape, vol.shape[0] // 2))
    ta, tb, tw = _triangles(a), _triangles(b), _triangles(whole)
    assert ta and tb
    assert not (ta & tb), "a triangle was kept by both blocks"
    assert ta | tb == tw
    assert count_components(assemble_body([a, b], cfg)) == 1


def test_a_halo_one_voxel_short_of_the_smoothing_is_refused():
    vol = _bent_tube()
    cfg = MeshConfig(decimation_fraction=1.0, smoothing_iterations=2)
    region = _blocks(vol.shape, vol.shape[0] // 2)[0]
    read, lo, hi = halo_region(region, vol.shape, 2)          # needs 3
    with pytest.raises(ValueError, match="halo of 3"):
        mesh_block(vol[read], cfg, start_vox_zyx=(0, 0, 0), halo=(lo, hi), voxel_size_zyx=VS)


def test_decimated_fragments_still_weld_into_one_component():
    """Decimation pins the open border, which is the block face, so the shared vertices
    survive and assembly merges them."""
    vol = _bent_tube()
    cfg = MeshConfig(decimation_fraction=0.1)
    frags = _fragments(vol, cfg, _blocks(vol.shape, vol.shape[0] // 2))
    whole = mesh_block(vol, MeshConfig(decimation_fraction=1.0), voxel_size_zyx=VS)[7]
    assert sum(len(f.faces) for f in frags) < 0.3 * len(whole.faces)
    assert count_components(assemble_body(frags, cfg)) == 1


def test_fragments_survive_the_fragment_store_losslessly(tmp_path):
    """The weld relies on bitwise-equal vertices, so the on-disk format must not
    quantize them (Draco does)."""
    from neu_morpho import fragments as F

    vol = _bent_tube()
    cfg = MeshConfig(decimation_fraction=0.1)
    assert cfg.fragment_format == "ngmesh"
    frags = _fragments(vol, cfg, _blocks(vol.shape, vol.shape[0] // 2))
    for i, m in enumerate(frags):
        F.write_fragment(str(tmp_path), 7, (i, 0, 0), m, cfg.fragment_format)
    back = F.read_body_fragments(str(tmp_path), 7, cfg.fragment_format)
    assert count_components(assemble_body(back, cfg)) == 1


def test_a_label_present_only_in_the_halo_gets_no_fragment():
    vol = np.zeros((16, 16, 16), np.uint64)
    vol[7, 6:10, 6:10] = 7                                    # one slice, in block 0 only
    cfg = MeshConfig(decimation_fraction=1.0)
    a, b = (mesh_block(vol[r], cfg, start_vox_zyx=[s.start for s in region], halo=(lo, hi),
                       voxel_size_zyx=VS)
            for region in _blocks(vol.shape, 8)
            for r, lo, hi in [halo_region(region, vol.shape, cfg.halo_voxels())])
    assert 7 in a and 7 not in b


def test_the_volume_edge_closes_the_surface():
    """A body cut by the volume's edge is capped there (no neighbour to continue into),
    so the assembled mesh is closed: every edge is shared by two faces."""
    vol = _bent_tube(pad=0)                                   # the tube runs out of the volume
    cfg = MeshConfig(decimation_fraction=1.0)
    mesh = assemble_body(_fragments(vol, cfg, _blocks(vol.shape, vol.shape[0] // 2)), cfg)
    f = np.asarray(mesh.faces)
    e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
    _, counts = np.unique(e, axis=0, return_counts=True)
    assert (counts == 2).all()
