"""Stage-2 cleanup of an assembled body: enclosed cavities and dust go, nothing else."""

import numpy as np
import pytest

pytest.importorskip("vol2mesh")

from neu_morpho.config import MeshConfig  # noqa: E402
from neu_morpho.mesh import (clean_mesh, cleanup_stats_summary, count_components,  # noqa: E402
                             signed_volume, surface_area_nm2)

VS = (8.0, 8.0, 8.0)


def _mesh(vol, label=3):
    from vol2mesh import Mesh
    m = Mesh.from_label_volume(vol, np.array([[0, 0, 0], vol.shape]), labels=[label],
                               progress=False)[label]
    m.vertices_zyx = (m.vertices_zyx * np.float32(VS[0])).astype(np.float32)
    return m


def _ball(shape, centre, r):
    zz, yy, xx = np.indices(shape)
    return ((zz - centre[0]) ** 2 + (yy - centre[1]) ** 2 + (xx - centre[2]) ** 2) <= r * r


def test_the_cavity_shell_has_the_opposite_sign_to_the_outer_surface():
    vol = (_ball((40, 40, 40), (20, 20, 20), 12) & ~_ball((40, 40, 40), (20, 20, 20), 5))
    m = _mesh(vol.astype(np.uint64) * 3)
    from neu_morpho.mesh import component_labels
    lab = component_labels(m)
    signs = {np.sign(signed_volume(m.vertices_zyx, m.faces[lab[m.faces[:, 0]] == c]))
             for c in np.unique(lab)}
    assert signs == {-1.0, 1.0}


def test_a_cavity_is_dropped_and_the_outer_surface_kept():
    vol = (_ball((40, 40, 40), (20, 20, 20), 12) & ~_ball((40, 40, 40), (20, 20, 20), 5))
    m = _mesh(vol.astype(np.uint64) * 3)
    assert count_components(m) == 2
    area_before = surface_area_nm2(m)
    stats = {}
    out = clean_mesh(m, MeshConfig(drop_cavities=True), stats=stats)
    assert count_components(out) == 1
    assert stats["n_cavities"] == 1 and stats["n_dust"] == 0
    assert 0 < stats["cavity_area_nm2"] < area_before / 3
    assert surface_area_nm2(out) == pytest.approx(area_before - stats["cavity_area_nm2"])
    # what stays is the outer surface: all its vertices lie on the outer radius
    r = np.linalg.norm(out.vertices_zyx / VS[0] - 20.5, axis=1)
    assert r.min() > 10


def test_dust_below_the_threshold_goes_and_a_fragment_above_it_stays():
    vol = _ball((48, 32, 32), (16, 16, 16), 9).astype(np.uint64) * 3
    vol[38, 16, 16] = 3                              # a one-voxel speck: an octahedron
    vol[42:46, 10:22, 10:22] = 3                     # a fragment: area ~ 2 * 12² * 8² + sides
    m = _mesh(vol)
    assert count_components(m) == 3
    stats = {}
    out = clean_mesh(m, MeshConfig(dust_area_nm2=5e3, drop_cavities=True), stats=stats)
    assert count_components(out) == 2
    assert stats["n_dust"] == 1 and stats["n_cavities"] == 0
    (d,) = stats["dust"]
    assert d["area_nm2"] == pytest.approx(np.sqrt(3) * 8 * 8)   # 8 faces of side 1/√2 vox
    assert np.allclose(d["centroid_nm_zyx"], (38.5 * 8, 16.5 * 8, 16.5 * 8), atol=8)


def test_the_largest_component_is_never_dropped_and_off_keeps_everything():
    vol = np.zeros((12, 12, 12), np.uint64)
    vol[5, 5, 5] = 3                                 # the whole body is one speck
    m = _mesh(vol)
    out = clean_mesh(m, MeshConfig(dust_area_nm2=1e9), stats={})
    assert len(out.faces) == len(m.faces)
    vol = (_ball((40, 40, 40), (20, 20, 20), 12) & ~_ball((40, 40, 40), (20, 20, 20), 5))
    m = _mesh(vol.astype(np.uint64) * 3)
    stats = {}
    out = clean_mesh(m, MeshConfig(), stats=stats)             # the defaults: nothing dropped
    assert count_components(out) == 2 and stats["n_components"] == 2


def test_the_summary_totals_the_rows():
    rows = [{"body_id": 1, "n_cavities": 2, "cavity_area_nm2": 10.0, "n_dust": 0,
             "dust_area_nm2": 0.0},
            {"body_id": 2, "n_cavities": 0, "cavity_area_nm2": 0.0, "n_dust": 3,
             "dust_area_nm2": 7.0}]
    s = cleanup_stats_summary(rows)
    assert s == {"bodies": 2, "bodies_with_cavities": 1, "cavities_dropped": 2,
                 "cavity_area_nm2": 10.0, "bodies_with_dust": 1, "dust_dropped": 3,
                 "dust_area_nm2": 7.0}
