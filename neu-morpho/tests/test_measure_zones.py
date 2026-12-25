"""Synaptic zones on synthetic cells whose groups can be told by eye. Coordinates are zyx nm."""

from dataclasses import replace

import numpy as np
import pytest

from neu_lib import Frame, Mesh, Skeleton
from neu_morpho.measure import (ZoneSettings, attach_along_surface, attach_points,
                                synaptic_zone_tables, synaptic_zones)
from neu_morpho.measure import zones
from neu_morpho.measure.zones import NO_ZONE, _silhouette

SETTINGS = ZoneSettings(cut_nm=3000, join_nm=1000)
DISTANCE_ONLY = ZoneSettings(cut_nm=3000, join_nm=1000, compare_shares=False)
BOTH = pytest.mark.parametrize("settings", [SETTINGS, DISTANCE_ONLY],
                               ids=["shares", "distance"])


def _path(corners, step=100.0):
    """A skeleton along straight segments between ``corners``, a vertex every ``step``."""
    corners = np.asarray(corners, dtype=float)
    parts = [corners[:1]]
    for a, b in zip(corners[:-1], corners[1:]):
        n = int(round(np.linalg.norm(b - a) / step))
        parts.append(a + (b - a) * np.arange(1, n + 1)[:, None] / n)
    v = np.concatenate(parts)
    return Skeleton(v, np.stack([np.arange(len(v) - 1), np.arange(1, len(v))], axis=1))


def _along_z(z):
    z = np.asarray(z, dtype=float)
    return np.column_stack([z, np.zeros(len(z)), np.zeros(len(z))])


def _hairpin():
    """Two arms 500 nm apart, joined by a long bend: near in space, far along the cable.
    Returns the skeleton and the sites at the open end of each arm."""
    skeleton = _path([[0, 0, 0], [5000, 0, 0], [5000, 500, 0], [0, 500, 0]])
    arm = _along_z(np.arange(0, 1000, 100))
    return skeleton, arm, arm + [0, 500, 0]


def _same_groups(a, b):
    return len(set(zip(a.tolist(), b.tolist()))) == len(set(a.tolist())) == len(set(b.tolist()))


# --------------------------------------------------------------------------- #
# attaching along the surface
# --------------------------------------------------------------------------- #
def _ribbon(skeleton, half_width):
    """A flat strip around a skeleton path, ``half_width`` per vertex, in the z-y plane."""
    v = np.asarray(skeleton.vertices_zyx_nm, dtype=float)
    along = np.gradient(v, axis=0)
    side = np.column_stack([-along[:, 1], along[:, 0], np.zeros(len(v))])
    side /= np.linalg.norm(side, axis=1, keepdims=True)
    w = np.asarray(half_width, dtype=float)[:, None]
    verts = np.concatenate([v - side * w, v, v + side * w])
    n, i = len(v), np.arange(len(v) - 1)
    faces = [np.stack([i + r * n, i + 1 + r * n, i + (r + 1) * n], axis=1) for r in (0, 1)]
    faces += [np.stack([i + 1 + r * n, i + 1 + (r + 1) * n, i + (r + 1) * n], axis=1)
              for r in (0, 1)]
    return Mesh(verts, np.concatenate(faces))


def test_a_site_attaches_to_the_branch_its_surface_belongs_to():
    skeleton, _, _ = _hairpin()
    v = skeleton.vertices_zyx_nm
    thick = (v[:, 1] == 0) & (v[:, 0] < 4000)           # one arm wide, the other thin
    mesh = _ribbon(skeleton, np.where(thick, 300.0, 20.0))
    site = np.array([[1000.0, 295.0, 0.0]])             # the wide arm's edge, nearer the other

    assert attach_points(skeleton, site)["position"][0, 1] == pytest.approx(500)
    out = attach_along_surface(skeleton, mesh, site)
    assert out["on_surface"].tolist() == [True]
    assert v[out["vertex"][0], 1] == pytest.approx(0)
    assert out["snap_nm"][0] == pytest.approx(295, abs=20)


def test_a_site_the_surface_does_not_connect_falls_back_to_the_nearest_edge():
    skeleton = _path([[0, 0, 0], [1000, 0, 0]])
    body = _ribbon(skeleton, np.full(len(skeleton.vertices_zyx_nm), 50.0))
    speck = np.array([[500.0, 900.0, 0.0], [510.0, 900.0, 0.0], [500.0, 910.0, 0.0]])
    n = len(body.vertices_zyx_nm)
    mesh = Mesh(np.concatenate([body.vertices_zyx_nm, speck]),
                np.concatenate([body.faces, [[n, n + 1, n + 2]]]))
    out = attach_along_surface(skeleton, mesh, [[500.0, 900.0, 0.0]])
    assert out["on_surface"].tolist() == [False]
    assert skeleton.vertices_zyx_nm[out["vertex"][0], 0] == pytest.approx(500)


# --------------------------------------------------------------------------- #
# zones
# --------------------------------------------------------------------------- #
@BOTH
def test_groups_separated_by_bare_neurite_are_zones_numbered_by_size(settings):
    skeleton = _path([[0, 0, 0], [12000, 0, 0]])
    few, many = np.arange(0, 1000, 100), np.arange(10000, 12000, 100)
    points = _along_z(np.concatenate([few, many]))
    per, summary = synaptic_zones(skeleton, points, np.arange(30) < 8, settings)
    assert per["zone"].tolist() == [2] * 10 + [1] * 20
    assert summary["n_zones"] == 2 and summary["n_no_zone"] == 0


@BOTH
def test_evenly_spread_sites_are_one_zone(settings):
    skeleton = _path([[0, 0, 0], [12000, 0, 0]])
    points = _along_z(np.arange(0, 12001, 400))
    per, _ = synaptic_zones(skeleton, points, np.arange(len(points)) % 3 == 0, settings)
    assert set(per["zone"].tolist()) == {1}


def test_pieces_near_in_space_rejoin_only_when_their_output_shares_match():
    skeleton, one, other = _hairpin()
    points = np.concatenate([one, other])
    mixed = np.tile([True, False], 10)
    outputs_on_one_arm = np.arange(20) < 10
    assert synaptic_zones(skeleton, points, mixed, SETTINGS)[1]["n_zones"] == 1
    per, summary = synaptic_zones(skeleton, points, outputs_on_one_arm, SETTINGS)
    assert summary["n_zones"] == 2
    assert _same_groups(per["zone"], outputs_on_one_arm.astype(int))


def test_pieces_with_matching_shares_stay_apart_beyond_the_join_distance():
    skeleton, one, other = _hairpin()
    points = np.concatenate([one, other])
    near = ZoneSettings(cut_nm=3000, join_nm=400)
    assert synaptic_zones(skeleton, points, np.zeros(20, bool), near)[1]["n_zones"] == 2


def test_without_the_share_comparison_outputs_do_not_change_the_zones():
    skeleton, one, other = _hairpin()
    points = np.concatenate([one, other])
    rng = np.random.default_rng(0)
    zones = [synaptic_zones(skeleton, points, rng.random(20) < p, DISTANCE_ONLY)[0]["zone"]
             for p in (0.0, 0.2, 0.5, 1.0)]
    assert all(np.array_equal(z, zones[0]) for z in zones)


@BOTH
def test_a_lone_site_between_groups_is_not_a_zone(settings):
    skeleton = _path([[0, 0, 0], [16000, 0, 0]])
    points = _along_z([*np.arange(0, 1000, 100), 7000, *np.arange(15000, 16000, 100)])
    per, summary = synaptic_zones(skeleton, points, np.zeros(21, bool), settings)
    assert summary["n_zones"] == 2
    assert per["zone"][10] == per["zone"][0]            # the shorter bare run


def test_sites_on_a_loose_piece_have_no_zone():
    main, loose = _path([[0, 0, 0], [2000, 0, 0]]), _path([[0, 9000, 0], [300, 9000, 0]])
    n = len(main.vertices_zyx_nm)
    skeleton = Skeleton(np.concatenate([main.vertices_zyx_nm, loose.vertices_zyx_nm]),
                        np.concatenate([main.edges, loose.edges + n]))
    points = np.concatenate([_along_z(np.arange(0, 2000, 200)), [[100, 9000, 0]]])
    per, summary = synaptic_zones(skeleton, points, np.zeros(11, bool), SETTINGS)
    assert per["zone"].tolist() == [1] * 10 + [NO_ZONE]
    assert summary["n_no_zone"] == 1


def test_a_cut_relative_to_the_spread_splits_a_cell_alike_at_any_size():
    outputs = np.arange(20) < 10
    relative = ZoneSettings(cut_spread=0.5, join_nm=0)
    zones, lengths = [], []
    for scale in (0.2, 1.0, 5.0):
        skeleton = _path([[0, 0, 0], [12000 * scale, 0, 0]], step=100 * scale)
        points = _along_z(np.concatenate([np.arange(0, 1000, 100),
                                          np.arange(11000, 12000, 100)]) * scale)
        per, summary = synaptic_zones(skeleton, points, outputs, relative)
        zones.append(per["zone"].tolist())
        lengths.append(summary["cut_nm"])
        assert summary["n_zones"] == 2
    assert zones[0] == zones[1] == zones[2]
    assert lengths == pytest.approx([lengths[1] * s for s in (0.2, 1.0, 5.0)])


def test_the_cut_relative_to_the_spread_is_that_multiple_of_the_rms_distance():
    points = np.array([[0.0, 0, 0], [0, 600, 0], [0, 0, 0], [0, 600, 0]])
    assert ZoneSettings(cut_spread=0.5, join_nm=0).cut_length(points) == pytest.approx(150)
    assert ZoneSettings(cut_nm=70, join_nm=0).cut_length(points) == 70


@pytest.mark.parametrize("cuts", [{}, {"cut_nm": 1000, "cut_spread": 0.5}])
def test_exactly_one_cut_is_given(cuts):
    with pytest.raises(ValueError, match="one of cut_nm and cut_spread"):
        ZoneSettings(join_nm=1000, **cuts)


def _two_groups():
    skeleton = _path([[0, 0, 0], [10000, 0, 0]])
    points = _along_z([*np.arange(0, 1000, 100), *np.arange(9000, 10000, 100)])
    return skeleton, points, np.arange(20) >= 10


@BOTH
def test_a_clear_split_is_the_same_with_stability_runs_and_fully_stable(settings):
    once, _ = synaptic_zones(*_two_groups(), settings)
    many, summary = synaptic_zones(*_two_groups(), replace(settings, stability_runs=10))
    assert many["zone"].tolist() == once["zone"].tolist()
    assert summary["stability"] == 1.0


@pytest.mark.parametrize("cut_nm, usual_cut_nm, n_zones", [(3000, 50000, 1), (50000, 3000, 2)])
def test_stability_runs_keep_the_most_common_number_of_zones(monkeypatch, cut_nm, usual_cut_nm,
                                                             n_zones):
    settings = replace(SETTINGS, cut_nm=cut_nm, stability_runs=5)
    monkeypatch.setattr(zones, "_varied", lambda s, rng: replace(s, cut_nm=usual_cut_nm))
    skeleton, points, output = _two_groups()
    per, summary = synaptic_zones(skeleton, points, output, settings)
    assert summary["n_zones"] == n_zones and summary["stability"] == 1.0
    assert _same_groups(per["zone"], output.astype(int) if n_zones == 2 else np.zeros(20, int))


def test_a_cell_without_sites_has_no_zones():
    per, summary = synaptic_zones(_path([[0, 0, 0], [900, 0, 0]]), np.zeros((0, 3)), [], SETTINGS)
    assert len(per["zone"]) == 0 and summary["n_zones"] == 0


def test_silhouette_of_two_pairs():
    x = np.array([0.0, 1.0, 10.0, 11.0])
    score = _silhouette(np.abs(x[:, None] - x[None]), np.array([4, 4, 7, 7]))
    assert score == pytest.approx((1 - 1 / 10.5 + 1 - 1 / 9.5) / 2)


@pytest.mark.parametrize("bad", [{"cut_nm": 0}, {"join_nm": -1}, {"min_fraction": 0.5},
                                 {"min_sites": 0}, {"stability_runs": -1},
                                 {"cut_nm": None, "cut_spread": 0}])
def test_settings_out_of_range_are_refused(bad):
    with pytest.raises(ValueError, match=list(bad)[-1]):
        ZoneSettings(**{"cut_nm": 1000, "join_nm": 1000, **bad})


# --------------------------------------------------------------------------- #
# tables
# --------------------------------------------------------------------------- #
def _synapses(body=7, other=8):
    """Ten inputs at one end of a 12 µm cell, five two-partner T-bars at the other; 8 nm voxels."""
    import pandas as pd

    rows = [dict(pre_body=other, post_body=body, pre_z=z, pre_y=50, pre_x=0,
                 post_z=z, post_y=0, post_x=0) for z in range(0, 100, 10)]
    rows += [dict(pre_body=body, post_body=other, pre_z=z, pre_y=0, pre_x=0,
                  post_z=z, post_y=50 + k, post_x=0) for z in range(1400, 1500, 20)
             for k in range(2)]
    return pd.DataFrame(rows)


def test_tables_count_tbars_once_and_name_each_site():
    skeleton = _path([[0, 0, 0], [12000, 0, 0]])
    sites, zones = synaptic_zone_tables({7: skeleton}, _synapses(), SETTINGS,
                                        frame=Frame((8.0, 8.0, 8.0)))
    assert zones[["zone", "n_inputs", "n_outputs", "output_share"]].values.tolist() == [
        [1, 10, 0, 0.0], [2, 0, 5, 1.0]]
    assert zones["center_z_nm"].tolist() == pytest.approx([45 * 8, 1440 * 8])
    assert len(sites) == 15 and not sites.duplicated(["body_id", "side", "x", "y", "z"]).any()
    assert set(zip(sites["side"], sites["zone"])) == {("post", 1), ("pre", 2)}


def test_a_synapse_table_without_positions_is_refused():
    with pytest.raises(KeyError, match="post_z"):
        synaptic_zone_tables({}, _synapses().drop(columns="post_z"), SETTINGS,
                             frame=Frame((8.0, 8.0, 8.0)))
