"""Separating the parts of one object where they touch, on shapes with known answers."""

import numpy as np
import pytest
from scipy.sparse.csgraph import connected_components, shortest_path

from neu_proc.ops.self_contacts import (_FACES, _NEIGHBOURS, _apart, _graph, _pairs,
                                        find_contacts, keep_apart)

INSIDE, MEMBRANE = 250, 60


def hairpin(width=8, length=96, shift=0):
    """Two arms side by side along x, joined by solid cytoplasm at x < width and pressed
    together through membrane beyond it."""
    affinity = np.zeros((width, 2 * width + shift, length), np.uint8)
    affinity[:, shift:] = INSIDE
    seam = shift + width
    affinity[:, seam - 1:seam + 1, width:] = MEMBRANE
    return affinity, seam


def voxels(affinity):
    return np.argwhere(affinity), affinity[affinity > 0]


def halved(affinity):
    """The object on a grid half as fine, holding a voxel wherever any fine one is."""
    return np.unique(np.argwhere(affinity) // 2, axis=0)


def cut_pairs(at, contacts):
    return at[contacts.faces[contacts.cut]]


def test_a_contact_is_cut_only_beyond_min_path():
    affinity, seam = hairpin()
    at, aff = voxels(affinity)
    contacts = find_contacts(at, aff, threshold=180, min_path=60)
    pairs = cut_pairs(at, contacts)
    assert len(contacts) == 1
    assert (pairs[:, 0, 1] == seam - 1).all() and (pairs[:, 1, 1] == seam).all()
    # The way round by the bend is about twice the distance from it.
    assert 20 < pairs[:, 0, 2].min() < 40
    assert pairs[:, 0, 2].max() == affinity.shape[2] - 1
    assert contacts.table["path"][0] > 60


def test_the_path_search_agrees_with_shortest_paths():
    rng = np.random.default_rng(0)
    at = np.argwhere(rng.random((12, 12, 12)) < .45)      # sparse enough for long detours
    graph = _graph(_pairs(at, _FACES), len(at))
    pairs = rng.integers(0, len(at), (400, 2))
    steps = shortest_path(graph, unweighted=True)[pairs[:, 0], pairs[:, 1]]
    assert np.isfinite(steps).any() and np.isinf(steps).any()
    for limit in (4, 12, 30):
        np.testing.assert_array_equal(_apart(graph, at, pairs, limit, threads=2), steps > limit)


def test_threads_do_not_change_the_result():
    at, aff = voxels(hairpin()[0])
    one, four = (find_contacts(at, aff, threshold=180, min_path=60, threads=t) for t in (1, 4))
    np.testing.assert_array_equal(one.cut, four.cut)


def test_the_object_stays_in_one_piece():
    affinity, _ = hairpin()
    at, aff = voxels(affinity)
    contacts = find_contacts(at, aff, threshold=180, min_path=60)
    assert connected_components(_graph(contacts.remaining, len(at)))[0] == 1


def test_no_cut_where_the_affinity_stays_above_the_threshold():
    at, aff = voxels(hairpin()[0])
    assert not find_contacts(at, aff, threshold=MEMBRANE - 1, min_path=60).cut.any()


def test_parts_joined_only_through_membrane_stay_joined():
    affinity = np.full((8, 8, 80), INSIDE, np.uint8)
    affinity[:, :, 39:41] = MEMBRANE
    at, aff = voxels(affinity)
    assert not find_contacts(at, aff, threshold=180, min_path=40).cut.any()


def test_of_two_contacts_between_parts_the_stronger_is_kept():
    affinity = np.zeros((8, 24, 96), np.uint8)
    affinity[:, :8] = affinity[:, 16:] = INSIDE
    for x, value in ((0, 100), (88, 40)):
        affinity[:, 8:16, x:x + 8] = INSIDE
        affinity[:, 11:13, x:x + 8] = value
    at, aff = voxels(affinity)
    pairs = cut_pairs(at, find_contacts(at, aff, threshold=180, min_path=60))
    assert len(pairs) and (pairs[..., 2] >= 88).all()


@pytest.mark.parametrize("value", [0, INSIDE])
def test_an_object_with_no_core_or_no_membrane_is_left_alone(value):
    at = np.argwhere(np.ones((6, 6, 6)))
    contacts = find_contacts(at, np.full(len(at), value), threshold=180, min_path=1)
    assert not contacts.cut.any() and len(contacts) == 0


def far_apart(coarse, keep, arms):
    """Fewest steps, corners allowed, between two coarse voxels among those kept."""
    steps = shortest_path(_graph(_pairs(coarse[keep], _NEIGHBOURS), keep.sum()), unweighted=True,
                          indices=[np.flatnonzero((coarse[keep] == arms[0]).all(axis=1))[0]])
    return steps[0, np.flatnonzero((coarse[keep] == arms[1]).all(axis=1))[0]]


@pytest.mark.parametrize("shift", [0, 1])      # the seam on a coarse face, and inside a voxel
def test_the_coarse_grid_keeps_the_arms_apart(shift):
    affinity, seam = hairpin(shift=shift)
    at, aff = voxels(affinity)
    coarse = halved(affinity)
    ends = [(2, y // 2, 47) for y in (shift, seam + 7)]
    everything = np.ones(len(coarse), bool)
    assert far_apart(coarse, everything, ends) < 12

    contacts = find_contacts(at, aff, threshold=180, min_path=60)
    result = keep_apart(at, contacts.remaining, coarse, min_path=10)
    assert (result.branches_lost, result.touches_left) == (0, 0)
    assert far_apart(coarse, result.keep, ends) > 50


def test_parts_apart_on_the_fine_grid_are_kept_apart_without_a_cut():
    affinity, seam = hairpin(shift=1)
    affinity[:, seam - 1:seam + 1, 8:] = 0
    affinity[:, seam - 1, 8:] = INSIDE              # one empty voxel, inside a coarse one
    at, aff = voxels(affinity)
    assert not find_contacts(at, aff, threshold=180, min_path=60).cut.any()
    coarse = halved(affinity)
    assert not keep_apart(at, _pairs(at, _FACES), coarse, min_path=10).keep.all()


def test_nothing_is_dropped_without_cuts():
    affinity, _ = hairpin()
    at, _ = voxels(affinity)
    assert keep_apart(at, _pairs(at, _FACES), halved(affinity), min_path=30).keep.all()


def test_a_branch_one_coarse_voxel_thick_is_not_lost():
    affinity, _ = hairpin(width=2, length=160)
    affinity[:, :, :8] = INSIDE
    affinity[affinity == MEMBRANE] = INSIDE    # too thin for a membrane layer: cut by hand
    at, _ = voxels(affinity)
    faces = _pairs(at, _FACES)
    across = (at[faces[:, 0], 1] == 1) & (at[faces[:, 1], 1] == 2) & (at[faces[:, 0], 2] >= 8)
    coarse = halved(affinity)
    result = keep_apart(at, faces[~across], coarse, min_path=20)
    assert result.branches_lost == 0 and result.touches_left > 0
    for arm in (0, 1):
        assert result.keep[coarse[:, 1] == arm].mean() > .9
    assert connected_components(_graph(_pairs(coarse[result.keep], _FACES), result.keep.sum()))[0] == 1


def test_voxels_out_of_order_are_refused():
    at = np.argwhere(np.ones((3, 3, 3)))
    with pytest.raises(ValueError, match="argwhere order"):
        find_contacts(at[::-1], np.zeros(len(at)), threshold=1, min_path=1)
    with pytest.raises(ValueError, match="argwhere order"):
        keep_apart(at, np.zeros((0, 2), int), at[[0, 0]], min_path=1)
