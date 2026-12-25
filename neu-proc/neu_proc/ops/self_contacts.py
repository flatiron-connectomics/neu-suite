"""Separate the parts of one object that a segmentation fused where they touch.

A segmentation that gives every voxel to a segment leaves no gap at a membrane, so two
neurites of one cell that run side by side are one object: a mesh bridges them and a
skeleton may take the shortcut. An affinity map (high inside a neurite, low at membranes)
shows where they meet.

- :func:`find_contacts` finds the contacts through membrane whose two sides are far apart
  along the object, and marks their voxel faces as cut.
- :func:`keep_apart` carries the cuts to a coarser grid, where downsampled voxels of the two
  sides touch again, by dropping voxels between them.

Neither disconnects the object: parts that touch only through membrane stay linked at
their strongest contact, and a voxel that is the last link to a branch is not dropped.

Both take one object as a list of voxels rather than an array, since the box around a
large neuron does not fit in memory. ``np.argwhere`` returns the list in the order needed::

    at = np.argwhere(labels == body)
    contacts = find_contacts(at, affinity[labels == body], threshold=180, min_path=190)
    keep = keep_apart(at, contacts.remaining, np.argwhere(coarse == body), min_path=60).keep

Path lengths are counted in steps between voxels sharing a face, so they suit isotropic
voxels only.
"""

from __future__ import annotations

import itertools
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numba
import numpy as np
from scipy.sparse import csr_matrix, triu
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

_FACES = ((1, 0, 0), (0, 1, 0), (0, 0, 1))
#: One of each opposite pair of the 26 neighbours.
_NEIGHBOURS = tuple(o for o in itertools.product((-1, 0, 1), repeat=3) if o > (0, 0, 0))

#: Dropped voxels lie within this many steps of kept ones. Deeper, a neurite is being erased
#: rather than trimmed.
_SKIN = 2

#: Faces cut within this many voxels of each other are listed as one contact.
_SAME_CONTACT = 4


@dataclass(frozen=True)
class Contacts:
    """What :func:`find_contacts` found.

    ``faces`` is ``(n, 2)``: the pairs of voxels sharing a face, as rows of the voxel list.
    ``cut`` marks the ones to cut. ``table`` has an entry per contact cut, largest first:
    ``position`` (zyx voxel), ``faces``, ``affinity`` (median) and ``path`` (steps between
    its two sides along the object).
    """

    faces: np.ndarray
    cut: np.ndarray
    table: dict[str, np.ndarray]

    @property
    def remaining(self) -> np.ndarray:
        """The faces left after the cuts."""
        return self.faces[~self.cut]

    def __len__(self) -> int:
        return len(self.table["faces"])


@dataclass(frozen=True)
class Separation:
    """What :func:`keep_apart` decided. ``keep`` marks the coarse voxels that stay.

    ``branches_lost`` counts pieces that came loose anyway, and ``touches_left`` the pairs
    left touching because separating them would have cost a branch.
    """

    keep: np.ndarray
    branches_lost: int
    touches_left: int


def find_contacts(at, affinity, *, threshold: float, min_path: float,
                  min_core: int = 50, threads: int = 1) -> Contacts:
    """The contacts within one object that join parts far apart along it.

    ``at`` is ``(n, 3)`` zyx voxels in ``np.argwhere`` order and ``affinity`` their values.
    Voxels above ``threshold`` form cores, those under ``min_core`` voxels being ignored,
    and every other voxel goes to its nearest core voxel. A contact is where voxels of
    different cores, or of distant places on one core, meet. It is cut when its two sides
    are more than ``min_path`` steps apart by way of the cores. ``threads`` changes the
    speed only.
    """
    at, affinity = _voxels(at, "at"), np.asarray(affinity)
    if affinity.shape != (len(at),):
        raise ValueError(f"affinity has shape {affinity.shape} for {len(at)} voxels")
    n = len(at)
    faces = _pairs(at, _FACES)
    core = affinity > threshold
    inside = faces[core[faces].all(axis=1)]
    label = connected_components(_graph(inside, n), directed=False)[1]
    if core.any():
        core &= np.bincount(label[core], minlength=label.max() + 1)[label] >= min_core
    if not core.any() or not len(faces):
        return Contacts(faces, np.zeros(len(faces), bool), _table([]))

    which = np.flatnonzero(core)
    own = np.arange(n)
    if len(which) < n:
        own[~core] = which[cKDTree(at[which]).query(
            at[~core], workers=threads)[1]]
    u, v = own[faces].T
    contact = np.flatnonzero(np.abs(at[u] - at[v]).sum(axis=1) > 1)
    ends, u, v = faces[contact], u[contact], v[contact]
    strength = affinity[ends].min(axis=1)

    links = _strongest_links(label[u], label[v], strength)
    cores = _graph(np.concatenate([inside[core[inside].all(axis=1)],
                                   np.c_[u[links], v[links]]]), n)
    # Many faces share the same two core voxels, so each pair is searched once.
    pair, back = np.unique(np.sort(np.c_[u, v], axis=1), axis=0, return_inverse=True)
    far = _apart(cores, at, pair, min_path, threads)[back.ravel()]
    cut = np.zeros(len(faces), bool)
    cut[contact[far]] = True

    rows = []
    if far.any():
        place, strength, u, v = at[ends[far, 0]], strength[far], u[far], v[far]
        close = cKDTree(place).query_pairs(_SAME_CONTACT, output_type="ndarray")
        patch = connected_components(_graph(close, len(place)), directed=False)[1]
        for k in range(patch.max() + 1):
            w = np.flatnonzero(patch == k)
            mid = w[np.argmin(((place[w] - place[w].mean(axis=0)) ** 2).sum(axis=1))]
            rows.append((place[mid], len(w), np.median(strength[w]),
                         _steps_between(cores, at, u[mid], v[mid], min_path)))
    return Contacts(faces, cut, _table(rows))


def keep_apart(at, faces, coarse, *, min_path: float, factor: int = 2,
               min_branch: int = 30, threads: int = 1) -> Separation:
    """Which voxels of a coarser grid to keep, so that parts apart on the fine one stay apart.

    ``at`` and ``faces`` are the fine voxels and the faces left between them
    (:attr:`Contacts.remaining`). ``coarse`` is the same object ``factor`` times coarser,
    zyx voxels in ``np.argwhere`` order. It need not follow from ``at``: a downsampled
    segmentation settles boundary voxels between labels by its own rule.

    Two coarse voxels that touch, by a face, edge or corner, while over ``min_path`` coarse
    steps apart along the fine object, lose one of the two. A piece of fewer than
    ``min_branch`` coarse voxels may come loose; a larger one keeps its link. A neurite too
    thin to lose its surface is kept whole, still touching the other.
    """
    at, coarse = _voxels(at, "at"), _voxels(coarse, "coarse")
    faces, n, m = np.asarray(faces).reshape(-1, 2), len(at), len(coarse)
    if not n or not m:
        return Separation(np.ones(m, bool), 0, 0)
    near = _coarse_graph(at, faces, coarse, factor)
    whole = connected_components(near, directed=False)[1]

    # Pairs within three steps are near each other whatever min_path is; leaving them out
    # spares most of the searches.
    two = near + near @ near
    two.data[:] = 1
    three = triu(two @ near + two, format="csr")
    three.data[:] = 1
    touch = np.sort(_pairs(coarse, _NEIGHBOURS), axis=1)
    touching = csr_matrix((np.ones(len(touch), np.float32), (touch[:, 0], touch[:, 1])),
                          shape=(m, m))
    left = (touching - touching.multiply(three)).tocoo()
    check = np.c_[left.row, left.col][left.data > 0]
    # A loose speck is not far along the object, only outside it.
    check = check[whole[check[:, 0]] == whole[check[:, 1]]]
    far = check[_apart(near, coarse, check, min_path, threads)]

    main = whole == np.bincount(whole).argmax()
    guarded = np.zeros(m, bool)
    for _ in range(12):
        drop = _drop_one_of_each(far, guarded)
        after = near.multiply((~drop)[:, None]).multiply((~drop)[None]).tocsr()
        after.eliminate_zeros()                 # a stored zero would still count as a link
        piece = connected_components(after, directed=False)[1]
        piece[drop] = -1
        size = np.bincount(piece[main & ~drop])
        lost = [q for q in np.flatnonzero(size >= min_branch) if q != size.argmax()]
        erased = drop & ~_within(near, ~drop, _SKIN)
        if not lost and not erased.any():
            break
        guarded |= erased
        for q in lost:
            guarded[_way_back(near, np.flatnonzero(piece == q), piece == size.argmax())] = True
    return Separation(~drop, len(lost), int(guarded[far].all(axis=1).sum()))


def _voxels(at, name: str) -> np.ndarray:
    at = np.asarray(at)
    if at.ndim != 2 or at.shape[1] != 3:
        raise ValueError(f"{name} must be (n, 3) zyx voxels, not {at.shape}")
    step = np.diff(at.astype(np.int64), axis=0)
    first = np.where(step[:, 0] != 0, step[:, 0], np.where(step[:, 1] != 0, step[:, 1], step[:, 2]))
    if (first <= 0).any():
        raise ValueError(f"{name} must be distinct voxels in np.argwhere order")
    return at


def _table(rows) -> dict[str, np.ndarray]:
    rows = sorted(rows, key=lambda r: -r[1])
    return {"position": np.array([r[0] for r in rows], np.int64).reshape(-1, 3),
            "faces": np.array([r[1] for r in rows], np.int64),
            "affinity": np.array([r[2] for r in rows], np.float64),
            "path": np.array([r[3] for r in rows], np.int64)}


def _keys(at: np.ndarray, lo, size) -> np.ndarray:
    return (at - lo) @ np.array([size[1] * size[2], size[2], 1], np.int64)


def _pairs(at: np.ndarray, offsets) -> np.ndarray:
    """Index pairs of the voxels that differ by one of ``offsets``."""
    if not len(at):
        return np.zeros((0, 2), np.int64)
    lo = at.min(axis=0) - 1                     # a margin, so an offset cannot wrap a row
    size = at.max(axis=0) - lo + 2
    key = _keys(at, lo, size)
    out = []
    for offset in offsets:
        want = key + _keys(np.array(offset), 0, size)
        i = np.minimum(np.searchsorted(key, want), len(key) - 1)
        hit = np.flatnonzero(key[i] == want)
        out.append(np.c_[hit, i[hit]])
    return np.concatenate(out)


def _rows_of(at: np.ndarray, among: np.ndarray) -> np.ndarray:
    """Per voxel of ``at``, its row in ``among``, or -1."""
    lo = np.minimum(at.min(axis=0), among.min(axis=0))
    size = np.maximum(at.max(axis=0), among.max(axis=0)) - lo + 1
    want, key = _keys(at, lo, size), _keys(among, lo, size)
    i = np.minimum(np.searchsorted(key, want), len(key) - 1)
    return np.where(key[i] == want, i, -1)


def _graph(pairs: np.ndarray, n: int) -> csr_matrix:
    a, b = pairs[:, 0], pairs[:, 1]
    graph = csr_matrix((np.ones(2 * len(pairs), np.float32), (np.r_[a, b], np.r_[b, a])),
                       shape=(n, n))
    graph.data[:] = 1
    return graph


def _strongest_links(a, b, strength) -> list[int]:
    """The contacts of a maximum spanning tree over the cores: labels ``a`` and ``b`` per
    contact."""
    parent: dict[int, int] = {}

    def root(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    between = np.flatnonzero(a != b)
    links = []
    for i in between[np.argsort(-strength[between].astype(np.float64), kind="stable")]:
        p, q = root(a[i]), root(b[i])
        if p != q:
            parent[p] = q
            links.append(int(i))
    return links


def _coarse_graph(at, faces, coarse, factor: int) -> csr_matrix:
    """Coarse voxels joined where their fine voxels are. A coarse voxel holding several
    fine parts stands for the one its largest share belongs to."""
    n, m = len(at), len(coarse)
    owner = _rows_of(at // factor, coarse)
    faces = faces[(owner[faces] >= 0).all(axis=1)]
    within = owner[faces[:, 0]] == owner[faces[:, 1]]
    part = connected_components(_graph(faces[within], n), directed=False)[1]
    inside = np.flatnonzero(owner >= 0)
    order = inside[np.argsort(np.bincount(part)[part[inside]], kind="stable")]
    main = np.full(m, -1)
    main[owner[order]] = part[order]
    stands = np.zeros(n, bool)
    stands[inside] = main[owner[inside]] == part[inside]
    joined = faces[~within & stands[faces].all(axis=1)]
    return _graph(np.unique(np.sort(owner[joined], axis=1), axis=0), m)


def _drop_one_of_each(far: np.ndarray, guarded: np.ndarray) -> np.ndarray:
    """Voxels to drop so no pair of ``far`` stays whole, the ones in most pairs first."""
    m = len(guarded)
    drop = np.zeros(m, bool)
    rest = far[~guarded[far].all(axis=1)]
    while len(rest):
        count = np.bincount(rest.ravel(), minlength=m)
        count[guarded] = 0
        pick = np.unique(np.where(count[rest[:, 0]] >= count[rest[:, 1]], rest[:, 0], rest[:, 1]))
        drop[pick[count[pick] >= max(1, .75 * count.max())]] = True
        rest = rest[~drop[rest].any(axis=1)]
    return drop


def _within(graph: csr_matrix, start: np.ndarray, steps: int) -> np.ndarray:
    """Voxels within ``steps`` of one marked in ``start``."""
    reached = start.astype(np.float32)
    for _ in range(steps):
        reached = ((graph @ reached + reached) > 0).astype(np.float32)
    return reached > 0


def _way_back(graph: csr_matrix, start: np.ndarray, goal: np.ndarray) -> list[int]:
    """The shortest way from any of ``start`` to a voxel marked in ``goal``."""
    came = np.full(graph.shape[0], -2, np.int64)
    came[start] = -1
    front = start
    while len(front):
        hit = front[goal[front]]
        if len(hit):
            way = [int(hit[0])]
            while came[way[-1]] >= 0:
                way.append(int(came[way[-1]]))
            return way
        source = np.repeat(front, np.diff(graph.indptr)[front])
        to = np.concatenate([graph.indices[graph.indptr[f]:graph.indptr[f + 1]] for f in front])
        new = came[to] == -2
        to, first = np.unique(to[new], return_index=True)
        came[to] = source[new][first]
        front = to
    return []


def _apart(graph: csr_matrix, at: np.ndarray, pairs: np.ndarray, limit: float,
           threads: int) -> np.ndarray:
    """Which pairs of the voxels ``at`` are more than ``limit`` steps apart."""
    pairs, out = pairs.astype(np.int64), np.zeros(len(pairs), bool)
    if not len(pairs):
        return out
    at = at.astype(np.int32)

    # Plain threads: numba's own are not safe where a worker runs several tasks at once.
    def some(k):
        out[k::threads] = _search_all(graph.indptr, graph.indices, at, pairs[k::threads, 0].copy(),
                                      pairs[k::threads, 1].copy(), int(limit))

    with ThreadPoolExecutor(threads) as pool:
        list(pool.map(some, range(threads)))
    return out


def _steps_between(graph: csr_matrix, at: np.ndarray, a: int, b: int, limit: float) -> int:
    """Steps from ``a`` to ``b``, which are linked and over ``limit`` steps apart."""
    at, steps, limit = at.astype(np.int32), -1, max(1, int(limit))
    while steps < 0:
        limit *= 2
        steps = _search(graph.indptr, graph.indices, at, a, b, limit,
                        np.full(graph.shape[0], -1, np.int32))
    return steps


@numba.njit(nogil=True, inline="always")
def _between(at, a, b):
    return abs(at[a, 0] - at[b, 0]) + abs(at[a, 1] - at[b, 1]) + abs(at[a, 2] - at[b, 2])


@numba.njit(nogil=True)
def _search(ptr, adjacent, at, a, b, limit, best):
    """Steps from ``a`` to ``b``, or -1 if over ``limit``; ``best`` is all -1 before and after.

    A* search: no path is shorter than the steps left in a straight line, so voxels are
    taken in order of steps so far plus those, and never beyond ``limit``.
    """
    # One list of (voxel, steps) per total, linked through ``after``.
    head = np.full(limit + 1, -1, np.int64)
    voxel, steps, after = np.empty(1024, np.int64), np.empty(1024, np.int32), np.empty(1024, np.int64)
    count, found, total = 0, -1, _between(at, a, b)
    if total <= limit:
        voxel[0], steps[0], after[0], head[total], best[a], count = a, 0, -1, 0, 0, 1
    while total <= limit and found < 0:
        entry = head[total]
        if entry < 0:
            total += 1
            continue
        head[total] = after[entry]
        u, so_far = voxel[entry], steps[entry]
        if u == b:
            found = so_far
        if so_far > best[u]:
            continue
        for k in range(ptr[u], ptr[u + 1]):
            w = adjacent[k]
            new = so_far + _between(at, u, w)
            if 0 <= best[w] <= new:
                continue
            whole = new + _between(at, w, b)
            if whole > limit:
                continue
            if count == len(voxel):
                voxel = np.concatenate((voxel, np.empty(count, np.int64)))
                steps = np.concatenate((steps, np.empty(count, np.int32)))
                after = np.concatenate((after, np.empty(count, np.int64)))
            voxel[count], steps[count], after[count] = w, new, head[whole]
            head[whole], best[w] = count, new
            count += 1
    for k in range(count):
        best[voxel[k]] = -1
    return found


@numba.njit(nogil=True)
def _search_all(ptr, adjacent, at, a, b, limit):
    out = np.zeros(len(a), np.bool_)
    best = np.full(len(at), -1, np.int32)
    for i in range(len(a)):
        out[i] = _search(ptr, adjacent, at, a[i], b[i], limit, best) < 0
    return out
