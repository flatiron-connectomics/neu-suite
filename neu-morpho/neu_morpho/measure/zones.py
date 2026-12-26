"""Synaptic zones: groups of one cell's synapses separated by bare neurite.

1. Each site is attached to the skeleton, along the mesh surface when a mesh is given.
2. Side branches holding few sites are folded onto the main neurite, which is cut wherever it
   runs further than the cut length with no site and no branch.
3. Pieces that belong together are rejoined (:class:`ZoneSettings`): one arbor's branches can
   be far apart along the cable and side by side in space.
4. Optionally, steps 2 and 3 are repeated with small changes and the most common number of
   zones is kept (``stability_runs``).

A zone is described by its numbers of input and output sites. Nothing is called an axon or a
dendrite, and a cell may have one zone or many.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Mapping, Optional

import numpy as np

from neu_lib import Mesh, Skeleton

from .paths import (attach_along_surface, attach_points, bridge_gaps, components,
                    skeleton_graph)

#: ``zone`` of a site in no zone: it sits on a loose piece of skeleton.
NO_ZONE = 0

#: Shortest-path sources solved at once when finding the root (bounds memory).
_ROOTS_PER_PASS = 256


@dataclass(frozen=True, kw_only=True)
class ZoneSettings:
    """How a cell is split. The cut and ``join_nm`` depend on the animal, so they have no default.

    - ``cut_nm`` or ``cut_spread``: cut the main neurite where it runs further than this with no
      site or branch. Give one: a length, or a multiple of the cell's own spread (the RMS
      distance of its sites from their center), which lets small and large cells share a rule.
    - ``compare_shares``: how pieces are rejoined.

      - True: the closest two pieces join, repeatedly, while they are within ``join_nm`` and
        their shares of output sites do not differ (Fisher's exact p >= ``share_alpha``).
      - False: outputs are ignored, so a zone's output share stays independent of how it was
        drawn. Pieces join by mean distance, up to the grouping with the best silhouette, or
        into one zone if none reaches ``min_silhouette``. ``join_nm`` is not used.
    - ``min_fraction`` / ``min_sites``: the smallest piece a cut may leave, as a share of the
      cell's sites and as a count (the larger applies). Side branches with fewer are folded.
    - ``max_gap_nm``: skeleton breaks up to this are bridged first.
    - ``stability_runs``: repeat the split this many times, each without a random tenth of the
      sites and with the cut length, ``join_nm`` and ``share_alpha`` (or ``min_silhouette``)
      varied, and keep the most common number of zones. 0 splits once.
    """

    cut_nm: Optional[float] = None
    cut_spread: Optional[float] = None
    join_nm: float
    compare_shares: bool = True
    share_alpha: float = 0.05
    min_silhouette: float = 0.4
    min_fraction: float = 0.05
    min_sites: int = 4
    max_gap_nm: float = 500.0
    stability_runs: int = 0

    def __post_init__(self):
        if (self.cut_nm is None) == (self.cut_spread is None):
            raise ValueError("give one of cut_nm and cut_spread")
        for name in ("cut_nm", "cut_spread"):
            value = getattr(self, name)
            if value is not None and value <= 0:
                raise ValueError(f"{name} must be positive, got {value}")
        if self.join_nm < 0:
            raise ValueError(f"join_nm must be >= 0, got {self.join_nm}")
        if not 0 <= self.min_fraction < 0.5:
            raise ValueError(f"min_fraction must be in [0, 0.5), got {self.min_fraction}")
        if self.min_sites < 1:
            raise ValueError(f"min_sites must be >= 1, got {self.min_sites}")
        if self.stability_runs < 0:
            raise ValueError(f"stability_runs must be >= 0, got {self.stability_runs}")

    def cut_length(self, points_nm: np.ndarray) -> float:
        """The cut length in nm for a cell with these sites."""
        if self.cut_nm is not None:
            return float(self.cut_nm)
        offset = points_nm - points_nm.mean(axis=0)
        return float(self.cut_spread * np.sqrt((offset ** 2).sum(axis=1).mean()))


# --------------------------------------------------------------------------- #
# cutting
# --------------------------------------------------------------------------- #
def _tree(skeleton: Skeleton, at: np.ndarray):
    """``(dist, pred, outward, root)``: the skeleton as a tree from the median vertex of the
    sites at vertices ``at``, which is always on the main neurite. ``outward`` lists the other
    reachable vertices by distance."""
    from scipy.sparse.csgraph import dijkstra

    graph = skeleton_graph(skeleton.vertices_zyx_nm, skeleton.edges)
    used, count = np.unique(at, return_counts=True)
    total = np.zeros(graph.shape[0])
    for i in range(0, len(used), _ROOTS_PER_PASS):
        some = slice(i, i + _ROOTS_PER_PASS)
        total += count[some] @ dijkstra(graph, directed=False, indices=used[some])
    root = int(np.argmin(total))
    dist, pred = dijkstra(graph, directed=False, indices=root, return_predecessors=True)
    order = np.flatnonzero(np.isfinite(dist))
    order = order[np.argsort(dist[order], kind="stable")]
    return dist, pred, [v for v in order.tolist() if v != root], root


def _bare_runs(tree, at: np.ndarray, smallest: int):
    """``(home, runs, length)`` for sites at vertices ``at`` of a :func:`_tree`.

    ``home`` is each site's vertex on the main neurite, whose every edge has at least
    ``smallest`` sites on both sides. ``runs`` are its ``(far, near)`` vertex pairs between
    consecutive sites and branch points, with their lengths in nm."""
    dist, pred, outward, root = tree
    below = np.bincount(at, minlength=len(dist))
    for v in reversed(outward):
        below[pred[v]] += below[v]
    main = (below >= smallest) & (len(at) - below >= smallest)
    main[root] = True
    home = np.arange(len(dist))
    for v in outward:
        if not main[v]:
            home[v] = home[pred[v]]
    main_edges = [v for v in outward if main[v]]
    children = np.bincount(pred[main_edges], minlength=len(dist)) if main_edges \
        else np.zeros(len(dist), dtype=np.int64)
    stop = children != 1
    stop[home[at]] = True
    stop[root] = True
    runs, length = [], []
    for v in main_edges:
        if stop[v]:
            near = int(pred[v])
            while not stop[near]:
                near = int(pred[near])
            runs.append((v, near))
            length.append(dist[v] - dist[near])
    return home[at], np.asarray(runs, dtype=np.int64).reshape(-1, 2), np.asarray(length)


def _cut(home: np.ndarray, runs: np.ndarray, length: np.ndarray, cut_nm: float,
         smallest: int) -> np.ndarray:
    """A piece label per site once runs over ``cut_nm`` are cut. Cuts that leave a piece under
    ``smallest`` sites are undone, shortest first."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    ids, index = np.unique(np.concatenate([home, runs.ravel()]), return_inverse=True)
    site, ends = index[:len(home)], index[len(home):].reshape(-1, 2)
    cut = length > cut_nm
    while True:
        kept = ends[~cut]
        _, label = connected_components(
            coo_matrix((np.ones(len(kept)), (kept[:, 0], kept[:, 1])),
                       shape=(len(ids), len(ids))), directed=False)
        size = np.bincount(label[site], minlength=label.max() + 1)
        small = np.flatnonzero(cut & (size[label[ends]].min(axis=1) < smallest))
        if not len(small):
            return label[site]
        cut[small[np.argmin(length[small])]] = False


# --------------------------------------------------------------------------- #
# rejoining
# --------------------------------------------------------------------------- #
def _spacing(a: np.ndarray, b: np.ndarray) -> float:
    """Median distance from the smaller group's sites to the larger group's nearest."""
    from scipy.spatial import cKDTree

    large, small = (a, b) if len(a) >= len(b) else (b, a)
    return float(np.median(cKDTree(large).query(small)[0]))


def _shares_differ(a: np.ndarray, b: np.ndarray, alpha: float) -> bool:
    from scipy.stats import fisher_exact

    return fisher_exact([[a.sum(), (~a).sum()], [b.sum(), (~b).sum()]])[1] < alpha


def _join_like(points: np.ndarray, is_output: np.ndarray, piece: np.ndarray,
               join_nm: float, alpha: float) -> np.ndarray:
    """Join the closest qualifying pair of pieces until none qualifies."""
    piece = piece.copy()
    while True:
        labels = np.unique(piece)
        pairs = sorted((_spacing(points[piece == i], points[piece == j]), i, j)
                       for n, i in enumerate(labels) for j in labels[n + 1:])
        for spacing, i, j in pairs:
            if spacing < join_nm and not _shares_differ(is_output[piece == i],
                                                        is_output[piece == j], alpha):
                piece[piece == j] = i
                break
        else:
            return piece


def _silhouette(distance: np.ndarray, label: np.ndarray) -> float:
    """Mean silhouette of a grouping, from a pairwise distance matrix."""
    _, label, size = np.unique(label, return_inverse=True, return_counts=True)
    total = np.stack([distance[:, label == k].sum(axis=1) for k in range(len(size))], axis=1)
    rows, own = np.arange(len(label)), size[label]
    inside = total[rows, label] / np.maximum(own - 1, 1)
    other = total / size
    other[rows, label] = np.inf
    nearest = other.min(axis=1)
    widest = np.maximum(inside, nearest)
    score = np.divide(nearest - inside, widest, out=np.zeros(len(label)), where=widest > 0)
    return float(np.where(own > 1, score, 0.0).mean())


def _join_compact(points: np.ndarray, piece: np.ndarray, least: float) -> np.ndarray:
    """Join pieces by mean distance; return the grouping with the best silhouette, or a single
    group when none reaches ``least``."""
    from scipy.spatial.distance import cdist

    distance, piece = cdist(points, points), piece.copy()
    best, chosen = least, np.zeros(len(piece), dtype=np.int64)
    while len(labels := np.unique(piece)) > 1:
        score = _silhouette(distance, piece)
        if score >= best:
            best, chosen = score, piece.copy()
        _, i, j = min((distance[np.ix_(piece == i, piece == j)].mean(), i, j)
                      for n, i in enumerate(labels) for j in labels[n + 1:])
        piece[piece == j] = i
    return chosen


# --------------------------------------------------------------------------- #
# one cell
# --------------------------------------------------------------------------- #
def _group(tree, at: np.ndarray, points: np.ndarray, is_output: np.ndarray,
           settings: ZoneSettings) -> tuple[np.ndarray, int]:
    """A group per site, and the number of pieces it was joined from."""
    smallest = max(settings.min_sites, int(round(settings.min_fraction * len(at))))
    home, runs, length = _bare_runs(tree, at, smallest)
    piece = _cut(home, runs, length, settings.cut_length(points), smallest)
    joined = (_join_like(points, is_output, piece, settings.join_nm, settings.share_alpha)
              if settings.compare_shares else
              _join_compact(points, piece, settings.min_silhouette))
    return np.unique(joined, return_inverse=True)[1], len(np.unique(piece))


def _varied(settings: ZoneSettings, rng: np.random.Generator) -> ZoneSettings:
    def scaled(value, most):                    # by up to a factor of ``most`` either way
        return value if value is None else float(value * most ** rng.uniform(-1, 1))

    return replace(settings, cut_nm=scaled(settings.cut_nm, 1.4),
                   cut_spread=scaled(settings.cut_spread, 1.4),
                   join_nm=scaled(settings.join_nm, 1.4),
                   share_alpha=scaled(settings.share_alpha, 5),
                   min_silhouette=scaled(settings.min_silhouette, 1.2))


def _steady(tree, at: np.ndarray, points: np.ndarray, is_output: np.ndarray,
            settings: ZoneSettings, group: np.ndarray) -> tuple[np.ndarray, float]:
    """``group``, or a consensus of the varied runs if most often they find another number of
    groups; and the share of the runs that find the number returned."""
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform

    rng, n = np.random.default_rng(0), len(at)
    labels = np.full((settings.stability_runs, n), -1, dtype=np.int64)
    for label in labels:
        some = np.sort(rng.permutation(n)[:max(1, int(round(0.9 * n)))])
        label[some] = _group(tree, at[some], points[some], is_output[some],
                             _varied(settings, rng))[0]
    found = labels.max(axis=1) + 1
    votes = np.bincount(found, minlength=group.max() + 2)
    now = int(group.max()) + 1
    best = now if votes[now] == votes.max() else int(votes.argmax())
    if best != now:
        # Sites grouped by how often the runs with that number of groups put them apart.
        apart, both = np.zeros((n, n)), np.zeros((n, n))
        for label in labels[found == best]:
            seen = label >= 0
            pair = seen[:, None] & seen
            both += pair
            apart += pair & (label[:, None] != label)
        apart = np.divide(apart, both, out=np.full((n, n), 0.5), where=both > 0)
        np.fill_diagonal(apart, 0)
        group = fcluster(linkage(squareform(apart, checks=False), "average"), best,
                         "maxclust") - 1
    return group, float(votes[best] / len(labels))


def synaptic_zones(skeleton: Skeleton, points_zyx_nm: Any, is_output: Any,
                   settings: ZoneSettings, *,
                   mesh: Optional[Mesh] = None) -> tuple[dict[str, np.ndarray], dict]:
    """The zone of each synaptic site of one cell.

    ``is_output`` marks the output sites (T-bars). Give the cell's finest ``mesh`` to attach
    sites along its surface; without it they attach to the nearest skeleton edge.

    Returns ``(per_site, summary)``. ``per_site`` holds ``zone``, numbered from 1 by
    decreasing number of sites (:data:`NO_ZONE` for a site off the main piece of skeleton),
    ``snap_nm`` and ``on_surface``. ``summary`` counts the sites, those left out, the pieces
    before rejoining and the zones, and has the cut length used (``cut_nm``) and ``stability``,
    the share of ``stability_runs`` that find this number of zones (NaN without them).
    """
    points = np.asarray(points_zyx_nm, dtype=np.float64).reshape(-1, 3)
    outputs = np.asarray(is_output, dtype=bool).ravel()
    if len(outputs) != len(points):
        raise ValueError(f"{len(points)} points but {len(outputs)} is_output flags")
    zone = np.full(len(points), NO_ZONE, dtype=np.int64)
    summary = {"n_sites": len(points), "n_no_zone": 0, "n_pieces": 0, "n_zones": 0,
               "cut_nm": float("nan"), "stability": float("nan")}
    if not len(points):
        return {"zone": zone, "snap_nm": np.zeros(0), "on_surface": np.zeros(0, bool)}, summary

    whole, _ = bridge_gaps(skeleton, settings.max_gap_nm)
    if mesh is not None:
        attached = attach_along_surface(whole, mesh, points)
        at, snap, on_surface = (attached[k] for k in ("vertex", "snap_nm", "on_surface"))
    else:
        line = attach_points(whole, points)
        ends = whole.edges[line["edge"]]
        at = np.where(line["t"] < 0.5, ends[:, 0], ends[:, 1])
        snap, on_surface = line["snap_nm"], np.zeros(len(points), dtype=bool)

    part = components(whole)[1][at]
    kept = part == np.bincount(part).argmax()
    these = _tree(whole, at[kept]), at[kept], points[kept], outputs[kept], settings
    group, n_pieces = _group(*these)
    if settings.stability_runs:
        group, summary["stability"] = _steady(*these, group)
    _, label, size = np.unique(group, return_inverse=True, return_counts=True)
    rank = np.empty(len(size), dtype=np.int64)
    rank[np.argsort(-size, kind="stable")] = np.arange(1, len(size) + 1)
    zone[kept] = rank[label]
    summary.update(n_no_zone=int((~kept).sum()), n_pieces=n_pieces, n_zones=len(size),
                   cut_nm=settings.cut_length(points[kept]))
    return {"zone": zone, "snap_nm": snap, "on_surface": on_surface}, summary


# --------------------------------------------------------------------------- #
# tables
# --------------------------------------------------------------------------- #
def synaptic_zone_tables(skeletons: Mapping[int, Skeleton], synapses: Any,
                         settings: ZoneSettings, *, frame: Any,
                         meshes: Optional[Mapping[int, Mesh]] = None):
    """``(sites, zones)`` for the cells in ``skeletons``.

    ``synapses`` has one row per connection, with ``pre_body``, ``post_body`` and
    ``pre_x`` .. ``post_z`` in ``frame``'s voxels. An output site is a distinct presynaptic
    position; every connection onto a cell is one input.

    - ``sites``: a row per distinct site: ``body_id``, ``side`` (``"pre"`` or ``"post"``),
      ``x``/``y``/``z`` as given, ``zone``, ``output_share`` (its zone's), ``snap_nm`` and
      ``on_surface``. ``body_id``, ``side`` and the position identify a site in ``synapses``.
    - ``zones``: a row per zone: ``body_id``, ``zone``, ``n_inputs``, ``n_outputs``,
      ``output_share``, its sites' mean position ``center_z/y/x_nm`` and the cell's ``cut_nm``
      and ``stability`` (see :func:`synaptic_zones`).

    Zone numbers mean nothing across cells; compare zones by their counts.
    """
    import pandas as pd

    axes = ("x", "y", "z")
    needed = ["pre_body", "post_body", *(f"{s}_{a}" for s in ("pre", "post") for a in axes)]
    missing = [c for c in needed if c not in synapses.columns]
    if missing:
        raise KeyError(f"synapse table has no column(s) {missing}")

    def ends(side: str, body: int):
        rows = synapses.loc[synapses[f"{side}_body"] == body, [f"{side}_{a}" for a in axes]]
        return rows.set_axis(list(axes), axis=1).assign(side=side)

    site_rows, zone_rows = [], []
    for body, skeleton in skeletons.items():
        table = pd.concat([ends("post", body), ends("pre", body).drop_duplicates()],
                          ignore_index=True)
        points = frame.to_nm(table[["z", "y", "x"]].to_numpy(dtype=np.float64))
        output = (table["side"] == "pre").to_numpy()
        per, summary = synaptic_zones(skeleton, points, output, settings,
                                mesh=None if meshes is None else meshes.get(body))
        share = np.full(len(table), np.nan)
        for zone in range(1, int(per["zone"].max(initial=0)) + 1):
            here = per["zone"] == zone
            share[here] = output[here].mean()
            center = points[here].mean(axis=0)
            zone_rows.append({"body_id": int(body), "zone": zone,
                              "n_inputs": int((~output[here]).sum()),
                              "n_outputs": int(output[here].sum()),
                              "output_share": float(output[here].mean()),
                              **{f"center_{a}_nm": float(c)
                                 for a, c in zip(("z", "y", "x"), center)},
                              "cut_nm": summary["cut_nm"],
                              "stability": summary["stability"]})
        table.insert(0, "body_id", int(body))
        site_rows.append(table.assign(zone=per["zone"], output_share=share,
                                      snap_nm=per["snap_nm"], on_surface=per["on_surface"])
                         .drop_duplicates(["side", *axes]))
    columns = ["body_id", "side", *axes, "zone", "output_share", "snap_nm", "on_surface"]
    sites = (pd.concat(site_rows, ignore_index=True)[columns] if site_rows
             else pd.DataFrame(columns=columns))
    zones = pd.DataFrame(zone_rows, columns=["body_id", "zone", "n_inputs", "n_outputs",
                                             "output_share", "center_z_nm", "center_y_nm",
                                             "center_x_nm", "cut_nm", "stability"])
    return sites, zones
