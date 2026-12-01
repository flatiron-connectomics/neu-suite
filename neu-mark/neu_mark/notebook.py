"""Fetches that return DataFrames and write nothing. The interactive entry point.

:mod:`neu_mark.ops` writes what these return, as tables plus a provenance record; both are
thin over :mod:`neu_mark.dvid`. Everything here is re-exported at the package top level:

    >>> from neu_mark import source, select_bodies, points, body_annotations
    >>> src   = source("dvid://dvid.example.org/93fdbc:main/synapses",
    ...               locked=True)
    >>> sel   = select_bodies(src, min_synapses=10)      # DataFrame: body, pre, post, syn
    >>> pts, rels = points(src, sel.head(50))           # DataFrames; nothing written
    >>> ann   = body_annotations("fly-a/dvid-main", sel.head(50))

A source is a ``dvid://`` URL, the name of a volume in the volume library
(:mod:`neu_mark.locate`: ``"fly-a/dvid-main"`` reads that node's synapses, body records or
counts, whichever the function wants), or an already-opened source dict.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from . import dvid as _dvid

#: Which `open_*_source` to use for each kind of read, and what it reads on a library node.
_OPENERS = {
    "points": (_dvid.open_points_source, "synapses"),
    "bodies": (_dvid.open_bodies_source, "annotations"),
    "counts": (_dvid.open_counts_source, "counts"),
}


def source(location: str | Mapping[str, Any], *, kind: str = "points",
           locked: bool = False, library: str | Path | None = None) -> dict[str, Any]:
    """Resolve a location to an opened source: concrete uuid, validated instance type.

    ``kind`` is ``"points"`` (an annotation instance), ``"bodies"`` (keyvalue) or
    ``"counts"`` (a labelsz index, or the annotation instance it indexes). The node is
    pinned once, so later calls read the same version even if the branch moves.
    ``library`` is the volume-library directory, for a library name (default: found as
    :mod:`neu_mark.locate` says).
    """
    if kind not in _OPENERS:
        raise ValueError(f"kind must be one of {', '.join(_OPENERS)}; got {kind!r}")
    opener, what = _OPENERS[kind]
    if isinstance(location, Mapping):
        # A spec or opened source; re-opening is cheap and validates the instance type.
        spec = dict(location)
    else:
        from neu_vol.dvid import parse_url

        from .locate import dvid_url

        spec = {"backend": "dvid", **parse_url(dvid_url(location, what, library=library))}
    return opener(spec, prefer_locked=locked)


def _as_source(location, kind: str, locked: bool, library) -> dict[str, Any]:
    if isinstance(location, Mapping) and location.get("node") is not None:
        return dict(location)                     # already opened; do not re-resolve
    return source(location, kind=kind, locked=locked, library=library)


def body_ids(bodies) -> list[int]:
    """Body ids from a DataFrame (its ``body``, ``bodyid`` or ``body_id`` column), a Series,
    an iterable, a body-list file path, or a single id."""
    import pandas as pd

    from . import bodies as _bodies

    if isinstance(bodies, pd.DataFrame):
        for name in ("body", "bodyid", "body_id"):
            if name in bodies.columns:
                return [int(v) for v in bodies[name]]
        raise KeyError(
            f"no body column in the frame (has {', '.join(map(str, bodies.columns))})")
    if isinstance(bodies, pd.Series):
        return [int(v) for v in bodies.dropna()]
    if isinstance(bodies, str):
        return _bodies.load(bodies)
    if isinstance(bodies, Iterable):
        return [int(v) for v in bodies]
    return [int(bodies)]


def select_bodies(location, *, min_synapses: int = 10, min_pre: int = 0,
                  min_post: int = 0, limit: int | None = None, locked: bool = False,
                  library=None):
    """Bodies ranked by synapse count. Returns ``body``, ``pre``, ``post``, ``syn``.

    The query behind ``neu-mark select-bodies``, without writing anything.
    """
    src = _as_source(location, "counts", locked, library)
    return _dvid.fetch_synapse_counts(src, min_total=min_synapses, min_pre=min_pre,
                                      min_post=min_post, limit=limit)


def points(location, bodies, *, threads: int = _dvid.DEFAULT_THREADS,
           locked: bool = False, library=None, connections: bool = False,
           rois: Sequence[str] | str | None = None,
           on_roi_overlap: str = "warn"):
    """Point annotations for ``bodies``. Returns ``(points, relationships)``.

    With ``connections=True`` returns ``(points, relationships, connections)``, the last
    being de-duplicated ``(tbar, psd)`` pairs; check how much of it resolved with
    :func:`neu_mark.tables.match_rate`.

    ``rois`` (ROI names, as a list or a comma-separated string) adds a ``roi`` column to the
    points frame only, since a relationship's two ends may be in different neuropils.
    :func:`neu_mark.tables.body_roi_counts` aggregates it per body.
    """
    src = _as_source(location, "points", locked, library)
    result = _dvid.fetch_points(src, body_ids(bodies), threads=threads)
    if rois:
        labelled = _dvid.label_point_rois(
            src, result["points"], roi_set(rois),
            on_overlap=on_roi_overlap)
        result["points"] = labelled["points"]
        result["rois"] = labelled
    if connections:
        return result["points"], result["relationships"], result["connections"]
    return result["points"], result["relationships"]


def roi_set(rois: Sequence[str] | str) -> list[str]:
    """An ROI name list from a list or a comma-separated string."""
    if isinstance(rois, str):
        return [r.strip() for r in rois.split(",") if r.strip()]
    return [str(r).strip() for r in rois if str(r).strip()]


def body_annotations(location, bodies=None, *, locked: bool = False, library=None):
    """The per-body property records for ``bodies``, as one row per body."""
    if bodies is None:
        raise ValueError(
            "body_annotations needs a body list: DVID cannot cheaply enumerate the bodies "
            "worth asking about. Get one from select_bodies().")
    src = _as_source(location, "bodies", locked, library)
    return _dvid.fetch_body_annotations(src, body_ids(bodies))["bodies"]


def all_body_annotations(location, *, locked: bool = False, library=None):
    """Every record in the property keyvalue instance, as one row per body.

    A different population from a synapse-selected body list: most glia, for instance, sit
    below any synapse threshold. About a minute for ~58,000 records (see
    :func:`neu_mark.dvid.fetch_all_body_annotations`).
    """
    src = _as_source(location, "bodies", locked, library)
    from . import tables as _tables

    return _tables.keyvalues_to_frame(
        _dvid.fetch_all_body_annotations(src)["records"])


def synapse_counts(location, bodies=None, *, locked: bool = False, library=None):
    """Exact ``PreSyn``/``PostSyn`` counts for specific bodies, ignoring any threshold.

    :func:`select_bodies` finds the bodies above a threshold; this counts a given list.
    """
    if bodies is None:
        raise ValueError("synapse_counts needs a body list")
    src = _as_source(location, "counts", locked, library)
    return _dvid.fetch_synapse_counts_for(src, body_ids(bodies))
