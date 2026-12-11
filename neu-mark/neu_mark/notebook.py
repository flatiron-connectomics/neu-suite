"""Fetches that return DataFrames and write nothing. The interactive entry point.

:mod:`neu_mark.ops` writes what these return, as tables plus a provenance record; both are
thin over :mod:`neu_mark.dvid`. Everything here is re-exported at the package top level:

    >>> from neu_mark import source, select_bodies, points, body_annotations
    >>> src   = source("dvid://dvid.example.org/93fdbc:main/synapses",
    ...               locked=True)
    >>> sel   = select_bodies(src, min_synapses=10)      # DataFrame: body, pre, post, syn
    >>> pts, rels = points(src, sel.head(50))           # DataFrames; nothing written
    >>> ann   = body_annotations("fly-a/dvid-main", sel.head(50))

:func:`connectome_parts` reads a whole node into what neuplex's ``Connectome.from_parts``
takes, as a published volume's synapse source and segment properties are read back.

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


def connectome_parts(location: str, bodies=None, *, criteria: str | None = None,
                     criteria_list: str | None = None, sizes_cache: str | None = None,
                     rules: str | None = None,
                     label: str | None = None, drop: Sequence[str] = (),
                     roi_spec: str | None = None, roi_layer: str | None = None,
                     roi_node: str | None = None, listed=None, counts: bool = True,
                     voxel_size_xyz: Sequence[float] | None = None, locked: bool = True,
                     threads: int = _dvid.DEFAULT_THREADS,
                     library: str | Path | None = None) -> dict[str, Any]:
    """A connectome read straight from a DVID node, as the parts of a published volume
    are read back: ``{"nodes", "read", "info", "meta"}`` for neuplex's
    ``Connectome.from_parts``.

    ``nodes`` is what ``neu_vol.segment_properties.segment_properties_frame`` gives for the
    segment properties ``neu-mark segment-properties`` would publish; ``read`` and ``info``
    are what ``neu_vol.annotations.read_all`` / ``read_info`` give for the synapse source
    ``neu-mark annotation-source`` would publish from a ``points --all`` fetch. Nothing is
    written.

    ``location`` is a volume-library name (a DVID entry or an export of one) or a node URL,
    ``dvid://SERVER/UUID``; each instance is found as :mod:`neu_mark.locate` says. With
    ``locked`` (the default) a branch ref resolves to its newest locked node, and an open
    uuid is refused, since an open node can change between the reads.

    The nodes are either ``bodies``, as :func:`body_ids` takes them, or the list
    ``criteria_list`` of the criteria file ``criteria``, selected as ``select-bodies
    --criteria`` selects it (with ``rules`` deciding each body's category, pairs counted
    from the synapses read here, sizes from the labelmap, and ``sizes_cache`` as there).
    Every synapse is read regardless, so a node's totals count partners outside them.

    ``rules``, ``label`` and ``drop`` are as ``segment-properties`` takes them. ``roi_spec``
    with ``roi_layer`` labels each synapse with that layer's ROIs, read from ``roi_node``
    (default: the same node): the lines gain ``roi`` / ``neuropil`` and the rules
    ``synapse_neuropils``. ``listed`` (body ids) adds ``pre_listed`` / ``post_listed``;
    ``counts`` the nodes' ``pre`` / ``post`` / ``syn`` from the labelsz index.
    ``voxel_size_xyz`` defaults to the labelmap's.
    """
    from neu_vol import dvid as _vdvid
    from neu_vol.dvid import parse_url
    from neu_vol.retry import with_retry
    from neu_vol.segment_properties import parse_segment_properties, segment_properties_frame

    from . import annsource, ops

    if (roi_spec is None) != (roi_layer is None):
        raise ValueError("roi_spec and roi_layer go together: the layer names the ROIs")
    if roi_node is not None and roi_spec is None:
        raise ValueError("roi_node says where the ROIs are read; pass roi_spec too")
    if (bodies is None) == (criteria is None):
        raise ValueError("pass the nodes as bodies, or as criteria with criteria_list")
    if (criteria is None) != (criteria_list is None):
        raise ValueError("criteria and criteria_list go together: the list names which "
                         "of the file's lists selects the nodes")
    if criteria is not None and rules is None:
        raise ValueError("criteria needs rules: its category rule decides each body's "
                         "category")
    chosen_by = None
    if criteria is not None:
        from . import criteria as _criteria

        chosen_by = _criteria.load(criteria, criteria_list)      # a bad list fails here
    listed_ids = None if listed is None else body_ids(listed)

    points_src = _dvid.open_points_source(
        {"backend": "dvid", **parse_url(_instance_url(location, "synapses", library))},
        prefer_locked=locked)

    def pinned(what: str) -> dict[str, Any]:
        """The node's ``what`` instance at the uuid the synapses were pinned to."""
        spec = parse_url(_instance_url(location, what, library))
        return {"backend": "dvid", **spec, "uuid": points_src["uuid"]}

    bodies_src = _dvid.open_bodies_source(pinned("annotations"))
    counts_src = (_dvid.open_counts_source(pinned("counts"))
                  if counts or chosen_by is not None else None)
    if voxel_size_xyz is None:
        labelmap = {**points_src, "instance": _dvid.require_sync(points_src)[0]}
        info = with_retry(lambda: _vdvid.instance_info(labelmap),
                          label=f"{_vdvid.spec_url(labelmap)} info")
        voxel_size_xyz = [float(v) for v in info["Extended"]["VoxelSize"]]

    fetched = _dvid.fetch_all_points(points_src, threads=threads)
    points, roi_record = fetched["points"], None
    if roi_spec is not None:
        from . import roi_layers

        rois = roi_layers.layer_rois(roi_layers.load_spec(roi_spec), roi_layer)
        roi_src = points_src
        if roi_node is not None:
            roi_src, _ = roi_layers.open_node(_instance_url(roi_node, "node", library),
                                              prefer_locked=locked)
        labelled = _dvid.label_point_rois(roi_src, points, rois)
        points = labelled["points"]
        roi_record = {"spec": roi_spec, "layer": roi_layer, "node": roi_src["uuid"],
                      "labeled": labelled["labeled"], "unlabeled": labelled["unlabeled"],
                      "ambiguous": labelled.get("ambiguous")}
    enriched, roi_kwargs = ops.enrich_for_source(fetched["connections"], points, roi_spec)
    lines = annsource.as_read(enriched, voxel_size_xyz=voxel_size_xyz, listed=listed_ids,
                              **roi_kwargs)

    selection = None
    if chosen_by is None:
        ids = body_ids(bodies)
    else:
        from . import selection as _selection

        selected = ops.select_criteria_bodies(
            counts_src, criteria=chosen_by, rules_path=rules, annotations_source=bodies_src,
            pairs=_selection.pair_counts(fetched["connections"]),
            labelmap_source=pinned("labels") if "size" in chosen_by.fields else None,
            sizes_cache=sizes_cache)
        ids = [int(b) for b in selected["bodies"]["body"]]
        selection = {k: v for k, v in selected["run"].items() if k != "rules"}
        selection["connections"] = "the synapses read here"

    made = ops.build_segment_properties(
        bodies_src, ids, counts_source=counts_src if counts else None,
        points=points if roi_spec is not None else None, roi_spec=roi_spec,
        rules_path=rules, label=label, drop=drop,
        synapses_from=_vdvid.spec_url(points_src))
    nodes = segment_properties_frame(parse_segment_properties(
        made["built"]["info"], where="the segment properties built"))

    meta = {"dvid": _dvid.node_record(points_src), "voxel_size_nm": list(voxel_size_xyz),
            "bodies": len(ids), "selection": selection, "elements": fetched["elements"],
            "connections": len(fetched["connections"]), "rois": roi_record,
            "listed": None if listed_ids is None else len(listed_ids),
            "rules": made["rules_record"]}
    return {"nodes": nodes, **lines, "meta": meta}


def _instance_url(location: str, what: str, library) -> str:
    """The URL of the node's ``what`` instance (``node``: the node itself), from a library
    name or a node URL."""
    from neu_vol.dvid import is_url

    from .locate import INSTANCES, dvid_url

    if not is_url(location):
        return dvid_url(location, what, library=library)
    scheme = "dvid+https://" if location.startswith("dvid+https://") else "dvid://"
    parts = [p for p in location[len(scheme):].split("/") if p]
    if len(parts) != 2:
        raise ValueError(f"{location!r} is not a node URL (dvid://SERVER/UUID); a "
                         f"connectome reads several instances of one node")
    node = f"{scheme}{parts[0]}/{parts[1]}"
    return node if what == "node" else f"{node}/{INSTANCES[what].format(labels='labels')}"


def synapse_counts(location, bodies=None, *, locked: bool = False, library=None):
    """Exact ``PreSyn``/``PostSyn`` counts for specific bodies, ignoring any threshold.

    :func:`select_bodies` finds the bodies above a threshold; this counts a given list.
    """
    if bodies is None:
        raise ValueError("synapse_counts needs a body list")
    src = _as_source(location, "counts", locked, library)
    return _dvid.fetch_synapse_counts_for(src, body_ids(bodies))
