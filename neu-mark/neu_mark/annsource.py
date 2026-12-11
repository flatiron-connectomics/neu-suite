"""Assembling a complete precomputed annotation source from a connections table.

One LINE per distinct (T-bar, PSD) coordinate pair. Writes what the format requires: an
``info``, a ``by_id`` index, one index per relationship, and spatial levels, all sharded
through :mod:`neu_vol.sharded`.

- **Annotation ids are hashed from both endpoints**, so they are stable: re-running gives
  the same ids, and a saved link stays valid when the body list grows.
- **A pair with one unknown body is still a line.** Geometry is always complete; the
  partner's body is unknown when it was not fetched. Such lines are kept by default
  (``include_partial=False`` drops them).
- **The spatial index emits each annotation at exactly one level**, coarse to fine, so a
  zoomed-out view draws a representative sample from one small cell. The sampling numbers
  are a starting point to check in a viewer, not fixed by the spec.
"""

from __future__ import annotations

import hashlib
import logging
import struct
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from neu_vol import annotations as ann

logger = logging.getLogger(__name__)

#: Index keys, named as in published sources.
BY_ID_KEY = "by_id"
REL_PRE, REL_POST = "body_pre", "body_post"
REL_KEYS = {REL_PRE: "by_rel_body_pre", REL_POST: "by_rel_body_post"}
SPATIAL_KEY = "by_spatial_level_{level}"

#: Value of an ROI property where the synapse is in no ROI.
NO_ROI = 0
NO_ROI_LABEL = "<none>"


def default_properties(rois: Mapping[str, Mapping[int, str]] | None = None, *,
                       listed: bool = False) -> list[dict[str, Any]]:
    """The properties of a synapse line, unsorted: element confidences, body ids truncated
    to uint32 (properties cannot be uint64) and the T-bar's fanout, plus one int16 enum per
    entry of ``rois`` (``{property id: {value: label}}``) and, with ``listed``, whether
    each end's body is one of the listed bodies."""
    props: list[dict[str, Any]] = [
        {"id": "conf_pre", "type": "float32",
         "description": "confidence of the presynaptic element"},
        {"id": "conf_post", "type": "float32",
         "description": "confidence of the postsynaptic element"},
        {"id": "body_pre_u32", "type": "uint32",
         "description": "presynaptic body id, TRUNCATED to 32 bits (properties cannot be "
                        "uint64); the full id is in the body_pre relationship"},
        {"id": "body_post_u32", "type": "uint32",
         "description": "postsynaptic body id, truncated to 32 bits"},
        {"id": "tbar_fanout", "type": "uint16",
         "description": "partners of this line's T-bar in the table; complete when the "
                        "T-bar's body was fetched"},
    ]
    if listed:
        props += [{"id": f"{side}_listed", "type": "uint8",
                   "description": f"1 if the {side}synaptic body is one of the listed "
                                  f"bodies (meshed, with segment properties), else 0"}
                  for side in ("pre", "post")]
    for prop_id, labels in (rois or {}).items():
        values = sorted({NO_ROI, *labels})
        props.append({"id": prop_id, "type": "int16",
                      "description": ROI_DESCRIPTIONS.get(prop_id, prop_id),
                      "enum_values": values,
                      "enum_labels": [labels.get(v, NO_ROI_LABEL) for v in values]})
    return props


#: The ROI properties :func:`roi_values` makes, and what each one means.
ROI_DESCRIPTIONS = {
    "roi": "ROI of the synapse (the T-bar's, else the PSD's), by the ROI spec's id",
    "neuropil": "top-level neuropil of that ROI, by the ROI spec's id",
}


def roi_values(frame, ids: Mapping[str, int], top_level: Mapping[str, str]
               ) -> tuple[dict[str, np.ndarray], dict[str, dict[int, str]]]:
    """``roi`` and ``neuropil`` per line, as ROI spec ids, from ``pre_roi`` / ``post_roi``.

    The ids are the ones the ROI layers paint, so a synapse coloured by id matches its
    neuropil's mesh. A line takes its T-bar's ROI, else its PSD's (a T-bar outside the
    body list was not fetched). Returns ``(values, {property: {id: name}})``.
    """
    for column in ("pre_roi", "post_roi"):
        if column not in frame.columns:
            raise KeyError(
                f"the connections table has no {column!r} column: fetch the points with "
                f"--rois, and join it with tables.enrich_connections(conns, points, "
                f"columns=('conf', 'roi'))")
    names = frame["pre_roi"].where(frame["pre_roi"].notna(), frame["post_roi"])
    present = sorted(str(n) for n in names.dropna().unique())
    unknown = [n for n in present if n not in ids or n not in top_level]
    if unknown:
        raise KeyError(f"ROI(s) {', '.join(unknown)} have no id or no top-level neuropil in "
                       f"the ROI spec; the points were labelled with a different set")
    tops = sorted({top_level[n] for n in present})
    missing = [t for t in tops if t not in ids]
    if missing:
        raise KeyError(f"top-level neuropil(s) {', '.join(missing)} have no id in the ROI "
                       f"spec")
    as_id = {n: ids[n] for n in present}
    values = {
        "roi": names.map(as_id).fillna(NO_ROI).to_numpy(dtype="int16"),
        "neuropil": names.map({n: ids[top_level[n]] for n in present})
                         .fillna(NO_ROI).to_numpy(dtype="int16"),
    }
    labels = {"roi": {ids[n]: n for n in present}, "neuropil": {ids[t]: t for t in tops}}
    return values, labels


def tbar_fanout(frame) -> np.ndarray:
    """How many lines share each line's presynaptic coordinate, capped at uint16."""
    from . import tables

    pre = tables.positions_xyz(frame, "pre_")
    _, inverse, counts = np.unique(pre, axis=0, return_inverse=True, return_counts=True)
    return np.minimum(counts[inverse.ravel()], np.iinfo(np.uint16).max).astype("uint16")


def annotation_ids(pre_xyz: np.ndarray, post_xyz: np.ndarray) -> np.ndarray:
    """Stable uint64 ids, hashed from both endpoints.

    blake2b over the six little-endian int32 coordinates, truncated to 63 bits (the top bit
    clear, for consumers that read it as signed). :func:`build` checks for collisions.
    """
    pre = np.asarray(pre_xyz, dtype="<i4")
    post = np.asarray(post_xyz, dtype="<i4")
    if pre.shape != post.shape or pre.ndim != 2 or pre.shape[1] != 3:
        raise ValueError(f"endpoints must both be (n, 3); got {pre.shape} and {post.shape}")
    packed = np.hstack([pre, post]).tobytes()
    stride = 24
    out = np.empty(len(pre), dtype="<u8")
    for i in range(len(pre)):
        digest = hashlib.blake2b(packed[i * stride:(i + 1) * stride], digest_size=8).digest()
        out[i] = struct.unpack("<Q", digest)[0] >> 1
    return out


def _cells(points: np.ndarray, lower: np.ndarray, chunk: np.ndarray,
           grid: np.ndarray) -> np.ndarray:
    """Which cell each point falls in, as the key a viewer asks for: the cell's compressed
    Morton code (:func:`neu_vol.sharded.compressed_morton_code`), not a row-major index,
    which would produce a complete file that renders almost nothing. Everything is xyz.
    """
    from neu_vol.sharded import compressed_morton_code

    idx = np.floor((points - lower) / chunk).astype(np.int64)
    np.clip(idx, 0, grid - 1, out=idx)
    return compressed_morton_code(idx, [int(g) for g in grid])


def next_level(grid: Sequence[int], extent: Sequence[float]) -> dict[str, Any]:
    """One level finer: halve the axis whose cells are longest, keeping cells roughly cubic."""
    grid = np.asarray(grid, dtype=np.int64).copy()
    extent = np.asarray(extent, dtype=float)
    grid[int(np.argmax(extent / grid))] *= 2
    return {"grid_shape": [int(g) for g in grid],
            "chunk_size": [float(e / g) for e, g in zip(extent, grid)]}


def plan_spatial(n: int, lower: Sequence[float], upper: Sequence[float], *,
                 per_cell: int = 4_000, max_levels: int = 16) -> list[dict[str, Any]]:
    """Grid shapes, coarsest first — the schedule assuming annotations spread evenly.

    A starting guess: synapses concentrate in neuropil, so :func:`_assign_levels` extends
    the schedule from the real distribution.
    """
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    extent = upper - lower
    levels = [{"grid_shape": [1, 1, 1], "chunk_size": [float(e) for e in extent]}]
    while n / int(np.prod(levels[-1]["grid_shape"])) > per_cell and len(levels) < max_levels:
        levels.append(next_level(levels[-1]["grid_shape"], extent))
    return levels


def _assign_levels(pre_xyz: np.ndarray, levels: list[dict[str, Any]],
                   lower: np.ndarray, extent: np.ndarray, limit_per_cell: int,
                   rng: np.random.Generator, max_levels: int
                   ) -> tuple[list[dict[int, np.ndarray]], list[int]]:
    """Which annotations each level emits, coarse to fine, each exactly once.

    The format's generation algorithm:

        maxCount(level) = the most remaining annotations in any one cell
        p(level)        = min(1, limit / maxCount(level))
        emitted(cell)   = each remaining annotation in `cell`, independently, with prob. p

    Emitted annotations are removed before the next level, until none remain. **p is one
    number per level, for every cell.** Capping each cell at `limit` instead would drain
    sparse cells completely at a coarse level, so a viewer zoomed in on them would find
    nothing at the finer levels.

    ``levels`` is extended in place if needed. A line is placed by its presynaptic endpoint.
    """
    remaining = np.arange(len(pre_xyz))
    per_level: list[dict[int, np.ndarray]] = []
    limits: list[int] = []
    depth = 0
    while True:
        if depth == len(levels):
            levels.append(next_level(levels[-1]["grid_shape"], extent))
        level = levels[depth]
        grid = np.asarray(level["grid_shape"], dtype=np.int64)
        chunk = np.asarray(level["chunk_size"], dtype=float)

        which = _cells(pre_xyz[remaining], lower, chunk, grid)
        order = np.argsort(which, kind="stable")
        groups = [g for g in np.split(order, np.flatnonzero(np.diff(which[order])) + 1)
                  if len(g)]
        max_count = max(len(g) for g in groups)

        # The last allowed level emits everything left.
        terminal = len(levels) >= max_levels and depth == len(levels) - 1
        p = 1.0 if terminal else min(1.0, limit_per_cell / max_count)

        cells: dict[int, np.ndarray] = {}
        keep_mask = np.zeros(len(remaining), dtype=bool)
        for members in groups:
            take = members if p >= 1.0 else members[rng.random(len(members)) < p]
            if not len(take):
                continue
            cells[int(which[members[0]])] = remaining[np.sort(take)]
            keep_mask[take] = True
        remaining = remaining[~keep_mask]

        per_level.append(cells)
        # Declare the largest cell actually written: random emission lands near the target,
        # not on it.
        limits.append(max(1, max((len(v) for v in cells.values()), default=1)))
        if not len(remaining):
            return per_level, limits
        if terminal:
            raise RuntimeError(
                f"{len(remaining)} annotations were not emitted at {max_levels} levels; the "
                f"terminal level emits everything left, so this is a bug, not a setting")
        depth += 1


def line_values(connections, *, roi_ids: Mapping[str, int] | None = None,
                top_level: Mapping[str, str] | None = None,
                listed: Iterable[int] | None = None,
                include_partial: bool = True) -> dict[str, Any]:
    """Each line's id, endpoints, bodies and property values, exactly as :func:`build`
    encodes them; options as there.

    Returns ``{"frame", "total", "ids", "pre_xyz", "post_xyz", "pre_body", "post_body",
    "have_pre", "have_post", "properties", "values", "roi_labels"}``. ``frame`` is the
    table of the lines kept, ``total`` the connections given; endpoints are int32 xyz;
    bodies are uint64, 0 where ``have_*`` is false; ``values`` has one array per property.
    """
    from . import tables

    frame = connections
    total = len(frame)
    if not total:
        raise ValueError("no connections to write")
    if (roi_ids is None) != (top_level is None):
        raise ValueError("roi_ids and top_level go together: both come from the ROI spec")

    # Counted before partial lines are dropped: those partners are still partners.
    frame = frame.assign(_tbar_fanout=tbar_fanout(frame))
    have_pre = frame["pre_body"].notna().to_numpy()
    have_post = frame["post_body"].notna().to_numpy()
    if not include_partial:
        frame = frame[have_pre & have_post].reset_index(drop=True)
        have_pre = have_post = np.ones(len(frame), dtype=bool)
    if not len(frame):
        raise ValueError("every connection was dropped; nothing to write")

    pre_xyz = tables.positions_xyz(frame, "pre_").astype("<i4")
    post_xyz = tables.positions_xyz(frame, "post_").astype("<i4")
    ids = annotation_ids(pre_xyz, post_xyz)
    if len(np.unique(ids)) != len(ids):
        raise RuntimeError(
            f"{len(ids) - len(np.unique(ids))} annotation ids collide; ids are hashed from "
            f"the endpoint pair, so a collision means two lines share both endpoints")

    roi_columns, roi_labels = ({}, None) if roi_ids is None else roi_values(
        frame, roi_ids, top_level)
    props = ann.sort_properties(default_properties(roi_labels, listed=listed is not None))
    pre_body = frame["pre_body"].fillna(0).astype("uint64").to_numpy()
    post_body = frame["post_body"].fillna(0).astype("uint64").to_numpy()
    listed_columns: dict[str, np.ndarray] = {}
    if listed is not None:
        members = np.unique(np.asarray(list(listed), dtype="uint64"))
        listed_columns = {
            "pre_listed": (np.isin(pre_body, members) & have_pre).astype("uint8"),
            "post_listed": (np.isin(post_body, members) & have_post).astype("uint8")}

    # Refuse rather than zero-fill a missing conf column, which would show confidence 0 for
    # every synapse. Confidence comes from elements, via `tables.enrich_connections`.
    for column, hint in (("pre_conf", "tables.enrich_connections(conns, points)"),
                         ("post_conf", "tables.enrich_connections(conns, points)")):
        if column not in frame.columns:
            raise KeyError(
                f"the connections table has no {column!r} column, so the conf property "
                f"would be written as zeros for every annotation. Add it with {hint}.")

    values: dict[str, Any] = {
        "conf_pre": frame["pre_conf"].to_numpy(dtype="float32", na_value=np.float32("nan")),
        "conf_post": frame["post_conf"].to_numpy(dtype="float32", na_value=np.float32("nan")),
        "body_pre_u32": (pre_body & 0xFFFFFFFF).astype("uint32"),
        "body_post_u32": (post_body & 0xFFFFFFFF).astype("uint32"),
        "tbar_fanout": frame["_tbar_fanout"].to_numpy(dtype="uint16"),
        **roi_columns,
        **listed_columns,
    }
    return {"frame": frame.drop(columns=["_tbar_fanout"]), "total": total, "ids": ids,
            "pre_xyz": pre_xyz, "post_xyz": post_xyz,
            "pre_body": pre_body, "post_body": post_body,
            "have_pre": have_pre, "have_post": have_post,
            "properties": props, "values": values, "roi_labels": roi_labels}


def as_read(connections, *, voxel_size_xyz: Sequence[float],
            roi_ids: Mapping[str, int] | None = None,
            top_level: Mapping[str, str] | None = None,
            listed: Iterable[int] | None = None,
            include_partial: bool = True) -> dict[str, Any]:
    """The source :func:`build` would make, in the form it is read back in, without
    encoding: ``{"read", "info"}`` as :func:`neu_vol.annotations.read_all` and
    ``read_info`` return them for the written source (``info`` without index sharding or
    spatial levels). Options as :func:`build`; the bounds are the lines' extent."""
    lines = line_values(connections, roi_ids=roi_ids, top_level=top_level, listed=listed,
                        include_partial=include_partial)
    relationships = {}
    for rel, bodies, have in ((REL_PRE, lines["pre_body"], lines["have_pre"]),
                              (REL_POST, lines["post_body"], lines["have_post"])):
        offsets = np.concatenate([[0], np.cumsum(have)]).astype("uint64")
        relationships[rel] = (offsets, bodies[have])
    geometry = np.hstack([lines["pre_xyz"], lines["post_xyz"]]).astype("<f4")
    corners = np.vstack([lines["pre_xyz"], lines["post_xyz"]]).astype(float)
    info = ann.build_info(
        lower_bound=corners.min(axis=0), upper_bound=corners.max(axis=0) + 1.0,
        voxel_size_xyz=voxel_size_xyz, annotation_type=ann.LINE,
        properties=lines["properties"],
        relationships=[{"id": rel, "key": REL_KEYS[rel]} for rel in (REL_PRE, REL_POST)],
        by_id={"key": BY_ID_KEY})
    read = {"ids": lines["ids"], "geometry": geometry,
            "values": {p["id"]: lines["values"][p["id"]] for p in lines["properties"]},
            "relationships": relationships}
    return {"read": read, "info": info}


def build(connections, *, lower_bound: Sequence[float], upper_bound: Sequence[float],
          voxel_size_xyz: Sequence[float], roi_ids: Mapping[str, int] | None = None,
          top_level: Mapping[str, str] | None = None,
          listed: Iterable[int] | None = None,
          include_partial: bool = True, per_cell: int = 4_000,
          max_levels: int = 16, seed: int = 0) -> dict[str, Any]:
    """Everything needed to write a source, from a ``connections`` table.

    ``roi_ids`` (ROI name to the ROI spec's id) and ``top_level`` (ROI to its top-level
    neuropil) add the ``roi`` and ``neuropil`` properties, from the table's ``pre_roi`` /
    ``post_roi`` (:func:`roi_values`). ``listed`` (body ids) adds ``pre_listed`` /
    ``post_listed``, for hiding synapses on bodies the segmentation does not show.

    Returns ``{"info", "by_id", "relationships", "spatial", "report"}`` where the index values
    are ``{key: [(chunk_id, payload)]}`` ready for :func:`neu_vol.sharded.write_all`.
    Nothing is written here, so the caller can inspect or test it first.
    """
    from neu_vol import sharded

    lines = line_values(connections, roi_ids=roi_ids, top_level=top_level, listed=listed,
                        include_partial=include_partial)
    frame, total, ids = lines["frame"], lines["total"], lines["ids"]
    pre_xyz, post_xyz = lines["pre_xyz"], lines["post_xyz"]
    pre_body, post_body = lines["pre_body"], lines["post_body"]
    have_pre, have_post = lines["have_pre"], lines["have_post"]
    props, values, roi_labels = lines["properties"], lines["values"], lines["roi_labels"]

    geometry = np.hstack([pre_xyz, post_xyz]).astype("<f4")

    # ---- by_id: the single encoding, the only one carrying relationships ----
    by_id_entries = []
    for i in range(len(frame)):
        related = [[int(pre_body[i])] if have_pre[i] else [],
                   [int(post_body[i])] if have_post[i] else []]
        by_id_entries.append((int(ids[i]), ann.encode_single(
            geometry[i], properties=props,
            values={p["id"]: values[p["id"]][i] for p in props},
            relationships=related)))

    # ---- one index per relationship, keyed by body, holding that body's lines ----
    rel_entries: dict[str, list[tuple[int, bytes]]] = {}
    for rel, bodies, mask in ((REL_PRE, pre_body, have_pre),
                              (REL_POST, post_body, have_post)):
        entries = []
        present = np.flatnonzero(mask)
        order = present[np.argsort(bodies[present], kind="stable")]
        for group in np.split(order, np.flatnonzero(np.diff(bodies[order])) + 1):
            if not len(group):
                continue
            entries.append((int(bodies[group[0]]), ann.encode_group(
                geometry[group], ids[group], properties=props,
                values={p["id"]: values[p["id"]][group] for p in props})))
        rel_entries[rel] = entries

    # ---- spatial levels ----
    lower = np.asarray(lower_bound, dtype=float)
    extent = np.asarray(upper_bound, dtype=float) - lower
    levels = plan_spatial(len(frame), lower_bound, upper_bound,
                          per_cell=per_cell, max_levels=max_levels)
    assigned, limits = _assign_levels(pre_xyz.astype(float), levels, lower, extent, per_cell,
                                      np.random.default_rng(seed), max_levels)
    del levels[len(assigned):]      # drop unused levels from the guess

    spatial_entries: list[list[tuple[int, bytes]]] = []
    for level, cells in zip(levels, assigned):
        entries = []
        for cell, members in cells.items():
            entries.append((int(cell), ann.encode_group(
                geometry[members], ids[members], properties=props,
                values={p["id"]: values[p["id"]][members] for p in props})))
        spatial_entries.append(entries)

    # ---- sharding, sized to each index ----
    by_id_sharding = sharded.plan_sharding(len(by_id_entries))
    rel_sharding = {rel: sharded.plan_sharding(max(1, len(e)))
                    for rel, e in rel_entries.items()}
    spatial_sharding = [sharded.plan_sharding(max(1, len(e))) for e in spatial_entries]

    info = ann.build_info(
        lower_bound=lower_bound, upper_bound=upper_bound, voxel_size_xyz=voxel_size_xyz,
        annotation_type=ann.LINE, properties=props,
        relationships=[{"id": rel, "key": REL_KEYS[rel], "sharding": rel_sharding[rel]}
                       for rel in (REL_PRE, REL_POST)],
        by_id={"key": BY_ID_KEY, "sharding": by_id_sharding},
        spatial=[{"key": SPATIAL_KEY.format(level=i), **level,
                  "limit": limits[i], "sharding": spatial_sharding[i]}
                 for i, level in enumerate(levels)])

    report = {
        "connections": total, "lines": len(frame),
        "dropped_partial": total - len(frame) if not include_partial else 0,
        "both_bodies": int((have_pre & have_post).sum()),
        "one_body": int((have_pre ^ have_post).sum()),
        "stride": ann.record_size(ann.LINE, props),
        "fanout_max": int(values["tbar_fanout"].max()),
        "fanout_median": float(np.median(values["tbar_fanout"])),
        "in_roi": int((values["roi"] != NO_ROI).sum()) if roi_labels else None,
        "rois": len(roi_labels["roi"]) if roi_labels else None,
        "listed_both": (int((values["pre_listed"] & values["post_listed"]).sum())
                        if listed is not None else None),
        "listed_neither": (int((~(values["pre_listed"].astype(bool)
                                  | values["post_listed"].astype(bool))).sum())
                           if listed is not None else None),
        "by_id_shards": 2 ** by_id_sharding["shard_bits"],
        "levels": [{"grid": lvl["grid_shape"], "cells": len(e), "limit": limits[i]}
                   for i, (lvl, e) in enumerate(zip(levels, spatial_entries))],
    }
    # `table` is the frame actually encoded (fewer rows with include_partial=False).
    return {"info": info, "by_id": by_id_entries, "relationships": rel_entries,
            "spatial": spatial_entries, "report": report, "table": frame}


def write(dst: str, built: Mapping[str, Any]) -> list[str]:
    """Write the ``info`` and every index. Returns the keys written."""
    from neu_vol import sharded
    from neu_vol.location import write_json

    info = built["info"]
    write_json(dst, dict(info), "info")
    written = ["info"]

    sharded.write_all(dst, info["by_id"]["sharding"], built["by_id"], BY_ID_KEY)
    written.append(f"{BY_ID_KEY}/")
    logger.info("wrote %d annotations to %s/", len(built["by_id"]), BY_ID_KEY)

    for rel in info["relationships"]:
        entries = built["relationships"][rel["id"]]
        sharded.write_all(dst, rel["sharding"], entries, rel["key"])
        written.append(f"{rel['key']}/")
        logger.info("wrote %d bodies to %s/", len(entries), rel["key"])

    for level, entries in zip(info["spatial"], built["spatial"]):
        sharded.write_all(dst, level["sharding"], entries, level["key"])
        written.append(f"{level['key']}/")
        logger.info("wrote %d cells to %s/", len(entries), level["key"])
    return written


def verify(src: str, connections, *, sample: int = 200, seed: int = 0) -> dict[str, Any]:
    """Read a written source back and check it against the table it was built from.

    Fetches ``sample`` rows by id and compares endpoints, confidences and relationships,
    checks one body's relationship index in full, then the spatial index
    (:func:`verify_spatial`). Only a read-back shows the keys are right: a wrong key leaves
    correct bytes on the store and nothing in the viewer.
    """
    from . import tables

    info = ann.read_info(src)

    pre_xyz = tables.positions_xyz(connections, "pre_").astype("<i4")
    post_xyz = tables.positions_xyz(connections, "post_").astype("<i4")
    ids = annotation_ids(pre_xyz, post_xyz)

    rng = np.random.default_rng(seed)
    rows = rng.choice(len(ids), size=min(sample, len(ids)), replace=False)
    problems: list[str] = []
    for row in rows:
        got = ann.read_annotation(src, int(ids[row]), info=info)
        if got is None:
            problems.append(f"id {int(ids[row])} (row {row}) is not in by_id")
            continue
        want = np.concatenate([pre_xyz[row], post_xyz[row]]).astype("<f4")
        if not np.array_equal(got["geometry"], want):
            problems.append(f"row {row}: geometry {got['geometry']} != {want}")
        for prop, column in (("conf_pre", "pre_conf"), ("conf_post", "post_conf")):
            if column not in connections.columns:
                continue
            a, b = float(got["values"][prop]), float(connections[column].iloc[row])
            if not (a == b or (np.isnan(a) and np.isnan(b))):
                problems.append(f"row {row}: {prop} {a} != {b}")
        for rel_index, column in ((0, "pre_body"), (1, "post_body")):
            value = connections[column].iloc[row]
            want_rel = [] if pd_isna(value) else [int(value)]
            if got["relationships"][rel_index] != want_rel:
                problems.append(f"row {row}: {column} {got['relationships'][rel_index]} "
                                f"!= {want_rel}")

    # One body's relationship index in full: what "this body's synapses" fetches.
    bodies = connections["pre_body"].dropna()
    body_check: dict[str, Any] = {}
    if len(bodies):
        body = int(bodies.value_counts().index[0])
        expected = int((connections["pre_body"] == body).sum())
        group = ann.read_related(src, REL_PRE, body, info=info)
        found = 0 if group is None else len(group["ids"])
        body_check = {"body": body, "expected": expected, "found": found}
        if found != expected:
            problems.append(f"body {body}: pre index holds {found} lines, table says "
                            f"{expected}")

    spatial = verify_spatial(src, info)
    problems.extend(spatial["problems"])

    return {"sampled": len(rows), "problems": problems, "body_check": body_check,
            "levels": len(info["spatial"]), "spatial": spatial}


def verify_spatial(src: str, info: Mapping[str, Any], *, per_level: int = 3,
                   seed: int = 0) -> dict[str, Any]:
    """Fetch spatial cells by the key a viewer computes, and check what comes back.

    Checks two things: that cells can be found by the key a reader computes from a grid
    position (a compressed Morton code), and that each annotation in a cell lies inside the
    cell's bounds.
    """
    from neu_vol import sharded
    from neu_vol.location import read_json

    if info is None:
        info = read_json(src, "info")
    lower = np.asarray(info["lower_bound"], dtype=float)
    rng = np.random.default_rng(seed)
    problems: list[str] = []
    checked = found = 0

    for depth, level in enumerate(info["spatial"]):
        grid = np.asarray(level["grid_shape"], dtype=np.int64)
        chunk = np.asarray(level["chunk_size"], dtype=float)
        # Cells are chosen by position; an empty cell and a mis-keyed one look the same, so
        # only the total found is checked.
        cells = np.stack([rng.integers(0, int(g), size=per_level) for g in grid], axis=1)
        for position in cells:
            checked += 1
            code = sharded.compressed_morton_code([int(v) for v in position],
                                                  [int(g) for g in grid])
            raw = sharded.read_one(src, level["sharding"], code, level["key"])
            if raw is None:
                continue
            found += 1
            group = ann.decode_group(raw, annotation_type=info["annotation_type"],
                                     properties=info["properties"])
            # Placed by the presynaptic endpoint, the first half of the geometry.
            pre = group["geometry"][:, :3]
            cell_lo = lower + position * chunk
            inside = np.all((pre >= cell_lo - 1e-6)
                            & (pre <= cell_lo + chunk + 1e-6), axis=1)
            if not inside.all():
                problems.append(
                    f"level {depth} cell {tuple(int(v) for v in position)}: "
                    f"{int((~inside).sum())} of {len(inside)} annotations lie outside the "
                    f"cell's own bounds")
    if not found:
        problems.append(
            f"none of {checked} sampled spatial cells could be read; the spatial index is "
            f"present but not addressable at the keys a viewer computes")
    return {"checked": checked, "found": found, "problems": problems}


def pd_isna(value: Any) -> bool:
    """``pandas.isna`` without importing pandas at module scope."""
    import pandas as pd

    return bool(pd.isna(value))


def format_report(report: Mapping[str, Any]) -> list[str]:
    lines = [f"lines: {report['lines']:,} from {report['connections']:,} connections"
             f"   stride: {report['stride']} bytes"]
    if report.get("dropped_partial"):
        lines.append(f"  dropped {report['dropped_partial']:,} with an unresolved partner")
    lines.append(f"  both bodies known: {report['both_bodies']:,}"
                 f"   one only: {report['one_body']:,}")
    if "fanout_max" in report:
        lines.append(f"  T-bar fanout: median {report['fanout_median']:g}, "
                     f"max {report['fanout_max']}")
    if report.get("listed_both") is not None:
        lines.append(f"  both ends on listed bodies: {report['listed_both']:,}   "
                     f"neither: {report['listed_neither']:,}")
    if report.get("in_roi") is not None:
        lines.append(f"  in an ROI: {report['in_roi']:,} "
                     f"({report['in_roi'] / max(1, report['lines']):.1%}), "
                     f"{report['rois']} ROIs")
    lines.append(f"  by_id: {report['by_id_shards']} shards")
    for i, lvl in enumerate(report["levels"]):
        lines.append(f"  level {i}: grid {lvl['grid']}  {lvl['cells']} cells  "
                     f"limit {lvl['limit']}")
    return lines
