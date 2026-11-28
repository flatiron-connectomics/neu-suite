"""Block-first meshing: stage 1 (mesh a block's labels) + stage 2 (assemble a body).

Stage 1 (`mesh_block`): mesh every present (or allowlisted) label of one block, read with a
halo of its neighbours and clipped to the triangles the block owns, so fragments of one
body partition its surface exactly; peak memory is one block, never a whole-object mask.
Stage 2 (`assemble_body`): concatenate a body's fragments and ``stitch_adjacent_faces``
(merge the identical vertices on the shared faces) into one mesh, keeping **all**
components; `clean_mesh` then drops enclosed cavities and dust (``MeshConfig``).
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from .config import MeshConfig


def mesh_block(seg_zyx: np.ndarray, cfg: MeshConfig, allowlist: set[int] | None = None, *,
               start_vox_zyx: Sequence[int] = (0, 0, 0),
               halo: tuple[Sequence[int], Sequence[int]] = ((0, 0, 0), (0, 0, 0)),
               voxel_size_zyx: Sequence[float] = (1.0, 1.0, 1.0),
               origin_nm_zyx: Sequence[float] = (0.0, 0.0, 0.0)) -> dict[int, "object"]:
    """Mesh every (allowlisted) label of one block. Returns ``{body_id: Mesh}``, in nm.

    ``seg_zyx`` holds the block **and a halo**: ``halo = (lo, hi)`` voxels of its
    neighbours on each side, per axis (see ``halo.halo_region``), so the array covers
    ``[start - lo, start + block + hi)`` with ``start_vox_zyx`` the block's own origin in
    this scale's voxels. A side with no halo is the volume's edge, where the surface is
    closed. Vertices are physical nm: ``voxel_size_zyx`` and ``origin_nm_zyx`` are the
    scale's (see coords.py). The defaults mesh ``seg_zyx`` as a whole volume.

    **Why the fragments weld without a seam.** Marching cubes works on the cubes between
    voxel centres, and the cube spanning a block face needs the voxel on each side of
    it. With the halo every block computes those cubes from the same voxels, and each
    triangle is kept by exactly one block — the one whose voxel range holds its cube —
    so a body's fragments partition the whole-volume mesh and share their face vertices
    bitwise. Smoothing keeps that: it runs before the triangles outside the block are
    dropped, on a canonical vertex order (sorted by position), and with a halo of
    ``smoothing_iterations + 1`` every kept vertex sees its whole neighbourhood, so both
    blocks move a shared vertex identically. Decimation pins the mesh's open border,
    which is exactly the face. ``assemble_body`` then only merges identical vertices —
    which needs the fragments stored losslessly (``MeshConfig.fragment_format``).
    """
    halo_lo = np.asarray(halo[0], dtype=np.int64)
    halo_hi = np.asarray(halo[1], dtype=np.int64)
    start = np.asarray(start_vox_zyx, dtype=np.int64)
    shape = np.asarray(seg_zyx.shape, dtype=np.int64)
    n_owned = shape - halo_lo - halo_hi
    if (n_owned <= 0).any() or (halo_lo < 0).any() or (halo_hi < 0).any():
        raise ValueError(f"halo {tuple(halo_lo)}/{tuple(halo_hi)} does not fit an array of "
                         f"shape {tuple(shape)}")
    need = cfg.halo_voxels()
    if any(0 < h < need for h in (*halo_lo, *halo_hi)):   # a side at the volume's edge needs none
        raise ValueError(f"{cfg.smoothing_iterations} smoothing passes need a halo of {need} "
                         f"voxels on every side with a neighbour; got {tuple(halo_lo)}/"
                         f"{tuple(halo_hi)}")

    owned = seg_zyx[tuple(slice(int(a), int(a + n)) for a, n in zip(halo_lo, n_owned))]
    present = np.unique(owned)                   # a label only in the halo owns no triangle
    present = present[present != 0]
    if allowlist is not None:
        present = present[np.isin(present, np.array(sorted(allowlist), dtype=present.dtype))]
    if present.size == 0:
        return {}

    from vol2mesh import Mesh

    # A plane of background closes the surface at the volume's edge; the halo closes it
    # nowhere else. arr[0, 0, 0] is global voxel arr_start.
    pad_lo = (halo_lo == 0).astype(np.int64)
    pad_hi = (halo_hi == 0).astype(np.int64)
    arr = np.pad(seg_zyx, tuple(zip(pad_lo, pad_hi))) if (pad_lo | pad_hi).any() else seg_zyx
    arr_start = start - halo_lo - pad_lo
    # Ownership, in vol2mesh's voxel coordinates: voxel i spans [i, i+1], so the cube
    # between the centres of voxels i and i+1 spans [i+0.5, i+1.5]. A triangle belongs to
    # the block whose voxels [start, start+n) hold its cube; at the volume's edge the
    # closing cap has no other owner.
    lo_bound = np.where(halo_lo == 0, -np.inf, start + 0.5)
    hi_bound = np.where(halo_hi == 0, np.inf, start + n_owned + 0.5)

    meshes = Mesh.from_label_volume(arr, np.array([[0, 0, 0], arr.shape]),
                                    labels=present.tolist(), ensure_halo=False, progress=False)
    vs = np.asarray(voxel_size_zyx, dtype=np.float32)
    origin = np.asarray(origin_nm_zyx, dtype=np.float32)
    out = {}
    for label, m in meshes.items():
        if not label or m is None or len(m.faces) == 0:
            continue
        # Global voxel coordinates first (exact half-integers), sorted, then nm: every
        # block derives a shared vertex from the same numbers in the same order.
        m.vertices_zyx = m.vertices_zyx + arr_start.astype(np.float32)
        m.sort_vertices()
        v_vox = m.vertices_zyx.copy()
        m.vertices_zyx = (v_vox * vs + origin).astype(np.float32)
        if cfg.smoothing_iterations:
            m.laplacian_smooth(cfg.smoothing_iterations)   # may drop degenerate faces
        centroid = v_vox[m.faces].mean(axis=1)              # ownership from where it was cut
        keep = np.all((centroid >= lo_bound) & (centroid < hi_bound), axis=1)
        if not keep.any():
            continue
        m = _keep_faces(m, keep)
        if cfg.decimation_fraction and cfg.decimation_fraction < 1.0:
            m.simplify(cfg.decimation_fraction)             # preserve_border: the face stays put
        if len(m.faces):
            out[int(label)] = m
    return out


def _keep_faces(mesh, keep: np.ndarray):
    """A mesh of the faces flagged in ``keep`` and only the vertices they use."""
    from vol2mesh import Mesh

    faces = mesh.faces[keep]
    used = np.unique(faces)
    remap = np.zeros(len(mesh.vertices_zyx), dtype=np.uint32)
    remap[used] = np.arange(len(used), dtype=np.uint32)
    return Mesh(mesh.vertices_zyx[used], remap[faces].astype(np.uint32), box=mesh.box)


def assemble_body(fragment_meshes: Sequence["object"], cfg: MeshConfig):
    """Concatenate + stitch a body's block fragments into one mesh (all components).

    The fragments share their face vertices bitwise (see ``mesh_block``), so merging
    identical vertices is the whole weld; nothing is moved or guessed.
    """
    from vol2mesh import concatenate_meshes

    mesh = concatenate_meshes(list(fragment_meshes), keep_normals=False)
    mesh.stitch_adjacent_faces()                          # merge the shared face vertices
    return mesh


def _face_areas(mesh) -> np.ndarray:
    tri = np.asarray(mesh.vertices_zyx, dtype=np.float64)[mesh.faces]
    if len(tri) == 0:
        return np.zeros(0)
    return 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)


def surface_area_nm2(mesh) -> float:
    """Total triangle area. Vertices are nm (coords.py), so this is nm²."""
    return float(_face_areas(mesh).sum())


def component_labels(mesh) -> np.ndarray:
    """A connected-component label per vertex, over shared **vertex indices**."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components

    n = len(mesh.vertices_zyx)
    faces = mesh.faces
    if n == 0 or len(faces) == 0:
        return np.zeros(n, dtype=np.int64)
    edges = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    graph = sp.coo_matrix((np.ones(len(edges), np.int8), (edges[:, 0], edges[:, 1])),
                          shape=(n, n))
    return connected_components(graph, directed=False, return_labels=True)[1]


def count_components(mesh) -> int:
    """Connected components of the mesh, over shared **vertex indices**.

    Also a QC signal: a spanning body that reports more than one may not have stitched,
    though a body genuinely split by the segmentation reports more than one too.
    """
    if len(mesh.vertices_zyx) == 0 or len(mesh.faces) == 0:
        return 0
    return int(component_labels(mesh).max()) + 1


def signed_volume(vertices_zyx, faces) -> float:
    """The volume the faces enclose, signed by their orientation (divergence theorem).

    Marching cubes orients every triangle the same way relative to the label it bounds,
    so a closed shell around a cavity *inside* the body has the opposite sign to the
    body's outer surface. Only the relative sign is used: vol2mesh's zyx vertex order
    makes the outer surface come out negative.
    """
    tri = np.asarray(vertices_zyx, dtype=np.float64)[faces]
    if len(tri) == 0:
        return 0.0
    return float(np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum() / 6.0)


def clean_mesh(mesh, cfg: MeshConfig, stats: dict | None = None):
    """Drop the enclosed cavities and the dust from an assembled body's mesh.

    Components are taken over shared vertices. The largest by area is the body and is
    always kept. With ``cfg.drop_cavities``, a component whose signed volume has the
    opposite sign to the largest's is a shell facing inward — an unlabelled nucleus or
    organelle inside a soma — and goes. With ``cfg.dust_area_nm2 > 0``, any other
    component with less area than that goes too. Neither can touch a neurite: a neurite
    is part of the largest component, or a separate piece with the outer orientation and
    (at any plausible threshold) far more area than dust.

    ``stats`` receives the accounting: ``n_components``, ``n_cavities``,
    ``cavity_area_nm2``, ``n_dust``, ``dust_area_nm2`` and ``dust`` — one
    ``{"area_nm2", "centroid_nm_zyx"}`` per dropped dust component, so a threshold can
    be checked against synapse positions after the run.
    """
    if stats is None:
        stats = {}
    faces = mesh.faces
    if len(faces) == 0 or not (cfg.drop_cavities or cfg.dust_area_nm2 > 0):
        stats.update(n_components=count_components(mesh), n_cavities=0, cavity_area_nm2=0.0,
                     n_dust=0, dust_area_nm2=0.0, dust=[])
        return mesh
    labels = component_labels(mesh)
    face_label = labels[faces[:, 0]]            # a face's three vertices share a component
    n_comp = int(labels.max()) + 1
    areas = np.bincount(face_label, weights=_face_areas(mesh), minlength=n_comp)
    biggest = int(np.argmax(areas))
    verts = np.asarray(mesh.vertices_zyx, dtype=np.float64)
    ref_sign = np.sign(signed_volume(verts, faces[face_label == biggest]))

    drop = np.zeros(n_comp, dtype=bool)
    is_cavity = np.zeros(n_comp, dtype=bool)
    dust: list[dict] = []
    for c in range(n_comp):
        if c == biggest:
            continue
        if cfg.drop_cavities and ref_sign != 0:
            sv = signed_volume(verts, faces[face_label == c])
            if sv != 0 and np.sign(sv) != ref_sign:
                drop[c] = is_cavity[c] = True
                continue
        if cfg.dust_area_nm2 > 0 and areas[c] < cfg.dust_area_nm2:
            drop[c] = True
            centroid = verts[labels == c].mean(axis=0)
            dust.append({"area_nm2": float(areas[c]),
                         "centroid_nm_zyx": [float(x) for x in centroid]})
    stats.update(n_components=n_comp, n_cavities=int(is_cavity.sum()),
                 cavity_area_nm2=float(areas[is_cavity].sum()),
                 n_dust=len(dust), dust_area_nm2=float(sum(d["area_nm2"] for d in dust)),
                 dust=dust)
    if not drop.any():
        return mesh
    return _keep_faces(mesh, ~drop[face_label])


def cleanup_stats_summary(rows: Sequence[dict]) -> dict:
    """Totals over per-body ``clean_mesh`` stats, for the run summary."""
    rows = list(rows)
    return {"bodies": len(rows),
            "bodies_with_cavities": sum(1 for r in rows if r.get("n_cavities")),
            "cavities_dropped": int(sum(r.get("n_cavities", 0) for r in rows)),
            "cavity_area_nm2": float(sum(r.get("cavity_area_nm2", 0.0) for r in rows)),
            "bodies_with_dust": sum(1 for r in rows if r.get("n_dust")),
            "dust_dropped": int(sum(r.get("n_dust", 0) for r in rows)),
            "dust_area_nm2": float(sum(r.get("dust_area_nm2", 0.0) for r in rows))}


def mesh_metrics(mesh) -> dict:
    """Per-body mesh metrics for the metrics DB (columns match metrics_db._EXTRA)."""
    return {"mesh_area_nm2": surface_area_nm2(mesh),
            "mesh_verts": int(len(mesh.vertices_zyx)),
            "n_mesh_components": count_components(mesh)}
