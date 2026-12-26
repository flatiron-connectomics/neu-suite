"""Write a copy of a segmentation in which the listed bodies no longer touch themselves.

:mod:`neu_proc.ops.self_contacts` over a whole volume, for a mesher and skeletonizer to read
in place of the original. The copy has one level, the coarser of the two grids the method
uses. A few voxels between separated parts become background and nothing else changes, so
synapses and body ids are still those of the original.

Three passes, each resumable from the work directory:

1. **scan**: list the cells of the grid each body is in.
2. **bodies**: per body, read its voxels and their affinity, and find the voxels to drop.
   Bodies are independent, so one that fails is recorded and retried by the next run.
3. **write**: copy the volume block by block without the dropped voxels. Bodies share
   blocks, so this waits for the second pass.
"""

from __future__ import annotations

import csv
import functools
import itertools
import json
import logging
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np

log = logging.getLogger(__name__)

#: Voxels per axis of the output grid in a cell of the scan, and in a scan or write task.
CELL = 128
TASK = 512


@dataclass(frozen=True, kw_only=True)
class Settings:
    """How contacts are found. ``threshold`` is in the affinity volume's own units; the
    others are described in :mod:`neu_proc.ops.self_contacts`."""

    threshold: float
    min_path_nm: float
    min_gap_path_nm: float
    min_core: int = 50
    min_branch: int = 30


@dataclass(frozen=True)
class Plan:
    """A checked run. ``fine`` and ``level`` are the source's levels that are read, the
    first on the affinity's grid and the second ``factor`` times coarser, written out.
    ``limit`` is the part of the finer grid that both volumes cover."""

    src: str
    affinity: str
    dst: str
    work_dir: Path
    bodies: frozenset[int]
    settings: Settings
    fine: int
    level: int
    factor: int
    voxel_nm: float
    shape: tuple[int, int, int]
    limit: tuple[int, int, int]
    origin_nm: tuple[float, float, float]
    cell: int = CELL


class WorkDirMismatch(RuntimeError):
    """The work directory holds results this run cannot reuse."""


def plan(src: str, affinity: str, dst: str, *, work_dir: str | Path, bodies: Iterable[int],
         settings: Settings, level: int = 1, cell: int = CELL) -> Plan:
    """Check that the two volumes line up and work out the levels to read. Writes nothing."""
    from neu_vol import read_scales

    if src.rstrip("/") == dst.rstrip("/"):
        raise ValueError("dst is the source; this writes a separate volume")
    scales = {s.index: s for s in read_scales(src)}
    if level not in scales:
        raise ValueError(f"{src} has no level {level}; it has {sorted(scales)}")
    out, aff = scales[level], read_scales(affinity)[0]
    fine = next((s for s in scales.values() if np.allclose(s.voxel_size, aff.voxel_size)), None)
    if fine is None:
        raise ValueError(f"no level of {src} has the affinity's voxel size {aff.voxel_size} nm")
    if not np.allclose(fine.origin_nm, aff.origin_nm):
        raise ValueError(f"the affinity starts at {aff.origin_nm} nm and the segmentation at "
                         f"{fine.origin_nm} nm; they must share a grid")
    factor = out.factor_from(fine)
    if len(set(np.round(aff.voxel_size, 6))) > 1 or len(set(np.round(factor, 6))) > 1:
        raise ValueError(f"voxels must be isotropic, since paths are counted in steps: "
                         f"{aff.voxel_size} and {out.voxel_size} nm")
    if factor[0] < 2 or abs(factor[0] - round(factor[0])) > 1e-6:
        raise ValueError(f"level {level} must be a whole number of times coarser than the "
                         f"affinity, not {factor[0]:g}")
    bodies = frozenset(int(b) for b in bodies)
    if not bodies:
        raise ValueError("no bodies given")
    return Plan(src=src, affinity=affinity, dst=dst, work_dir=Path(work_dir), bodies=bodies,
                settings=settings, fine=fine.index, level=level, factor=round(factor[0]),
                voxel_nm=float(aff.voxel_size[0]), shape=tuple(out.shape),
                limit=tuple(min(a, b) for a, b in zip(fine.shape, aff.shape)),
                origin_nm=tuple(out.origin_nm), cell=cell)


def run(p: Plan, *, client: Any = None, resume: bool = True, allow_failures: bool = False,
        threads: int = 1) -> dict:
    """Run the three passes, on ``client`` or in this process, and return a summary.

    With failed bodies the volume is not written, unless ``allow_failures`` leaves those
    bodies as they are. ``threads`` is per body.
    """
    from blockrun import block_map

    work = Work(p, resume=resume)
    try:
        t = time.monotonic()
        tasks = work.scan_tasks()
        log.info("scan: %d blocks to read", len(tasks))
        block_map(tasks, functools.partial(_scan, p=p), client=client, on_result=work.add_cells)

        tasks = work.body_tasks()
        log.info("bodies: %d of %d to do", len(tasks), len(p.bodies))
        block_map(tasks, functools.partial(_separate, p=p, threads=threads), client=client,
                  npartitions=len(tasks) or None, on_result=work.add_bodies)
        work.write_tables()

        summary = work.summary()
        if summary["failed"] and not allow_failures:
            log.error("%d bodies failed, so %s was not written; run again to retry them. First: %s",
                      summary["failed"], p.dst, work.first_error())
            return {**summary, "written": False}
        _create(p, work)
        tasks = work.write_tasks()
        log.info("write: %d blocks to %s", len(tasks), p.dst)
        block_map(tasks, functools.partial(_write, p=p), client=client, on_result=work.add_written)
        summary = {**summary, "written": True, "minutes": round((time.monotonic() - t) / 60, 1)}
        log.info("%s", summary)
        return summary
    finally:
        work.close()


# --------------------------------------------------------------------------- #
# the state of a run
# --------------------------------------------------------------------------- #
class Work:
    """The work directory's ``contacts.db``, written only by the driver."""

    def __init__(self, p: Plan, *, resume: bool = True):
        self.p = p
        p.work_dir.mkdir(parents=True, exist_ok=True)
        path = p.work_dir / "contacts.db"
        if not resume:
            path.unlink(missing_ok=True)
        self.con = sqlite3.connect(path)
        self.con.executescript("""
            CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
            CREATE TABLE IF NOT EXISTS scanned (block TEXT PRIMARY KEY);
            CREATE TABLE IF NOT EXISTS cells (body INTEGER, z INTEGER, y INTEGER, x INTEGER,
                                              PRIMARY KEY (body, z, y, x)) WITHOUT ROWID;
            CREATE TABLE IF NOT EXISTS bodies (body INTEGER PRIMARY KEY, voxels INTEGER,
                contacts INTEGER, dropped BLOB, branches_lost INTEGER, touches_left INTEGER,
                seconds REAL, error TEXT);
            CREATE TABLE IF NOT EXISTS contacts (body INTEGER, z REAL, y REAL, x REAL,
                faces INTEGER, affinity REAL, path_nm REAL);
            CREATE TABLE IF NOT EXISTS written (block TEXT PRIMARY KEY, dropped INTEGER);
        """)
        self._check()

    def _check(self) -> None:
        p = self.p
        run = {"src": p.src, "affinity": p.affinity, "dst": p.dst, "level": p.level,
               "cell": p.cell, "shape": list(p.shape), "settings": asdict(p.settings)}
        before = dict(self.con.execute("SELECT key, value FROM meta"))
        if before:
            changed = [k for k, v in run.items() if json.loads(before["run"]).get(k) != v]
            if changed:
                raise WorkDirMismatch(f"{p.work_dir} was used with a different "
                                      f"{', '.join(changed)}; use a new one, or start over "
                                      f"without resuming")
            added = p.bodies - set(json.loads(before["bodies"]))
            if added:
                raise WorkDirMismatch(f"{p.work_dir} was scanned without {len(added)} of these "
                                      f"bodies (e.g. {min(added)}); use a new one, or start "
                                      f"over without resuming")
            return
        with self.con:
            self.con.executemany("INSERT INTO meta VALUES (?, ?)", [
                ("run", json.dumps(run)), ("bodies", json.dumps(sorted(p.bodies)))])

    def close(self) -> None:
        self.con.close()

    def _column(self, query: str) -> list:
        return [row[0] for row in self.con.execute(query)]

    # scan
    def scan_tasks(self) -> list:
        from blockrun import iter_blocks

        done = set(self._column("SELECT block FROM scanned"))
        return [b for b in iter_blocks(self.p.shape, (_scan_unit(self.p.cell),) * 3)
                if _key(b.index) not in done]

    def add_cells(self, results) -> None:
        with self.con:
            for key, found in results:
                self.con.executemany("INSERT OR IGNORE INTO cells VALUES (?, ?, ?, ?)", found)
                self.con.execute("INSERT OR REPLACE INTO scanned VALUES (?)", (key,))

    # bodies
    def body_tasks(self) -> list:
        """``(body, cells)`` per body not done, the ones in most cells first."""
        done = set(self._column("SELECT body FROM bodies WHERE error IS NULL"))
        cells: dict[int, list] = {}
        for body, *cell in self.con.execute("SELECT body, z, y, x FROM cells"):
            if body in self.p.bodies and body not in done:
                cells.setdefault(body, []).append(cell)
        return sorted(((b, np.array(c)) for b, c in cells.items()), key=lambda t: -len(t[1]))

    def add_bodies(self, results) -> None:
        with self.con:
            for r in results:
                body = r["body"]
                self.con.execute("DELETE FROM contacts WHERE body = ?", (body,))
                self.con.execute(
                    "INSERT OR REPLACE INTO bodies VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (body, r.get("voxels"), len(r.get("contacts", ())), r.get("dropped"),
                     r.get("branches_lost"), r.get("touches_left"), r["seconds"], r.get("error")))
                self.con.executemany("INSERT INTO contacts VALUES (?, ?, ?, ?, ?, ?, ?)",
                                     [(body, *c) for c in r.get("contacts", ())])
                if r.get("error"):
                    log.warning("body %d: %s", body, r["error"])

    def first_error(self) -> str | None:
        return next(iter(self._column("SELECT error FROM bodies WHERE error IS NOT NULL")), None)

    def summary(self) -> dict:
        one = lambda q: self.con.execute(q).fetchone()[0] or 0  # noqa: E731
        ok = "FROM bodies WHERE error IS NULL"
        found = set(self._column("SELECT DISTINCT body FROM cells")) & self.p.bodies
        if len(found) < len(self.p.bodies):
            log.warning("%d of the bodies are not in the volume", len(self.p.bodies) - len(found))
        return {"bodies": one(f"SELECT COUNT(*) {ok}"),
                "with_contacts": one(f"SELECT COUNT(*) {ok} AND contacts > 0"),
                "contacts": one(f"SELECT SUM(contacts) {ok}"),
                "voxels_dropped": one(f"SELECT SUM(LENGTH(dropped)) {ok}") // 12,
                "branches_lost": one(f"SELECT SUM(branches_lost) {ok}"),
                "touches_left": one(f"SELECT SUM(touches_left) {ok}"),
                "failed": one("SELECT COUNT(*) FROM bodies WHERE error IS NOT NULL"),
                "absent": len(self.p.bodies) - len(found)}

    def write_tables(self) -> None:
        """``contacts.csv`` (positions in nm, zyx) and ``bodies.csv``."""
        for name, columns in (("contacts", "*"), (
                "bodies", "body, voxels, contacts, LENGTH(dropped) / 12 AS voxels_dropped, "
                          "branches_lost, touches_left, seconds, error")):
            rows = self.con.execute(f"SELECT {columns} FROM {name} ORDER BY body")
            with open(self.p.work_dir / f"{name}.csv", "w", newline="") as f:
                out = csv.writer(f)
                out.writerow([c[0] for c in rows.description])
                out.writerows(rows)

    # write
    def write_tasks(self) -> list:
        """``(block, voxels to drop)`` per block not written with those drops."""
        from blockrun import iter_blocks
        from neu_vol import scale_spec
        from neu_vol.backends.base import open_backend

        chunk = open_backend(scale_spec(self.p.dst, 0)).chunks[-3:]
        unit = np.array([int(c) * max(1, TASK // int(c)) for c in chunk])
        drops: dict[tuple, list] = {}
        for blob in self._column("SELECT dropped FROM bodies WHERE error IS NULL"):
            at = np.frombuffer(blob, "<i4").reshape(-1, 3)
            index, which = np.unique(at // unit, axis=0, return_inverse=True)
            for k, i in enumerate(index):
                drops.setdefault(tuple(i.tolist()), []).append(at[which.ravel() == k])
        done = dict(self.con.execute("SELECT block, dropped FROM written"))
        tasks, blocks = [], 0
        for b in iter_blocks(self.p.shape, tuple(unit.tolist())):
            at = np.concatenate(drops.get(tuple(b.index), [np.zeros((0, 3), "<i4")]))
            blocks += 1
            if done.get(_key(b.index)) != len(at):
                tasks.append((b, at))
        with self.con:
            self.con.execute("INSERT OR REPLACE INTO meta VALUES ('write_blocks', ?)", (blocks,))
        return tasks

    def has_written(self) -> bool:
        return bool(self._column("SELECT COUNT(*) FROM written")[0])

    def add_written(self, results) -> None:
        with self.con:
            self.con.executemany("INSERT OR REPLACE INTO written VALUES (?, ?)", results)


def _scan_unit(cell: int) -> int:
    """Edge of a scan block: about ``TASK`` voxels, in whole cells."""
    return cell * max(1, TASK // cell)


def _key(index) -> str:
    return "_".join(str(int(i)) for i in index)


# --------------------------------------------------------------------------- #
# the workers
# --------------------------------------------------------------------------- #
def _read(volume: str, level: int, region) -> np.ndarray:
    from neu_vol import scale_spec
    from neu_vol.backends.base import open_backend

    region = tuple(slice(int(s.start), int(s.stop)) for s in region)
    data = open_backend(scale_spec(volume, level)).read_region(region)
    return data.reshape([s.stop - s.start for s in region])      # drops a channel axis of one


def _scan(block, *, p: Plan) -> tuple[str, list]:
    """``(block key, [(body, z, y, x)])``: the cells of the block each listed body is in."""
    data = _read(p.src, p.level, block.region)
    found = []
    for corner in itertools.product(*[range(0, n, p.cell) for n in data.shape]):
        part = data[tuple(slice(c, c + p.cell) for c in corner)]
        cell = [(s.start + c) // p.cell for s, c in zip(block.region, corner)]
        found += [(b, *cell) for b in np.unique(part).tolist() if b in p.bodies]
    return _key(block.index), found


def _separate(task, *, p: Plan, threads: int) -> dict:
    """One body's contacts and the voxels to drop, or its error."""
    body, cells = task
    start = time.monotonic()
    try:
        result = _separate_body(body, cells, p, threads)
    except (MemoryError, ImportError):
        raise                                    # every other body would fail the same way
    except Exception as e:
        result = {"error": f"{type(e).__name__}: {e}"}
    return {"body": body, "seconds": round(time.monotonic() - start, 1), **result}


def _separate_body(body: int, cells: np.ndarray, p: Plan, threads: int) -> dict:
    from .ops.self_contacts import find_contacts, keep_apart

    s, factor = p.settings, p.factor

    def one(cell):
        lo = cell * p.cell
        box = [slice(a, min(a + p.cell, n)) for a, n in zip(lo, p.shape)]
        coarse = np.argwhere(_read(p.src, p.level, box) == body) + lo
        lo = lo * factor
        box = [slice(a, min(a + p.cell * factor, n)) for a, n in zip(lo, p.limit)]
        if any(b.stop <= b.start for b in box):
            return coarse, np.zeros((0, 3), int), None
        inside = _read(p.src, p.fine, box) == body
        return coarse, np.argwhere(inside) + lo, _read(p.affinity, 0, box)[inside]

    with ThreadPoolExecutor(4) as pool:
        coarse, at, affinity = zip(*pool.map(one, cells))
    coarse, at = np.concatenate(coarse), np.concatenate(at)
    affinity = np.concatenate([a for a in affinity if a is not None])
    coarse = coarse[np.lexsort(coarse.T[::-1])]
    order = np.lexsort(at.T[::-1])
    at, affinity = at[order].astype(np.int32), affinity[order]

    found = find_contacts(at, affinity, threshold=s.threshold, min_path=s.min_path_nm / p.voxel_nm,
                          min_core=s.min_core, threads=threads)
    # Also without a cut: parts with a gap between them may touch on the coarser grid.
    kept = keep_apart(at, found.remaining, coarse, factor=factor, min_branch=s.min_branch,
                      min_path=s.min_gap_path_nm / (p.voxel_nm * factor), threads=threads)
    result = {"voxels": len(coarse), "dropped": coarse[~kept.keep].astype("<i4").tobytes(),
              "branches_lost": kept.branches_lost, "touches_left": kept.touches_left}
    # A fine voxel's center, from the corner the two grids share.
    place = (found.table["position"] + .5) * p.voxel_nm + np.array(p.origin_nm)
    result["contacts"] = [
        (*where, n, a, steps * p.voxel_nm) for where, n, a, steps in
        zip(place.tolist(), found.table["faces"].tolist(), found.table["affinity"].tolist(),
            found.table["path"].tolist())]
    return result


def _create(p: Plan, work: Work) -> None:
    from neu_vol import create_volume, read_scales
    from neu_vol.location import exists

    there = exists(p.dst, "info") or exists(p.dst, "zarr.json")
    if work.has_written():
        if not there:
            raise WorkDirMismatch(f"{p.work_dir} records blocks written to {p.dst}, but there is "
                                  f"no volume there; start over without resuming")
        return
    if there:
        raise FileExistsError(f"{p.dst} already holds a volume; choose another destination, or "
                              f"delete it first")
    create_volume(p.dst, like=p.src, shape=p.shape, levels=1, offset=p.origin_nm,
                  voxel_size=read_scales(p.src)[p.level].voxel_size, kind="segmentation")


def _write(task, *, p: Plan) -> tuple[str, int]:
    from neu_vol import scale_spec
    from neu_vol.backends.base import open_backend

    block, drop = task
    data = _read(p.src, p.level, block.region)
    if data.any():
        data = np.array(data)
        data[tuple((drop - [s.start for s in block.region]).T)] = 0
        open_backend(scale_spec(p.dst, 0)).write_region(block.region, data)
    return _key(block.index), len(drop)


def progress(work_dir: str | Path) -> dict:
    """How far a run has got, from its work directory. A total not known yet is ``None``."""
    path = Path(work_dir) / "contacts.db"
    if not path.exists():
        raise FileNotFoundError(f"no contacts.db in {work_dir}")
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        meta = dict(con.execute("SELECT key, value FROM meta"))
        run = json.loads(meta["run"])
        count = lambda q: con.execute(f"SELECT COUNT(*) FROM {q}").fetchone()[0]  # noqa: E731
        unit = _scan_unit(run["cell"])
        done = {"blocks": int(np.prod([-(-n // unit) for n in run["shape"]])),
                "blocks_scanned": count("scanned"),
                "bodies": len(json.loads(meta["bodies"])), "bodies_absent": 0,
                "bodies_done": count("bodies WHERE error IS NULL"),
                "bodies_failed": count("bodies WHERE error IS NOT NULL"),
                "blocks_to_write": int(meta["write_blocks"]) if "write_blocks" in meta else None,
                "blocks_written": count("written")}
        if done["blocks_scanned"] >= done["blocks"]:
            done["bodies_absent"] = done["bodies"] - count("(SELECT DISTINCT body FROM cells)")
        return done
    finally:
        con.close()
