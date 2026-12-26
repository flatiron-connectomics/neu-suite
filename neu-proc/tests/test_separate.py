"""``separate-contacts`` end to end, on a small volume with an affinity volume beside it."""

import csv

import numpy as np
import pytest
from test_self_contacts import INSIDE, far_apart, hairpin

pytest.importorskip("neu_vol")

from neu_proc import cli, separate  # noqa: E402

BODY, OTHER = 7, 9
SETTINGS = separate.Settings(threshold=180, min_path_nm=480, min_gap_path_nm=160)


def _volume(path, data, voxel, level=0, **kw):
    from neu_vol import create_volume, scale_spec
    from neu_vol.backends.base import open_backend

    if level == 0:
        create_volume(str(path), shape=data.shape, voxel_size=voxel, dtype=str(data.dtype),
                      format="precomputed", chunk=(16, 16, 16), **kw)
    open_backend(scale_spec(str(path), level)).write_region(
        tuple(slice(0, n) for n in data.shape), data)


def _read(path, level=0):
    from neu_vol import scale_spec
    from neu_vol.backends.base import open_backend

    b = open_backend(scale_spec(str(path), level))
    return np.asarray(b.read_region(tuple(slice(0, n) for n in b.shape[-3:]))).reshape(b.shape[-3:])


@pytest.fixture
def volumes(tmp_path, monkeypatch):
    """BODY is a hairpin pressed together at 8 nm; OTHER is solid, beside it. Both span
    several scan and write blocks."""
    monkeypatch.setattr(separate, "TASK", 16)
    shape, corner = (32, 48, 112), (4, 6, 8)
    part = hairpin()[0]
    box = tuple(slice(c, c + n) for c, n in zip(corner, part.shape))
    affinity = np.zeros(shape, np.uint8)
    affinity[box] = part
    labels = np.zeros(shape, np.uint64)
    labels[box] = np.where(part, BODY, 0)
    labels[4:20, 30:44, 8:104], affinity[4:20, 30:44, 8:104] = OTHER, INSIDE
    _volume(tmp_path / "seg", labels, (8, 8, 8), kind="segmentation", levels=2,
            factors=[(2, 2, 2)])
    _volume(tmp_path / "seg", labels[::2, ::2, ::2], None, level=1)
    _volume(tmp_path / "aff", affinity, (8, 8, 8), kind="image", levels=1)
    return tmp_path


def _plan(at, bodies=(BODY, OTHER), dst="out", settings=SETTINGS):
    return separate.plan(str(at / "seg"), str(at / "aff"), str(at / dst), work_dir=at / "work",
                         bodies=bodies, settings=settings, cell=16)


def _is_separated(at, dst="out"):
    out = _read(at / dst)
    coarse = np.argwhere(out == BODY)
    return far_apart(coarse, np.ones(len(coarse), bool), [(4, 4, 50), (4, 9, 50)]) > 50


def test_only_voxels_between_the_arms_change(volumes):
    from neu_vol import read_scales

    assert separate.run(_plan(volumes))["written"]
    before, after = _read(volumes / "seg", 1), _read(volumes / "out")
    changed = before != after
    assert changed.any() and (before[changed] == BODY).all() and not after[changed].any()
    assert _is_separated(volumes)
    level, = read_scales(str(volumes / "out"))
    assert tuple(level.voxel_size) == (16, 16, 16) and tuple(level.origin_nm) == (0, 0, 0)

    rows = list(csv.DictReader(open(volumes / "work" / "contacts.csv")))
    assert [int(r["body"]) for r in rows] == [BODY]
    assert abs(float(rows[0]["y"]) - (6 + 8) * 8) <= 8 and float(rows[0]["path_nm"]) > 480


def test_a_body_not_listed_is_left_alone(volumes):
    separate.run(_plan(volumes, bodies=[OTHER]))
    np.testing.assert_array_equal(_read(volumes / "seg", 1), _read(volumes / "out"))


def test_a_finished_run_does_nothing_again(volumes, monkeypatch):
    first = separate.run(_plan(volumes))
    for worker in ("_scan", "_separate", "_write"):
        monkeypatch.setattr(separate, worker, lambda *a, **k: pytest.fail("ran again"))
    again = separate.run(_plan(volumes))
    assert {**first, "minutes": 0} == {**again, "minutes": 0}


def test_dask_gives_the_same_volume(volumes):
    from dask.distributed import Client

    separate.run(_plan(volumes))
    with Client(processes=False, n_workers=1, threads_per_worker=3, dashboard_address=None) as c:
        separate.run(separate.plan(str(volumes / "seg"), str(volumes / "aff"), str(volumes / "dask"),
                                   work_dir=volumes / "work2", bodies=[BODY, OTHER],
                                   settings=SETTINGS, cell=16), client=c)
    np.testing.assert_array_equal(_read(volumes / "out"), _read(volumes / "dask"))


def test_a_failed_body_holds_back_the_volume_and_is_retried(volumes, monkeypatch):
    real = separate._separate_body

    def broken(body, *a):
        if body == BODY:
            raise RuntimeError("no luck")
        return real(body, *a)

    monkeypatch.setattr(separate, "_separate_body", broken)
    summary = separate.run(_plan(volumes))
    assert summary["failed"] == 1 and not summary["written"] and not (volumes / "out").exists()
    # Written without it, then corrected once it succeeds.
    assert separate.run(_plan(volumes), allow_failures=True)["written"]
    assert not _is_separated(volumes)
    monkeypatch.setattr(separate, "_separate_body", real)
    assert separate.run(_plan(volumes))["failed"] == 0
    assert _is_separated(volumes)


def test_a_work_dir_is_not_reused_for_another_run(volumes):
    from dataclasses import replace

    separate.run(_plan(volumes, bodies=[OTHER]))
    with pytest.raises(separate.WorkDirMismatch, match="settings"):
        separate.run(_plan(volumes, bodies=[OTHER], settings=replace(SETTINGS, threshold=100)))
    with pytest.raises(separate.WorkDirMismatch, match="without 1 of these"):
        separate.run(_plan(volumes))


def test_a_cleared_destination_is_not_taken_as_done(volumes):
    import shutil

    separate.run(_plan(volumes))
    shutil.rmtree(volumes / "out")
    with pytest.raises(separate.WorkDirMismatch, match="no volume there"):
        separate.run(_plan(volumes))


def test_volumes_that_do_not_line_up_are_refused(volumes):
    _volume(volumes / "far", np.ones((8, 8, 8), np.uint8), (8, 8, 8), kind="image", levels=1,
            offset=(80, 0, 0))
    args = dict(work_dir=volumes / "work", bodies=[BODY], settings=SETTINGS)
    seg, out = str(volumes / "seg"), str(volumes / "out")
    with pytest.raises(ValueError, match="share a grid"):
        separate.plan(seg, str(volumes / "far"), out, **args)
    with pytest.raises(ValueError, match="coarser than the affinity"):
        separate.plan(seg, str(volumes / "aff"), out, level=0, **args)
    with pytest.raises(ValueError, match="dst is the source"):
        separate.plan(seg, str(volumes / "aff"), seg, **args)


def test_the_command(volumes, capsys):
    (volumes / "bodies.csv").write_text(f"body_id,type\n{BODY},T5a\n{OTHER},T5b\n")
    args = ["separate-contacts", "--serial", "--threshold", "180", "--min-path", "480",
            "--min-gap-path", "160", "--allowlist", str(volumes / "bodies.csv")]
    for name, where in (("src", "seg"), ("affinity", "aff"), ("dst", "out"), ("work-dir", "work")):
        args += [f"--{name}", str(volumes / where)]
    assert cli.main([*args, "--dry-run"]) == 0 and not (volumes / "out").exists()
    assert cli.main(args) == 0
    assert _is_separated(volumes)
    assert cli.main(["progress", str(volumes / "work")]) == 0
    rows = [line.split() for line in capsys.readouterr().out.splitlines() if "%" in line]
    assert [row[0] for row in rows] == ["scan", "separate", "write"]
    assert all(row[-1] == "100.0%" for row in rows)


def test_progress_partway_and_with_a_body_that_is_not_in_the_volume(volumes, capsys):
    p = _plan(volumes, bodies=(BODY, OTHER, 999_999))
    work = separate.Work(p)
    work.close()
    done = separate.progress(volumes / "work")
    assert done["blocks_scanned"] == 0 < done["blocks"]
    assert done["bodies"] == 3 and done["blocks_to_write"] is None
    separate.run(p)
    done = separate.progress(volumes / "work")
    assert done["blocks_scanned"] == done["blocks"]
    assert (done["bodies_done"], done["bodies_absent"]) == (2, 1)
    assert done["blocks_written"] == done["blocks_to_write"] > 0
