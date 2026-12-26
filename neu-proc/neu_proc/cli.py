"""The ``neu-proc`` command: operations that need a whole volume rather than an array."""

from __future__ import annotations

import argparse
import logging


def _add_separate(sub) -> None:
    p = sub.add_parser(
        "separate-contacts", help="cut bodies apart where they touch themselves",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description="Write a one-level copy of a segmentation in which the listed bodies no longer\n"
                    "touch themselves, for meshing and skeletonizing in place of the original.\n\n"
                    "Two neurites of one cell that run side by side are one object where a\n"
                    "segmentation leaves no gap at membranes. An affinity volume (high inside a\n"
                    "neurite, low at membranes) shows where they meet. A contact is cut when its\n"
                    "two sides are far apart along the cell; no branch is cut off.\n\n"
                    "Resumes from --work-dir. contacts.csv there lists every contact cut, in nm.")
    p.add_argument("--src", required=True, help="the segmentation")
    p.add_argument("--affinity", required=True,
                   help="affinity volume on the grid of one of the segmentation's levels")
    p.add_argument("--dst", required=True, help="where to write the copy")
    p.add_argument("--allowlist", required=True, metavar="FILE",
                   help="the bodies to separate: one id per line, or a CSV whose first column is ids")
    p.add_argument("--work-dir", required=True, help="a local directory for the state of the run")
    p.add_argument("--level", type=int, default=1,
                   help="the segmentation level to copy, coarser than the affinity (default: 1)")
    p.add_argument("--threshold", type=float, required=True,
                   help="affinity over which a voxel is inside a neurite")
    p.add_argument("--min-path", type=float, required=True, metavar="NM",
                   help="cut a contact whose sides are further apart than this along the cell")
    p.add_argument("--min-gap-path", type=float, metavar="NM",
                   help="keep voxels of the copy apart when they are further apart than this along "
                        "the separated cell (default: --min-path)")
    p.add_argument("--no-resume", action="store_true", help="start over, forgetting --work-dir's state")
    p.add_argument("--allow-body-failures", action="store_true",
                   help="write the copy even if bodies failed, leaving those as they are")
    p.add_argument("--threads", type=int, default=1, help="threads per body (default: 1)")
    p.add_argument("--config", action="append", metavar="NAME_OR_PATH",
                   help="dask config: a blockrun template or your own YAML; repeatable, merged "
                        "left to right (default: dask-local)")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--serial", action="store_true", help="run in this process, without dask")
    p.add_argument("--dry-run", action="store_true", help="check the volumes and stop")
    p.add_argument("--store-logs", action="store_true", help="keep TensorStore's credential logging")
    p.set_defaults(func=_separate)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="neu-proc", description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    _add_separate(sub)
    p = sub.add_parser("progress", help="how far a separate-contacts run has got",
                       description="Bodies and blocks done, from a separate-contacts work directory.")
    p.add_argument("work_dir")
    p.set_defaults(func=_progress)
    return parser


def _read_ids(path: str) -> list[int]:
    with open(path) as f:
        first = [line.split(",")[0].strip() for line in f]
    ids = [int(v) for v in first if v.isdigit()]
    if not ids:
        raise SystemExit(f"no body ids in {path}")
    return ids


def _separate(args) -> int:
    from . import separate

    settings = separate.Settings(
        threshold=args.threshold, min_path_nm=args.min_path,
        min_gap_path_nm=args.min_path if args.min_gap_path is None else args.min_gap_path)
    try:
        p = separate.plan(args.src, args.affinity, args.dst, work_dir=args.work_dir,
                          bodies=_read_ids(args.allowlist), settings=settings, level=args.level)
    except ValueError as e:
        raise SystemExit(str(e)) from None
    logging.info("%d bodies; reading levels %d and %d of %s, writing %s voxels to %s",
                 len(p.bodies), p.fine, p.level, p.src, p.shape, p.dst)
    if args.dry_run:
        return 0
    options = dict(resume=not args.no_resume, allow_failures=args.allow_body_failures,
                   threads=args.threads)
    try:
        if args.serial:
            summary = separate.run(p, **options)
        else:
            from blockrun import start_dask

            with start_dask(args.workers, args.config or ["dask-local"], label="neu-proc",
                            effective_config_path=str(p.work_dir)) as client:
                summary = separate.run(p, client=client, **options)
    except (separate.WorkDirMismatch, FileExistsError) as e:
        raise SystemExit(str(e)) from None
    return 0 if summary["written"] else 1


def _progress(args) -> int:
    from blockrun import progress_line

    from .separate import progress

    done = progress(args.work_dir)
    print(progress_line("scan", "block", done["blocks_scanned"], done["blocks"]))
    print(progress_line("separate", "body", done["bodies_done"],
                        done["bodies"] - done["bodies_absent"]))
    for state in ("failed", "absent"):
        if done[f"bodies_{state}"]:
            print(f"{'':17} {done[f'bodies_{state}']} {state}")
    print(progress_line("write", "block", done["blocks_written"], done["blocks_to_write"]))
    return 0


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = build_parser().parse_args(argv)
    from neu_vol.logs import quiet_store_logs

    with quiet_store_logs(not getattr(args, "store_logs", False)):
        return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
