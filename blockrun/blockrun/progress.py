"""Text progress for the suite's ``progress`` commands: a snapshot, printed once and safe in a
log or a pipe, rather than a live bar."""

from __future__ import annotations


def progress_bar(done: int, total: int | None, width: int = 24) -> str:
    """``[######..................]  25.0%``, or nothing if the total is not known.

    Rounded down, so only a finished count reads 100%.
    """
    if not total:
        return ""
    done = min(done, total)
    filled = width * done // total
    return f"[{'#' * filled}{'.' * (width - filled)}] {1000 * done // total / 10:5.1f}%"


def progress_line(label: str, unit: str, done: int, total: int | None) -> str:
    """One aligned row: label, unit, ``done/total`` and its bar."""
    shown = total if total else "?"
    return f"{label:11s} {unit:5s} {done:>7}/{shown:>7}  {progress_bar(done, total)}".rstrip()
