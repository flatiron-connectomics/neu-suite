"""What a volume was made from, written beside it as ``provenance.json``.

Written for every source. For DVID it records the resolved node: a branch ref like
``93fdbc:main`` names a different node tomorrow.

A sidecar rather than a field in ``info`` or the OME attributes, which viewers and
validators read and may reject. Written through ``location``, so local or object store,
and **after** the data, so a run that died half way leaves no record.

An object store is where data is published, so a record written there is
:func:`publishable`: no server host, no local filesystem path. The whole record goes to
``$NEU_PROGRESS_DIR`` beside the run's manifests, when that is set (neu-recipe sets it).
"""

from __future__ import annotations

import json
import logging
import os
import re
from typing import Any, Mapping

logger = logging.getLogger(__name__)

#: The sidecar's name at the destination root.
FILENAME = "provenance.json"


def source_provenance(spec: Mapping[str, Any]) -> dict[str, Any]:
    """Per-backend source facts, or a generic description of the spec.

    Backends that can say something specific do; everything else is described by its
    spec, which already names the location it read.
    """
    backend = spec.get("backend")
    if backend == "dvid":
        from ..backends.dvid import provenance
        from ..dvid import resolve_node

        # A concrete node by now; `requested_ref` keeps what was typed.
        node = resolve_node(spec)
        node = {**node, "ref": spec.get("requested_ref", node["ref"]),
                "walked": spec.get("ancestors_walked", node["walked"])}
        return provenance(spec, node)
    if backend == "webknossos":
        # The resolved spec identifies the read (never the token); `mapping` is explicit.
        return {"source": backend, **{k: v for k, v in spec.items() if k != "backend"},
                "mapping": spec.get("mapping"),
                "ids": "agglomerates" if spec.get("mapping") else "supervoxels (raw ids)"}
    if backend == "mapped":
        # A view of another volume: record both halves.
        from ..mapped import read_descriptor

        rec = {"source": "mapped", "mapping": spec.get("mapping"),
               "table": spec.get("table"), "descriptor": spec.get("descriptor"),
               "of": source_provenance(spec["source"])}
        try:
            rec["origin"] = read_descriptor(spec["descriptor"]).get("origin")
        except Exception:                                      # noqa: BLE001
            pass
        return rec
    return {"source": backend, **{k: v for k, v in spec.items() if k != "backend"}}


def build_record(*, src_spec: Mapping[str, Any], dst: str, **run: Any) -> dict[str, Any]:
    """The record for one conversion. ``run`` carries whatever the caller thinks matters."""
    import datetime

    return {
        "written": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "tool": "neu-vol",
        "destination": str(dst),
        "source": source_provenance(src_spec),
        "run": {k: v for k, v in run.items() if v is not None},
    }


#: A DVID or http(s) server's host, which :func:`publishable` replaces with ``<host>``.
_HOST = re.compile(r"\b(dvid|https?)://[^/\s\"']+")
#: An absolute filesystem path of two or more components, which it shortens to the last.
#: Not one inside a URL (``s3://b/a/c``): a path there follows ``:``, ``/``, a letter or
#: the ``<host>`` put in place of a server.
_LOCAL_PATH = re.compile(r"(?<![\w:/.~>-])/(?:[^/\s\"']+/)+([^/\s\"']+)")
#: Keys whose string values are kept as they are: a DVID record's bare host goes, and a
#: file's verbatim text and an HDF5 dataset's path inside its file are not locations.
_DROP_KEYS = {"server"}
_VERBATIM_KEYS = {"text", "dataset"}


def publishable(record: Any) -> Any:
    """``record`` as it may be published: every DVID or http(s) server host becomes
    ``<host>`` (a ``server`` field too), and every local filesystem path its last
    component. A DVID source keeps its node uuid and instance, so the record still says
    what was read; the server is the volume library's to know."""
    def clean(value: Any, key: str | None = None) -> Any:
        if isinstance(value, Mapping):
            return {k: clean(v, k) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [clean(v, key) for v in value]
        if not isinstance(value, str) or key in _VERBATIM_KEYS:
            return value
        if key in _DROP_KEYS:
            return "<host>"
        value = _HOST.sub(lambda m: f"{m.group(1)}://<host>", value)
        return _LOCAL_PATH.sub(r"\1", value)
    return clean(record)


def write(dst: str, record: Mapping[str, Any], filename: str = FILENAME) -> None:
    """Write ``record`` as ``<dst>/<filename>``. Never fails the run.

    At an object store it is written :func:`publishable`, and the whole record is kept
    in ``$NEU_PROGRESS_DIR`` (when set) as ``<name>.<digest>.<filename>``. The data is
    already written, so a failure here is logged, not raised.
    """
    from ..location import PROGRESS_DIR_ENV, is_local, remote_record_name, write_json

    remote = not is_local(dst)
    try:
        write_json(dst, publishable(record) if remote else dict(record), filename)
        logger.info("%s written to %s/%s", filename, str(dst).rstrip("/"), filename)
    except Exception as exc:                                  # noqa: BLE001
        logger.warning("could not write %s at %s (%s: %s). The data is fine; only the "
                       "record of where it came from is missing.",
                       filename, dst, type(exc).__name__, exc)
    directory = os.environ.get(PROGRESS_DIR_ENV)
    if remote and directory:
        path = os.path.join(directory, remote_record_name(dst, filename))
        try:
            os.makedirs(directory, exist_ok=True)
            with open(path, "w") as f:
                json.dump(dict(record), f, indent=2, default=str)
            logger.info("the whole record, hosts and paths included, kept at %s", path)
        except OSError as exc:
            logger.warning("could not keep the whole record at %s (%s)", path, exc)
