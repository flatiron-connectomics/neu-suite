"""DVID locations by volume-library name.

Anywhere neu-mark takes a DVID location it also takes the name of a volume in the volume
library (:mod:`neu_recipe.library`): either a DVID labelmap entry
(``location = "dvid://server/uuid/labels"``), or an entry exported from one
(``export_of``). The library is found as ``neu_recipe.library.default_dir`` finds it:
``$NEU_RECIPE_LIBRARY``, else the nearest ``configs/library`` in the working directory or a
parent. Each node's uuid is then written once, in the library.

What a name resolves to depends on what the caller reads: the instance follows FlyEM's
naming from the labelmap's name (``labels``), or an entry's ``dvid_instances`` table where
a dataset differs::

    [volume."fly-a/dvid-main"]
    kind = "segmentation"
    location = "dvid://dvid.example.org/0123:main/labels"
    dvid_instances = { synapses = "synapses_v2" }   # only where the convention fails
"""

from __future__ import annotations

from pathlib import Path

#: What a caller reads, and the instance it is by default (``{labels}`` is the
#: labelmap's instance name). ``node`` is the node itself, ``dvid://server/uuid``.
INSTANCES = {
    "labels": "{labels}",
    "annotations": "{labels}_annotations",
    "synapses": "synapses",
    "counts": "synapses_labelsz",
}
WHAT = (*INSTANCES, "node")


def dvid_url(value: str, what: str, *, library: str | Path | None = None) -> str:
    """``value`` as a DVID URL: unchanged if it is one, else the library volume it names
    resolved to the instance (or node) ``what`` reads."""
    from neu_vol.dvid import is_url

    if what not in WHAT:
        raise ValueError(f"what must be one of {', '.join(WHAT)}; got {what!r}")
    if is_url(value):
        return value
    if "://" in value or value.startswith(("/", ".", "~")):
        raise ValueError(f"{value!r} is not a DVID URL (dvid://server/uuid/instance) or a "
                         f"volume-library name")
    try:
        from neu_recipe import library as lib
    except ImportError:
        raise ValueError(
            f"{value!r} is not a dvid:// URL, and reading it as a volume-library name "
            f"needs neu-recipe installed") from None
    volumes = lib.load(library)
    entry = lib.get(value, volumes)
    node_entry = volumes[entry["export_of"]] if "export_of" in entry else entry
    try:
        node, _uuid = lib.dvid_node(node_entry["location"])
    except lib.LibraryError:
        raise ValueError(
            f"{value!r} is not a DVID volume: its location is {node_entry['location']}, "
            f"and it names no export_of") from None
    if what == "node":
        return node
    labels = node_entry["location"].rsplit("/", 1)[1]
    instance = ((node_entry.get("dvid_instances") or {}).get(what)
                or INSTANCES[what].format(labels=labels))
    return f"{node}/{instance}"
