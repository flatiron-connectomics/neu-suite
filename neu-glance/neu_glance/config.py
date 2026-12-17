"""Site defaults for ``neu-glance gen --config``: display choices kept out of the package.

Pure: parses TOML into checked settings and applies them to layer dicts. Nothing is read
unless ``--config`` names a file, so a state is reproducible from its command line. A flag
on the command line wins over the file.

::

    [volume]
    bounds = false              # draw each volume's bounding box

    [annotations.shader_controls]
    line_color = "#ffff00"      # any #uicontrol of the layer's shader

    [view]                      # as neuroglancer writes them: copy from a saved state
    position = [6476.7, 4508.8, 5568.2]          # x, y, z, in the state's voxels
    projection_orientation = [-0.1, 0.715, 0.682, 0.116]   # the 3D view's quaternion
    projection_scale = 15812.5  # 3D zoom
    cross_section_scale = 15.8  # 2D zoom
    layout = "4panel"
    select = "seg"              # the layer the side panel opens on
    axis_lines = false          # showAxisLines (gen --hide-axis-lines)
    order = ["em", "seg", "mito"]   # these layers first, in this order; the rest follow

    [layer.head]                # by layer name
    name = "Head"               # the name the viewer shows (gen --rename)
    silhouette = 5              # meshSilhouetteRendering, 0-10
    opacity_2d = 0              # selectedAlpha
    opacity_3d = 1              # objectAlpha
    color = "white"             # segmentDefaultColor: every segment without its own colour
    pick = false                # clicks go through it, to what is inside
    hover_highlight = false     # no highlight of the segment under the mouse
    skeletons = false           # the source's skeletons subsource (its Source-tab box)
    tab = "segments"            # the side panel's tab for this layer
    hide = true                 # added switched off (gen --show overrides it)
    archive = true              # archived: in the layer list's archive, not the layer bar
                                # (gen --show or --unarchive overrides it)
    all_segments = true         # every id its segment_properties lists
    color_by = ["col", "group"] # segmentColors by property, first one present (--color-by)
    link = "seg"                # share the selection with layer "seg" (linkedSegmentationGroup)
    link_colors = false         # ... but keep this layer's own colours (default: shared too)

    [layer."mito-prob.zarr"]    # an image layer
    shader = "probability"      # a built-in image shader (`neu-glance shaders`); without
                                # one, neuroglancer's default grayscale
    color = "#ffc04d"           # the shader's colour control

A layer is named by the last component of its path. ``name`` renames it after everything
else is applied, so the other sections, ``[view] select`` and the flags keep using the path's
name. A ``[layer.NAME]`` the state has no layer for is reported, not refused: one site file
serves many states. An unknown key is refused, since neuroglancer ignores what it does not know.

``link`` makes two segmentation layers show the same segments: select a body in one and it
is shown in the other. A volume whose labels are another's ids — organelles labelled with
the neuron containing them — linked to that volume shows the selected neurons' organelles.
It names the other layer by its path's name too, and follows a rename; a link to a layer
the state lacks is reported and dropped.

``[view] order`` names layers by their path's name as well; one the state lacks is reported
and skipped. Layers carrying ``segmentColors`` still go last (``state.colored_last``).
"""

from __future__ import annotations

import re
from typing import Any, Mapping, Sequence

#: ``[layer.NAME]`` display keys and the state key each sets, with its range.
LAYER_DISPLAY = {
    "silhouette": ("meshSilhouetteRendering", 0.0, 10.0),
    "opacity_2d": ("selectedAlpha", 0.0, 1.0),
    "opacity_3d": ("objectAlpha", 0.0, 1.0),
}
#: ``[layer.NAME]`` colour keys and the state key each sets, as ``#rrggbb``.
LAYER_COLORS = {"color": "segmentDefaultColor"}
#: ``[layer.NAME]`` true/false keys written to the layer as they are.
LAYER_SWITCHES = {"pick": "pick", "hover_highlight": "hoverHighlight"}
#: ``[layer.NAME]`` true/false keys switching one of the source's subsources.
LAYER_SUBSOURCES = ("skeletons",)
#: Side-panel tabs a ``[layer.NAME] tab`` may name (neuroglancer's own ids).
LAYER_TABS = ("source", "rendering", "annotations", "segments")
LAYER_FLAGS = ("hide", "all_segments", "archive")
#: Keys the caller applies, as they need a store read or merge with flags.
CALLER_KEYS = (*LAYER_FLAGS, "color_by", "name")
#: ``[layer.NAME]`` keys linking it to another segmentation layer, and their state keys.
LAYER_LINKS = {"link": "linkedSegmentationGroup", "link_colors": "linkedSegmentationColorGroup"}
#: ``[view]`` keys: how many numbers, None for a name, "switch" for true/false, or
#: "names" for a list of layer names.
VIEW_KEYS = {"position": 3, "projection_orientation": 4, "projection_scale": 1,
             "cross_section_scale": 1, "layout": None, "select": None,
             "axis_lines": "switch", "order": "names"}
_SECTIONS = {"volume", "annotations", "view", "layer"}


class ConfigProblem(ValueError):
    """A config file that cannot be applied as written."""


def load(path: str, read_bytes=None) -> dict[str, Any]:
    """Parse and check a config file. Returns ``{"volume", "shader_controls", "layers"}``."""
    import tomllib

    if read_bytes is None:
        from neu_vol.location import read_bytes
    raw = read_bytes(path)
    if raw is None:
        raise ConfigProblem(f"no config at {path}")
    try:
        doc = tomllib.loads(raw.decode())
    except tomllib.TOMLDecodeError as e:
        raise ConfigProblem(f"{path}: {e}") from None
    return parse(doc, where=path)


def parse(doc: Mapping[str, Any], *, where: str = "config") -> dict[str, Any]:
    unknown = set(doc) - _SECTIONS
    if unknown:
        raise ConfigProblem(f"{where}: unknown section(s) {sorted(unknown)}; expected "
                            f"{sorted(_SECTIONS)}")

    volume = dict(doc.get("volume") or {})
    bad = set(volume) - {"bounds"}
    if bad:
        raise ConfigProblem(f"{where}: [volume] has unknown key(s) {sorted(bad)}")
    if "bounds" in volume and not isinstance(volume["bounds"], bool):
        raise ConfigProblem(f"{where}: [volume] bounds must be true or false")

    annotations = dict(doc.get("annotations") or {})
    bad = set(annotations) - {"shader_controls"}
    if bad:
        raise ConfigProblem(f"{where}: [annotations] has unknown key(s) {sorted(bad)}")
    controls = dict(annotations.get("shader_controls") or {})

    view = dict(doc.get("view") or {})
    bad = set(view) - set(VIEW_KEYS)
    if bad:
        raise ConfigProblem(f"{where}: [view] has unknown key(s) {sorted(bad)}; known: "
                            f"{', '.join(VIEW_KEYS)}")
    for key, value in view.items():
        size = VIEW_KEYS[key]
        if size == "switch":
            if not isinstance(value, bool):
                raise ConfigProblem(f"{where}: [view] {key} must be true or false")
            continue
        if size == "names":
            if (not isinstance(value, list) or not value
                    or not all(isinstance(v, str) and v for v in value)):
                raise ConfigProblem(f"{where}: [view] {key} must be a list of layer names")
            if len(set(value)) != len(value):
                raise ConfigProblem(f"{where}: [view] {key} names a layer twice")
            continue
        if size is None:
            if not isinstance(value, str) or not value:
                raise ConfigProblem(f"{where}: [view] {key} must be a name")
            continue
        values = [value] if size == 1 else value
        if (not isinstance(values, list) or len(values) != size
                or not all(isinstance(v, (int, float)) and not isinstance(v, bool)
                           for v in values)):
            raise ConfigProblem(f"{where}: [view] {key} must be "
                                + ("a number" if size == 1 else f"{size} numbers"))
        view[key] = float(value) if size == 1 else [float(v) for v in values]

    layers: dict[str, dict[str, Any]] = {}
    for name, entry in (doc.get("layer") or {}).items():
        if not isinstance(entry, Mapping):
            raise ConfigProblem(f"{where}: layer.{name} must be a table")
        known = [*LAYER_DISPLAY, *LAYER_COLORS, *LAYER_SWITCHES, *LAYER_SUBSOURCES, "tab",
                 "shader", *CALLER_KEYS, *LAYER_LINKS]
        bad = set(entry) - set(known)
        if bad:
            raise ConfigProblem(
                f"{where}: [layer.{name}] has unknown key(s) {sorted(bad)}; known: "
                f"{', '.join(known)}")
        out: dict[str, Any] = {}
        if "link_colors" in entry and "link" not in entry:
            raise ConfigProblem(f"{where}: [layer.{name}] link_colors needs link")
        for key, value in entry.items():
            if key == "link":
                if not isinstance(value, str) or not value or value == name:
                    raise ConfigProblem(f"{where}: [layer.{name}] link must name another layer")
                out["linkedSegmentationGroup"] = value
                if entry.get("link_colors", True) is not False:
                    out["linkedSegmentationColorGroup"] = value
                continue
            if key == "link_colors":
                if not isinstance(value, bool):
                    raise ConfigProblem(f"{where}: [layer.{name}] link_colors must be true or false")
                if value is False:
                    out["linkedSegmentationColorGroup"] = False
                continue
            if key == "tab":
                if value not in LAYER_TABS:
                    raise ConfigProblem(f"{where}: [layer.{name}] tab must be one of "
                                        f"{', '.join(LAYER_TABS)}, not {value!r}")
                out["tab"] = value
                continue
            if key == "shader":
                from .shaders import IMAGE_SHADERS

                if value not in IMAGE_SHADERS:
                    raise ConfigProblem(f"{where}: [layer.{name}] shader must be one of "
                                        f"{', '.join(IMAGE_SHADERS)}, not {value!r}")
                out["shader"] = value
                continue
            if key == "name":
                if not isinstance(value, str) or not value.strip():
                    raise ConfigProblem(f"{where}: [layer.{name}] name must be a non-empty "
                                        f"string")
                out["name"] = value
                continue
            if key == "color_by":
                keys = [value] if isinstance(value, str) else value
                if (not isinstance(keys, list) or not keys
                        or not all(isinstance(k, str) and k for k in keys)):
                    raise ConfigProblem(f"{where}: [layer.{name}] color_by must be a property "
                                        f"name or a list of them")
                out[key] = keys
                continue
            if key in LAYER_FLAGS or key in LAYER_SWITCHES or key in LAYER_SUBSOURCES:
                if not isinstance(value, bool):
                    raise ConfigProblem(f"{where}: [layer.{name}] {key} must be true or false")
                out[LAYER_SWITCHES.get(key, key)] = value
                continue
            if key in LAYER_COLORS:
                from .shaders import ShaderProblem, as_hex_color

                try:
                    out[LAYER_COLORS[key]] = as_hex_color(value, f"[layer.{name}] {key}")
                except ShaderProblem as e:
                    raise ConfigProblem(f"{where}: {e}") from None
                continue
            state_key, lo, hi = LAYER_DISPLAY[key]
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ConfigProblem(f"{where}: [layer.{name}] {key} must be a number")
            if not lo <= float(value) <= hi:
                raise ConfigProblem(f"{where}: [layer.{name}] {key} must be between "
                                    f"{lo:g} and {hi:g}")
            out[state_key] = float(value)
        layers[str(name)] = out
    return {"volume": volume, "shader_controls": controls, "view": view, "layers": layers}


def _set_subsource(layer: dict, subsource: str, on: bool, name: str) -> None:
    """Switch one subsource of the layer's source, keeping the others as they are."""
    source = layer.get("source")
    if isinstance(source, str):
        source = {"url": source}
    if not isinstance(source, Mapping):
        raise ConfigProblem(f"config [layer.{name}] {subsource}: the layer's source is not "
                            f"one URL, so there is no subsource to switch")
    source = dict(source)
    source["subsources"] = {**(source.get("subsources") or {}), subsource: bool(on)}
    layer["source"] = source


def shader_control_names(shader: str) -> set[str]:
    """The ``#uicontrol`` names a shader declares."""
    return set(re.findall(r"^#uicontrol\s+\w+\s+(\w+)", shader, flags=re.M))


def _image_display(layer: dict, display: dict, name: str, multichannel: bool) -> None:
    """Move ``shader`` and ``color`` out of ``display`` into the image layer's shader."""
    from .shaders import IMAGE_SHADERS, ShaderProblem, image_shader, shader_color_control

    shader = display.pop("shader", None)
    color = display.pop(LAYER_COLORS["color"], None)
    if shader is not None:
        channels = IMAGE_SHADERS[shader]["channels"]
        if (channels > 1) != multichannel:
            raise ConfigProblem(
                f"config [layer.{name}] shader {shader!r} reads {channels} channel(s) and "
                f"{name!r} has {'several' if multichannel else 'one'}")
        layer["shader"] = image_shader(shader, channels=channels)
    if color is not None:
        if shader is None:
            raise ConfigProblem(
                f"config [layer.{name}] color sets an image layer's shader colour, and "
                f"neuroglancer's default shader has none: add shader = \"probability\" or "
                f"\"colormap\"")
        try:
            control = shader_color_control(shader, channels=IMAGE_SHADERS[shader]["channels"])
        except ShaderProblem as e:
            raise ConfigProblem(f"config [layer.{name}] color: {e}") from None
        layer["shaderControls"] = {**(layer.get("shaderControls") or {}), control: color}


def apply(config: Mapping[str, Any], layers: list[dict], *,
          kept: Sequence[str] = (), context: Sequence[dict] = (),
          multichannel: Sequence[str] = ()) -> list[str]:
    """Apply ``[annotations]`` and ``[layer.*]`` display settings in place. Returns notes.

    ``hide``, ``all_segments``, ``color_by`` and ``name`` are not applied here: the caller
    merges them with its flags, ``color_by`` reads the layer's segment properties, and
    ``name`` comes last. ``kept`` names
    layers of a state being added to, which a section naming them leaves as they are.
    ``context`` is that state's layers, which a ``link`` may name as well as ``layers``.
    ``multichannel`` names the image layers whose volume has a channel axis, for checking a
    ``shader`` reads the channels there are.
    """
    notes: list[str] = []
    by_name = {lyr["name"]: lyr for lyr in layers}
    linkable = {**{lyr.get("name"): lyr for lyr in context if isinstance(lyr, dict)}, **by_name}
    untouched = []

    controls = config.get("shader_controls") or {}
    if controls:
        for lyr in layers:
            if lyr["type"] != "annotation" or "shader" not in lyr:
                continue
            missing = sorted(set(controls) - shader_control_names(lyr["shader"]))
            if missing:
                raise ConfigProblem(
                    f"[annotations.shader_controls] sets {', '.join(missing)}, which the "
                    f"shader of layer {lyr['name']!r} does not declare; neuroglancer would "
                    f"ignore it. Its controls: "
                    + ", ".join(sorted(shader_control_names(lyr["shader"]))))
            lyr["shaderControls"] = {**controls, **(lyr.get("shaderControls") or {})}

    for name, settings in (config.get("layers") or {}).items():
        layer = by_name.get(name)
        if layer is None and name in kept:
            untouched.append(name)
            continue
        if layer is None:
            notes.append(f"config [layer.{name}]: no such layer in this state, skipped")
            continue
        display = {k: v for k, v in settings.items() if k not in CALLER_KEYS}
        if layer["type"] == "image":
            _image_display(layer, display, name, name in multichannel)
        elif "shader" in display:
            raise ConfigProblem(f"config [layer.{name}] shader is for an image layer; "
                                f"{name!r} is a {layer['type']} layer")
        segmentation_only = sorted(set(display) - {"tab"})
        if segmentation_only and layer["type"] != "segmentation":
            raise ConfigProblem(f"config [layer.{name}] sets "
                                f"{', '.join(segmentation_only)}, which only a segmentation "
                                f"layer has; {name!r} is a {layer['type']} layer")
        if display.get("tab") == "segments" and layer["type"] != "segmentation":
            raise ConfigProblem(f"config [layer.{name}] tab 'segments' exists only on a "
                                f"segmentation layer; {name!r} is a {layer['type']} layer")
        for key in LAYER_SUBSOURCES:
            if key in display:
                _set_subsource(layer, key, display.pop(key), name)
        target = display.get("linkedSegmentationGroup")
        if target is not None:
            other = linkable.get(target)
            if other is None:
                notes.append(f"config [layer.{name}] link: no layer {target!r} in this state, "
                             f"so it is not linked")
                display.pop("linkedSegmentationGroup")
                display.pop("linkedSegmentationColorGroup", None)
            elif other["type"] != "segmentation":
                raise ConfigProblem(f"config [layer.{name}] link names {target!r}, a "
                                    f"{other['type']} layer; only segmentation layers link")
        layer.update(display)
    if untouched:
        notes.append(f"config left the --into state's own layers as they are: "
                     f"{', '.join(untouched)}")
    view = config.get("view") or {}
    if view.get("select") and view["select"] not in by_name:
        notes.append(f"config [view] select {view['select']!r}: no such layer in this state, "
                     f"skipped")
    return notes
