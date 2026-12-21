"""`gen --color-by`: segmentColors from segment properties, and the short link to a state."""

import json

import pytest

from neu_glance import cli
from neu_glance.shaders import segment_color, spaced_color, spaced_stride, value_color
from neu_glance.state import StateProblem, colored_last, colors_by_property, parse_url

from test_gen import _volume

#: (id, label, tags) — 3 has no column and falls back to its group; 4 has neither.
ROWS = [("1", "Tm2_A2(L)", ("col:A2", "group:Tm2", "side:L")),
        ("2", "Tm2_A10(L)", ("col:A10", "col:A2", "group:Tm2")),
        ("3", "LN_C5(L)", ("group:LN",)),
        ("4", "4", ("glia",))]


def _props(rows=ROWS, numbers=None, strings=None):
    vocabulary = sorted({t for *_, tags in rows for t in tags})
    return {"ids": [r[0] for r in rows], "labels": [r[1] for r in rows],
            "tags": [r[2] for r in rows], "numbers": numbers or {},
            "strings": strings or {}, "vocabulary": vocabulary}


#: A cell type as a string property: not a tag, one value per segment, "" for none.
TYPES = {"parsed_type": ["Tm2", "Tm2", "", "Mi1"]}


def test_a_string_property_colours_and_falls_back_like_any_other():
    colors, report = colors_by_property(_props(strings=TYPES), ["parsed_type", "group"])
    assert colors["1"] == colors["2"] == value_color("parsed_type:Tm2")
    assert colors["3"] == value_color("group:LN")      # no type: falls back
    assert colors["4"] == value_color("parsed_type:Mi1")
    assert report["by_key"] == {"parsed_type": 3, "group": 1}


def test_a_string_property_ranks_its_values_for_the_spaced_palette():
    colors, _ = colors_by_property(_props(strings=TYPES), ["parsed_type"], palette="spaced")
    # Mi1 and Tm2 are the only values; "" is none
    assert colors["4"] == spaced_color("parsed_type", 0, 2)
    assert colors["1"] == spaced_color("parsed_type", 1, 2)
    assert "3" not in colors


def test_an_unknown_key_names_the_string_properties():
    with pytest.raises(StateProblem, match="String properties: parsed_type"):
        colors_by_property(_props(strings=TYPES), ["type"])


def test_segment_color_is_neuroglancers():
    """Pinned values: the colours a headless neuroglancer drew for these ids (2026-10-22)."""
    assert segment_color(1) == "#5e80ff"
    assert segment_color(37) == "#ffe63e"
    # neuroglancer's seeds are random 32-bit values; a small one's bits rotate out of the
    # bytes the colour is read from
    assert segment_color(3) != segment_color(3, seed=0x9E3779B9)


def test_the_first_property_present_wins_and_each_value_has_one_colour():
    colors, report = colors_by_property(_props(), ["col", "group:"])
    assert colors["1"] == value_color("col:A2")
    assert colors["2"] == value_color("col:A10")       # several values: the first
    assert colors["3"] == value_color("group:LN")      # no column: falls back
    assert "4" not in colors                           # neither: keeps its hash colour
    assert report["by_key"] == {"col": 2, "group": 1}
    assert report["several_values"] == 1


def test_a_flag_and_the_label_are_properties_too():
    colors, _ = colors_by_property(_props(), ["glia", "label"])
    assert colors["4"] == value_color("glia:glia")
    assert colors["1"] == value_color("label:Tm2_A2(L)")
    # a segment with no label is labelled by its id, which is not a value
    colors, _ = colors_by_property(_props(), ["label"])
    assert "4" not in colors


@pytest.mark.parametrize("key, message", [("post", "number property"),
                                          ("colour", "not a property")])
def test_what_cannot_colour_is_refused(key, message):
    with pytest.raises(StateProblem, match=message):
        colors_by_property(_props(numbers={"post": [1, 2, 3, 4]}), [key])


def _hue(hex_color):
    import colorsys
    rgb = [int(hex_color[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    return colorsys.rgb_to_hsv(*rgb)[0]


def _hue_gap(a, b):
    d = abs(_hue(a) - _hue(b)) % 1.0
    return min(d, 1.0 - d)


def _column_colors(n, palette):
    rows = [(str(i), f"x{i}", (f"col:A{i}",)) for i in range(1, n + 1)]
    colors, _ = colors_by_property(_props(rows), ["col"], palette=palette)
    return [colors[str(i)] for i in range(1, n + 1)]


@pytest.mark.parametrize("n", range(2, 41))
def test_a_spaced_palette_keeps_neighbours_and_the_ends_apart_and_hues_even(n):
    colors = _column_colors(n, "spaced")
    tol = 0.005                               # hex rounding
    # consecutive values, and the last and the first, are one stride apart ...
    neighbours = [_hue_gap(a, b) for a, b in zip(colors, colors[1:] + colors[:1])]
    assert max(neighbours) - min(neighbours) < tol
    # ... which is over 0.3 of a turn, except where n has too few strides to choose from
    assert min(neighbours) > (0.3 if n not in (4, 6) else 1 / n) - tol
    # and the hues are evenly spaced, so no two values are closer than 1/n
    assert min(_hue_gap(a, b) for i, a in enumerate(colors) for b in colors[i + 1:]) > 1 / n - tol


def test_the_spaced_stride_visits_every_slot():
    from math import gcd
    assert all(gcd(spaced_stride(n), n) == 1 for n in range(2, 200))


def test_a_spaced_palette_ranks_in_natural_order_and_by_key():
    colors, _ = colors_by_property(_props(), ["col", "group"], palette="spaced")
    assert colors["1"] == spaced_color("col", 0, 2)    # A2 before A10
    assert colors["2"] == spaced_color("col", 1, 2)
    assert colors["3"] == spaced_color("group", 0, 2)  # LN before Tm2, its own circle
    assert spaced_color("col", 0, 2) != spaced_color("group", 0, 2)


def test_a_rainbow_runs_red_to_violet_in_order():
    colors = _column_colors(12, "rainbow")
    hues = [_hue(c) for c in colors]
    assert colors[0] == "#ff0000"
    assert hues == sorted(hues) and abs(hues[-1] - 0.8) < 0.01


def test_a_colour_table_colours_its_keys_and_the_palette_the_rest():
    table = {"col": {"A2": "#112233"}}
    colors, report = colors_by_property(_props(), ["col", "group"], palette="spaced",
                                        table=table)
    assert colors["1"] == "#112233"
    # A10 is not in the table: the palette's colour for it, reported
    assert colors["2"] == spaced_color("col", 1, 2)
    assert report["unlisted"] == ["col:A10"]
    assert colors["3"] == spaced_color("group", 0, 2)  # group is not in the table
    assert report["from_table"] == ["col"]
    assert report["by_key"] == {"col": 2, "group": 1}


@pytest.mark.parametrize("table, message", [
    ({"glom": {"A": "#000000"}}, "not one of the properties"),
    ({"col": {"A2": "red"}}, "not #rrggbb"),
    ({"col": ["#000000"]}, "must map values"),
    (["#000000"], "JSON object"),
])
def test_a_bad_colour_table_is_refused(table, message):
    with pytest.raises(StateProblem, match=message):
        colors_by_property(_props(), ["col", "group"], table=table)


def test_the_cli_reads_a_colour_table(tmp_path, capsys):
    vol = _with_properties(tmp_path)
    path = tmp_path / "colors.json"
    path.write_text(json.dumps({"group": {"LN": "#ABCDEF"}}))
    cli.cmd_gen(cli._parse_args(["gen", "--seg", vol, "--color-by", "v=group",
                                 "--color-table", str(path)]))
    out = capsys.readouterr()
    layer = parse_url(out.out.strip())["layers"][0]
    assert layer["segmentColors"]["3"] == "#abcdef"
    assert layer["segmentColors"]["1"] == value_color("group:Tm2")
    assert "group from the colour table" in out.err
    assert "not in the colour table, so from the palette: group:Tm2" in out.err


def test_one_colour_table_serves_several_coloured_layers(tmp_path, capsys):
    a, b = _with_properties(tmp_path, "a"), _with_properties(tmp_path, "b")
    path = tmp_path / "colors.json"
    path.write_text(json.dumps({"group": {"LN": "#abcdef"}, "col": {"A2": "#112233"}}))
    cli.cmd_gen(cli._parse_args(["gen", "--seg", a, "--seg", b, "--color-by", "a=group",
                                 "--color-by", "b=col", "--color-table", str(path)]))
    state = parse_url(capsys.readouterr().out.strip())
    layers = {layer["name"]: layer for layer in state["layers"]}
    assert layers["a"]["segmentColors"]["3"] == "#abcdef"
    assert layers["b"]["segmentColors"]["1"] == "#112233"


@pytest.mark.parametrize("argv, message", [
    (["--color-table", "TABLE"], "needs --color-by"),
    (["--color-by", "v=group", "--color-table", "MISSING"], "no file at"),
    (["--color-by", "v=group", "--color-table", "OTHER"], "not one of the properties"),
])
def test_the_cli_refuses_a_colour_table_it_cannot_use(tmp_path, argv, message):
    vol = _with_properties(tmp_path)
    path = tmp_path / "colors.json"
    path.write_text("{}")
    other = tmp_path / "other.json"
    other.write_text(json.dumps({"glom": {"GL1": "#000000"}}))
    argv = [a.replace("MISSING", str(tmp_path / "none.json")).replace("TABLE", str(path))
            .replace("OTHER", str(other)) for a in argv]
    with pytest.raises(SystemExit, match=message):
        cli.cmd_gen(cli._parse_args(["gen", "--seg", vol, *argv]))


def test_an_unknown_palette_is_refused():
    with pytest.raises(StateProblem, match="unknown palette"):
        colors_by_property(_props(), ["col"], palette="viridis")


def _with_properties(tmp_path, name="v"):
    vol = _volume(tmp_path, name, kind="segmentation", dtype="uint64")
    info_path = f"{vol}/info"
    info = json.load(open(info_path))
    info["segment_properties"] = "segment_properties"
    json.dump(info, open(info_path, "w"))
    props = _props()
    (tmp_path / name / "segment_properties").mkdir()
    (tmp_path / name / "segment_properties" / "info").write_text(json.dumps({
        "@type": "neuroglancer_segment_properties",
        "inline": {"ids": props["ids"], "properties": [
            {"id": "instance", "type": "label", "values": props["labels"]},
            {"id": "tags", "type": "tags", "tags": props["vocabulary"],
             "values": [sorted(props["vocabulary"].index(t) for t in tags)
                        for tags in props["tags"]]}]}}))
    return vol


def test_the_cli_writes_segment_colors_from_a_flag_or_the_config(tmp_path, capsys):
    vol = _with_properties(tmp_path)
    cli.cmd_gen(cli._parse_args(["gen", "--seg", vol, "--color-by", "v=col,group"]))
    out = capsys.readouterr()
    layer = parse_url(out.out.strip())["layers"][0]
    assert layer["segmentColors"]["3"] == value_color("group:LN")
    assert "coloured 3 of 4 segments by col,group" in out.err

    cfg = tmp_path / "c.toml"
    cfg.write_text('[layer.v]\ncolor_by = "group"\n')
    cli.cmd_gen(cli._parse_args(["gen", "--seg", vol, "--config", str(cfg)]))
    layer = parse_url(capsys.readouterr().out.strip())["layers"][0]
    assert layer["segmentColors"]["1"] == value_color("group:Tm2")

    cli.cmd_gen(cli._parse_args(["gen", "--seg", vol, "--color-by", "v=col",
                                 "--color-palette", "spaced"]))
    out = capsys.readouterr()
    layer = parse_url(out.out.strip())["layers"][0]
    assert layer["segmentColors"]["2"] == spaced_color("col", 1, 2)
    assert "spaced palette" in out.err


def test_colored_layers_go_last_in_order():
    layers = [{"name": "a", "segmentColors": {"1": "#ffffff"}}, {"name": "b"},
              {"name": "c", "segmentColors": {"2": "#000000"}}, {"name": "d", "segmentColors": {}}]
    assert [layer["name"] for layer in colored_last(layers)] == ["b", "d", "a", "c"]


def test_the_colored_layer_follows_the_annotation_layer(tmp_path, capsys):
    """Restored first, its colours would serialize the annotation layer before it is
    restored, and neuroglancer drops the colour layer (Chrome, ~20k colours)."""
    vol = _with_properties(tmp_path)
    rois = _volume(tmp_path, "rois", kind="segmentation", dtype="uint64")
    cli.cmd_gen(cli._parse_args(["gen", "--seg", vol, "--seg", rois,
                                 "--layer", _annotation_layer_file(tmp_path),
                                 "--color-by", "v=group"]))
    state = parse_url(capsys.readouterr().out.strip())
    assert [layer["name"] for layer in state["layers"]] == ["rois", "syn", "v"]

    out = tmp_path / "into.json"
    cli.cmd_gen(cli._parse_args(["gen", "--into", _saved_state(tmp_path, vol), "--layer",
                                 _annotation_layer_file(tmp_path), "--color-by", "seg=group",
                                 "--format", "state", "--out", str(out)]))
    capsys.readouterr()
    assert [layer["name"] for layer in json.loads(out.read_text())["layers"]] == [
        "rois", "syn", "seg"]


def _annotation_layer_file(tmp_path):
    path = tmp_path / "syn.json"
    path.write_text(json.dumps({"type": "annotation", "name": "syn",
                                "source": "local://annotations", "annotations": []}))
    return str(path)


def test_color_by_names_a_seg_layer(tmp_path):
    vol = _with_properties(tmp_path)
    with pytest.raises(SystemExit, match="names no segmentation layer"):
        cli.cmd_gen(cli._parse_args(["gen", "--seg", vol, "--color-by", "other=col"]))


# --------------------------------------------------------------------------- #
# a link to a state file on an object store
# --------------------------------------------------------------------------- #
STATE = {"dimensions": {"x": [8e-9, "m"]}, "layers": []}


@pytest.fixture
def cloud_state(monkeypatch):
    monkeypatch.setattr(cli, "_load_into", lambda source: json.loads(json.dumps(STATE)))
    return "s3://my-bucket/states/v1.json"


def test_a_cloud_state_becomes_a_link_naming_the_file(cloud_state, capsys):
    cli.cmd_gen(cli._parse_args(["gen", "--into", cloud_state, "--viewer", "https://ng.x/"]))
    assert capsys.readouterr().out.strip() == f"https://ng.x/#!{cloud_state}"


def test_expand_puts_the_state_in_the_link(cloud_state, capsys):
    cli.cmd_gen(cli._parse_args(["gen", "--into", cloud_state, "--expand"]))
    assert parse_url(capsys.readouterr().out.strip())["dimensions"] == STATE["dimensions"]


def test_with_expand_a_cloud_state_takes_layers_and_view_options(cloud_state, tmp_path,
                                                                 capsys):
    vol = _volume(tmp_path, "v", kind="segmentation", dtype="uint64")
    cli.cmd_gen(cli._parse_args(["gen", "--into", cloud_state, "--seg", vol,
                                 "--layout", "3d", "--expand"]))
    state = parse_url(capsys.readouterr().out.strip())
    assert state["layout"] == "3d"
    assert [layer["name"] for layer in state["layers"]] == ["v"]


def test_a_short_link_cannot_carry_changes(cloud_state):
    with pytest.raises(SystemExit, match="--expand"):
        cli.cmd_gen(cli._parse_args(["gen", "--into", cloud_state, "--layout", "3d"]))


def test_a_local_state_is_expanded(tmp_path, capsys):
    path = tmp_path / "s.json"
    path.write_text(json.dumps(STATE))
    cli.cmd_gen(cli._parse_args(["gen", "--into", str(path)]))
    assert parse_url(capsys.readouterr().out.strip())["dimensions"] == STATE["dimensions"]


# --------------------------------------------------------------------------- #
# the layer flags on an --into state's own layers
# --------------------------------------------------------------------------- #
def _saved_state(tmp_path, vol, name="seg"):
    path = tmp_path / "saved.json"
    path.write_text(json.dumps({**STATE, "layers": [
        {"type": "segmentation", "name": name,
         "source": {"url": f"precomputed://{vol}", "subsources": {"bounds": False}}},
        {"type": "segmentation", "name": "rois", "source": "precomputed://s3://b/rois"}]}))
    return str(path)


def _gen_state(tmp_path, capsys, *argv) -> dict:
    out = tmp_path / "out.json"
    assert cli.cmd_gen(cli._parse_args(["gen", *argv, "--format", "state",
                                        "--out", str(out)])) == 0
    capsys.readouterr()
    return {layer["name"]: layer for layer in json.loads(out.read_text())["layers"]}


@pytest.mark.parametrize("ref", ["seg", "VOL", "precomputed://VOL/"])
def test_color_by_reads_an_into_layers_volume_from_its_source(tmp_path, capsys, ref):
    vol = _with_properties(tmp_path)
    ref = ref.replace("VOL", vol)
    layers = _gen_state(tmp_path, capsys, "--into", _saved_state(tmp_path, vol),
                        "--color-by", f"{ref}=group")
    assert layers["seg"]["segmentColors"]["1"] == value_color("group:Tm2")
    assert "segmentColors" not in layers["rois"]


def test_display_flags_and_hide_reach_an_into_layer(tmp_path, capsys):
    vol = _with_properties(tmp_path)
    layers = _gen_state(tmp_path, capsys, "--into", _saved_state(tmp_path, vol),
                        "--silhouette", "rois=4", "--no-pick", "s3://b/rois",
                        "--hide", "seg")
    assert layers["rois"]["meshSilhouetteRendering"] == 4.0
    assert layers["rois"]["pick"] is False
    assert layers["seg"]["visible"] is False


def test_an_incoming_layer_is_named_as_the_viewer_will_show_it(tmp_path, capsys):
    vol = _with_properties(tmp_path)
    layers = _gen_state(tmp_path, capsys, "--into", _saved_state(tmp_path, vol, name="v"),
                        "--seg", vol, "--silhouette", "v-2=3")
    assert layers["v-2"]["meshSilhouetteRendering"] == 3.0
    assert "meshSilhouetteRendering" not in layers["v"]


def test_the_config_reaches_an_into_states_layers_and_its_view(tmp_path, capsys):
    vol = _with_properties(tmp_path)
    cfg = tmp_path / "c.toml"
    # "v" is the path name of the layer the state shows as "seg"
    cfg.write_text('[view]\nprojection_scale = 9.0\n'
                   '[layer.rois]\nsilhouette = 4\nhide = true\n'
                   '[layer.v]\ncolor_by = "group"\nname = "neurons"\n')

    def scene(*extra):
        out = tmp_path / "out.json"
        cli.cmd_gen(cli._parse_args(["gen", "--into", _saved_state(tmp_path, vol),
                                     "--config", str(cfg), "--format", "state",
                                     "--out", str(out), *extra]))
        return json.loads(out.read_text()), capsys.readouterr().err

    state, _ = scene()
    layers = {layer["name"]: layer for layer in state["layers"]}
    assert layers["rois"]["meshSilhouetteRendering"] == 4.0
    assert layers["rois"]["visible"] is False
    assert layers["neurons"]["segmentColors"]["1"] == value_color("group:Tm2")
    assert state["projectionScale"] == 9.0
    kept, err = scene("--keep-view")
    assert "projectionScale" not in kept
    assert "[view] not applied" in err


def test_a_short_link_cannot_carry_a_change_to_an_into_layer(tmp_path, monkeypatch):
    vol = _with_properties(tmp_path)
    saved = json.loads(open(_saved_state(tmp_path, vol)).read())
    monkeypatch.setattr(cli, "_load_into", lambda source: json.loads(json.dumps(saved)))
    with pytest.raises(SystemExit, match="--expand"):
        cli.cmd_gen(cli._parse_args(["gen", "--into", "s3://my-bucket/states/v1.json",
                                     "--color-by", "seg=group"]))


@pytest.mark.parametrize("source, expected", [
    ("precomputed://s3://b/v", "s3://b/v"),
    ({"url": "precomputed://gs://b/v/", "subsources": {}}, "gs://b/v"),
    ("s3://b/v|neuroglancer-precomputed:", "s3://b/v"),
    (["precomputed://s3://b/v"], "s3://b/v"),
    ("zarr://s3://b/v.zarr", None),
    ("s3://b/v.zarr|zarr2:", None),
    ("local://annotations", None),
])
def test_layer_volume_reads_the_location_out_of_a_source(source, expected):
    from neu_glance.sources import layer_volume

    assert layer_volume({"source": source}) == expected
