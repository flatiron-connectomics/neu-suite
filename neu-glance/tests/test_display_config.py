"""`gen --config`: site display defaults, checked before they reach a state."""

import json

import pytest

from neu_glance import cli
from neu_glance.config import ConfigProblem, apply, parse
from neu_glance.shaders import IMAGE_SHADERS
from neu_glance.state import parse_url, unique_names

from test_gen import _annotation_source, _volume


def _gen(tmp_path, capsys, toml: str, *argv: str) -> dict:
    cfg = tmp_path / "ngl.toml"
    cfg.write_text(toml)
    assert cli.cmd_gen(cli._parse_args(["gen", *argv, "--config", str(cfg)])) == 0
    return parse_url(capsys.readouterr().out.strip())


def test_layer_settings_apply_by_name_and_a_flag_wins(tmp_path, capsys):
    a = _volume(tmp_path, "a", kind="segmentation", dtype="uint64")
    b = _volume(tmp_path, "b", kind="segmentation", dtype="uint64")
    state = _gen(tmp_path, capsys, """
[layer.a]
silhouette = 5
opacity_2d = 0
hide = true
[layer.b]
opacity_3d = 0.5
""", "--seg", a, "--seg", b, "--opacity-3d", "b=0.25")
    layers = {layer["name"]: layer for layer in state["layers"]}
    assert layers["a"]["meshSilhouetteRendering"] == 5.0
    assert layers["a"]["selectedAlpha"] == 0.0
    assert layers["a"]["visible"] is False
    assert layers["b"]["objectAlpha"] == 0.25
    assert "visible" not in layers["b"]


def test_colour_and_pick_from_the_config_and_from_flags(tmp_path, capsys):
    a = _volume(tmp_path, "a", kind="segmentation", dtype="uint64")
    b = _volume(tmp_path, "b", kind="segmentation", dtype="uint64")
    state = _gen(tmp_path, capsys, '[layer.a]\ncolor = "white"\npick = false\n',
                 "--seg", a, "--seg", b, "--color", "b=#00FF00", "--no-pick", "b")
    layers = {layer["name"]: layer for layer in state["layers"]}
    assert layers["a"]["segmentDefaultColor"] == "#ffffff"
    assert layers["a"]["pick"] is False
    assert layers["b"]["segmentDefaultColor"] == "#00ff00"
    assert layers["b"]["pick"] is False


def test_hover_highlight_from_the_config(tmp_path, capsys):
    a = _volume(tmp_path, "a", kind="segmentation", dtype="uint64")
    b = _volume(tmp_path, "b", kind="segmentation", dtype="uint64")
    state = _gen(tmp_path, capsys, '[layer.a]\nhover_highlight = false\n',
                 "--seg", a, "--seg", b)
    layers = {layer["name"]: layer for layer in state["layers"]}
    assert layers["a"]["hoverHighlight"] is False
    assert "hoverHighlight" not in layers["b"]          # neuroglancer's default: on


@pytest.mark.parametrize("bounds", ["false", "true"])
def test_skeletons_off_switches_the_subsource_and_keeps_the_others(tmp_path, capsys, bounds):
    a = _volume(tmp_path, "a", kind="segmentation", dtype="uint64")
    state = _gen(tmp_path, capsys, f"[volume]\nbounds = {bounds}\n"
                                   "[layer.a]\nskeletons = false\n", "--seg", a)
    source = state["layers"][0]["source"]
    assert source["url"].startswith("precomputed://")
    assert source["subsources"] == ({"skeletons": False} if bounds == "true"
                                    else {"bounds": False, "skeletons": False})


def test_skeletons_is_a_switch_on_a_segmentation_layer():
    with pytest.raises(ConfigProblem, match="true or false"):
        parse({"layer": {"a": {"skeletons": "off"}}})
    with pytest.raises(ConfigProblem, match="only a segmentation"):
        apply(parse({"layer": {"em": {"skeletons": False}}}), [{"name": "em", "type": "image"}])


def test_a_colour_neuroglancer_would_ignore_is_refused():
    with pytest.raises(ConfigProblem, match="color"):
        parse({"layer": {"a": {"color": "not-a-colour-at-all"}}})
    with pytest.raises(ConfigProblem, match="true or false"):
        parse({"layer": {"a": {"pick": 0}}})


def test_a_layer_the_state_lacks_is_reported_not_refused(tmp_path, capsys):
    a = _volume(tmp_path, "a", kind="segmentation", dtype="uint64")
    cfg = tmp_path / "ngl.toml"
    cfg.write_text("[layer.elsewhere]\nhide = true\n")
    assert cli.cmd_gen(cli._parse_args(["gen", "--seg", a, "--config", str(cfg)])) == 0
    assert "[layer.elsewhere]: no such layer" in capsys.readouterr().err


def test_the_bounds_box_can_be_turned_back_on(tmp_path, capsys):
    a = _volume(tmp_path, "a", kind="segmentation", dtype="uint64")
    state = _gen(tmp_path, capsys, "[volume]\nbounds = true\n", "--seg", a)
    assert isinstance(state["layers"][0]["source"], str)


def test_shader_controls_must_be_ones_the_shader_declares(tmp_path, capsys):
    seg = _volume(tmp_path, "a", kind="segmentation", dtype="uint64")
    src = _annotation_source(tmp_path)
    state = _gen(tmp_path, capsys, '[annotations.shader_controls]\nline_color = "#ffffff"\n',
                 "--seg", seg, "--annotations", src)
    ann = [layer for layer in state["layers"] if layer["type"] == "annotation"][0]
    assert ann["shaderControls"] == {"line_color": "#ffffff"}

    cfg = tmp_path / "bad.toml"
    cfg.write_text("[annotations.shader_controls]\nline_colour = '#ffffff'\n")
    with pytest.raises(SystemExit, match="line_colour"):
        cli.cmd_gen(cli._parse_args(["gen", "--seg", seg, "--annotations", src,
                                     "--config", str(cfg)]))


def test_all_segments_from_the_config_selects_the_listed_ids(tmp_path, capsys, monkeypatch):
    a = _volume(tmp_path, "a", kind="segmentation", dtype="uint64")
    monkeypatch.setattr(cli, "_listed_segments", lambda volume: [3, 4])
    state = _gen(tmp_path, capsys, "[layer.a]\nall_segments = true\n", "--seg", a)
    assert state["layers"][0]["segments"] == ["3", "4"]


@pytest.mark.parametrize("doc, message", [
    ({"colour": {}}, "unknown section"),
    ({"volume": {"bound": False}}, "unknown key"),
    ({"layer": {"a": {"silhouete": 4}}}, "unknown key"),
    ({"layer": {"a": {"opacity_2d": 2}}}, "between 0 and 1"),
    ({"layer": {"a": {"hide": "yes"}}}, "true or false"),
])
def test_what_neuroglancer_would_ignore_is_refused(doc, message):
    with pytest.raises(ConfigProblem, match=message):
        parse(doc)


def test_display_keys_on_a_non_segmentation_layer_are_refused():
    with pytest.raises(ConfigProblem, match="only a segmentation"):
        apply(parse({"layer": {"em": {"silhouette": 2}}}), [{"name": "em", "type": "image"}])


def test_an_image_layer_takes_a_shader_and_its_colour_from_the_config(tmp_path, capsys):
    em = _volume(tmp_path, "em")
    prob = _volume(tmp_path, "prob")
    state = _gen(tmp_path, capsys, '[layer.prob]\nshader = "probability"\ncolor = "#FFC04D"\n',
                 "--image", em, "--image", prob)
    layers = {layer["name"]: layer for layer in state["layers"]}
    assert layers["prob"]["shader"] == IMAGE_SHADERS["probability"]["source"]
    assert layers["prob"]["shaderControls"] == {"color": "#ffc04d"}
    assert "segmentDefaultColor" not in layers["prob"]
    assert "shader" not in layers["em"]


def test_a_shader_alone_keeps_its_default_colour():
    layer = {"name": "p", "type": "image"}
    apply(parse({"layer": {"p": {"shader": "grayscale"}}}), [layer])
    assert layer["shader"] == IMAGE_SHADERS["grayscale"]["source"]
    assert "shaderControls" not in layer


def test_an_image_colour_goes_to_the_colour_control_of_the_shader_named():
    layer = {"name": "p", "type": "image"}
    apply(parse({"layer": {"p": {"shader": "colormap", "color": "white"}}}), [layer])
    assert layer["shaderControls"] == {IMAGE_SHADERS["colormap"]["color"]: "#ffffff"}


@pytest.mark.parametrize("settings, layer_type, multichannel, message", [
    ({"color": "white"}, "image", False, "default shader has none"),
    ({"shader": "grayscale", "color": "white"}, "image", False, "no single colour"),
    ({"shader": "probability"}, "image", True, "has several"),
    ({"shader": "rgb"}, "image", False, "has one"),
    ({"shader": "probability"}, "segmentation", False, "for an image layer"),
    ({"shader": "probability"}, "annotation", False, "for an image layer"),
])
def test_an_image_shader_neuroglancer_could_not_use_is_refused(settings, layer_type,
                                                               multichannel, message):
    layers = [{"name": "p", "type": layer_type}]
    with pytest.raises(ConfigProblem, match=message):
        apply(parse({"layer": {"p": settings}}), layers,
              multichannel=["p"] if multichannel else [])


def test_gen_checks_an_image_shader_against_the_volumes_channels(tmp_path, monkeypatch):
    from neu_glance import sources

    real = sources.volume_layer

    def with_channels(volume, **kwargs):
        layer, info = real(volume, **kwargs)
        return layer, {**info, "has_channels": True}

    monkeypatch.setattr(sources, "volume_layer", with_channels)
    prob = _volume(tmp_path, "prob")
    cfg = tmp_path / "ngl.toml"
    cfg.write_text('[layer.prob]\nshader = "probability"\n')
    with pytest.raises(SystemExit, match="has several"):
        cli.cmd_gen(cli._parse_args(["gen", "--image", prob, "--config", str(cfg)]))


def test_an_unknown_image_shader_is_refused():
    with pytest.raises(ConfigProblem, match="shader must be one of"):
        parse({"layer": {"p": {"shader": "probabilty"}}})


VIEW = """
[view]
position = [64.5, 32.0, 16.0]
projection_orientation = [-0.1, 0.7, 0.68, 0.12]
projection_scale = 1500.0
cross_section_scale = 2.5
select = "a"
[layer.a]
tab = "segments"
"""


def test_the_view_comes_from_the_config_as_neuroglancer_writes_it(tmp_path, capsys):
    a = _volume(tmp_path, "a", kind="segmentation", dtype="uint64")
    state = _gen(tmp_path, capsys, VIEW, "--seg", a)
    assert state["position"] == [64.5, 32.0, 16.0]          # xyz, unchanged
    assert state["projectionOrientation"] == [-0.1, 0.7, 0.68, 0.12]
    assert state["projectionScale"] == 1500.0 and state["crossSectionScale"] == 2.5
    assert state["selectedLayer"] == {"visible": True, "layer": "a"}
    assert state["layers"][0]["tab"] == "segments"


def test_view_flags_win_over_the_config(tmp_path, capsys):
    a = _volume(tmp_path, "a", kind="segmentation", dtype="uint64")
    state = _gen(tmp_path, capsys, VIEW, "--seg", a, "--position", "1,2,3",
                 "--projection-scale", "9", "--layout", "3d")
    assert state["position"] == [3.0, 2.0, 1.0]               # --position is zyx
    assert state["projectionScale"] == 9.0
    assert state["crossSectionScale"] == 2.5
    assert state["layout"] == "3d"


@pytest.mark.parametrize("doc, message", [
    ({"view": {"position": [1, 2]}}, "3 numbers"),
    ({"view": {"orientation": [0, 0, 0, 1]}}, "unknown key"),
    ({"view": {"projection_scale": "far"}}, "a number"),
    ({"layer": {"a": {"tab": "seg"}}}, "tab must be one of"),
])
def test_a_view_or_tab_neuroglancer_would_ignore_is_refused(doc, message):
    with pytest.raises(ConfigProblem, match=message):
        parse(doc)


def test_a_layer_is_renamed_last_from_the_config_or_a_flag(tmp_path, capsys):
    em = _volume(tmp_path, "em")
    a = _volume(tmp_path, "a", kind="segmentation", dtype="uint64")
    b = _volume(tmp_path, "b", kind="segmentation", dtype="uint64")
    state = _gen(tmp_path, capsys, """
[view]
select = "a"
[layer.em]
name = "EM"
[layer.a]
name = "neurons"
tab = "segments"
hide = true
[layer.b]
name = "from the config"
""", "--image", em, "--seg", a, "--seg", b, "--rename", "b=from the flag",
                 "--opacity-3d", "a=0.5")
    assert [layer["name"] for layer in state["layers"]] == ["EM", "neurons", "from the flag"]
    neurons = state["layers"][1]
    # the other settings still named the layer by its path
    assert neurons["tab"] == "segments" and neurons["objectAlpha"] == 0.5
    assert neurons["visible"] is False
    assert state["selectedLayer"] == {"visible": True, "layer": "neurons"}


def test_an_annotation_layer_follows_its_renamed_segmentation(tmp_path, capsys):
    seg = _volume(tmp_path, "a", kind="segmentation", dtype="uint64")
    src = _annotation_source(tmp_path)
    state = _gen(tmp_path, capsys, "", "--seg", seg, "--annotations", src,
                 "--presyn-postsyn", "--rename", "a=neurons")
    linked = [layer["linkedSegmentationLayer"] for layer in state["layers"]
              if layer["type"] == "annotation"]
    assert len(linked) == 3
    assert all(set(links.values()) == {"neurons"} for links in linked)


def test_renaming_a_layer_of_an_into_state_keeps_it_selected(tmp_path, capsys):
    a = _volume(tmp_path, "a", kind="segmentation", dtype="uint64")
    saved = tmp_path / "state.json"
    assert cli.cmd_gen(cli._parse_args(["gen", "--seg", a, "--select", "a", "--format",
                                        "state", "--out", str(saved)])) == 0
    assert cli.cmd_gen(cli._parse_args(["gen", "--into", str(saved), "--rename", "a=A",
                                        "--format", "state"])) == 0
    state = json.loads(capsys.readouterr().out)
    assert [layer["name"] for layer in state["layers"]] == ["A"]
    assert state["selectedLayer"]["layer"] == "A"


def test_annotations_added_into_a_state_follow_their_suffixed_segmentation(tmp_path, capsys):
    """The state has a layer `a`, so the incoming `a` becomes `a-2`, and the synapses
    added with it link to it, not to the state's own."""
    first = _volume(tmp_path, "a", kind="segmentation", dtype="uint64")
    (tmp_path / "other").mkdir()
    second = _volume(tmp_path / "other", "a", kind="segmentation", dtype="uint64")
    src = _annotation_source(tmp_path)
    saved = tmp_path / "state.json"
    assert cli.cmd_gen(cli._parse_args(["gen", "--seg", first, "--format", "state",
                                        "--out", str(saved)])) == 0
    assert cli.cmd_gen(cli._parse_args(["gen", "--into", str(saved), "--seg", second,
                                        "--annotations", src, "--format", "state"])) == 0
    state = json.loads(capsys.readouterr().out)
    assert [layer["name"] for layer in state["layers"]] == ["a", "a-2", "syn"]
    assert set(state["layers"][2]["linkedSegmentationLayer"].values()) == {"a-2"}


def test_a_link_to_the_first_of_two_incoming_layers_stays_on_it():
    existing = [{"name": "x"}]
    incoming = [{"name": "x"}, {"name": "x"}, {"name": "syn",
                                               "linkedSegmentationLayer": {"pre": "x"}}]
    unique_names(existing, incoming)
    assert [layer["name"] for layer in incoming] == ["x-2", "x-3", "syn"]
    assert incoming[2]["linkedSegmentationLayer"] == {"pre": "x-2"}

    incoming = [{"name": "y"}, {"name": "y"}, {"name": "syn",
                                               "linkedSegmentationLayer": {"pre": "y"}}]
    unique_names(existing, incoming)
    assert [layer["name"] for layer in incoming] == ["y", "y-2", "syn"]
    assert incoming[2]["linkedSegmentationLayer"] == {"pre": "y"}


def test_a_rename_that_names_no_layer_or_clashes_is_refused(tmp_path):
    a = _volume(tmp_path, "a", kind="segmentation", dtype="uint64")
    b = _volume(tmp_path, "b", kind="segmentation", dtype="uint64")
    with pytest.raises(SystemExit, match="--rename names no layer"):
        cli.cmd_gen(cli._parse_args(["gen", "--seg", a, "--rename", "c=C"]))
    with pytest.raises(SystemExit, match="LAYER_NAME=NEW_NAME"):
        cli.cmd_gen(cli._parse_args(["gen", "--seg", a, "--rename", "a="]))
    with pytest.raises(SystemExit, match="more than one layer named 'b'"):
        cli.cmd_gen(cli._parse_args(["gen", "--seg", a, "--seg", b, "--rename", "a=b"]))
    with pytest.raises(ConfigProblem, match="non-empty string"):
        parse({"layer": {"a": {"name": ""}}})


def test_the_segments_tab_is_refused_on_an_image_layer():
    with pytest.raises(ConfigProblem, match="segmentation layer"):
        apply(parse({"layer": {"em": {"tab": "segments"}}}), [{"name": "em", "type": "image"}])
    apply(parse({"layer": {"em": {"tab": "rendering"}}}), [{"name": "em", "type": "image"}])


def test_a_layer_links_its_selection_and_colours_to_another(tmp_path, capsys):
    a = _volume(tmp_path, "a", kind="segmentation", dtype="uint64")
    b = _volume(tmp_path, "b", kind="segmentation", dtype="uint64")
    c = _volume(tmp_path, "c", kind="segmentation", dtype="uint64")
    state = _gen(tmp_path, capsys, """
[layer.a]
name = "neurons"
[layer.b]
link = "a"
[layer.c]
link = "a"
link_colors = false
""", "--seg", a, "--seg", b, "--seg", c)
    layers = {layer["name"]: layer for layer in state["layers"]}
    # the link names the path's name in the file, and follows the rename
    assert layers["b"]["linkedSegmentationGroup"] == "neurons"
    assert layers["b"]["linkedSegmentationColorGroup"] == "neurons"
    assert layers["c"]["linkedSegmentationGroup"] == "neurons"
    assert layers["c"]["linkedSegmentationColorGroup"] is False
    assert "linkedSegmentationGroup" not in layers["neurons"]


def test_a_link_to_a_layer_the_state_lacks_is_reported_and_dropped(tmp_path, capsys):
    b = _volume(tmp_path, "b", kind="segmentation", dtype="uint64")
    cfg = tmp_path / "ngl.toml"
    cfg.write_text('[layer.b]\nlink = "elsewhere"\n')
    assert cli.cmd_gen(cli._parse_args(["gen", "--seg", b, "--config", str(cfg)])) == 0
    captured = capsys.readouterr()
    assert "no layer 'elsewhere'" in captured.err
    layer = parse_url(captured.out.strip())["layers"][0]
    assert "linkedSegmentationGroup" not in layer and "linkedSegmentationColorGroup" not in layer


def test_what_a_link_cannot_be_is_refused():
    with pytest.raises(ConfigProblem, match="link_colors needs link"):
        parse({"layer": {"b": {"link_colors": False}}})
    with pytest.raises(ConfigProblem, match="another layer"):
        parse({"layer": {"b": {"link": "b"}}})
    with pytest.raises(ConfigProblem, match="true or false"):
        parse({"layer": {"b": {"link": "a", "link_colors": "no"}}})
    layers = [{"name": "em", "type": "image"}, {"name": "b", "type": "segmentation"}]
    with pytest.raises(ConfigProblem, match="only segmentation layers link"):
        apply(parse({"layer": {"b": {"link": "em"}}}), layers)
    with pytest.raises(ConfigProblem, match="only a segmentation"):
        apply(parse({"layer": {"em": {"link": "b"}}}), layers)


def test_layers_are_archived_from_the_config_or_a_flag(tmp_path, capsys):
    em = _volume(tmp_path, "em")
    a = _volume(tmp_path, "a", kind="segmentation", dtype="uint64")
    b = _volume(tmp_path, "b", kind="segmentation", dtype="uint64")
    state = _gen(tmp_path, capsys, '[layer.a]\narchive = true\nhide = true\n',
                 "--image", em, "--seg", a, "--seg", b, "--archive", "b")
    layers = {layer["name"]: layer for layer in state["layers"]}
    assert layers["a"]["archived"] is True and layers["a"]["visible"] is False
    assert layers["b"]["archived"] is True and "visible" not in layers["b"]
    assert "archived" not in layers["em"]


def test_show_overrides_the_configs_hide_and_archive_but_not_the_flags(tmp_path, capsys):
    a = _volume(tmp_path, "a", kind="segmentation", dtype="uint64")
    b = _volume(tmp_path, "b", kind="segmentation", dtype="uint64")
    toml = '[layer.a]\nhide = true\narchive = true\n[layer.b]\nhide = true\narchive = true\n'
    state = _gen(tmp_path, capsys, toml, "--seg", a, "--seg", b, "--show", "a")
    layers = {layer["name"]: layer for layer in state["layers"]}
    assert "visible" not in layers["a"] and "archived" not in layers["a"]
    assert layers["b"]["visible"] is False and layers["b"]["archived"] is True
    cfg = tmp_path / "ngl.toml"
    for flag, other in (("--hide", "--show"), ("--archive", "--show"),
                        ("--archive", "--unarchive")):
        with pytest.raises(SystemExit, match=f"{flag} and {other} both name a"):
            cli.cmd_gen(cli._parse_args(["gen", "--seg", a, flag, "a", other, "a",
                                         "--config", str(cfg)]))


def test_unarchive_keeps_a_layer_in_the_bar_and_as_the_config_switches_it(tmp_path, capsys):
    a = _volume(tmp_path, "a", kind="segmentation", dtype="uint64")
    b = _volume(tmp_path, "b", kind="segmentation", dtype="uint64")
    toml = '[layer.a]\nhide = true\narchive = true\n[layer.b]\narchive = true\n'
    state = _gen(tmp_path, capsys, toml, "--seg", a, "--seg", b,
                 "--unarchive", "a", "--unarchive", "b")
    layers = {layer["name"]: layer for layer in state["layers"]}
    assert layers["a"]["visible"] is False and "archived" not in layers["a"]
    assert "visible" not in layers["b"] and "archived" not in layers["b"]


def test_show_restores_a_hidden_archived_layer_of_an_into_state(tmp_path, capsys):
    a = _volume(tmp_path, "a", kind="segmentation", dtype="uint64")
    assert cli.cmd_gen(cli._parse_args(["gen", "--seg", a, "--hide", "a", "--archive", "a",
                                        "--format", "state",
                                        "--out", str(tmp_path / "s.json")])) == 0
    capsys.readouterr()
    assert cli.cmd_gen(cli._parse_args(["gen", "--into", str(tmp_path / "s.json"),
                                        "--show", "a"])) == 0
    layer = parse_url(capsys.readouterr().out.strip())["layers"][0]
    assert "visible" not in layer and "archived" not in layer


def test_axis_lines_from_the_config_or_the_flag_and_left_out_otherwise(tmp_path, capsys):
    a = _volume(tmp_path, "a", kind="segmentation", dtype="uint64")
    assert "showAxisLines" not in _gen(tmp_path, capsys, "", "--seg", a)
    assert _gen(tmp_path, capsys, "[view]\naxis_lines = false\n",
                "--seg", a)["showAxisLines"] is False
    assert _gen(tmp_path, capsys, "", "--seg", a, "--hide-axis-lines")["showAxisLines"] is False
    assert _gen(tmp_path, capsys, "[view]\naxis_lines = true\n", "--seg", a,
                "--hide-axis-lines")["showAxisLines"] is False


def test_the_config_orders_the_layers_it_names_and_the_rest_follow(tmp_path, capsys):
    em = _volume(tmp_path, "em")
    prob = _volume(tmp_path, "prob")
    a = _volume(tmp_path, "a", kind="segmentation", dtype="uint64")
    b = _volume(tmp_path, "b", kind="segmentation", dtype="uint64")
    toml = '[view]\norder = ["em", "a", "prob", "gone"]\n[layer.prob]\nname = "P"\n'
    cfg = tmp_path / "ngl.toml"
    cfg.write_text(toml)
    assert cli.cmd_gen(cli._parse_args(["gen", "--image", em, "--image", prob, "--seg", a,
                                        "--seg", b, "--config", str(cfg)])) == 0
    captured = capsys.readouterr()
    state = parse_url(captured.out.strip())
    assert [layer["name"] for layer in state["layers"]] == ["em", "a", "P", "b"]
    assert "order names 'gone'" in captured.err


ORDER_TOML = """
[view]
order = ["em", "s", "n", "x"]
[layer.em]
name = "EM"
[layer.s]
link = "n"
archive = true
hide = true
"""


def _base_state(tmp_path, capsys):
    """A saved state of em (shown as EM), n and x, written with the config above."""
    em = _volume(tmp_path, "em")
    n = _volume(tmp_path, "n", kind="segmentation", dtype="uint64")
    x = _volume(tmp_path, "x", kind="segmentation", dtype="uint64")
    cfg = tmp_path / "ngl.toml"
    cfg.write_text(ORDER_TOML)
    out = tmp_path / "base.json"
    assert cli.cmd_gen(cli._parse_args(["gen", "--image", em, "--seg", n, "--seg", x,
                                        "--config", str(cfg), "--format", "state",
                                        "--out", str(out)])) == 0
    capsys.readouterr()
    return out, cfg


def _add_into(tmp_path, capsys, base, cfg, *extra):
    s = _volume(tmp_path, "s", kind="segmentation", dtype="uint64")
    out = tmp_path / "added.json"
    assert cli.cmd_gen(cli._parse_args(["gen", "--into", str(base), "--seg", s,
                                        "--config", str(cfg), "--format", "state",
                                        "--out", str(out), *extra])) == 0
    capsys.readouterr()
    return json.loads(out.read_text())


def test_a_layer_added_into_a_state_links_to_and_sits_among_its_layers(tmp_path, capsys):
    base, cfg = _base_state(tmp_path, capsys)
    state = _add_into(tmp_path, capsys, base, cfg)
    # placed after EM (the order's 'em', renamed by the config), not appended
    assert [layer["name"] for layer in state["layers"]] == ["EM", "s", "n", "x"]
    s = next(layer for layer in state["layers"] if layer["name"] == "s")
    assert s["linkedSegmentationGroup"] == "n"               # a layer of the --into state
    assert s["archived"] is True and s["visible"] is False


def test_replace_updates_a_layer_added_before_rather_than_adding_it_again(tmp_path, capsys):
    base, cfg = _base_state(tmp_path, capsys)
    once = _add_into(tmp_path, capsys, base, cfg)
    (tmp_path / "base.json").write_text(json.dumps(once))
    twice = _add_into(tmp_path, capsys, base, cfg, "--replace")
    assert [layer["name"] for layer in twice["layers"]] == ["EM", "s", "n", "x"]
    s = next(layer for layer in twice["layers"] if layer["name"] == "s")
    assert s["linkedSegmentationGroup"] == "n" and s["archived"] is True
    again = _add_into(tmp_path, capsys, base, cfg)      # without it: a second layer, renamed,
    # unordered
    assert [layer["name"] for layer in again["layers"]] == ["EM", "s", "n", "x", "s-2"]


# --------------------------------------------------------------------------- #
# a config's sections reach the --into state's own layers
# --------------------------------------------------------------------------- #
def _scene(tmp_path, capsys, base, toml, *extra) -> dict:
    cfg = tmp_path / "scene.toml"
    cfg.write_text(toml)
    out = tmp_path / "scene.json"
    assert cli.cmd_gen(cli._parse_args(["gen", "--into", str(base), "--config", str(cfg),
                                        "--format", "state", "--out", str(out),
                                        *extra])) == 0
    capsys.readouterr()
    return json.loads(out.read_text())


def _named(state) -> dict:
    return {layer["name"]: layer for layer in state["layers"]}


def test_a_scene_config_reaches_the_base_layers_by_their_paths(tmp_path, capsys):
    base, _ = _base_state(tmp_path, capsys)
    layers = _named(_scene(tmp_path, capsys, base, """
[layer.em]
hide = true
[layer.n]
silhouette = 3
archive = true
[layer.x]
name = "X"
"""))
    assert layers["EM"]["visible"] is False          # the layer the base shows as EM
    assert layers["n"]["meshSilhouetteRendering"] == 3.0 and layers["n"]["archived"] is True
    assert "x" not in layers and "X" in layers


def test_a_section_finds_a_layer_by_the_name_it_shows_when_no_path_matches(tmp_path, capsys):
    base, _ = _base_state(tmp_path, capsys)
    layers = _named(_scene(tmp_path, capsys, base, "[layer.EM]\nhide = true\n"))
    assert layers["EM"]["visible"] is False


def test_false_shows_and_restores_a_base_layer_and_a_flag_wins(tmp_path, capsys):
    base, _ = _base_state(tmp_path, capsys)
    off = _scene(tmp_path, capsys, base, "[layer.n]\nhide = true\narchive = true\n")
    (tmp_path / "base.json").write_text(json.dumps(off))
    on = _named(_scene(tmp_path, capsys, base, "[layer.n]\nhide = false\narchive = false\n"))
    assert "visible" not in on["n"] and "archived" not in on["n"]
    kept = _named(_scene(tmp_path, capsys, base, "[layer.n]\nhide = false\narchive = false\n",
                         "--hide", "n", "--archive", "n"))
    assert kept["n"]["visible"] is False and kept["n"]["archived"] is True


def test_a_base_states_own_config_changes_none_of_its_layers(tmp_path, capsys):
    base, cfg = _base_state(tmp_path, capsys)
    again = _scene(tmp_path, capsys, base, cfg.read_text())
    assert again["layers"] == json.loads(base.read_text())["layers"]


def test_a_scene_views_select_finds_a_base_layer_by_its_path(tmp_path, capsys):
    base, _ = _base_state(tmp_path, capsys)
    state = _scene(tmp_path, capsys, base, '[view]\nselect = "em"\nposition = [1, 2, 3]\n')
    assert state["selectedLayer"]["layer"] == "EM"
    assert state["position"] == [1.0, 2.0, 3.0]
    kept = _scene(tmp_path, capsys, base, '[view]\nselect = "em"\nposition = [1, 2, 3]\n',
                  "--keep-view")
    assert kept.get("position") == json.loads(base.read_text()).get("position")
    assert kept.get("selectedLayer") == json.loads(base.read_text()).get("selectedLayer")


def test_a_link_to_a_renamed_base_layer_names_it_as_shown(tmp_path, capsys):
    em = _volume(tmp_path, "em")
    n = _volume(tmp_path, "n", kind="segmentation", dtype="uint64")
    (tmp_path / "b.toml").write_text('[layer.n]\nname = "neurons"\n')
    base = tmp_path / "base.json"
    assert cli.cmd_gen(cli._parse_args(["gen", "--image", em, "--seg", n, "--config",
                                        str(tmp_path / "b.toml"), "--format", "state",
                                        "--out", str(base)])) == 0
    capsys.readouterr()
    s = _volume(tmp_path, "s", kind="segmentation", dtype="uint64")
    layers = _named(_scene(tmp_path, capsys, base, '[layer.s]\nlink = "n"\n', "--seg", s))
    assert layers["s"]["linkedSegmentationGroup"] == "neurons"
    assert layers["s"]["linkedSegmentationColorGroup"] == "neurons"


def test_an_image_shader_reaches_a_base_image_layer(tmp_path, capsys):
    base, _ = _base_state(tmp_path, capsys)
    layers = _named(_scene(tmp_path, capsys, base,
                           '[layer.em]\nshader = "probability"\ncolor = "#ffc04d"\n'))
    assert "#uicontrol" in layers["EM"]["shader"]
    assert "#ffc04d" in layers["EM"]["shaderControls"].values()


def test_all_segments_adds_a_base_layers_listed_ids_to_its_selection(tmp_path, capsys):
    from test_color_by import _props, _saved_state, _with_properties

    vol = _with_properties(tmp_path)
    saved = json.loads(open(_saved_state(tmp_path, vol)).read())
    saved["layers"][0]["segments"] = ["999"]          # "seg", reading volume "v"
    base = tmp_path / "base.json"
    base.write_text(json.dumps(saved))
    layers = _named(_scene(tmp_path, capsys, base, "[layer.v]\nall_segments = true\n"))
    assert layers["seg"]["segments"] == ["999", *(str(i) for i in _props()["ids"])]


def test_match_layers_prefers_one_path_then_falls_back_to_the_name():
    from neu_glance.config import match_layers

    syn = "precomputed://s3://b/synapses"
    layers = [{"name": "synapses", "source": syn}, {"name": "presyn", "source": syn},
              {"name": "EM", "source": {"url": "zarr://s3://b/em.zarr"}},
              {"name": "y", "source": "precomputed://s3://b/x"}]
    found = match_layers(["synapses", "presyn", "em.zarr", "x", "y", "z"], layers)
    assert {k: v["name"] for k, v in found.items()} == {
        "synapses": "synapses", "presyn": "presyn", "em.zarr": "EM", "x": "y", "y": "y"}


@pytest.mark.parametrize("doc, message", [
    ({"view": {"axis_lines": "no"}}, "true or false"),
    ({"view": {"order": "em"}}, "list of layer names"),
    ({"view": {"order": []}}, "list of layer names"),
    ({"view": {"order": ["em", "em"]}}, "twice"),
    ({"layer": {"a": {"archive": 1}}}, "true or false"),
])
def test_an_order_axis_lines_or_archive_neuroglancer_cannot_use_is_refused(doc, message):
    with pytest.raises(ConfigProblem, match=message):
        parse(doc)
