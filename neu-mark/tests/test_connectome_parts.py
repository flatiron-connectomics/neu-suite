"""A connectome read from a DVID node is what reading back the volume published from that
node gives: `connectome_parts` builds the synapse source and segment properties in memory,
and they must equal what neu-vol reads from the ones `annotation-source` and
`segment-properties` write, from the same fetches."""

import numpy as np
import pandas as pd
import pytest

from neu_mark import annsource, io, notebook, ops, tables
from neu_mark import dvid as ann_dvid
from neu_vol import annotations as ann
from neu_vol.location import write_json
from neu_vol.segment_properties import segment_properties_frame

NODE = "dvid://dvid.example.org/abc123"
NODES = [10, 20]                 # 30 has synapses but is not a node
LISTED = [10]
VOXEL = [8.0, 8.0, 8.0]

#: (T-bar xyz, its body, its conf or None, [(PSD xyz, its body, its conf or None)])
SYNAPSES = [
    ((100, 100, 100), 10, 0.9, [((110, 100, 100), 20, 0.8), ((120, 100, 100), 30, 0.7),
                                ((130, 100, 100), 0, 0.6)]),      # 0: on background
    ((200, 200, 200), 20, None, [((210, 200, 200), 10, 0.5)]),    # an unscored T-bar
    ((300, 300, 300), 10, 0.4, [((310, 300, 300), 20, None)]),
]

SPEC = ('[[layer]]\nname = "parts"\ntree = "parts"\n'
        '[neuropils]\n"OL(L)" = ["ME(L)", "LO(L)"]\n"CX" = ["CBL_EB"]\n'
        '[ids]\n"OL(L)" = 1\n"ME(L)" = 2\n"LO(L)" = 3\n"CX" = 4\n"CBL_EB" = 5\n')

RULES = '''
from neu_mark import rule

LABEL = "instance"


@rule(needs=("instance",), prefix="side")
def side(r):
    """the side the cell body is on"""
    name = r["instance"] or ""
    return "L" if name.endswith("(L)") else "R" if name.endswith("(R)") else None


@rule(needs=("synapse_neuropils_top",), prefix="region")
def region(r):
    """the neuropil holding most of the cell's synapses"""
    shares = (r["synapse_neuropils_top"] or {}).get("all")
    return next(iter(shares), None) if shares else None


@rule(needs=("instance",), tag=False)
def category(r):
    """what kind of body, for the inclusion criteria"""
    name = r["instance"]
    if not name:
        return "unnamed"
    if name == "fragment":
        return "noise"
    return "type_fragments" if name.endswith("_fragment") else "non_fragments"
'''

#: Like the skeletons list: a named non-fragment always, a fragment only when it is big and
#: connected enough, never noise or an unnamed body.
CRITERIA = '''
[connectome]
non_fragments = "all"
type_fragments = "conditional"
noise = "none"
unnamed = "none"
necessary_conditions = []
sufficient_conditions = ["connected"]

[connectome.conditions]
connected = {{ size = 100, pairs = {pairs} }}
'''

#: Every body annotation record on the node, as `fetch_all_body_annotations` gives them.
RECORDS = {"10": {"instance": "Tm1(L)"}, "20": {"instance": "T4a(R)"},
           "30": {"instance": "ME_fragment"}, "40": {"instance": "fragment"},
           "50": {"status": "Anchor"}}


def _elements():
    elements, bodies = [], {}
    for tbar, tbar_body, tbar_conf, psds in SYNAPSES:
        bodies[tbar] = tbar_body
        elements.append({"Pos": list(tbar), "Kind": "PreSyn",
                         "Prop": {} if tbar_conf is None else {"conf": str(tbar_conf)},
                         "Rels": [{"Rel": "PreSynTo", "To": list(p)} for p, _, _ in psds]})
        for psd, psd_body, psd_conf in psds:
            bodies[psd] = psd_body
            elements.append({"Pos": list(psd), "Kind": "PostSyn",
                             "Prop": {} if psd_conf is None else {"conf": str(psd_conf)},
                             "Rels": [{"Rel": "PostSynTo", "To": list(tbar)}]})
    return elements, bodies


def _fetch_all_points(source, *, threads=8):
    elements, bodies = _elements()
    points, rels = tables.elements_to_frames(elements, 0)
    points["body"] = [bodies[(x, y, z)] for x, y, z in zip(points["x"], points["y"],
                                                          points["z"])]
    return tables.complete_tables(points, rels)


def _label_point_rois(source, points, rois, **kw):
    out = points.reset_index(drop=True).copy()
    out["roi"] = pd.Series([("ME(L)" if x < 150 else "LO(L)" if x < 250 else None)
                            for x in out["x"]], dtype="string")
    return {"points": out, "rois": list(rois), "labeled": int(out["roi"].notna().sum()),
            "unlabeled": int(out["roi"].isna().sum()), "ambiguous": 0}


def _body_annotations(source, bodies):
    names = {int(b): r["instance"] for b, r in RECORDS.items() if "instance" in r}
    frame = pd.DataFrame({"body": pd.Series([b for b in bodies if b in names],
                                            dtype="uint64")})
    frame["instance"] = pd.Series([names[int(b)] for b in frame["body"]], dtype="string")
    return {"bodies": frame, "requested": len(bodies), "found": len(frame)}


def _counts(source, bodies):
    pre = {10: 3, 20: 1, 30: 0}
    post = {10: 1, 20: 2, 30: 1}
    return pd.DataFrame({"body": pd.Series(bodies, dtype="uint64"),
                         "pre": [pre.get(int(b), 0) for b in bodies],
                         "post": [post.get(int(b), 0) for b in bodies],
                         "syn": [pre.get(int(b), 0) + post.get(int(b), 0) for b in bodies]})


@pytest.fixture
def fake_node(monkeypatch, tmp_path):
    """DVID replaced by the fixtures above; returns the ROI spec and rules module paths."""
    def opened(spec, **kw):
        return {**spec, "uuid": "abc123"}

    for name in ("open_points_source", "open_bodies_source", "open_counts_source"):
        monkeypatch.setattr(ann_dvid, name, opened)
    monkeypatch.setattr(ann_dvid, "fetch_all_points", _fetch_all_points)
    monkeypatch.setattr(ann_dvid, "label_point_rois", _label_point_rois)
    monkeypatch.setattr(ann_dvid, "fetch_body_annotations", _body_annotations)
    monkeypatch.setattr(ann_dvid, "fetch_synapse_counts_for", _counts)
    monkeypatch.setattr(ann_dvid, "fetch_all_body_annotations",
                        lambda source, **kw: {"records": RECORDS})
    monkeypatch.setattr(ann_dvid, "fetch_voxel_counts",
                        lambda source, bodies, **kw: {int(b): 500 for b in bodies})
    monkeypatch.setattr(ann_dvid, "node_record",
                        lambda source, **extra: {"server": source["server"],
                                                 "uuid": source["uuid"]})
    # The publishing ops' provenance asks DVID about the node; it is not under test.
    monkeypatch.setattr(ops, "_record", lambda source, dst, *, run: {"run": run})
    spec, rules = tmp_path / "rois.toml", tmp_path / "wasp_rules.py"
    spec.write_text(SPEC)
    rules.write_text(RULES)
    return str(spec), str(rules)


def _parts(spec, rules):
    return notebook.connectome_parts(NODE, NODES, rules=rules, roi_spec=spec,
                                     roi_layer="parts", listed=LISTED, voxel_size_xyz=VOXEL)


def _publish(tmp_path, spec, rules):
    """The volume the recipe's synapses, synapse-source and seg-props steps would write."""
    from neu_mark import roi_layers

    vol = str(tmp_path / "vol")
    write_json(vol, {"@type": "neuroglancer_multiscale_volume", "type": "segmentation",
                     "data_type": "uint64", "num_channels": 1, "scales": []}, "info")
    fetched = _fetch_all_points(None)
    rois = roi_layers.layer_rois(roi_layers.load_spec(spec), "parts")
    points = _label_point_rois(None, fetched["points"], rois)["points"]
    syn_tables = str(tmp_path / "syn_tables")
    io.write_table(points, syn_tables, "points")
    ops.annotation_source(f"{vol}/synapses", connections=fetched["connections"],
                          points=points, voxel_size_xyz=VOXEL, roi_spec=spec,
                          listed=LISTED)
    source = {"backend": "dvid", "server": "dvid.example.org", "uuid": "abc123"}
    ops.segment_properties({**source, "instance": "labels_annotations"}, vol, NODES,
                           counts_source={**source, "instance": "synapses_labelsz"},
                           synapses=syn_tables, roi_spec=spec, rules_path=rules)
    return vol


def _sorted(read):
    order = np.argsort(read["ids"])
    rels = {}
    for name, (offsets, segments) in read["relationships"].items():
        offsets = np.asarray(offsets, dtype=np.int64)
        rels[name] = [segments[offsets[i]:offsets[i + 1]].tolist() for i in order]
    return {"ids": read["ids"][order], "geometry": read["geometry"][order],
            "values": {k: np.asarray(v)[order] for k, v in read["values"].items()},
            "relationships": rels}


def test_the_lines_are_what_the_published_source_reads_back_as(fake_node, tmp_path):
    spec, rules = fake_node
    parts = _parts(spec, rules)
    vol = _publish(tmp_path, spec, rules)
    info = ann.read_info(f"{vol}/synapses")
    published = _sorted(ann.read_all(f"{vol}/synapses", info=info))
    mine = _sorted(parts["read"])

    assert parts["info"]["properties"] == info["properties"]
    assert parts["info"]["dimensions"] == info["dimensions"]
    assert [r["id"] for r in parts["info"]["relationships"]] == \
        [r["id"] for r in info["relationships"]]
    np.testing.assert_array_equal(mine["ids"], published["ids"])
    np.testing.assert_array_equal(mine["geometry"], published["geometry"])
    assert mine["values"].keys() == published["values"].keys()
    assert {"roi", "neuropil", "pre_listed", "conf_pre"} <= set(published["values"])
    for name, values in published["values"].items():
        np.testing.assert_array_equal(mine["values"][name], values, err_msg=name)
    assert mine["relationships"] == published["relationships"]
    assert len(mine["ids"]) == 5 and [] in mine["relationships"]["body_post"], \
        "the background PSD's line is kept, with no post body"


def test_the_nodes_are_the_published_segment_properties(fake_node, tmp_path):
    spec, rules = fake_node
    parts = _parts(spec, rules)
    published = segment_properties_frame(_publish(tmp_path, spec, rules))
    pd.testing.assert_frame_equal(parts["nodes"], published)
    assert parts["nodes"].loc[np.uint64(10), "tag:region"] == "OL(L)", "rules saw the ROIs"


def test_the_meta_names_the_node_and_what_was_read(fake_node):
    spec, rules = fake_node
    meta = _parts(spec, rules)["meta"]
    assert meta["dvid"]["uuid"] == "abc123"
    assert meta["voxel_size_nm"] == VOXEL and meta["bodies"] == 2
    assert meta["rois"]["layer"] == "parts"
    assert meta["rules"]["source"].endswith("wasp_rules.py")


def test_a_connectome_from_the_node_equals_one_from_its_volume(fake_node, tmp_path):
    neuplex = pytest.importorskip("neuplex")
    spec, rules = fake_node
    parts = _parts(spec, rules)
    from_node = neuplex.Connectome.from_parts(parts["nodes"], parts["read"], parts["info"])
    from_volume = neuplex.Connectome.from_volume(_publish(tmp_path, spec, rules))

    pd.testing.assert_frame_equal(from_node.nodes, from_volume.nodes)
    assert (from_node.weights != from_volume.weights).nnz == 0

    def by_id(cx):
        return cx.synapses.sort_values("id").reset_index(drop=True)

    pd.testing.assert_frame_equal(by_id(from_node), by_id(from_volume))
    assert from_node.weight(10, 20) == 2 and from_node.weight(20, 10) == 1


def test_a_node_url_must_name_a_node_not_an_instance():
    with pytest.raises(ValueError, match="not a node URL"):
        notebook._instance_url(f"{NODE}/synapses", "synapses", None)
    assert notebook._instance_url(NODE, "counts", None) == f"{NODE}/synapses_labelsz"
    assert notebook._instance_url(NODE, "node", None) == NODE


@pytest.mark.parametrize("pairs, nodes", [(2, {10, 20}), (1, {10, 20, 30})],
                         ids=["fragment-too-small", "fragment-connected-enough"])
def test_nodes_by_criteria_take_named_bodies_and_fragments_that_qualify(
        fake_node, tmp_path, pairs, nodes):
    _, rules = fake_node
    criteria = tmp_path / "criteria.toml"
    criteria.write_text(CRITERIA.format(pairs=pairs))
    parts = notebook.connectome_parts(NODE, criteria=str(criteria), criteria_list="connectome",
                                      rules=rules, voxel_size_xyz=VOXEL)
    assert set(parts["nodes"].index.astype(int)) == nodes, "never noise (40) or unnamed (50)"
    by_category = parts["meta"]["selection"]["by_category"]
    assert by_category["type_fragments"]["included"] == len(nodes) - 2
    assert parts["meta"]["selection"]["criteria"]["list"] == "connectome"


def test_criteria_name_a_list_and_need_rules(fake_node, tmp_path):
    _, rules = fake_node
    criteria = tmp_path / "criteria.toml"
    criteria.write_text(CRITERIA.format(pairs=1))
    with pytest.raises(ValueError, match="bodies, or as criteria"):
        notebook.connectome_parts(NODE, NODES, criteria=str(criteria),
                                  criteria_list="connectome", rules=rules)
    with pytest.raises(ValueError, match="needs rules"):
        notebook.connectome_parts(NODE, criteria=str(criteria), criteria_list="connectome")
    with pytest.raises(ValueError, match="no list 'skeletons'"):
        notebook.connectome_parts(NODE, criteria=str(criteria), criteria_list="skeletons",
                                  rules=rules)


def test_roi_spec_and_layer_go_together(fake_node):
    spec, _ = fake_node
    with pytest.raises(ValueError, match="go together"):
        notebook.connectome_parts(NODE, NODES, roi_spec=spec, voxel_size_xyz=VOXEL)
