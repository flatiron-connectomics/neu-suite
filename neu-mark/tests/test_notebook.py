"""The interactive API: same fetches as `ops`, returning DataFrames and writing nothing."""

import numpy as np
import pandas as pd
import pytest

from conftest import KV_URL, SZ_URL, URL
from neu_mark import notebook as nb


def test_select_bodies_returns_a_frame_and_writes_nothing(tmp_path, dvid_server,
                                                         monkeypatch):
    monkeypatch.chdir(tmp_path)
    out = nb.select_bodies(URL, min_synapses=10)
    assert isinstance(out, pd.DataFrame)
    assert out["body"].tolist() == [1, 2, 3]
    assert list(out.columns) == ["body", "pre", "post", "syn"]
    # the whole point: nothing landed on disk
    assert list(tmp_path.iterdir()) == []


def test_points_returns_frames_and_writes_nothing(dvid_server, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    pts, rels = nb.points(URL, [1, 2])
    assert len(pts) == 2 and len(rels) == 3
    _pts, _rels, conns = nb.points(URL, [1, 2], connections=True)
    assert len(conns) == 2
    assert list(tmp_path.iterdir()) == []


def test_body_annotations_returns_one_row_per_body(dvid_server):
    out = nb.body_annotations(KV_URL, [1, 2])
    assert out["body"].tolist() == [1, 2]
    assert out.set_index("body").loc[1, "instance"] == "CAm(L)"


def test_synapse_counts_answers_for_a_given_list_ignoring_any_threshold(dvid_server):
    """select_bodies asks "which bodies are big"; this asks "how big are these"."""
    out = nb.synapse_counts(SZ_URL, [4]).set_index("body")
    assert out.loc[4, "syn"] == 5           # below every threshold, still reported


def test_synapse_counts_retries_a_transient_dvid_error(dvid_server, monkeypatch):
    """The same fetch as `segment-properties --counts`, retry included: a shared DVID
    answers 503 under load, and one should not fail a notebook call."""
    import neuclease.dvid.labelsz as ndsz

    import neu_vol.retry

    real, calls = ndsz.fetch_counts, {"n": 0}

    def flaky(*a, **k):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("503 Server Error: Service Unavailable for url: ...")
        return real(*a, **k)

    monkeypatch.setattr(ndsz, "fetch_counts", flaky)
    monkeypatch.setattr(neu_vol.retry.time, "sleep", lambda s: None)
    out = nb.synapse_counts(SZ_URL, [4]).set_index("body")
    assert out.loc[4, "syn"] == 5 and calls["n"] == 3     # one failure, then pre and post


# --------------------------------------------------------------------------- #
# accepting bodies in whatever form you have them
# --------------------------------------------------------------------------- #
def test_a_dataframe_is_looked_up_by_column(dvid_server):
    """So select_bodies() output feeds straight in with no ["body"] in between."""
    sel = nb.select_bodies(URL, min_synapses=10)
    assert nb.body_ids(sel) == [1, 2, 3]
    assert nb.body_ids(sel.head(2)) == [1, 2]


@pytest.mark.parametrize("given, expected", [
    (pd.Series([3, 1]), [3, 1]),
    ([2, 1], [2, 1]),
    (np.array([5, 6], dtype="uint64"), [5, 6]),
    ((7,), [7]),
])
def test_series_lists_and_arrays_all_work(given, expected):
    assert nb.body_ids(given) == expected


def test_a_frame_with_no_body_column_says_what_it_has():
    with pytest.raises(KeyError, match="no body column"):
        nb.body_ids(pd.DataFrame({"x": [1]}))


def test_a_path_is_read_through_the_body_list_reader(tmp_path):
    path = tmp_path / "b.csv"
    pd.DataFrame({"body": [9, 4]}).to_csv(path, index=False)
    assert nb.body_ids(str(path)) == [4, 9]


def test_body_annotations_without_a_list_explains_why(dvid_server):
    with pytest.raises(ValueError, match="cannot cheaply enumerate"):
        nb.body_annotations(KV_URL)


# --------------------------------------------------------------------------- #
# sources
# --------------------------------------------------------------------------- #
def test_a_source_pins_the_node_once_and_is_reused_not_reresolved(dvid_server):
    """So every later call reads the same version, not a branch that moves under you."""
    src = nb.source(URL, locked=True)
    assert src["uuid"] == "846e3a" and src["node"]["locked"] is True
    pts, _ = nb.points(src, [1])
    assert len(pts) == 1
    assert nb.source(src, locked=False)["uuid"] == "846e3a"


def test_the_kind_selects_which_validation_applies(dvid_server):
    assert nb.source(KV_URL, kind="bodies")["instance"] == "labels_annotations"
    assert nb.source(URL, kind="counts")["instance"] == "synapses_labelsz"
    with pytest.raises(ValueError, match="expected annotation"):
        nb.source(KV_URL, kind="points")
    with pytest.raises(ValueError, match="kind must be one of"):
        nb.source(URL, kind="sideways")


LIBRARY = ('[volume."fly/dvid-main"]\nkind = "segmentation"\n'
           'location = "dvid://dvid.example.org/93fdbc:main/labels"\n'
           '[volume."fly/seg"]\nkind = "segmentation"\nlocation = "s3://my-bucket/seg"\n')


def _library(tmp_path, text=LIBRARY):
    d = tmp_path / "configs" / "library"
    d.mkdir(parents=True)
    (d / "fly.toml").write_text(text)
    return d


def test_a_library_name_reads_the_instance_each_function_wants(dvid_server, tmp_path,
                                                              monkeypatch):
    monkeypatch.delenv("NEU_RECIPE_LIBRARY", raising=False)
    _library(tmp_path)
    monkeypatch.chdir(tmp_path)             # found by the upward search
    assert nb.source("fly/dvid-main")["instance"] == "synapses"
    assert nb.source("fly/dvid-main", kind="bodies")["instance"] == "labels_annotations"
    assert nb.source("fly/dvid-main", kind="counts")["instance"] == "synapses_labelsz"
    assert nb.body_annotations("fly/dvid-main", [1, 2])["body"].tolist() == [1, 2]


def test_an_entry_can_name_an_instance_the_convention_misses(tmp_path):
    from neu_mark.locate import dvid_url

    lib = _library(tmp_path, LIBRARY.replace(
        'labels"\n', 'labels"\ndvid_instances = { synapses = "syn2" }\n', 1))
    assert dvid_url("fly/dvid-main", "synapses", library=lib).endswith("/syn2")
    assert dvid_url("fly/dvid-main", "node", library=lib) == (
        "dvid://dvid.example.org/93fdbc:main")


def test_an_export_reads_its_node_and_a_non_dvid_volume_is_refused(tmp_path):
    from neu_mark.locate import dvid_url

    text = LIBRARY.replace('93fdbc:main/labels"', '846e3a/labels"') + 'export_of = "fly/dvid-main"\n'
    lib = _library(tmp_path, text)
    assert dvid_url("fly/seg", "annotations", library=lib) == (
        "dvid://dvid.example.org/846e3a/labels_annotations")
    lib2 = _library(tmp_path / "b")
    with pytest.raises(ValueError, match="not a DVID volume"):
        dvid_url("fly/seg", "synapses", library=lib2)


# --------------------------------------------------------------------------- #
# the lazy top-level exports
# --------------------------------------------------------------------------- #
def test_the_notebook_names_are_importable_from_the_package_root():
    import neu_mark

    for name in ("source", "select_bodies", "points", "body_annotations",
                 "synapse_counts", "body_ids", "rule", "RuleSet"):
        assert hasattr(neu_mark, name), name
        assert name in dir(neu_mark)


def test_importing_the_package_does_not_pull_pandas():
    """`neu-mark --help` reads __version__ from here, so it must not pay for pandas."""
    import subprocess
    import sys

    code = ("import sys, neu_mark; "
            "print('pandas' in sys.modules, 'neu_vol' in sys.modules)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.stdout.strip() == "False False", out.stdout + out.stderr


def test_an_unknown_attribute_still_raises_attribute_error():
    import neu_mark

    with pytest.raises(AttributeError, match="has no attribute 'nope'"):
        neu_mark.nope
