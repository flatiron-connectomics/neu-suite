"""Records written beside published data carry no server host and no local path."""

import json

from neu_vol import location
from neu_vol.ops import provenance

RECORD = {
    "destination": "s3://my-bucket/v1/rois/x",
    "source": {"source": "dvid", "url": "dvid://dvid.example.org:8000/abc123/labels",
               "server": "dvid.example.org:8000", "uuid": "abc123", "instance": "labels"},
    "spec": {"path": "/home/someone/code/configs/rois.toml", "sha256": "ff"},
    "hdf5": {"path": "/tmp/tmpq1/x.h5", "dataset": "/volumes/labels"},
    "command": "neu-vol convert /data/work/a.zarr s3://my-bucket/a",
    "rules": {"source": "configs/rules.py",
              "files": [{"path": "/home/someone/configs/rules.py",
                         "text": "# reads /data/x and https://example.org/y"}]},
    "link": "https://viewer.example.org/#!s3://my-bucket/state.json",
}


def test_publishable_drops_hosts_and_shortens_local_paths_to_their_last_component():
    out = provenance.publishable(RECORD)
    assert out["source"]["url"] == "dvid://<host>/abc123/labels"
    assert out["source"]["server"] == "<host>"
    assert out["spec"]["path"] == "rois.toml"
    assert out["hdf5"]["path"] == "x.h5"
    assert out["command"] == "neu-vol convert a.zarr s3://my-bucket/a"
    assert out["rules"]["files"][0]["path"] == "rules.py"
    assert out["link"] == "https://<host>/#!s3://my-bucket/state.json"
    # what says what was read, and what is not a location, stays
    for keep in (("destination",), ("source", "uuid"), ("source", "instance"),
                 ("spec", "sha256"), ("hdf5", "dataset"), ("rules", "source")):
        a, b = RECORD, out
        for key in keep:
            a, b = a[key], b[key]
        assert a == b, keep
    assert out["rules"]["files"][0]["text"] == RECORD["rules"]["files"][0]["text"]
    assert RECORD["source"]["server"] == "dvid.example.org:8000"     # a copy, not in place


def test_a_record_on_an_object_store_is_publishable_and_kept_whole_locally(
        tmp_path, monkeypatch):
    written = {}
    monkeypatch.setattr(location, "write_json",
                        lambda dst, obj, name: written.update({(dst, name): obj}))
    monkeypatch.setenv(location.PROGRESS_DIR_ENV, str(tmp_path))
    provenance.write("s3://my-bucket/v1/rois/x", RECORD, "rois.json")
    published = written[("s3://my-bucket/v1/rois/x", "rois.json")]
    text = json.dumps(published)       # a file's verbatim text keeps its example.org
    assert "dvid.example.org" not in text and "viewer.example.org" not in text
    assert "/home/" not in text
    kept = list(tmp_path.glob("x.*.rois.json"))
    assert len(kept) == 1 and json.loads(kept[0].read_text()) == RECORD


def test_a_local_record_is_written_whole(tmp_path):
    provenance.write(str(tmp_path / "v"), RECORD)
    assert location.read_json(str(tmp_path / "v"), provenance.FILENAME) == RECORD
