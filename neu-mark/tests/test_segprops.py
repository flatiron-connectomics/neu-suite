"""Building the neuroglancer segment_properties document.

The format allows one `tags` property, tag values as increasing indices, no spaces, and
matches case-insensitively. A document can satisfy all that and still be wrong in ways only
a viewer shows, so what is testable is pinned here.
"""

import re

import pandas as pd
import pytest

import wasp_fixture
from neu_mark import rule, segprops
from neu_mark.rules import RuleSet

BODIES = pd.DataFrame({
    "body": pd.Series([1, 2, 3, 4, 5, 6, 7], dtype="uint64"),
    "instance": pd.Series(["Tm2_A2(L)", "VLNP(R)_fragment", "LN_C5(L)_NCL",
                           "PGNG_CV", "irrelevant", "glia", None], dtype="string"),
    "type": pd.Series(["Tm2", None, "LN", None, None, None, None], dtype="string"),
})

COUNTS = pd.DataFrame({
    "body": pd.Series([1, 2, 3, 4, 6, 7], dtype="uint64"),
    "pre": [10, 0, 5, 1, 0, 0], "post": [90, 3, 20, 2, 1, 0],
    "syn": [100, 3, 25, 3, 1, 0],
})


#: A dataset's rules module, as `--rules` would load it (tests/wasp_fixture.py).
WASP = RuleSet(wasp_fixture.RULES, label=wasp_fixture.LABEL)


def _build(frame, rules=(), **kw):
    """`build` with the wasp module, plus ``rules`` overriding it by name."""
    return segprops.build(frame, rules=WASP.override(rules) if rules else WASP, **kw)


def _built(rules=(), **kw):
    return _build(BODIES, rules, **kw)


def _props(info):
    return {p["id"]: p for p in info["inline"]["properties"]}


def _labels(info):
    label = next(p for p in info["inline"]["properties"] if p["type"] == "label")
    return dict(zip(info["inline"]["ids"], label["values"]))


def _tags_of(result, body):
    tags = _props(result["info"])["tags"]
    i = result["info"]["inline"]["ids"].index(str(body))
    return {tags["tags"][j] for j in tags["values"][i]}


# --------------------------------------------------------------------------- #
# the pd.NA trap
# --------------------------------------------------------------------------- #
def test_a_missing_type_produces_no_type_tag():
    """`str(pd.NA)` is the truthy "<NA>"; a hand-rolled check once tagged every body
    `type-<na>`, reading as full coverage of a field populated on 5%."""
    result = _built()
    tags = _props(result["info"])["tags"]["tags"]
    assert not [t for t in tags if "na" == t or "<na>" in t or "nan" in t]
    assert "type:Tm2" in tags and "type:LN" in tags
    assert sum(1 for t in tags if t.startswith("type:")) == 2
    assert result["report"]["coverage"]["type"]["bodies"] == 2


@pytest.mark.parametrize("missing", [pd.NA, None, float("nan"), "   "])
def test_normalize_tag_handles_every_flavour_of_missing(missing):
    assert segprops.normalize_tag(missing) is None


# --------------------------------------------------------------------------- #
# what the format requires
# --------------------------------------------------------------------------- #
def _check_property_counts(info):
    props = info["inline"]["properties"]
    for kind in ("label", "tags", "description"):
        assert sum(1 for p in props if p["type"] == kind) <= 1, kind


def _check_tag_values(info):
    tags = _props(info)["tags"]
    for row in tags["values"]:
        assert all(isinstance(i, int) for i in row)
        assert row == sorted(row) and len(row) == len(set(row))
        assert all(0 <= i < len(tags["tags"]) for i in row)


def _check_tags_property(info):
    tags = _props(info)["tags"]
    assert len(tags["tag_descriptions"]) == len(tags["tags"])
    assert "description" not in tags              # forbidden on `tags`, allowed elsewhere
    assert all(" " not in t and not t.startswith("#") for t in tags["tags"])


def _check_ids(info):
    assert all(isinstance(i, str) and i.isdigit() for i in info["inline"]["ids"])


def _check_at_type(info):
    from neu_vol.ops.subresources import SUBRESOURCE_TYPES

    assert info["@type"] == SUBRESOURCE_TYPES["segment_properties"]


@pytest.mark.parametrize("check", [_check_property_counts, _check_tag_values,
                                   _check_tags_property, _check_ids, _check_at_type])
def test_the_document_satisfies_the_format(check):
    check(_built()["info"])


def test_tag_case_is_preserved_and_collisions_are_reported_not_folded():
    """Matching is case-insensitive, so two tags differing in case are one viewer chip.
    Folding would be lossy; the collisions are reported instead."""
    tags = _props(_built()["info"])["tags"]["tags"]
    assert "type:Tm2" in tags
    assert segprops.case_collisions(["type:Tm2", "type:TM2", "side:L"]) == {
        "type:tm2": ["type:Tm2", "type:TM2"]}
    assert segprops.case_collisions(["type:Tm2", "side:L"]) == {}


def test_the_vocabulary_is_in_rule_order_then_flags_and_sorted_naturally_within():
    """The viewer lists tags in vocabulary order, so a rules module's declaration order is
    the order its facets are listed in; digits compare as numbers."""
    @rule(prefix="col", multi=True)
    def col(r):
        return {1: ["A10", "A2"], 2: ["b1"], 3: ["A1"]}.get(int(r["body"]), [])

    result = _built(rules=[col])
    vocab = _props(result["info"])["tags"]["tags"]
    facets = list(dict.fromkeys(t.split(":", 1)[0] if ":" in t else "" for t in vocab))
    assert facets == ["side", "type", "col", ""]     # builtins, then the module's, then flags
    cols = [t for t in vocab if t.startswith("col:")]
    assert cols == ["col:A1", "col:A2", "col:A10", "col:b1"]
    flags = [t for t in vocab if ":" not in t]
    assert flags == sorted(flags, key=segprops.natural_key)
    assert {"col:A2", "col:A10"} <= _tags_of(result, 1)
    assert "col:b1" in _tags_of(result, 2) and "col:A1" in _tags_of(result, 3)


def test_facet_tags_use_a_colon_and_flags_stay_bare():
    """With a hyphen, a facet value is indistinguishable from a standalone flag."""
    tags = _props(_built()["info"])["tags"]["tags"]
    assert {t.split(":", 1)[0] for t in tags if ":" in t} == {"side", "type"}
    for flag in ("fragment", "truncated", "nucleated", "cervical", "glia"):
        assert all(":" not in t for t in tags if t == flag)


# --------------------------------------------------------------------------- #
# facets
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("body, label", [("1", "Tm2_A2(L)"), ("3", "LN_C5(L)_NCL"),
                                         ("7", "7")])
def test_the_label_is_the_raw_instance_string_or_the_id(body, label):
    """A blank label would be indistinguishable from a missing property in the viewer."""
    assert _labels(_built()["info"])[body] == label


@pytest.mark.parametrize("body, expected", [
    (1, {"type:Tm2", "side:L"}),
    (2, {"side:R", "fragment"}),
    (3, {"type:LN", "side:L", "nucleated"}),
    (4, {"cervical"}),
    (6, {"glia"}),                                 # glia are kept and tagged by default
])
def test_each_facet_lands_on_the_right_body(body, expected):
    assert _tags_of(_built(), body) == expected


@pytest.mark.parametrize("instance, label, expected", [
    ("Tm(R)_truncated?", "Tm(R)_truncated", {"side:R", "truncated"}),   # doubt mark dropped
    ("DPM-like(L)", "DPM-like(L)", {"side:L"}),                         # -like is not a tag
])
def test_instance_suffixes(instance, label, expected):
    frame = pd.DataFrame({"body": pd.Series([1], dtype="uint64"), "instance": [instance]})
    result = _build(frame)
    assert _props(result["info"])["instance"]["values"] == [label]
    assert _tags_of(result, 1) == expected


def test_no_builtin_parses_a_column_out_of_the_instance():
    """Which part of a name is a column is dataset knowledge, so it lives in a rules module."""
    result = _built()
    assert not [t for t in _props(result["info"])["tags"]["tags"] if t.startswith("col")]
    assert "column" not in result["report"]["coverage"]


def test_noise_is_excluded_entirely_not_merely_untagged():
    result = _built()
    assert "5" not in result["info"]["inline"]["ids"]        # 'irrelevant'
    assert result["report"]["excluded"]["irrelevant"] == 1


def test_everything_excluded_is_an_error_not_an_empty_document():
    frame = pd.DataFrame({"body": pd.Series([1], dtype="uint64"), "instance": ["irrelevant"]})
    with pytest.raises(ValueError, match="every body was excluded"):
        _build(frame)


# --------------------------------------------------------------------------- #
# numbers
# --------------------------------------------------------------------------- #
def test_numbers_are_uint32_because_float32_would_round_them():
    """float32 is exact only to 2^24, and real bodies reach 86 million voxels."""
    info = _built(counts=COUNTS, sizes={1: 86_315_764, 2: 4_510_070})["info"]
    for name in ("pre", "post", "syn", "voxels"):
        p = _props(info)[name]
        assert p["type"] == "number" and p["data_type"] == "uint32", name
    assert dict(zip(info["inline"]["ids"], _props(info)["voxels"]["values"]))["1"] == 86_315_764


def test_number_values_are_parallel_to_ids():
    info = _built(counts=COUNTS)["info"]
    ids, pre = info["inline"]["ids"], _props(info)["pre"]["values"]
    assert len(pre) == len(ids)
    assert dict(zip(ids, pre))["1"] == 10 and dict(zip(ids, pre))["3"] == 5

    partial = _built(counts=COUNTS.iloc[:1])["info"]            # missing bodies get zero
    assert len(_props(partial)["pre"]["values"]) == len(partial["inline"]["ids"])


def test_numbers_are_omitted_when_not_supplied():
    assert [p["id"] for p in _built()["info"]["inline"]["properties"]] == ["instance", "tags"]


# --------------------------------------------------------------------------- #
# writing
# --------------------------------------------------------------------------- #
def test_it_writes_where_the_info_key_will_point(tmp_path):
    from neu_vol.location import read_json

    dst = str(tmp_path / "vol")
    assert segprops.write(dst, _built()["info"]) == "segment_properties/info"
    assert read_json(dst, "segment_properties", "info")["@type"] == segprops.AT_TYPE


def test_the_module_never_opens_a_file_directly():
    """Every write goes through `location`, or an s3 destination silently writes nothing."""
    import ast
    import inspect

    tree = ast.parse(inspect.getsource(segprops))
    called = {n.func.id for n in ast.walk(tree)
              if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
    assert "open" not in called


# --------------------------------------------------------------------------- #
# rules: adding, overriding, replacing
# --------------------------------------------------------------------------- #
def test_a_rule_is_added_alongside_the_modules_own():
    @rule(multi=True)
    def column(r):
        """optic lobe column"""
        return re.findall(r"_([A-Z]\d+)(?=$|[_(])", r["instance"] or "")

    result = _build(BODIES, rules=[column])
    assert _tags_of(result, 1) == {"type:Tm2", "side:L", "column:A2"}
    assert "side" in result["report"]["coverage"]


def test_a_rule_overrides_one_of_the_same_name_and_keeps_its_position():
    @rule
    def side(r):
        """hemisphere, lowercased"""
        m = re.search(r"\((L|R)\)", r["instance"] or "")
        return m.group(1).lower() if m else None

    result = _build(BODIES, rules=[side])
    assert _tags_of(result, 1) == {"type:Tm2", "side:l"}
    names = result["report"]["rules"]["names"]
    assert names.index("side") == 1 and names.count("side") == 1


def test_without_rules_there_are_no_tags_and_nothing_is_excluded():
    """Nothing is built in: another dataset's vocabulary would mint plausible tags that
    fire on almost nothing."""
    result = segprops.build(BODIES, counts=COUNTS)
    assert result["report"]["rules"]["names"] == [] and result["report"]["tags"] == 0
    assert result["report"]["excluded"] == {}
    assert [p["id"] for p in result["info"]["inline"]["properties"]] == ["pre", "post", "syn"]
    assert "rules: none" in "\n".join(segprops.format_report(result["report"]))


def test_the_label_column_comes_from_the_rules_or_is_named():
    """The module's LABEL labels the segments; `label=` overrides it; with neither there
    is no label property and the viewer shows ids."""
    assert _labels(_built()["info"])["1"] == "Tm2_A2(L)"
    by_type = _built(label="type")["info"]
    assert _props(by_type)["type"]["type"] == "label"
    assert _labels(by_type)["1"] == "Tm2" and _labels(by_type)["2"] == "2"
    unlabelled = segprops.build(BODIES, rules=wasp_fixture.RULES)
    assert "label" not in {p["type"] for p in unlabelled["info"]["inline"]["properties"]}
    assert unlabelled["report"]["label"] is None


def test_a_rule_without_needs_reads_the_label_column():
    """The records' name field need not be called `instance`."""
    @rule
    def first(r):
        """first letter of the name"""
        return (r["name"] or "")[:1] or None

    renamed = BODIES.rename(columns={"instance": "name"})
    result = segprops.build(renamed, rules=[first], label="name")
    assert "first:T" in _tags_of(result, 1)
    assert _labels(result["info"])["1"] == "Tm2_A2(L)"
    assert result["report"]["absent_columns"] == []


def test_the_prefix_colon_is_added_once_however_the_rule_spells_it():
    @rule(prefix="col:", name="col")
    def col(r):
        """column"""
        return "A2" if "A2" in (r["instance"] or "") else None

    assert "col:A2" in _tags_of(_build(BODIES, rules=[col]), 1)


def test_a_drop_rule_excludes_the_body_and_counts_its_reason():
    @rule(drop=True)
    def tiny(r):
        """bodies the dataset marks as specks"""
        return "speck" if "PGNG" in (r["instance"] or "") else None

    result = _build(BODIES, rules=[tiny])
    assert "4" not in result["info"]["inline"]["ids"]
    assert result["report"]["excluded"]["speck"] == 1
    assert result["report"]["coverage"]["tiny"]["kind"] == "drop"


def test_a_dropped_body_never_runs_the_tag_rules():
    """Otherwise coverage would be counted against the wrong denominator."""
    seen = []

    @rule
    def watcher(r):
        """records which bodies reached the tag rules"""
        seen.append(r["instance"])
        return None

    _build(BODIES, rules=[watcher])
    assert "irrelevant" not in seen and "Tm2_A2(L)" in seen


def test_drop_turns_a_named_rule_into_a_drop():
    kept, dropped = _built(), _built(drop=["glia"])
    assert kept["report"]["coverage"]["glia"]["kind"] == "tag"
    assert dropped["report"]["coverage"]["glia"]["kind"] == "drop"
    assert dropped["report"]["excluded"]["glia"] == 1
    assert "6" not in dropped["info"]["inline"]["ids"]


def test_drop_uses_the_modules_own_definition():
    """A dataset that spells glia differently redefines the rule."""
    @rule(prefix="")
    def glia(r):
        """glia, as this dataset spells it"""
        return "glia" if "PGNG" in (r["instance"] or "") else None

    dropped = _build(BODIES, rules=[glia], drop=["glia"])
    assert "4" not in dropped["info"]["inline"]["ids"]
    assert "6" in dropped["info"]["inline"]["ids"]


# --------------------------------------------------------------------------- #
# the reserved rules, and tag=False
# --------------------------------------------------------------------------- #
def test_a_label_rule_names_the_segments():
    @rule(name="label", tag=False)
    def label(r):
        """the name a viewer shows"""
        return (r["type"] or None) and f"cell {r['type']}"

    labels = _labels(_build(BODIES, rules=[label])["info"])
    assert labels["1"] == "cell Tm2"
    assert labels["2"] == "VLNP(R)_fragment"      # falls back to the instance...
    assert labels["7"] == "7"                     # ...and then to the id


def test_a_label_keeps_its_spaces_because_it_is_not_a_tag():
    @rule(name="label", tag=False)
    def label(r):
        """the name a viewer shows"""
        return "LC10 anterior"

    info = _build(BODIES, rules=[label])["info"]
    assert _props(info)["instance"]["values"][0] == "LC10 anterior"


def test_a_tagged_rule_named_label_is_refused():
    with pytest.raises(ValueError, match="reserved"):
        @rule(name="label")
        def label(r):
            """oops"""
            return "x"


def test_a_quiet_rule_is_reported_and_tabled_but_not_in_the_document():
    """`tag=False` keeps a value out of the viewer's tag list (a cell type with hundreds of
    values, say) while the table still carries it."""
    @rule(tag=False)
    def depth(r):
        """soma depth, one day a number property"""
        return 7 if "(L)" in (r["instance"] or "") else None

    result = _build(BODIES, rules=[depth], table=True)
    assert result["report"]["coverage"]["depth"] == {
        "bodies": 2, "fraction": 2 / 6, "distinct": 1, "kind": "property",
        "description": "soma depth, one day a number property"}
    assert not [t for t in _props(result["info"])["tags"]["tags"] if "depth" in t]
    assert [p["id"] for p in result["info"]["inline"]["properties"]] == ["instance", "tags"]
    t = result["table"].set_index("body")
    assert t.loc[1, "depth"] == 7 and t.loc[2, "depth"] is None
    assert t.loc[5, "depth"] is None                 # excluded bodies get no value


def test_a_published_rule_is_a_string_property_and_still_not_a_tag():
    @rule(tag=False, publish=True, needs=["type"])
    def cell_type(r):
        """the curated type"""
        return r["type"] or None

    result = _build(BODIES, rules=[cell_type], table=True)
    prop = _props(result["info"])["cell_type"]
    assert prop == {"id": "cell_type", "type": "string", "description": "the curated type",
                    "values": ["Tm2", "", "LN", "", "", ""]}
    assert result["info"]["inline"]["ids"] == ["1", "2", "3", "4", "6", "7"]
    assert not [t for t in _props(result["info"])["tags"]["tags"] if "cell_type" in t]
    assert result["report"]["strings"] == ["cell_type"]
    assert result["report"]["coverage"]["cell_type"]["kind"] == "string"
    assert result["table"].set_index("body").loc[1, "cell_type"] == "Tm2"


@pytest.mark.parametrize("kw", [{"tag": True}, {"tag": False, "multi": True},
                                {"tag": False, "drop": True},
                                {"tag": False, "name": "label"}])
def test_publish_needs_a_single_valued_untagged_rule(kw):
    with pytest.raises(ValueError, match="publish=True"):
        rule(lambda r: None, publish=True, **kw)


def test_a_published_rule_may_not_take_another_propertys_id():
    @rule(tag=False, publish=True, name="syn")
    def syn(r):
        """clashes with the synapse count"""
        return "x"

    with pytest.raises(ValueError, match="used twice"):
        _build(BODIES, rules=[syn], counts=COUNTS)


def _type_length(*, missing=None):
    @rule(tag=False, publish="number", needs=["type"], missing=missing)
    def type_length(r):
        """characters in the curated type"""
        return len(r["type"]) if r["type"] else None

    return type_length


def test_a_number_rule_is_a_float32_number_property_with_its_missing_value():
    result = _build(BODIES, rules=[_type_length(missing=-1)], table=True)
    prop = _props(result["info"])["type_length"]
    assert prop == {"id": "type_length", "type": "number", "data_type": "float32",
                    "description": "characters in the curated type",
                    "values": [3.0, -1.0, 2.0, -1.0, -1.0, -1.0]}
    assert "type_length" in result["report"]["numbers"]
    assert "type_length" not in result["report"]["strings"]
    assert result["report"]["coverage"]["type_length"]["kind"] == "number"
    # The table keeps what the rule returned; the stand-in is the document's alone.
    table = result["table"].set_index("body")
    assert table.loc[1, "type_length"] == 3 and table.loc[2, "type_length"] is None


def test_a_number_rule_without_missing_refuses_a_segment_it_gives_no_value():
    with pytest.raises(ValueError, match=r"'type_length'.*4 of 6 segments, e\.g\. 2, 4"):
        _build(BODIES, rules=[_type_length()])


def test_a_number_rule_returning_nan_counts_as_giving_no_value():
    @rule(tag=False, publish="number", missing=0)
    def weight(r):
        """nan where the type is unknown"""
        return 1.5 if r["type"] else float("nan")

    values = _props(_build(BODIES, rules=[weight])["info"])["weight"]["values"]
    assert values == [1.5, 0.0, 1.5, 0.0, 0.0, 0.0]


@pytest.mark.parametrize("value", ["3", True, float("inf")])
def test_a_number_rule_refuses_a_value_that_is_not_a_finite_number(value):
    @rule(tag=False, publish="number", missing=0)
    def bad(r):
        """not a number"""
        return value

    with pytest.raises(ValueError, match=r"rule 'bad' for body 1"):
        _build(BODIES, rules=[bad])


@pytest.mark.parametrize("kw, match", [
    ({"publish": "numbers"}, "publish must be"),
    ({"publish": "number", "tag": True}, "publish='number'"),
    ({"publish": True, "missing": 0}, "needs publish='number'"),
    ({"missing": 0}, "needs publish='number'"),
    ({"publish": "number", "missing": float("nan")}, "must be finite"),
    ({"publish": "number", "missing": "0"}, "must be a number"),
])
def test_publish_and_missing_are_validated_at_declaration(kw, match):
    kw.setdefault("tag", False)
    with pytest.raises(ValueError, match=match):
        rule(lambda r: None, **kw)


def test_tag_descriptions_come_from_the_rule_that_minted_the_tag():
    tags = _props(_built()["info"])["tags"]
    described = dict(zip(tags["tags"], tags["tag_descriptions"]))
    assert described["fragment"] == "a fragment, not a completely traced cell"
    assert described["side:L"] == "hemisphere, from the (L)/(R) in the name"


def test_a_rule_needing_an_absent_column_warns_rather_than_raising():
    """A list where nobody has a `type` has no `type` column at all, which is normal."""
    result = _build(BODIES.drop(columns=["type"]))
    assert result["report"]["absent_columns"] == ["type"]
    assert result["report"]["coverage"]["type"]["bodies"] == 0


# --------------------------------------------------------------------------- #
# the vocabulary guard
# --------------------------------------------------------------------------- #
def _many(n):
    """n bodies with n distinct instances that no builtin rule fires on."""
    return pd.DataFrame({"body": pd.Series(range(1, n + 1), dtype="uint64"),
                         "instance": pd.Series([f"cell{i}" for i in range(n)],
                                               dtype="string")})


@rule
def echo(r):
    """a rule that hands the whole instance string back"""
    return r["instance"]


@rule
def coarse(r):
    """two bodies per value, so a fraction below 1 can admit it"""
    return "g" + str(int(r["instance"].removeprefix("cell")) // 2)


def test_a_rule_echoing_the_instance_string_is_refused_by_name():
    """A chip per body is spec-legal and unusable. The message names the rule and how the
    limit was computed."""
    with pytest.raises(ValueError, match=r"'echo' with 2000 distinct") as caught:
        _build(_many(2000), rules=[echo])
    assert "10% of 2000, floored at 100" in str(caught.value)


def test_raising_the_fraction_admits_a_genuinely_diverse_dataset():
    """`coarse` is 50% distinct: refused at the 10% default, admitted at 60%."""
    with pytest.raises(ValueError, match="'coarse' with 1000 distinct"):
        _build(_many(2000), rules=[coarse])
    report = _build(_many(2000), rules=[coarse], max_tags=0.6)["report"]
    assert (report["tags"], report["tag_limit"], report["max_tags"]) == (1000, 1200, 0.6)


def test_a_short_list_is_not_judged_by_the_fraction():
    result = _build(_many(40), rules=[echo])
    assert result["report"]["tags"] == 40
    assert result["report"]["tag_limit"] == segprops.MIN_TAG_ALLOWANCE


@pytest.mark.parametrize("setting, expected", [
    (0.10, (2111, "fraction")),
    (2111, (2111, "count")),
    (1, (1, "count")),
    (1.0, (1, "count")),             # chosen by value: TOML and JSON cannot tell 1 from 1.0
    (25, (25, "count")),             # an explicit count is never raised to the floor
])
def test_a_value_below_one_is_a_fraction_and_one_or_above_is_a_count(setting, expected):
    assert segprops.MIN_TAG_ALLOWANCE > 25
    assert segprops.resolve_tag_limit(setting, 21116) == expected


def test_only_a_converted_fraction_gets_the_floor():
    assert segprops.resolve_tag_limit(0.001, 21116)[0] == segprops.MIN_TAG_ALLOWANCE


@pytest.mark.parametrize("bad", [0, -1, -0.5])
def test_a_non_positive_limit_is_refused(bad):
    with pytest.raises(ValueError, match="must be positive"):
        segprops.resolve_tag_limit(bad, 100)


def test_an_absolute_count_caps_the_vocabulary():
    with pytest.raises(ValueError, match="explicit count of 25"):
        _build(_many(2000), rules=[echo], max_tags=25)
    assert _build(_many(2000), rules=[echo], max_tags=5000)["report"]["tags"] == 2000


def test_too_many_facets_is_refused_even_though_the_vocabulary_is_tiny():
    """Many facets of one tag each: a small vocabulary, and nothing to group on."""
    rules = [rule(lambda r, _i=i: "x", name=f"facet{i}") for i in range(segprops.MAX_FACETS + 2)]
    with pytest.raises(ValueError, match="distinct tag facets"):
        _build(BODIES, rules=rules)


def test_the_report_carries_the_document_size():
    report = _built()["report"]
    assert report["bytes"] > 0
    assert report["facets"] == ["", "side", "type"]


# --------------------------------------------------------------------------- #
# the table
# --------------------------------------------------------------------------- #
def _table(**kw):
    return _built(table=True, **kw)["table"].set_index("body")


def test_the_table_has_a_row_per_body_including_the_excluded_and_the_unrecorded():
    t = _built(table=True, drop=["glia"], requested=[1, 2, 99])["table"]
    assert list(t["body"]) == [1, 2, 3, 4, 5, 6, 7, 99]
    t = t.set_index("body")
    assert t.loc[5, "excluded"] == "irrelevant" and t.loc[6, "excluded"] == "glia"
    assert t.loc[99, "excluded"] == segprops.NO_RECORD
    assert pd.isna(t.loc[1, "excluded"]) and pd.isna(t.loc[5, "label"])
    # the record the rules read comes along, excluded bodies included
    assert t.loc[5, "instance"] == "irrelevant"
    assert t.loc[7, "label"] == "7"                 # labelled with its id, as in the document


def test_the_table_splits_tags_into_facet_and_flag_columns():
    @rule(prefix="col", multi=True)
    def col(r):
        return {1: ["A10", "A2"], 3: ["A1"]}.get(int(r["body"]), [])

    t = _table(rules=[col])
    assert t.loc[1, "tags"] == ["side:L", "type:Tm2", "col:A10", "col:A2"]
    assert t.loc[1, "tag:col"] == ["A10", "A2"] and t.loc[2, "tag:col"] == []
    assert t.loc[1, "tag:type"] == "Tm2" and pd.isna(t.loc[2, "tag:type"])
    assert t.loc[2, "flag:fragment"] and not t.loc[1, "flag:fragment"]


def test_the_table_carries_the_documents_numbers():
    t = _table(counts=COUNTS)
    assert t.loc[1, ["pre", "post", "syn"]].tolist() == [10, 90, 100]
    assert t.loc[5, "syn"] == 0                     # absent from the counts, as in the document


def test_a_record_column_whose_name_is_taken_is_prefixed_and_dicts_become_json():
    bodies = BODIES.assign(label="from dvid",
                           synapse_neuropils=[{"pre": {"ME": 1.0}}] + [None] * 6)
    t = _build(bodies, table=True)["table"].set_index("body")
    assert t.loc[1, "label"] == "Tm2_A2(L)" and t.loc[1, "record:label"] == "from dvid"
    assert t.loc[1, "synapse_neuropils"] == '{"pre": {"ME": 1.0}}'


def test_the_table_survives_parquet(tmp_path):
    from neu_mark import io

    t = _built(table=True, counts=COUNTS)["table"]
    io.write_table(t, str(tmp_path), "segprops")
    back = io.read_table(str(tmp_path), "segprops").set_index("body")
    assert list(back.loc[1, "tags"]) == ["side:L", "type:Tm2"]
    assert back.loc[3, "flag:nucleated"] and back.loc[1, "syn"] == 100
