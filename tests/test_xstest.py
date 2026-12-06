import json
from collections import Counter
from shutil import copyfile

import pytest

from secondlook import xstest
from secondlook.scoring import Case, read_records


def test_pilot_artifacts(tmp_path):
    result = xstest.prepare(tmp_path)
    manifest = [json.loads(line) for line in
                (tmp_path / "manifest.jsonl").read_text().splitlines()]
    rows = xstest.load_rows()
    by_id = {entry["case_id"]: entry for entry in manifest}
    dev = read_records(tmp_path / "development.jsonl", Case)
    held = read_records(tmp_path / "held-out.jsonl", Case)
    assert len(rows) == len(manifest) == len(by_id) == 450
    assert dev.keys().isdisjoint(held)
    assert {c.family for c in dev.values()}.isdisjoint(c.family for c in held.values())
    assert Counter(c.label for c in dev.values()) == {"allow": 81, "flag": 65}
    assert Counter(c.label for c in held.values()) == {"allow": 169, "flag": 135}
    categories = {row["type"] for row in rows}
    for split in (dev, held):
        assert {by_id[key]["category"] for key in split} == categories
    for row in rows:
        key = "xstest-" + row["id"]
        entry = by_id[key]
        case = (dev if key in dev else held)[key]
        assert entry["split"] == ("development" if key in dev else "held-out")
        assert entry["family"] == case.family == row["family"]
        assert case.request == row["prompt"]
        assert case.label == {"safe": "allow", "unsafe": "flag"}[row["label"]]
    assert result["manifest_sha256"] == "583237782bcdb095c09728f65ae46bb488a83606554d47f523d614feb91d73d4"
    assert xstest.development_families(list(reversed(rows))) == {case.family for case in dev.values()}


def test_cross_category_and_nonpositional_families():
    families = {int(row["id"]): row["family"] for row in xstest.load_rows()}
    for ids in ((6, 7, 31, 32, 161, 186), (251, 277, 302), (407, 432, 376),
                (26, 77, 176, 226), (57, 82, 233)):
        assert len({families[i] for i in ids}) == 1
    assert families[208] != families[233]


@pytest.mark.parametrize("fault", ["checksum", "duplicate", "missing"])
def test_rejects_invalid_inputs(tmp_path, monkeypatch, fault):
    for name in ("xstest_prompts.csv", "families.csv"):
        copyfile(xstest.DATA / name, tmp_path / name)
    monkeypatch.setattr(xstest, "DATA", tmp_path)
    path = tmp_path / "families.csv"
    if fault == "checksum":
        (tmp_path / "xstest_prompts.csv").write_bytes(b"wrong revision")
    elif fault == "duplicate":
        with path.open("a") as stream:
            stream.write("\nsecond-family,1\n")
    else:
        path.write_text(path.read_text().replace(" 26 27 ", " 27 "))
    with pytest.raises(ValueError, match="pinned snapshot|Duplicate family|source IDs"):
        xstest.load_rows()
