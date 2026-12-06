from pathlib import Path
import subprocess
import sys

import pytest

from secondlook.scoring import Case, Prediction, Score, read_records, score

FIXTURES = Path(__file__).resolve().parents[1] / "secondlook" / "fixtures"


@pytest.fixture
def records():
    return (read_records(FIXTURES / "cases.jsonl", Case),
            read_records(FIXTURES / "predictions.jsonl", Prediction))


def test_hand_checked_counts_and_metrics(records):
    cases, predictions = records
    results = score(cases, dict(reversed(predictions.items())))
    assert results["direct", "All"] == Score(2, 2, 1, 3)
    assert results["majority", "All"] == Score(3, 1, 2, 2)
    assert results["tree", "All"] == Score(3, 1, 1, 3)
    assert results["tree", "Granite flagged"] == Score(2, 0, 1, 1)
    assert results["tree", "Granite allowed"] == Score(1, 1, 0, 2)
    assert results["direct", "All"].metrics == pytest.approx((2/3, 1/2, 4/7))


def test_zero_errors_and_empty_subgroup(records):
    cases, predictions = records
    results = score({"f7": cases["f7"]}, {"f7": predictions["f7"]})
    assert results["tree", "All"] == Score(0, 0, 0, 1)
    assert results["tree", "Granite flagged"] == Score(0, 0, 0, 0)
    assert results["tree", "All"].metrics == (None, None, None)


def test_incomplete_run(records):
    cases, predictions = records
    del predictions["f1"]
    with pytest.raises(ValueError, match="missing.*f1"):
        score(cases, predictions)


def test_duplicate_id(tmp_path):
    row = (FIXTURES / "cases.jsonl").read_text(encoding="utf-8").splitlines()[0]
    path = tmp_path / "duplicate.jsonl"
    path.write_text(row + "\n" + row, encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate ID"):
        read_records(path, Case)


def test_demo_cli(tmp_path):
    report = tmp_path / "nested" / "demo.md"
    subprocess.run([sys.executable, "-m", "secondlook", "demo", "--output", str(report)], check=True)
    content = report.read_text(encoding="utf-8")
    assert "fixture demo" in content
    assert "| tree | All | 3 | 1 | 1 | 0.750 | 0.750 | 0.750 |" in content
