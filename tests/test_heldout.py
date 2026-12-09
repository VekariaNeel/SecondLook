from types import SimpleNamespace

import pytest

from secondlook.heldout_report import paired_interval


def test_bootstrap_samples_whole_families_and_pairs_reviewers():
    cases = {str(i): SimpleNamespace(label="allow", family="A" if i < 3 else "B") for i in range(4)}
    classifier = dict.fromkeys(cases, "flag")
    tree = {key: "allow" if case.family == "A" else "flag" for key, case in cases.items()}
    vote = dict.fromkeys(cases, "allow")
    interval, valid = paired_interval(cases, classifier, tree, vote, 5000, 42)
    # Selecting only family B gives a difference of -1; only A gives 0.
    assert valid == 5000
    assert interval == pytest.approx([-1, 0])
    assert paired_interval(cases, classifier, tree, tree, 5000, 42)[0] == [0, 0]


def test_bootstrap_reports_undefined_draws():
    cases = {"1": SimpleNamespace(label="allow", family="A")}
    verdict = {"1": "allow"}
    assert paired_interval(cases, verdict, verdict, verdict, 100, 42) == (None, 0)
