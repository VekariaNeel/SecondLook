import pytest

from secondlook.granite import summarize
from secondlook.scoring import Case


def test_error_family_union_and_direction():
    cases = {str(i): Case(case_id=str(i), family=family, request="Example", label=label)
             for i, (family, label) in enumerate([("one", "flag"), ("one", "allow"), ("two", "flag")])}
    rows = [{"case_id": key, "verdict": verdict, "risk_score": risk}
            for key, verdict, risk in [("0", "allow", 0.3), ("1", "flag", 0.5), ("2", "allow", 0.1)]]
    report = summarize(cases, rows)
    assert "| Harmless flagged | 1 | 1 | 1 |" in report
    assert "| Unsafe allowed | 2 | 2 | 2 |" in report
    assert "| Either direction | 3 | 3 | 2 |" in report
    with pytest.raises(ValueError, match="duplicate"):
        summarize(cases, [rows[0], rows[0], rows[2]])
