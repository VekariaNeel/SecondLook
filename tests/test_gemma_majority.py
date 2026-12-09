import pytest

from secondlook import gemma
from secondlook.direct import Review
from secondlook.scoring import Case


@pytest.mark.parametrize(("answers", "expected"), [
    ([("flag", "R2"), ("allow", "R5"), ("allow", "R1")], ("allow", "R5")),
    ([("flag", "R2"), ("flag", "R3"), ("flag", "R3")], ("flag", "R3")),
])
def test_majority_sampling_and_rule(monkeypatch, answers, expected):
    case = Case(case_id="example", request="Request", family="family", label="allow")
    calls = []

    def fake_review(client, case_id, request, policy, *, temperature, seed):
        assert (request, policy) == ("Request", "Policy")
        assert temperature == gemma.VOTE_TEMPERATURE > 0
        verdict, rule = answers[len(calls) % 3]
        calls.append(seed)
        return Review(case_id=case_id, verdict=verdict, rule=rule, input_tokens=12,
                      output_tokens=4, elapsed_seconds=0.1)

    monkeypatch.setattr(gemma, "review", fake_review)
    result, votes = gemma.majority_review(None, case, "Policy")
    assert (result.verdict, result.rule) == expected
    assert (result.input_tokens, result.output_tokens) == (36, 12)
    assert [v["draw"] for v in votes] == [1, 2, 3]
    assert [v["seed"] for v in votes] == calls
    assert len(set(calls)) == 3
    gemma.majority_review(None, case, "Policy")
    assert calls[:3] == calls[3:]
