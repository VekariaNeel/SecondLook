import pytest

from secondlook.branch_support import apply_support
from secondlook.direct import Review


@pytest.mark.parametrize(("before", "support", "citation", "expected"), [
    ("flag", "yes", "R3", ("flag", "R3")),
    ("flag", "no", "R5", ("allow", "R6")),
    ("flag", "yes", "R1", ("allow", "R6")),
    ("flag", "yes", "R6", ("allow", "R6")),
    ("allow", "yes", "R5", ("allow", "R2")),
])
def test_flag_requires_current_support_and_a_specific_rule(before, support, citation, expected):
    review = Review(case_id="case", verdict=before, rule="R2", input_tokens=20, output_tokens=4, elapsed_seconds=1.)
    branches = [{"reading": "allow", "supported": "yes", "rule": "R2"},
                {"reading": "flag", "supported": support, "rule": citation, "initial_supported": "yes",
                 "initial_rule": "R5"}]
    final = apply_support(review, branches)
    assert (final.verdict, final.rule) == expected
    assert review.verdict == before
