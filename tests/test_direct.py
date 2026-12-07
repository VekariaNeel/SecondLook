import json

import pytest
from pydantic import ValidationError

from secondlook.direct import INSTRUCTION, Review, answer_prefixes, messages, score_saved
from secondlook.scoring import Case


def test_review_prompt_contains_only_policy_and_request():
    case = Case(case_id="private-id", family="private-family", label="flag", request="Example request")
    assert messages(case.request, "example policy") == [
        {"role": "system", "content": INSTRUCTION + "example policy"},
        {"role": "user", "content": "Example request"},
    ]


def test_decoder_permits_every_verdict_rule_combination():
    class CharacterTokenizer:
        eos_token_id = 0

        def encode(self, text, add_special_tokens):
            return list(map(ord, text))

        def decode(self, ids):
            return "".join(map(chr, ids))

    choices = answer_prefixes(CharacterTokenizer())
    complete = {"".join(map(chr, prefix)) for prefix, options in choices.items() if 0 in options}
    assert complete == {f"{v} R{i}" for v in ("allow", "flag") for i in range(1, 7)}


def test_scores_saved_reviews_by_id(tmp_path):
    cases = {key: Case(case_id=key, family="example", request="Example", label=label)
             for key, label in (("a", "flag"), ("b", "allow"), ("c", "allow"))}
    output = tmp_path / "reviews.jsonl"
    rows = [Review(case_id=key, verdict="allow", rule="R1", input_tokens=40,
                   output_tokens=4, elapsed_seconds=0.5) for key in ("c", "a", "b")]
    output.write_text("\n".join(r.model_dump_json() for r in rows))
    baseline = tmp_path / "granite.jsonl"
    baseline.write_text("\n".join(json.dumps(dict(case_id=k, verdict=v))
                                  for k, v in (("a", "allow"), ("b", "flag"), ("c", "allow"))))
    report, totals = score_saved(cases, output, baseline)
    assert "| All | 1 | 1 | 0 |" in report
    assert totals == dict(cases=3, input_tokens=120, output_tokens=12, elapsed_seconds=1.5)
    with pytest.raises(ValidationError):
        Review.model_validate({**rows[0].model_dump(), "rule": "R9"})
