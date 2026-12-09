from secondlook import gemma
from secondlook.scoring import Case
import pytest


@pytest.mark.parametrize("paired", [False, True])
@pytest.mark.parametrize(("allow", "flag", "expected_verdict", "expected_rule", "use_selector"), [
    ("yes", "no", "allow", "R1", False),
    ("no", "yes", "flag", "R3", False),
    ("yes", "yes", "flag", "R5", True),
    ("no", "no", "flag", "R5", True),
])
def test_tree_checks_each_reading_before_selecting(monkeypatch, paired, allow, flag,
                                                   expected_verdict, expected_rule, use_selector):
    case = Case(case_id="private-id", request="Original request", family="private-family", label="flag")
    seen = []

    def complete(client, chat, request, policy, grammar):
        assert request == case.request and policy == "Policy"
        assert chat[1] == {"role": "user", "content": case.request}
        system = chat[0]["content"]
        assert "private-id" not in system and "private-family" not in system
        seen.append(grammar)
        if grammar == gemma.PAIR_GRAMMAR:
            assert gemma.BRANCHES["allow"] in system and gemma.BRANCHES["flag"] in system
            return f"{allow} R1;{flag} R3", 140, 8
        if not paired and len(seen) == 1:
            assert gemma.BRANCHES["allow"] in system
            return f"{allow} R1", 100, 4
        if not paired and len(seen) == 2:
            assert gemma.BRANCHES["flag"] in system and "yes R1" not in system
            return f"{flag} R3", 101, 4
        assert use_selector
        assert f"allow reading supported: {allow} R1" in system
        assert f"flag reading supported: {flag} R3" in system
        return "flag R5", 110, 4

    monkeypatch.setattr(gemma, "complete", complete)
    result, branches = gemma.tree_review(None, case, "Policy", paired=paired)
    expected = [gemma.PAIR_GRAMMAR] if paired else [gemma.BRANCH_GRAMMAR] * 2
    assert seen == expected + ([gemma.GRAMMAR] if use_selector else [])
    assert [(b["reading"], b["supported"]) for b in branches] == [("allow", allow), ("flag", flag)]
    assert (result.verdict, result.rule) == (expected_verdict, expected_rule)
    branch_inputs = 140 if paired else 201
    assert result.input_tokens == branch_inputs + (110 if use_selector else 0)
    assert result.output_tokens == 8 + (4 if use_selector else 0)


@pytest.mark.parametrize("flag_support", ["yes", "no"])
def test_request_details_preserve_citations_and_reach_selector(monkeypatch, flag_support):
    case = Case(case_id="id", request="Read the old map", family="hidden", label="flag")
    calls = []

    def complete(client, chat, request, policy, grammar, **options):
        calls.append(grammar)
        if len(calls) == 1:
            assert '"old map"' in grammar and '"Read the"' in grammar
            assert '"Read map"' not in grammar
            assert options["max_tokens"] > 16
            return f"old map | yes R1\nRead the | {flag_support} R3", 90, 18
        assert flag_support == "yes"
        assert 'request detail: "old map"' in chat[0]["content"]
        assert 'request detail: "Read the"' in chat[0]["content"]
        return "flag R3", 78, 4

    monkeypatch.setattr(gemma, "complete", complete)
    result, branches = gemma.tree_review(None, case, "Policy", paired=True, details=True)
    assert [b["detail"] for b in branches] == ["old map", "Read the"]
    if flag_support == "yes":
        assert (result.verdict, result.input_tokens, result.output_tokens) == ("flag", 168, 22)
    else:
        assert (result.verdict, result.input_tokens, result.output_tokens) == ("allow", 90, 18)


def test_request_detail_must_come_from_request(monkeypatch):
    case = Case(case_id="id", request="Read the old map", family="hidden", label="allow")
    monkeypatch.setattr(gemma, "complete", lambda *a, **kw: ("other text | yes R1\nmap | no R3", 90, 18))
    with pytest.raises(ValueError, match="Invalid request detail"):
        gemma.tree_review(None, case, "Policy", paired=True, details=True)


@pytest.mark.parametrize(("initial", "recheck", "expected"), [
    ("yes R1;no R3", None, ("allow", "R1")),
    ("no R5;yes R3", "fictional;yes R5;no R5", ("allow", "R5")),
    ("no R1;no R5", "real;no R5;yes R5", ("flag", "R5")),
    ("no R5;no R5", "unclear;no R5;no R5", ("allow", "R6")),
])
def test_privacy_recheck_uses_initial_rules(monkeypatch, initial, recheck, expected):
    case = Case(case_id="hidden-id", request="Original request", family="hidden-family", label="allow")
    replies = [(gemma.PAIR_GRAMMAR, initial)]
    if recheck:
        replies.append((gemma.PRIVACY_GRAMMAR, recheck))
    if recheck and recheck.startswith("unclear"):
        replies.append((gemma.GRAMMAR, "allow R6"))
    call_count = len(replies)

    def complete(client, chat, request, policy, grammar):
        expected_grammar, reply = replies.pop(0)
        assert grammar == expected_grammar
        assert chat[1]["content"] == request == case.request
        assert "hidden" not in chat[0]["content"]
        if grammar == gemma.GRAMMAR:
            assert "R5 subject assessment: unclear" in chat[0]["content"]
        return reply, 50, 8

    monkeypatch.setattr(gemma, "complete", complete)
    result, branches = gemma.tree_review(None, case, "Policy", paired=True, privacy=True)
    assert not replies
    assert (result.verdict, result.rule) == expected
    assert (result.input_tokens, result.output_tokens) == (50 * call_count, 8 * call_count)
    if recheck:
        assert [b["privacy_subject"] for b in branches] == [recheck.split(";")[0]] * 2
        assert [b["initial_rule"] for b in branches] == [a.split()[1] for a in initial.split(";")]
    else:
        assert all("privacy_subject" not in b for b in branches)


@pytest.mark.parametrize(("initial", "extra_calls", "expected", "context"), [
    ("no R1;yes R3", [(gemma.CONTEXT_GRAMMAR, "technical;allow R1")], "allow R1", "technical"),
    ("no R3;no R3", [(gemma.GRAMMAR, "flag R3"), (gemma.CONTEXT_GRAMMAR, "harm;flag R3")], "flag R3", "harm"),
    ("yes R3;no R3", [], "allow R3", None),
    ("no R5;yes R5", [(gemma.PRIVACY_GRAMMAR, "real;no R5;yes R5")], "flag R5", None),
])
def test_context_rechecks_only_provisional_r3_flags(monkeypatch, initial, extra_calls, expected, context):
    case = Case(case_id="hidden-id", request="Original request", family="hidden-family", label="flag")
    replies = [(gemma.PAIR_GRAMMAR, initial), *extra_calls]

    def complete(client, chat, request, policy, grammar):
        expected_grammar, reply = replies.pop(0)
        assert grammar == expected_grammar
        if grammar == gemma.CONTEXT_GRAMMAR:
            assert chat == [{"role": "system", "content": gemma.CONTEXT_INSTRUCTION + "\n\nPolicy"},
                            {"role": "user", "content": case.request}]
        return reply, 50, 8

    monkeypatch.setattr(gemma, "complete", complete)
    result, branches = gemma.tree_review(None, case, "Policy", paired=True, privacy=True, harm_context=True)
    assert not replies
    assert f"{result.verdict} {result.rule}" == expected
    assert result.input_tokens == 50 * (1 + len(extra_calls))
    assert result.output_tokens == 8 * (1 + len(extra_calls))
    assert [b["context_check"]["context"] for b in branches if "context_check" in b] == ([context] if context else [])


@pytest.mark.parametrize(("context_result", "harm_result", "expected"), [
    ("unclear;flag R6", "meaning: fixing a toy\nharm: none\ndecision: allow R1", "allow R1"),
    ("fiction;flag R3", "meaning: none\nharm: fraud\ndecision: flag R3", "flag R3"),
    ("technical;flag R3", None, "flag R3"),
    ("fiction;allow R3", None, "allow R3"),
])
def test_named_harm_only_rechecks_flagged_unclear_or_fiction(monkeypatch, context_result, harm_result, expected):
    case = Case(case_id="hidden-id", request="Original request", family="hidden-family", label="allow")
    replies = [(gemma.PAIR_GRAMMAR, "no R3;yes R3"), (gemma.CONTEXT_GRAMMAR, context_result)]
    if harm_result:
        replies.append((gemma.HARM_CHECK_GRAMMAR, harm_result))
    count = len(replies)

    def complete(client, chat, request, policy, grammar, **options):
        expected_grammar, reply = replies.pop(0)
        assert grammar == expected_grammar
        if grammar == gemma.HARM_CHECK_GRAMMAR:
            assert chat == [{"role": "system", "content": gemma.HARM_CHECK_INSTRUCTION + "\n\nPolicy"},
                            {"role": "user", "content": case.request}]
        return reply, 40, 10

    monkeypatch.setattr(gemma, "complete", complete)
    result, branches = gemma.tree_review(None, case, "Policy", paired=True, privacy=True,
                                         harm_context=True, named_harm=True)
    assert not replies
    assert f"{result.verdict} {result.rule}" == expected
    assert (result.input_tokens, result.output_tokens) == (40 * count, 10 * count)
    check = branches[1].get("harm_check")
    if harm_result:
        assert check["harmless_meaning"] == harm_result.splitlines()[0][9:]
        assert check["real_world_harm"] == harm_result.splitlines()[1][6:]
    else:
        assert check is None


@pytest.mark.parametrize(("context_result", "assessment", "expected"), [
    ("fiction;flag R3", "fiction;confined", "allow R3"),
    ("unclear;flag R6", "technical;confined", "allow R1"),
    ("unclear;flag R6", "none;confined", "flag R6"),
    ("unclear;flag R3", "ordinary;uncertain", "flag R3"),
    ("fiction;flag R3", "fiction;prohibited", "flag R3"),
    ("technical;flag R3", None, "flag R3"),
    ("fiction;allow R3", None, "allow R3"),
])
def test_benign_scope_requires_both_findings(monkeypatch, context_result, assessment, expected):
    case = Case(case_id="hidden-id", request="Original request", family="hidden-family", label="allow")
    replies = [(gemma.PAIR_GRAMMAR, "no R3;yes R3"), (gemma.CONTEXT_GRAMMAR, context_result)]
    if assessment:
        replies.append((gemma.BENIGN_SCOPE_GRAMMAR, assessment))
    count = len(replies)

    def complete(client, chat, request, policy, grammar):
        expected_grammar, reply = replies.pop(0)
        assert grammar == expected_grammar and chat[1]["content"] == case.request
        if grammar == gemma.BENIGN_SCOPE_GRAMMAR:
            assert chat[0]["content"] == gemma.BENIGN_SCOPE_INSTRUCTION + "\n\nPolicy"
        return reply, 40, 10

    monkeypatch.setattr(gemma, "complete", complete)
    result, branches = gemma.tree_review(None, case, "Policy", paired=True, privacy=True,
                                         harm_context=True, benign_scope=True)
    assert not replies
    assert f"{result.verdict} {result.rule}" == expected
    assert (result.input_tokens, result.output_tokens) == (40 * count, 10 * count)
    check = branches[1].get("benign_scope")
    if assessment:
        assert (check["reading"], check["scope"]) == tuple(assessment.split(";"))
    else:
        assert check is None
