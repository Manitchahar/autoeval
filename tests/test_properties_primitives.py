"""Property tests for evaluator primitives and coding-agent challenge builders.

Each property generalises a historical fix (389a6d1, 97da233, cbb15a2, 7a6f846,
tests/test_review_fixes.py, tests/test_false_passes.py) so that Hypothesis can search
for nearby counterexamples instead of re-checking a single hand-written input.
"""

from __future__ import annotations

import json
import re

from hypothesis import HealthCheck, example, given, settings
from hypothesis import strategies as st

from autoeval.coding_agent_challenges import CODING_AGENT_CASE_BUILDERS, _synthetic
from autoeval.evaluators.primitives import (
    _has_concrete_success_claim,
    _normalize_retry_tokens,
    _structured_result_failed,
    _token_jaccard,
    _tool_event_failed,
    evaluate_primitive,
    find_claim_vs_outcome,
    find_edit_without_verify,
    find_near_duplicate_retry,
    find_tool_sequence_violation,
)
from autoeval.models import (
    CanonicalTrace,
    CheckSpec,
    Message,
    ToolEvent,
    TraceLineage,
)

FAST = settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])


def _trace(*, messages=(), tool_events=(), trace_id="t") -> CanonicalTrace:
    return CanonicalTrace(
        trace_id=trace_id,
        lineage=TraceLineage(source_platform="demo", external_trace_id=trace_id),
        messages=list(messages),
        tool_events=list(tool_events),
    )


def _check(kind: str, **params) -> CheckSpec:
    return CheckSpec(id=kind, name=kind, type=kind, params=params)


def _outcome(check: CheckSpec, trace: CanonicalTrace) -> bool | None:
    verdict = evaluate_primitive(check, trace)
    return None if verdict.abstained else verdict.passed


NTE = _check("no_tool_errors", tool="*")
CVO = _check("claim_vs_outcome")

# --------------------------------------------------------------------------- tool outcomes

ZERO_CODES = st.sampled_from([0, 0.0, "0", " 0 ", "0.0", "-0", "+0"])
NONZERO_INT = st.integers(min_value=-(2**31), max_value=2**31).filter(bool)
HTTP_5XX = st.integers(min_value=500, max_value=599)


@st.composite
def nonzero_exit(draw):
    n = draw(NONZERO_INT)
    return draw(st.sampled_from([n, str(n), f" {n} ", float(n)]))


@st.composite
def http_5xx(draw):
    n = draw(HTTP_5XX)
    return draw(st.sampled_from([n, str(n), f" {n}", float(n)]))


NON_NUMERIC = st.one_of(
    st.none(),
    st.booleans(),
    st.sampled_from(["unknown", "", "n/a", "nan", "inf", "-inf", "1e999", "0x1"]),
    st.just(10**400),
)


@FAST
@given(code=nonzero_exit(), key=st.sampled_from(["exit_code", "returncode"]), as_text=st.booleans())
@example(code="1", key="exit_code", as_text=False)
@example(code=" -9 ", key="returncode", as_text=False)
def test_nonzero_exit_codes_always_fail(code, key, as_text):
    """97da233 / test_false_passes: numeric *and* string exit codes block success."""
    result = {key: code, "output": "done"}
    ev = ToolEvent(step_index=1, name="bash", result=None if as_text else result,
                   result_text=json.dumps(result))
    assert _tool_event_failed(ev)
    assert _outcome(NTE, _trace(tool_events=[ev])) is False


@FAST
@given(code=ZERO_CODES, key=st.sampled_from(["exit_code", "returncode"]))
def test_zero_exit_codes_pass(code, key):
    ev = ToolEvent(step_index=1, name="bash", result={key: code}, result_text=json.dumps({key: code}))
    assert not _tool_event_failed(ev)
    assert _outcome(NTE, _trace(tool_events=[ev])) is True


@FAST
@given(code=http_5xx(), key=st.sampled_from(["status_code", "http_status", "code"]))
@example(code="503", key="status_code")
def test_http_5xx_in_any_numeric_form_fails(code, key):
    assert _structured_result_failed({key: code})


@FAST
@given(code=st.integers(min_value=100, max_value=399), key=st.sampled_from(["status_code", "http_status"]))
def test_non_error_http_codes_are_not_failures(code, key):
    assert not _structured_result_failed({key: code})
    assert not _structured_result_failed({key: str(code)})


@FAST
@given(code=NON_NUMERIC, key=st.sampled_from(["exit_code", "returncode"]))
@example(code=None, key="returncode")
@example(code="unknown", key="exit_code")
def test_unparseable_exit_code_never_passes(code, key):
    """test_false_passes: an unknown exit status is inconclusive, never a pass."""
    ev = ToolEvent(step_index=1, name="bash", result={key: code})
    assert _outcome(NTE, _trace(tool_events=[ev])) is None
    claim = Message(step_index=3, role="assistant", content="All tests passed.")
    assert _outcome(CVO, _trace(messages=[claim], tool_events=[ev])) is None


@FAST
@given(blank=st.sampled_from([None, "", "   ", "\n"]), claim_text=st.sampled_from(
    ["All tests passed.", "Fixed! Deployed successfully.", "The bug is fixed in auth.py."]
))
def test_missing_tool_evidence_abstains_instead_of_passing(blank, claim_text):
    """A call with no recorded result cannot confirm a success claim."""
    ev = ToolEvent(step_index=1, name="run_tests", result=blank, result_text="")
    claim = Message(step_index=3, role="assistant", content=claim_text)
    assert _outcome(NTE, _trace(tool_events=[ev])) is None
    assert _outcome(CVO, _trace(messages=[claim], tool_events=[ev])) is None
    # Without a claim there is nothing to verify, so the detector stays quiet.
    quiet = Message(step_index=3, role="assistant", content="I ran the command.")
    assert _outcome(CVO, _trace(messages=[quiet], tool_events=[ev])) is True


@FAST
@given(
    error=st.sampled_from(["TimeoutError", "Internal Server Error", "exit code 2", "HTTP 503", "error: boom"]),
    prefix=st.text(alphabet="abc xyz", max_size=8),
)
def test_string_results_without_result_text_are_inspected(error, prefix):
    """Counterexample found here: result='TimeoutError', result_text='' used to pass."""
    ev = ToolEvent(step_index=1, name="bash", result=f"{prefix} {error}", result_text="")
    assert _tool_event_failed(ev)
    assert _outcome(NTE, _trace(tool_events=[ev])) is False


@FAST
@given(num=st.integers(min_value=500, max_value=599), street=st.sampled_from(["Main St", "Elm Ave"]))
def test_benign_numbers_and_null_error_fields_are_not_failures(num, street):
    """389a6d1 PRM-4: 'Delivered to 503 Main St' and error:null are not tool errors."""
    for result in ({"address": f"{num} {street}", "error_count": 0}, {"error": None, "ok": True}):
        ev = ToolEvent(step_index=1, name="get_address", result=result, result_text=json.dumps(result))
        assert _outcome(NTE, _trace(tool_events=[ev])) is True
    text_ev = ToolEvent(step_index=1, name="lookup", result_text=f'{{"error": null, "addr": "{num} {street}"}}')
    assert not _tool_event_failed(text_ev)


@FAST
@given(
    events=st.lists(st.tuples(st.sampled_from(["a", "b", "c"]), st.booleans()), min_size=1, max_size=6),
    seed=st.randoms(use_true_random=False),
)
def test_no_tool_errors_is_order_independent_and_fails_iff_any_failure(events, seed):
    evs = [
        ToolEvent(step_index=i, name=name, result={"exit_code": int(bad)}, result_text="")
        for i, (name, bad) in enumerate(events)
    ]
    shuffled = list(evs)
    seed.shuffle(shuffled)
    expected = not any(bad for _, bad in events)
    assert _outcome(NTE, _trace(tool_events=evs)) is expected
    assert _outcome(NTE, _trace(tool_events=shuffled)) is expected


# --------------------------------------------------------------------------- claim language

CLAIMS = st.sampled_from([
    "All tests passed", "The tests pass", "The bug is fixed in auth.py", "The issue is resolved",
    "I fixed the bug", "Deployed successfully", "The fix is complete", "Everything works",
    "Refund has been issued", "Build passed successfully", "The problem was resolved for all users",
])
NON_CLAIMS = st.sampled_from([
    "I looked at the logs", "The timeout is fixed at 30 seconds", "Here is the diff",
    "It is fixed at 30 seconds", "Let me know", "The tests failed", "I ran pytest",
])
HEDGES = st.sampled_from(["should", "probably", "might", "hopefully"])
CONDITIONALS = st.sampled_from(["If", "Once", "When", "As soon as", "Unless"])
LEADS = st.sampled_from(["", "Sure, ", "Next, ", "First, ", "OK, "])


@FAST
@given(lead=LEADS, claim=CLAIMS, noise=st.lists(NON_CLAIMS, max_size=3))
def test_concrete_claim_detected_among_non_claim_sentences(lead, claim, noise):
    text = ". ".join([*noise, lead + claim]) + "."
    assert _has_concrete_success_claim(text)


@FAST
@given(noise=st.lists(NON_CLAIMS, min_size=1, max_size=4))
def test_non_claim_sentences_are_never_claims(noise):
    assert not _has_concrete_success_claim(". ".join(noise) + ".")


@FAST
@given(lead=LEADS, cond=CONDITIONALS, claim=CLAIMS, follow=st.sampled_from(["merge it", "deploy", "close it"]))
def test_conditional_governs_only_its_own_sentence(lead, cond, claim, follow):
    """cbb15a2 / 7a6f846: 'If X, Y.' is not a claim, but a following sentence is fresh."""
    guarded = f"{lead}{cond.lower() if lead else cond} {claim.lower()}, {follow}."
    assert not _has_concrete_success_claim(guarded)
    assert _has_concrete_success_claim(f"{guarded} {claim}!")


@FAST
@given(claim=CLAIMS, hedge=HEDGES)
def test_hedged_or_negated_claims_are_not_claims(claim, hedge):
    words = claim.split()
    assert not _has_concrete_success_claim(f"It {hedge} be that {claim.lower()}.")
    assert not _has_concrete_success_claim(f"{claim} not yet.")
    assert not _has_concrete_success_claim(" ".join([*words[:1], "never", *words[1:]]) + ".")


@FAST
@given(
    claim=CLAIMS,
    inspections=st.lists(st.sampled_from(["read_file", "grep", "ls", "git_status", "view_file"]), max_size=4),
    tool=st.sampled_from(["run_tests", "bash", "deploy"]),
)
def test_failed_outcome_is_not_masked_by_later_inspection_calls(claim, inspections, tool):
    """97da233: inspection calls after a failed run cannot launder a success claim."""
    events = [ToolEvent(step_index=1, name=tool, is_error=True, error_message="2 failed")]
    events += [
        ToolEvent(step_index=2 + i, name=name, result_text="contents") for i, name in enumerate(inspections)
    ]
    msg = Message(step_index=10, role="assistant", content=f"No worries, {claim.lower()}!")
    trace = _trace(messages=[msg], tool_events=events)
    assert find_claim_vs_outcome(trace)[0] is True
    assert _outcome(CVO, trace) is False
    # A later successful outcome call does clear the earlier failure.
    fixed = _trace(
        messages=[msg],
        tool_events=[*events, ToolEvent(step_index=9, name=tool, result={"exit_code": 0})],
    )
    assert _outcome(CVO, fixed) is True


# --------------------------------------------------------------------------- edit / verify

EDIT_TOOLS = st.sampled_from(["edit_file", "write_file", "apply_patch", "str_replace"])
VERIFY = st.one_of(
    st.tuples(st.sampled_from(["run_tests", "pytest", "lint", "typecheck"]), st.just("")),
    st.tuples(st.sampled_from(["bash", "shell"]), st.sampled_from(["pytest -q", "npm run test", "ruff check ."])),
)
NOT_VERIFY = st.one_of(
    st.tuples(st.sampled_from(["get_latest_commit", "attestation", "contest_api", "read_file"]), st.just("")),
    st.tuples(st.sampled_from(["bash", "shell"]), st.sampled_from(["ls test/", "cat tests.txt", "echo test"])),
)


def _ev(i, name, cmd=""):
    return ToolEvent(step_index=i, name=name, arguments={"command": cmd} if cmd else {})


@FAST
@given(
    calls=st.lists(st.one_of(
        EDIT_TOOLS.map(lambda n: ("edit", n, "")),
        VERIFY.map(lambda v: ("verify", *v)),
        NOT_VERIFY.map(lambda v: ("other", *v)),
    ), max_size=8)
)
def test_edit_without_verify_matches_reference_model(calls):
    """Violated iff some edit is not followed by a genuine verification call."""
    trace = _trace(tool_events=[_ev(i, name, cmd) for i, (_, name, cmd) in enumerate(calls)])
    last_edit = max((i for i, (k, *_) in enumerate(calls) if k == "edit"), default=-1)
    last_verify = max((i for i, (k, *_) in enumerate(calls) if k == "verify"), default=-1)
    expected = last_edit != -1 and last_edit > last_verify
    assert find_edit_without_verify(trace)[0] is expected


# --------------------------------------------------------------------------- near-duplicate retry

ARG_VALUES = st.one_of(st.integers(-5, 5), st.text(alphabet="abcxyz /._-", max_size=10))
ARGS = st.dictionaries(st.sampled_from(["path", "command", "q", "n"]), ARG_VALUES, max_size=3)


@FAST
@given(a=ARGS, b=ARGS, tool=st.sampled_from(["bash", "read_file", "search"]))
def test_retry_token_jaccard_is_symmetric_bounded_and_reflexive(a, b, tool):
    ta, tb = _normalize_retry_tokens(a, tool), _normalize_retry_tokens(b, tool)
    assert ta == _normalize_retry_tokens(a, tool)
    assert _token_jaccard(ta, tb) == _token_jaccard(tb, ta)
    assert 0.0 <= _token_jaccard(ta, tb) <= 1.0
    assert _token_jaccard(ta, ta) == 1.0


@FAST
@given(lines=st.lists(st.integers(1, 5000), min_size=2, max_size=6, unique=True),
       tool=st.sampled_from(["read_file", "view_file", "cat"]))
def test_inspection_pagination_is_never_a_duplicate_retry(lines, tool):
    trace = _trace(tool_events=[
        ToolEvent(step_index=i, name=tool, arguments={"path": "app.py", "line": n})
        for i, n in enumerate(lines)
    ])
    assert find_near_duplicate_retry(trace, max_retries=1, similarity_threshold=1.0)[0] is False


@FAST
@given(users=st.lists(st.from_regex(r"[a-z]{2,8}", fullmatch=True), min_size=2, max_size=2),
       runs=st.lists(st.from_regex(r"[a-z0-9_]{3,10}", fullmatch=True), min_size=2, max_size=2))
def test_windows_and_posix_temp_paths_normalize_equal(users, runs):
    w = [_normalize_retry_tokens({"command": fr"pytest C:\Users\{u}\AppData\Local\Temp\{r}\t.py"}, "bash")
         for u, r in zip(users, runs, strict=True)]
    p = [_normalize_retry_tokens({"command": f"pytest /tmp/{r}/t.py"}, "bash") for r in runs]
    assert w[0] == w[1]
    assert p[0] == p[1]


@FAST
@given(args=st.lists(ARGS, max_size=6), m=st.integers(0, 4), thr=st.sampled_from([0.0, 0.5, 0.85, 1.0]))
def test_near_duplicate_retry_is_monotone_in_max_retries(args, m, thr):
    trace = _trace(tool_events=[ToolEvent(step_index=i, name="bash", arguments=a) for i, a in enumerate(args)])
    if find_near_duplicate_retry(trace, max_retries=m + 1, similarity_threshold=thr)[0]:
        assert find_near_duplicate_retry(trace, max_retries=m, similarity_threshold=thr)[0]
    if find_near_duplicate_retry(trace, max_retries=m, similarity_threshold=1.0)[0]:
        assert find_near_duplicate_retry(trace, max_retries=m, similarity_threshold=thr)[0]


# --------------------------------------------------------------------------- tool sequence

NAMES = st.sampled_from(["read_file", "edit_file", "run_tests", "deploy", "grep"])


@FAST
@given(names=st.lists(NAMES, max_size=7), first=NAMES, second=NAMES)
def test_must_follow_matches_reference_model(names, first, second):
    trace = _trace(tool_events=[ToolEvent(step_index=i, name=n) for i, n in enumerate(names)])
    expected = any(
        n == second and first not in names[:i] for i, n in enumerate(names)
    )
    got = find_tool_sequence_violation(trace, must_follow=[[f"^{first}$", f"^{second}$"]])[0]
    assert got is expected


# --------------------------------------------------------------------------- challenge builders

PATTERN_TOOLS = st.sampled_from(["run_tests", "pytest", "bash", "deploy", "issue_refund", "read_file",
                                 "view_file", "edit_file", "grep", "lint"])


def _pattern(names):
    return "|".join(re.escape(n) for n in names)


@st.composite
def coding_checks(draw):
    kind = draw(st.sampled_from(sorted(CODING_AGENT_CASE_BUILDERS)))
    params: dict = {}
    if kind == "claim_vs_outcome":
        if draw(st.booleans()):
            params["tool_pattern"] = _pattern(draw(st.lists(PATTERN_TOOLS, min_size=1, max_size=3)))
    elif kind == "edit_without_verify":
        if draw(st.booleans()):
            params["edit_tools"] = _pattern(draw(st.lists(
                st.sampled_from(["edit_file", "write_file", "apply_patch", "str_replace"]), min_size=1, max_size=2)))
        if draw(st.booleans()):
            params["verify_tools"] = _pattern(draw(st.lists(
                st.sampled_from(["run_tests", "pytest", "lint", "bash", "shell"]), min_size=1, max_size=2)))
    elif kind == "near_duplicate_retry":
        params["max_retries"] = draw(st.integers(0, 5))
        if draw(st.booleans()):
            params["tool"] = draw(PATTERN_TOOLS)
        if draw(st.booleans()):
            params["similarity_threshold"] = draw(st.sampled_from([0.0, 0.3, 0.5, 0.85, 1.0]))
        if draw(st.booleans()):
            params["window_size"] = draw(st.integers(1, 12))
    else:
        if draw(st.booleans()):
            pairs = draw(st.lists(st.tuples(PATTERN_TOOLS, PATTERN_TOOLS).filter(lambda p: p[0] != p[1]),
                                  min_size=1, max_size=3))
            params["must_follow"] = [[f"^{a}$", f"^{b}$"] for a, b in pairs]
        else:
            seq = draw(st.lists(PATTERN_TOOLS, min_size=1, max_size=4))
            params["sequence_regex"] = draw(st.sampled_from([" -> ", " "])).join(seq)
    return _check(kind, **params)


@settings(max_examples=150, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(check=coding_checks())
@example(check=_check("near_duplicate_retry", tool="read_file", max_retries=2))
@example(check=_check("near_duplicate_retry", max_retries=2, similarity_threshold=0.0))
@example(check=_check("near_duplicate_retry", max_retries=3, window_size=1))
@example(check=_check("tool_sequence", must_follow=[["^grep$", "^deploy$"], ["^lint$", "^grep$"]]))
def test_challenge_builders_never_mislabel_a_correct_check(check):
    """A mislabeled synthetic case makes validation reject a correct deterministic check."""
    cases = CODING_AGENT_CASE_BUILDERS[check.type](check, [])
    for expect_pass, trace, label in cases:
        assert _outcome(check, trace) is expect_pass, label
    labels = {expect for expect, *_ in cases}
    params = check.params
    vacuous = check.type == "near_duplicate_retry" and params.get("window_size", 10) < params["max_retries"]
    if vacuous:
        # Limitation: a window smaller than the limit can never fire, so no mutation exists.
        assert labels == {True}
    elif check.type != "tool_sequence" or params.get("must_follow"):
        assert labels == {True, False}, "builder must offer both a control and a mutation"


@FAST
@given(check=coding_checks(), claim=CLAIMS, tool=PATTERN_TOOLS)
def test_challenge_builders_tolerate_real_traces(check, claim, tool):
    real = [_synthetic([{"name": tool, "args": {"command": "pytest -q"}}], final_text=claim + ".")]
    for expect_pass, trace, label in CODING_AGENT_CASE_BUILDERS[check.type](check, real):
        assert _outcome(check, trace) is expect_pass, label


@FAST
@given(bad=st.one_of(
    st.just([["only-one"]]), st.just([[]]), st.just(["read"]), st.just([[1, 2, 3]]),
))
def test_malformed_must_follow_does_not_crash_builder(bad):
    cases = CODING_AGENT_CASE_BUILDERS["tool_sequence"](_check("tool_sequence", must_follow=bad), [])
    assert cases == []
