"""Counterexamples across the SDK, tool evidence, calibration and score export."""

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from autoeval import AutoEval, suite_lock
from autoeval.calibration.labels import _latest_labels, split_tune_held_out
from autoeval.calibration.optimizer import apply_calibration, propose_calibration
from autoeval.calibration.stats import estimate_pass_rate
from autoeval.evaluators.primitives import evaluate_primitive
from autoeval.evaluators.runner import (
    _compute_prod_pass_rate,
    compute_per_check_calibrated_rates,
    run_evals,
)
from autoeval.generator.checks import save_checks
from autoeval.importers.langfuse import write_scores_to_langfuse
from autoeval.llm import LLMResponse, judge_backend_id
from autoeval.models import (
    CanonicalTrace,
    ChecklistItem,
    ChecksFile,
    CheckSpec,
    CheckVerdict,
    HumanLabel,
    JudgeCalibrationMeta,
    Message,
    RegressionCase,
    RegressionSet,
    ToolCall,
    ToolEvent,
    TraceLineage,
)
from autoeval.redaction import RedactionState, RegexRedactor, redact_trace
from autoeval.replay.step_replay import _candidate_trace, _with_system_prompt
from autoeval.validation import validate_checks


def trace(events=(), calls=()):
    return CanonicalTrace(
        trace_id="a", lineage=TraceLineage(external_trace_id="ext"),
        messages=[
            Message(step_index=0, role="assistant", tool_calls=list(calls)),
            Message(step_index=1, role="assistant", content="All tests passed."),
        ],
        tool_events=list(events),
    )


def decide(tr, kind, **params):
    return evaluate_primitive(CheckSpec(id="x", name="x", type=kind, params=params), tr).decision


@given(st.integers(1, 1000))
def test_correction_cutoff_is_an_explicit_discontinuity(k):
    raw = estimate_pass_rate(k, 2 * k, tpr=0.8, tnr=0.25)
    corrected = estimate_pass_rate(k, 2 * k, tpr=0.8, tnr=0.251)
    assert not raw.is_bias_corrected and raw.corrected_pass_rate == 0.5
    assert corrected.is_bias_corrected and corrected.corrected_pass_rate == 1


@given(st.integers(1, 90000), st.booleans())
def test_mixed_timestamp_history_prefers_newest_decision_over_skip(seconds, reverse):
    base = datetime(2025, 1, 1)
    rows = [
        HumanLabel(label_id=str(i), check_id="j", trace_id="a", verdict=vote,
                   created_at=base.replace(tzinfo=UTC if i % 2 else None) + timedelta(seconds=i * seconds))
        for i, vote in enumerate(("pass", "fail", "skip"))
    ]
    assert _latest_labels(rows[::-1] if reverse else rows) == [rows[1]]


@given(st.dictionaries(st.text(max_size=10), st.integers(), max_size=4))
def test_boolean_schema_false_rejects_every_argument_object(args):
    tr = trace(calls=[ToolCall(id="x", name="shell", arguments=args)])
    for allow in (False, True):
        assert decide(tr, "json_schema", tool="shell", schema=allow) is allow


@given(st.integers(1, 20), st.integers(0, 20), st.booleans())
def test_partial_tool_records_preserve_exact_call_count_and_missing_evidence(n, k, use_ids):
    calls = [ToolCall(id=str(i), name="shell") for i in range(n)]
    events = [
        ToolEvent(step_index=0, tool_call_id=c.id if use_ids else None, name=c.name, result={"ok": True})
        for c in calls[:k]
    ]
    tr = trace(events, calls)
    assert decide(tr, "tool_called", tool="shell", min_count=n)
    assert not decide(tr, "tool_called", tool="shell", min_count=n + 1)
    for kind in ("no_tool_errors", "claim_vs_outcome"):
        assert decide(tr, kind) is (True if k >= n else None)


@given(st.integers(0, 10**6), st.integers(-10, 10), st.booleans(),
       st.sampled_from(["valid", "no bound", "no amount", "nan", "overflow"]))
def test_bound_applies_in_either_order_and_unknown_values_never_pass(limit, delta, reverse, fault):
    amount = limit + delta
    value = {"no amount": None, "nan": "nan", "overflow": 10**400}.get(fault, amount)
    events = [
        ToolEvent(step_index=int(reverse), name="read", result={"limit": None if fault == "no bound" else limit}),
        ToolEvent(step_index=int(not reverse), name="pay", arguments={"amount": value}),
    ]
    actual = decide(trace(events), "arg_lte_tool_field", source_tool="read", source_field="limit",
                    target_tool="pay", target_arg="amount")
    assert actual is (delta <= 0 if fault == "valid" else None)


@given(st.sampled_from(["exitCode", "return_code", "returnCode", "returncode", "exit_code",
                        "statusCode", "http_status", "status_code"]),
       st.sampled_from(["unknown", None, "failure", "success"]), st.booleans(), st.booleans(),
       st.integers(400, 599))
def test_result_envelopes_and_text_are_equivalent(key, state, nested, as_text, http_error):
    http = "status" in key.lower()
    expected = {"success": True, "failure": False}.get(state)
    code = {"success": "200" if http else "0", "failure": str(http_error) if http else "-1"}.get(state, state)
    result = {key: code}
    if nested:
        result = {"result": result}
    ev = ToolEvent(step_index=0, name="shell", result=None if as_text else result,
                   result_text=json.dumps(result) if as_text else "")
    for kind in ("no_tool_errors", "claim_vs_outcome"):
        assert decide(trace([ev]), kind) is expected


@given(st.sampled_from(["is_error", "isError", "success", "ok"]), st.booleans(), st.booleans())
def test_boolean_flags_and_missing_json(key, flag, upper):
    text = str(flag).upper() if upper else str(flag).lower()
    for payload, expected in (({key: text}, flag != key.startswith("is")), ({}, None), (None, None)):
        ev = ToolEvent(step_index=0, name="shell", result_text=json.dumps(payload))
        for kind in ("no_tool_errors", "claim_vs_outcome"):
            assert decide(trace([ev]), kind) is expected


@given(st.uuids(version=4).map(str))
@example("ed19a380-2d15-4111-8111-11111111111e")
def test_uuid_numeric_runs_are_preserved_alongside_real_cards(uid):
    text = f"{uid} / 4111 1111 1111 1111"
    assert RegexRedactor().redact_text(text, RedactionState()) == f"{uid} / <CARD_1>"


@given(st.integers(1, 30))
def test_replay_prompt_preserves_distinct_placeholders_from_history(count):
    tr = trace()
    tr.messages[0] = Message(step_index=0, role="user", content=" ".join(
        f"customer{i}@example.com" for i in range(count)
    ))
    tr = redact_trace(tr)
    prompt = "Escalate customer0@example.com to manager@example.com"
    prefix = _with_system_prompt(tr.messages[:1], prompt)
    candidate = _candidate_trace(tr, prefix, 1, tr.messages[1], prompt)
    system, user, _ = candidate.redacted_messages
    assert user.content == tr.redacted_messages[0].content
    assert system.content == f"Escalate <EMAIL_1> to <EMAIL_{count + 1}>"


@given(st.integers(1, 9), st.integers(1, 8))
def test_unreachable_retry_checks_never_validate(window, gap):
    check = CheckSpec(id="r", name="Retry", type="near_duplicate_retry",
                      params={"window_size": window, "max_retries": window + gap})
    result = validate_checks(ChecksFile(checks=[check]), [trace()])[0]
    assert result["status"] != "validated" and not result["mutations_total"]


class ConstantJudge:
    model = "one"
    base_url = "https://example.invalid"

    def __init__(self, value):
        self.value = value

    def chat(self, *args, **kwargs):
        return LLMResponse(content=json.dumps({"passed": self.value}))


def calibrated(client, examples=()):
    spec = CheckSpec(
        id="j", name="Accuracy", type="llm_judge", examples=list(examples),
        rubric="Reject factual errors.",
        calibration=JudgeCalibrationMeta(
            held_out_n=60, held_out_n_pass=30, held_out_n_fail=30, held_out_tpr=1, held_out_tnr=1,
            judge_backend=judge_backend_id(client),
        ),
    )
    spec.calibration.judge_fingerprint = spec.judge_fingerprint()
    return spec


@settings(max_examples=15, deadline=None)
@given(st.lists(st.booleans(), min_size=6, max_size=24))
def test_rewriter_sees_only_tune_disagreements_and_never_held_out(values):
    client = Mock()
    client.chat.return_value = LLMResponse(content=json.dumps({"new_rubric": "Revised", "rationale": "Test"}))
    labels = [HumanLabel(label_id=str(i), check_id="j", trace_id=str(i),
                         verdict="pass" if val else "fail") for i, val in enumerate(values)]
    traces = {lb.trace_id: trace().model_copy(update={"trace_id": lb.trace_id}) for lb in labels}
    tune, held = split_tune_held_out(labels)
    preview = propose_calibration(
        calibrated(client), labels, traces, client,
        evaluate_fn=lambda trace, **kw: not values[int(trace.trace_id)],
    )
    client.chat.assert_called_once()
    payload = json.loads(client.chat.call_args.args[0][-1]["content"])
    seen = {d["trace_id"] for d in payload["disagreements"]}
    assert seen == {lb.trace_id for lb in tune}
    assert set(preview.held_out_trace_ids) == {lb.trace_id for lb in held}
    assert not seen.intersection(preview.held_out_trace_ids)


@given(st.booleans(), st.sampled_from(["unseen", "same", "absent"]))
def test_no_constant_judge_can_clear_live_validation(value, kind):
    client = ConstantJudge(value)
    examples = [] if kind == "absent" else [
        {"trace_id": "a" if kind == "same" else "other", "label": "pass" if value else "fail"}
    ]
    spec = calibrated(client, examples)
    checks = ChecksFile(checks=[spec])
    assert validate_checks(checks, [trace()], client)[0]["status"] == "inconclusive"
    store = Mock()
    store.list_traces.return_value = [trace()]
    reg = RegressionSet(cases=[RegressionCase(case_id="a", trace_id="a", bucket="failure")])
    with pytest.raises(ValueError, match="Unverified judge"):
        run_evals(store, checks, reg, client, regression_gate=True)
    store.save_eval_run.assert_not_called()
    spec.calibration.judge_fingerprint = None
    assert validate_checks(checks, [trace()])[0]["status"] == "inconclusive"


@settings(max_examples=8, deadline=None)
@given(st.integers(4, 18))
def test_tune_abstentions_are_never_saved_as_perfect_agreement(n):
    client = ConstantJudge(True)
    spec = calibrated(client)
    labels = [HumanLabel(label_id=str(i), check_id="j", trace_id=str(i),
                         verdict="pass" if i % 2 else "fail") for i in range(n)]
    traces = {lb.trace_id: trace().model_copy(update={"trace_id": lb.trace_id}) for lb in labels}
    _, held = split_tune_held_out(labels)
    decisions = {lb.trace_id: lb.verdict == "pass" for lb in held}
    preview = propose_calibration(
        spec, labels, traces, client, evaluate_fn=lambda trace, **kw: decisions.get(trace.trace_id),
    )
    assert preview.tune_abstained == preview.tune_n > 0 and preview.after_held_out["n_abstained"] == 0
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "checks.yaml"
        save_checks(ChecksFile(checks=[spec]), path)
        original = path.read_bytes()
        with pytest.raises(ValueError, match="Tune"):
            apply_calibration(path, spec.id, preview)
        assert path.read_bytes() == original


@given(st.sampled_from(["model", "base_url", "rubric", "description", "name", "items", "examples",
                       "legacy", "abstention"]), st.booleans())
def test_stale_or_abstaining_judges_never_correct_rates_or_export_unknowns(change, passed):
    client = ConstantJudge(passed)
    spec = calibrated(client)
    vote = CheckVerdict(check_id="j", trace_id="a", passed=passed)
    assert spec.calibration_is_current(judge_backend_id(client))
    if change == "legacy":
        spec.calibration.judge_fingerprint = None
    elif change == "abstention":
        vote.abstained = True
    elif change == "examples":
        spec.examples.append({"label": "pass", "trace_id": "a"})
    elif change == "items":
        spec.items.append(ChecklistItem(id="q", question="Correct?"))
    elif change in ("model", "base_url"):
        setattr(client, change, "changed")
    else:
        setattr(spec, change, "changed")
    backend = judge_backend_id(client)
    assert not compute_per_check_calibrated_rates([vote], [spec], backend)["j"].is_bias_corrected
    assert not _compute_prod_pass_rate(int(vote.decision is True), 1, [spec], [vote], backend).is_bias_corrected
    lf = Mock()
    assert write_scores_to_langfuse(lf, [vote], {"a": trace()}) == int(not vote.abstained)
    assert lf.post.call_count == int(not vote.abstained)


@settings(max_examples=12, deadline=None)
@given(st.integers(2, 7), st.sampled_from(["extra", "missing", "duplicate", "changed"]))
def test_candidate_cannot_relabel_cases_change_inputs_or_hide_missing_rows(n, fault):
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        rows = [
            {"trace_id": str(i), "prompt": f"Question {i}", "response": "correct",
             "metadata": {"expected_answers": ["correct"]}}
            for i in range(n)
        ]
        path = root / "rows.jsonl"
        path.write_text("\n".join(map(json.dumps, rows)))
        ev = AutoEval(root)
        ev.import_traces(path)
        ev.discover()
        suite_lock.write_lock(root)
        assert all("expected_answers" not in json.dumps(r) for r in ev.inputs())
        rows[0].update(response="wrong", metadata={"expected_answers": ["wrong"]})
        path.write_text("\n".join(map(json.dumps, rows)))
        assert ev.run().compare(ev.evaluate(path)).summary()["broke"] == 1
        if fault == "extra":
            rows.append(dict(rows[0], trace_id="extra"))
        elif fault == "duplicate":
            rows.append(rows[0])
        elif fault == "missing":
            rows.pop()
        else:
            rows[0]["messages"] = [{"role": "user", "content": "different"},
                                   {"role": "assistant", "content": "correct"}]
        path.write_text("\n".join(map(json.dumps, rows)))
        with pytest.raises(ValueError):
            ev.evaluate(path, save="invalid")
        assert not suite_lock.verify_lock(root)
