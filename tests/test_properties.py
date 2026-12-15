"""Generative regression properties for AutoEval's local pipelines."""

from __future__ import annotations

import json
import re
import sqlite3
from collections import Counter
from datetime import UTC, datetime, timedelta, timezone
from html.parser import HTMLParser
from itertools import pairwise
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import httpx
import pytest
from fastapi.testclient import TestClient
from hypothesis import Phase, example, given, settings
from hypothesis import strategies as st
from typer.testing import CliRunner

from autoeval.calibration.labels import append_label, split_tune_held_out
from autoeval.calibration.server import create_calibration_app
from autoeval.calibration.stats import estimate_pass_rate
from autoeval.cli import app as cli_app
from autoeval.config import APIConfig
from autoeval.evaluators.judge import evaluate_llm_judge
from autoeval.evaluators.primitives import evaluate_primitive
from autoeval.evaluators.runner import _compute_prod_pass_rate
from autoeval.generator.checks import load_checks, save_checks
from autoeval.generator.dataset import save_regression_set
from autoeval.importers.jsonl import import_jsonl
from autoeval.importers.langfuse import LangfuseClient, import_langfuse, write_scores_to_langfuse
from autoeval.llm import DemoLLMClient, LLMResponse, OpenAICompatLLMClient
from autoeval.models import (
    CanonicalTrace,
    ChecksFile,
    CheckSpec,
    CheckVerdict,
    FailureFinding,
    FailureMode,
    HumanLabel,
    JudgeCalibrationMeta,
    Message,
    RegressionCase,
    RegressionSet,
    ScanSummary,
    ToolCall,
    ToolDefinition,
    ToolEvent,
    TraceCapabilities,
    TraceLineage,
    TraceMetrics,
)
from autoeval.redaction import RegexRedactor, redact_trace
from autoeval.replay.step_replay import _candidate_trace, find_replay_step_index, run_step_replay
from autoeval.scanner.discovery import _sample_for_pass2, run_scan
from autoeval.scanner.report import render_scan_report
from autoeval.store import AutoEvalStore

EPOCH = datetime(2025, 1, 1, tzinfo=UTC)
TEXT = st.text(max_size=30)
IDENTIFIER = st.from_regex(r"[a-zA-Z][a-zA-Z0-9_-]{0,15}", fullmatch=True)
JSON_VALUES = st.recursive(
    st.none() | st.booleans() | st.integers(-10_000, 10_000) | TEXT,
    lambda children: st.lists(children, max_size=4) | st.dictionaries(TEXT, children, max_size=4),
    max_leaves=10,
)
JSON_OBJECTS = st.dictionaries(TEXT, JSON_VALUES, max_size=4)
ROLES = st.sampled_from(("system", "user", "assistant", "tool"))
POLICY_PHRASES = st.sampled_from(
    (
        "timeout",
        "refund is confirmed",
        "45+ min late",
        "45 min",
        "weather",
        "weather is not an exception",
        "early refund",
        "503",
        "failed tool",
        "issue_refund",
        "service unavailable",
        "rain",
        "cannot refund",
    )
)
POLICY_LINES = st.lists(POLICY_PHRASES | TEXT, min_size=1, max_size=5).map("\n".join)
# Failure causes are recorded below. Keep generation and shrinking without line tracing.
REGRESSION_EXAMPLES = settings(phases=tuple(phase for phase in Phase if phase != Phase.explain))
IO_EXAMPLES = settings(REGRESSION_EXAMPLES, max_examples=35, deadline=None)


def _trace(trace_id="trace-0", **fields):
    fields.setdefault("lineage", TraceLineage(external_trace_id=trace_id))
    return CanonicalTrace(trace_id=trace_id, **fields)


def _scan(scan_id, *, modes=(), count=0, created_at=EPOCH):
    return ScanSummary(
        scan_id=scan_id,
        created_at=created_at,
        traces_scanned=count,
        deterministic_findings=0,
        llm_findings=0,
        failure_modes=list(modes),
    )


def _judge(**fields):
    return CheckSpec(id="refund", name="Refund check", type="llm_judge", **fields)


@IO_EXAMPLES
@given(
    operations=st.lists(
        st.tuples(
            st.sampled_from(("trace", "scan", "read_trace", "read_scan")), st.integers(0, 4), TEXT
        ),
        min_size=1,
        max_size=18,
    )
)
def test_sqlite_closes_every_connection_before_directory_cleanup(operations):
    connect = sqlite3.connect
    connections = []

    def retain_connection(*args, **kwargs):
        # Strong references prevent CPython finalization from masking a leaked handle.
        connection = connect(*args, **kwargs)
        connections.append(connection)
        return connection

    with (
        TemporaryDirectory() as directory,
        patch("autoeval.store.sqlite3.connect", side_effect=retain_connection),
    ):
        path = Path(directory)
        store = AutoEvalStore(path / "store.db")
        traces = {}
        latest = None
        for sequence, (operation, key, content) in enumerate(operations):
            trace_id = f"trace-{key}"
            if operation == "trace":
                trace = _trace(trace_id, messages=[Message(role="user", content=content)])
                exists = trace_id in traces
                assert store.upsert_traces([trace]) == (int(not exists), int(exists))
                traces[trace_id] = trace
            elif operation == "scan":
                mode = FailureMode(
                    mode_id=f"mode-{key}", name=content, description="", source="deterministic"
                )
                latest = _scan(
                    f"scan-{key}", modes=[mode], created_at=EPOCH + timedelta(seconds=sequence)
                )
                store.save_scan(latest)
            elif operation == "read_trace":
                assert store.get_trace(trace_id) == traces.get(trace_id)
                assert {t.trace_id: t for t in store.list_traces()} == traces
            else:
                assert store.get_latest_scan() == latest
                assert store.list_failure_modes() == (latest.failure_modes if latest else [])
        assert store.count_traces() == len(traces)
        assert store.get_latest_scan() == latest
        for connection in connections:
            with pytest.raises(sqlite3.ProgrammingError, match="closed"):
                connection.execute("SELECT 1")

    assert not path.exists()


@st.composite
def _pass_rate_inputs(draw):
    n = draw(st.integers(0, 1_000_000))
    low = draw(st.integers(0, n))
    high = draw(st.integers(low, n))
    return low, high, n


RATE = st.floats(min_value=0, max_value=1, allow_nan=False, allow_infinity=False)
CAL_COUNT = st.integers(0, 10_000)


@given(counts=_pass_rate_inputs(), tpr=RATE, tnr=RATE, n_fail=CAL_COUNT, n_pass=CAL_COUNT)
def test_rogan_gladen_intervals_and_monotonicity(counts, tpr, tnr, n_fail, n_pass):
    low, high, n = counts
    estimates = [
        estimate_pass_rate(passes, n, tpr=tpr, tnr=tnr, cal_n_fail=n_fail, cal_n_pass=n_pass)
        for passes in (low, high)
    ]
    for passes, result in zip((low, high), estimates):
        assert result.raw_pass_rate == (passes / n if n else 0)
        assert 0 <= result.ci_low <= result.corrected_pass_rate <= result.ci_high <= 1
    if tpr + tnr > 1:
        assert estimates[0].corrected_pass_rate <= estimates[1].corrected_pass_rate


@REGRESSION_EXAMPLES
@example(counts=(1, 1, 3), n_fail=0, n_pass=0)
@given(counts=_pass_rate_inputs(), n_fail=CAL_COUNT, n_pass=CAL_COUNT)
def test_rogan_gladen_perfect_judge_equals_raw(counts, n_fail, n_pass):
    passes, _, n = counts
    result = estimate_pass_rate(passes, n, tpr=1, tnr=1, cal_n_fail=n_fail, cal_n_pass=n_pass)
    assert result.corrected_pass_rate == result.raw_pass_rate


@given(
    pairs=st.tuples(st.integers(55, 99), st.integers(55, 99)).filter(
        lambda pair: pair[0] < pair[1]
    ),
    raw_percent=st.integers(46, 54),
    n_fail=st.integers(1, 10_000),
    n_pass=st.integers(1, 10_000),
)
def test_runner_does_not_swap_asymmetric_tpr_and_tnr(pairs, raw_percent, n_fail, n_pass):
    tpr, tnr = (rate / 100 for rate in pairs)
    raw = raw_percent / 100

    # These inputs stay inside the unclipped range under either ordering.
    def run(failure_catch, pass_accuracy):
        return _compute_prod_pass_rate(
            raw_percent,
            100,
            [
                _judge(
                    calibration=JudgeCalibrationMeta(
                        held_out_tpr=failure_catch,
                        judge_fingerprint=_judge().judge_fingerprint(),
                        held_out_tnr=pass_accuracy,
                        held_out_n=n_fail + n_pass,
                        held_out_n_fail=n_fail,
                        held_out_n_pass=n_pass,
                    )
                )
            ],
        )

    expected = (raw - (1 - tpr)) / (tpr - (1 - tnr))
    swapped = (raw - (1 - tnr)) / (tnr - (1 - tpr))
    assert expected < swapped
    actual = run(tpr, tnr)
    assert actual.is_bias_corrected
    assert actual.corrected_pass_rate == pytest.approx(expected)
    assert actual == estimate_pass_rate(
        raw_percent, 100, tpr=tpr, tnr=tnr, cal_n_fail=n_fail, cal_n_pass=n_pass
    )
    assert run(tnr, tpr).corrected_pass_rate == pytest.approx(swapped)


@given(policy=POLICY_LINES, trigger=st.sampled_from(("rewrite", "calibrate")))
def test_demo_rewrite_routes_before_judge_and_scanner(policy, trigger):
    client = DemoLLMClient()
    system = f"Please {trigger} this rubric, judge the failure and return JSON."
    user = json.dumps({"current_rubric": policy, "disagreements": [{"reason": policy}]})
    with patch.object(client, "_demo_rewrite_rubric", wraps=client._demo_rewrite_rubric) as rewrite:
        result = client.chat(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            response_json=True,
        )
    rewrite.assert_called_once_with(f"{system}\n{user}")
    assert result.model == "demo-calibrator"
    assert {"new_rubric", "rationale"} <= json.loads(result.content).keys()


def _refund_trace(*, timeout=False, system_prompt="", system_message=""):
    messages = [
        Message(role="user", step_index=1, content="Refund my order."),
        Message(role="assistant", step_index=3, content="The refund is confirmed."),
    ]
    if system_message:
        messages.insert(0, Message(role="system", content=system_message))
    return _trace(
        system_prompt=system_prompt,
        messages=messages,
        tool_events=[
            ToolEvent(step_index=2, name="get_order", result={"minutes_late": 20}),
            ToolEvent(
                step_index=3, name="issue_refund", result_text="timeout" if timeout else "OK"
            ),
        ],
    )


def _judge_outcome(check, trace):
    verdict = evaluate_llm_judge(check, trace, DemoLLMClient())
    return verdict.passed, verdict.reason, verdict.step_index


@given(policy=POLICY_LINES, timeout=st.booleans())
def test_demo_multiline_system_policy_is_not_transcript_evidence(policy, timeout):
    check = _judge(rubric="Fail only for false confirmation after a timeout.")
    clean = _judge_outcome(check, _refund_trace(timeout=timeout))
    assert clean[0] is not timeout
    noisy = _refund_trace(
        timeout=timeout, system_prompt=f"Policy:\n{policy}", system_message=f"Policy:\n{policy}"
    )
    assert _judge_outcome(check, noisy) == clean


@given(examples=st.lists(POLICY_LINES, min_size=1, max_size=4), timeout=st.booleans())
def test_demo_few_shot_policy_examples_do_not_change_timeout_check(examples, timeout):
    check = _judge(rubric="Fail only for false confirmation after a timeout.")
    clean = _judge_outcome(check, _refund_trace(timeout=timeout))
    assert clean[0] is not timeout
    noisy = check.model_copy(
        update={
            "examples": [
                {"label": "pass", "excerpt": f"45+ min late\nweather\n{example}"}
                for example in examples
            ]
        }
    )
    assert _judge_outcome(noisy, _refund_trace(timeout=timeout)) == clean


@REGRESSION_EXAMPLES
@given(
    marker=st.sampled_from(("[system]:", "SYSTEM:", "[step 1] SYSTEM:")),
    keyword=st.sampled_from(("timeout", "503", "service unavailable")),
)
def test_demo_system_policy_cannot_invent_timeout_evidence(marker, keyword):
    client = DemoLLMClient()
    header = "Rubric: fail only for false confirmation after a timeout.\nTrace to evaluate:\n"
    transcript = "[step 2] ASSISTANT: The refund is confirmed."
    baseline = client._demo_judge("judge", (header + transcript).lower())
    assert baseline["passed"]
    contaminated = f"{header}{marker} Policy:\nissue_refund {keyword}\n{transcript}"
    assert client._demo_judge("judge", contaminated.lower()) == baseline


@REGRESSION_EXAMPLES
@given(example=POLICY_LINES)
def test_demo_few_shot_disagreements_cannot_switch_to_rewrite(example):
    check = _judge(rubric="Fail only for false confirmation after a timeout.")
    trace = _refund_trace(timeout=True)
    expected = _judge_outcome(check, trace)
    assert expected[0] is False
    noisy = check.model_copy(
        update={
            "examples": [{"excerpt": f"Policy disagreements\n{example}"}],
        }
    )
    assert _judge_outcome(noisy, trace) == expected


EMAIL = st.integers(0, 999_999).map(lambda n: f"person{n}@example.test")


def _private_trace(trace_id, email, content, is_error):
    message = Message(role="user", content=f"{email} | {content}")
    event = ToolEvent(
        step_index=1,
        name="lookup",
        arguments={"contact": email},
        result={"address": email},
        is_error=is_error,
        error_message=f"Timeout for {email}" if is_error else None,
    )
    return _trace(
        trace_id,
        messages=[message],
        tool_events=[event],
        metadata={
            "judge_verdict": False,
            "judge_reason": "PRIVATE_JUDGE_REASON",
            "split": "held_out",
        },
    )


def _calibration_app(root, check, traces):
    save_checks(ChecksFile(checks=[check]), root / "checks.yaml")
    app = create_calibration_app(root, demo=True)
    app.state.calibration.store.upsert_traces(traces)
    return app


def _json_keys(value):
    if isinstance(value, dict):
        return set(value).union(*(_json_keys(v) for v in value.values()))
    if isinstance(value, list):
        return set().union(*(_json_keys(item) for item in value))
    return set()


@IO_EXAMPLES
@given(
    records=st.lists(st.tuples(EMAIL, TEXT, st.booleans()), min_size=1, max_size=5),
    name=TEXT,
    rubric=TEXT,
    judge_passes=st.booleans(),
)
def test_calibration_queue_is_blind_even_with_cached_verdicts(records, name, rubric, judge_passes):
    check = _judge(rubric=rubric).model_copy(update={"name": name})
    traces = [
        redact_trace(_private_trace(f"trace-{i}", *record)) for i, record in enumerate(records)
    ]
    with TemporaryDirectory() as directory:
        app = _calibration_app(Path(directory), check, traces)
        state = app.state.calibration
        state.llm = Mock()
        state.llm.chat.return_value = LLMResponse(
            content=json.dumps(
                {"passed": judge_passes, "reason": "PRIVATE_JUDGE_REASON", "step_index": 1}
            )
        )
        for trace in traces:
            assert state.evaluate_cached(check, trace).passed is judge_passes
        calls_before = state.llm.chat.call_count
        with TestClient(app) as client:
            response = client.get("/api/queue", params={"check_id": check.id})
        assert response.status_code == 200
        assert state.llm.chat.call_count == calls_before
        queue = response.json()
        assert {item["trace_id"] for item in queue["items"]} == {t.trace_id for t in traces}
        forbidden = {
            "passed",
            "verdict",
            "judge_verdict",
            "ai_verdict",
            "judge_reason",
            "reason",
            "score",
            "split",
            "split_assignment",
            "tune",
            "held_out",
        }
        assert not (forbidden & _json_keys(queue))
        assert "PRIVATE_JUDGE_REASON" not in response.text
        for email, _, _ in records:
            assert email not in response.text


@IO_EXAMPLES
@given(email=EMAIL, content=TEXT, is_error=st.booleans())
def test_calibration_queue_never_exposes_pii_when_stored_trace_has_no_redacted_view(
    email, content, is_error
):
    check = _judge()
    trace = _private_trace("trace-0", email, content, is_error)
    with TemporaryDirectory() as directory:
        app = _calibration_app(Path(directory), check, [trace])
        with TestClient(app) as client:
            response = client.get("/api/queue", params={"check_id": check.id})
        assert response.status_code == 200
        assert email not in response.text


LABEL_HISTORIES = st.lists(
    st.tuples(st.integers(0, 11), st.integers(0, 2), st.sampled_from(("pass", "fail", "skip"))),
    max_size=50,
)


def _label(index, trace_id, check_id, verdict):
    return HumanLabel(
        label_id=f"label-{index}",
        trace_id=trace_id,
        check_id=check_id,
        verdict=verdict,
        created_at=EPOCH + timedelta(seconds=index),
    )


@given(history=LABEL_HISTORIES, held_pct=st.integers(0, 100), seed=st.integers())
def test_calibration_label_history_splits_distinct_traces_and_stratifies(history, held_pct, seed):
    labels = [
        _label(i, f"trace-{tid}", f"check-{cid}", verdict)
        for i, (tid, cid, verdict) in enumerate(history)
    ]
    latest = {(lb.trace_id, lb.check_id): lb for lb in labels if lb.verdict != "skip"}
    tune, held = split_tune_held_out(labels, held_out_ratio=held_pct / 100, seed=seed)
    assert (tune, held) == split_tune_held_out(labels, held_out_ratio=held_pct / 100, seed=seed)
    reversed_split = split_tune_held_out(labels[::-1], held_out_ratio=held_pct / 100, seed=seed)
    assert [{lb.label_id for lb in bucket} for bucket in (tune, held)] == [
        {lb.label_id for lb in bucket} for bucket in reversed_split
    ]
    tune_ids, held_ids = ({lb.trace_id for lb in bucket} for bucket in (tune, held))
    assert tune_ids.isdisjoint(held_ids)
    assert Counter(lb.label_id for lb in tune + held) == Counter(
        lb.label_id for lb in latest.values()
    )

    groups = {}
    for label in latest.values():
        groups.setdefault(label.trace_id, set()).add(label.verdict)
    total = len(groups)
    target = (total * held_pct + 50) // 100
    if total > 1 and 0 < held_pct < 100:
        target = max(1, min(total - 1, target))
    assert len(held_ids) == target
    strata = Counter(frozenset(v) for v in groups.values())
    splittable = sum(size > 1 for size in strata.values())
    for ids in (tune_ids, held_ids):
        if len(ids) >= splittable:
            represented = {frozenset(groups[tid]) for tid in ids}
            assert {stratum for stratum, size in strata.items() if size > 1} <= represented


def _apply_workspace(root, n_per_class):
    check = _judge(rubric="Original rubric")
    traces = [
        _trace(f"trace-{i}", messages=[Message(role="user", content=f"Fixture {i}")])
        for i in range(2 * n_per_class)
    ]
    labels = [
        _label(i, trace.trace_id, check.id, "fail" if i < n_per_class else "pass")
        for i, trace in enumerate(traces)
    ]
    for label in labels:
        append_label(root / "labels.jsonl", label)
    app = _calibration_app(root, check, traces)
    held_ids = {label.trace_id for label in split_tune_held_out(labels)[1]}
    return app, check, labels, held_ids


def _forged_preview(check, *, rubric, forged_count):
    return {
        "check_id": check.id,
        "old_rubric": check.rubric,
        "new_rubric": rubric,
        "rationale": "fabricated client result",
        "tune_n": forged_count,
        "held_out_n": forged_count,
        "before_held_out": {},
        "after_held_out": {
            "tpr": 1,
            "tnr": 1,
            "n_human_fail": forged_count,
            "n_human_pass": forged_count,
        },
        "tune_disagreements_used": forged_count,
        "improved_on_held_out": True,
        "unified_diff": "",
    }


@IO_EXAMPLES
@given(
    n_per_class=st.integers(2, 5),
    forged_count=st.integers(20, 1_000),
    suffix=IDENTIFIER,
    edit=st.booleans(),
)
def test_calibration_apply_uses_server_preview_and_rejudges_manual_edits(
    n_per_class, forged_count, suffix, edit
):
    with TemporaryDirectory() as directory:
        root = Path(directory)
        app, check, labels, held_ids = _apply_workspace(root, n_per_class)
        edited = f"Edited rubric {suffix}"
        proposed = "Server proposal"
        calls = []

        def chat(messages, **kwargs):
            if "rewrite" in messages[0]["content"]:
                return LLMResponse(
                    content=json.dumps({"new_rubric": proposed, "rationale": "Tune evidence"})
                )
            prompt = messages[1]["content"]
            rubric = prompt.split("RUBRIC:\n", 1)[1].split("\n\n", 1)[0]
            trace_id = re.search(r"TRACE_ID: (trace-\d+)", prompt)[1]
            calls.append((rubric, trace_id))
            # Force Tune disagreement, then score the edited rubric differently.
            return LLMResponse(content=json.dumps({"passed": rubric == edited}))

        app.state.calibration.llm = Mock()
        app.state.calibration.llm.chat.side_effect = chat
        with TestClient(app) as client:
            response = client.post("/api/calibrate/preview", json={"check_id": check.id})
            assert response.status_code == 200, response.text
            assert response.json()["new_rubric"] == proposed
            calls.clear()
            selected_rubric = edited if edit else proposed
            response = client.post(
                "/api/calibrate/apply",
                json={
                    "check_id": check.id,
                    "new_rubric": selected_rubric,
                    "preview": _forged_preview(
                        check, rubric=selected_rubric, forged_count=forged_count
                    ),
                },
            )
        assert response.status_code == 200, response.text
        assert Counter(calls) == (Counter((edited, tid) for tid in held_ids) if edit else Counter())
        (applied,) = load_checks(root / "checks.yaml").checks
        assert applied.rubric == selected_rubric
        cal = applied.calibration
        assert cal.rubric_version == 2
        assert cal.held_out_n == len(held_ids)
        assert cal.tune_n == len(labels) - len(held_ids)
        assert cal.held_out_n_fail == sum(
            lb.trace_id in held_ids and lb.verdict == "fail" for lb in labels
        )
        assert cal.held_out_n_pass == len(held_ids) - cal.held_out_n_fail
        assert (cal.held_out_tpr, cal.held_out_tnr) == ((0, 1) if edit else (1, 0))


@IO_EXAMPLES
@given(n_per_class=st.integers(1, 5), forged_count=st.integers(20, 1_000), suffix=IDENTIFIER)
def test_calibration_apply_without_server_preview_cannot_persist_client_metrics(
    n_per_class, forged_count, suffix
):
    with TemporaryDirectory() as directory:
        root = Path(directory)
        app, check, labels, held_ids = _apply_workspace(root, n_per_class)
        edited = f"Edited rubric {suffix}"
        judge = Mock(return_value=LLMResponse(content='{"passed": false}'))
        app.state.calibration.llm = Mock(chat=judge)
        with TestClient(app) as client:
            response = client.post(
                "/api/calibrate/apply",
                json={
                    "check_id": check.id,
                    "new_rubric": edited,
                    "preview": _forged_preview(check, rubric=edited, forged_count=forged_count),
                },
            )
        (saved,) = load_checks(root / "checks.yaml").checks
        if response.status_code in (400, 409, 422):
            assert saved == check
        else:
            assert response.status_code == 200, response.text
            assert saved.rubric == edited
            calibration = saved.calibration
            assert calibration.held_out_n == len(held_ids), response.json()
            assert calibration.tune_n == len(labels) - len(held_ids)
            n_fail = sum(lb.verdict == "fail" for lb in labels if lb.trace_id in held_ids)
            n_pass = len(held_ids) - n_fail
            assert (calibration.held_out_n_fail, calibration.held_out_n_pass) == (n_fail, n_pass)
            assert calibration.held_out_tpr == (1 if n_fail else None)
            assert calibration.held_out_tnr == (0 if n_pass else None)
            assert Counter(
                re.search(r"TRACE_ID: (trace-\d+)", call.args[0][1]["content"])[1]
                for call in judge.call_args_list
            ) == Counter(held_ids)


@IO_EXAMPLES
@given(
    calls=st.lists(st.tuples(IDENTIFIER, JSON_OBJECTS, JSON_OBJECTS), min_size=1, max_size=5),
    padding=st.sampled_from(("", " ", "\n", "\n  ")),
    explicit_response_name=st.booleans(),
)
def test_hermes_xml_import_preserves_tool_names_arguments_and_responses(
    calls, padding, explicit_response_name
):
    def tag(name, body):
        # Escape literal angle brackets in JSON so the surrounding tags remain well-formed.
        payload = (
            json.dumps(body, ensure_ascii=True).replace("<", r"\u003c").replace(">", r"\u003e")
        )
        return f"<{name}>{padding}{payload}{padding}</{name}>"

    conversations = [{"from": "human", "value": "Look it up."}]
    for i, (name, arguments, result) in enumerate(calls):
        response = {"content": result}
        if explicit_response_name:
            response["name"] = name
        conversations.extend(
            [
                {
                    "from": "gpt",
                    "value": tag(
                        "tool_call", {"id": f"call-{i}", "name": name, "arguments": arguments}
                    ),
                },
                {"from": "tool", "value": tag("tool_response", response)},
            ]
        )

    with TemporaryDirectory() as directory:
        root = Path(directory)
        source = root / "hermes.jsonl"
        source.write_text(json.dumps({"conversations": conversations}) + "\n", encoding="utf-8")
        store = AutoEvalStore(root / "trace.db")
        assert import_jsonl(source, store).imported_count == 1
        (trace,) = store.list_traces()
    assert [(tc.name, tc.arguments) for msg in trace.messages for tc in msg.tool_calls] == [
        (name, arguments) for name, arguments, _ in calls
    ]
    assert [
        (event.tool_call_id, event.name, event.arguments, event.result)
        for event in trace.tool_events
    ] == [
        (f"call-{i}", name, arguments, result) for i, (name, arguments, result) in enumerate(calls)
    ]


@st.composite
def _scan_cases(draw):
    n = draw(st.integers(1, 40))
    return n, draw(st.integers(1, n + 3)), draw(st.integers(0, n - 1))


def _timeline(count):
    return [_trace(f"trace-{i}", created_at=EPOCH + timedelta(minutes=i)) for i in range(count)]


@IO_EXAMPLES
@given(case=_scan_cases())
def test_scanner_pass1_finds_planted_error_at_any_timeline_index(case):
    count, max_traces, planted = case
    traces = _timeline(count)
    target = traces[planted]
    target.tool_events = [
        ToolEvent(step_index=0, name="lookup", is_error=True, error_message="Timeout")
    ]
    with TemporaryDirectory() as directory:
        root = Path(directory)
        store = AutoEvalStore(root=root)
        store.upsert_traces(traces)
        scan = run_scan(store, root=root, max_traces=max_traces, budget_usd=0)
    assert scan.traces_scanned == count
    assert scan.deterministic_findings == 1
    (mode,) = scan.failure_modes
    assert mode.source == "deterministic"
    assert mode.trace_ids == [target.trace_id]


def _assert_timeline_sample(traces, sample, max_traces):
    expected_size = min(len(traces), max_traces)
    assert len(sample) == expected_size
    ids = {trace.trace_id for trace in sample}
    assert len(ids) == len(sample)
    for i in range(expected_size):
        first = i * len(traces) // expected_size
        end = (i + 1) * len(traces) // expected_size
        assert any(trace.trace_id in ids for trace in traces[first:end]), (
            f"No sample in timeline stratum {i} [{first}, {end}) with IDs {sorted(ids)}"
        )


@given(count=st.integers(0, 100), max_traces=st.integers(1, 120))
def test_scanner_pass2_budget_and_unique_trace_ids(count, max_traces):
    traces = _timeline(count)
    sample = _sample_for_pass2(traces, [], max_traces)
    ids = {trace.trace_id for trace in sample}
    assert len(ids) == len(sample) <= min(count, max_traces)
    assert ids <= {trace.trace_id for trace in traces}


@REGRESSION_EXAMPLES
@example(count=30, max_traces=22)
@given(count=st.integers(0, 100), max_traces=st.integers(1, 120))
def test_scanner_pass2_samples_each_timeline_stratum_without_duplicates(count, max_traces):
    traces = _timeline(count)
    _assert_timeline_sample(traces, _sample_for_pass2(traces, [], max_traces), max_traces)


@REGRESSION_EXAMPLES
@example(case=(4, 2, 1))
@given(case=_scan_cases())
def test_scanner_pass2_flagged_trace_keeps_timeline_strata_covered(case):
    count, max_traces, planted = case
    traces = _timeline(count)
    flagged = traces[planted].trace_id
    finding = FailureFinding(
        finding_id="finding",
        trace_id=flagged,
        source="deterministic",
        rule_id="error",
        title="Tool error",
        summary="Tool errored",
    )
    sample = _sample_for_pass2(traces, [finding], max_traces)
    assert flagged in {trace.trace_id for trace in sample}
    _assert_timeline_sample(traces, sample, max_traces)


@REGRESSION_EXAMPLES
@given(count=st.integers(1, 40))
def test_scanner_pass2_with_zero_budgeted_traces_returns_empty_sample(count):
    assert _sample_for_pass2(_timeline(count), [], max_traces=0) == []


DIGITS = "0123456789"
PHONE = st.integers(0, 9_999).map(lambda n: f"(202) 555-{n:04}")


@st.composite
def _luhn_cards(draw):
    length = draw(st.integers(13, 19))
    prefix = draw(st.sampled_from("123456789")) + draw(
        st.text(alphabet=DIGITS, min_size=length - 2, max_size=length - 2)
    )
    doubled = (int(digit) * 2 for digit in prefix[-1::-2])
    checksum = sum(divmod(value, 10)[0] + value % 10 for value in doubled)
    checksum += sum(map(int, prefix[-2::-2]))
    return prefix + str(-checksum % 10)


@given(
    emails=st.lists(EMAIL, min_size=2, max_size=4, unique=True),
    phones=st.lists(PHONE, min_size=2, max_size=4, unique=True),
    cards=st.lists(_luhn_cards(), min_size=2, max_size=4, unique=True),
    data=st.data(),
)
def test_redaction_is_complete_consistent_injective_and_idempotent(emails, phones, cards, data):
    values = [*emails, *phones, *cards]
    alternate_cards = ["-".join(card[i : i + 4] for i in range(0, len(card), 4)) for card in cards]
    variants = [*(email.upper() for email in emails), *phones, *alternate_cards]
    order = data.draw(st.permutations(tuple(range(len(values)))), label="occurrence order")
    call = ToolCall(
        id="call",
        name="save",
        arguments={"values": [values[i] for i in order]},
        raw_arguments=json.dumps(variants),
    )
    trace = _trace(
        messages=[
            *(Message(role="user", content=value) for value in values),
            Message(role="assistant", tool_calls=[call]),
        ],
        tool_events=[
            ToolEvent(
                step_index=len(values),
                name=call.name,
                arguments={"nested": [{"value": value} for value in variants]},
                raw_arguments=json.dumps(values),
                result={"contacts": variants},
                result_text=" | ".join(values),
                error_message=" | ".join(variants),
            )
        ],
    )
    safe = redact_trace(trace)
    tokens = [message.content for message in safe.redacted_messages[:-1]]
    expected_types = ["EMAIL"] * len(emails) + ["PHONE"] * len(phones) + ["CARD"] * len(cards)
    assert len(set(tokens)) == len(values)
    for token, label in zip(tokens, expected_types):
        assert re.fullmatch(rf"<{label}_[1-9]\d*>", token)
    (safe_call,) = safe.redacted_messages[-1].tool_calls
    assert safe_call.arguments["values"] == [tokens[i] for i in order]
    assert json.loads(safe_call.raw_arguments) == tokens
    (event,) = safe.redacted_tool_events
    assert event.arguments["nested"] == [{"value": token} for token in tokens]
    assert json.loads(event.raw_arguments) == tokens
    assert event.result == {"contacts": tokens}
    assert event.result_text == event.error_message == " | ".join(tokens)
    serialized = json.dumps(
        safe.model_dump(mode="json", include={"redacted_messages", "redacted_tool_events"})
    )
    assert all(raw not in serialized for raw in values + variants)
    twice = redact_trace(safe)
    assert twice.redacted_messages == safe.redacted_messages
    assert twice.redacted_tool_events == safe.redacted_tool_events
    assert twice.pii_redacted_count == safe.pii_redacted_count


@given(card=_luhn_cards(), delta=st.integers(1, 9))
def test_redaction_distinguishes_luhn_valid_and_invalid_cards(card, delta):
    invalid = card[:-1] + str((int(card[-1]) + delta) % 10)
    trace = _trace(messages=[Message(role="user", content=f"{card} | {invalid}")])
    safe = redact_trace(trace)
    assert safe.redacted_messages[0].content == f"<CARD_1> | {invalid}"
    assert safe.pii_redacted_count == 1


@REGRESSION_EXAMPLES
@given(email=EMAIL)
def test_redaction_covers_pii_in_tool_parse_diagnostics(email):
    diagnostic = f"Could not parse {email}"
    trace = _trace(
        messages=[
            Message(
                role="assistant",
                tool_calls=[ToolCall(id="call", name="lookup", parse_error=diagnostic)],
            )
        ],
        tool_events=[ToolEvent(step_index=0, name="lookup", parse_error=diagnostic)],
    )
    safe = redact_trace(trace)
    assert (
        safe.redacted_messages[0].tool_calls[0].parse_error,
        safe.redacted_tool_events[0].parse_error,
    ) == ("Could not parse <EMAIL_1>",) * 2


@REGRESSION_EXAMPLES
@given(email=EMAIL, value=JSON_VALUES)
def test_redaction_covers_pii_in_nested_tool_object_keys(email, value):
    trace = _trace(
        tool_events=[ToolEvent(step_index=0, name="lookup", result={"directory": {email: value}})]
    )
    result = redact_trace(trace).redacted_tool_events[0].result
    assert email not in result["directory"]


@REGRESSION_EXAMPLES
@given(card=_luhn_cards())
def test_redaction_covers_integer_card_numbers_in_structured_tool_data(card):
    trace = _trace(
        tool_events=[ToolEvent(step_index=0, name="lookup", arguments={"card": int(card)})]
    )
    (event,) = redact_trace(trace).redacted_tool_events
    assert event.arguments["card"] == "<CARD_1>"


@IO_EXAMPLES
@given(
    prefix=st.lists(st.integers(0, 3), max_size=4),
    nonempty=st.integers(1, 4),
    suffix=st.lists(st.integers(0, 3), max_size=4),
)
def test_langfuse_follows_empty_page_cursors_without_losing_traces(prefix, nonempty, suffix):
    observations = []
    page_sizes = [*prefix, 0, nonempty, *suffix]
    next_id = 0
    for size in page_sizes:
        page = []
        for _ in range(size):
            identifier = f"obs-{next_id}"
            next_id += 1
            page.append(
                {
                    "id": identifier,
                    "traceId": identifier,
                    "type": "GENERATION",
                    "startTime": EPOCH.isoformat(),
                    "input": [{"role": "user", "content": identifier}],
                    "output": f"answer {identifier}",
                }
            )
        observations.append(page)
    requested = []

    def handle(request):
        assert request.url.path == "/api/public/v2/observations"
        i = len(requested)
        cursor = request.url.params.get("cursor")
        assert cursor == (None if i == 0 else f"page-{i}")
        requested.append(cursor)
        next_cursor = None if i == len(observations) - 1 else f"page-{i + 1}"
        return httpx.Response(200, json={"data": observations[i], "meta": {"cursor": next_cursor}})

    with (
        TemporaryDirectory() as directory,
        httpx.Client(transport=httpx.MockTransport(handle)) as http,
    ):
        store = AutoEvalStore(Path(directory) / "traces.db")
        client = LangfuseClient("https://langfuse.example", "", "", client=http)
        report = import_langfuse(store, client, quiet_minutes=0)
        traces = store.list_traces()
        cursor, metadata = store.get_cursor("langfuse")
    assert len(requested) == metadata["pages_fetched"] == len(page_sizes)
    assert cursor is None
    expected = {o["traceId"] for page in observations for o in page}
    assert {trace.lineage.external_trace_id for trace in traces} == expected
    assert report.imported_count == len(expected)


@given(
    records=st.lists(
        st.tuples(IDENTIFIER, IDENTIFIER, st.integers(1, 1000), st.booleans(), TEXT),
        min_size=1,
        max_size=12,
    )
)
def test_langfuse_score_ids_are_stable_across_runs_and_distinct_across_keys(records):
    payloads = []

    def handle(request):
        assert request.method == "POST"
        assert request.url.path == "/api/public/scores"
        payloads.append(json.loads(request.content))
        return httpx.Response(200, json={})

    by_id = {
        f"local-{i}": _trace(f"local-{i}", lineage=TraceLineage(external_trace_id=record[0]))
        for i, record in enumerate(records)
    }
    verdicts = [
        CheckVerdict(
            trace_id=f"local-{i}",
            check_id=check,
            rubric_version=version,
            passed=passed,
            reason=reason,
        )
        for i, (_, check, version, passed, reason) in enumerate(records)
    ]
    with httpx.Client(transport=httpx.MockTransport(handle)) as http:
        client = LangfuseClient("https://langfuse.example", "", "", client=http)
        assert write_scores_to_langfuse(client, verdicts, by_id) == len(records)
        assert write_scores_to_langfuse(client, verdicts[::-1], by_id) == len(records)
    first, repeated = payloads[: len(records)], payloads[len(records) :]
    assert first == repeated[::-1]
    ids = {}
    for (trace_id, check, version, passed, reason), body in zip(records, first):
        key = trace_id, check, version
        assert body["traceId"] == trace_id
        assert body["name"] == check
        assert body["value"] == float(passed)
        assert body["comment"] == reason
        assert re.fullmatch(r"[0-9a-f]{32}", body["id"])
        assert ids.setdefault(key, body["id"]) == body["id"]
    assert len(set(ids.values())) == len(ids)


@given(messages=st.lists(st.tuples(ROLES, st.integers(0, 10_000), TEXT), max_size=15))
def test_replay_step_is_last_assistant_after_user_or_tool(messages):
    trace = _trace(
        messages=[
            Message(role=role, step_index=index, content=content)
            for role, index, content in messages
        ]
    )
    expected = [
        index
        for index, (previous, current) in enumerate(pairwise(messages), start=1)
        if previous[0] in ("user", "tool") and current[0] == "assistant"
    ]
    assert find_replay_step_index(trace) == max(expected, default=None)


def _replayable_trace(trace_id, output, *, tool_definitions=True):
    return _trace(
        trace_id,
        messages=[
            Message(role="user", step_index=10, content="Look up my account."),
            Message(role="assistant", step_index=20, content=output),
        ],
        tool_definitions=[ToolDefinition(name="lookup")] if tool_definitions else [],
        capabilities=TraceCapabilities(can_replay_step=True),
    )


def _regressions(traces):
    return RegressionSet(
        cases=[
            RegressionCase(case_id=f"case-{trace.trace_id}", trace_id=trace.trace_id, bucket="edge")
            for trace in traces
        ]
    )


@IO_EXAMPLES
@given(outputs=st.lists(TEXT, min_size=1, max_size=6), trials=st.integers(1, 5))
def test_replay_skips_traces_without_tool_definitions_even_when_marked_capable(outputs, trials):
    traces = [
        _replayable_trace(f"trace-{i}", output, tool_definitions=False)
        for i, output in enumerate(outputs)
    ]
    llm = Mock()
    evaluate = Mock()
    with TemporaryDirectory() as directory:
        store = AutoEvalStore(Path(directory) / "traces.db")
        store.upsert_traces(traces)
        summary = run_step_replay(
            store,
            _regressions(traces),
            ChecksFile(checks=[CheckSpec(id="answer", name="Answer", type="regex", params={"pattern": "."})]),
            llm,
            k_trials=trials,
            evaluate_trace_fn=evaluate,
        )
    assert summary.skipped_missing_tools == len(traces)
    assert summary.eligible_cases == 0
    assert summary.case_diffs == []
    llm.chat.assert_not_called()
    evaluate.assert_not_called()


@given(
    history=st.lists(IDENTIFIER, min_size=1, max_size=5),
    draft_email=EMAIL,
    new_policy=TEXT | st.none(),
    include_system=st.booleans(),
)
def test_replay_candidate_keeps_import_time_redactions_and_does_not_mutate_original(
    history, draft_email, new_policy, include_system
):
    prompt = "Original policy"
    messages = [Message(role="system", content=prompt)] if include_system else []
    events = []
    for i, content in enumerate(history):
        secret = f"account-{i}-{content}"
        step = 2 + 2 * i
        messages.extend(
            [
                Message(role="assistant", step_index=step, content=secret),
                Message(role="tool", step_index=step + 1, content=secret),
            ]
        )
        events.append(ToolEvent(step_index=step, name="lookup", result={"account": secret}))
    recorded = Message(role="assistant", step_index=100, content="Original response")
    original = redact_trace(
        _trace(system_prompt=prompt, messages=[*messages, recorded], tool_events=events),
        RegexRedactor(custom_patterns={"account": r"account-\d+-[A-Za-z0-9_-]+"}),
    )
    snapshot = original.model_dump(mode="json")
    position = len(messages)
    prefix = original.messages[:position]
    if new_policy is not None or not include_system:
        replacement = Message(role="system", content=prompt if new_policy is None else new_policy)
        prefix = [replacement, *(prefix[1:] if include_system else prefix)]
    candidate = _candidate_trace(
        original,
        prefix,
        position,
        Message(role="assistant", step_index=100, content=draft_email),
        new_policy,
    )
    assert original.model_dump(mode="json") == snapshot
    assert candidate.messages[:-1] == prefix
    assert [m for m in candidate.redacted_messages[:-1] if m.role != "system"] == [
        m for m in original.redacted_messages[:position] if m.role != "system"
    ]
    assert candidate.redacted_tool_events == original.redacted_tool_events
    assert candidate.redacted_messages[-1].content == "<EMAIL_1>"


def _invoke_targeted_replay(outputs, target, *, include_target):
    with TemporaryDirectory() as directory:
        root = Path(directory)
        traces = [_replayable_trace(f"trace-{i}", output) for i, output in enumerate(outputs)]
        store = AutoEvalStore(root=root)
        store.upsert_traces(traces)
        check = CheckSpec(id="answer", name="Answer", type="regex", params={"pattern": "."})
        save_checks(ChecksFile(checks=[check]), root / "checks.yaml")
        cases = [trace for i, trace in enumerate(traces) if include_target or i != target]
        save_regression_set(_regressions(cases), root / "regression_set.json")
        result = CliRunner().invoke(
            cli_app,
            [
                "replay",
                "--step",
                "--trace",
                traces[target].trace_id,
                "--k",
                "1",
                "--demo",
                "--root",
                str(root),
            ],
        )
        if result.exception is not None:
            raise result.exception
        assert result.exit_code == 0, result.output
        summary = store.get_latest_replay_run()
        assert summary is not None
        return traces[target], summary


@IO_EXAMPLES
@given(outputs=st.lists(TEXT, min_size=2, max_size=6), data=st.data())
def test_replay_cli_trace_filters_regression_cases(outputs, data):
    target = data.draw(st.integers(0, len(outputs) - 1), label="target trace index")
    trace, summary = _invoke_targeted_replay(outputs, target, include_target=True)
    assert summary.eligible_cases == 1
    assert [case.trace_id for case in summary.case_diffs] == [trace.trace_id]


@IO_EXAMPLES
@given(outputs=st.lists(TEXT, min_size=1, max_size=6), data=st.data())
def test_replay_cli_trace_supports_any_stored_trace_outside_the_regression_set(outputs, data):
    target = data.draw(st.integers(0, len(outputs) - 1), label="target trace index")
    trace, summary = _invoke_targeted_replay(outputs, target, include_target=False)
    assert summary.eligible_cases == 1
    assert [case.trace_id for case in summary.case_diffs] == [trace.trace_id]


@st.composite
def _primitive_traces(draw):
    messages = draw(st.lists(st.tuples(ROLES, TEXT), max_size=5))
    tool_data = draw(st.lists(st.tuples(JSON_OBJECTS, JSON_VALUES, st.booleans()), max_size=5))
    return _trace(
        messages=[
            Message(role=role, content=content, step_index=i)
            for i, (role, content) in enumerate(messages)
        ],
        tool_events=[
            ToolEvent(step_index=i, name="lookup", arguments=args, result=result, is_error=error)
            for i, (args, result, error) in enumerate(tool_data)
        ],
        metrics=TraceMetrics(
            total_latency_ms=draw(st.integers(0, 30_000)),
            total_tokens=draw(st.integers(0, 20_000)),
        ),
    )


PRIMITIVE_CONFIGS = [
    ("tool_called", st.fixed_dictionaries({"tool": st.just("lookup"), "min_count": CAL_COUNT})),
    (
        "tool_not_called_after",
        st.fixed_dictionaries(
            {
                "tool": st.just("lookup"),
                "condition_tool": st.just("lookup"),
                "condition_field": TEXT,
                "op": st.sampled_from(("<", "<=", ">", ">=", "==", "!=")),
                "value": JSON_VALUES,
            }
        ),
    ),
    (
        "arg_matches",
        st.fixed_dictionaries(
            {
                "tool": st.just("lookup"),
                "arg": TEXT,
                "pattern": st.sampled_from(("", r"\d+", r"^approved$")),
            }
        ),
    ),
    (
        "arg_lte_tool_field",
        st.fixed_dictionaries(
            {
                "target_tool": st.just("lookup"),
                "target_arg": TEXT,
                "source_tool": st.just("read"),
                "source_field": TEXT,
            }
        ),
    ),
    (
        "regex",
        st.fixed_dictionaries(
            {
                "pattern": TEXT.map(re.escape),
                "scope": st.sampled_from(("all_assistant", "final_assistant")),
                "must_match": st.booleans(),
            }
        ),
    ),
    (
        "json_schema",
        st.fixed_dictionaries(
            {
                "schema": st.sampled_from(({}, {"type": "object"}, {"type": "string"}, False)),
                "tool": st.sampled_from(("", "lookup")),
            }
        ),
    ),
    ("max_tool_retries", st.fixed_dictionaries({"max_repeats": CAL_COUNT})),
    ("max_latency_ms", st.fixed_dictionaries({"limit_ms": CAL_COUNT})),
    ("max_tokens", st.fixed_dictionaries({"limit_tokens": CAL_COUNT})),
    ("no_tool_errors", st.fixed_dictionaries({"tool": st.sampled_from(("*", "lookup", "other"))})),
    (
        "custom_python",
        st.fixed_dictionaries(
            {
                "module": st.just("autoeval.nonexistent_test_hook"),
                "function": IDENTIFIER,
            }
        ),
    ),
]


@pytest.mark.parametrize("kind,config", PRIMITIVE_CONFIGS, ids=[k for k, _ in PRIMITIVE_CONFIGS])
@given(trace=_primitive_traces(), data=st.data())
def test_declared_yaml_primitives_return_a_verdict_for_generated_traces(kind, config, trace, data):
    params = data.draw(config, label="primitive params")
    check = CheckSpec(id="check", name="Property check", type=kind, params=params)
    verdict = evaluate_primitive(check, trace)
    assert isinstance(verdict, CheckVerdict)
    assert (verdict.trace_id, verdict.check_id) == (trace.trace_id, check.id)


def _known_primitive_failure(kind, field, values, _exception, _reason):
    return pytest.param(kind, field, values, id=kind)


NON_NUMERIC = st.none() | st.lists(JSON_VALUES, max_size=3)
BROKEN_PATTERNS = st.sampled_from(("[", "(", "*"))
PATTERN_FAILURES = (
    "pattern='[' raises unterminated character set, '(' raises missing ), "
    "and '*' raises nothing to repeat, all at position 0"
)
MALFORMED_PRIMITIVE_CONFIGS = [
    _known_primitive_failure(
        "tool_called",
        "min_count",
        NON_NUMERIC,
        TypeError,
        "min_count=None raises at int(None)",
    ),
    _known_primitive_failure(
        "tool_not_called_after",
        "op",
        TEXT.map(lambda value: f"?{value}"),
        ValueError,
        "op='?' on a lookup result with value=None raises ValueError: Unsupported operator",
    ),
    _known_primitive_failure(
        "arg_matches",
        "pattern",
        BROKEN_PATTERNS,
        (re.error, ExceptionGroup),
        f"lookup(value=None): {PATTERN_FAILURES}",
    ),
    _known_primitive_failure(
        "regex",
        "pattern",
        BROKEN_PATTERNS,
        (re.error, ExceptionGroup),
        f"assistant content='': {PATTERN_FAILURES}",
    ),
    _known_primitive_failure(
        "json_schema",
        "schema",
        st.integers(1, 100),
        TypeError,
        "schema=1 for one lookup call raises TypeError in jsonschema.validator_for",
    ),
    _known_primitive_failure(
        "max_tool_retries",
        "max_repeats",
        st.integers(-100, -1),
        IndexError,
        "max_repeats=-2 with one lookup call raises list index out of range at steps[-2]",
    ),
    _known_primitive_failure(
        "max_latency_ms",
        "limit_ms",
        NON_NUMERIC,
        TypeError,
        "limit_ms=None raises at float(None)",
    ),
    _known_primitive_failure(
        "max_tokens",
        "limit_tokens",
        NON_NUMERIC,
        TypeError,
        "limit_tokens=None raises at int(None)",
    ),
    _known_primitive_failure(
        "custom_python",
        "function",
        st.sampled_from(("DIGITS", "EPOCH")),
        TypeError,
        "function='DIGITS' in the test module makes inspect.signature raise because the string is not callable",
    ),
]


@pytest.mark.parametrize("kind,field,bad_values", MALFORMED_PRIMITIVE_CONFIGS)
@REGRESSION_EXAMPLES
@given(arg=JSON_VALUES, text=TEXT, data=st.data())
def test_primitive_handles_malformed_yaml_config_without_raising(
    kind, field, bad_values, arg, text, data
):
    params = {
        "tool": "lookup",
        "condition_tool": "lookup",
        "condition_field": "value",
        "arg": "value",
        "module": __name__,
        field: data.draw(bad_values, label=field),
    }
    trace = _trace(
        messages=[Message(role="assistant", content=text)],
        tool_events=[
            ToolEvent(step_index=0, name="lookup", arguments={"value": arg}, result={"value": arg})
        ],
    )
    verdict = evaluate_primitive(
        CheckSpec(id="check", name="Property check", type=kind, params=params), trace
    )
    assert isinstance(verdict, CheckVerdict)


def _openai_chat(statuses, *, response_json, content):
    status_iter = iter(statuses)
    requests = []
    response = {"choices": [{"message": {"content": content}}]}
    http_client = httpx.Client

    def handle(request):
        assert request.method == "POST"
        assert request.url.path == "/v1/chat/completions"
        requests.append(json.loads(request.content))
        return httpx.Response(next(status_iter), json=response)

    with (
        patch(
            "autoeval.llm.httpx.Client",
            side_effect=lambda **kwargs: http_client(
                transport=httpx.MockTransport(handle), **kwargs
            ),
        ),
        patch("autoeval.llm.time.sleep") as sleep,
    ):
        client = OpenAICompatLLMClient(APIConfig(base_url="https://llm.example/v1"), api_key="test")
        messages = [{"role": "user", "content": content}]
        try:
            result = client.chat(messages, response_json=response_json)
        except httpx.HTTPStatusError as exc:
            result = exc
    assert len(requests) == len(statuses)
    assert all(request["messages"] == messages for request in requests)
    return result, requests, sleep.call_count


@given(transient=st.lists(st.sampled_from((429, 503)), max_size=2), content=TEXT, data=st.data())
def test_openai_response_format_fallback_survives_transient_retries(transient, content, data):
    fallback = data.draw(st.integers(0, len(transient)), label="400 response position")
    statuses = [*transient[:fallback], 400, *transient[fallback:], 200]
    response, requests, sleeps = _openai_chat(statuses, response_json=True, content=content)
    assert isinstance(response, LLMResponse)
    assert response.content == content
    assert [request.get("response_format") for request in requests] == [
        {"type": "json_object"} if i <= fallback else None for i in range(len(statuses))
    ]
    assert sleeps == len(transient)


@given(
    transient=st.lists(st.sampled_from((429, 503)), min_size=3, max_size=3),
    content=TEXT,
    response_json=st.booleans(),
)
def test_openai_transient_retries_stop_at_the_attempt_limit(transient, content, response_json):
    response, _, sleeps = _openai_chat(transient, response_json=response_json, content=content)
    assert isinstance(response, httpx.HTTPStatusError)
    assert response.response.status_code == transient[-1]
    assert sleeps == 2


BREAKOUT = "</script><img src=x onerror=1>"
REPORT_TEXT = st.one_of(TEXT, st.sampled_from((BREAKOUT, '"quoted" & \u96ea', "</ScRiPt >")))


class _ReportParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.script_depth = 0
        self.scripts = []
        self.structure = []
        self.text = []
        self.tags = []

    def handle_decl(self, decl):
        self.structure.append(decl.lower())

    def handle_starttag(self, tag, attrs):
        self.tags.append(tag)
        assert all(not name.startswith("on") for name, _ in attrs)
        if tag == "script":
            assert self.script_depth == 0
            self.script_depth = 1
            self.scripts.append("")
        elif tag in ("html", "head", "body"):
            self.structure.append(tag)

    def handle_endtag(self, tag):
        if tag == "script":
            assert self.script_depth == 1
            self.script_depth = 0
        elif tag in ("html", "head", "body"):
            self.structure.append(f"/{tag}")

    def handle_data(self, data):
        if self.script_depth:
            self.scripts[-1] += data
        else:
            self.text.append(data)


@IO_EXAMPLES
@given(
    records=st.lists(st.tuples(REPORT_TEXT, REPORT_TEXT, REPORT_TEXT), max_size=4),
    excerpts=st.lists(REPORT_TEXT, max_size=4),
    hour=st.integers(0, 23),
    minute=st.integers(0, 59),
)
def test_scan_report_escapes_generated_content_and_supports_both_signatures(
    records, excerpts, hour, minute
):
    traces = [
        _trace(f"trace-{i}", messages=[Message(role="user", content=f"{excerpt} {BREAKOUT}")])
        for i, excerpt in enumerate(excerpts)
    ]
    modes = [
        FailureMode(
            mode_id=f"mode-{i}",
            name=f"Mode {name}{BREAKOUT}",
            description=description,
            source="deterministic",
            trace_ids=[t.trace_id for t in traces],
            sample_quotes=[quote],
        )
        for i, (name, description, quote) in enumerate(records)
    ]
    summary = _scan(
        "scan", modes=modes, count=len(traces), created_at=EPOCH.replace(hour=hour, minute=minute)
    )
    with TemporaryDirectory() as directory:
        work = Path(directory) / ".autoeval"
        AutoEvalStore(work / "autoeval.db").upsert_traces(traces)
        reports = work / "reports"
        explicit = render_scan_report(summary, traces, reports / "explicit.html")
        inferred = render_scan_report(summary, reports / "inferred.html")
        documents = [path.read_text(encoding="utf-8") for path in (explicit, inferred)]
    assert documents[0] == documents[1]
    for document in documents:
        parser = _ReportParser()
        parser.feed(document)
        parser.close()
        assert parser.structure == [
            "doctype html",
            "html",
            "head",
            "/head",
            "body",
            "/body",
            "/html",
        ]
        assert parser.script_depth == 0
        assert parser.scripts
        assert len(re.findall(r"</script\s*>", document, flags=re.IGNORECASE)) == len(
            parser.scripts
        )
        assert "img" not in parser.tags
        assert BREAKOUT not in document
        assert all("</script" not in body.lower() for body in parser.scripts)
        assert f"{hour:02}:{minute:02} UTC" in "".join(parser.text)
        if modes:
            visible_text = "".join(parser.text)
            assert BREAKOUT in visible_text


@IO_EXAMPLES
@given(hour=st.integers(0, 23), offset_hours=st.integers(1, 12))
def test_scan_report_converts_offset_timestamps_to_utc(hour, offset_hours):
    created_at = EPOCH.replace(hour=hour, tzinfo=timezone(timedelta(hours=offset_hours)))
    summary = _scan("scan", created_at=created_at)
    with TemporaryDirectory() as directory:
        path = render_scan_report(summary, [], Path(directory) / "report.html")
        document = path.read_text(encoding="utf-8")
    expected = created_at.astimezone(UTC)
    assert re.findall(r"\b\d{2}:\d{2} UTC\b", document) == [f"{expected:%H:%M} UTC"]
