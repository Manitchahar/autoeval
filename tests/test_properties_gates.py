"""Generated gates, measurement integrity, trial alignment, and replay contracts."""

from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from typer.testing import CliRunner

from autoeval import AutoEval, suite_lock
from autoeval.cli import app
from autoeval.comparison import Measurement, Observation
from autoeval.evaluators.runner import run_evals
from autoeval.generator.checks import save_checks
from autoeval.generator.dataset import save_regression_set
from autoeval.llm import LLMResponse
from autoeval.models import (
    CanonicalTrace,
    ChecksFile,
    CheckSpec,
    CheckVerdict,
    Message,
    RegressionCase,
    RegressionSet,
    ToolDefinition,
    TraceCapabilities,
    TraceLineage,
)
from autoeval.replay.step_replay import run_step_replay
from autoeval.store import AutoEvalStore

io = settings(max_examples=12, deadline=None)
bits = st.lists(st.booleans(), min_size=1, max_size=20)


def _row(case, check, votes):
    flaky = len(set(votes)) > 1
    return Observation(
        case_id=str(case),
        trace_id=str(case),
        check_id=str(check),
        reason="test",
        passed=None if flaky else votes[0],
        flaky=flaky,
        trial_passes=votes,
    )


@given(bits, st.data(), st.integers(1, 9))
def test_pass_at_k_requires_a_single_jointly_successful_trial(first, data, n):
    k = len(first)
    rows = [
        first,
        *data.draw(
            st.lists(st.lists(st.booleans(), min_size=k, max_size=k), min_size=n, max_size=n)
        ),
    ]
    joint = [all(column) for column in zip(*rows, strict=True)]
    result = Measurement(
        suite="s", trials=k, observations=[_row(0, i, row) for i, row in enumerate(rows)]
    )
    assert result.pass_at_k == float(any(joint))
    assert result.pass_pow_k == float(all(joint))
    assert result.flaky_rate == float(any(len(set(row)) > 1 for row in rows))
    assert result.pass_pow_k <= result.pass_at_k


@given(bits, st.integers(1, 10))
def test_invalid_trial_alignment_or_contradictory_scores_are_rejected(votes, excess):
    with pytest.raises(ValueError, match="Trial count"):
        Measurement(suite="s", trials=len(votes) + excess, observations=[_row(0, 0, votes)])
    row = _row(0, 0, votes).model_copy(update={"flaky": False, "passed": not votes[0]})
    with pytest.raises(ValueError, match="contradicts"):
        Measurement(suite="s", trials=len(votes), observations=[row])


def _measurement(states):
    rows = []
    for i, state in enumerate(states):
        row = _row(i, 0, [True, False] if state == "flaky" else [bool(state)] * 2)
        if state is None:
            row.passed = None
        rows.append(row)
    return Measurement(suite="s", trials=2, observations=rows)


def test_exhaustive_single_check_transition_table():
    # Four well-formed states per side. Enumerate the complete domain.
    for left, right, unverified in product(
        (True, False, "flaky", None), (True, False, "flaky", None), (0, 1)
    ):
        base, cand = _measurement([left]), _measurement([right])
        if unverified:
            cand.unverified_checks = ["0"]
        report = base.compare(cand)
        counts = report.summary(limit=0)
        uncertain = "flaky" in (left, right) or None in (left, right)
        broke = left is True and right is False
        assert counts["broke"] == int(broke)
        assert counts["fixed"] == int(left is False and right is True)
        assert (counts["status"] == "passed") == (
            not unverified and right is True and not uncertain
        )
        if broke or uncertain or unverified:
            with pytest.raises(AssertionError):
                report.assert_no_regressions()
        else:
            report.assert_no_regressions()


@settings(max_examples=35, deadline=None)
@given(
    st.lists(
        st.tuples(st.booleans() | st.none(), st.booleans() | st.none()), min_size=1, max_size=18
    )
)
def test_delta_uses_only_paired_decisions_and_regressions_survive_net_improvement(pairs):
    before, after = (_measurement(side) for side in zip(*pairs, strict=True))
    after.observations.reverse()
    diff = before.compare(after)
    deltas = [int(b) - int(a) for a, b in pairs if a is not None and b is not None]
    assert diff.stats["case_delta"] == pytest.approx(sum(deltas) / len(deltas) if deltas else 0)
    assert diff.summary(0)["broke"] == deltas.count(-1)
    assert diff.summary(0)["fixed"] == deltas.count(1)
    assert (diff.summary()["status"] == "regression") == (-1 in deltas)
    if any(None in pair for pair in pairs):
        with pytest.raises(AssertionError):
            diff.assert_no_regressions()


@given(bits, st.sampled_from(["duplicate", "omit", "suite", "trace", "check", "case"]))
def test_unpaired_or_duplicate_measurements_cannot_be_compared(values, change):
    base = _measurement(values)
    cand = base.model_copy(deep=True)
    if change == "duplicate":
        cand.observations.append(cand.observations[0])
    elif change == "omit":
        cand.observations.pop()
    elif change == "suite":
        cand.suite += "x"
    else:
        setattr(cand.observations[0], change + "_id", "other")
    with pytest.raises(ValueError):
        base.compare(cand)


def _trace(tid, answer="ok"):
    return CanonicalTrace(
        trace_id=tid,
        lineage=TraceLineage(external_trace_id=tid),
        messages=[
            Message(role=role, step_index=i, content=text)
            for i, (role, text) in enumerate(
                [
                    ("user", "first"),
                    ("assistant", answer),
                    ("user", "next"),
                    ("assistant", "suffix"),
                ]
            )
        ],
        tool_definitions=[ToolDefinition(name="lookup")],
        capabilities=TraceCapabilities(can_replay_step=True),
    )


def _suite(ids):
    checks = ChecksFile(
        checks=[CheckSpec(id="answer", name="Answer", type="regex", params={"pattern": "^ok$"})]
    )
    reg = RegressionSet(
        cases=[
            RegressionCase(case_id=t, trace_id=t, bucket="edge", replay_step_index=1) for t in ids
        ]
    )
    return checks, reg


@io
@given(
    st.sampled_from(["message", "metadata", "delete", "checks", "cases"]),
    st.integers(0, 4),
    st.integers(0, 100),
)
def test_frozen_suite_binds_every_case_even_at_zero_threshold(change, index, percent):
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        ev = AutoEval(root)
        traces = [_trace(str(i)) for i in range(5)]
        checks, reg = _suite([t.trace_id for t in traces])
        save_checks(checks, root / "checks.yaml")
        save_regression_set(reg, root / "regression_set.json")
        ev.store.upsert_traces(traces)
        suite_lock.write_lock(root)
        assert not suite_lock.verify_lock(root)
        if change in {"checks", "cases"}:
            file = root / ("checks.yaml" if change == "checks" else "regression_set.json")
            file.write_bytes(file.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
            assert not suite_lock.verify_lock(root)
            file.write_bytes(file.read_bytes() + b"\n")
        elif change == "delete":
            (root / "regression_set.json").unlink()
        else:
            if change == "message":
                traces[index].messages[0].content += " changed"
            else:
                traces[index].metadata["expected_answers"] = ["different"]
            ev.store.upsert_traces([traces[index]])
        assert suite_lock.verify_lock(root)
        with pytest.raises(ValueError):
            ev.run()
        for command in [["run", "--fail-under", str(percent / 100)], ["replay", "--step"]]:
            result = CliRunner().invoke(app, [*command, "--json", "--demo", "--root", tmp])
            assert result.exit_code == 1
        assert ev.store.get_latest_eval_run() is None


@settings(deadline=None, max_examples=32)
@given(bits, st.booleans())
def test_replay_uses_the_chosen_step_and_partitions_trials(votes, baseline):
    tr = _trace("t", "ok" if baseline else "fail")
    snapshot = tr.model_copy(deep=True)
    checks, reg = _suite(["t"])
    checks.checks.append(CheckSpec(id="err", name="Errors", type="no_tool_errors"))
    store = Mock(get_trace=Mock(return_value=tr))
    client = Mock()
    client.chat.side_effect = [LLMResponse(content="ok" if v else "fail") for v in votes]
    seen = []

    def score(trace, active, _client):
        assert [c.id for c in active] == ["answer"]
        seen.append(trace.messages[-1].content)
        return trace.messages[-1].content == "ok"

    summary = run_step_replay(
        store, reg, checks, client, k_trials=len(votes), evaluate_trace_fn=score
    )
    assert all(
        call.args[0] == [{"role": "user", "content": "first"}]
        for call in client.chat.call_args_list
    )
    assert seen[0] == ("ok" if baseline else "fail")
    assert seen[1:] == ["ok" if v else "fail" for v in votes]
    assert summary.new_pass_rate == pytest.approx(sum(votes) / len(votes))
    assert summary.flaky_count == int(len(set(votes)) > 1)
    assert summary.broke_count == int(baseline and not any(votes))
    assert summary.fixed_count == int(not baseline and all(votes))
    assert tr == snapshot


@given(st.sampled_from(["empty", "unknown", "duplicate", "no-trace", "short"]), st.integers(1, 20))
def test_incomplete_replay_never_approves_or_invokes_the_agent(fault, k):
    checks, reg = _suite(["t"])
    if fault == "empty":
        checks.checks.clear()
    if fault in ("unknown", "duplicate"):
        reg.cases[0].applicable_check_ids = ["other"] if fault == "unknown" else ["answer"] * 2
    store = Mock(get_trace=Mock(return_value=None if fault == "no-trace" else _trace("t")))
    client = Mock()
    with pytest.raises(ValueError):
        run_step_replay(store, reg, checks, client, k_trials=k, evaluate_trace_fn=lambda *_: [])
    client.chat.assert_not_called()
    store.save_replay_run.assert_not_called()


@given(bits, st.integers(1, 20))
def test_overlapping_pools_score_and_export_each_decision_once(abstentions, sample):
    traces = [_trace(str(i)) for i in range(len(abstentions))]
    checks, reg = _suite([t.trace_id for t in traces])
    store = Mock(spec=AutoEvalStore)
    store.list_traces.return_value = traces
    written = []

    def judge(trace, check, _client):
        return [
            CheckVerdict(
                trace_id=trace.trace_id,
                check_id=check[0].id,
                passed=True,
                abstained=abstentions[int(trace.trace_id)],
            )
        ]

    with patch("autoeval.evaluators.runner.evaluate_trace", side_effect=judge) as evaluate:
        result = run_evals(
            store,
            checks,
            reg,
            Mock(),
            prod_sample_size=sample,
            write_back_fn=lambda vs, _: written.extend(vs),
        )
    assert evaluate.call_count == len(traces) == len(result.verdicts)
    assert result.regression_passed == result.written_back_count == abstentions.count(False)
    assert sorted(int(v.trace_id) for v in written) == [
        i for i, a in enumerate(abstentions) if not a
    ]
