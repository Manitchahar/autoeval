"""Regression cases for false approvals through the public SDK."""

import json

import pytest

from autoeval import AutoEval
from autoeval.generator.checks import save_checks
from autoeval.generator.dataset import save_regression_set
from autoeval.llm import LLMResponse, judge_backend_id
from autoeval.models import (
    ChecksFile,
    CheckSpec,
    JudgeCalibrationMeta,
    RegressionCase,
    RegressionSet,
)


def _run(trace_id, result, command="pytest"):
    messages = [
        {"role": "user", "content": f"Test project {trace_id}"},
        {"role": "assistant", "tool_calls": [{
            "id": "call1",
            "function": {"name": "shell", "arguments": json.dumps({"command": command})},
        }]},
    ]
    if result is not None:
        messages.append({"role": "tool", "tool_call_id": "call1", "content": json.dumps(result)})
    messages.append({"role": "assistant", "content": "All tests passed."})
    schema = {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}
    return {
        "trace_id": trace_id,
        "messages": messages,
        "tools": [{"type": "function", "function": {"name": "shell", "parameters": schema}}],
    }


def _discover(root, *, bad_args=False):
    rows = [
        _run(str(i), {"exit_code": int(i == 0)}, False if bad_args and i == 1 else "pytest")
        for i in range(4)
    ]
    (root / "logs.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    ev = AutoEval(root)
    ev.import_traces("logs.jsonl")
    return ev.discover()


@pytest.mark.parametrize("result", [None, {"exit_code": "unknown"}, {"returncode": None}])
def test_unconfirmed_outcome_cannot_fix_a_failed_run(tmp_path, result):
    ev = _discover(tmp_path)
    candidate = ev.evaluate(lambda q: _run(q["trace_id"], result))
    assert candidate.summary()["inconclusive"] == 8
    assert candidate.pass_at_k == candidate.pass_pow_k == 0
    diff = ev.run().compare(candidate)
    assert diff.summary()["fixed"] == 0
    with pytest.raises(AssertionError):
        diff.assert_no_regressions()


@pytest.mark.parametrize("result", [
    {"exit_code": 1}, {"exit_code": "1"}, {"returncode": " -9 "}, {"status_code": "503"},
])
def test_numeric_and_text_errors_block_success_claims(tmp_path, result):
    ev = _discover(tmp_path)
    bad = ev.evaluate(lambda q: _run(q["trace_id"], result))
    assert bad.summary()["failed"] == 8
    assert ev.run().compare(bad).summary()["status"] == "regression"


def test_schema_violation_moving_to_a_different_failure_case(tmp_path):
    ev = _discover(tmp_path, bad_args=True)
    original = ev.run(save="main")
    assert len(original.observations) == 12
    repaired = ev.evaluate(lambda q: _run(q["trace_id"], {"exit_code": "0"}))
    assert original.compare(repaired).summary()["status"] == "passed"
    ev.evaluate(
        lambda q: _run(q["trace_id"], {"exit_code": 0}, False if q["trace_id"] == "0" else "pytest"),
        save="patch",
    )
    diff = ev.load("main").compare(ev.load("patch"))
    assert diff.summary()["fixed"] == 3
    assert diff.summary()["broke"] == 1
    assert diff.changes[0].trace_id == "0"
    assert "schema" in diff.changes[0].check_id


def test_live_rejection_overrides_good_calibration_in_saved_comparison(tmp_path):
    class Judge:
        reject = False

        def chat(self, messages, **kwargs):
            # An always-pass judge contradicts the known failure.
            transcript = messages[-1]["content"].split("TRACE TO EVALUATE:")[-1]
            passed = self.reject or "Wrong answer" not in transcript
            return LLMResponse(content=json.dumps({"passed": passed}), model="scripted")

    judge = Judge()
    ev = AutoEval(tmp_path, llm_client=judge)
    row = {"trace_id": "t", "prompt": "Capital of France?", "response": "Wrong answer"}
    clean = {"trace_id": "ok", "prompt": "Name the French capital.", "response": "Paris"}
    (tmp_path / "logs.jsonl").write_text(json.dumps(row) + "\n" + json.dumps(clean))
    ev.import_traces("logs.jsonl")
    check = CheckSpec(
        id="judge", name="Correctness", type="llm_judge", rubric="Reject incorrect answers.",
        examples=[{"label": "fail", "trace_id": "t", "excerpt": "Wrong answer"}],
        calibration=JudgeCalibrationMeta(
            held_out_tpr=1, held_out_tnr=1, held_out_n=40, held_out_n_fail=20, held_out_n_pass=20,
        ),
    )
    check.calibration.judge_fingerprint = check.judge_fingerprint()
    check.calibration.judge_backend = judge_backend_id(judge)
    save_checks(ChecksFile(checks=[check]), tmp_path / "checks.yaml")
    case = RegressionCase(case_id="a", trace_id="t", bucket="failure")
    save_regression_set(RegressionSet(cases=[case]), tmp_path / "regression_set.json")
    baseline = ev.run(save="main")
    assert baseline.compare(ev.evaluate(lambda _: "Paris")).summary()["status"] == "passed"
    judge.reject = True
    assert ev.validate()[0]["status"] == "rejected"
    ev.evaluate(lambda _: "Wrong answer", save="patch")
    report = ev.load("main").compare(ev.load("patch"))
    assert report.summary()["status"] == "inconclusive"
    assert report.unverified_checks == ["judge"]
    with pytest.raises(AssertionError):
        report.assert_no_regressions()
