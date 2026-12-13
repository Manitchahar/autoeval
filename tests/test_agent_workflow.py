"""End-to-end contracts for the SDK, shell and coding agents."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from autoeval import AutoEval, suite_lock
from autoeval import mcp_server as mcp
from autoeval.cli import app
from autoeval.config import APIConfig
from autoeval.llm import build_llm_client


def _write(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def _rows():
    return [
        {
            "trace_id": "a",
            "prompt": "Where is the show?",
            "response": "Paris",
            "metadata": {"expected_answers": ["London"]},
        },
        {
            "trace_id": "b",
            "prompt": "How many seats?",
            "response": "three",
            "metadata": {"expected_answers": ["3", "three"]},
        },
        {
            "trace_id": "c",
            "prompt": "城市？",
            "response": "北京",
            "metadata": {"expected_answers": ["北京"]},
        },
        {
            "trace_id": "d",
            "prompt": "价格？",
            "response": "5",
            "metadata": {"expected_answers": ["5"]},
        },
    ]


def _cli(root, *args, exit_code=0):
    result = CliRunner().invoke(app, [*args, "--root", str(root), "--json"])
    assert result.exit_code == exit_code, (args, result.output, result.exception)
    return json.loads(result.output)


@pytest.fixture
def ev(tmp_path):
    workspace = AutoEval(tmp_path)
    workspace.import_traces(_write(tmp_path / "source.jsonl", _rows()))
    return workspace.discover()


def test_user_workflow_through_cli(tmp_path):
    _write(tmp_path / "traces.jsonl", _rows())
    scan = _cli(tmp_path, "discover", "--path", "traces.jsonl")
    assert scan["status"] == "validated"
    assert _cli(tmp_path, "validate")["checks"][0]["observed_failures"] == 1
    assert _cli(tmp_path, "freeze")["lock"]["inputs"]
    baseline = _cli(tmp_path, "baseline", "--save", "main")
    assert baseline["failed"] == 1 and baseline["cases"] == 4
    assert _cli(tmp_path, "run", "--frozen", "--fail-under", "1", exit_code=1)["threshold_failed"]
    assert _cli(tmp_path, "baseline", "--save", "main", exit_code=2)["status"] == "error"
    rows = _rows()
    rows[0]["response"] = "  LONDON "
    rows[1]["response"] = "4"
    rows[1]["metadata"]["expected_answers"] = ["4"]  # Must be ignored.
    _write(tmp_path / "candidate.jsonl", rows)
    candidate = _cli(tmp_path, "evaluate", "--target", "candidate.jsonl", "--save", "patch")
    assert candidate["failed"] == 1
    diff = _cli(tmp_path, "compare", "main", "patch", exit_code=1)
    assert diff["fixed"] == diff["broke"] == 1
    case = diff["changes"][0]["case_id"]
    assert not _cli(tmp_path, "explain", "patch", case)["observations"][0]["passed"]
    assert _cli(tmp_path, "inputs", "--limit", "1")["inputs"][0]["messages"][-1]["role"] == "user"


def test_callable_does_not_get_reference_or_mutate_original(ev):
    def candidate(request):
        assert "metadata" not in request
        assert request["messages"][-1]["role"] == "user"
        request["messages"].clear()
        return {"a": "London", "b": "3", "c": "北京", "d": "5"}[request["trace_id"]]

    before = ev.run(save="start")
    after = ev.evaluate(candidate, trials=3, save="changed")
    comparison = before.compare(after)
    assert comparison.summary()["fixed"] == 1
    comparison.assert_no_regressions()
    assert ev.run() == before
    assert ev.load("changed") == after
    assert ev.store.get_trace("a").messages[-1].content == "Paris"


def test_missing_duplicate_and_extra_candidates_fail_closed(ev):
    for rows in (_rows()[1:], _rows() + [_rows()[0]], _rows() + [{"trace_id": "x"}]):
        with pytest.raises(ValueError):
            ev.evaluate(_write(ev.root / "bad.jsonl", rows))
    with pytest.raises(ValueError, match="changed the user"):
        ev.evaluate(
            lambda r: {
                "messages": [
                    {"role": "user", "content": "other"},
                    {"role": "assistant", "content": "London"},
                ]
            }
        )
    with pytest.raises(ValueError):
        ev.run(save="../overwrite")


def test_detect_flakes_and_changed_suite(ev):
    baseline = ev.run()
    answers = iter(["London", "Paris"])
    result = ev.evaluate(lambda r: next(answers) if r["trace_id"] == "a" else "wrong", trials=2)
    diff = baseline.compare(result)
    assert diff.summary()["flaky"] == 1
    with pytest.raises(AssertionError):
        diff.assert_no_regressions()
    with (ev.root / "checks.yaml").open("a") as f:
        f.write("\n# v2")
    with pytest.raises(ValueError):
        baseline.compare(ev.run())


def test_mcp_uses_same_contract(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _write(tmp_path / "rows.jsonl", _rows())
    assert mcp.import_traces("rows.jsonl")["imported_count"] == 4
    assert mcp.discover()["status"] == "validated"
    assert mcp.baseline("main")["cases"] == 4
    assert mcp.evaluate_candidate("rows.jsonl", "pr")["cases"] == 4
    assert mcp.compare("main", "pr")["status"] == "remaining_failures"
    assert "verdicts" not in mcp.run_evals()
    assert "London" not in json.dumps(mcp.candidate_inputs())
    suite_lock.write_lock(tmp_path)
    with pytest.raises(ValueError, match="separate workspace"):
        mcp.import_traces("rows.jsonl")


def test_demo_is_never_an_implicit_api_fallback(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        build_llm_client(APIConfig()).chat([])


def test_empty_replies_and_latency(tmp_path: Path):
    rows = [
        {
            "trace_id": str(i),
            "prompt": f"question {i}",
            "response": "" if i == 1 else "Hi",
            "latency_ms": 30000 if i == 0 else 100,
        }
        for i in range(8)
    ]
    ev = AutoEval(tmp_path)
    ev.import_traces(_write(tmp_path / "rows.jsonl", rows))
    ev.discover()
    assert len(ev.validate()) == 2
    diff = ev.run().compare(ev.evaluate(lambda r: "hello"))
    assert diff.summary()["inconclusive"] == len(rows)
    with pytest.raises(AssertionError):
        diff.assert_no_regressions()


def test_bad_import_does_not_create_success(tmp_path):
    (tmp_path / "empty.jsonl").write_text("not json\n{}\n", encoding="utf-8")
    result = _cli(tmp_path, "discover", "--path", "empty.jsonl", exit_code=2)
    assert result["status"] == "error"


def test_clean_conversations_get_a_structural_smoke_test(tmp_path):
    rows = [
        {"id": i, "prompt": text, "response": "Fine"}
        for i, text in enumerate(["城市？", "价格？", "地址？"])
    ]
    ev = AutoEval(tmp_path)
    ev.import_traces(_write(tmp_path / "input.jsonl", rows))
    ev.discover()
    before = ev.run()
    assert before.summary()["cases"] == 3
    assert before.compare(ev.evaluate(lambda r: "  ")).summary()["broke"] == 3


def test_report_escapes_untrusted_content(ev, tmp_path):
    from autoeval.comparison_report import render_comparison

    before = ev.run()
    after = ev.evaluate(lambda r: "wrong")
    after.observations[0].reason = "<script>alert(1)</script>"
    path = tmp_path / "diff.html"
    render_comparison(path, "main", "patch", before, after, before.compare(after))
    page = path.read_text(encoding="utf-8")
    assert "<script>" not in page and "&lt;script&gt;" in page


def test_non_demo_refund_is_not_a_food_delivery_workflow(tmp_path):
    from autoeval.importers.jsonl import parse_trace_record
    from autoeval.scanner.deterministic import scan_trace_deterministic
    from autoeval.scanner.discovery import _suggest_check_and_questions

    trace = parse_trace_record(
        {
            "messages": [
                {
                    "role": "assistant",
                    "tool_calls": [
                        {"id": "a", "name": "issue_refund", "arguments": {"ticket": "TR-1"}}
                    ],
                }
            ]
        },
        1,
    )
    assert "skipped_order_verification" not in {f.rule_id for f in scan_trace_deterministic(trace)}
    *_, questions = _suggest_check_and_questions(
        "wrong_train", "Wrong train", "Train ticket", "llm"
    )
    assert "rain/weather" not in str(questions)


def test_judge_protocol_error_is_not_a_failed_application(ev):
    from autoeval.evaluators.judge import evaluate_llm_judge
    from autoeval.llm import LLMResponse
    from autoeval.models import CheckSpec

    class BadClient:
        def chat(self, *args, **kwargs):
            return LLMResponse(content='{"passed": "unknown"}')

    check = CheckSpec(id="j", name="judge", type="llm_judge")
    with pytest.raises(ValueError, match="valid boolean"):
        evaluate_llm_judge(check, ev.store.list_traces()[0], BadClient())


def test_cli_adapter_and_evidence(tmp_path, ev, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "example_router.py").write_text(
        "def route(text):\n    print('debug')\n    return 'unmatched'\n", encoding="utf-8"
    )
    args = [
        "evaluate",
        "--text-agent",
        "example_router:route",
        "--trials",
        "2",
        "--save",
        "sample",
        "--json",
    ]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.exception
    assert json.loads(result.stdout)["failed"] == 4
    run = ev.load("sample")
    case = next(o.case_id for o in run.observations if o.trace_id == "a")
    assert "evidence" not in _cli(tmp_path, "explain", "sample", case)
    details = _cli(tmp_path, "explain", "sample", case, "--evidence")
    assert details["evidence"]["actual"] == "unmatched"
    assert details["evidence"]["expected"] == ["London"]


def test_repeated_question_with_distinct_answers_keeps_the_failure(tmp_path):
    row = {"prompt": "Which route?", "metadata": {"expected_answers": ["billing"]}}
    rows = [dict(row, trace_id="1", response="billing"), dict(row, trace_id="2", response="sales")]
    ev = AutoEval(tmp_path)
    ev.import_traces(_write(tmp_path / "source.jsonl", rows))
    result = ev.discover().run().summary()
    assert result["cases"] == 2 and result["failed"] == 1
