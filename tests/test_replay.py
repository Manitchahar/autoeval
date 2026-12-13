from __future__ import annotations

import sys
from pathlib import Path
from statistics import pstdev
from typing import Any

import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from autoeval.config import AutoEvalConfig, LangfuseConfig
from autoeval.evaluators.runner import evaluate_trace
from autoeval.generator.checks import save_checks
from autoeval.generator.dataset import save_regression_set
from autoeval.generator.guide import generate_evals_guide
from autoeval.importers.base import finalize_trace
from autoeval.llm import LLMResponse
from autoeval.models import (
    CanonicalTrace,
    ChecksFile,
    CheckSpec,
    Message,
    RegressionCase,
    RegressionSet,
    ToolCall,
    ToolDefinition,
    TraceLineage,
)
from autoeval.replay.step_replay import find_replay_step_index, run_step_replay
from autoeval.store import AutoEvalStore

_TOOL_RESULT = '{ "abbrev": "  C", "records": [1, 2, 3] }'


def _trace(trace_id: str, output: str, *, tools: bool = True) -> CanonicalTrace:
    return finalize_trace(CanonicalTrace(
        trace_id=trace_id, lineage=TraceLineage(external_trace_id=trace_id),
        system_prompt="original policy",
        tool_definitions=[ToolDefinition(name="lookup"), ToolDefinition(name="approve")]
        if tools else [],
        messages=[
            Message(role="system", step_index=10, content="original policy"),
            Message(role="user", step_index=20, content="Can I proceed?"),
            Message(role="assistant", step_index=30, tool_calls=[
                ToolCall(id="recorded-lookup", name="lookup", raw_arguments='{ "key": "X" }'),
            ]),
            Message(role="tool", step_index=40, content=_TOOL_RESULT, tool_call_id="recorded-lookup"),
            Message(role="assistant", step_index=50, content=output, tool_calls=[
                ToolCall(id="old-approve", name="approve"),
            ]),
            Message(role="tool", step_index=60, content="suffix result", tool_call_id="old-approve"),
        ],
    ))


def _regression_set(*traces: CanonicalTrace) -> RegressionSet:
    return RegressionSet(cases=[
        RegressionCase(
            case_id=f"case-{trace.trace_id}", trace_id=trace.trace_id, bucket="edge",
            applicable_check_ids=["answer"],
        )
        for trace in traces
    ])


_CHECKS = ChecksFile(checks=[
    CheckSpec(id="answer", name="Approve", type="regex", params={"pattern": "^approved$"}),
    CheckSpec(id="other", name="Other case", type="regex", params={"pattern": "^never$"}),
])


class _ScriptedClient:
    def __init__(self, outputs: list[str]) -> None:
        self.outputs = iter(outputs)
        self.requests: list[tuple[list[dict[str, Any]], dict[str, Any]]] = []

    def chat(self, messages: list[dict[str, Any]], **kwargs: Any) -> LLMResponse:
        self.requests.append((messages, kwargs))
        return LLMResponse(
            content=next(self.outputs), cost_usd=0.01, latency_ms=50.0, model="trial-model",
            tool_calls=[{"id": "candidate-approve", "name": "approve", "arguments": {"ok": True}}],
        )


def test_replay_skips_eval_only_traces_without_tool_schemas(tmp_path: Path) -> None:
    trace = _trace("eval-only", "approved", tools=False)
    assert not trace.capabilities.can_replay_step
    store = AutoEvalStore(root=tmp_path)
    store.upsert_traces([trace])
    client = _ScriptedClient([])

    summary = run_step_replay(store, _regression_set(trace), _CHECKS, client)

    assert summary.skipped_missing_tools == 1
    assert summary.eligible_cases == 0
    assert summary.case_diffs == []
    assert client.requests == []
    assert store.get_latest_replay_run() == summary


def test_replay_preserves_input_history_and_discards_original_step_output(tmp_path: Path) -> None:
    trace = _trace("history", "rejected")
    assert find_replay_step_index(trace) == 4
    assert find_replay_step_index(trace.model_copy(update={"messages": trace.messages[:1]})) is None
    continuation = Message(role="assistant", content="Continuation without a new input")
    assert find_replay_step_index(trace.model_copy(update={
        "messages": [*trace.messages[:5], continuation],
    })) == 4
    store = AutoEvalStore(root=tmp_path)
    store.upsert_traces([trace])
    client = _ScriptedClient(["approved"])
    judged = []

    def inspect_candidate(candidate, checks, llm):
        judged.append(candidate)
        assert [check.id for check in checks] == ["answer"]
        return evaluate_trace(candidate, checks, llm)

    summary = run_step_replay(
        store, _regression_set(trace), _CHECKS, client,
        new_prompt="candidate policy", prompt_source="prompt.md", model="chosen-model",
        k_trials=1, evaluate_trace_fn=inspect_candidate,
    )

    messages, kwargs = client.requests[0]
    assert [message["role"] for message in messages] == ["system", "user", "assistant", "tool"]
    assert messages[0]["content"] == "candidate policy"
    assert messages[2]["tool_calls"][0] == {
        "id": "recorded-lookup", "type": "function",
        "function": {"name": "lookup", "arguments": '{ "key": "X" }'},
    }
    assert messages[-1] == {
        "role": "tool", "tool_call_id": "recorded-lookup", "content": _TOOL_RESULT,
    }
    assert kwargs["model"] == "chosen-model"
    assert kwargs["temperature"] == 0.0
    assert [tool["name"] for tool in kwargs["tools"]] == ["lookup", "approve"]
    baseline, candidate = judged
    assert baseline == trace == store.get_trace(trace.trace_id)
    assert candidate.system_prompt == "candidate policy"
    assert candidate.messages[1:4] == trace.messages[1:4]
    assert candidate.messages[4].step_index == 50
    assert len(candidate.messages) == 5
    assert candidate.messages[-1].tool_calls[0].id == "candidate-approve"
    assert [event.tool_call_id for event in candidate.tool_events] == [
        "recorded-lookup", "candidate-approve",
    ]
    assert candidate.tool_events[0].result_text == _TOOL_RESULT
    assert candidate.tool_events[1].result is None
    assert summary.case_diffs[0].status == "fixed"


def test_replay_reports_fixed_broke_and_any_mixed_trials_as_flaky(tmp_path: Path) -> None:
    traces = [
        _trace("fixed", "rejected"), _trace("broke", "approved"), _trace("flaky", "rejected"),
        _trace("pass", "approved"), _trace("fail", "rejected"),
    ]
    store = AutoEvalStore(root=tmp_path)
    store.upsert_traces(traces)
    client = _ScriptedClient(
        ["approved"] * 3 + ["rejected"] * 3 + ["rejected", "approved", "rejected"]
        + ["approved"] * 3 + ["rejected"] * 3
    )

    summary = run_step_replay(store, _regression_set(*traces), _CHECKS, client)

    assert {case.trace_id: case.status for case in summary.case_diffs} == {
        "fixed": "fixed", "broke": "broke", "flaky": "flaky",
        "pass": "unchanged_pass", "fail": "unchanged_fail",
    }
    assert (summary.fixed_count, summary.broke_count, summary.flaky_count) == (1, 1, 1)
    assert summary.eligible_cases == 5
    assert summary.baseline_pass_rate == 0.4
    assert summary.new_pass_rate == pytest.approx(7 / 15)
    assert summary.new_pass_std == pytest.approx(pstdev([0.4, 0.6, 0.4]))
    assert summary.avg_latency_ms == 50.0
    assert summary.total_cost_usd == pytest.approx(0.15)
    assert summary.model == "trial-model"
    assert all(kwargs["temperature"] == 0.2 for _, kwargs in client.requests)
    assert store.get_latest_replay_run() == summary


def test_generate_guide_uses_detected_language_and_workspace(tmp_path: Path) -> None:
    (tmp_path / "prompts").mkdir()
    (tmp_path / "prompts" / "system.md").write_text("Sample system prompt", encoding="utf-8")
    (tmp_path / "agent.ts").write_text('import { Langfuse } from "langfuse";', encoding="utf-8")
    (tmp_path / "checks.yaml").touch()
    (tmp_path / "regression_set.json").touch()
    cfg = AutoEvalConfig(langfuse=LangfuseConfig(public_key_env="PROJECT_LANGFUSE_KEY"))

    path = generate_evals_guide(tmp_path, cfg)

    assert path == tmp_path / "evals.md"
    guide = path.read_text(encoding="utf-8")
    assert "`checks.yaml` exists" in guide
    assert "`regression_set.json` exists" in guide
    assert "`labels.jsonl` will be created" in guide
    assert "`prompts/system.md`" in guide
    assert "```ts" in guide and "```python" not in guide
    assert "autoeval import --source langfuse" in guide and "PROJECT_LANGFUSE_KEY" in guide
    assert "autoeval scan\nautoeval run" in guide
    assert "autoeval replay --step" in guide


@pytest.mark.asyncio
async def test_mcp_stdio_lists_tools_and_reads_the_local_store(tmp_path: Path) -> None:
    trace = _trace("mcp", "approved")
    trace.lineage.source_platform = "demo"  # Explicit offline replay fixture.
    store = AutoEvalStore(root=tmp_path)
    store.upsert_traces([trace])
    save_checks(_CHECKS, tmp_path / "checks.yaml")
    save_regression_set(_regression_set(trace), tmp_path / "regression_set.json")
    params = StdioServerParameters(
        command=sys.executable, cwd=tmp_path,
        args=["-c", "from autoeval.mcp_server import run_mcp_server; run_mcp_server()"],
    )
    async with stdio_client(params) as (receive, send), ClientSession(receive, send) as session:
        info = await session.initialize()
        assert info.model_dump(by_alias=True)["serverInfo"]["name"] == "autoeval"
        tools = await session.list_tools()
        assert {tool.name for tool in tools.tools} == {
            "list_failures", "scan_traces", "run_evals", "replay_step",
            "import_traces", "discover", "validate_suite", "baseline",
            "candidate_inputs", "evaluate_candidate", "compare", "explain_case",
        }
        for tool, arguments in [
            ("scan_traces", {"budget_usd": 0}), ("list_failures", {}),
            ("run_evals", {"prod_sample_size": 1}), ("replay_step", {"k_trials": 1}),
        ]:
            result = await session.call_tool(tool, arguments)
            assert not result.model_dump(by_alias=True)["isError"], result.content

    assert store.get_latest_scan().traces_scanned == 1
    assert store.get_latest_eval_run().regression_n == 1
    assert store.get_latest_replay_run().eligible_cases == 1
