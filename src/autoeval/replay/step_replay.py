"""Evaluate next-step model responses against recorded inputs and tool results."""

from __future__ import annotations

import json
from statistics import mean, pstdev
from typing import Any
from uuid import uuid4

from autoeval.evaluators.runner import evaluate_trace, validate_suite
from autoeval.importers.base import extract_tool_events
from autoeval.llm import LLMClient
from autoeval.models import (
    CanonicalTrace,
    ChecksFile,
    CheckSpec,
    Message,
    RegressionSet,
    ReplayCaseDiff,
    ReplaySummary,
    ToolCall,
)
from autoeval.redaction import RedactionState, redact_trace
from autoeval.store import AutoEvalStore


def _is_replayable_position(trace: CanonicalTrace, position: int | None) -> bool:
    messages = trace.messages
    return (
        position is not None
        and 0 < position < len(messages)
        and messages[position].role == "assistant"
        and messages[position - 1].role in ("user", "tool")
    )


def _replay_position(trace: CanonicalTrace, preferred: int | None) -> int | None:
    """Use the regression case's chosen decision step when valid, else the last one."""
    if _is_replayable_position(trace, preferred):
        return preferred
    return find_replay_step_index(trace)


# Step replay never executes the proposed tool calls, so checks about recorded tool
# execution failures cannot change and would pin every such case at "unchanged_fail".
_NOT_REPLAYABLE_CHECK_TYPES = {"no_tool_errors"}


def find_replay_step_index(trace: CanonicalTrace) -> int | None:
    """Return the last assistant position immediately after a user or tool message."""
    messages = trace.messages
    for position in range(len(messages) - 1, 0, -1):
        if messages[position].role == "assistant" and messages[position - 1].role in ("user", "tool"):
            return position
    return None


def _chat_messages(messages: list[Message]) -> list[dict[str, Any]]:
    result = []
    for message in messages:
        item: dict[str, Any] = {"role": message.role, "content": message.content}
        if message.tool_call_id and message.role == "tool":
            item["tool_call_id"] = message.tool_call_id
        if message.tool_calls and message.role == "assistant":
            item["tool_calls"] = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {
                        "name": call.name,
                        "arguments": (
                            call.raw_arguments if call.raw_arguments is not None
                            else json.dumps(call.arguments, ensure_ascii=False)
                        ),
                    },
                }
                for call in message.tool_calls
            ]
        result.append(item)
    return result


def _with_system_prompt(history: list[Message], prompt: str) -> list[Message]:
    for position, message in enumerate(history):
        if message.role == "system":
            history[position] = message.model_copy(update={"content": prompt})
            return history
    if prompt:
        return [Message(role="system", content=prompt), *history]
    return history


def _candidate_trace(
    trace: CanonicalTrace, prefix: list[Message], position: int, assistant: Message,
    new_prompt: str | None,
) -> CanonicalTrace:
    original_prefix = trace.messages[:position]
    history_indices = {msg.step_index or index for index, msg in enumerate(original_prefix)}
    prior_events = [event for event in trace.tool_events if event.step_index in history_indices]
    prior_events = prior_events or extract_tool_events(original_prefix)
    new_events = extract_tool_events([assistant])
    candidate = trace.model_copy(update={
        "system_prompt": trace.system_prompt if new_prompt is None else new_prompt,
        "messages": [*prefix, assistant],
        "tool_events": [*prior_events, *new_events],
    })
    # Share one redaction state with the recorded trace so history values keep their
    # placeholders and new values (e.g. PII in a candidate prompt) never reuse one.
    state = RedactionState()
    # Reconstruct the built-in value mapping before accounting for additional
    # import-time tokens. Reserving first would renumber every repeated value.
    redact_trace(trace, state=state)
    for msg in trace.redacted_messages:
        state.reserve_placeholders(msg.model_dump_json())
    for event in trace.redacted_tool_events:
        state.reserve_placeholders(event.model_dump_json())
    warm_count = state.replacements
    redacted = redact_trace(candidate, state=state)
    redacted.pii_redacted_count = state.replacements - warm_count

    # Preserve import-time redactions (including custom patterns) for recorded history.
    if trace.redacted_messages:
        safe_prefix = trace.redacted_messages[:position]
        if new_prompt is not None or not any(msg.role == "system" for msg in safe_prefix):
            safe_prompt = next(
                (msg.content for msg in redacted.redacted_messages if msg.role == "system"), ""
            )
            safe_prefix = _with_system_prompt(safe_prefix, safe_prompt)
        redacted.redacted_messages = [*safe_prefix, redacted.redacted_messages[-1]]
    safe_prior = [
        event for event in trace.redacted_tool_events if event.step_index in history_indices
    ]
    # Only reuse import-time copies when they line up with the prior events we kept;
    # otherwise (e.g. events rebuilt from messages) keep the freshly redacted ones.
    if safe_prior and len(safe_prior) == len(prior_events):
        redacted.redacted_tool_events = safe_prior + redacted.redacted_tool_events[len(prior_events):]
    return redacted


def _score(
    evaluate: Any, trace: CanonicalTrace, checks: list[CheckSpec], llm_client: LLMClient,
) -> tuple[bool, float]:
    result = evaluate(trace, checks, llm_client)
    if isinstance(result, bool):
        return result, 0.0
    verdicts = list(result)
    if len(verdicts) != len(checks) or {v.check_id for v in verdicts} != {c.id for c in checks}:
        raise ValueError("Replay requires one verdict per applicable check.")
    return all(
        verdict.passed and not getattr(verdict, "abstained", False) for verdict in verdicts
    ), sum(v.cost_usd for v in verdicts)


def run_step_replay(
    store: AutoEvalStore,
    regression_set: RegressionSet,
    checks_file: ChecksFile,
    llm_client: LLMClient,
    *,
    new_prompt: str | None = None,
    prompt_source: str = "original",
    model: str | None = None,
    k_trials: int = 3,
    evaluate_trace_fn: Any | None = None,
) -> ReplaySummary:
    """Replay the final recorded decision without executing its proposed tool calls."""
    if k_trials < 1:
        raise ValueError("k_trials must be at least 1")
    traces = {
        case.trace_id: trace for case in regression_set.cases
        if (trace := store.get_trace(case.trace_id)) is not None
    }
    validate_suite(checks_file, regression_set, traces, require_cases=True)
    evaluate = evaluate_trace_fn or evaluate_trace
    diffs = []
    skipped = 0
    response_model = model
    for case in regression_set.cases:
        trace = traces[case.trace_id]
        if not trace.capabilities.can_replay_step or not trace.tool_definitions:
            skipped += 1
            continue
        position = _replay_position(trace, case.replay_step_index)
        if position is None:
            continue

        applicable_ids = set(case.applicable_check_ids)
        case_checks = [
            check for check in checks_file.checks
            if not applicable_ids or check.id in applicable_ids
        ]
        checks = [c for c in case_checks if c.type not in _NOT_REPLAYABLE_CHECK_TYPES]
        if case_checks and not checks:
            continue

        original_step = trace.messages[position]
        history = trace.messages[:position]
        # A selected intermediate decision must not be graded on a later
        # assistant's answer. Keep recorded tool receipts for the final turn.
        original = trace
        if any(m.role in ("user", "assistant") for m in trace.messages[position + 1:]):
            original = _candidate_trace(trace, history, position, original_step, None)
            if trace.redacted_messages:
                original.redacted_messages = trace.redacted_messages[:position + 1]
        baseline, cost = _score(evaluate, original, checks, llm_client)
        if new_prompt is not None:
            history = _with_system_prompt(history, new_prompt)
        elif not any(msg.role == "system" for msg in history):
            history = _with_system_prompt(history, trace.system_prompt)
        tool_defs = [tool.model_dump(mode="json") for tool in trace.tool_definitions]
        trial_passes = []
        latencies = []
        sample_output = ""
        for trial in range(k_trials):
            response = llm_client.chat(
                _chat_messages(history), model=model, tools=tool_defs,
                temperature=0.2 if k_trials > 1 else 0.0,
            )
            if response_model is None:
                response_model = response.model
            assistant = Message(
                role="assistant", step_index=original_step.step_index or position,
                content=response.content,
                tool_calls=[ToolCall.model_validate(call) for call in response.tool_calls],
            )
            candidate = _candidate_trace(trace, history, position, assistant, new_prompt)
            passed, judge_cost = _score(evaluate, candidate, checks, llm_client)
            trial_passes.append(passed)
            latencies.append(response.latency_ms)
            cost += response.cost_usd + judge_cost
            if trial == 0:
                sample_output = candidate.effective_messages()[-1].content

        passes = sum(trial_passes)
        if 0 < passes < k_trials:
            status = "flaky"
        elif passes:
            status = "unchanged_pass" if baseline else "fixed"
        else:
            status = "broke" if baseline else "unchanged_fail"

        diffs.append(ReplayCaseDiff(
            case_id=case.case_id, trace_id=trace.trace_id, step_index=position,
            baseline_passed=baseline, trial_passes=trial_passes,
            new_pass_rate=passes / k_trials, status=status,
            baseline_output=trace.effective_messages()[position].content,
            new_sample_output=sample_output, avg_latency_ms=mean(latencies),
            total_cost_usd=cost,
        ))

    trial_rates = [mean(diff.trial_passes[i] for diff in diffs) for i in range(k_trials)] if diffs else []
    summary = ReplaySummary(
        replay_id=f"replay_{uuid4().hex[:10]}", prompt_source=prompt_source,
        model=response_model or "demo", k_trials=k_trials,
        eligible_cases=len(diffs), skipped_missing_tools=skipped,
        baseline_pass_rate=mean(diff.baseline_passed for diff in diffs) if diffs else 0.0,
        new_pass_rate=mean(trial_rates) if trial_rates else 0.0,
        new_pass_std=pstdev(trial_rates) if trial_rates else 0.0,
        avg_latency_ms=mean(diff.avg_latency_ms for diff in diffs) if diffs else 0.0,
        total_cost_usd=sum(diff.total_cost_usd for diff in diffs),
        fixed_count=sum(diff.status == "fixed" for diff in diffs),
        broke_count=sum(diff.status == "broke" for diff in diffs),
        flaky_count=sum(diff.status == "flaky" for diff in diffs),
        case_diffs=diffs,
    )
    store.save_replay_run(summary)
    return summary
