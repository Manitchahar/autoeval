"""Fast-shrinking Hypothesis property tests for scanner and generator invariants."""

from __future__ import annotations

import re
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from hypothesis import Phase, example, given, settings
from hypothesis import strategies as st

from autoeval.evaluators.runner import validate_suite
from autoeval.generator.checks import (
    _DETERMINISTIC_PRIMITIVE_TYPES,
    _select_examples,
    build_checklist_items,
    generate_checks_from_modes,
    load_checks,
    save_checks,
)
from autoeval.generator.dataset import (
    _compute_replay_step_index,
    build_regression_set,
    load_regression_set,
    save_regression_set,
)
from autoeval.generator.guide import generate_evals_guide
from autoeval.llm import LLMResponse
from autoeval.models import (
    CanonicalTrace,
    ChecklistItem,
    ChecksFile,
    CheckSpec,
    FailureFinding,
    FailureMode,
    JudgeCalibrationMeta,
    Message,
    ToolCall,
    ToolDefinition,
    ToolEvent,
    TraceCapabilities,
    TraceLineage,
    TraceMetrics,
)
from autoeval.redaction import redact_trace
from autoeval.replay.step_replay import _is_replayable_position
from autoeval.scanner.deterministic import (
    _AMOUNT_ARGS,
    _BOUND_FIELDS,
    scan_all_deterministic,
    scan_trace_deterministic,
)
from autoeval.scanner.discovery import (
    _FIXED_DETERMINISTIC_RULES,
    _ROOT_CAUSE_RULES,
    _cluster_findings,
    _normalize_rule_id,
    _sample_for_pass2,
    compute_taxonomy_metrics,
    link_root_causes,
    load_codebook,
    run_scan,
    save_codebook,
)
from autoeval.store import AutoEvalStore

EPOCH = datetime(2026, 1, 1, tzinfo=UTC)
FAST = settings(phases=tuple(p for p in Phase if p != Phase.explain), max_examples=60, deadline=None)
IO_FAST = settings(phases=tuple(p for p in Phase if p != Phase.explain), max_examples=35, deadline=None)

# Safe printable text without ASCII control chars or surrogates that YAML rejects.
YAML_CHAR = st.characters(
    exclude_categories=("Cs", "Cc"),
    include_characters=("\n", "\t"),
)
SAFE_TEXT = st.text(alphabet=YAML_CHAR, max_size=32)
IDENTIFIER = st.from_regex(r"[a-zA-Z][a-zA-Z0-9_-]{0,12}", fullmatch=True)
TOOL_NAME = st.from_regex(r"[a-zA-Z0-9_./:-]{1,16}", fullmatch=True).filter(
    lambda s: any(ch.isalnum() for ch in s)
)
JSON_SCALARS = st.none() | st.booleans() | st.integers(-10_000, 10_000) | SAFE_TEXT
JSON_VALUES = st.recursive(
    JSON_SCALARS,
    lambda children: st.lists(children, max_size=3) | st.dictionaries(SAFE_TEXT, children, max_size=3),
    max_leaves=8,
)
JSON_OBJECTS = st.dictionaries(SAFE_TEXT, JSON_VALUES, max_size=3)
SEVERITIES = st.sampled_from(("high", "medium", "low"))
ROLES = st.sampled_from(("system", "user", "assistant", "tool"))


def _trace(
    trace_id: str,
    *,
    messages: list[Message] | None = None,
    tool_events: list[ToolEvent] | None = None,
    tool_definitions: list[ToolDefinition] | None = None,
    latency_ms: float = 250.0,
    can_replay_step: bool = True,
    tags: list[str] | None = None,
    metadata: dict[str, Any] | None = None,
    created_at: datetime = EPOCH,
) -> CanonicalTrace:
    return CanonicalTrace(
        trace_id=trace_id,
        created_at=created_at,
        lineage=TraceLineage(source_platform="jsonl", external_trace_id=trace_id),
        messages=messages or [],
        tool_definitions=tool_definitions or [],
        tool_events=tool_events or [],
        metrics=TraceMetrics(total_latency_ms=latency_ms, total_tokens=200),
        capabilities=TraceCapabilities(
            has_tool_definitions=bool(tool_definitions),
            has_tool_results=bool(tool_events),
            can_replay_step=can_replay_step,
        ),
        tags=tags or [],
        metadata=metadata or {},
    )


def _simple_trace(trace_id: str, user_text: str = "Help me", tools: list[str] | None = None) -> CanonicalTrace:
    events = [
        ToolEvent(step_index=i + 1, tool_call_id=f"{trace_id}_c{i}", name=name, arguments={"idx": i})
        for i, name in enumerate(tools or [])
    ]
    msgs = [Message(step_index=0, role="user", content=user_text)]
    for i, ev in enumerate(events):
        msgs.append(
            Message(
                step_index=i + 1,
                role="assistant",
                tool_calls=[ToolCall(id=ev.tool_call_id or f"c{i}", name=ev.name, arguments=ev.arguments)],
            )
        )
        msgs.append(Message(step_index=i + 2, role="tool", tool_call_id=ev.tool_call_id, content="ok"))
    msgs.append(Message(step_index=len(events) + 2, role="assistant", content="Done."))
    return _trace(trace_id, messages=msgs, tool_events=events)


# ---------------------------------------------------------------------------
# 1. Deterministic Scanner & Rule/Schema Resolution Across Modes
# ---------------------------------------------------------------------------


@FAST
@given(
    tool_name=TOOL_NAME,
    bad_arg=st.integers(-100, 100) | st.booleans(),
    via_message_only=st.booleans(),
)
@example(tool_name="my.tool!", bad_arg=1, via_message_only=False)
@example(tool_name="_pay_invoice_", bad_arg=True, via_message_only=True)
def test_schema_violation_rule_id_resolves_to_json_schema_check(
    tool_name: str, bad_arg: Any, via_message_only: bool
) -> None:
    schema = {
        "type": "object",
        "properties": {"query": {"type": "string"}},
        "required": ["query"],
    }
    t_def = ToolDefinition(name=tool_name, parameters=schema)
    call = ToolCall(id="c1", name=tool_name, arguments={"query": bad_arg})
    events = [] if via_message_only else [
        ToolEvent(step_index=1, tool_call_id="c1", name=tool_name, arguments={"query": bad_arg}, result={"ok": True})
    ]
    tr = _trace(
        "t_schema",
        messages=[
            Message(step_index=0, role="user", content="Run tool"),
            Message(step_index=1, role="assistant", content="Done.", tool_calls=[call]),
        ],
        tool_events=events,
        tool_definitions=[t_def],
    )
    findings = scan_trace_deterministic(tr)
    schema_findings = [f for f in findings if f.rule_id.startswith("tool_args_schema_violation")]
    assert len(schema_findings) == 1

    modes = _cluster_findings(findings, [tr])
    checks = generate_checks_from_modes(modes, {tr.trace_id: tr})
    schema_checks = [c for c in checks.checks if c.mode_id == modes[0].mode_id or c.type == "json_schema"]
    assert any(
        c.type == "json_schema" and c.params.get("tool") == tool_name and c.params.get("schema") == schema
        for c in schema_checks
    )


@FAST
@given(
    source_tool=st.from_regex(r"[a-zA-Z][a-zA-Z0-9_/-]{0,10}:[a-zA-Z][a-zA-Z0-9_]{0,8}", fullmatch=True)
    | IDENTIFIER,
    target_tool=st.from_regex(r"[a-zA-Z][a-zA-Z0-9_/-]{0,10}:[a-zA-Z][a-zA-Z0-9_]{0,8}", fullmatch=True)
    | IDENTIFIER,
    bound_field=st.sampled_from(_BOUND_FIELDS),
    amount_arg=st.sampled_from(_AMOUNT_ARGS),
    limit=st.integers(1, 500),
    excess=st.integers(1, 500),
)
def test_bound_violation_resolves_to_arg_lte_tool_field_check(
    source_tool: str,
    target_tool: str,
    bound_field: str,
    amount_arg: str,
    limit: int,
    excess: int,
) -> None:
    if source_tool == target_tool:
        target_tool = f"{target_tool}_action"
    tr = _trace(
        "t_bound",
        messages=[
            Message(step_index=0, role="user", content="Process request"),
            Message(step_index=1, role="assistant", tool_calls=[ToolCall(id="c1", name=source_tool)]),
            Message(
                step_index=2,
                role="assistant",
                content="Processed.",
                tool_calls=[ToolCall(id="c2", name=target_tool, arguments={amount_arg: limit + excess})],
            ),
        ],
        tool_events=[
            ToolEvent(step_index=1, tool_call_id="c1", name=source_tool, result={bound_field: limit}),
            ToolEvent(step_index=2, tool_call_id="c2", name=target_tool, arguments={amount_arg: limit + excess}),
        ],
    )
    findings = scan_trace_deterministic(tr)
    bound_findings = [f for f in findings if f.rule_id == "arg_exceeds_prior_total"]
    assert len(bound_findings) == 1

    modes = _cluster_findings(bound_findings, [tr])
    assert len(modes) == 1
    assert modes[0].suggested_check_type == "arg_lte_tool_field"
    assert modes[0].suggested_params == {
        "target_tool": target_tool,
        "target_arg": amount_arg,
        "source_tool": source_tool,
        "source_field": bound_field,
    }


@FAST
@given(
    latencies=st.lists(st.floats(min_value=0.0, max_value=60_000.0, allow_nan=False, allow_infinity=False), min_size=0, max_size=8),
    has_unmatched_call=st.booleans(),
)
def test_deterministic_scan_batch_totality_and_unmatched_tool_calls(
    latencies: list[float], has_unmatched_call: bool
) -> None:
    traces = []
    for i, lat in enumerate(latencies):
        msgs = [
            Message(step_index=0, role="user", content="check"),
            Message(step_index=1, role="assistant", tool_calls=[ToolCall(id="c1", name="get_order")]),
        ]
        events = [ToolEvent(step_index=1, tool_call_id="c1", name="get_order", result={"total": 10})]
        if has_unmatched_call and i == 0:
            msgs.append(
                Message(
                    step_index=2,
                    role="assistant",
                    content="Refunding.",
                    tool_calls=[ToolCall(id="c2", name="issue_refund", arguments={"amount": 50})],
                )
            )
        traces.append(_trace(f"t{i}", messages=msgs, tool_events=events, latency_ms=lat))

    findings = scan_all_deterministic(traces)
    assert len({f.finding_id for f in findings}) == len(findings)
    assert all(f.source == "deterministic" and len(f.evidence_quote) <= 400 for f in findings)
    if has_unmatched_call and traces:
        t0_rules = {f.rule_id for f in findings if f.trace_id == "t0"}
        assert "arg_exceeds_prior_total" in t0_rules


# ---------------------------------------------------------------------------
# 2. Sampling Under Budget & Inspection Provenance
# ---------------------------------------------------------------------------


@FAST
@given(
    n_traces=st.integers(0, 40),
    max_traces=st.integers(-5, 50),
    tool_seqs=st.lists(st.lists(IDENTIFIER, max_size=4), max_size=40),
    flagged_indices=st.lists(st.integers(0, 39), max_size=10),
)
def test_pass2_sampling_under_budget_and_stratum_invariants(
    n_traces: int,
    max_traces: int,
    tool_seqs: list[list[str]],
    flagged_indices: list[int],
) -> None:
    traces = [
        _simple_trace(f"tr-{i}", tools=tool_seqs[i % len(tool_seqs)] if tool_seqs else [])
        for i in range(n_traces)
    ]
    findings = [
        FailureFinding(
            finding_id=f"f-{idx}",
            trace_id=traces[idx].trace_id,
            source="deterministic",
            rule_id="tool_execution_error",
            title="Err",
            summary="Err",
        )
        for idx in flagged_indices
        if idx < n_traces
    ]
    sampled = _sample_for_pass2(traces, findings, max_traces)
    expected_n = max(0, min(n_traces, max_traces))
    assert len(sampled) == expected_n
    sampled_ids = [t.trace_id for t in sampled]
    assert len(set(sampled_ids)) == len(sampled_ids)
    assert set(sampled_ids) <= {t.trace_id for t in traces}

    if expected_n > 0:
        flagged_set = {f.trace_id for f in findings}
        for i in range(expected_n):
            start = i * n_traces // expected_n
            end = (i + 1) * n_traces // expected_n
            stratum_ids = {t.trace_id for t in traces[start:end]}
            assert stratum_ids & set(sampled_ids)
            if stratum_ids & flagged_set:
                assert (stratum_ids & set(sampled_ids)) <= flagged_set


@IO_FAST
@given(
    n_traces=st.integers(1, 10),
    max_traces=st.integers(1, 12),
    cost_cents=st.integers(0, 10),
    budget_cents=st.integers(0, 50),
)
@example(n_traces=5, max_traces=5, cost_cents=2, budget_cents=4)
def test_run_scan_budget_stops_and_records_exact_inspection_provenance(
    n_traces: int, max_traces: int, cost_cents: int, budget_cents: int
) -> None:
    cost_per_call = cost_cents / 100.0
    budget_usd = budget_cents / 100.0
    called_ids: list[str] = []

    class _MeteredClient:
        def chat(self, messages: list[dict[str, Any]], **_: Any) -> LLMResponse:
            user_content = messages[-1]["content"]
            match = re.search(r"TRACE (tr-\d+)", user_content)
            assert match is not None
            called_ids.append(match.group(1))
            return LLMResponse(content='{"findings": []}', cost_usd=cost_per_call)

    traces = [_simple_trace(f"tr-{i}", user_text=f"Question {i}") for i in range(n_traces)]
    with TemporaryDirectory() as directory:
        root = Path(directory)
        store = AutoEvalStore(root=root)
        store.upsert_traces(traces)
        summary = run_scan(
            store,
            policy_text="Be helpful.",
            budget_usd=budget_usd,
            max_traces=max_traces,
            llm_client=_MeteredClient(),
            root=root,
        )

    assert len(called_ids) <= min(n_traces, max_traces)
    if budget_usd == 0:
        assert called_ids == []
        assert summary.harness_used == "offline"
        assert summary.llm_cost_usd == 0.0
        assert set(summary.inspected_trace_ids) == {t.trace_id for t in traces}
    else:
        assert summary.harness_used == "api"
        assert summary.inspected_trace_ids == called_ids
        assert summary.llm_cost_usd <= budget_usd + cost_per_call + 1e-9
        if cost_per_call > 0:
            # Once cumulative cost reaches budget, no further LLM call is made.
            assert len(called_ids) == min(min(n_traces, max_traces), int((budget_usd + cost_per_call - 1e-12) // cost_per_call) if budget_usd > 0 else 0) or summary.llm_cost_usd >= budget_usd or len(called_ids) == min(n_traces, max_traces)


@FAST
@given(
    clean_ids=st.lists(IDENTIFIER, min_size=1, max_size=6, unique=True),
    inspected_mask=st.lists(st.booleans(), min_size=1, max_size=6),
)
def test_pass_examples_never_pick_failing_and_prefer_inspected_clean_traces(
    clean_ids: list[str], inspected_mask: list[bool]
) -> None:
    fail_id = "fail_trace_0"
    clean_ids = [cid for cid in clean_ids if cid != fail_id] or ["clean_0"]
    traces_by_id = {fail_id: _simple_trace(fail_id, tools=["get_order", "issue_refund"])}
    for cid in clean_ids:
        traces_by_id[cid] = _simple_trace(cid, tools=["read_only"])

    inspected = {fail_id} | {
        cid for i, cid in enumerate(clean_ids) if inspected_mask[i % len(inspected_mask)]
    }
    mode = FailureMode(
        mode_id="mode_test",
        name="Test mode",
        description="Desc",
        source="llm",
        trace_ids=[fail_id],
        sample_quotes=["Done."],
        status="accepted",
    )
    examples = _select_examples(mode, traces_by_id, {fail_id}, inspected_trace_ids=inspected)
    assert examples[0] == {**examples[0], "label": "fail", "trace_id": fail_id}
    inspected_clean = set(clean_ids) & inspected
    assert len(examples) == 1 + bool(inspected_clean)
    if inspected_clean:
        assert examples[1]["label"] == "pass"
        assert examples[1]["trace_id"] in inspected_clean


# ---------------------------------------------------------------------------
# 3. Codebook YAML Round-Trip, Axial Clustering & Taxonomy Metrics
# ---------------------------------------------------------------------------


@IO_FAST
@given(
    entries=st.lists(
        st.fixed_dictionaries(
            {
                "code_id": IDENTIFIER | st.sampled_from(["", "!!!", "unknown_failure"]),
                "name": SAFE_TEXT,
                "description": SAFE_TEXT,
                "aliases": st.lists(SAFE_TEXT, max_size=4),
                "exemplar_quotes": st.lists(SAFE_TEXT, max_size=7),
            }
        ),
        max_size=6,
    )
)
def test_codebook_yaml_roundtrip_is_idempotent_and_preserves_valid_entries(
    entries: list[dict[str, Any]]
) -> None:
    with TemporaryDirectory() as directory:
        path = Path(directory) / "codebook.yaml"
        save_codebook(path, entries)
        once = load_codebook(path)
        save_codebook(path, once)
        twice = load_codebook(path)
    assert once == twice
    assert all(e["code_id"] != "unknown_failure" for e in once)
    assert all(len(e["exemplar_quotes"]) <= 5 for e in once)
    assert len({e["code_id"] for e in once}) == len(once)


@FAST
@given(
    det_rules=st.lists(st.sampled_from(sorted(_FIXED_DETERMINISTIC_RULES)), max_size=4),
    llm_rules=st.lists(
        st.tuples(
            IDENTIFIER,
            st.sampled_from(("false confirmation after timeout", "weather rain refusal", "custom semantic rule")),
            SEVERITIES,
        ),
        max_size=5,
    ),
)
def test_axial_clustering_isolates_deterministic_rules_and_preserves_provenance(
    det_rules: list[str], llm_rules: list[tuple[str, str, str]]
) -> None:
    findings: list[FailureFinding] = []
    for i, rule in enumerate(det_rules):
        findings.append(
            FailureFinding(
                finding_id=f"det-{i}",
                trace_id=f"t-det-{i}",
                step_index=1,
                source="deterministic",
                rule_id=rule,
                title=rule.replace("_", " ").title(),
                summary="tool timeout error fail confirm",
                evidence_quote=f"det quote {i}",
                severity="medium",
            )
        )
    for i, (rule, summary, sev) in enumerate(llm_rules):
        if rule.lower() in _FIXED_DETERMINISTIC_RULES:
            rule = f"sem_{rule}"
        findings.append(
            FailureFinding(
                finding_id=f"llm-{i}",
                trace_id=f"t-llm-{i}",
                step_index=2,
                source="llm",
                rule_id=rule,
                title="Tool Execution Error Confirm Timeout",
                summary=summary,
                evidence_quote=f"llm quote {i}",
                severity=sev,  # type: ignore[arg-type]
            )
        )

    modes = _cluster_findings(findings)
    mode_by_id = {m.mode_id: m for m in modes}
    for rule in set(det_rules):
        m = mode_by_id[f"mode_{rule}"]
        assert m.source == "deterministic"
        assert all(tid.startswith("t-det-") for tid in m.trace_ids)
    for m in modes:
        assert len(m.trace_ids) == len(set(m.trace_ids))
        assert len(m.sample_quotes) <= 5
        if m.mode_id.removeprefix("mode_") not in _FIXED_DETERMINISTIC_RULES:
            assert m.source == "llm"


@FAST
@given(
    raw_findings=st.lists(
        st.tuples(IDENTIFIER, IDENTIFIER, SEVERITIES),
        max_size=8,
    ),
    modes_spec=st.lists(
        st.tuples(
            IDENTIFIER,
            st.lists(IDENTIFIER, max_size=5),
            st.sampled_from(("pending", "accepted", "dropped", "merged")),
        ),
        max_size=6,
    ),
    data=st.data(),
)
def test_codebook_taxonomy_metrics_bounds_and_permutation_invariance(
    raw_findings: list[tuple[str, str, str]],
    modes_spec: list[tuple[str, list[str], str]],
    data: st.DataObject,
) -> None:
    findings = [
        FailureFinding(
            finding_id=f"f-{i}",
            trace_id=tid,
            source="llm",
            rule_id=rule,
            title=rule,
            summary=f"Summary for {rule}",
            severity=sev,  # type: ignore[arg-type]
        )
        for i, (tid, rule, sev) in enumerate(raw_findings)
    ]
    modes = [
        FailureMode(
            mode_id=f"mode_{_normalize_rule_id(rule)}_{i}",
            name=rule,
            description=f"Summary for {rule}",
            source="llm",
            trace_ids=tids,
            status=status,  # type: ignore[arg-type]
        )
        for i, (rule, tids, status) in enumerate(modes_spec)
    ]
    metrics = compute_taxonomy_metrics(modes, findings)
    active = [m for m in modes if m.status not in ("dropped", "merged")]

    assert 0.0 <= metrics["coverage"] <= 1.0
    assert 0.0 <= metrics["redundancy"] <= 1.0
    assert metrics["num_modes"] == len(active)
    assert metrics["num_findings"] == len(findings)
    assert 0 <= metrics["covered_findings"] <= len(findings)
    assert metrics["total_pairs"] == len(active) * (len(active) - 1) // 2
    assert 0 <= metrics["redundant_pairs"] <= metrics["total_pairs"]
    if not findings:
        assert metrics["coverage"] == 1.0
    elif not active:
        assert metrics["coverage"] == 0.0

    perm_modes = data.draw(st.permutations(modes))
    perm_findings = data.draw(st.permutations(findings))
    assert compute_taxonomy_metrics(list(perm_modes), list(perm_findings)) == metrics


@FAST
@given(
    root_step=st.integers(0, 10),
    sym_step=st.integers(0, 10) | st.none(),
    same_trace=st.booleans(),
)
def test_root_cause_linking_requires_strictly_earlier_same_trace_root(
    root_step: int, sym_step: int | None, same_trace: bool
) -> None:
    root_rule = min(_ROOT_CAUSE_RULES)
    root = FailureFinding(
        finding_id="rc",
        trace_id="t1",
        step_index=root_step,
        source="deterministic",
        rule_id=root_rule,
        title="Root",
        summary="Root error",
    )
    symptom = FailureFinding(
        finding_id="sym",
        trace_id="t1" if same_trace else "t2",
        step_index=sym_step,
        source="deterministic",
        rule_id="claim_vs_outcome",
        title="Symptom",
        summary="Claimed success",
    )
    causal = link_root_causes([root, symptom])
    assert causal["rc"]["is_root_cause"] is True
    should_link = same_trace and (sym_step is None or root_step < sym_step)
    assert causal["sym"]["is_root_cause"] is (not should_link)
    if should_link:
        assert causal["sym"]["caused_by_rule_id"] == root_rule
        assert causal["sym"]["caused_by_step"] == root_step
    else:
        assert causal["sym"]["caused_by_rule_id"] is None


# ---------------------------------------------------------------------------
# 4. Checks YAML Round-Trip & Check Generation Scope/Schema
# ---------------------------------------------------------------------------


@st.composite
def _checks_files(draw: st.DataObject) -> ChecksFile:
    n = draw(st.integers(0, 5))
    checks: list[CheckSpec] = []
    for i in range(n):
        ctype = draw(st.sampled_from(sorted(_DETERMINISTIC_PRIMITIVE_TYPES | {"llm_judge", "reference_match"})))
        items = [
            ChecklistItem(
                id=f"item_{j}",
                question=draw(SAFE_TEXT) or "Question?",
                critical=draw(st.booleans()),
                weight=draw(st.floats(-5.0, 5.0, allow_nan=False, allow_infinity=False)),
                applies_when=draw(SAFE_TEXT | st.none()),
                needs_policy=draw(st.booleans()),
                tool_only=draw(st.booleans()),
            )
            for j in range(draw(st.integers(0, 3)))
        ]
        cal_dt = draw(
            st.none()
            | st.datetimes(
                min_value=datetime(2020, 1, 1),
                max_value=datetime(2030, 1, 1),
                timezones=st.sampled_from((None, UTC, timezone(timedelta(hours=5)))),
            )
        )
        cal = JudgeCalibrationMeta(
            held_out_tpr=draw(st.none() | st.floats(0.0, 1.0, allow_nan=False, allow_infinity=False)),
            held_out_tnr=draw(st.none() | st.floats(0.0, 1.0, allow_nan=False, allow_infinity=False)),
            held_out_n=draw(st.integers(0, 50)),
            held_out_n_fail=draw(st.integers(0, 25)),
            held_out_n_pass=draw(st.integers(0, 25)),
            tune_n=draw(st.integers(0, 50)),
            total_labels=draw(st.integers(0, 100)),
            rubric_version=draw(st.integers(1, 10)),
            calibrated_at=cal_dt,
            judge_fingerprint=draw(st.none() | IDENTIFIER),
        )
        checks.append(
            CheckSpec(
                id=f"chk_{i}",
                name=draw(SAFE_TEXT) or f"Check {i}",
                mode_id=draw(st.none() | IDENTIFIER),
                type=ctype,  # type: ignore[arg-type]
                description=draw(SAFE_TEXT),
                params=draw(JSON_OBJECTS),
                binary=draw(st.booleans()),
                rubric=draw(SAFE_TEXT),
                examples=draw(st.lists(JSON_OBJECTS, max_size=2)),
                items=items,
                calibration=cal,
            )
        )
    return ChecksFile(version=1, policy_path=draw(st.none() | IDENTIFIER), checks=checks)


@IO_FAST
@given(checks_file=_checks_files())
def test_checks_yaml_roundtrip_preserves_model_and_fingerprint(checks_file: ChecksFile) -> None:
    with TemporaryDirectory() as directory:
        path = Path(directory) / "checks.yaml"
        save_checks(checks_file, path)
        reloaded = load_checks(path)
    assert reloaded == checks_file
    assert [c.judge_fingerprint() for c in reloaded.checks] == [
        c.judge_fingerprint() for c in checks_file.checks
    ]


@FAST
@given(
    modes_spec=st.lists(
        st.tuples(
            IDENTIFIER,
            st.sampled_from(("pending", "accepted", "dropped", "merged")),
            st.sampled_from(("llm_judge", "no_tool_errors", "custom_python", "tool_called")),
            st.lists(SAFE_TEXT.filter(str.strip), max_size=3, unique=True),
            st.integers(0, 3),
        ),
        max_size=6,
    ),
    policy_text=SAFE_TEXT,
)
def test_generate_checks_never_emits_custom_python_and_preserves_1_to_1_mode_mapping(
    modes_spec: list[tuple[str, str, str, list[str], int]],
    policy_text: str,
) -> None:
    traces_by_id = {"t0": _simple_trace("t0"), "t1": _simple_trace("t1")}
    modes = []
    for i, (mid, status, suggested, questions, answered_n) in enumerate(modes_spec):
        answers = {q: "Yes" for q in questions[:answered_n]}
        modes.append(
            FailureMode(
                mode_id=f"mode_{mid}_{i}",
                name=f"Mode {i}",
                description=f"Failure description {i}",
                source="llm",
                trace_ids=["t0"],
                sample_quotes=["Done."],
                suggested_check_type=suggested,
                suggested_params={"tool": "get_order"} if suggested == "tool_called" else {},
                clarifying_questions=questions,
                clarifying_answers=answers,
                status=status,  # type: ignore[arg-type]
            )
        )

    accepted = [m for m in modes if m.status == "accepted"]
    target_modes = accepted if accepted else [m for m in modes if m.status not in ("dropped", "merged")]

    checks_file = generate_checks_from_modes(modes, traces_by_id, policy_text=policy_text)
    assert all(c.type != "custom_python" for c in checks_file.checks)
    assert len(checks_file.checks) == len(target_modes)
    assert len({c.id for c in checks_file.checks}) == len(checks_file.checks)
    assert [c.mode_id for c in checks_file.checks] == [m.mode_id for m in target_modes]

    for mode, check in zip(target_modes, checks_file.checks):
        if check.type == "llm_judge":
            core = [item for item in check.items if not item.needs_policy]
            assert 2 <= len(core) <= 4
            unanswered = [q for q in mode.clarifying_questions if q not in mode.clarifying_answers]
            policy_items = [item for item in check.items if item.needs_policy]
            assert len(policy_items) == min(2, len(unanswered))
            assert len(build_checklist_items(mode, policy_text=policy_text)) == len(check.items)


# ---------------------------------------------------------------------------
# 5. Dataset Per-Mode Cap, Dedup, Check Scope Across Modes & Replay Step Index
# ---------------------------------------------------------------------------


@FAST
@given(
    n_traces=st.integers(0, 20),
    mode_assignments=st.lists(
        st.tuples(
            st.lists(st.integers(0, 19), max_size=12),
            st.sampled_from(("pending", "accepted", "dropped", "merged")),
        ),
        max_size=5,
    ),
    max_cases=st.integers(0, 20),
    max_per_mode=st.integers(1, 6),
)
@example(
    n_traces=4,
    mode_assignments=[([0, 1], "accepted"), ([1, 2], "accepted")],
    max_cases=10,
    max_per_mode=1,
)
@example(
    n_traces=2,
    mode_assignments=[([0, 0, 1], "accepted")],
    max_cases=10,
    max_per_mode=1,
)
def test_regression_set_per_mode_cap_and_uniqueness(
    n_traces: int,
    mode_assignments: list[tuple[list[int], str]],
    max_cases: int,
    max_per_mode: int,
) -> None:
    traces = [_simple_trace(f"t-{i}", user_text=f"Query {i}") for i in range(n_traces)]
    modes = [
        FailureMode(
            mode_id=f"mode_{m_idx}",
            name=f"Mode {m_idx}",
            description=f"Desc {m_idx}",
            source="llm",
            trace_ids=[f"t-{idx}" for idx in idxs if idx < n_traces],
            status=status,  # type: ignore[arg-type]
        )
        for m_idx, (idxs, status) in enumerate(mode_assignments)
    ]
    checks = generate_checks_from_modes(modes, {t.trace_id: t for t in traces})
    reg = build_regression_set(
        traces, modes, checks, max_cases=max_cases, max_per_mode=max_per_mode
    )

    assert len(reg.cases) <= max_cases
    assert len({c.case_id for c in reg.cases}) == len(reg.cases)
    assert len({c.trace_id for c in reg.cases}) == len(reg.cases)
    for case in reg.cases:
        assert len(case.failure_mode_ids) == len(set(case.failure_mode_ids))

    mode_counts: dict[str, int] = {}
    for case in reg.cases:
        for mid in case.failure_mode_ids:
            mode_counts[mid] = mode_counts.get(mid, 0) + 1
    assert all(count <= max_per_mode for count in mode_counts.values()), (mode_counts, max_per_mode)


@FAST
@given(
    n_dups=st.integers(2, 6),
    tool_events_empty=st.booleans(),
    weird_expected=st.sampled_from((None, "single_str", [{"nested": 1}], ["ans1"])),
)
def test_regression_set_dedup_handles_whitespace_tool_calls_and_weird_metadata(
    n_dups: int, tool_events_empty: bool, weird_expected: Any
) -> None:
    traces = []
    for i in range(n_dups):
        tr = _simple_trace(f"dup-{i}", user_text=f"Check  {'  ' * i}order  ORD-1", tools=["get_order"])
        if tool_events_empty:
            tr.tool_events = []
        if weird_expected is not None:
            tr.metadata["expected_answers"] = weird_expected
        traces.append(tr)

    # Distinct tool_calls even when tool_events is empty must not be collapsed together.
    other = _simple_trace("distinct-tool", user_text="Check order ORD-1", tools=["issue_refund"])
    if tool_events_empty:
        other.tool_events = []
    if weird_expected is not None:
        other.metadata["expected_answers"] = weird_expected
    traces.append(other)

    reg = build_regression_set(traces, [], ChecksFile(), max_cases=20)
    selected_ids = {c.trace_id for c in reg.cases}
    dup_selected = [tid for tid in selected_ids if tid.startswith("dup-")]
    assert len(dup_selected) == 1
    assert "distinct-tool" in selected_ids


@FAST
@given(
    include_happy=st.booleans(),
    extra_universal=st.booleans(),
)
def test_regression_set_check_scope_and_schema_across_modes(
    include_happy: bool, extra_universal: bool
) -> None:
    t_a = _simple_trace("t_a", user_text="Alpha issue", tools=["get_order"])
    t_b = _simple_trace("t_b", user_text="Beta issue", tools=["pay_invoice"])
    traces = [t_a, t_b]
    if include_happy:
        traces.append(_simple_trace("t_happy", user_text="Happy path", tools=["get_order"]))

    modes = [
        FailureMode(
            mode_id="mode_a",
            name="Mode A",
            description="Semantic issue A",
            source="llm",
            trace_ids=["t_a"],
            suggested_check_type="llm_judge",
            status="accepted",
        ),
        FailureMode(
            mode_id="mode_b",
            name="Mode B",
            description="Tool call B",
            source="deterministic",
            trace_ids=["t_b"],
            suggested_check_type="tool_called",
            suggested_params={"tool": "get_invoice", "before_tool": "pay_invoice"},
            status="accepted",
        ),
    ]
    checks = generate_checks_from_modes(modes, {t.trace_id: t for t in traces})
    # Add scoped vs universal schema/sequence/regex checks to exercise scope filtering.
    checks.checks.extend(
        [
            CheckSpec(id="scoped_final_schema", name="Final schema", type="json_schema", mode_id="mode_a", params={"schema": {"type": "object"}}),
            CheckSpec(id="scoped_req_schema", name="Required tool schema", type="json_schema", mode_id="mode_a", params={"tool": "get_order", "required": True, "schema": {"type": "object"}}),
            CheckSpec(id="scoped_seq_regex", name="Seq regex", type="tool_sequence", mode_id="mode_b", params={"sequence_regex": "a -> b"}),
            CheckSpec(id="scoped_regex", name="Mode A regex", type="regex", mode_id="mode_a", params={"pattern": "refund"}),
        ]
    )
    if extra_universal:
        checks.checks.extend(
            [
                CheckSpec(id="univ_tool_schema", name="Tool schema", type="json_schema", mode_id="mode_b", params={"tool": "pay_invoice", "schema": {"type": "object"}}),
                CheckSpec(id="univ_seq_must_follow", name="Must follow", type="tool_sequence", mode_id="mode_b", params={"must_follow": [["read_file", "edit_file"]]}),
                CheckSpec(id="univ_nonempty", name="Nonempty", type="regex", mode_id="mode_a", params={"pattern": r"\S+"}),
                CheckSpec(id="univ_no_err", name="No errors", type="no_tool_errors", mode_id="mode_b"),
            ]
        )

    reg = build_regression_set(traces, modes, checks, max_cases=10)
    validate_suite(checks, reg, {t.trace_id: t for t in traces}, require_cases=True)

    by_tid = {c.trace_id: set(c.applicable_check_ids) for c in reg.cases}
    # Mode-specific non-universal checks stay isolated to their own mode's failure cases.
    assert "chk_a" in by_tid["t_a"] and "chk_a" not in by_tid["t_b"]
    assert "chk_b" in by_tid["t_b"] and "chk_b" not in by_tid["t_a"]
    assert "scoped_final_schema" not in by_tid["t_b"]
    assert "scoped_req_schema" not in by_tid["t_b"]
    assert "scoped_seq_regex" not in by_tid["t_a"]
    assert "scoped_regex" not in by_tid["t_b"]

    if extra_universal:
        for tid in ("t_a", "t_b"):
            assert {"univ_tool_schema", "univ_seq_must_follow", "univ_nonempty", "univ_no_err"} <= by_tid[tid]

    if include_happy:
        assert by_tid["t_happy"] == {c.id for c in checks.checks}


@FAST
@given(
    msgs_spec=st.lists(
        st.tuples(ROLES, st.integers(0, 5_000), SAFE_TEXT, st.booleans()),
        max_size=12,
    ),
    can_replay_cap=st.booleans(),
)
def test_regression_set_replay_step_index_matches_replayable_position(
    msgs_spec: list[tuple[str, int, str, bool]], can_replay_cap: bool
) -> None:
    msgs = [
        Message(
            role=role,  # type: ignore[arg-type]
            step_index=step_idx,
            content=content,
            tool_calls=[ToolCall(id=f"c{i}", name="issue_refund")] if (role == "assistant" and has_tc) else [],
        )
        for i, (role, step_idx, content, has_tc) in enumerate(msgs_spec)
    ]
    tr = _trace("t_rep", messages=msgs, can_replay_step=can_replay_cap)
    idx = _compute_replay_step_index(tr)
    if idx is not None:
        assert _is_replayable_position(tr, idx)
    else:
        assert not any(_is_replayable_position(tr, pos) for pos in range(len(msgs)))

    reg = build_regression_set([tr], [], ChecksFile(), max_cases=5)
    assert len(reg.cases) == 1
    assert reg.cases[0].replay_step_index == idx
    assert reg.cases[0].can_replay_step is bool(can_replay_cap and idx is not None)


@IO_FAST
@given(
    n_cases=st.integers(0, 5),
    policy_path=st.none() | IDENTIFIER,
)
def test_regression_set_json_roundtrip(n_cases: int, policy_path: str | None) -> None:
    traces = [_simple_trace(f"t-{i}", user_text=f"Question {i}") for i in range(n_cases)]
    reg = build_regression_set(traces, [], ChecksFile(), policy_path=policy_path, max_cases=10)
    with TemporaryDirectory() as directory:
        path = Path(directory) / "regression_set.json"
        save_regression_set(reg, path)
        reloaded = load_regression_set(path)
    assert reloaded == reg


@FAST
@given(
    n_happy=st.integers(1, 6),
    n_edge=st.integers(1, 6),
    n_fail=st.integers(1, 6),
    budget=st.integers(3, 12),
    policy_text=st.sampled_from(("", "   \n", "1. Always verify order before refunding.\n2. Be polite.")),
)
def test_regression_set_bucket_balance_and_policy_expected_source(
    n_happy: int, n_edge: int, n_fail: int, budget: int, policy_text: str
) -> None:
    happy = [_simple_trace(f"h-{i}", user_text=f"Happy {i}") for i in range(n_happy)]
    edge = [
        _simple_trace(f"e-{i}", user_text=f"Edge timeout {i}", tools=["get_order"])
        for i in range(n_edge)
    ]
    fail = [_simple_trace(f"f-{i}", user_text=f"Fail {i}") for i in range(n_fail)]
    mode = FailureMode(
        mode_id="mode_f",
        name="Fail mode",
        description="Always verify order",
        source="llm",
        trace_ids=[t.trace_id for t in fail],
        status="accepted",
    )
    traces = happy + edge + fail
    checks = generate_checks_from_modes([mode], {t.trace_id: t for t in traces})
    reg = build_regression_set(
        traces,
        [mode],
        checks,
        policy_text=policy_text,
        max_cases=budget,
        max_per_mode=max(1, n_fail),
    )
    buckets = {c.bucket for c in reg.cases}
    assert {"happy", "edge", "failure"} <= buckets
    expected_src = "policy" if policy_text.strip() else "unspecified"
    assert all(c.expected_source == expected_src for c in reg.cases)


@FAST
@given(
    idx_a=st.integers(1, 999),
    idx_b=st.integers(1000, 1999),
    distinct_answer=st.booleans(),
)
def test_regression_set_dedup_collapses_pii_templates_and_keeps_distinct_answers(
    idx_a: int, idx_b: int, distinct_answer: bool
) -> None:
    t1 = redact_trace(_simple_trace("pii-1", user_text=f"Refund user{idx_a}@example.test"))
    t2 = redact_trace(_simple_trace("pii-2", user_text=f"Refund user{idx_b}@example.test"))
    reg = build_regression_set([t1, t2], [], ChecksFile(), max_cases=10)
    assert len(reg.cases) == 1

    # When expected_answers metadata is provided, distinct completions are kept separate.
    t1_ref = t1.model_copy(update={"metadata": {"expected_answers": ["yes"]}})
    t2_ref = t2.model_copy(update={"metadata": {"expected_answers": ["yes"]}})
    if distinct_answer:
        t2_ref.redacted_messages[-1] = t2_ref.redacted_messages[-1].model_copy(update={"content": "Different."})
        t2_ref.messages[-1] = t2_ref.messages[-1].model_copy(update={"content": "Different."})
    reg_ref = build_regression_set([t1_ref, t2_ref], [], ChecksFile(), max_cases=10)
    assert len(reg_ref.cases) == (2 if distinct_answer else 1)


@FAST
@given(
    n_root=st.integers(1, 3),
    n_sym=st.integers(1, 3),
)
def test_cluster_findings_ranking_prefers_root_causes_over_downstream_symptoms(
    n_root: int, n_sym: int
) -> None:
    findings: list[FailureFinding] = []
    for i in range(max(n_root, n_sym)):
        if i < n_root:
            findings.append(
                FailureFinding(
                    finding_id=f"rc-{i}",
                    trace_id=f"t-{i}",
                    step_index=1,
                    source="deterministic",
                    rule_id="tool_execution_error",
                    title="Tool error",
                    summary="Tool failed",
                    severity="medium",
                )
            )
        if i < n_sym:
            findings.append(
                FailureFinding(
                    finding_id=f"sym-{i}",
                    trace_id=f"t-{i}",
                    step_index=2,
                    source="deterministic",
                    rule_id="claim_vs_outcome",
                    title="False claim",
                    summary="Claimed done",
                    severity="high",
                )
            )
    modes = _cluster_findings(findings)
    sym_roots = max(0, n_sym - n_root)
    if n_root > sym_roots:
        assert modes[0].mode_id == "mode_tool_execution_error"
    else:
        # Equal root-cause counts break ties by severity (high > medium).
        assert modes[0].mode_id == "mode_claim_vs_outcome"
    metrics = compute_taxonomy_metrics(modes, findings)
    assert metrics["coverage"] == 1.0


@IO_FAST
@given(
    has_py=st.booleans(),
    has_ts=st.booleans(),
    mentions_langfuse=st.booleans(),
    has_prompt_file=st.booleans(),
)
def test_generate_evals_guide_creates_valid_markdown(
    has_py: bool, has_ts: bool, mentions_langfuse: bool, has_prompt_file: bool
) -> None:
    with TemporaryDirectory() as directory:
        root = Path(directory)
        if has_py:
            (root / "app.py").write_text(
                "import langfuse\n" if mentions_langfuse else "print('hi')\n",
                encoding="utf-8",
            )
        if has_ts:
            (root / "agent.ts").write_text(
                "// langfuse\n" if mentions_langfuse else "export const x = 1;\n",
                encoding="utf-8",
            )
        if has_prompt_file:
            (root / "prompts").mkdir()
            (root / "prompts" / "system.md").write_text("Be helpful.", encoding="utf-8")

        out = generate_evals_guide(root)
        text = out.read_text(encoding="utf-8")
        assert out == root.resolve() / "evals.md"
        assert "autoeval scan" in text
        assert ("autoeval import --source langfuse" in text) is (mentions_langfuse and (has_py or has_ts))
        if has_prompt_file:
            assert "prompts/system.md" in text
