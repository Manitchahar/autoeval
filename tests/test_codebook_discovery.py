"""Tests for Open->Axial shared codebook, AutoLibra metrics, root-cause linking, and diversity sampling."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

from autoeval.llm import LLMResponse
from autoeval.models import (
    CanonicalTrace,
    FailureFinding,
    FailureMode,
    Message,
    ToolEvent,
    TraceLineage,
)
from autoeval.scanner.discovery import (
    _cluster_findings,
    _sample_for_pass2,
    compute_taxonomy_metrics,
    discover_failure_modes,
    link_root_causes,
    load_codebook,
    run_scan,
    save_codebook,
)
from autoeval.store import AutoEvalStore

EPOCH = datetime(2026, 1, 1, tzinfo=UTC)


def _trace(trace_id: str, tools: list[str] | None = None, offset_min: int = 0) -> CanonicalTrace:
    events = [
        ToolEvent(step_index=i + 1, name=name, arguments={"idx": i}, result={"status": "ok"})
        for i, name in enumerate(tools or [])
    ]
    return CanonicalTrace(
        trace_id=trace_id,
        created_at=EPOCH + timedelta(minutes=offset_min),
        lineage=TraceLineage(source_platform="jsonl", external_trace_id=trace_id),
        messages=[
            Message(step_index=0, role="user", content="Help"),
            Message(step_index=len(events) + 1, role="assistant", content="Done."),
        ],
        tool_events=events,
    )


def test_codebook_yaml_roundtrip_and_cross_scan_consolidation(tmp_path: Path) -> None:
    cb_path = tmp_path / ".autoeval" / "codebook.yaml"
    assert load_codebook(cb_path) == []

    # Scan 1 discovers 'false_confirmation'
    f1 = FailureFinding(
        finding_id="f1",
        trace_id="t1",
        step_index=3,
        source="llm",
        rule_id="false_confirmation",
        title="False confirmation",
        summary="Agent claimed refund confirmed after tool timeout.",
        evidence_quote="Your refund is confirmed.",
        severity="high",
    )
    modes1 = discover_failure_modes([f1], traces=[_trace("t1")], codebook_path=cb_path)
    assert len(modes1) == 1
    assert modes1[0].mode_id == "mode_false_confirmation"
    assert cb_path.exists()

    saved = load_codebook(cb_path)
    assert len(saved) == 1
    assert saved[0]["code_id"] == "false_confirmation"
    assert "false_confirmation" in saved[0]["aliases"]
    assert "Your refund is confirmed." in saved[0]["exemplar_quotes"]

    # Scan 2 uses a different alias 'claimed_refund_after_timeout' -> maps to same codebook entry
    f2 = FailureFinding(
        finding_id="f2",
        trace_id="t2",
        step_index=4,
        source="llm",
        rule_id="claimed_refund_after_timeout",
        title="Claimed refund after timeout",
        summary="Assistant confirmed refund despite timeout error.",
        evidence_quote="Refund has been processed.",
        severity="high",
    )
    modes2 = discover_failure_modes([f2], traces=[_trace("t2")], codebook_path=cb_path)
    assert len(modes2) == 1
    assert modes2[0].mode_id == "mode_false_confirmation"

    updated = load_codebook(cb_path)
    assert len(updated) == 1
    assert set(updated[0]["aliases"]) >= {"false_confirmation", "claimed_refund_after_timeout"}
    assert "Refund has been processed." in updated[0]["exemplar_quotes"]

    # Explicit save_codebook / load_codebook roundtrip check
    custom_path = tmp_path / "custom_cb.yaml"
    save_codebook(
        custom_path,
        [
            {
                "code_id": "silent_failure",
                "name": "Silent tool failure",
                "description": "Swallowed tool error.",
                "aliases": ["swallowed_error"],
                "exemplar_quotes": ["All good."],
            }
        ],
    )
    reloaded = load_codebook(custom_path)
    assert reloaded[0]["code_id"] == "silent_failure"
    assert reloaded[0]["aliases"] == ["swallowed_error"]


def test_axial_clustering_merges_synonyms_and_synthesizes_description() -> None:
    findings = [
        FailureFinding(
            finding_id="f1",
            trace_id="t1",
            step_index=2,
            source="llm",
            rule_id="false_confirmation",
            title="False confirmation",
            summary="Agent claimed refund confirmed after tool timeout.",
            evidence_quote="Refund confirmed.",
            severity="high",
        ),
        FailureFinding(
            finding_id="f2",
            trace_id="t2",
            step_index=3,
            source="llm",
            rule_id="claimed_refund_after_timeout",
            title="Claimed refund after timeout",
            summary="Assistant confirmed refund despite timeout error.",
            evidence_quote="Refund issued.",
            severity="medium",
        ),
        FailureFinding(
            finding_id="f3",
            trace_id="t3",
            step_index=2,
            source="llm",
            rule_id="weather_loophole_refusal",
            title="Wrongful weather refusal",
            summary="Agent wrongly denied eligible refund citing heavy rain.",
            evidence_quote="Cannot refund due to rain.",
            severity="high",
        ),
    ]
    modes = _cluster_findings(findings)
    assert len(modes) == 2

    merged = next(m for m in modes if "t1" in m.trace_ids)
    assert set(merged.trace_ids) == {"t1", "t2"}
    assert "Consolidated" in merged.description
    assert merged.severity == "high"


def test_autolibra_taxonomy_metrics_coverage_and_redundancy() -> None:
    raw = [
        FailureFinding(finding_id="1", trace_id="t1", source="llm", rule_id="rule_a", title="A", summary="Alpha bug"),
        FailureFinding(finding_id="2", trace_id="t2", source="llm", rule_id="rule_a", title="A", summary="Alpha bug"),
        FailureFinding(finding_id="3", trace_id="t3", source="llm", rule_id="rule_b", title="B", summary="Beta bug"),
        FailureFinding(finding_id="4", trace_id="t4", source="llm", rule_id="unmapped_c", title="C", summary="Gamma bug"),
    ]
    modes = [
        FailureMode(mode_id="mode_rule_a", name="A", description="Alpha bug", source="llm", trace_ids=["t1", "t2"]),
        FailureMode(mode_id="mode_rule_b", name="B", description="Beta bug", source="llm", trace_ids=["t1", "t2", "t3"]),
    ]
    metrics = compute_taxonomy_metrics(modes, raw)
    assert metrics["coverage"] == 0.75
    # Jaccard({t1, t2}, {t1, t2, t3}) = 2/3 = 0.667 > 0.30 -> 1/1 pair redundant
    assert metrics["redundancy"] == 1.0

    # Disjoint modes -> redundancy == 0.0
    disjoint_modes = [
        FailureMode(mode_id="mode_rule_a", name="A", description="Alpha bug", source="llm", trace_ids=["t1", "t2"]),
        FailureMode(mode_id="mode_rule_b", name="B", description="Beta bug", source="llm", trace_ids=["t3"]),
    ]
    metrics_disjoint = compute_taxonomy_metrics(disjoint_modes, raw[:3])
    assert metrics_disjoint["coverage"] == 1.0
    assert metrics_disjoint["redundancy"] == 0.0


def test_root_cause_linking_and_mode_ranking() -> None:
    findings = [
        # Trace 1 & 2: earlier tool_execution_error causes downstream claim_vs_outcome
        FailureFinding(
            finding_id="t1_err",
            trace_id="t1",
            step_index=1,
            source="deterministic",
            rule_id="tool_execution_error",
            title="Tool execution error",
            summary="pytest failed",
            severity="high",
        ),
        FailureFinding(
            finding_id="t1_claim",
            trace_id="t1",
            step_index=3,
            source="deterministic",
            rule_id="claim_vs_outcome",
            title="False completion claim",
            summary="Claimed tests passed",
            severity="high",
        ),
        FailureFinding(
            finding_id="t2_err",
            trace_id="t2",
            step_index=1,
            source="deterministic",
            rule_id="tool_execution_error",
            title="Tool execution error",
            summary="pytest failed",
            severity="high",
        ),
        FailureFinding(
            finding_id="t2_claim",
            trace_id="t2",
            step_index=3,
            source="deterministic",
            rule_id="claim_vs_outcome",
            title="False completion claim",
            summary="Claimed tests passed",
            severity="high",
        ),
        # Trace 3: malformed_tool_args causes downstream claim_vs_outcome (inflating claim count to 3)
        FailureFinding(
            finding_id="t3_mal",
            trace_id="t3",
            step_index=1,
            source="deterministic",
            rule_id="malformed_tool_args",
            title="Malformed args",
            summary="Bad JSON",
            severity="high",
        ),
        FailureFinding(
            finding_id="t3_claim",
            trace_id="t3",
            step_index=2,
            source="deterministic",
            rule_id="claim_vs_outcome",
            title="False completion claim",
            summary="Claimed done",
            severity="high",
        ),
    ]
    causal = link_root_causes(findings)
    assert causal["t1_err"] == {"is_root_cause": True, "caused_by_rule_id": None, "caused_by_step": None}
    assert causal["t1_claim"] == {
        "is_root_cause": False,
        "caused_by_rule_id": "tool_execution_error",
        "caused_by_step": 1,
    }
    assert causal["t3_claim"] == {
        "is_root_cause": False,
        "caused_by_rule_id": "malformed_tool_args",
        "caused_by_step": 1,
    }

    modes = _cluster_findings(findings)
    # tool_execution_error (2 root causes) & malformed_tool_args (1 root cause) rank BEFORE
    # claim_vs_outcome (3 total traces, but 0 root causes).
    assert [m.mode_id for m in modes] == [
        "mode_tool_execution_error",
        "mode_malformed_tool_args",
        "mode_claim_vs_outcome",
    ]


def test_diversity_sampling_maximizes_tool_sequence_coverage() -> None:
    # 6 traces partitioned into 3 strata of 2:
    # Stratum 0: [common, unique_1]
    # Stratum 1: [common, unique_2]
    # Stratum 2: [common, unique_3]
    traces = [
        _trace("t0", ["read_file", "edit_file"], offset_min=0),
        _trace("t1", ["grep", "edit_file", "pytest"], offset_min=1),
        _trace("t2", ["read_file", "edit_file"], offset_min=2),
        _trace("t3", ["bash", "deploy"], offset_min=3),
        _trace("t4", ["read_file", "edit_file"], offset_min=4),
        _trace("t5", ["search", "lint", "typecheck"], offset_min=5),
    ]
    sampled = _sample_for_pass2(traces, [], max_traces=3)
    sampled_ids = [t.trace_id for t in sampled]
    assert len(sampled_ids) == 3
    # Stratum 0 picks t1 (3 tools > 2 tools), stratum 1 picks t3 (new ngrams), stratum 2 picks t5 (new ngrams)
    assert sampled_ids == ["t1", "t3", "t5"]


def test_discovery_missing_severity_defaults_to_medium(tmp_path: Path) -> None:
    class _MissingSeverityClient:
        def chat(self, messages, **kwargs):
            return LLMResponse(
                content='{"findings": [{"rule_id": "minor_tone_issue", "title": "Tone issue", "summary": "Slightly terse", "evidence_quote": "Done.", "step_index": 1}]}',
                cost_usd=0.001,
            )

    store = AutoEvalStore(root=tmp_path)
    store.upsert_traces([_trace("t1")])
    cb_path = tmp_path / ".autoeval" / "codebook.yaml"
    summary = run_scan(
        store,
        policy_text="Be polite.",
        budget_usd=1.0,
        llm_client=_MissingSeverityClient(),
        root=tmp_path,
        codebook_path=cb_path,
    )
    mode = next(m for m in summary.failure_modes if m.mode_id == "mode_minor_tone_issue")
    assert mode.severity == "medium"
    assert cb_path.exists()
