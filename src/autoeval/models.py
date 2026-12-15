"""OTel GenAI / OpenInference-aligned canonical models for autoeval."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


def utc_now() -> datetime:
    return datetime.now(UTC)


class ToolCall(BaseModel):
    """A single tool invocation emitted by an assistant message."""

    id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    raw_arguments: str | None = None
    parse_error: str | None = None


class Message(BaseModel):
    """Canonical conversation message (OTel GenAI / OpenAI chat aligned)."""

    step_index: int = 0
    role: Literal["system", "user", "assistant", "tool"]
    content: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tool_call_id: str | None = None
    tool_name: str | None = None
    timestamp: datetime | None = None
    span_id: str | None = None


class ToolDefinition(BaseModel):
    """JSON Schema definition of a tool exposed to the model."""

    name: str
    description: str = ""
    parameters: dict[str, Any] = Field(default_factory=dict)


class ToolEvent(BaseModel):
    """Normalized tool execution record (prefers next-LLM-input tool message as ground truth)."""

    step_index: int
    tool_call_id: str | None = None
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    raw_arguments: str | None = None
    parse_error: str | None = None
    result: Any = None
    result_text: str = ""
    is_error: bool = False
    error_message: str | None = None
    latency_ms: float | None = None
    source: Literal["next_llm_message", "tool_span", "inferred"] = "next_llm_message"


class TraceLineage(BaseModel):
    """Upstream observability identifiers for idempotent score write-back."""

    source_platform: Literal["langfuse", "jsonl", "demo", "otel"] = "jsonl"
    external_trace_id: str
    external_session_id: str | None = None
    root_span_id: str | None = None
    observation_ids: list[str] = Field(default_factory=list)


class TraceMetrics(BaseModel):
    """Aggregated performance & spend metrics for a trace."""

    total_latency_ms: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    cost_usd: float = 0.0
    model: str | None = None


class TraceCapabilities(BaseModel):
    """Import-time capability detection so downstream steps never fail silently."""

    has_tool_definitions: bool = False
    has_tool_results: bool = False
    has_system_prompt: bool = False
    can_replay_step: bool = False
    notes: list[str] = Field(default_factory=list)


class CanonicalTrace(BaseModel):
    """Core canonical agent trace stored in local SQLite."""

    trace_id: str
    session_id: str | None = None
    created_at: datetime = Field(default_factory=utc_now)
    imported_at: datetime = Field(default_factory=utc_now)
    lineage: TraceLineage
    system_prompt: str = ""
    messages: list[Message] = Field(default_factory=list)
    tool_definitions: list[ToolDefinition] = Field(default_factory=list)
    tool_events: list[ToolEvent] = Field(default_factory=list)
    metrics: TraceMetrics = Field(default_factory=TraceMetrics)
    capabilities: TraceCapabilities = Field(default_factory=TraceCapabilities)
    pii_redacted_count: int = 0
    redacted_messages: list[Message] = Field(default_factory=list)
    redacted_tool_events: list[ToolEvent] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    def effective_messages(self, redacted: bool = True) -> list[Message]:
        if redacted and self.redacted_messages:
            return self.redacted_messages
        return self.messages

    def effective_tool_events(self, redacted: bool = True) -> list[ToolEvent]:
        if redacted and self.redacted_tool_events:
            return self.redacted_tool_events
        return self.tool_events


class ImportCapabilityReport(BaseModel):
    """Summary returned immediately after `autoeval import`."""

    source: str
    imported_count: int = 0
    skipped_active_count: int = 0
    skipped_duplicate_count: int = 0
    session_count: int = 0
    pii_fields_redacted: int = 0
    replay_capable_count: int = 0
    eval_only_count: int = 0
    warnings: list[str] = Field(default_factory=list)


class FailureFinding(BaseModel):
    """A single detected issue on a specific trace and step."""

    finding_id: str
    trace_id: str
    step_index: int | None = None
    source: Literal["deterministic", "llm"]
    rule_id: str
    title: str
    summary: str
    evidence_quote: str = ""
    severity: Literal["high", "medium", "low"] = "high"


class FailureMode(BaseModel):
    """A clustered, named production failure mode discovered by `autoeval scan`."""

    mode_id: str
    name: str
    description: str
    source: Literal["deterministic", "llm", "mixed"]
    severity: Literal["high", "medium", "low"] = "high"
    trace_ids: list[str] = Field(default_factory=list)
    sample_quotes: list[str] = Field(default_factory=list)
    suggested_check_type: str = "llm_judge"
    suggested_params: dict[str, Any] = Field(default_factory=dict)
    clarifying_questions: list[str] = Field(default_factory=list)
    clarifying_answers: dict[str, str] = Field(default_factory=dict)
    status: Literal["pending", "accepted", "dropped", "merged"] = "pending"
    merged_into: str | None = None


class ScanSummary(BaseModel):
    """Output of `autoeval scan`."""

    scan_id: str
    created_at: datetime = Field(default_factory=utc_now)
    traces_scanned: int
    deterministic_findings: int
    llm_findings: int
    llm_cost_usd: float = 0.0
    budget_usd: float = 2.0
    harness_used: str = "demo"
    failure_modes: list[FailureMode] = Field(default_factory=list)
    report_path: str | None = None
    # Traces the semantic pass actually read. Empty for older scans (treat as unknown).
    inspected_trace_ids: list[str] = Field(default_factory=list)


class JudgeCalibrationMeta(BaseModel):
    """Held-out calibration metrics recorded on an LLM judge check."""

    held_out_tpr: float | None = None
    held_out_tnr: float | None = None
    held_out_n: int = 0
    held_out_n_fail: int = 0
    held_out_n_pass: int = 0
    tune_n: int = 0
    total_labels: int = 0
    rubric_version: int = 1
    calibrated_at: datetime | None = None
    judge_fingerprint: str | None = None
    judge_backend: str | None = None


class ChecklistItem(BaseModel):
    """One atomic yes/no question an LLM judge answers about a trace.

    ``weight`` is signed (HealthBench style): a positive weight marks desired behaviour
    ("yes" is good), a negative weight marks a violation ("yes" is bad), and ``0.0`` marks a
    diagnostic item that is recorded but never scored. ``critical`` items veto the verdict
    when violated. ``needs_policy`` items encode an unresolved policy question: when the
    trace hinges on it the judge abstains instead of guessing. ``tool_only`` hints that the
    item is answerable from tool events alone and is a candidate for deterministic promotion.
    """

    id: str
    question: str
    critical: bool = False
    weight: float = 1.0
    applies_when: str | None = None
    needs_policy: bool = False
    tool_only: bool = False


class CheckSpec(BaseModel):
    """A single evaluator check stored in git-tracked `checks.yaml`."""

    id: str
    name: str
    mode_id: str | None = None
    type: Literal[
        "tool_called",
        "tool_not_called_after",
        "arg_matches",
        "arg_lte_tool_field",
        "regex",
        "reference_match",
        "json_schema",
        "max_tool_retries",
        "max_latency_ms",
        "max_tokens",
        "no_tool_errors",
        "claim_vs_outcome",
        "edit_without_verify",
        "near_duplicate_retry",
        "tool_sequence",
        "llm_judge",
        "custom_python",
    ]
    description: str = ""
    params: dict[str, Any] = Field(default_factory=dict)
    binary: bool = True
    rubric: str = ""
    examples: list[dict[str, Any]] = Field(default_factory=list)
    items: list[ChecklistItem] = Field(default_factory=list)
    calibration: JudgeCalibrationMeta = Field(default_factory=JudgeCalibrationMeta)

    def judge_fingerprint(self) -> str:
        """Identify the prompt and scoring rules independently of measured accuracy."""
        spec = self.model_dump(mode="json", include={"name", "description", "rubric", "examples", "items"})
        return hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()

    def calibration_is_current(self, backend: str | None = None) -> bool:
        return self.calibration.judge_fingerprint == self.judge_fingerprint() and (
            backend is None or self.calibration.judge_backend == backend
        )


class ChecksFile(BaseModel):
    """Root structure of git-tracked `checks.yaml`."""

    version: int = 1
    policy_path: str | None = None
    checks: list[CheckSpec] = Field(default_factory=list)


class RegressionCase(BaseModel):
    """One case in git-tracked `regression_set.json`."""

    case_id: str
    trace_id: str
    bucket: Literal["failure", "happy", "edge"]
    failure_mode_ids: list[str] = Field(default_factory=list)
    applicable_check_ids: list[str] = Field(default_factory=list)
    input_preview: str = ""
    prod_outcome_preview: str = ""
    expected_behavior: str = ""
    expected_source: Literal["policy", "human", "unspecified"] = "unspecified"
    replay_step_index: int | None = None
    can_replay_step: bool = False


class RegressionSet(BaseModel):
    """Root structure of git-tracked `regression_set.json`."""

    version: int = 1
    created_at: datetime = Field(default_factory=utc_now)
    policy_path: str | None = None
    cases: list[RegressionCase] = Field(default_factory=list)


class HumanLabel(BaseModel):
    """Single blind human verdict appended to git-tracked `labels.jsonl`."""

    label_id: str
    trace_id: str
    check_id: str
    verdict: Literal["pass", "fail", "skip"]
    note: str = ""
    annotator: str = "local"
    created_at: datetime = Field(default_factory=utc_now)


class CheckVerdict(BaseModel):
    """Result of executing a single check on a single trace."""

    trace_id: str
    check_id: str
    passed: bool
    reason: str = ""
    step_index: int | None = None
    score_type: Literal["deterministic", "llm_judge", "custom_python"] = "deterministic"
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    rubric_version: int = 1
    abstained: bool = False
    item_verdicts: list[dict[str, Any]] = Field(default_factory=list)

    @property
    def decision(self) -> bool | None:
        """A provisional score is not a decision when the evaluator abstains."""
        return None if self.abstained else self.passed


class PassRateEstimate(BaseModel):
    """Honest pass rate with bias correction and confidence interval."""

    raw_pass_rate: float
    corrected_pass_rate: float
    ci_low: float
    ci_high: float
    n_evaluated: int
    is_bias_corrected: bool = False
    warning: str | None = None


class EvalRunSummary(BaseModel):
    """Summary returned by `autoeval run`, strictly separating Prod vs Regression."""

    run_id: str
    created_at: datetime = Field(default_factory=utc_now)
    prod_sample_n: int = 0
    prod_pass_rate: PassRateEstimate | None = None
    regression_n: int = 0
    regression_passed: int = 0
    regression_pass_rate: float = 0.0
    per_check_pass_rates: dict[str, float] = Field(default_factory=dict)
    verdicts: list[CheckVerdict] = Field(default_factory=list)
    written_back_count: int = 0


class ReplayCaseDiff(BaseModel):
    """Comparison of a single regression case across k next-step replay trials."""

    case_id: str
    trace_id: str
    step_index: int
    baseline_passed: bool
    trial_passes: list[bool] = Field(default_factory=list)
    new_pass_rate: float = 0.0
    status: Literal["fixed", "broke", "flaky", "unchanged_pass", "unchanged_fail"]
    baseline_output: str = ""
    new_sample_output: str = ""
    avg_latency_ms: float = 0.0
    total_cost_usd: float = 0.0


class ReplaySummary(BaseModel):
    """Output of `autoeval replay --step`."""

    replay_id: str
    created_at: datetime = Field(default_factory=utc_now)
    prompt_source: str = "original"
    model: str = "demo"
    k_trials: int = 3
    eligible_cases: int = 0
    skipped_missing_tools: int = 0
    baseline_pass_rate: float = 0.0
    new_pass_rate: float = 0.0
    new_pass_std: float = 0.0
    avg_latency_ms: float = 0.0
    total_cost_usd: float = 0.0
    fixed_count: int = 0
    broke_count: int = 0
    flaky_count: int = 0
    case_diffs: list[ReplayCaseDiff] = Field(default_factory=list)
