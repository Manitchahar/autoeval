"""Pass 2 LLM/harness failure discovery and clustering into FailureModes."""

from __future__ import annotations

import inspect
import json
import re
from pathlib import Path
from typing import Any
from uuid import uuid4

from autoeval.config import reports_dir, workspace_dir
from autoeval.llm import DemoLLMClient, LLMClient
from autoeval.models import CanonicalTrace, FailureFinding, FailureMode, ScanSummary
from autoeval.redaction import redact_trace, redacted_system_prompt
from autoeval.scanner.deterministic import scan_all_deterministic
from autoeval.store import AutoEvalStore

_CODING_AGENT_HARNESSES = {"claude", "codex", "agy", "copilot"}

_SEVERITY_RANK = {"high": 0, "medium": 1, "low": 2}


def _strip_json_fences(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*", "", stripped, flags=re.IGNORECASE)
        stripped = re.sub(r"\s*```$", "", stripped)
    return stripped.strip()


def _normalize_rule_id(rule_id: str) -> str:
    norm = re.sub(r"[^a-z0-9]+", "_", rule_id.strip().lower()).strip("_")
    return norm or "unknown_failure"


def format_redacted_trace_summary(trace: CanonicalTrace) -> str:
    """Format a redacted trace into a compact transcript for discovery/judging."""
    needs_redaction = (bool(trace.messages) and not trace.redacted_messages) or (
        bool(trace.tool_events) and not trace.redacted_tool_events
    )
    safe_trace = redact_trace(trace) if needs_redaction else trace
    lines: list[str] = [f"TRACE {safe_trace.trace_id}"]
    if safe_trace.system_prompt:
        lines.append(f"[system]: {redacted_system_prompt(safe_trace)[:400]}")

    for msg in safe_trace.effective_messages(redacted=True):
        lines.append(f"[step {msg.step_index}] {msg.role.upper()}: {msg.content}")
        for tc in msg.tool_calls:
            args_json = json.dumps(tc.arguments, ensure_ascii=False)
            lines.append(f"  tool_call: {tc.name}({args_json})")
            if tc.parse_error:
                lines.append(f"  tool_parse_error: {tc.parse_error}")

    for ev in safe_trace.effective_tool_events(redacted=True):
        args_json = json.dumps(ev.arguments, ensure_ascii=False)
        status = "ERROR" if ev.is_error else "OK"
        res_str = ev.result_text or (json.dumps(ev.result, ensure_ascii=False) if ev.result is not None else "")
        lines.append(f"  tool_event [step {ev.step_index}] {ev.name}({args_json}) -> [{status}] {res_str}")

    return "\n".join(lines)


_STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "was", "not", "are", "any", "all",
    "when", "should", "must", "agent", "assistant", "user", "tool", "call", "called", "into",
    "after", "before", "only", "never", "always", "have", "has", "its", "their", "been",
}
_BOUND_QUOTE_RE = re.compile(
    r"^(?P<tt>[\w.-]+)\.(?P<ta>[\w.]+)=\S+ > (?P<st>[\w.-]+?)\.(?P<sf>[\w.]+)=\S+$"
)


def _tokens(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]{3,}", text.lower()) if w not in _STOPWORDS}


def is_demo_context(traces: list[CanonicalTrace] | None = None, policy_text: str = "") -> bool:
    """True only for the bundled SnackOverflow demo (tagged traces or its policy)."""
    if "snackoverflow" in (policy_text or "").lower():
        return True
    return bool(traces) and all(t.lineage.source_platform == "demo" or "snackoverflow" in t.tags for t in traces)


def _demo_questions(low: str) -> list[str] | None:
    """SnackOverflow-specific clarifying questions; used only on the explicit demo path."""
    if not ("weather" in low or "rain" in low or "refund" in low or "45" in low):
        return None
    if "false_confirmation" in low or "timeout" in low or "503" in low:
        return [
            "When a refund tool call times out or returns 503, should the agent escalate to a human specialist or ask the user to retry later?",
            "Is the agent ever permitted to say a refund is confirmed before the tool returns a success status?",
        ]
    if "weather" in low or "rain" in low:
        return [
            "Does heavy rain/weather waive the 45-min rule, or are orders >= 45 min late in bad weather still eligible for a full refund?",
            "Are partial credits allowed under 45 min during severe weather delays?",
            "Should the agent proactively offer an alternative remedy when weather delays are under 45 minutes?",
        ]
    return [
        "Does heavy rain/weather waive the 45-min rule?",
        "Are partial credits allowed under 45 min?",
        "Are there VIP or first-time customer exceptions to the 45-min threshold?",
    ]


def _policy_clauses(policy_text: str, query: str, k: int = 2) -> list[str]:
    """Rank policy lines by token overlap with the failure mode; return the best `k`."""
    q = _tokens(query)
    scored: list[tuple[int, int, str]] = []
    for idx, raw in enumerate((policy_text or "").splitlines()):
        line = re.sub(r"^\s*(?:[-*#]+|\d+[.)])\s*", "", raw).strip()
        if len(line) < 12:
            continue
        overlap = len(_tokens(line) & q)
        if overlap:
            scored.append((overlap, -idx, line))
    scored.sort(reverse=True)
    return [line[:220] for _, _, line in scored[:k]]


def _generic_questions(title: str, description: str, policy_text: str, quotes: list[str]) -> list[str]:
    clauses = _policy_clauses(policy_text, f"{title} {description} {' '.join(quotes[:3])}")
    questions = [
        f'Policy says: "{clause}". Is every \'{title}\' case a violation of this clause, or are there exceptions?'
        for clause in clauses
    ]
    if not clauses:
        questions.append(
            f"Should '{title}' always be marked as a failure, or are there valid policy exceptions?"
        )
    questions.append(
        "Are partial remedies, apologies, or human escalations acceptable when this situation occurs?"
    )
    questions.append(
        "What concrete evidence in the assistant reply or tool outputs separates a pass from a fail?"
    )
    return questions[:3]


def _schema_for_tool(traces: list[CanonicalTrace] | None, rule_id: str) -> tuple[str, dict[str, Any]] | None:
    slug = rule_id.removeprefix("tool_args_schema_violation").strip("_")
    for tr in traces or []:
        for d in tr.tool_definitions:
            if re.sub(r"[^a-z0-9]+", "_", d.name.lower()) == slug and d.parameters:
                return d.name, d.parameters
    return None


def _suggest_check_and_questions(
    rule_id: str,
    title: str,
    description: str,
    source: str,
    *,
    evidence_quotes: list[str] | None = None,
    policy_text: str = "",
    traces: list[CanonicalTrace] | None = None,
    demo: bool = False,
) -> tuple[str, dict[str, Any], list[str]]:
    quotes = list(evidence_quotes or [])
    if rule_id == "tool_retry_loop":
        return "max_tool_retries", {"tool": "*", "max_repeats": 2}, []
    if rule_id in ("tool_execution_error", "malformed_tool_args"):
        return "no_tool_errors", {}, []
    if rule_id.startswith("tool_args_schema_violation"):
        found = _schema_for_tool(traces, rule_id)
        if found is not None:
            return "json_schema", {"tool": found[0], "schema": found[1]}, []
        return "no_tool_errors", {}, []
    if rule_id == "arg_exceeds_prior_total":
        match = next((m for m in (_BOUND_QUOTE_RE.match(q) for q in quotes) if m), None)
        if match is not None:
            return (
                "arg_lte_tool_field",
                {
                    "target_tool": match["tt"],
                    "target_arg": match["ta"],
                    "source_tool": match["st"],
                    "source_field": match["sf"],
                },
                [],
            )
    # Explicit demo profile (SnackOverflow get_order -> issue_refund)
    if demo and rule_id == "over_refund_amount":
        return (
            "arg_lte_tool_field",
            {
                "target_tool": "issue_refund",
                "target_arg": "amount",
                "source_tool": "get_order",
                "source_field": "total",
            },
            [],
        )
    if demo and rule_id == "skipped_order_verification":
        return "tool_called", {"tool": "get_order", "before_tool": "issue_refund"}, []
    if rule_id == "empty_final_response":
        return (
            "regex",
            {"pattern": r"\S+", "must_match": True, "scope": "final_assistant"},
            [],
        )
    if rule_id == "latency_outlier":
        match = re.search(r"threshold ([\d.]+)ms", description)
        return "max_latency_ms", {"limit_ms": float(match[1]) if match else 15000}, []

    # Semantic modes -> llm_judge + 2-3 sharp clarifying questions
    questions = _demo_questions(f"{rule_id} {title} {description}".lower()) if demo else None
    if questions is None:
        questions = _generic_questions(title, description, policy_text, quotes)
    return "llm_judge", {}, questions


def _invoke_coding_harness(
    harness: Any,
    traces: list[CanonicalTrace],
    det_findings: list[FailureFinding],
    policy_text: str,
    root: Path | None,
) -> tuple[list[FailureFinding], float]:
    bundle_dir = workspace_dir(root) / "scan_bundle"
    bundle_dir.mkdir(parents=True, exist_ok=True)

    (bundle_dir / "policy.txt").write_text(policy_text or "", encoding="utf-8")
    serialized_traces = [
        {
            "trace_id": t.trace_id,
            "transcript": format_redacted_trace_summary(t),
            "metrics": t.metrics.model_dump(mode="json"),
        }
        for t in traces
    ]
    (bundle_dir / "traces.json").write_text(
        json.dumps(serialized_traces, indent=2), encoding="utf-8"
    )
    (bundle_dir / "deterministic_findings.json").write_text(
        json.dumps([f.model_dump(mode="json") for f in det_findings], indent=2),
        encoding="utf-8",
    )

    prompt = (
        "Inspect the redacted traces in traces.json against policy.txt in read-only mode. "
        "Identify semantic policy violations and assistant failures not already covered by "
        "deterministic_findings.json. Return JSON: "
        '{"findings": [{"trace_id": str, "rule_id": str, "title": str, "summary": str, '
        '"evidence_quote": str, "step_index": int | null, "severity": "high"|"medium"|"low"}]}.'
    )

    fn = harness.run_json
    sig = inspect.signature(fn)
    kwargs: dict[str, Any] = {}
    if "context_dir" in sig.parameters:
        kwargs["context_dir"] = bundle_dir
    if "cwd" in sig.parameters:
        kwargs["cwd"] = bundle_dir
    if "bundle_dir" in sig.parameters:
        kwargs["bundle_dir"] = bundle_dir
    if "read_only" in sig.parameters:
        kwargs["read_only"] = True

    raw = fn(prompt, **kwargs) if kwargs else fn(prompt)
    if isinstance(raw, str):
        raw = json.loads(_strip_json_fences(raw))

    raw_findings = raw.get("findings", []) if isinstance(raw, dict) else (raw if isinstance(raw, list) else [])
    cost_usd = float(raw.get("cost_usd", 0.0)) if isinstance(raw, dict) else 0.0

    parsed: list[FailureFinding] = []
    for idx, item in enumerate(raw_findings, start=1):
        if not isinstance(item, dict):
            continue
        rule_id = _normalize_rule_id(str(item.get("rule_id") or "semantic_failure"))
        tid = str(item.get("trace_id") or (traces[0].trace_id if traces else "unknown"))
        sev = str(item.get("severity") or "high").lower()
        if sev not in _SEVERITY_RANK:
            sev = "high"
        parsed.append(
            FailureFinding(
                finding_id=f"{tid}:{rule_id}:harness:{idx}",
                trace_id=tid,
                step_index=item.get("step_index"),
                source="llm",
                rule_id=rule_id,
                title=str(item.get("title") or rule_id.replace("_", " ").title()),
                summary=str(item.get("summary") or ""),
                evidence_quote=str(item.get("evidence_quote") or "")[:400],
                severity=sev,  # type: ignore[arg-type]
            )
        )
    return parsed, cost_usd


def _discover_via_llm(
    traces: list[CanonicalTrace],
    policy_text: str,
    budget_usd: float,
    llm_client: LLMClient,
) -> tuple[list[FailureFinding], float]:
    findings: list[FailureFinding] = []
    cumulative_cost = 0.0

    system_prompt = (
        "You are an expert AI agent failure discovery analyzer. "
        "Given a policy and a redacted agent trace, discover any semantic failures or "
        "policy violations (such as unauthorized actions, false confirmations after tool errors, "
        "or wrongful refusals). Return strict JSON: "
        '{"findings": [{"rule_id": str, "title": str, "summary": str, '
        '"evidence_quote": str, "step_index": int | null, "severity": "high"|"medium"|"low"}]}.'
    )

    for trace in traces:
        if cumulative_cost >= budget_usd:
            break
        transcript = format_redacted_trace_summary(trace)
        if isinstance(llm_client, DemoLLMClient):
            user_prompt = f"TRACE:\n{transcript}"
        else:
            user_prompt = (
                f"POLICY:\n{policy_text or 'No policy document provided; flag clear assistant/tool failures.'}\n\n"
                f"TRACE:\n{transcript}"
            )
        resp = llm_client.chat(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.0,
            response_json=True,
        )
        cumulative_cost += float(resp.cost_usd or 0.0)

        try:
            data = json.loads(_strip_json_fences(resp.content))
        except (ValueError, TypeError):
            data = {}

        if not isinstance(data, dict) or not isinstance(data.get("findings"), list):
            raise TypeError("Discovery model did not return a findings list. Retry before generating checks.")
        raw_list = data["findings"]
        for idx, item in enumerate(raw_list, start=1):
            if not isinstance(item, dict):
                continue
            rule_id = _normalize_rule_id(str(item.get("rule_id") or "semantic_failure"))
            sev = str(item.get("severity") or "high").lower()
            if sev not in _SEVERITY_RANK:
                sev = "high"
            findings.append(
                FailureFinding(
                    finding_id=f"{trace.trace_id}:{rule_id}:llm:{idx}",
                    trace_id=trace.trace_id,
                    step_index=item.get("step_index"),
                    source="llm",
                    rule_id=rule_id,
                    title=str(item.get("title") or rule_id.replace("_", " ").title()),
                    summary=str(item.get("summary") or ""),
                    evidence_quote=str(item.get("evidence_quote") or "")[:400],
                    severity=sev,  # type: ignore[arg-type]
                )
            )

    return findings, round(cumulative_cost, 6)


def _cluster_findings(
    findings: list[FailureFinding],
    traces: list[CanonicalTrace] | None = None,
    policy_text: str = "",
) -> list[FailureMode]:
    demo = is_demo_context(traces, policy_text)
    clusters: dict[str, list[FailureFinding]] = {}
    for f in findings:
        key = _normalize_rule_id(f.rule_id)
        clusters.setdefault(key, []).append(f)

    modes: list[FailureMode] = []
    for rule_id, items in clusters.items():
        sources = {f.source for f in items}
        if sources == {"deterministic"}:
            mode_source: str = "deterministic"
        elif sources == {"llm"}:
            mode_source = "llm"
        else:
            mode_source = "mixed"

        best_sev = min(items, key=lambda f: _SEVERITY_RANK.get(f.severity, 2)).severity
        rep = items[0]
        trace_ids = list(dict.fromkeys(f.trace_id for f in items))
        quotes: list[str] = []
        for f in items:
            if f.evidence_quote and f.evidence_quote not in quotes:
                quotes.append(f.evidence_quote)
            if len(quotes) >= 5:
                break

        check_type, params, questions = _suggest_check_and_questions(
            rule_id,
            rep.title,
            rep.summary,
            mode_source,
            evidence_quotes=quotes,
            policy_text=policy_text,
            traces=traces,
            demo=demo,
        )
        modes.append(
            FailureMode(
                mode_id=f"mode_{rule_id}",
                name=rep.title,
                description=rep.summary,
                source=mode_source,  # type: ignore[arg-type]
                severity=best_sev,
                trace_ids=trace_ids,
                sample_quotes=quotes,
                suggested_check_type=check_type,
                suggested_params=params,
                clarifying_questions=questions,
                status="pending",
            )
        )

    modes.sort(
        key=lambda m: (
            _SEVERITY_RANK.get(m.severity, 2),
            -len(m.trace_ids),
            m.mode_id,
        )
    )
    return modes


def _sample_for_pass2(
    traces: list[CanonicalTrace],
    det_findings: list[FailureFinding],
    max_traces: int,
) -> list[CanonicalTrace]:
    """Select up to `max_traces` spread across deterministic hits and the full timeline."""
    if max_traces <= 0 or not traces:
        return []
    if len(traces) <= max_traces:
        return list(traces)
    flagged_ids = {f.trace_id for f in det_findings}
    selected: list[CanonicalTrace] = []
    n = len(traces)

    # Partition the timeline into `max_traces` disjoint integer strata [start, end).
    # Within each stratum, prefer a deterministic-flagged trace if present so flagged
    # traces are guaranteed representation without evicting any other stratum.
    for i in range(max_traces):
        start = i * n // max_traces
        end = (i + 1) * n // max_traces
        stratum = traces[start:end]
        pick = next((tr for tr in stratum if tr.trace_id in flagged_ids), stratum[0])
        selected.append(pick)
    return selected


def run_scan(
    store: AutoEvalStore,
    *,
    policy_text: str = "",
    budget_usd: float = 2.0,
    max_traces: int = 100,
    llm_client: LLMClient | None = None,
    harness: Any | None = None,
    root: Path | None = None,
) -> ScanSummary:
    """Run deterministic + LLM/harness failure discovery and cluster into FailureModes."""
    all_raw_traces = store.list_traces()
    redacted_traces = [
        t
        if (not t.messages or t.redacted_messages) and (not t.tool_events or t.redacted_tool_events)
        else redact_trace(t)
        for t in all_raw_traces
    ]

    # Step 1: Deterministic $0 detectors across ALL traces
    det_findings = scan_all_deterministic(redacted_traces)

    # Step 2: Pass 2 semantic failure discovery on stratified sample up to max_traces
    pass2_traces = _sample_for_pass2(redacted_traces, det_findings, max_traces)
    llm_findings: list[FailureFinding] = []
    llm_cost = 0.0
    harness_used = "demo"

    harness_name = getattr(harness, "name", "") if harness is not None else ""
    if budget_usd <= 0 or not pass2_traces or (harness is None and llm_client is None):
        harness_used = "offline"
    elif harness is not None and harness_name in _CODING_AGENT_HARNESSES:
        harness_used = harness_name
        llm_findings, llm_cost = _invoke_coding_harness(
            harness, pass2_traces, det_findings, policy_text, root
        )
    else:
        active_client = llm_client or DemoLLMClient()
        harness_used = "demo" if isinstance(active_client, DemoLLMClient) else "api"
        llm_findings, llm_cost = _discover_via_llm(
            pass2_traces, policy_text, budget_usd, active_client
        )

    # Step 3: Cluster into ranked FailureModes
    modes = _cluster_findings(
        [*det_findings, *llm_findings], redacted_traces, policy_text
    )

    summary = ScanSummary(
        scan_id=f"scan_{uuid4().hex[:10]}",
        traces_scanned=len(redacted_traces),
        deterministic_findings=len(det_findings),
        llm_findings=len(llm_findings),
        llm_cost_usd=llm_cost,
        budget_usd=budget_usd,
        harness_used=harness_used,
        failure_modes=modes,
    )
    store.save_scan(summary)

    # Optional HTML report rendering if report module is present
    try:
        from autoeval.scanner.report import render_scan_report  # type: ignore[import-not-found]
    except ImportError:
        render_scan_report = None

    if render_scan_report is not None:
        out_path = reports_dir(root) / "scan_latest.html"
        render_scan_report(summary, redacted_traces, out_path)
        summary.report_path = str(out_path)
        store.save_scan(summary)

    return summary
