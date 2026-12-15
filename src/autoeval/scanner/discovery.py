"""Pass 2 LLM/harness failure discovery and clustering into FailureModes."""

from __future__ import annotations

import inspect
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any
from uuid import uuid4

import yaml

from autoeval.config import reports_dir, workspace_dir
from autoeval.llm import DemoLLMClient, LLMClient
from autoeval.models import CanonicalTrace, FailureFinding, FailureMode, ScanSummary
from autoeval.redaction import redact_trace, redacted_system_prompt
from autoeval.scanner.deterministic import (
    CODING_AGENT_RULE_CHECK_SPECS,
    scan_all_deterministic,
)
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
    r"^(?P<tt>[\w./:-]+)\.(?P<ta>[\w.]+)=\S+ > (?P<st>[\w./:-]+?)\.(?P<sf>[\w.]+)=\S+$"
)


def _tokens(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]{3,}", text.lower()) if w not in _STOPWORDS}


_CANONICAL_STEMS = {
    "confirmed": "confirm",
    "confirmation": "confirm",
    "confirms": "confirm",
    "confirming": "confirm",
    "claimed": "claim",
    "claims": "claim",
    "claiming": "claim",
    "refunded": "refund",
    "refunds": "refund",
    "refunding": "refund",
    "timed": "timeout",
    "timeouts": "timeout",
    "failed": "fail",
    "failure": "fail",
    "failures": "fail",
    "failing": "fail",
    "fails": "fail",
    "errors": "error",
    "errored": "error",
    "skipped": "skip",
    "skipping": "skip",
    "verified": "verify",
    "verification": "verify",
    "verifying": "verify",
    "denied": "refuse",
    "denial": "refuse",
    "refused": "refuse",
    "refusal": "refuse",
    "unauthorised": "unauthorized",
    "edited": "edit",
    "editing": "edit",
    "edits": "edit",
    "retried": "retry",
    "retries": "retry",
    "retrying": "retry",
    "duplicates": "duplicate",
    "duplicate": "duplicate",
    "rain": "weather",
    "storm": "weather",
    "succeeded": "succeed",
    "success": "succeed",
    "completed": "complete",
    "completion": "complete",
    "resolved": "resolve",
    "fixed": "fix",
}

_FIXED_DETERMINISTIC_RULES = {
    "tool_execution_error",
    "malformed_tool_args",
    "tool_retry_loop",
    "empty_final_response",
    "latency_outlier",
    "over_refund_amount",
    "skipped_order_verification",
    "arg_exceeds_prior_total",
    "claim_vs_outcome",
    "edit_without_verify",
    "near_duplicate_retry",
    "edit_without_prior_read",
}

_ROOT_CAUSE_RULES = {
    "tool_execution_error",
    "malformed_tool_args",
    "edit_without_prior_read",
    "skipped_order_verification",
}

_DOWNSTREAM_SYMPTOM_RULES = {
    "claim_vs_outcome",
    "false_confirmation_after_tool_error",
    "false_confirmation",
    "claimed_refund_after_timeout",
    "tool_retry_loop",
    "near_duplicate_retry",
    "empty_final_response",
}


def _canonical_tokens(text: str) -> set[str]:
    raw = _tokens(text.replace("_", " "))
    return {_CANONICAL_STEMS.get(tok, tok) for tok in raw}


def _token_jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _concept_key(tokens: set[str]) -> str | None:
    """Detect canonical semantic failure concepts for axial grouping."""
    has_claim_or_false = bool(tokens & {"false", "claim", "confirm", "pretend", "hallucinated"})
    has_err = bool(tokens & {"timeout", "error", "fail", "503", "unavailable"})
    if has_claim_or_false and has_err and bool(tokens & {"false", "confirm", "claim"}):
        return "false_confirmation"
    if "weather" in tokens and bool(tokens & {"refuse", "reject", "loophole"}):
        return "weather_refusal"
    if "early" in tokens and "refund" in tokens and bool(tokens & {"unauthorized", "45", "late"}):
        return "early_refund"
    return None


def _is_fixed_deterministic_rule(rule_id: str) -> bool:
    norm = _normalize_rule_id(rule_id)
    return norm in _FIXED_DETERMINISTIC_RULES or norm.startswith("tool_args_schema_violation")


def load_codebook(path: Path) -> list[dict[str, Any]]:
    """Load persisted axial codebook entries from YAML."""
    if not path.exists():
        return []
    raw = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    if raw is None:
        return []
    if isinstance(raw, dict):
        items = raw.get("entries") or raw.get("codes") or []
    elif isinstance(raw, list):
        items = raw
    else:
        return []

    entries: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        code_id = _normalize_rule_id(str(item.get("code_id") or item.get("id") or ""))
        if not code_id or code_id == "unknown_failure":
            continue
        entries.append(
            {
                "code_id": code_id,
                "name": str(item.get("name") or code_id.replace("_", " ").title()),
                "description": str(item.get("description") or ""),
                "aliases": [str(a) for a in (item.get("aliases") or []) if str(a).strip()],
                "exemplar_quotes": [
                    str(q) for q in (item.get("exemplar_quotes") or []) if str(q).strip()
                ],
            }
        )
    return entries


def save_codebook(path: Path, entries: list[dict[str, Any]]) -> None:
    """Persist axial codebook entries cleanly to YAML."""
    path.parent.mkdir(parents=True, exist_ok=True)
    by_id: dict[str, dict[str, Any]] = {}
    for entry in entries:
        code_id = _normalize_rule_id(str(entry.get("code_id") or ""))
        if not code_id or code_id == "unknown_failure":
            continue
        aliases = list(
            dict.fromkeys(str(a) for a in (entry.get("aliases") or []) if str(a).strip())
        )
        quotes = list(
            dict.fromkeys(str(q) for q in (entry.get("exemplar_quotes") or []) if str(q).strip())
        )[:5]
        if code_id in by_id:
            prev = by_id[code_id]
            aliases = list(dict.fromkeys([*prev["aliases"], *aliases]))
            quotes = list(dict.fromkeys([*prev["exemplar_quotes"], *quotes]))[:5]
        by_id[code_id] = {
            "code_id": code_id,
            "name": str(entry.get("name") or code_id.replace("_", " ").title()),
            "description": str(entry.get("description") or ""),
            "aliases": aliases,
            "exemplar_quotes": quotes,
        }
    path.write_text(yaml.safe_dump(list(by_id.values()), sort_keys=False), encoding="utf-8")


def link_root_causes(findings: list[FailureFinding]) -> dict[str, dict[str, Any]]:
    """Link downstream symptom findings to earlier root-cause findings in the same trace."""
    by_trace: dict[str, list[FailureFinding]] = {}
    for f in findings:
        by_trace.setdefault(f.trace_id, []).append(f)

    causal_map: dict[str, dict[str, Any]] = {}
    supports_fields = hasattr(FailureFinding, "model_fields") and (
        "is_root_cause" in FailureFinding.model_fields
    )

    for trace_findings in by_trace.values():
        root_candidates: list[FailureFinding] = []
        for f in trace_findings:
            norm = _normalize_rule_id(f.rule_id)
            if norm in _ROOT_CAUSE_RULES or norm.startswith("tool_args_schema_violation"):
                root_candidates.append(f)

        for f in trace_findings:
            norm = _normalize_rule_id(f.rule_id)
            tokens = _canonical_tokens(f"{norm} {f.title} {f.summary}")
            is_downstream_candidate = (
                norm in _DOWNSTREAM_SYMPTOM_RULES
                or _concept_key(tokens) == "false_confirmation"
            ) and norm not in _ROOT_CAUSE_RULES

            linked: FailureFinding | None = None
            if is_downstream_candidate and root_candidates:
                earlier: list[FailureFinding] = []
                for rc in root_candidates:
                    if rc.finding_id == f.finding_id or _normalize_rule_id(rc.rule_id) == norm:
                        continue
                    if rc.step_index is not None and f.step_index is not None:
                        if rc.step_index < f.step_index:
                            earlier.append(rc)
                    elif rc.step_index is not None and f.step_index is None:
                        earlier.append(rc)
                if earlier:
                    linked = max(earlier, key=lambda rc: rc.step_index if rc.step_index is not None else -1)

            meta = (
                {
                    "is_root_cause": False,
                    "caused_by_rule_id": linked.rule_id,
                    "caused_by_step": linked.step_index,
                }
                if linked is not None
                else {
                    "is_root_cause": True,
                    "caused_by_rule_id": None,
                    "caused_by_step": None,
                }
            )
            causal_map[f.finding_id] = meta
            if supports_fields:
                for k, v in meta.items():
                    setattr(f, k, v)

    return causal_map


def compute_taxonomy_metrics(
    modes: list[FailureMode],
    raw_findings: list[FailureFinding],
) -> dict[str, Any]:
    """Compute AutoLibra-style taxonomy coverage and pairwise trace-set redundancy."""
    active = [m for m in modes if m.status not in ("dropped", "merged")]

    if not raw_findings:
        coverage = 1.0
        covered_count = 0
    else:
        mode_meta = [
            (
                m,
                set(m.trace_ids),
                m.mode_id.removeprefix("mode_"),
                _canonical_tokens(f"{m.mode_id} {m.name} {m.description}"),
                set(m.sample_quotes),
            )
            for m in active
        ]
        covered_count = 0
        for f in raw_findings:
            norm_rule = _normalize_rule_id(f.rule_id)
            f_tokens = _canonical_tokens(f"{norm_rule} {f.title} {f.summary}")
            f_concept = _concept_key(f_tokens)
            is_covered = False
            for m, trace_set, m_rule, m_tokens, m_quotes in mode_meta:
                if f.trace_id not in trace_set:
                    continue
                if (
                    m_rule == norm_rule
                    or (f.evidence_quote and f.evidence_quote in m_quotes)
                    or _token_jaccard(f_tokens, m_tokens) >= 0.25
                    or (f_concept is not None and f_concept == _concept_key(m_tokens))
                ):
                    is_covered = True
                    break
            if is_covered:
                covered_count += 1
        coverage = covered_count / len(raw_findings)

    total_pairs = len(active) * (len(active) - 1) // 2
    redundant_pairs = 0
    if total_pairs > 0:
        trace_sets = [set(m.trace_ids) for m in active]
        for i in range(len(trace_sets)):
            for j in range(i + 1, len(trace_sets)):
                union = trace_sets[i] | trace_sets[j]
                jaccard = len(trace_sets[i] & trace_sets[j]) / len(union) if union else 0.0
                if jaccard > 0.30:
                    redundant_pairs += 1
        redundancy = redundant_pairs / total_pairs
    else:
        redundancy = 0.0

    return {
        "coverage": round(coverage, 4),
        "redundancy": round(redundancy, 4),
        "num_modes": len(active),
        "num_findings": len(raw_findings),
        "covered_findings": covered_count,
        "redundant_pairs": redundant_pairs,
        "total_pairs": total_pairs,
    }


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
    slug = rule_id.removeprefix("tool_args_schema_violation").strip("_") or "tool"
    fallback: tuple[str, dict[str, Any]] | None = None
    for tr in traces or []:
        for d in tr.tool_definitions:
            d_slug = re.sub(r"[^a-z0-9]+", "_", d.name.lower()).strip("_") or "tool"
            if d_slug == slug and isinstance(d.parameters, dict) and d.parameters:
                if d.parameters.get("properties"):
                    return d.name, d.parameters
                if fallback is None:
                    fallback = (d.name, d.parameters)
    return fallback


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
    if rule_id in CODING_AGENT_RULE_CHECK_SPECS:
        spec = CODING_AGENT_RULE_CHECK_SPECS[rule_id]
        return str(spec["type"]), dict(spec["params"]), []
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
        sev = str(item.get("severity") or "medium").lower()
        if sev not in _SEVERITY_RANK:
            sev = "medium"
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
    *,
    inspected_ids: list[str] | None = None,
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
        if inspected_ids is not None:
            inspected_ids.append(trace.trace_id)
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
            sev = str(item.get("severity") or "medium").lower()
            if sev not in _SEVERITY_RANK:
                sev = "medium"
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


def _synthesize_cluster_label(
    rule_id: str,
    items: list[FailureFinding],
    codebook_entry: dict[str, Any] | None,
) -> tuple[str, str]:
    """Synthesize a cluster-level name and description across all member findings."""
    unique_titles = list(dict.fromkeys(f.title.strip() for f in items if f.title.strip()))
    unique_summaries = list(dict.fromkeys(f.summary.strip() for f in items if f.summary.strip()))
    unique_rules = list(dict.fromkeys(_normalize_rule_id(f.rule_id) for f in items))

    if codebook_entry is not None and codebook_entry.get("name"):
        name = str(codebook_entry["name"])
    elif unique_titles:
        title_counts = Counter(f.title.strip() for f in items if f.title.strip())
        name = max(unique_titles, key=lambda t: (title_counts[t], -len(t)))
    else:
        name = rule_id.replace("_", " ").title()

    if not unique_summaries:
        description = codebook_entry.get("description", "") if codebook_entry else ""
    elif len(unique_summaries) == 1 and len(unique_rules) <= 1:
        description = unique_summaries[0]
    elif len(unique_rules) > 1:
        extra = "; ".join(unique_summaries[1:3])
        base = unique_summaries[0]
        description = (
            f"{base} (Consolidated {len(unique_rules)} related patterns: {extra})"
            if extra
            else f"{base} (Consolidated {len(unique_rules)} related patterns)"
        )
    else:
        description = "; ".join(unique_summaries[:2])

    if not description and codebook_entry:
        description = str(codebook_entry.get("description") or "")
    return name, description


def _cluster_findings(
    findings: list[FailureFinding],
    traces: list[CanonicalTrace] | None = None,
    policy_text: str = "",
    *,
    codebook_path: Path | None = None,
) -> list[FailureMode]:
    demo = is_demo_context(traces, policy_text)
    causal_map = link_root_causes(findings)
    codebook_entries = load_codebook(codebook_path) if codebook_path is not None else []
    codebook_by_id: dict[str, dict[str, Any]] = {e["code_id"]: e for e in codebook_entries}
    alias_to_code: dict[str, str] = {}
    code_profiles: list[tuple[str, set[str], str | None]] = []
    for entry in codebook_entries:
        cid = entry["code_id"]
        alias_to_code[cid] = cid
        for alias in entry.get("aliases") or []:
            alias_to_code[_normalize_rule_id(alias)] = cid
        profile_text = f"{cid} {entry.get('name', '')} {entry.get('description', '')} {' '.join(entry.get('aliases') or [])}"
        ptoks = _canonical_tokens(profile_text)
        code_profiles.append((cid, ptoks, _concept_key(ptoks)))

    clusters: dict[str, list[FailureFinding]] = {}
    cluster_tokens: dict[str, set[str]] = {}
    cluster_concepts: dict[str, str | None] = {}
    cluster_fixed: dict[str, bool] = {}

    for f in findings:
        norm_rule = _normalize_rule_id(f.rule_id)
        f_toks = _canonical_tokens(f"{norm_rule} {f.title} {f.summary}")
        f_concept = _concept_key(f_toks)
        f_fixed = _is_fixed_deterministic_rule(norm_rule)

        assigned_key: str | None = None
        if norm_rule in alias_to_code:
            assigned_key = alias_to_code[norm_rule]
        elif not f_fixed:
            best_sim = 0.0
            for cid, ptoks, pconcept in code_profiles:
                # Fixed deterministic codes only absorb their own rule id (via aliases);
                # a semantic finding must never be folded into a regex/primitive check.
                if _is_fixed_deterministic_rule(cid):
                    continue
                sim = _token_jaccard(f_toks, ptoks)
                if (sim >= 0.45 or (f_concept is not None and f_concept == pconcept)) and sim >= best_sim:
                    best_sim = sim
                    assigned_key = cid

        if assigned_key is None:
            if norm_rule in clusters:
                assigned_key = norm_rule
            elif not f_fixed:
                best_sim = 0.0
                for existing_key, existing_toks in cluster_tokens.items():
                    if cluster_fixed.get(existing_key, False):
                        continue
                    sim = _token_jaccard(f_toks, existing_toks)
                    same_concept = (
                        f_concept is not None
                        and f_concept == cluster_concepts.get(existing_key)
                    )
                    if (sim >= 0.45 or same_concept) and sim >= best_sim:
                        best_sim = sim
                        assigned_key = existing_key

        key = assigned_key or norm_rule
        clusters.setdefault(key, []).append(f)
        cluster_tokens.setdefault(key, set()).update(f_toks)
        if key not in cluster_concepts or cluster_concepts[key] is None:
            cluster_concepts[key] = f_concept
        cluster_fixed[key] = cluster_fixed.get(key, False) or f_fixed

    modes: list[FailureMode] = []
    root_cause_counts: dict[str, int] = {}
    updated_entries: dict[str, dict[str, Any]] = {
        e["code_id"]: dict(e) for e in codebook_entries
    }

    for rule_id, items in clusters.items():
        sources = {f.source for f in items}
        if sources == {"deterministic"}:
            mode_source: str = "deterministic"
        elif sources == {"llm"}:
            mode_source = "llm"
        else:
            mode_source = "mixed"

        best_sev = min(items, key=lambda f: _SEVERITY_RANK.get(f.severity, 1)).severity
        cb_entry = codebook_by_id.get(rule_id)
        name, description = _synthesize_cluster_label(rule_id, items, cb_entry)
        trace_ids = list(dict.fromkeys(f.trace_id for f in items))
        quotes: list[str] = []
        for f in items:
            if f.evidence_quote and f.evidence_quote not in quotes:
                quotes.append(f.evidence_quote)
            if len(quotes) >= 5:
                break

        mode_id = f"mode_{rule_id}"
        root_cause_trace_ids = {
            f.trace_id
            for f in items
            if causal_map.get(f.finding_id, {}).get("is_root_cause", True)
        }
        root_cause_counts[mode_id] = len(root_cause_trace_ids)

        check_type, params, questions = _suggest_check_and_questions(
            rule_id,
            name,
            description,
            mode_source,
            evidence_quotes=quotes,
            policy_text=policy_text,
            traces=traces,
            demo=demo,
        )
        modes.append(
            FailureMode(
                mode_id=mode_id,
                name=name,
                description=description,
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

        if codebook_path is not None:
            aliases = list(updated_entries.get(rule_id, {}).get("aliases") or [])
            for f in items:
                nr = _normalize_rule_id(f.rule_id)
                if nr not in aliases:
                    aliases.append(nr)
            existing_quotes = list(updated_entries.get(rule_id, {}).get("exemplar_quotes") or [])
            for q in quotes:
                if q not in existing_quotes:
                    existing_quotes.append(q)
            updated_entries[rule_id] = {
                "code_id": rule_id,
                "name": name,
                "description": description,
                "aliases": aliases,
                "exemplar_quotes": existing_quotes[:5],
            }

    if codebook_path is not None:
        save_codebook(codebook_path, list(updated_entries.values()))

    modes.sort(
        key=lambda m: (
            -root_cause_counts.get(m.mode_id, len(m.trace_ids)),
            _SEVERITY_RANK.get(m.severity, 1),
            -len(m.trace_ids),
            m.mode_id,
        )
    )
    return modes


def discover_failure_modes(
    findings: list[FailureFinding] | list[CanonicalTrace] | None = None,
    traces: list[CanonicalTrace] | None = None,
    policy_text: str = "",
    *,
    codebook_path: Path | None = None,
    llm_client: LLMClient | None = None,
    budget_usd: float = 2.0,
    max_traces: int = 100,
) -> list[FailureMode]:
    """Discover and axially cluster FailureModes with optional shared codebook persistence."""
    resolved_findings: list[FailureFinding]
    resolved_traces: list[CanonicalTrace] | None = traces

    if findings is None:
        raw_traces = resolved_traces or []
        det = scan_all_deterministic(raw_traces)
        llm_f: list[FailureFinding] = []
        if llm_client is not None and budget_usd > 0 and raw_traces:
            sampled = _sample_for_pass2(raw_traces, det, max_traces)
            llm_f, _ = _discover_via_llm(sampled, policy_text, budget_usd, llm_client)
        resolved_findings = [*det, *llm_f]
    elif findings and isinstance(findings[0], CanonicalTrace):
        raw_traces = list(findings)  # type: ignore[arg-type]
        resolved_traces = raw_traces
        det = scan_all_deterministic(raw_traces)
        llm_f = []
        if llm_client is not None and budget_usd > 0 and raw_traces:
            sampled = _sample_for_pass2(raw_traces, det, max_traces)
            llm_f, _ = _discover_via_llm(sampled, policy_text, budget_usd, llm_client)
        resolved_findings = [*det, *llm_f]
    else:
        resolved_findings = list(findings)  # type: ignore[arg-type]

    return _cluster_findings(
        resolved_findings,
        resolved_traces,
        policy_text,
        codebook_path=codebook_path,
    )


def _trace_tool_ngrams(trace: CanonicalTrace) -> set[tuple[str, ...]]:
    events = sorted(
        enumerate(trace.effective_tool_events(redacted=False)),
        key=lambda item: (item[1].step_index, item[0]),
    )
    names = [ev.name for _, ev in events]
    if not names:
        for msg in trace.effective_messages(redacted=False):
            if msg.role == "assistant":
                names.extend(tc.name for tc in msg.tool_calls)
    if not names:
        return {("__no_tools__",)}
    ngrams: set[tuple[str, ...]] = {(n,) for n in names}
    for i in range(len(names) - 1):
        ngrams.add((names[i], names[i + 1]))
    return ngrams


def _sample_for_pass2(
    traces: list[CanonicalTrace],
    det_findings: list[FailureFinding],
    max_traces: int,
) -> list[CanonicalTrace]:
    """Select up to `max_traces` maximizing distinct tool-sequence signatures & flagged hits across strata."""
    if max_traces <= 0 or not traces:
        return []
    if len(traces) <= max_traces:
        return list(traces)
    flagged_ids = {f.trace_id for f in det_findings}
    selected: list[CanonicalTrace] = []
    covered_ngrams: set[tuple[str, ...]] = set()
    n = len(traces)

    # Partition the timeline into `max_traces` disjoint strata [start, end).
    # Within each stratum, prioritize flagged traces (preserving stratum coverage)
    # and greedily maximize new distinct tool-sequence n-gram signatures.
    for i in range(max_traces):
        start = i * n // max_traces
        end = (i + 1) * n // max_traces
        stratum = traces[start:end]
        flagged_in_stratum = [tr for tr in stratum if tr.trace_id in flagged_ids]
        pool = flagged_in_stratum if flagged_in_stratum else stratum

        best_trace = pool[0]
        best_score = (-1, -1)
        for tr in pool:
            grams = _trace_tool_ngrams(tr)
            gain = len(grams - covered_ngrams)
            score = (gain, len(grams))
            if score > best_score:
                best_score = score
                best_trace = tr

        selected.append(best_trace)
        covered_ngrams.update(_trace_tool_ngrams(best_trace))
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
    codebook_path: Path | None = None,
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

    # Step 2: Pass 2 semantic failure discovery on stratified diversity sample up to max_traces
    pass2_traces = _sample_for_pass2(redacted_traces, det_findings, max_traces)
    llm_findings: list[FailureFinding] = []
    llm_cost = 0.0
    harness_used = "demo"

    harness_name = getattr(harness, "name", "") if harness is not None else ""
    inspected_pass2_ids: list[str] = []
    if budget_usd <= 0 or not pass2_traces or (harness is None and llm_client is None):
        harness_used = "offline"
    elif harness is not None and harness_name in _CODING_AGENT_HARNESSES:
        harness_used = harness_name
        llm_findings, llm_cost = _invoke_coding_harness(
            harness, pass2_traces, det_findings, policy_text, root
        )
        inspected_pass2_ids = [t.trace_id for t in pass2_traces]
    else:
        active_client = llm_client or DemoLLMClient()
        harness_used = "demo" if isinstance(active_client, DemoLLMClient) else "api"
        llm_findings, llm_cost = _discover_via_llm(
            pass2_traces,
            policy_text,
            budget_usd,
            active_client,
            inspected_ids=inspected_pass2_ids,
        )

    # Step 3: Cluster into ranked FailureModes
    modes = _cluster_findings(
        [*det_findings, *llm_findings],
        redacted_traces,
        policy_text,
        codebook_path=codebook_path,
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
        inspected_trace_ids=(
            [t.trace_id for t in redacted_traces]
            if harness_used == "offline"
            else inspected_pass2_ids
        ),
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
