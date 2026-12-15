"""Langfuse v5 Public API importer (v2 observations cursor pagination) and v1 score write-back."""

from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from datetime import datetime, timedelta
from typing import Any

import httpx

from autoeval.importers.base import extract_tool_events, finalize_trace
from autoeval.importers.jsonl import (
    _coerce_content,
    _coerce_id,
    _parse_openai_messages,
    _parse_timestamp,
    _parse_tool_arguments,
    _parse_tool_calls,
    _parse_tool_definitions,
    _safe_float,
    _safe_int,
)
from autoeval.models import (
    CanonicalTrace,
    CheckVerdict,
    ImportCapabilityReport,
    Message,
    ToolDefinition,
    ToolEvent,
    TraceLineage,
    TraceMetrics,
    utc_now,
)
from autoeval.redaction import Redactor
from autoeval.store import AutoEvalStore


class LangfuseClient:
    """Thin HTTP client for Langfuse Public API (v2 observations + v1 scores)."""

    def __init__(
        self,
        host: str,
        public_key: str,
        secret_key: str,
        client: httpx.Client | None = None,
    ) -> None:
        self.host = host.rstrip("/")
        self.public_key = public_key
        self.secret_key = secret_key
        self._owns_client = client is None
        self._client = client or httpx.Client(
            auth=(public_key, secret_key),
            timeout=30.0,
        )

    def _auth_kwargs(self) -> dict[str, Any]:
        if getattr(self._client, "auth", None) is None and (self.public_key or self.secret_key):
            return {"auth": (self.public_key, self.secret_key)}
        return {}

    def get(self, path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        url = f"{self.host}{path}"
        resp = self._client.get(url, params=params, **self._auth_kwargs())
        resp.raise_for_status()
        return resp.json()

    def post(self, path: str, json_body: dict[str, Any]) -> dict[str, Any]:
        url = f"{self.host}{path}"
        resp = self._client.post(url, json=json_body, **self._auth_kwargs())
        resp.raise_for_status()
        return resp.json() if resp.content else {}

    def close(self) -> None:
        if self._owns_client:
            self._client.close()


def _obs_timestamp(obs: dict[str, Any]) -> datetime:
    raw = obs.get("endTime") or obs.get("startTime") or obs.get("createdAt")
    return _parse_timestamp(raw)


def _obs_latency_ms(obs: dict[str, Any]) -> float | None:
    if obs.get("latency") is not None and not isinstance(obs["latency"], bool):
        try:
            val = float(obs["latency"])
            if math.isfinite(val) and val >= 0:
                # Langfuse latency is sometimes in seconds (< 60) or ms; keep if >= 0
                return round(val * 1000.0, 2) if val < 60 else round(val, 2)
        except (TypeError, ValueError, OverflowError):
            pass
    start_raw = obs.get("startTime")
    end_raw = obs.get("endTime")
    if start_raw and end_raw:
        start_dt = _parse_timestamp(start_raw)
        end_dt = _parse_timestamp(end_raw)
        delta_ms = (end_dt - start_dt).total_seconds() * 1000.0
        if delta_ms >= 0:
            return round(delta_ms, 2)
    return None


def _extract_tools_from_obs(obs: dict[str, Any]) -> list[ToolDefinition]:
    candidates: list[Any] = []
    meta = obs.get("metadata") if isinstance(obs.get("metadata"), dict) else {}
    inp = obs.get("input") if isinstance(obs.get("input"), dict) else {}
    params = obs.get("modelParameters") if isinstance(obs.get("modelParameters"), dict) else {}
    for container in (meta, inp, params, obs):
        for key in ("tools", "tool_definitions", "functions"):
            if container.get(key):
                candidates.append(container[key])
    for cand in candidates:
        defs = _parse_tool_definitions(cand)
        if defs:
            return defs
    return []


def _extract_input_messages(raw_input: Any) -> list[Message]:
    if isinstance(raw_input, list):
        return _parse_openai_messages(raw_input)
    if isinstance(raw_input, dict):
        if isinstance(raw_input.get("messages"), list):
            return _parse_openai_messages(raw_input["messages"])
        if "role" in raw_input and ("content" in raw_input or "tool_calls" in raw_input):
            return _parse_openai_messages([raw_input])
        if "prompt" in raw_input or "query" in raw_input:
            text = _coerce_content(raw_input.get("prompt") or raw_input.get("query"))
            return [Message(step_index=0, role="user", content=text)]
    if isinstance(raw_input, str) and raw_input.strip():
        return [Message(step_index=0, role="user", content=raw_input)]
    return []


def _extract_output_message(raw_output: Any, step_idx: int) -> Message | None:
    if raw_output is None:
        return None
    if isinstance(raw_output, dict):
        if isinstance(raw_output.get("choices"), list) and raw_output["choices"]:
            first = raw_output["choices"][0]
            msg_dict = first.get("message") if isinstance(first, dict) else first
            if isinstance(msg_dict, dict):
                parsed = _parse_openai_messages([msg_dict])
                if parsed:
                    return parsed[0].model_copy(update={"step_index": step_idx})
        if "role" in raw_output or "content" in raw_output or "tool_calls" in raw_output:
            tool_calls = _parse_tool_calls(raw_output.get("tool_calls"), step_idx)
            return Message(
                step_index=step_idx,
                role="assistant",
                content=_coerce_content(raw_output.get("content")),
                tool_calls=tool_calls,
            )
        return Message(step_index=step_idx, role="assistant", content=json.dumps(raw_output))
    text = _coerce_content(raw_output)
    if text:
        return Message(step_index=step_idx, role="assistant", content=text)
    return None


def _messages_signature(msgs: list[Message]) -> list[tuple[str, str, int]]:
    return [(m.role, m.content, len(m.tool_calls)) for m in msgs]


def _observations_to_trace(
    external_trace_id: str,
    observations: list[dict[str, Any]],
    redactor: Redactor | None = None,
) -> CanonicalTrace:
    ordered = sorted(
        observations,
        key=lambda o: (_parse_timestamp(o.get("startTime") or o.get("createdAt")), str(o.get("id", ""))),
    )
    obs_ids = [str(o["id"]) for o in ordered if o.get("id")]
    root_obs = next((o for o in ordered if not o.get("parentObservationId")), ordered[0])
    root_span_id = str(root_obs["id"]) if root_obs.get("id") else None

    session_id = next((str(o["sessionId"]) for o in ordered if o.get("sessionId")), None)
    created_at = _parse_timestamp(ordered[0].get("startTime") or ordered[0].get("createdAt"))

    tool_defs: list[ToolDefinition] = []
    tags: list[str] = []
    seen_tags: set[str] = set()
    for obs in ordered:
        if not tool_defs:
            tool_defs = _extract_tools_from_obs(obs)
        for t in obs.get("tags") or []:
            ts = str(t)
            if ts not in seen_tags:
                seen_tags.add(ts)
                tags.append(ts)

    generations = [o for o in ordered if str(o.get("type", "")).upper() == "GENERATION"]
    messages: list[Message] = []

    if generations:
        # Handle cumulative conversation history across multi-step generations
        accumulated: list[Message] = []
        for gen in generations:
            in_msgs = _extract_input_messages(gen.get("input"))
            out_msg = _extract_output_message(gen.get("output"), len(in_msgs))
            if (
                accumulated
                and len(in_msgs) >= len(accumulated)
                and _messages_signature(in_msgs[: len(accumulated)]) == _messages_signature(accumulated)
            ) or not accumulated:
                accumulated = list(in_msgs)
            else:
                for m in in_msgs:
                    if not accumulated or _messages_signature([m]) != _messages_signature([accumulated[-1]]):
                        accumulated.append(m)
            if out_msg is not None:
                accumulated.append(out_msg)
        messages = [m.model_copy(update={"step_index": i}) for i, m in enumerate(accumulated)]
    else:
        # Fallback if trace only contains root/span observations
        in_msgs = _extract_input_messages(root_obs.get("input"))
        out_msg = _extract_output_message(root_obs.get("output"), len(in_msgs))
        messages = list(in_msgs)
        if out_msg is not None:
            messages.append(out_msg)
        messages = [m.model_copy(update={"step_index": i}) for i, m in enumerate(messages)]

    span_tool_events: list[ToolEvent] = []
    for idx, obs in enumerate(ordered):
        obs_type = str(obs.get("type", "")).upper()
        is_tool_span = obs_type == "TOOL" or (
            obs_type == "SPAN"
            and obs.get("parentObservationId") is not None
            and (obs.get("input") is not None or obs.get("output") is not None)
        )
        if not is_tool_span:
            continue
        raw_args = obs.get("input")
        args, raw_str, parse_err = _parse_tool_arguments(raw_args)
        out_val = obs.get("output")
        out_text = _coerce_content(out_val)
        level = str(obs.get("level") or "").upper()
        is_err = level == "ERROR" or (isinstance(out_val, dict) and bool(out_val.get("error")))
        err_msg = obs.get("statusMessage") or (
            str(out_val.get("error")) if isinstance(out_val, dict) and out_val.get("error") else None
        )
        meta = obs.get("metadata") if isinstance(obs.get("metadata"), dict) else {}
        span_tool_events.append(
            ToolEvent(
                step_index=idx,
                tool_call_id=_coerce_id(meta.get("tool_call_id")) or _coerce_id(obs.get("id")),
                name=str(obs.get("name") or "tool"),
                arguments=args,
                raw_arguments=raw_str,
                parse_error=parse_err,
                result=out_val,
                result_text=out_text,
                is_error=is_err,
                error_message=str(err_msg) if err_msg else None,
                latency_ms=_obs_latency_ms(obs),
                source="tool_span",
            )
        )

    tool_events = extract_tool_events(messages, span_tool_events=span_tool_events)

    in_tok = 0
    out_tok = 0
    tot_tok = 0
    cost_usd = 0.0
    total_latency_ms = 0.0
    model_name: str | None = None

    for obs in generations or ordered:
        if obs.get("model") and not model_name:
            model_name = str(obs["model"])
        usage = obs.get("usage") if isinstance(obs.get("usage"), dict) else {}
        usage_details = obs.get("usageDetails") if isinstance(obs.get("usageDetails"), dict) else {}
        in_tok += _safe_int(usage.get("input") or usage.get("promptTokens") or usage_details.get("input"))
        out_tok += _safe_int(usage.get("output") or usage.get("completionTokens") or usage_details.get("output"))
        tot_tok += _safe_int(usage.get("total") or usage.get("totalTokens") or usage_details.get("total"))
        cost_usd += _safe_float(obs.get("calculatedTotalCost") or usage.get("totalCost"))
        lat = _obs_latency_ms(obs)
        if lat:
            total_latency_ms += lat

    if tot_tok == 0 and (in_tok or out_tok):
        tot_tok = in_tok + out_tok

    trace = CanonicalTrace(
        trace_id=external_trace_id,
        session_id=session_id,
        created_at=created_at,
        lineage=TraceLineage(
            source_platform="langfuse",
            external_trace_id=external_trace_id,
            external_session_id=session_id,
            root_span_id=root_span_id,
            observation_ids=obs_ids,
        ),
        messages=messages,
        tool_definitions=tool_defs,
        tool_events=tool_events,
        metrics=TraceMetrics(
            total_latency_ms=round(total_latency_ms, 2),
            input_tokens=in_tok,
            output_tokens=out_tok,
            total_tokens=tot_tok,
            cost_usd=round(cost_usd, 6),
            model=model_name,
        ),
        tags=tags,
    )
    return finalize_trace(trace, redactor=redactor)


def import_langfuse(
    store: AutoEvalStore,
    lf: LangfuseClient,
    *,
    days: int = 7,
    quiet_minutes: int = 15,
    redactor: Redactor | None = None,
) -> ImportCapabilityReport:
    """Import observations from Langfuse v2 endpoint with resumable cursor pagination."""
    saved_cursor, cursor_meta = store.get_cursor("langfuse")
    now = utc_now()
    default_from = (now - timedelta(days=days)).isoformat()
    from_start_time = str(cursor_meta.get("latest_timestamp") or default_from)
    cursor: str | None = saved_cursor

    all_observations: list[dict[str, Any]] = []
    pages_fetched = 0
    seen_cursors: set[str] = set()
    if cursor is not None:
        seen_cursors.add(cursor)

    while True:
        params: dict[str, Any] = {"limit": 1000}
        if cursor is not None:
            params["cursor"] = cursor
        else:
            params["fromStartTime"] = from_start_time

        payload = lf.get("/api/public/v2/observations", params=params)
        pages_fetched += 1
        page_data = payload.get("data") or []
        all_observations.extend(page_data)

        meta = payload.get("meta") or {}
        next_cursor = meta.get("cursor")
        # CRITICAL: loop strictly until meta.cursor is None/empty even if data is empty.
        if next_cursor is None:
            break
        next_cursor_str = str(next_cursor)
        if not next_cursor_str or next_cursor_str in seen_cursors:
            break
        seen_cursors.add(next_cursor_str)
        cursor = next_cursor_str

    by_trace: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for obs in all_observations:
        tid = obs.get("traceId")
        if tid:
            by_trace[str(tid)].append(obs)

    trace_latest: dict[str, datetime] = {}
    trace_earliest: dict[str, datetime] = {}
    session_latest: dict[str, datetime] = {}
    trace_session: dict[str, str | None] = {}

    for tid, obs_list in by_trace.items():
        ts_list = [_obs_timestamp(o) for o in obs_list]
        latest = max(ts_list)
        trace_latest[tid] = latest
        trace_earliest[tid] = min(ts_list)
        sess = next((str(o["sessionId"]) for o in obs_list if o.get("sessionId")), None)
        trace_session[tid] = sess
        if sess is not None:
            prev = session_latest.get(sess)
            if prev is None or latest > prev:
                session_latest[sess] = latest

    quiet_cutoff = now - timedelta(minutes=quiet_minutes)
    skipped_active = 0
    earliest_skipped_ts: datetime | None = None
    traces: list[CanonicalTrace] = []
    latest_imported_ts: datetime | None = None

    for tid, obs_list in by_trace.items():
        sess = trace_session[tid]
        is_active = quiet_minutes > 0 and (
            trace_latest[tid] > quiet_cutoff
            or (sess is not None and session_latest[sess] > quiet_cutoff)
        )

        if is_active:
            skipped_active += 1
            t_early = trace_earliest[tid]
            if earliest_skipped_ts is None or t_early < earliest_skipped_ts:
                earliest_skipped_ts = t_early
            continue

        tr = _observations_to_trace(tid, obs_list, redactor=redactor)
        traces.append(tr)
        if latest_imported_ts is None or trace_latest[tid] > latest_imported_ts:
            latest_imported_ts = trace_latest[tid]

    inserted_new, updated_existing = store.upsert_traces(traces)

    if earliest_skipped_ts is not None:
        watermark_dt = (
            min(latest_imported_ts, earliest_skipped_ts)
            if latest_imported_ts is not None
            else earliest_skipped_ts
        )
        next_watermark = watermark_dt.isoformat()
    else:
        next_watermark = (
            latest_imported_ts.isoformat() if latest_imported_ts is not None else from_start_time
        )
    store.set_cursor(
        "langfuse",
        None,
        {
            "latest_timestamp": next_watermark,
            "pages_fetched": pages_fetched,
            "skipped_active_count": skipped_active,
        },
    )

    session_ids = {t.session_id for t in traces if t.session_id}
    pii_total = sum(t.pii_redacted_count for t in traces)
    replay_capable = sum(1 for t in traces if t.capabilities.can_replay_step)
    eval_only = len(traces) - replay_capable

    warnings: list[str] = []
    if eval_only > 0:
        warnings.append(
            f"{eval_only} trace(s) lack tool_definitions or replayable assistant steps "
            "(eval-only mode; skipped in replay --step)."
        )
    if skipped_active > 0:
        warnings.append(
            f"Skipped {skipped_active} active trace(s)/session(s) updated within the last {quiet_minutes} minutes."
        )

    return ImportCapabilityReport(
        source="langfuse",
        imported_count=inserted_new,
        skipped_active_count=skipped_active,
        skipped_duplicate_count=updated_existing,
        session_count=len(session_ids),
        pii_fields_redacted=pii_total,
        replay_capable_count=replay_capable,
        eval_only_count=eval_only,
        warnings=warnings,
    )


def deterministic_score_id(external_trace_id: str, check_id: str, rubric_version: int) -> str:
    """Compute idempotent Langfuse score ID from trace, check, and rubric version."""
    raw = f"{external_trace_id}:{check_id}:{rubric_version}".encode()
    return hashlib.sha256(raw).hexdigest()[:32]


def write_scores_to_langfuse(
    lf: LangfuseClient,
    verdicts: list[CheckVerdict],
    traces_by_id: dict[str, CanonicalTrace],
) -> int:
    """Write binary evaluation verdicts to Langfuse via POST /api/public/scores idempotently."""
    written = 0
    for verdict in verdicts:
        if verdict.abstained:
            continue
        trace = traces_by_id.get(verdict.trace_id)
        if trace is None or not trace.lineage.external_trace_id:
            continue
        ext_trace_id = trace.lineage.external_trace_id
        score_id = deterministic_score_id(ext_trace_id, verdict.check_id, verdict.rubric_version)
        body: dict[str, Any] = {
            "id": score_id,
            "traceId": ext_trace_id,
            "name": verdict.check_id,
            "value": 1.0 if verdict.passed else 0.0,
            "dataType": "NUMERIC",
            "comment": verdict.reason[:500] if verdict.reason else "",
        }
        lf.post("/api/public/scores", body)
        written += 1
    return written
