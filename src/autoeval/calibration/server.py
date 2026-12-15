"""Blind human calibration server (`autoeval calibrate` -> http://localhost:7777).

Design invariants
-----------------
* **Blindness.** ``/api/queue`` never carries the AI judge's verdict, score or
  reason, and the queue order is derived only from free signals (scan findings,
  tool errors) — never from judge output — so the order itself can't leak it.
  Judge output is only exposed by ``/api/stats``, which the UI renders in the
  Calibration tab after labeling.
* **No overfitting.** Labels are split by ``split_tune_held_out``; rubric
  rewrites see Tune disagreements only and all reported accuracy is Held-Out.
* **Cheap re-scoring.** Judge verdicts are cached in memory per
  ``(check_id, rubric_version, rubric hash, trace_id)``, so a stats refresh
  only pays for traces it has never scored under the current rubric.
"""

from __future__ import annotations

import difflib
import getpass
import hashlib
import importlib
import json
import random
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field

from autoeval.config import load_config
from autoeval.llm import LLMClient, build_llm_client, judge_backend_id
from autoeval.models import CanonicalTrace, CheckSpec, CheckVerdict, HumanLabel
from autoeval.redaction import redact_trace
from autoeval.store import AutoEvalStore

TARGET_LABELS = 30
QUEUE_LIMIT = 25
PROD_SAMPLE_SIZE = 50
HISTORY_LIMIT = 40
PREVIEW_CHARS = 700

_UI_HTML = Path(__file__).resolve().parent.parent / "ui" / "calibrate.html"


# ---------------------------------------------------------------------------
# Request bodies
# ---------------------------------------------------------------------------


class LabelIn(BaseModel):
    trace_id: str
    check_id: str
    verdict: Literal["pass", "fail", "skip"]
    note: str = ""


class CalibratePreviewIn(BaseModel):
    check_id: str


class CalibrateApplyIn(BaseModel):
    check_id: str
    new_rubric: str
    preview: dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Sibling-module access (lazy so the server imports cleanly on its own)
# ---------------------------------------------------------------------------


def _mod(name: str) -> Any:
    try:
        return importlib.import_module(name)
    except ImportError as exc:  # pragma: no cover - only while modules are missing
        raise HTTPException(
            status_code=503,
            detail=f"Required module `{name}` is unavailable: {exc}",
        ) from exc


def _labels_mod() -> Any:
    return _mod("autoeval.calibration.labels")


def _stats_mod() -> Any:
    return _mod("autoeval.calibration.stats")


def _optimizer_mod() -> Any:
    return _mod("autoeval.calibration.optimizer")


def _checks_mod() -> Any:
    return _mod("autoeval.generator.checks")


def _judge_mod() -> Any:
    return _mod("autoeval.evaluators.judge")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _rubric_hash(rubric: str) -> str:
    return hashlib.sha1(rubric.encode()).hexdigest()[:12]


def _judge_spec_hash(check: CheckSpec) -> str:
    return check.judge_fingerprint()


def _stable_rank(seed: str, trace_id: str) -> str:
    return hashlib.sha1(f"{seed}:{trace_id}".encode()).hexdigest()


def _clip(text: str, n: int = PREVIEW_CHARS) -> str:
    text = text or ""
    return text if len(text) <= n else text[: n - 1].rstrip() + "…"


def _utc_dt(dt: datetime) -> datetime:
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=UTC)


def _ensure_redacted(trace: CanonicalTrace) -> CanonicalTrace:
    if (trace.messages and not trace.redacted_messages) or (
        trace.tool_events and not trace.redacted_tool_events
    ):
        return redact_trace(trace)
    return trace


def _blind_trace(trace: CanonicalTrace) -> dict[str, Any]:
    """The ONLY trace shape sent to the blind review view (no judge data)."""
    safe = _ensure_redacted(trace)
    return {
        "trace_id": safe.trace_id,
        "session_id": safe.session_id,
        "created_at": safe.created_at.isoformat(),
        "metrics": safe.metrics.model_dump(mode="json"),
        "redacted_messages": [
            m.model_dump(mode="json") for m in safe.effective_messages(redacted=True)
        ],
        "redacted_tool_events": [
            e.model_dump(mode="json") for e in safe.effective_tool_events(redacted=True)
        ],
        "pii_redacted_count": safe.pii_redacted_count,
    }


def _trace_preview(trace: CanonicalTrace | None) -> dict[str, Any] | None:
    """Compact redacted excerpt for the post-labeling disagreement table."""
    if trace is None:
        return None
    safe = _ensure_redacted(trace)
    msgs = []
    for m in safe.effective_messages(redacted=True):
        if m.role == "system":
            continue
        msgs.append(
            {
                "step_index": m.step_index,
                "role": m.role,
                "content": _clip(m.content),
                "tool_calls": [
                    {"name": tc.name, "arguments": tc.arguments} for tc in m.tool_calls
                ],
                "tool_name": m.tool_name,
            }
        )
    events = [
        {
            "step_index": e.step_index,
            "name": e.name,
            "arguments": e.arguments,
            "result_text": _clip(e.result_text, 400),
            "is_error": e.is_error,
            "error_message": e.error_message,
        }
        for e in safe.effective_tool_events(redacted=True)
    ]
    return {
        "trace_id": safe.trace_id,
        "messages": msgs,
        "tool_events": events,
        "pii_redacted_count": safe.pii_redacted_count,
    }


def _verdict_word(passed: bool | None) -> str | None:
    if passed is None:
        return None
    return "pass" if passed else "fail"


def _empty_metrics() -> dict[str, Any]:
    return {
        "tpr": None,
        "tpr_ci": None,
        "tnr": None,
        "tnr_ci": None,
        "raw_agreement": None,
        "n_total": 0,
        "n_abstained": 0,
        "n_human_fail": 0,
        "n_human_pass": 0,
        "disagreements": [],
    }


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, BaseModel):
        return obj.model_dump(mode="json")
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    return obj


# ---------------------------------------------------------------------------
# Server state
# ---------------------------------------------------------------------------


def _counts_from_split(
    labels: list[HumanLabel],
    tune: list[HumanLabel],
    held: list[HumanLabel],
) -> dict[str, Any]:
    decided = [lb for lb in labels if lb.verdict in ("pass", "fail")]
    return {
        "total_labels": len(decided),
        "skipped": sum(1 for lb in labels if lb.verdict == "skip"),
        "n_human_fail": sum(1 for lb in decided if lb.verdict == "fail"),
        "n_human_pass": sum(1 for lb in decided if lb.verdict == "pass"),
        "tune_n": len(tune),
        "held_out_n": len(held),
        "held_out_n_fail": sum(1 for lb in held if lb.verdict == "fail"),
        "target_labels": TARGET_LABELS,
    }


def _balanced_accuracy(metrics: dict[str, Any]) -> float | None:
    tpr, tnr = metrics.get("tpr"), metrics.get("tnr")
    return (tpr + tnr) / 2 if tpr is not None and tnr is not None else None


class _CalibrationState:
    def __init__(self, root: Path, demo: bool) -> None:
        self.root = root.resolve()
        self.demo = demo
        self.cfg = load_config(self.root)
        self.store = AutoEvalStore(root=self.root)
        self.llm: LLMClient = build_llm_client(self.cfg.api, demo=demo)
        self.checks_path = self.root / "checks.yaml"
        self.labels_path = self.root / "labels.jsonl"
        self.split_state_path = self.root / "calibration_splits.json"
        self.annotator = _annotator()
        self._lock = threading.Lock()
        # (check_id, rubric_version, judge_spec_hash) -> {trace_id: CheckVerdict}
        self._judge_cache: dict[tuple[str, int, str], dict[str, CheckVerdict]] = {}
        self._previews: dict[str, tuple[str, dict[str, Any]]] = {}
        self.judge_errors: dict[tuple[str, int, str], dict[str, str]] = {}

    # ---- checks -----------------------------------------------------------

    def judge_checks(self) -> list[CheckSpec]:
        if not self.checks_path.exists():
            return []
        checks_file = _checks_mod().load_checks(self.checks_path)
        return [c for c in checks_file.checks if c.type == "llm_judge"]

    def _find_check(self, check_id: str) -> CheckSpec | None:
        for c in self.judge_checks():
            if c.id == check_id:
                return c
        return None

    def get_check(self, check_id: str) -> CheckSpec:
        check = self._find_check(check_id)
        if check is not None:
            return check
        raise HTTPException(status_code=404, detail=f"LLM judge check `{check_id}` not found")

    # ---- labels -----------------------------------------------------------

    def labels(self, check_id: str) -> list[HumanLabel]:
        if not self.labels_path.exists():
            return []
        return list(_labels_mod().load_labels(self.labels_path, check_id))

    def split(
        self, labels: list[HumanLabel], check: CheckSpec | None = None
    ) -> tuple[list[HumanLabel], list[HumanLabel]]:
        decided = [lb for lb in labels if lb.verdict in ("pass", "fail")]
        if not decided:
            return [], []
        check_id = decided[0].check_id
        if check is None:
            check = self._find_check(check_id)
        labels_mod = _labels_mod()
        pins = labels_mod.check_pins(
            labels_mod.load_split_state(self.split_state_path), check_id
        )
        tune_only = labels_mod.check_example_trace_ids(check) if check is not None else None
        tune, held = labels_mod.split_tune_held_out(
            labels, pinned=pins, tune_only_ids=tune_only
        )
        return list(tune), list(held)

    def counts(self, check_id: str, check: CheckSpec | None = None) -> dict[str, Any]:
        labels = self.labels(check_id)
        tune, held = self.split(labels, check=check)
        return _counts_from_split(labels, tune, held)

    # ---- judge (cached per rubric version) --------------------------------

    def _cache_key(self, check: CheckSpec, client: LLMClient | None = None) -> tuple[str, int, str]:
        return (check.id, check.calibration.rubric_version, _judge_spec_hash(check) + judge_backend_id(client or self.llm))

    def evaluate_cached(
        self, check: CheckSpec, trace: CanonicalTrace, llm_client: LLMClient | None = None
    ) -> CheckVerdict:
        """Drop-in for ``evaluate_llm_judge`` that reuses verdicts for an identical rubric."""
        key = self._cache_key(check, llm_client)
        with self._lock:
            hit = self._judge_cache.get(key, {}).get(trace.trace_id)
        if hit is not None:
            return hit
        verdict = _judge_mod().evaluate_llm_judge(check, trace, llm_client or self.llm)
        with self._lock:
            self._judge_cache.setdefault(key, {})[trace.trace_id] = verdict
        return verdict

    def judge(self, check: CheckSpec, trace_ids: list[str]) -> dict[str, CheckVerdict]:
        """Score traces with the current rubric. Judge errors are left unscored
        (never silently counted as a pass) and retried on the next request."""
        key = self._cache_key(check)
        with self._lock:
            cache = self._judge_cache.setdefault(key, {})
            missing = [t for t in dict.fromkeys(trace_ids) if t not in cache]
        if missing:
            traces = [t for t in (self.store.get_trace(tid) for tid in missing) if t is not None]

            def _run(trace: CanonicalTrace) -> tuple[str, CheckVerdict | None, str | None]:
                try:
                    return trace.trace_id, self.evaluate_cached(check, trace), None
                except HTTPException:
                    raise
                except Exception as exc:  # noqa: BLE001 - one bad judge call must not sink the page
                    return trace.trace_id, None, f"{type(exc).__name__}: {exc}"

            workers = max(1, min(int(self.cfg.api.max_concurrency or 1), 16, len(traces) or 1))
            with ThreadPoolExecutor(max_workers=workers) as pool:
                results = list(pool.map(_run, traces))
            with self._lock:
                errs = self.judge_errors.setdefault(key, {})
                for tid, _verdict, err in results:
                    if err:
                        errs[tid] = err
                    else:
                        errs.pop(tid, None)
        with self._lock:
            return {t: cache[t] for t in trace_ids if t in cache}

    def errors_for(self, check: CheckSpec) -> dict[str, str]:
        with self._lock:
            return dict(self.judge_errors.get(self._cache_key(check), {}))

    # ---- previews ---------------------------------------------------------

    def preview_fingerprint(self, check: CheckSpec, labels: list[HumanLabel]) -> str:
        tune, held = self.split(labels, check=check)
        payload = json.dumps(
            {
                "check_id": check.id,
                "rubric_version": check.calibration.rubric_version,
                "judge_spec_hash": _judge_spec_hash(check),
                "judge_backend": judge_backend_id(self.llm),
                "labels": [
                    [
                        lb.label_id,
                        lb.trace_id,
                        lb.verdict,
                        lb.note,
                        _utc_dt(lb.created_at).isoformat(),
                    ]
                    for lb in sorted(labels, key=lambda item: (item.trace_id, item.label_id))
                ],
                "tune_ids": [lb.trace_id for lb in tune],
                "held_ids": [lb.trace_id for lb in held],
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        return hashlib.sha1(payload.encode("utf-8")).hexdigest()

    def remember_preview(
        self, check_id: str, preview: dict[str, Any], *, fingerprint: str = ""
    ) -> None:
        with self._lock:
            self._previews[check_id] = (fingerprint, preview)

    def last_preview(
        self,
        check_id: str,
        *,
        check: CheckSpec | None = None,
        labels: list[HumanLabel] | None = None,
    ) -> dict[str, Any] | None:
        with self._lock:
            entry = self._previews.get(check_id)
        if entry is None:
            return None
        fp, preview = entry
        if fp:
            resolved_check = check if check is not None else self._find_check(check_id)
            resolved_labels = labels if labels is not None else self.labels(check_id)
            if (
                resolved_check is None
                or self.preview_fingerprint(resolved_check, resolved_labels) != fp
            ):
                with self._lock:
                    if self._previews.get(check_id) is entry:
                        self._previews.pop(check_id, None)
                return None
        return preview

    def forget_preview(self, check_id: str) -> None:
        with self._lock:
            self._previews.pop(check_id, None)


def _annotator() -> str:
    try:
        return getpass.getuser() or "local"
    except (KeyError, OSError, ImportError):
        return "local"


# ---------------------------------------------------------------------------
# Stats assembly
# ---------------------------------------------------------------------------


def _metrics(labels: list[HumanLabel], verdicts: dict[str, bool | None]) -> dict[str, Any]:
    scored = [lb for lb in labels if lb.verdict in ("pass", "fail") and lb.trace_id in verdicts]
    if not scored:
        return _empty_metrics()
    out = dict(_stats_mod().compute_judge_metrics(scored, verdicts))
    base = _empty_metrics()
    base.update(out)
    return base


def _enrich_disagreements(
    raw: list[Any],
    labels_by_trace: dict[str, HumanLabel],
    verdicts: dict[str, CheckVerdict],
    traces: dict[str, CanonicalTrace | None],
    split_name: str,
) -> list[dict[str, Any]]:
    rows = []
    for item in raw or []:
        d = _jsonable(item) if not isinstance(item, dict) else dict(item)
        tid = d.get("trace_id")
        if not tid:
            continue
        lb = labels_by_trace.get(tid)
        v = verdicts.get(tid)
        rows.append(
            {
                "trace_id": tid,
                "split": split_name,
                "human_verdict": lb.verdict if lb else d.get("human_verdict"),
                "human_note": (lb.note if lb else d.get("note")) or "",
                "judge_verdict": _verdict_word(v.decision) if v else d.get("judge_verdict"),
                "judge_reason": v.reason if v else "",
                "judge_step_index": v.step_index if v else None,
                "labeled_at": lb.created_at.isoformat() if lb else None,
                "preview": _trace_preview(traces.get(tid)),
            }
        )
    return rows


def _build_stats(state: _CalibrationState, check: CheckSpec, prod_sample: int) -> dict[str, Any]:
    labels = state.labels(check.id)
    decided = [lb for lb in labels if lb.verdict in ("pass", "fail")]
    tune, held = state.split(labels, check=check)
    tune_ids = {lb.trace_id for lb in tune}
    held_ids = {lb.trace_id for lb in held}

    judged = state.judge(check, [lb.trace_id for lb in decided])
    passed_map = {tid: v.decision for tid, v in judged.items()}
    labels_by_trace = {lb.trace_id: lb for lb in labels}
    trace_cache: dict[str, CanonicalTrace | None] = {}

    def _trace(tid: str) -> CanonicalTrace | None:
        if tid not in trace_cache:
            trace_cache[tid] = state.store.get_trace(tid)
        return trace_cache[tid]

    held_metrics = _metrics(held, passed_map)
    tune_metrics = _metrics(tune, passed_map)

    held_dis_raw = held_metrics.get("disagreements") or []
    tune_dis_raw = tune_metrics.get("disagreements") or []
    for d in list(held_dis_raw) + list(tune_dis_raw):
        tid = d.get("trace_id") if isinstance(d, dict) else getattr(d, "trace_id", None)
        if tid:
            _trace(tid)

    held_metrics["disagreements"] = _enrich_disagreements(
        held_dis_raw, labels_by_trace, judged, trace_cache, "held_out"
    )
    tune_disagreements = _enrich_disagreements(
        tune_dis_raw, labels_by_trace, judged, trace_cache, "tune"
    )

    # ---- bias-corrected production estimate --------------------------------
    all_ids = [t.trace_id for t in state.store.list_traces()]
    rng = random.Random(f"prod:{check.id}")
    sample_ids = all_ids if len(all_ids) <= prod_sample else rng.sample(all_ids, prod_sample)
    prod_verdicts = state.judge(check, sample_ids) if sample_ids else {}
    n_abstained = sum(v.abstained for v in prod_verdicts.values())
    n_eval = len(prod_verdicts) - n_abstained
    raw_passes = sum(v.decision is True for v in prod_verdicts.values())
    prod_estimate: dict[str, Any] | None = None
    if n_eval and not n_abstained:
        tpr = None if held_metrics["n_abstained"] else held_metrics.get("tpr")
        tnr = None if held_metrics["n_abstained"] else held_metrics.get("tnr")
        est = _stats_mod().estimate_pass_rate(
            raw_passes,
            n_eval,
            tpr=tpr,
            tnr=tnr,
            cal_n_fail=int(held_metrics.get("n_human_fail") or 0),
            cal_n_pass=int(held_metrics.get("n_human_pass") or 0),
        )
        prod_estimate = _jsonable(est)
        prod_estimate["raw_passes"] = raw_passes
        prod_estimate["population_n"] = len(all_ids)

    # ---- labeled history (post-labeling only) ------------------------------
    history = []
    for lb in sorted(labels, key=lambda x: _utc_dt(x.created_at), reverse=True)[:HISTORY_LIMIT]:
        v = judged.get(lb.trace_id)
        split_name = (
            "held_out" if lb.trace_id in held_ids else "tune" if lb.trace_id in tune_ids else "skip"
        )
        judge_word = _verdict_word(v.decision) if v else None
        history.append(
            {
                "trace_id": lb.trace_id,
                "human_verdict": lb.verdict,
                "note": lb.note,
                "annotator": lb.annotator,
                "created_at": lb.created_at.isoformat(),
                "split": split_name,
                "judge_verdict": judge_word,
                "judge_reason": v.reason if v else "",
                "agrees": (judge_word == lb.verdict) if (judge_word and lb.verdict != "skip") else None,
            }
        )

    requested = {lb.trace_id for lb in decided} | set(sample_ids)
    errors = {tid: msg for tid, msg in state.errors_for(check).items() if tid in requested}

    return {
        "check": _check_payload(check),
        "counts": _counts_from_split(labels, tune, held),
        "judge_errors": {
            "count": len(errors),
            "example": next(iter(errors.values()), None),
        },
        "held_out": held_metrics,
        "tune": {
            "n_total": len(tune),
            "scored_n": tune_metrics.get("n_total", 0),
            "n_abstained": tune_metrics["n_abstained"],
            "disagreements_count": len(tune_disagreements),
            "raw_agreement": tune_metrics.get("raw_agreement"),
            "disagreements": tune_disagreements,
        },
        "prod_estimate": prod_estimate,
        "prod_abstained": n_abstained,
        "labeled_history": history,
        "last_preview": state.last_preview(check.id, check=check, labels=labels),
    }


def _check_payload(check: CheckSpec) -> dict[str, Any]:
    return {
        "id": check.id,
        "name": check.name,
        "description": check.description,
        "mode_id": check.mode_id,
        "rubric": check.rubric,
        "rubric_version": check.calibration.rubric_version,
        "calibration": check.calibration.model_dump(mode="json"),
    }


# ---------------------------------------------------------------------------
# Queue ordering (blind: uses only free, non-judge signals)
# ---------------------------------------------------------------------------


def _flagged_trace_ids(state: _CalibrationState, check: CheckSpec) -> set[str]:
    flagged: set[str] = set()
    scan = state.store.get_latest_scan()
    if scan is not None:
        for mode in scan.failure_modes:
            if check.mode_id and mode.mode_id != check.mode_id:
                continue
            flagged.update(mode.trace_ids)
    return flagged


def _uncertain(trace: CanonicalTrace) -> bool:
    """Free structural signal: errored or malformed tool activity."""
    return any(e.is_error or e.parse_error for e in trace.tool_events)


def _build_queue(state: _CalibrationState, check: CheckSpec, limit: int) -> dict[str, Any]:
    labeled = {lb.trace_id for lb in state.labels(check.id)}
    excluded = labeled | _labels_mod().check_example_trace_ids(check)
    traces = [t for t in state.store.list_traces() if t.trace_id not in excluded]
    flagged_ids = _flagged_trace_ids(state, check)
    seed = f"queue:{check.id}"

    priority = [t for t in traces if t.trace_id in flagged_ids or _uncertain(t)]
    priority_ids = {t.trace_id for t in priority}
    rest = [t for t in traces if t.trace_id not in priority_ids]
    priority.sort(key=lambda t: _stable_rank(seed, t.trace_id))
    rest.sort(key=lambda t: _stable_rank(seed, t.trace_id))

    # Interleave flagged/uncertain with random traces so reviewers see both
    # failures and normal traffic (and can't infer a verdict from position).
    ordered: list[CanonicalTrace] = []
    pi = ri = 0
    while len(ordered) < limit and (pi < len(priority) or ri < len(rest)):
        if pi < len(priority):
            ordered.append(priority[pi])
            pi += 1
        if len(ordered) < limit and ri < len(rest):
            ordered.append(rest[ri])
            ri += 1

    return {
        "check_id": check.id,
        "remaining_total": len(traces),
        "items": [_blind_trace(t) for t in ordered],
    }


# ---------------------------------------------------------------------------
# App factory
# ---------------------------------------------------------------------------


def create_calibration_app(root: Path, *, demo: bool = False) -> FastAPI:
    state = _CalibrationState(Path(root), demo)
    app = FastAPI(title="autoeval calibrate", docs_url=None, redoc_url=None)
    app.state.calibration = state

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        if not _UI_HTML.exists():
            raise HTTPException(status_code=500, detail="calibrate.html is missing")
        return HTMLResponse(
            _UI_HTML.read_text(encoding="utf-8"),
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/api/checks")
    def list_checks() -> dict[str, Any]:
        checks = state.judge_checks()
        items = []
        for c in checks:
            payload = _check_payload(c)
            payload.update(state.counts(c.id, check=c))
            items.append(payload)
        return {
            "checks": items,
            "workspace": {
                "root": state.root.name or str(state.root),
                "checks_path": str(state.checks_path),
                "labels_path": str(state.labels_path),
                "checks_file_exists": state.checks_path.exists(),
                "trace_count": state.store.count_traces(),
                "demo": state.demo,
                "annotator": state.annotator,
                "target_labels": TARGET_LABELS,
            },
        }

    @app.get("/api/queue")
    def queue(
        check_id: str = Query(...),
        limit: int = Query(QUEUE_LIMIT, ge=1, le=200),
    ) -> dict[str, Any]:
        check = state.get_check(check_id)
        return _build_queue(state, check, limit)

    @app.post("/api/labels")
    def post_label(body: LabelIn) -> dict[str, Any]:
        check = state.get_check(body.check_id)
        if state.store.get_trace(body.trace_id) is None:
            raise HTTPException(status_code=404, detail=f"trace `{body.trace_id}` not found")
        label = HumanLabel(
            label_id=uuid.uuid4().hex[:16],
            trace_id=body.trace_id,
            check_id=body.check_id,
            verdict=body.verdict,
            note=body.note.strip()[:2000],
            annotator=state.annotator,
        )
        _labels_mod().append_label(state.labels_path, label)
        state.forget_preview(body.check_id)
        return {
            "label": label.model_dump(mode="json"),
            "counts": state.counts(body.check_id, check=check),
        }

    @app.get("/api/stats")
    def stats(
        check_id: str = Query(...),
        prod_sample: int = Query(PROD_SAMPLE_SIZE, ge=0, le=1000),
    ) -> dict[str, Any]:
        check = state.get_check(check_id)
        return _build_stats(state, check, prod_sample)

    @app.post("/api/calibrate/preview")
    def calibrate_preview(body: CalibratePreviewIn) -> dict[str, Any]:
        check = state.get_check(body.check_id)
        labels = state.labels(check.id)
        traces_by_id: dict[str, CanonicalTrace] = {}
        for lb in labels:
            t = state.store.get_trace(lb.trace_id)
            if t is not None:
                traces_by_id[lb.trace_id] = t
        available = [lb for lb in labels if lb.trace_id in traces_by_id]
        tune, held = state.split(available, check=check)
        if not tune or not held:
            raise HTTPException(
                status_code=400,
                detail="Need labels in both Tune and Held-Out splits before calibrating.",
            )
        try:
            preview = _optimizer_mod().propose_calibration(
                check, labels, traces_by_id, state.llm, evaluate_fn=state.evaluate_cached,
                split_state_path=state.split_state_path,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        payload = _jsonable(preview)
        fp = state.preview_fingerprint(check, labels)
        state.remember_preview(check.id, payload, fingerprint=fp)
        return payload

    @app.post("/api/calibrate/apply")
    def calibrate_apply(body: CalibrateApplyIn) -> dict[str, Any]:
        check = state.get_check(body.check_id)
        optimizer = _optimizer_mod()
        labels_mod = _labels_mod()
        edited_rubric = body.new_rubric.strip()
        if not edited_rubric:
            raise HTTPException(status_code=400, detail="The new rubric is empty.")
        if body.preview:
            client_old_rubric = body.preview.get("old_rubric")
            if isinstance(client_old_rubric, str) and client_old_rubric != check.rubric:
                raise HTTPException(
                    status_code=409,
                    detail="The check changed after this calibration preview was created. Re-run calibration to get a fresh preview.",
                )
            client_old_ver = body.preview.get("old_rubric_version")
            if (
                isinstance(client_old_ver, int)
                and client_old_ver != check.calibration.rubric_version
            ):
                raise HTTPException(
                    status_code=409,
                    detail="The check changed after this calibration preview was created. Re-run calibration to get a fresh preview.",
                )

        # Never trust client-supplied or stale Held-Out metrics: require a fresh server preview or evaluate Held-Out authoritatively.
        labels = state.labels(check.id)
        tune, held = state.split(labels, check=check)
        authoritative = state.last_preview(body.check_id, check=check, labels=labels)

        if (
            authoritative is not None
            and edited_rubric == str(authoritative.get("new_rubric", "")).strip()
        ):
            raw = dict(authoritative)
            raw["check_id"] = body.check_id
            raw["new_rubric"] = str(authoritative.get("new_rubric", "")).strip()
        else:
            if not held:
                raise HTTPException(
                    status_code=400,
                    detail="No calibration preview or Held-Out labels available to verify rubric.",
                )
            candidate_check = check.model_copy(update={"rubric": edited_rubric})
            held_verdicts: dict[str, bool | None] = {}
            for lb in held:
                tr = state.store.get_trace(lb.trace_id)
                if tr is not None:
                    v = state.evaluate_cached(candidate_check, tr)
                    held_verdicts[lb.trace_id] = v.decision
            after_held_out = _stats_mod().compute_judge_metrics(held, held_verdicts)
            if after_held_out["n_abstained"]:
                raise HTTPException(status_code=400, detail="Judge abstained on Held-Out traces.")
            if after_held_out["n_total"] != len(held):
                raise HTTPException(
                    status_code=400,
                    detail="Missing Held-Out traces. Restore the source data before calibration.",
                )
            labels_mod.record_split_use(
                state.split_state_path,
                check.id,
                tune,
                held,
                tune_only_ids=labels_mod.check_example_trace_ids(check),
            )
            diff = "\n".join(difflib.unified_diff(
                check.rubric.splitlines(), edited_rubric.splitlines(),
                fromfile="old rubric", tofile="new rubric", lineterm="",
            ))
            examples_hash = optimizer.check_examples_hash(check)
            held_ids = [lb.trace_id for lb in held if lb.trace_id in held_verdicts]
            if authoritative is not None:
                raw = dict(authoritative)
                raw["check_id"] = body.check_id
                raw["new_rubric"] = edited_rubric
                raw["tune_n"] = len(tune)
                raw["held_out_n"] = after_held_out["n_total"]
                raw["after_held_out"] = after_held_out
                before_score = _balanced_accuracy(raw.get("before_held_out") or {})
                after_score = _balanced_accuracy(after_held_out)
                raw["improved_on_held_out"] = (
                    not raw.get("before_held_out", {}).get("n_abstained")
                    and before_score is not None and after_score is not None and after_score > before_score
                )
                raw["unified_diff"] = diff
                raw["old_rubric_version"] = check.calibration.rubric_version
                raw["examples_hash"] = examples_hash
                raw["held_out_trace_ids"] = held_ids
            else:
                raw = {
                    "check_id": body.check_id,
                    "old_rubric": check.rubric,
                    "new_rubric": edited_rubric,
                    "rationale": "Direct rubric edit verified on Held-Out split.",
                    "tune_n": len(tune),
                    "held_out_n": after_held_out["n_total"],
                    "before_held_out": {},
                    "after_held_out": after_held_out,
                    "tune_disagreements_used": 0,
                    "improved_on_held_out": False,
                    "unified_diff": diff,
                    "old_rubric_version": check.calibration.rubric_version,
                    "examples_hash": examples_hash,
                    "held_out_trace_ids": held_ids,
                }

            raw["judge_fingerprint"] = check.judge_fingerprint()
            raw["judge_backend"] = judge_backend_id(state.llm)

        try:
            preview = optimizer.CalibrationPreview.model_validate(raw)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=f"Invalid calibration preview: {exc}") from exc
        try:
            updated = optimizer.apply_calibration(state.checks_path, body.check_id, preview)
        except (ValueError, KeyError) as exc:
            raise HTTPException(
                status_code=409,
                detail=f"{exc}. Re-run calibration to get a fresh preview.",
            ) from exc
        state.forget_preview(body.check_id)
        return {
            "check": _check_payload(updated) if isinstance(updated, CheckSpec) else _jsonable(updated),
            "checks_path": str(state.checks_path),
        }

    @app.exception_handler(Exception)
    async def _unhandled(_request: Any, exc: Exception) -> JSONResponse:  # pragma: no cover
        return JSONResponse(status_code=500, content={"detail": f"{type(exc).__name__}: {exc}"})

    return app


def run_calibration_server(
    root: Path,
    host: str = "127.0.0.1",
    port: int = 7777,
    demo: bool = False,
) -> None:
    import uvicorn

    app = create_calibration_app(root, demo=demo)
    uvicorn.run(app, host=host, port=port, log_level="warning")
