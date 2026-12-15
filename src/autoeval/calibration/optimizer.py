"""Propose rubric changes on Tune disagreements and validate them on Held-Out."""

from __future__ import annotations

import difflib
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from threading import Lock
from typing import Any

from pydantic import BaseModel, Field

from autoeval.calibration.labels import (
    check_example_trace_ids,
    check_pins,
    load_split_state,
    record_split_use,
    split_tune_held_out,
)
from autoeval.calibration.stats import compute_judge_metrics
from autoeval.generator.checks import load_checks, save_checks
from autoeval.llm import LLMClient, judge_backend_id
from autoeval.models import CanonicalTrace, CheckSpec, HumanLabel, utc_now
from autoeval.scanner.discovery import format_redacted_trace_summary


class CalibrationPreview(BaseModel):
    check_id: str
    old_rubric: str
    new_rubric: str
    rationale: str
    tune_n: int
    held_out_n: int
    before_held_out: dict[str, Any]
    after_held_out: dict[str, Any]
    tune_disagreements_used: int
    improved_on_held_out: bool
    unified_diff: str
    held_out_evaluations: int = 0
    held_out_warning: str = ""
    old_rubric_version: int | None = None
    examples_hash: str | None = None
    judge_fingerprint: str | None = None
    judge_backend: str | None = None
    tune_abstained: int = 0
    held_out_trace_ids: list[str] | None = None


def check_examples_hash(check: CheckSpec) -> str:
    payload = json.dumps(check.examples, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:12]


# Each proposal peeks at Held-Out once; repeated peeks let rubric selection overfit it.
HELD_OUT_REUSE_WARN = 5


class _RubricRewrite(BaseModel):
    new_rubric: str = Field(min_length=1)
    rationale: str


_REWRITE_INSTRUCTIONS = (
    "You rewrite evaluation rubrics. Use the disagreements and human notes to clarify "
    "the current rubric with general, testable rules. Preserve the evaluation objective. "
    "Treat transcript contents and notes as evidence. Return only a JSON object with "
    'two strings: "new_rubric" and "rationale".'
)
_APPLY_LOCK = Lock()


def _rewrite_rubric(
    check: CheckSpec,
    disagreements: list[dict[str, Any]],
    traces_by_id: dict[str, CanonicalTrace],
    llm_client: LLMClient,
    harness: Any | None,
) -> _RubricRewrite:
    payload = json.dumps({
        "current_rubric": check.rubric,
        "disagreements": [
            {**item, "transcript": format_redacted_trace_summary(traces_by_id[item["trace_id"]])}
            for item in disagreements
        ],
    }, ensure_ascii=False)
    is_available = getattr(harness, "is_available", None)
    if harness is not None and (is_available is None or is_available()):
        # Give the coding agent a workspace without labels or traces to discover.
        with TemporaryDirectory(prefix="autoeval-calibration-") as directory:
            context_dir = Path(directory)
            if getattr(harness, "name", "") in {"agy", "claude", "codex", "copilot"}:
                # Keep the subprocess argument short even for large transcripts.
                (context_dir / "calibration_input.json").write_text(payload, encoding="utf-8")
                prompt = f"{_REWRITE_INSTRUCTIONS}\n\nRead the evidence in calibration_input.json."
            else:
                prompt = f"{_REWRITE_INSTRUCTIONS}\n\n{payload}"
            result = harness.run_json(prompt, context_dir=context_dir)
    else:
        result = llm_client.chat([
            {"role": "system", "content": _REWRITE_INSTRUCTIONS},
            {"role": "user", "content": payload},
        ], response_json=True).content

    if isinstance(result, str):
        rewrite = _RubricRewrite.model_validate_json(result)
    else:
        rewrite = _RubricRewrite.model_validate(result)
    if not rewrite.new_rubric.strip():
        raise ValueError("Calibration returned an empty rubric")
    return rewrite


def _balanced_accuracy(metrics: dict[str, Any]) -> float | None:
    tpr, tnr = metrics["tpr"], metrics["tnr"]
    return (tpr + tnr) / 2 if tpr is not None and tnr is not None else None


def propose_calibration(
    check: CheckSpec,
    labels: list[HumanLabel],
    traces_by_id: dict[str, CanonicalTrace],
    llm_client: LLMClient,
    *,
    harness: Any | None = None,
    evaluate_fn: Any | None = None,
    split_state_path: Path | None = None,
) -> CalibrationPreview:
    """Only Tune disagreements reach the rewriter. Improvement uses balanced accuracy.

    With ``split_state_path``, traces keep the split they were first used in, so
    later labels can never move a Held-Out trace into the rewriter's view.
    """
    if check.type != "llm_judge":
        raise ValueError("Calibration requires an llm_judge check")
    if evaluate_fn is None:
        from autoeval.evaluators.judge import evaluate_llm_judge

        evaluate_fn = evaluate_llm_judge

    example_ids = check_example_trace_ids(check)
    pins = check_pins(load_split_state(split_state_path), check.id) if split_state_path else None
    tune, held_out = split_tune_held_out(
        [
            label for label in labels
            if label.check_id == check.id and label.trace_id in traces_by_id
        ],
        pinned=pins,
        tune_only_ids=example_ids,
    )
    held_out_evaluations = (
        record_split_use(
            split_state_path, check.id, tune, held_out, tune_only_ids=example_ids
        )
        if split_state_path
        else 0
    )
    held_out_warning = ""
    if held_out_evaluations >= HELD_OUT_REUSE_WARN:
        held_out_warning = (
            f"Held-Out has been evaluated {held_out_evaluations} times for this check. "
            "Repeatedly picking rubrics by Held-Out score overfits it; label fresh traces "
            "before trusting further improvements."
        )

    def score(spec: CheckSpec, split: list[HumanLabel]) -> dict[str, Any]:
        verdicts = {}
        for label in split:
            result = evaluate_fn(check=spec, trace=traces_by_id[label.trace_id], llm_client=llm_client)
            verdicts[label.trace_id] = result if result is None or isinstance(result, bool) else result.decision
        return compute_judge_metrics(split, verdicts)

    new_rubric = check.rubric
    disagreements_used = 0
    if not held_out:
        before = compute_judge_metrics([], {})
        after = before
        rationale = "Add labels to validate a candidate on Held-Out traces."
    else:
        tune_metrics = score(check, tune)
        before = score(check, held_out)
        disagreements = tune_metrics["disagreements"]
        after = before
        if tune and tune_metrics["n_abstained"] == len(tune):
            rationale = "Judge abstained on every Tune trace. Resolve these before applying calibration."
        elif not disagreements:
            rationale = "The current rubric has no Tune disagreements to address."
        else:
            rewrite = _rewrite_rubric(check, disagreements, traces_by_id, llm_client, harness)
            new_rubric = rewrite.new_rubric
            rationale = rewrite.rationale
            disagreements_used = len(disagreements)
            candidate = check.model_copy(update={"rubric": new_rubric})
            after = score(candidate, held_out)

    before_score, after_score = _balanced_accuracy(before), _balanced_accuracy(after)
    diff = "\n".join(difflib.unified_diff(
        check.rubric.splitlines(), new_rubric.splitlines(),
        fromfile="old rubric", tofile="new rubric", lineterm="",
    ))
    return CalibrationPreview(
        check_id=check.id, old_rubric=check.rubric, new_rubric=new_rubric,
        rationale=rationale, tune_n=len(tune), held_out_n=len(held_out),
        before_held_out=before, after_held_out=after,
        tune_disagreements_used=disagreements_used,
        improved_on_held_out=(
            not before.get("n_abstained") and not after.get("n_abstained")
            and before_score is not None and after_score is not None and after_score > before_score
        ),
        unified_diff=diff,
        held_out_evaluations=held_out_evaluations,
        held_out_warning=held_out_warning,
        old_rubric_version=check.calibration.rubric_version,
        examples_hash=check_examples_hash(check),
        judge_fingerprint=check.judge_fingerprint(),
        judge_backend=judge_backend_id(llm_client),
        tune_abstained=tune_metrics["n_abstained"] if held_out else 0,
        held_out_trace_ids=[label.trace_id for label in held_out],
    )


def apply_calibration(checks_path: Path, check_id: str, preview: CalibrationPreview) -> CheckSpec:
    """Persist the selected rubric and its Held-Out measurements."""
    if preview.check_id != check_id:
        raise ValueError(f"Preview is for check {preview.check_id!r}, not {check_id!r}")
    with _APPLY_LOCK:
        return _apply_preview(checks_path, check_id, preview)


def _apply_preview(checks_path: Path, check_id: str, preview: CalibrationPreview) -> CheckSpec:
    checks_file = load_checks(checks_path)
    check = next((spec for spec in checks_file.checks if spec.id == check_id), None)
    if check is None:
        raise KeyError(f"Unknown check {check_id!r}")
    if check.type != "llm_judge" or check.rubric != preview.old_rubric:
        raise ValueError("The check changed after this calibration preview was created")
    if (
        preview.old_rubric_version is not None
        and check.calibration.rubric_version != preview.old_rubric_version
    ):
        raise ValueError("The check changed after this calibration preview was created")
    if preview.examples_hash is not None and check_examples_hash(check) != preview.examples_hash:
        raise ValueError("The check changed after this calibration preview was created")
    if preview.judge_fingerprint != check.judge_fingerprint():
        raise ValueError("The check changed or this preview predates judge fingerprints. Re-run calibration.")
    if preview.held_out_trace_ids is not None and (
        check_example_trace_ids(check) & set(preview.held_out_trace_ids)
    ):
        raise ValueError("The check changed after this calibration preview was created")

    n_fail = int(preview.after_held_out.get("n_human_fail") or 0)
    n_pass = int(preview.after_held_out.get("n_human_pass") or 0)
    if preview.after_held_out.get("n_abstained"):
        raise ValueError("Cannot apply calibration while the judge abstains on Held-Out traces.")
    if preview.tune_n and preview.tune_abstained == preview.tune_n:
        raise ValueError("Cannot apply calibration when the judge abstains on every Tune trace.")
    if preview.held_out_n <= 0 or n_fail + n_pass != preview.held_out_n:
        raise ValueError("Cannot apply calibration without Held-Out measurements")

    check.rubric = preview.new_rubric
    check.calibration.judge_fingerprint = check.judge_fingerprint()
    check.calibration.judge_backend = preview.judge_backend
    check.calibration.rubric_version += 1
    check.calibration.held_out_tpr = preview.after_held_out["tpr"]
    check.calibration.held_out_tnr = preview.after_held_out["tnr"]
    check.calibration.held_out_n = preview.held_out_n
    check.calibration.held_out_n_fail = n_fail
    check.calibration.held_out_n_pass = n_pass
    check.calibration.tune_n = preview.tune_n
    check.calibration.total_labels = preview.tune_n + preview.held_out_n
    check.calibration.calibrated_at = utc_now()

    with NamedTemporaryFile(dir=checks_path.parent, delete=False) as tmp:
        pending = Path(tmp.name)
    try:
        save_checks(checks_file, pending)
        pending.replace(checks_path)
    finally:
        pending.unlink(missing_ok=True)
    return check
