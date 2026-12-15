"""Evaluation runner strictly separating Prod Random Sample and Regression Set."""

from __future__ import annotations

import random
from typing import Any
from uuid import uuid4

from autoeval.calibration.stats import estimate_pass_rate
from autoeval.evaluators.judge import evaluate_llm_judge
from autoeval.evaluators.primitives import evaluate_primitive
from autoeval.llm import LLMClient, judge_backend_id
from autoeval.models import (
    CanonicalTrace,
    ChecksFile,
    CheckSpec,
    CheckVerdict,
    EvalRunSummary,
    PassRateEstimate,
    RegressionSet,
)
from autoeval.store import AutoEvalStore


def evaluate_trace(
    trace: CanonicalTrace,
    checks: list[CheckSpec],
    llm_client: LLMClient,
) -> list[CheckVerdict]:
    """Execute all checks against a single trace."""
    verdicts: list[CheckVerdict] = []
    for check in checks:
        if check.type == "llm_judge":
            verdicts.append(evaluate_llm_judge(check, trace, llm_client))
        else:
            verdicts.append(evaluate_primitive(check, trace))
    return verdicts


def _counts_as_pass(verdict: CheckVerdict) -> bool:
    """An abstained verdict is never evidence of a pass."""
    return bool(verdict.passed) and not verdict.abstained


def _can_correct(check: CheckSpec, backend: str | None) -> bool:
    cal = check.calibration
    return (
        check.type == "llm_judge" and check.calibration_is_current(backend)
        and cal.held_out_tpr is not None and 0 <= cal.held_out_tpr <= 1
        and cal.held_out_tnr is not None and 0 <= cal.held_out_tnr <= 1
        and min(cal.held_out_n_fail, cal.held_out_n_pass) > 0
        and cal.held_out_n == cal.held_out_n_fail + cal.held_out_n_pass
    )


def compute_per_check_calibrated_rates(
    all_verdicts: list[CheckVerdict],
    checks: list[CheckSpec],
    backend: str | None = None,
) -> dict[str, PassRateEstimate]:
    """Compute per-check pass rate estimates, applying Rogan-Gladen for calibrated judges."""
    rates: dict[str, PassRateEstimate] = {}
    for check in checks:
        verdicts = [v for v in all_verdicts if v.check_id == check.id]
        n = len(verdicts)
        raw_passes = sum(1 for v in verdicts if _counts_as_pass(v))
        cal = check.calibration
        if any(v.abstained for v in verdicts):
            rates[check.id] = _uncorrected_abstentions(raw_passes, n)
        elif _can_correct(check, backend):
            rates[check.id] = estimate_pass_rate(
                raw_passes,
                n,
                tpr=cal.held_out_tpr,
                tnr=cal.held_out_tnr,
                cal_n_fail=cal.held_out_n_fail,
                cal_n_pass=cal.held_out_n_pass,
            )
        else:
            est = estimate_pass_rate(raw_passes, n)
            if check.type != "llm_judge":
                est.warning = None
            rates[check.id] = est
    return rates


def _uncorrected_abstentions(passes: int, n: int) -> PassRateEstimate:
    est = estimate_pass_rate(passes, n)
    est.warning = "Abstentions present. Showing confirmed passes over all traces without bias correction."
    return est


def _compute_prod_pass_rate(
    raw_pass_count: int,
    n_evaluated: int,
    checks: list[CheckSpec],
    all_verdicts: list[CheckVerdict] | None = None,
    backend: str | None = None,
) -> PassRateEstimate:
    if n_evaluated == 0:
        return PassRateEstimate(
            raw_pass_rate=0.0,
            corrected_pass_rate=0.0,
            ci_low=0.0,
            ci_high=0.0,
            n_evaluated=0,
            is_bias_corrected=False,
            warning="No production traces evaluated.",
        )

    if any(v.abstained for v in all_verdicts or []):
        return _uncorrected_abstentions(raw_pass_count, n_evaluated)
    judge_checks = [c for c in checks if c.type == "llm_judge"]
    calibrated_judges = [c for c in judge_checks if _can_correct(c, backend)]

    # Rogan-Gladen correction applies directly to a single calibrated LLM judge.
    if len(checks) == 1 and len(calibrated_judges) == 1:
        cal = calibrated_judges[0].calibration
        return estimate_pass_rate(
            raw_pass_count,
            n_evaluated,
            tpr=cal.held_out_tpr,
            tnr=cal.held_out_tnr,
            cal_n_fail=cal.held_out_n_fail,
            cal_n_pass=cal.held_out_n_pass,
        )

    # For pure deterministic suites or multi-check composites, report honest Wilson 95% CI.
    est = estimate_pass_rate(raw_pass_count, n_evaluated)
    if not judge_checks:
        est.warning = None
    elif calibrated_judges:
        cal_parts: list[str] = []
        if all_verdicts is not None:
            per_check = compute_per_check_calibrated_rates(all_verdicts, checks, backend)
            cal_parts = [
                f"{cid}={r.corrected_pass_rate * 100:.1f}% [{r.ci_low * 100:.1f}%, {r.ci_high * 100:.1f}%]"
                for cid, r in per_check.items()
                if r.is_bias_corrected
            ]
        if cal_parts:
            uncal_note = (
                " (uncalibrated judges remain)"
                if len(calibrated_judges) < len(judge_checks)
                else ""
            )
            est.warning = (
                "Composite multi-check pass rate shown with Wilson 95% CI; "
                f"per-check Rogan-Gladen: {', '.join(cal_parts)}{uncal_note}."
            )
        elif len(calibrated_judges) == len(judge_checks):
            est.warning = "Composite multi-check pass rate shown with Wilson 95% CI (calibrate individual judges for per-check Rogan-Gladen)."
        else:
            est.warning = (
                "Composite multi-check pass rate shown with Wilson 95% CI "
                f"({len(calibrated_judges)}/{len(judge_checks)} judges calibrated; "
                "calibrate remaining judges for per-check Rogan-Gladen)."
            )
    return est


def validate_suite(checks: ChecksFile, regression: RegressionSet | None,
                   traces: dict[str, CanonicalTrace], *, require_cases: bool = False) -> None:
    """Check the entire denominator before calling a judge or writing back any scores."""
    ids = {c.id for c in checks.checks}
    if not ids or len(ids) != len(checks.checks) or any(not key.strip() for key in ids):
        raise ValueError("Provide at least one check and unique nonempty check IDs.")
    cases = regression.cases if regression else []
    if require_cases and not cases:
        raise ValueError("A regression gate requires at least one regression case.")
    for field in ("case_id", "trace_id"):
        keys = {getattr(case, field) for case in cases}
        if len(keys) != len(cases) or any(not key.strip() for key in keys):
            raise ValueError(f"Duplicate or empty {field} in regression set.")
    missing = {case.trace_id for case in cases} - traces.keys()
    if missing:
        raise ValueError(f"Missing {len(missing)}/{len(cases)} regression traces. Import the original data.")
    for case in cases:
        if set(case.applicable_check_ids) - ids:
            raise ValueError(f"Unknown check reference in case {case.case_id}. Regenerate the suite.")
        if len(set(case.applicable_check_ids)) != len(case.applicable_check_ids):
            raise ValueError(f"Duplicate check reference in case {case.case_id}. Regenerate the suite.")


def run_evals(
    store: AutoEvalStore,
    checks_file: ChecksFile,
    regression_set: RegressionSet | None,
    llm_client: LLMClient,
    *,
    prod_sample_size: int = 50,
    seed: int = 42,
    write_back_fn: Any | None = None,
    regression_gate: bool = False,
) -> EvalRunSummary:
    """Evaluate checks on strictly separated Pool 1 (Prod Sample) and Pool 2 (Regression Set)."""
    all_traces = store.list_traces()
    traces_by_id: dict[str, CanonicalTrace] = {t.trace_id: t for t in all_traces}
    checks = checks_file.checks
    validate_suite(checks_file, regression_set, traces_by_id, require_cases=regression_gate)
    if regression_gate and regression_set is not None:
        from autoeval.validation import validate_checks

        used = {
            cid for case in regression_set.cases
            for cid in (case.applicable_check_ids or [c.id for c in checks])
        }
        judges = [c for c in checks if c.type == "llm_judge" and c.id in used]
        if judges:
            evidence = validate_checks(ChecksFile(checks=judges), all_traces, llm_client)
            for result in evidence:
                if result["status"] != "validated":
                    raise ValueError(f"Unverified judge {result['check_id']}. {result['reason']}")
    if not (regression_set and regression_set.cases) and (not all_traces or prod_sample_size <= 0):
        raise ValueError("No traces to evaluate. Import traces or select a nonempty sample.")

    # Pool 1: Production Random Sample
    rng = random.Random(seed)
    sorted_traces = sorted(all_traces, key=lambda t: t.trace_id)
    if prod_sample_size > 0 and sorted_traces:
        k = min(prod_sample_size, len(sorted_traces))
        prod_sample = rng.sample(sorted_traces, k)
    else:
        prod_sample = []

    prod_passed_count = 0
    prod_verdicts: list[CheckVerdict] = []
    all_verdicts: list[CheckVerdict] = []
    # A trace can land in both pools; judge each (trace_id, check_id) once and count its
    # verdicts once so per-check rates and write-back never double-count the overlap.
    checks_by_id = {c.id: c for c in checks}
    verdict_cache: dict[str, dict[str, CheckVerdict]] = {}

    def _verdicts_for(
        trace: CanonicalTrace, check_ids: list[str] | None = None
    ) -> list[CheckVerdict]:
        selected = [checks_by_id[cid] for cid in check_ids] if check_ids else checks
        cached = verdict_cache.setdefault(trace.trace_id, {})
        missing_checks = [c for c in selected if c.id not in cached]
        if missing_checks:
            new_verdicts = evaluate_trace(trace, missing_checks, llm_client)
            for v in new_verdicts:
                cached[v.check_id] = v
            all_verdicts.extend(new_verdicts)
        if any(c.id not in cached for c in selected):
            raise ValueError(f"Incomplete check results for trace {trace.trace_id}.")
        return [cached[c.id] for c in selected]

    for tr in prod_sample:
        tr_verdicts = _verdicts_for(tr)
        prod_verdicts.extend(tr_verdicts)
        if all(_counts_as_pass(v) for v in tr_verdicts):
            prod_passed_count += 1

    prod_pass_rate = _compute_prod_pass_rate(
        prod_passed_count, len(prod_sample), checks, all_verdicts=prod_verdicts,
        backend=judge_backend_id(llm_client),
    )

    # Pool 2: Regression Set (strictly separate from Pool 1!)
    reg_n = 0
    reg_passed = 0
    if regression_set is not None:
        for case in regression_set.cases:
            tr = traces_by_id[case.trace_id]
            reg_n += 1
            applicable = case.applicable_check_ids or None
            tr_verdicts = _verdicts_for(tr, applicable)
            if regression_gate and any(v.abstained for v in tr_verdicts):
                raise ValueError(f"Inconclusive regression case {case.case_id}. Check missing evidence.")
            if all(_counts_as_pass(v) for v in tr_verdicts):
                reg_passed += 1

    reg_pass_rate = round(reg_passed / reg_n, 4) if reg_n > 0 else 0.0

    # Per-check pass rates across evaluated verdicts
    check_totals: dict[str, int] = {c.id: 0 for c in checks}
    check_passes: dict[str, int] = {c.id: 0 for c in checks}
    for v in all_verdicts:
        check_totals[v.check_id] = check_totals.get(v.check_id, 0) + 1
        if _counts_as_pass(v):
            check_passes[v.check_id] = check_passes.get(v.check_id, 0) + 1
    per_check_pass_rates = {
        cid: round(check_passes[cid] / total, 4) if total > 0 else 0.0
        for cid, total in check_totals.items()
    }

    written_back = 0
    if write_back_fn is not None:
        decided = [v for v in all_verdicts if not v.abstained]
        if decided:
            wb_res = write_back_fn(decided, traces_by_id)
            written_back = int(wb_res) if isinstance(wb_res, int) else len(decided)

    summary = EvalRunSummary(
        run_id=f"run_{uuid4().hex[:10]}",
        prod_sample_n=len(prod_sample),
        prod_pass_rate=prod_pass_rate,
        regression_n=reg_n,
        regression_passed=reg_passed,
        regression_pass_rate=reg_pass_rate,
        per_check_pass_rates=per_check_pass_rates,
        verdicts=all_verdicts,
        written_back_count=written_back,
    )
    store.save_eval_run(summary)
    return summary
