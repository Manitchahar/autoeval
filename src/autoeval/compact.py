"""Small, bounded summaries for agents. Detailed results stay in the workspace."""

from autoeval.models import EvalRunSummary, ReplaySummary, ScanSummary


def scan_summary(scan: ScanSummary) -> dict:
    return {
        **scan.model_dump(mode="json", exclude={"failure_modes", "inspected_trace_ids"}),
        "inspected_traces": len(scan.inspected_trace_ids),
        "mode_count": len(scan.failure_modes),
        "modes": [
            {
                "id": m.mode_id,
                "name": m.name[:120],
                "count": len(m.trace_ids),
                "severity": m.severity,
            }
            for m in scan.failure_modes[:10]
        ],
    }


def run_summary(run: EvalRunSummary) -> dict:
    failures = [v for v in run.verdicts if not v.passed or v.abstained]
    return {
        **run.model_dump(mode="json", exclude={"verdicts", "per_check_pass_rates"}),
        "failed_checks": len(failures),
        "verdict_count": len(run.verdicts),
        "failures": [
            {"trace_id": v.trace_id, "check_id": v.check_id, "step": v.step_index}
            for v in failures[:5]
        ],
    }


def replay_summary(run: ReplaySummary) -> dict:
    changed = [d for d in run.case_diffs if d.status in ("broke", "flaky", "fixed")]
    changed.sort(key=lambda d: d.status == "fixed")
    return {
        **run.model_dump(mode="json", exclude={"case_diffs"}),
        "changes": [
            {"case_id": d.case_id, "trace_id": d.trace_id, "step": d.step_index, "status": d.status}
            for d in changed[:10]
        ],
    }
