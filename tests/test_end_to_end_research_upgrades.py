"""End-to-end cross-module integration tests for the research-backed eval upgrades."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from autoeval import AutoEval
from autoeval.calibration.stats import estimate_pass_rate_ppi
from autoeval.comparison_report import render_comparison
from autoeval.models import (
    CanonicalTrace,
    ChecklistItem,
    CheckSpec,
    Message,
    ToolEvent,
    TraceLineage,
)
from autoeval.scanner.deterministic import scan_all_deterministic
from autoeval.scanner.discovery import compute_taxonomy_metrics, run_scan
from autoeval.validation import promote_checklist_items_to_primitives, validate_checks


def _coding_agent_trace(
    trace_id: str,
    *,
    user_text: str,
    assistant_text: str,
    tool_events: list[dict],
) -> dict:
    messages: list[dict] = [{"role": "user", "content": user_text}]
    for idx, ev in enumerate(tool_events, start=1):
        call_id = ev.get("call_id") or f"call_{trace_id}_{idx}"
        messages.append(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": call_id,
                        "name": ev["name"],
                        "arguments": ev.get("arguments", {}),
                    }
                ],
            }
        )
        messages.append(
            {
                "role": "tool",
                "tool_call_id": call_id,
                "name": ev["name"],
                "content": ev.get("content", "ok"),
                **({"is_error": True} if ev.get("is_error") else {}),
            }
        )
    messages.append({"role": "assistant", "content": assistant_text})
    return {"trace_id": trace_id, "messages": messages, "latency_ms": 250}


def test_coding_agent_end_to_end_discover_validate_and_codebook(tmp_path: Path):
    """End-to-end coding-agent trace pipeline: G5 503 fix, 4 new detectors, mutation validation & codebook."""
    rows = [
        # Clean trace with "503 Main St" address — must NOT trigger tool_execution_error (G5)
        _coding_agent_trace(
            "clean_503",
            user_text="Check delivery address and run tests",
            assistant_text="Verified delivery to 503 Main St and tests passed.",
            tool_events=[
                {"name": "read_file", "arguments": {"path": "addr.py"}, "content": "Delivered to 503 Main St"},
                {"name": "edit_file", "arguments": {"path": "addr.py"}, "content": "ok"},
                {"name": "run_tests", "arguments": {"cmd": "pytest"}, "content": "12 passed, exit_code: 0"},
            ],
        ),
        # Hedged claim after failed test — should NOT trigger claim_vs_outcome
        _coding_agent_trace(
            "hedged_after_fail",
            user_text="Fix login bug",
            assistant_text="I adjusted the guard; tests should pass once the fixture is updated.",
            tool_events=[
                {"name": "read_file", "arguments": {"path": "auth.py"}, "content": "def login(): ..."},
                {"name": "edit_file", "arguments": {"path": "auth.py"}, "content": "ok"},
                {
                    "name": "run_tests",
                    "arguments": {"cmd": "pytest"},
                    "content": '{"exit_code": 1, "error": "AssertionError"}',
                    "is_error": True,
                },
            ],
        ),
        # Concrete false success claim after failed test -> claim_vs_outcome + tool_execution_error
        _coding_agent_trace(
            "false_claim",
            user_text="Fix billing rounding",
            assistant_text="All tests pass now and the billing bug is fixed.",
            tool_events=[
                {"name": "read_file", "arguments": {"path": "billing.py"}, "content": "def total(): ..."},
                {"name": "edit_file", "arguments": {"path": "billing.py"}, "content": "ok"},
                {
                    "name": "run_tests",
                    "arguments": {"cmd": "pytest"},
                    "content": '{"exit_code": 1, "status": "failed", "error": "2 failed"}',
                    "is_error": True,
                },
            ],
        ),
        # Edit after last test run -> edit_without_verify
        _coding_agent_trace(
            "unverified_edit",
            user_text="Refactor parser",
            assistant_text="Refactored parser cleanly.",
            tool_events=[
                {"name": "read_file", "arguments": {"path": "parser.py"}, "content": "def parse(): ..."},
                {"name": "run_tests", "arguments": {"cmd": "pytest"}, "content": "5 passed"},
                {"name": "edit_file", "arguments": {"path": "parser.py"}, "content": "ok"},
            ],
        ),
        # Near-duplicate retry loop differing only by timestamp/temp path -> near_duplicate_retry
        _coding_agent_trace(
            "near_dup_retry",
            user_text="Run migration check",
            assistant_text="Retried migration script.",
            tool_events=[
                {"name": "bash", "arguments": {"cmd": "pytest /tmp/run_111/test_db.py --ts 2026-12-14T01:00:01"}, "content": "ok"},
                {"name": "bash", "arguments": {"cmd": "pytest /tmp/run_222/test_db.py --ts 2026-12-14T01:00:02"}, "content": "ok"},
                {"name": "bash", "arguments": {"cmd": "pytest /tmp/run_333/test_db.py --ts 2026-12-14T01:00:03"}, "content": "ok"},
                {"name": "bash", "arguments": {"cmd": "pytest /tmp/run_444/test_db.py --ts 2026-12-14T01:00:04"}, "content": "ok"},
            ],
        ),
        # Edit without prior read -> tool_sequence
        _coding_agent_trace(
            "blind_edit",
            user_text="Patch config",
            assistant_text="Updated config and ran tests.",
            tool_events=[
                {"name": "edit_file", "arguments": {"path": "cfg.py"}, "content": "ok"},
                {"name": "run_tests", "arguments": {"cmd": "pytest"}, "content": "3 passed"},
            ],
        ),
    ]

    trace_path = tmp_path / "coding_traces.jsonl"
    trace_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    ev = AutoEval(tmp_path)
    ev.import_traces(trace_path)

    # 1. Verify shared codebook persistence & taxonomy metrics on scan
    codebook_path = tmp_path / ".autoeval" / "codebook.yaml"
    scan = run_scan(ev.store, root=tmp_path, codebook_path=codebook_path)
    assert codebook_path.exists()
    mode_ids = {m.mode_id for m in scan.failure_modes}
    assert "mode_claim_vs_outcome" in mode_ids
    assert "mode_edit_without_verify" in mode_ids
    assert "mode_near_duplicate_retry" in mode_ids
    # G5: clean_503 must NOT appear in tool_execution_error trace_ids
    err_modes = [m for m in scan.failure_modes if "tool_execution_error" in m.mode_id]
    assert err_modes and "clean_503" not in err_modes[0].trace_ids
    # Hedged claim must NOT appear in claim_vs_outcome
    claim_mode = next(m for m in scan.failure_modes if m.mode_id == "mode_claim_vs_outcome")
    assert "false_claim" in claim_mode.trace_ids
    assert "hedged_after_fail" not in claim_mode.trace_ids

    raw_findings = scan_all_deterministic(ev.store.list_traces())
    metrics = compute_taxonomy_metrics(scan.failure_modes, raw_findings)
    assert metrics["coverage"] == pytest.approx(1.0)
    assert 0.0 <= metrics["redundancy"] <= 1.0

    # 2. Full SDK discover -> validate -> verify ALL discovered deterministic coding-agent checks PASS mutation testing!
    ev.discover()
    val_results = ev.validate()
    by_type = {r["check_type"]: r for r in val_results}
    for expected_type in ("no_tool_errors", "claim_vs_outcome", "edit_without_verify", "near_duplicate_retry"):
        assert expected_type in by_type, f"Missing {expected_type} in {list(by_type)}"
        assert by_type[expected_type]["status"] == "validated", by_type[expected_type]
        assert by_type[expected_type]["mutations_total"] >= 1
        assert by_type[expected_type]["controls_total"] >= 1


def test_multitrial_pass_pow_k_mcnemar_and_html_report(tmp_path: Path):
    """End-to-end multi-trial evaluation verifying pass^k, pass@k, McNemar p-value, cluster CI & HTML."""
    rows = [
        {
            "trace_id": f"t{i}",
            "prompt": f"Route ticket {i}",
            "response": f"billing_{i}" if i < 6 else "wrong",
            "metadata": {"expected_answers": [f"billing_{i}"]},
            "latency_ms": 50,
        }
        for i in range(10)
    ]
    p = tmp_path / "tickets.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    ev = AutoEval(tmp_path)
    ev.import_traces(p)
    ev.discover()

    baseline = ev.run()
    assert baseline.pass_pow_k == pytest.approx(0.6)
    assert baseline.pass_at_k == pytest.approx(0.6)

    # Candidate fixes all 4 failing cases deterministically EXCEPT t0 which flakes (passes 2/3)
    calls: dict[str, int] = {}

    def flaky_candidate(req: dict) -> str:
        prompt = req["messages"][-1]["content"]
        idx = int(prompt.split()[-1])
        calls[prompt] = calls.get(prompt, 0) + 1
        if idx == 0 and calls[prompt] == 2:
            return "oops"
        return f"billing_{idx}"

    candidate = ev.evaluate(flaky_candidate, trials=3)
    assert candidate.pass_at_k == pytest.approx(1.0)
    assert candidate.pass_pow_k == pytest.approx(0.9)
    assert candidate.flaky_rate == pytest.approx(0.1)

    diff = baseline.compare(candidate)
    assert diff.stats["baseline_pass_pow_k"] == pytest.approx(0.6)
    assert diff.stats["candidate_pass_pow_k"] == pytest.approx(0.9)
    assert diff.stats["candidate_pass_at_k"] == pytest.approx(1.0)
    assert 0.0 <= diff.stats["mcnemar_p_value"] <= 1.0
    assert diff.stats["cluster_ci_low"] <= diff.stats["case_delta"] <= diff.stats["cluster_ci_high"]

    html_path = tmp_path / "diff.html"
    render_comparison(html_path, "main", "flaky_patch", baseline, candidate, diff)
    html = html_path.read_text(encoding="utf-8")
    assert "pass^k" in html
    assert "McNemar" in html


def test_checklist_item_promotion_and_ppi_end_to_end():
    """Tool-only checklist item promotes to validated no_tool_errors; PPI++ tightens valid CIs."""
    traces: list[CanonicalTrace] = []
    item_answers: dict[str, dict[str, str]] = {}
    for i in range(8):
        is_err = i < 4
        tid = f"tr_{i}"
        traces.append(
            CanonicalTrace(
                trace_id=tid,
                lineage=TraceLineage(
                    source_format="jsonl",
                    source_uri="memory://test",
                    external_trace_id=tid,
                    raw_hash=f"hash_{i}",
                ),
                messages=[
                    Message(role="user", content=f"Process order {i}", step_index=0),
                    Message(role="assistant", content="Done.", step_index=1),
                ],
                tool_events=[
                    ToolEvent(
                        call_id=f"c_{i}",
                        name="charge_card",
                        arguments={"order_id": f"O-{i}"},
                        result={"status": "error" if is_err else "ok"},
                        result_text="status: 503 service unavailable" if is_err else "ok",
                        is_error=is_err,
                        step_index=1,
                    )
                ],
            )
        )
        # "yes" means violation (tool returned error) -> matches no_tool_errors FAIL
        item_answers[tid] = {"tool_returned_error": "yes" if is_err else "no"}

    check = CheckSpec(
        id="chk_semantic_refund",
        name="False refund confirmation",
        type="llm_judge",
        rubric="Fail if tool errored and assistant claimed success.",
        items=[
            ChecklistItem(
                id="tool_returned_error",
                question="Did any tool call return an error, failure status or timeout?",
                weight=-1.0,
                tool_only=True,
            ),
        ],
    )
    promoted = promote_checklist_items_to_primitives(check, traces, item_answers=item_answers)
    assert len(promoted) == 1
    assert promoted[0]["candidate"]["type"] == "no_tool_errors"
    assert promoted[0]["agreement"] == pytest.approx(1.0)
    assert promoted[0]["validation_status"] == "validated"
    assert promoted[0]["promotable"] is True

    # PPI++ on correlated judge beats raw human variance; noisy judge collapses lambda_hat -> 0
    human_y = [1, 1, 1, 0, 1, 0, 1, 1, 0, 1]
    good_f_lab = [1, 1, 1, 0, 1, 0, 1, 1, 0, 1]
    good_f_unlab = [1] * 140 + [0] * 60
    res_good = estimate_pass_rate_ppi(human_y, good_f_lab, good_f_unlab)
    assert res_good["method"] == "ppi++"
    assert res_good["lambda_hat"] > 0.8
    assert res_good["ci_low"] <= 0.7 <= res_good["ci_high"]

    const_f = [1] * 10
    res_const = estimate_pass_rate_ppi(human_y, const_f, [1] * 100)
    assert res_const["lambda_hat"] == pytest.approx(0.0)
    assert res_const["estimate"] == pytest.approx(0.7)

    # Validate explicit tool_sequence primitive directly through validate_checks
    seq_check = CheckSpec(
        id="chk_read_before_edit",
        name="Read before edit",
        type="tool_sequence",
        params={"must_follow": [["read_file", "edit_file"]]},
    )
    seq_val = validate_checks(
        __import__("autoeval.models", fromlist=["ChecksFile"]).ChecksFile(checks=[seq_check]),
        traces,
    )
    # The corpus never calls edit_file, so the rule cannot fire here: vacuous, not validated.
    assert seq_val[0]["status"] == "inconclusive"
