"""End-to-end tests covering full CLI demo, Calibration API server, and real HF traces."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from autoeval.calibration.server import create_calibration_app
from autoeval.cli import demo
from autoeval.evaluators.judge import evaluate_llm_judge
from autoeval.generator.checks import load_checks
from autoeval.importers.jsonl import import_jsonl
from autoeval.llm import DemoLLMClient
from autoeval.redaction import RegexRedactor
from autoeval.scanner.discovery import run_scan
from autoeval.store import AutoEvalStore


def test_full_offline_demo_pipeline_and_calibration_server(tmp_path: Path) -> None:
    # 1) Run the full zero-key CLI demo end-to-end
    demo(count=60, root=tmp_path)

    assert (tmp_path / "checks.yaml").exists()
    assert (tmp_path / "regression_set.json").exists()
    assert (tmp_path / "evals.md").exists()
    assert (tmp_path / ".autoeval" / "reports" / "scan_latest.html").exists()

    store = AutoEvalStore(root=tmp_path)
    assert store.count_traces() == 60
    scan = store.get_latest_scan()
    assert scan is not None
    assert len(scan.failure_modes) >= 5

    # The offline judge must actually answer the generated checklist. A
    # holistic guess without item evidence would leave calibration empty.
    for check in load_checks(tmp_path / "checks.yaml").checks:
        if check.type != "llm_judge":
            continue
        assert check.items and check.examples
        for example in check.examples:
            trace = store.get_trace(example["trace_id"])
            verdict = evaluate_llm_judge(check, trace, DemoLLMClient())
            assert verdict.decision is (example["label"] == "pass")
            assert len(verdict.item_verdicts) == len(check.items)
            if example["label"] == "fail":
                assert any(v["quote_verified"] for v in verdict.item_verdicts)

    # 2) Exercise Blind Calibration FastAPI server
    app = create_calibration_app(tmp_path, demo=True)
    client = TestClient(app)

    assert client.get("/").status_code == 200
    checks_resp = client.get("/api/checks").json()
    judge_checks = checks_resp["checks"]
    assert len(judge_checks) >= 1
    check_id = judge_checks[0]["id"]

    # Blind queue invariant: AI judge verdict/score/reason MUST NOT appear
    q_resp = client.get("/api/queue", params={"check_id": check_id, "limit": 25}).json()
    items = q_resp["items"]
    assert len(items) >= 20
    forbidden = {"passed", "verdict", "judge_verdict", "score", "reason", "ai_verdict"}
    for item in items:
        assert not (forbidden & set(item.keys()))

    # Submit 24 blind labels (mix of pass and fail) -> persisted to labels.jsonl
    for idx, item in enumerate(items[:24]):
        verdict = "fail" if idx % 3 == 0 else "pass"
        r = client.post(
            "/api/labels",
            json={
                "trace_id": item["trace_id"],
                "check_id": check_id,
                "verdict": verdict,
                "note": "rain is not an exception" if verdict == "fail" else "",
            },
        )
        assert r.status_code == 200

    assert (tmp_path / "labels.jsonl").exists()

    # Stats must strictly split Tune vs Held-Out
    stats = client.get("/api/stats", params={"check_id": check_id}).json()
    assert stats["tune"]["n_total"] > 0
    assert stats["held_out"]["n_total"] > 0
    assert stats["held_out"]["n_abstained"] == 0
    assert stats["prod_estimate"] is not None

    # Preview calibration (Tune-only rewrite, Held-Out validation)
    preview_r = client.post("/api/calibrate/preview", json={"check_id": check_id})
    assert preview_r.status_code == 200
    preview = preview_r.json()
    assert preview["new_rubric"]

    # Apply manually edited rubric -> must re-evaluate Held-Out and persist v2
    edited_rubric = preview["new_rubric"] + "\n5. Always cite the order ID."
    apply_r = client.post(
        "/api/calibrate/apply",
        json={"check_id": check_id, "new_rubric": edited_rubric, "preview": preview},
    )
    assert apply_r.status_code == 200
    applied = apply_r.json()["check"]
    assert applied["rubric"].strip() == edited_rubric.strip()
    assert applied["calibration"]["rubric_version"] == 2


def test_real_online_hermes_traces_import_and_scan(tmp_path: Path) -> None:
    hermes_path = Path(__file__).resolve().parents[1] / "examples" / "hermes_real_traces.jsonl"
    if not hermes_path.exists():
        return

    store = AutoEvalStore(root=tmp_path)
    report = import_jsonl(hermes_path, store, redactor=RegexRedactor(), source_label="jsonl")
    assert report.imported_count == 50
    assert report.replay_capable_count == 50
    assert report.pii_fields_redacted > 0

    traces = store.list_traces()
    # Verify Hermes XML <tool_call> and <tool_response> parsed into real named tool events
    named_tools = {ev.name for t in traces for ev in t.tool_events if ev.name != "unknown_tool"}
    assert len(named_tools) >= 10

    scan = run_scan(store, llm_client=DemoLLMClient(), root=tmp_path)
    assert scan.traces_scanned == 50
    assert scan.report_path is not None
    assert Path(scan.report_path).exists()
