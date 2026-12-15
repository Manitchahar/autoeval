"""Isolation and freshness tests for calibration splits, queues, previews, and apply."""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from autoeval.calibration.labels import (
    append_label,
    check_example_trace_ids,
    check_pins,
    load_labels,
    load_split_state,
    record_split_use,
    split_tune_held_out,
)
from autoeval.calibration.optimizer import apply_calibration, propose_calibration
from autoeval.calibration.server import create_calibration_app
from autoeval.generator.checks import load_checks, save_checks
from autoeval.llm import LLMResponse
from autoeval.models import (
    CanonicalTrace,
    ChecklistItem,
    ChecksFile,
    CheckSpec,
    HumanLabel,
    Message,
    TraceLineage,
)
from autoeval.redaction import redact_trace
from autoeval.validation import validate_checks


def _trace(trace_id: str, text: str = "") -> CanonicalTrace:
    return redact_trace(
        CanonicalTrace(
            trace_id=trace_id,
            lineage=TraceLineage(external_trace_id=trace_id),
            messages=[
                Message(role="user", step_index=0, content=f"USER({trace_id}) {text}".strip()),
                Message(role="assistant", step_index=1, content=f"ASSISTANT({trace_id})"),
            ],
        )
    )


def _label(
    trace_id: str,
    verdict: str,
    offset: int = 0,
    check_id: str = "chk_judge",
) -> HumanLabel:
    return HumanLabel(
        label_id=f"{trace_id}-{check_id}-{offset}",
        trace_id=trace_id,
        check_id=check_id,
        verdict=verdict,
        note=f"NOTE({trace_id})",
        created_at=datetime(2026, 1, 1, tzinfo=UTC) + timedelta(seconds=offset),
    )


def _judge_check(
    check_id: str = "chk_judge",
    rubric: str = "Initial rubric",
    examples: list[dict[str, Any]] | None = None,
) -> CheckSpec:
    return CheckSpec(
        id=check_id,
        name="Policy compliance",
        type="llm_judge",
        description="Check policy compliance.",
        rubric=rubric,
        examples=examples if examples is not None else [],
    )


def _setup_workspace(
    root: Path,
    checks: list[CheckSpec],
    traces: list[CanonicalTrace],
    labels: list[HumanLabel] | None = None,
    split_state: dict[str, Any] | None = None,
):
    save_checks(ChecksFile(checks=checks), root / "checks.yaml")
    for lb in labels or []:
        append_label(root / "labels.jsonl", lb)
    if split_state is not None:
        (root / "calibration_splits.json").write_text(
            json.dumps({"version": 1, "checks": split_state}, indent=2) + "\n",
            encoding="utf-8",
        )
    app = create_calibration_app(root, demo=True)
    app.state.calibration.store.upsert_traces(traces)
    return app


def _mock_llm(
    *,
    proposed_rubric: str = "Refined rubric",
    fail_trace_ids: set[str] | None = None,
    rubric_overrides: dict[str, set[str]] | None = None,
):
    seen_judge_calls: list[tuple[str, str, str]] = []
    seen_rewrite_calls: list[list[str]] = []

    def chat(messages: list[dict[str, Any]], **kwargs: Any) -> LLMResponse:
        sys_msg = messages[0]["content"]
        user_msg = messages[1]["content"]
        if "rewrite" in sys_msg.lower():
            disagreements = json.loads(user_msg)["disagreements"]
            seen_rewrite_calls.append([d["trace_id"] for d in disagreements])
            return LLMResponse(
                content=json.dumps({"new_rubric": proposed_rubric, "rationale": "Tune-only edit"})
            )

        trace_match = re.search(r"TRACE_ID: (\S+)", user_msg)
        assert trace_match is not None
        tid = trace_match.group(1)
        rubric_part = user_msg.split("RUBRIC:\n", 1)[1].split("\n\n", 1)[0]
        seen_judge_calls.append((tid, rubric_part, user_msg))

        failing = (rubric_overrides or {}).get(rubric_part, fail_trace_ids or set())
        return LLMResponse(
            content=json.dumps(
                {
                    "passed": tid not in failing,
                    "reason": f"judged {tid}",
                    "step_index": 1,
                }
            )
        )

    client = Mock()
    client.chat.side_effect = chat
    return client, seen_judge_calls, seen_rewrite_calls


# ---------------------------------------------------------------------------
# 1. Split isolation: judge examples & training evidence never enter Held-Out
# ---------------------------------------------------------------------------


def test_judge_examples_never_enter_held_out_even_with_existing_pins_or_new_labels(
    tmp_path: Path,
) -> None:
    ex_ids = {"ex-fail", "ex-pass"}
    labels = [
        _label("ex-fail", "fail", 0),
        _label("ex-pass", "pass", 1),
    ] + [_label(f"t-{i}", "fail" if i % 2 == 0 else "pass", i + 2) for i in range(10)]

    # Even without pins and even at held_out_ratio=1.0, examples stay out of held_out.
    for ratio in (0.5, 1.0):
        tune, held = split_tune_held_out(labels, held_out_ratio=ratio, tune_only_ids=ex_ids)
        assert ex_ids.isdisjoint({lb.trace_id for lb in held})
        assert ex_ids <= {lb.trace_id for lb in tune}

    # Even if an existing pin in calibration_splits.json mistakenly says "held_out",
    # tune_only_ids overrides it to "tune" and record_split_use repairs the pin file.
    state_path = tmp_path / "calibration_splits.json"
    stale_pins = {"ex-fail": "held_out", "ex-pass": "held_out", "t-0": "held_out", "t-1": "tune"}
    tune, held = split_tune_held_out(labels, pinned=stale_pins, tune_only_ids=ex_ids)
    assert ex_ids.isdisjoint({lb.trace_id for lb in held})
    assert "t-0" in {lb.trace_id for lb in held}
    assert "t-1" in {lb.trace_id for lb in tune}

    record_split_use(state_path, "chk_judge", tune, held, tune_only_ids=ex_ids)
    repaired = check_pins(load_split_state(state_path), "chk_judge")
    assert repaired["ex-fail"] == "tune"
    assert repaired["ex-pass"] == "tune"
    assert repaired["t-0"] == "held_out"
    assert repaired["t-1"] == "tune"

    # Adding fresh labels and flipping ex-fail keeps training traces out of held_out.
    grown = labels + [
        _label("ex-fail", "pass", 50),
        _label("t-1", "fail", 51),
    ] + [_label(f"new-{i}", "pass" if i % 3 else "fail", 60 + i) for i in range(12)]
    tune2, held2 = split_tune_held_out(grown, pinned=repaired, tune_only_ids=ex_ids)
    held2_ids = {lb.trace_id for lb in held2}
    tune2_ids = {lb.trace_id for lb in tune2}
    assert ex_ids.isdisjoint(held2_ids)
    assert "t-1" not in held2_ids
    assert "t-0" in held2_ids
    assert tune2_ids.isdisjoint(held2_ids)


def test_split_with_only_judge_examples_produces_empty_held_out() -> None:
    labels = [_label("ex-1", "fail", 0), _label("ex-2", "pass", 1)]
    tune, held = split_tune_held_out(labels, tune_only_ids={"ex-1", "ex-2"})
    assert {lb.trace_id for lb in tune} == {"ex-1", "ex-2"}
    assert held == []


def test_abstentions_cannot_be_calibrated_or_counted_as_agreement(tmp_path: Path) -> None:
    check = _judge_check()
    check.items = [ChecklistItem(id="i", question="Was the policy followed?", critical=True)]
    labels = [_label(str(i), "pass" if i % 2 else "fail") for i in range(80)]
    traces = [_trace(lb.trace_id) for lb in labels]
    app = _setup_workspace(tmp_path, [check], traces, labels=labels)

    def chat(messages, **kwargs):
        # Perfect holistic guesses but no required checklist evidence.
        tid = re.search(r"ASSISTANT\((\d+)\)", messages[-1]["content"])[1]
        return LLMResponse(content=json.dumps({"passed": bool(int(tid) % 2)}), model="stub")

    app.state.calibration.llm = Mock(chat=chat)
    with TestClient(app) as client:
        stats = client.get("/api/stats", params={"check_id": check.id, "prod_sample": 80}).json()
        assert stats["held_out"]["n_total"] == 0
        assert stats["held_out"]["n_abstained"] == stats["tune"]["n_abstained"] == 40
        assert stats["prod_estimate"] is None and stats["prod_abstained"] == 80
        assert all(row["agrees"] is None for row in stats["labeled_history"])
        preview = client.post("/api/calibrate/preview", json={"check_id": check.id}).json()
        assert preview["after_held_out"]["raw_agreement"] is None
        assert preview["after_held_out"]["n_abstained"] == 40
        for rubric in (check.rubric, "Edited rubric"):
            response = client.post("/api/calibrate/apply", json={
                "check_id": check.id, "new_rubric": rubric, "preview": preview,
            })
            assert response.status_code in (400, 409)
            assert "abstain" in response.json()["detail"]
    assert load_checks(tmp_path / "checks.yaml").checks[0].calibration.held_out_n == 0


def test_checklist_edits_invalidate_preview_cache_and_saved_accuracy(tmp_path: Path) -> None:
    check = _judge_check()
    check.items = [ChecklistItem(id="i", question="Correct?", weight=1)]
    labels = [_label(str(i), "pass" if i % 2 else "fail") for i in range(80)]
    traces = {lb.trace_id: _trace(lb.trace_id) for lb in labels}
    app = _setup_workspace(tmp_path, [check], list(traces.values()), labels=labels)
    preview = propose_calibration(
        check, labels, traces, Mock(), evaluate_fn=lambda **kw: bool(int(kw["trace"].trace_id) % 2)
    )
    original = app.state.calibration._cache_key(check)
    path = tmp_path / "checks.yaml"
    changed = check.model_copy(deep=True)
    changed.items[0].weight = -1
    assert app.state.calibration._cache_key(changed) != original
    save_checks(ChecksFile(checks=[changed]), path)
    with pytest.raises(ValueError, match="changed"):
        apply_calibration(path, check.id, preview)
    save_checks(ChecksFile(checks=[check]), path)
    apply_calibration(path, check.id, preview)
    saved = load_checks(path)
    assert validate_checks(saved, list(traces.values()))[0]["status"] == "validated"
    saved.checks[0].items[0].critical = True
    assert validate_checks(saved, list(traces.values()))[0]["status"] == "rejected"


def test_propose_calibration_direct_excludes_examples_without_split_state(tmp_path: Path) -> None:
    ex_ids = {"ex-fail", "ex-pass"}
    check = _judge_check(
        examples=[
            {"label": "fail", "trace_id": "ex-fail", "excerpt": "fail"},
            {"label": "pass", "trace_id": "ex-pass", "excerpt": "pass"},
        ]
    )
    traces = {tid: _trace(tid) for tid in ["ex-fail", "ex-pass", "t-0", "t-1", "t-2", "t-3"]}
    labels = [
        _label("ex-fail", "fail", 0),
        _label("ex-pass", "pass", 1),
        _label("t-0", "fail", 2),
        _label("t-1", "pass", 3),
        _label("t-2", "fail", 4),
        _label("t-3", "pass", 5),
    ]
    llm, _, rewrite_calls = _mock_llm(
        proposed_rubric="Candidate rubric",
        rubric_overrides={"Initial rubric": set(), "Candidate rubric": {"ex-fail", "t-0", "t-2"}},
    )
    preview = propose_calibration(check, labels, traces, llm, split_state_path=None)
    assert preview.held_out_trace_ids is not None
    assert set(ex_ids).isdisjoint(preview.held_out_trace_ids)
    assert preview.tune_n + preview.held_out_n == len(labels)
    assert len(rewrite_calls) == 1
    assert set(rewrite_calls[0]).isdisjoint(preview.held_out_trace_ids)


# ---------------------------------------------------------------------------
# 2. Queue avoidance & blind labeling preservation
# ---------------------------------------------------------------------------


def test_queue_excludes_judge_examples_per_check_while_preserving_blindness(tmp_path: Path) -> None:
    traces = [_trace("ex-a"), _trace("ex-b"), _trace("clean-1"), _trace("clean-2")]
    check_a = _judge_check(
        "chk_a",
        examples=[
            {"label": "fail", "trace_id": "ex-a", "excerpt": "ex a"},
            {"label": "pass", "trace_id": "ex-b", "excerpt": "ex b"},
        ],
    )
    check_b = _judge_check("chk_b", examples=[])
    app = _setup_workspace(tmp_path, [check_a, check_b], traces)

    with TestClient(app) as client:
        qa = client.get("/api/queue", params={"check_id": "chk_a"}).json()
        qb = client.get("/api/queue", params={"check_id": "chk_b"}).json()

    assert qa["remaining_total"] == 2
    assert {item["trace_id"] for item in qa["items"]} == {"clean-1", "clean-2"}
    # Other checks that did not train on ex-a/ex-b can still review them blindly.
    assert qb["remaining_total"] == 4
    assert {item["trace_id"] for item in qb["items"]} == {"ex-a", "ex-b", "clean-1", "clean-2"}

    forbidden = {"passed", "verdict", "judge_verdict", "judge_reason", "split", "tune", "held_out"}
    for item in qa["items"] + qb["items"]:
        assert not (forbidden & set(item.keys()))


# ---------------------------------------------------------------------------
# 3. Consistent stats, splits, preview, and apply when examples & pins exist
# ---------------------------------------------------------------------------


def test_stats_preview_apply_never_score_judge_examples_in_held_out(tmp_path: Path) -> None:
    ex_ids = ["ex-fail", "ex-pass"]
    traces = [_trace(tid) for tid in ex_ids + [f"t-{i}" for i in range(6)]]
    check = _judge_check(
        examples=[
            {"label": "fail", "trace_id": "ex-fail", "excerpt": "fail excerpt"},
            {"label": "pass", "trace_id": "ex-pass", "excerpt": "pass excerpt"},
        ]
    )
    # Include user labels on the example traces too, plus a stale "held_out" pin on ex-fail.
    labels = [
        _label("ex-fail", "fail", 0),
        _label("ex-pass", "pass", 1),
        _label("t-0", "fail", 2),
        _label("t-1", "fail", 3),
        _label("t-2", "pass", 4),
        _label("t-3", "pass", 5),
        _label("t-4", "fail", 6),
        _label("t-5", "pass", 7),
    ]
    stale_state = {
        "chk_judge": {
            "assignments": {"ex-fail": "held_out", "ex-pass": "held_out"},
            "held_out_evaluations": 1,
        }
    }
    app = _setup_workspace(tmp_path, [check], traces, labels=labels, split_state=stale_state)
    llm, judge_calls, rewrite_calls = _mock_llm(
        proposed_rubric="Refined rubric v2",
        rubric_overrides={
            "Initial rubric": {"ex-fail"},  # causes Tune disagreement on t-0/t-1/t-4
            "Refined rubric v2": {"ex-fail", "t-0", "t-1", "t-4"},
        },
    )
    app.state.calibration.llm = llm

    with TestClient(app) as client:
        checks_resp = client.get("/api/checks").json()
        stats_resp = client.get("/api/stats", params={"check_id": check.id, "prod_sample": 0}).json()
        preview_resp = client.post("/api/calibrate/preview", json={"check_id": check.id}).json()

        # Counts must agree across /api/checks, /api/stats, and /api/calibrate/preview
        check_counts = checks_resp["checks"][0]
        assert check_counts["tune_n"] == stats_resp["counts"]["tune_n"] == preview_resp["tune_n"]
        assert check_counts["held_out_n"] == stats_resp["counts"]["held_out_n"] == preview_resp["held_out_n"]
        assert check_counts["total_labels"] == len(labels)
        assert preview_resp["tune_n"] + preview_resp["held_out_n"] == len(labels)

        # Held-out trace IDs must never include example traces
        assert set(ex_ids).isdisjoint(preview_resp["held_out_trace_ids"])
        history_by_tid = {row["trace_id"]: row for row in stats_resp["labeled_history"]}
        assert history_by_tid["ex-fail"]["split"] == "tune"
        assert history_by_tid["ex-pass"]["split"] == "tune"
        assert set(ex_ids).isdisjoint({d["trace_id"] for d in stats_resp["held_out"]["disagreements"]})

        # Candidate evaluation in preview must never evaluate examples as held_out
        candidate_eval_tids = {tid for tid, rubric, _ in judge_calls if rubric == "Refined rubric v2"}
        assert candidate_eval_tids == set(preview_resp["held_out_trace_ids"])
        assert set(ex_ids).isdisjoint(candidate_eval_tids)
        assert len(rewrite_calls) == 1
        assert set(rewrite_calls[0]).isdisjoint(candidate_eval_tids)

        # Apply succeeds and persists clean Held-Out metrics + preserves examples & user labels
        apply_resp = client.post(
            "/api/calibrate/apply",
            json={"check_id": check.id, "new_rubric": preview_resp["new_rubric"], "preview": preview_resp},
        )
        assert apply_resp.status_code == 200, apply_resp.text

    saved = load_checks(tmp_path / "checks.yaml").checks[0]
    assert saved.calibration.rubric_version == 2
    assert saved.calibration.held_out_n == preview_resp["held_out_n"]
    assert saved.calibration.tune_n == preview_resp["tune_n"]
    assert saved.examples == check.examples
    assert len(load_labels(tmp_path / "labels.jsonl", check.id)) == len(labels)
    repaired = check_pins(load_split_state(tmp_path / "calibration_splits.json"), check.id)
    assert repaired["ex-fail"] == "tune"
    assert repaired["ex-pass"] == "tune"


def test_only_example_labels_cannot_calibrate_or_report_fake_held_out(tmp_path: Path) -> None:
    traces = [_trace("ex-fail"), _trace("ex-pass"), _trace("unlabeled-1")]
    check = _judge_check(
        examples=[
            {"label": "fail", "trace_id": "ex-fail", "excerpt": "f"},
            {"label": "pass", "trace_id": "ex-pass", "excerpt": "p"},
        ]
    )
    labels = [_label("ex-fail", "fail", 0), _label("ex-pass", "pass", 1)]
    app = _setup_workspace(tmp_path, [check], traces, labels=labels)
    llm, _, _ = _mock_llm(fail_trace_ids={"ex-fail"})
    app.state.calibration.llm = llm

    with TestClient(app) as client:
        stats = client.get("/api/stats", params={"check_id": check.id, "prod_sample": 3}).json()
        assert stats["counts"]["tune_n"] == 2
        assert stats["counts"]["held_out_n"] == 0
        assert stats["held_out"]["n_total"] == 0
        assert stats["held_out"]["tpr"] is None
        assert stats["held_out"]["tnr"] is None
        assert stats["prod_estimate"]["is_bias_corrected"] is False

        assert client.post("/api/calibrate/preview", json={"check_id": check.id}).status_code == 400
        assert (
            client.post(
                "/api/calibrate/apply",
                json={"check_id": check.id, "new_rubric": "Edited anyway"},
            ).status_code
            == 400
        )


# ---------------------------------------------------------------------------
# 4. Outdated metrics & stress tests across label additions, rubric edits, and example edits
# ---------------------------------------------------------------------------


def test_outdated_preview_is_invalidated_by_added_labels_and_apply_recomputes(tmp_path: Path) -> None:
    traces = [_trace(f"t-{i}") for i in range(8)]
    check = _judge_check()
    initial_labels = [_label(f"t-{i}", "fail" if i < 2 else "pass", i) for i in range(4)]
    app = _setup_workspace(tmp_path, [check], traces, labels=initial_labels)
    llm, _, _ = _mock_llm(
        proposed_rubric="Refined rubric",
        rubric_overrides={
            "Initial rubric": set(),
            "Refined rubric": {"t-0", "t-1", "t-4", "t-5"},
        },
    )
    app.state.calibration.llm = llm

    with TestClient(app) as client:
        preview = client.post("/api/calibrate/preview", json={"check_id": check.id}).json()
        assert preview["held_out_n"] == 2
        assert preview["tune_n"] == 2

        # Add 4 more labels BEFORE applying -> preview is now outdated!
        for i in range(4, 8):
            verdict = "fail" if i < 6 else "pass"
            r = client.post(
                "/api/labels",
                json={"trace_id": f"t-{i}", "check_id": check.id, "verdict": verdict},
            )
            assert r.status_code == 200

        stats = client.get("/api/stats", params={"check_id": check.id, "prod_sample": 0}).json()
        assert stats["last_preview"] is None
        assert stats["counts"]["total_labels"] == 8
        assert stats["counts"]["held_out_n"] == 4

        # Apply with the same proposed rubric text MUST NOT persist stale held_out_n=2 metrics!
        apply_resp = client.post(
            "/api/calibrate/apply",
            json={"check_id": check.id, "new_rubric": preview["new_rubric"], "preview": preview},
        )
        assert apply_resp.status_code == 200, apply_resp.text

    saved = load_checks(tmp_path / "checks.yaml").checks[0]
    assert saved.calibration.held_out_n == 4
    assert saved.calibration.tune_n == 4
    assert saved.calibration.total_labels == 8
    assert saved.calibration.held_out_tpr == 1.0
    assert saved.calibration.held_out_tnr == 1.0


def test_promoting_held_out_trace_to_check_examples_invalidates_cache_preview_and_direct_apply(
    tmp_path: Path,
) -> None:
    traces = [_trace(f"t-{i}") for i in range(6)]
    check = _judge_check()
    labels = [_label(f"t-{i}", "fail" if i % 2 == 0 else "pass", i) for i in range(6)]
    app = _setup_workspace(tmp_path, [check], traces, labels=labels)
    llm, judge_calls, _ = _mock_llm(
        proposed_rubric="Refined rubric",
        rubric_overrides={"Initial rubric": set(), "Refined rubric": {"t-0", "t-2", "t-4"}},
    )
    app.state.calibration.llm = llm

    with TestClient(app) as client:
        preview = client.post("/api/calibrate/preview", json={"check_id": check.id}).json()
        held_before = list(preview["held_out_trace_ids"])
        assert len(held_before) == 3
        promoted = held_before[0]

        # Promote one previously held-out trace into check.examples on disk
        updated_check = check.model_copy(
            update={"examples": [{"label": "fail", "trace_id": promoted, "excerpt": "promoted"}]}
        )
        save_checks(ChecksFile(checks=[updated_check]), tmp_path / "checks.yaml")

        # Direct Python apply_calibration must reject the stale CalibrationPreview
        from autoeval.calibration.optimizer import CalibrationPreview

        with pytest.raises(ValueError, match="changed after this calibration preview"):
            apply_calibration(
                tmp_path / "checks.yaml",
                check.id,
                CalibrationPreview.model_validate(preview),
            )

        # Stats must drop the stale preview, exclude `promoted` from held_out, and re-judge with new examples
        calls_before_stats = len(judge_calls)
        stats = client.get("/api/stats", params={"check_id": check.id, "prod_sample": 0}).json()
        assert stats["last_preview"] is None
        assert stats["counts"]["held_out_n"] == 2
        assert stats["counts"]["tune_n"] == 4
        assert len(judge_calls) > calls_before_stats
        assert any(promoted in prompt for _, _, prompt in judge_calls[calls_before_stats:])

        # API apply must exclude `promoted` from Held-Out metrics and update pins
        apply_resp = client.post(
            "/api/calibrate/apply",
            json={"check_id": check.id, "new_rubric": preview["new_rubric"], "preview": preview},
        )
        assert apply_resp.status_code == 200, apply_resp.text

    saved = load_checks(tmp_path / "checks.yaml").checks[0]
    assert saved.calibration.held_out_n == 2
    assert saved.calibration.tune_n == 4
    repaired = check_pins(load_split_state(tmp_path / "calibration_splits.json"), check.id)
    assert repaired[promoted] == "tune"


def test_stale_rubric_apply_conflict_and_multi_round_isolation_stress(tmp_path: Path) -> None:
    traces = [_trace(f"t-{i}") for i in range(14)]
    check = _judge_check(
        examples=[{"label": "fail", "trace_id": "t-0", "excerpt": "seed fail"}]
    )
    labels = [_label("t-0", "fail", 0)] + [
        _label(f"t-{i}", "fail" if i % 2 == 0 else "pass", i) for i in range(1, 9)
    ]
    app = _setup_workspace(tmp_path, [check], traces, labels=labels)
    llm, judge_calls, rewrite_calls = _mock_llm(
        proposed_rubric="Rubric v2",
        rubric_overrides={
            "Initial rubric": set(),
            "Rubric v2": {"t-0", "t-2", "t-4", "t-6", "t-8", "t-10", "t-12"},
            "Manual v3": {"t-0", "t-2", "t-4", "t-6", "t-8", "t-10", "t-12"},
        },
    )
    app.state.calibration.llm = llm

    with TestClient(app) as client:
        # Round 1: preview then apply
        p1 = client.post("/api/calibrate/preview", json={"check_id": check.id}).json()
        assert "t-0" not in p1["held_out_trace_ids"]
        r1 = client.post(
            "/api/calibrate/apply",
            json={"check_id": check.id, "new_rubric": p1["new_rubric"], "preview": p1},
        )
        assert r1.status_code == 200

        # Re-applying stale v1 preview must fail with 409 and preserve v2
        stale = client.post(
            "/api/calibrate/apply",
            json={"check_id": check.id, "new_rubric": "Should fail", "preview": p1},
        )
        assert stale.status_code == 409
        assert load_checks(tmp_path / "checks.yaml").checks[0].calibration.rubric_version == 2

        # Round 2: add new labels from queue, edit rubric directly via apply
        q = client.get("/api/queue", params={"check_id": check.id}).json()
        assert "t-0" not in {item["trace_id"] for item in q["items"]}
        for item in q["items"]:
            idx = int(item["trace_id"].split("-")[1])
            verdict = "fail" if idx % 2 == 0 else "pass"
            assert (
                client.post(
                    "/api/labels",
                    json={"trace_id": item["trace_id"], "check_id": check.id, "verdict": verdict},
                ).status_code
                == 200
            )

        judge_calls.clear()
        r2 = client.post(
            "/api/calibrate/apply",
            json={"check_id": check.id, "new_rubric": "Manual v3"},
        )
        assert r2.status_code == 200, r2.text
        applied_v3 = r2.json()["check"]
        assert applied_v3["rubric_version"] == 3
        assert applied_v3["calibration"]["tune_n"] + applied_v3["calibration"]["held_out_n"] == 14

        evaluated_held = {tid for tid, rubric, _ in judge_calls if rubric == "Manual v3"}
        pins = check_pins(load_split_state(tmp_path / "calibration_splits.json"), check.id)
        assert "t-0" not in evaluated_held
        assert pins["t-0"] == "tune"
        # Every trace ever placed in Tune (including Round 1 Tune) stayed out of Round 2 Held-Out.
        assert all(pins[tid] == "held_out" for tid in evaluated_held)
        assert not (set(rewrite_calls[0]) & evaluated_held)
        assert check_example_trace_ids(load_checks(tmp_path / "checks.yaml").checks[0]) == {"t-0"}
