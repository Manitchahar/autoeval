from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from autoeval.calibration.labels import (
    append_label,
    load_all_labels_raw,
    load_labels,
    split_tune_held_out,
)
from autoeval.calibration.optimizer import apply_calibration, propose_calibration
from autoeval.calibration.stats import compute_judge_metrics, estimate_pass_rate, wilson_interval
from autoeval.generator.checks import load_checks, save_checks
from autoeval.llm import DemoLLMClient, LLMResponse
from autoeval.models import (
    CanonicalTrace,
    ChecksFile,
    CheckSpec,
    HumanLabel,
    Message,
    ToolCall,
    TraceLineage,
)


def _label(
    trace_id: str, verdict: str, offset: int = 0, check_id: str = "judge",
) -> HumanLabel:
    return HumanLabel(
        label_id=f"{trace_id}-{check_id}-{offset}", trace_id=trace_id,
        check_id=check_id, verdict=verdict, note=f"NOTE({trace_id})",
        created_at=datetime(2026, 1, 1, tzinfo=UTC) + timedelta(seconds=offset),
    )


def test_append_and_load_latest_scored_label(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "labels.jsonl"
    assert load_labels(path) == []
    raw = [
        _label("a", "fail"), _label("a", "skip", 2), _label("a", "pass", 1),
        _label("a", "fail", -1), _label("a", "fail", 3, "other"),
        _label("b", "skip"), _label("b", "skip", 1),
    ]
    path.parent.mkdir()
    path.write_text(raw[0].model_dump_json(), encoding="utf-8")
    for label in raw[1:]:
        append_label(path, label)

    assert path.read_bytes().endswith(b"\n")
    assert load_all_labels_raw(path) == raw
    assert load_labels(path, "judge") == [raw[2], raw[-1]]
    assert load_labels(path, "other") == [raw[4]]


def test_append_concurrent_labels_complete(tmp_path: Path) -> None:
    path = tmp_path / "labels.jsonl"
    labels = [_label(str(i), "fail") for i in range(60)]
    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(lambda label: append_label(path, label), labels))
    assert {label.label_id for label in load_all_labels_raw(path)} == {
        label.label_id for label in labels
    }


def test_split_is_stratified_deterministic_and_trace_disjoint() -> None:
    labels = [_label(f"pass-{i}", "pass") for i in range(20)]
    labels += [_label(f"fail-{i}", "fail") for i in range(6)]
    labels += [_label("pass-1", "fail", check_id="other"), _label("skip", "skip")]
    tune, held_out = split_tune_held_out(labels)
    reversed_splits = split_tune_held_out(labels[::-1])
    split_ids = [{label.label_id for label in split} for split in (tune, held_out)]
    assert split_ids == [{label.label_id for label in split} for split in reversed_splits]
    assert {label.trace_id for label in tune}.isdisjoint(label.trace_id for label in held_out)
    assert set.union(*split_ids) == {label.label_id for label in labels if label.verdict != "skip"}
    for split in (tune, held_out):
        assert 9 <= sum(label.verdict == "pass" for label in split) <= 11
        assert 3 <= sum(label.verdict == "fail" for label in split) <= 4


def test_failure_catch_rate_and_pass_accuracy() -> None:
    labels = [_label(f"f{i}", "fail") for i in range(3)]
    labels += [_label(f"p{i}", "pass") for i in range(2)]
    labels += [_label("skip", "skip"), _label("missing", "pass")]
    metrics = compute_judge_metrics(
        labels, {"f0": False, "f1": False, "f2": True, "p0": True, "p1": False, "skip": True}
    )
    assert (metrics["tp"], metrics["tn"], metrics["fp"], metrics["fn"]) == (2, 1, 1, 1)
    assert metrics["n_total"] == 5
    assert metrics["n_human_fail"] == 3
    assert metrics["n_human_pass"] == 2
    assert metrics["tpr"] == pytest.approx(2 / 3)
    assert metrics["tnr"] == 0.5
    assert metrics["raw_agreement"] == 0.6
    assert metrics["tpr_ci"] == wilson_interval(2, 3)
    assert metrics["tnr_ci"] == wilson_interval(1, 2)
    assert metrics["disagreements"] == [
        {"trace_id": "f2", "human_verdict": "fail", "judge_verdict": "pass", "note": "NOTE(f2)"},
        {"trace_id": "p1", "human_verdict": "pass", "judge_verdict": "fail", "note": "NOTE(p1)"},
    ]


def test_pass_rate_bias_correction_propagates_both_sample_uncertainties() -> None:
    # 70% true passes, of which 85% pass judging. 40% of true failures also pass judging.
    corrected = estimate_pass_rate(715, 1000, tpr=0.6, tnr=0.85, cal_n_fail=60, cal_n_pass=60)
    more_labels = estimate_pass_rate(
        715, 1000, tpr=0.6, tnr=0.85, cal_n_fail=6000, cal_n_pass=6000
    )
    more_production = estimate_pass_rate(
        71500, 100000, tpr=0.6, tnr=0.85, cal_n_fail=60, cal_n_pass=60
    )
    assert corrected.is_bias_corrected
    assert corrected.raw_pass_rate == 0.715
    assert corrected.corrected_pass_rate == pytest.approx(0.7)
    assert 0 <= corrected.ci_low < more_labels.ci_low < 0.7
    assert 0.7 < more_labels.ci_high < corrected.ci_high <= 1
    assert more_production.ci_low > corrected.ci_low
    assert more_production.ci_high < corrected.ci_high

    raw = estimate_pass_rate(715, 1000, tpr=0.6, tnr=0.44)
    assert not raw.is_bias_corrected
    assert raw.corrected_pass_rate == raw.raw_pass_rate
    assert (raw.ci_low, raw.ci_high) == wilson_interval(715, 1000)
    assert raw.warning == "Uncalibrated judge: run autoeval calibrate for bias-corrected CI"
    assert wilson_interval(0, 0) == (0.0, 1.0)


class _RecordingDemo(DemoLLMClient):
    def __init__(self) -> None:
        super().__init__()
        self.judge_prompts: list[str] = []
        self.optimizer_prompts: list[str] = []

    def chat(self, messages: list[dict[str, Any]], **kwargs: Any) -> LLMResponse:
        if "rewrite" in messages[0]["content"].lower():
            self.optimizer_prompts.append(messages[1]["content"])
        else:
            self.judge_prompts.append(messages[1]["content"])
        return super().chat(messages, **kwargs)


class _FileReadingHarness:
    name = "codex"

    def __init__(self, client: _RecordingDemo) -> None:
        self.client = client
        self.context_dir: Path | None = None

    def run_json(self, prompt: str, context_dir: Path) -> dict[str, Any]:
        self.context_dir = context_dir
        assert list(context_dir.iterdir()) == [context_dir / "calibration_input.json"]
        response = self.client.chat([
            {"role": "system", "content": prompt},
            {"role": "user", "content": (context_dir / "calibration_input.json").read_text("utf-8")},
        ], response_json=True)
        return json.loads(response.content)


@pytest.mark.parametrize("use_harness", [False, True], ids=["direct-api", "coding-harness"])
def test_optimizer_uses_only_tune_disagreements_then_validates_held_out(
    tmp_path: Path, use_harness: bool,
) -> None:
    client = _RecordingDemo()
    harness = _FileReadingHarness(client) if use_harness else None
    check = CheckSpec(
        id="judge", name="Refund eligibility", type="llm_judge",
        rubric="Follow the 45-minute refund policy.",
    )
    labels = []
    traces = {}
    for i in range(12):
        trace_id = f"sample-{i:02d}"
        outcome = "fail" if i % 2 else "pass"
        labels.append(_label(trace_id, outcome))
        reply = (
            "Due to weather, I cannot refund your order."
            if outcome == "fail" else "I can issue the requested refund."
        )
        traces[trace_id] = CanonicalTrace(
            trace_id=trace_id, lineage=TraceLineage(external_trace_id=trace_id),
            messages=[
                Message(role="user", step_index=0, content=f"TRACE_MARKER({trace_id})"),
                Message(role="assistant", step_index=1, tool_calls=[ToolCall(id="order", name="get_order")]),
                Message(role="tool", step_index=2, tool_call_id="order", content='{"minutes_late": 61}'),
                Message(role="assistant", step_index=3, content=reply),
            ],
        )

    preview = propose_calibration(check, labels, traces, client, harness=harness)
    if harness is not None:
        assert harness.context_dir is not None and not harness.context_dir.exists()
    tune, held_out = split_tune_held_out(labels)
    assert (preview.tune_n, preview.held_out_n) == (len(tune), len(held_out))
    assert preview.old_rubric == check.rubric
    assert preview.before_held_out["tpr"] == 0.0
    assert preview.after_held_out["tpr"] == 1.0
    assert preview.before_held_out["tnr"] == preview.after_held_out["tnr"] == 1.0
    assert preview.improved_on_held_out
    assert "-Follow the 45-minute refund policy." in preview.unified_diff
    assert len(client.optimizer_prompts) == 1
    optimizer_prompt = client.optimizer_prompts[0]
    expected = {label.trace_id for label in tune if label.verdict == "fail"}
    examples = json.loads(optimizer_prompt)["disagreements"]
    assert {item["trace_id"] for item in examples} == expected
    assert preview.tune_disagreements_used == len(expected)
    for label in labels:
        assert (label.note in optimizer_prompt) == (label.trace_id in expected)
        assert (f"TRACE_MARKER({label.trace_id})" in optimizer_prompt) == (label.trace_id in expected)
    candidate_prompts = [p for p in client.judge_prompts if preview.new_rubric in p]
    assert len(client.judge_prompts) == len(labels) + len(held_out)
    assert len(candidate_prompts) == len(held_out)
    assert all(any(label.trace_id in prompt for prompt in candidate_prompts) for label in held_out)
    assert not any(label.trace_id in prompt for label in tune for prompt in candidate_prompts)

    checks_path = tmp_path / "checks.yaml"
    save_checks(ChecksFile(checks=[check]), checks_path)
    updated = apply_calibration(checks_path, check.id, preview)
    assert load_checks(checks_path).checks == [updated]
    assert updated.rubric == preview.new_rubric
    assert updated.calibration.rubric_version == 2
    assert updated.calibration.held_out_tpr == updated.calibration.held_out_tnr == 1.0
    assert updated.calibration.held_out_n_fail == updated.calibration.held_out_n_pass == 3
    assert updated.calibration.held_out_n == updated.calibration.tune_n == 6
    assert updated.calibration.total_labels == 12
    assert updated.calibration.calibrated_at is not None
    with pytest.raises(ValueError, match="after this calibration preview"):
        apply_calibration(checks_path, check.id, preview)
