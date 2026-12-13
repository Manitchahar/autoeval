import shutil
from pathlib import Path

import pytest
from typer.testing import CliRunner

from autoeval import suite_lock
from autoeval.cli import app
from autoeval.generator.checks import save_checks
from autoeval.generator.dataset import save_regression_set
from autoeval.models import (
    CanonicalTrace,
    ChecksFile,
    CheckSpec,
    Message,
    RegressionCase,
    RegressionSet,
    TraceLineage,
)
from autoeval.store import AutoEvalStore


def _create(root):
    check = CheckSpec(id="answer", name="Answered", type="regex", params={"pattern": "ok"})
    save_checks(ChecksFile(checks=[check]), root / "checks.yaml")
    traces = [
        CanonicalTrace(
            trace_id=t,
            lineage=TraceLineage(external_trace_id=t),
            messages=[Message(role="assistant", content="ok")],
        )
        for t in ("one", "two")
    ]
    reg = RegressionSet(
        cases=[
            RegressionCase(trace_id=t.trace_id, case_id=t.trace_id, bucket="happy") for t in traces
        ]
    )
    save_regression_set(reg, root / "regression_set.json")
    AutoEvalStore(root=root).upsert_traces(traces)
    suite_lock.write_lock(root)
    return traces


def _gate(root, *args):
    return CliRunner().invoke(app, ["run", "--root", str(root), "--demo", *args])


def test_frozen_gate_checks_actual_inputs(tmp_path: Path):
    traces = _create(tmp_path)
    assert _gate(tmp_path, "--frozen", "--fail-under", "1").exit_code == 0
    ci = tmp_path / "ci"
    ci.mkdir()
    for name in (*suite_lock.SUITE_FILES, suite_lock.LOCK_NAME):
        shutil.copyfile(tmp_path / name, ci / name)
    for n in (0, 1):
        AutoEvalStore(root=ci).upsert_traces(traces[:n])
        for args in (["--frozen"], ["--fail-under", "1"], ["--fail-under", "0"]):
            result = _gate(ci, *args)
            assert result.exit_code == 1 and "Missing" in result.output
        assert AutoEvalStore(root=ci).get_latest_eval_run() is None
    traces[1].messages[0].content = "ok but different"
    AutoEvalStore(root=ci).upsert_traces(traces)
    assert "contents changed" in _gate(ci, "--frozen").output


@pytest.mark.parametrize("value", ["nan", "-1", "1.01", "inf"])
def test_invalid_threshold(tmp_path, value):
    _create(tmp_path)
    assert _gate(tmp_path, "--fail-under", value).exit_code != 0


def test_no_vacuous_pass(tmp_path):
    _create(tmp_path)
    save_checks(ChecksFile(), tmp_path / "checks.yaml")
    assert _gate(tmp_path, "--fail-under", "1").exit_code == 1
    save_regression_set(RegressionSet(), tmp_path / "regression_set.json")
    assert "at least one regression case" in _gate(tmp_path, "--fail-under", "1").output
    (tmp_path / suite_lock.LOCK_NAME).write_text('{"files":null}')
    assert _gate(tmp_path, "--frozen").exit_code == 1
