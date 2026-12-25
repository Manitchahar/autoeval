from datetime import UTC, datetime, timedelta

from autoeval import AutoEval
from autoeval.demo import generate_demo_workspace
from autoeval.store import AutoEvalStore
from autoeval.validation import _synthetic


def test_trace_ids_match_list_traces_order_including_ties(tmp_path):
    store = AutoEvalStore(path=tmp_path / "t.db")
    start = datetime(2026, 1, 1, tzinfo=UTC)
    traces = []
    for i in range(40):
        trace = _synthetic(trace_id=f"t{(i * 17) % 40:02d}")
        trace.created_at = start + timedelta(hours=i % 5)  # many equal timestamps
        traces.append(trace)
    store.upsert_traces(traces)
    store.upsert_traces(traces[5:9])  # updates must not change the order either
    assert store.list_trace_ids() == [t.trace_id for t in store.list_traces()]


def test_one_measurement_reads_the_store_once(tmp_path, monkeypatch):
    files = generate_demo_workspace(tmp_path)
    workspace = AutoEval(root=tmp_path)
    workspace.import_traces(files["jsonl_path"])
    workspace.discover()
    calls = []
    original = AutoEvalStore.list_traces
    monkeypatch.setattr(AutoEvalStore, "list_traces", lambda self, *a, **k: (calls.append(1), original(self, *a, **k))[1])
    workspace.run()
    assert len(calls) == 1
    workspace.validate()
    assert len(calls) == 2
