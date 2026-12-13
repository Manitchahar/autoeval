"""A routing change fixes two tickets and silently breaks another. No external services."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from autoeval import AutoEval, suite_lock
from autoeval.comparison_report import render_comparison

# The accepted routes stand in for existing resolved-ticket labels.
TICKETS = [
    ("login", "I cannot sign in", "access", "access"),
    ("receipt", "My receipt is missing", "orders", "billing"),
    ("vat", "Please send the VAT invoice", "orders", "billing"),
    ("address", "Change my invoice address", "account", "account"),
    ("delivery", "When will my box arrive?", "orders", "orders"),
    ("card", "My card was charged twice", "billing", "billing"),
    ("reset", "Reset my password", "access", "access"),
    ("email", "Update my contact email", "account", "account"),
]


def route(request):
    text = request["messages"][-1]["content"].casefold()
    if any(word in text for word in ("invoice", "receipt", "charged")):
        return "billing"
    if any(word in text for word in ("password", "sign in")):
        return "access"
    if "email" in text:
        return "account"
    return "orders"


def corrected(request):
    if "address" in request["messages"][-1]["content"].casefold():
        return "account"
    return route(request)


def main():
    root = Path(tempfile.mkdtemp(prefix="autoeval-tickets-"))
    rows = [
        {
            "trace_id": key,
            "prompt": text,
            "response": previous,
            "metadata": {"expected_answers": [accepted]},
        }
        for key, text, previous, accepted in TICKETS
    ]
    (root / "tickets.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
    )
    ev = AutoEval(root)
    ev.import_traces("tickets.jsonl")
    ev.discover()
    assert all(c["status"] == "validated" for c in ev.validate())
    suite_lock.write_lock(root)
    main_run = ev.run(save="main")
    print(f"Workspace: {root}")
    for name, candidate in (("v1", route), ("v2", corrected)):
        result = ev.evaluate(candidate, save=name, trials=3)
        diff = main_run.compare(result)
        report = root / f"{name}.html"
        render_comparison(report, "main", name, main_run, result, diff)
        summary = diff.summary()
        print(f"{name}   {summary['status']}   fixed {summary['fixed']}   broke {summary['broke']}")
        print(report)
        if name == "v1":
            assert [c.trace_id for c in diff.changes if c.status == "broke"] == ["address"]
        else:
            diff.assert_no_regressions()
            assert summary["status"] == "passed"


if __name__ == "__main__":
    main()
