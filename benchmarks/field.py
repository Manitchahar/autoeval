"""Download pinned public inputs and test the offline pipeline with known perturbations.

Run: python benchmarks/field.py --cache <directory>. No downloaded code is executed.
"""

from __future__ import annotations

import argparse
import copy
import gzip
import hashlib
import json
import tempfile
import urllib.request
from pathlib import Path

from autoeval import AutoEval
from autoeval.importers.jsonl import parse_trace_record
from autoeval.scanner.deterministic import scan_all_deterministic

SOURCES = {
    "qa.json": (
        "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json",
        "95aa6a52d5d6a735563366753ca50492a658031da74f301ac5238b03966972c9",
    ),
    "code.gz": (
        "https://raw.githubusercontent.com/openai/human-eval/master/data/HumanEval.jsonl.gz",
        "b796127e635a67f93fb35c04f4cb03cf06f38c8072ee7cee8833d7bee06979ef",
    ),
    "flights.json": (
        "https://raw.githubusercontent.com/google-research-datasets/Taskmaster/master/TM-2-2020/data/flights.json",
        "86b37b5ae25f530fd18ced78800d30c3b54f7b34bb208ecb51842718f04e760b",
    ),
    "hermes.json": (
        (
            "https://huggingface.co/datasets/NousResearch/hermes-function-calling-v1/resolve/"
            "dae3e1d28cfbcf4b915c04ea1e072030529b4bda/func-calling.json"
        ),
        "769478035a886678d525d057ea66e3fd1e247f43e35c8d6d7cc866e080b6742b",
    ),
}


def fetch(cache, name):
    url, digest = SOURCES[name]
    path = cache / name
    data = path.read_bytes() if path.exists() else urllib.request.urlopen(url, timeout=90).read()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Unexpected content for {name}")
    if not path.exists():
        path.write_bytes(data)
    return data


def pair(prompt, answer):
    return [{"role": "user", "content": prompt}, {"role": "assistant", "content": answer}]


def datasets(cache, count):
    qa = json.loads(fetch(cache, "qa.json"))["data"]
    yield (
        "SQuAD",
        [
            pair(p["context"] + "\n" + q["question"], q["answers"][0]["text"])
            for article in qa
            for p in article["paragraphs"]
            for q in p["qas"]
        ][:count],
    )
    coding = [json.loads(line) for line in gzip.decompress(fetch(cache, "code.gz")).splitlines()]
    yield "HumanEval", [pair(c["prompt"], c["canonical_solution"]) for c in coding[:count]]
    flights = json.loads(fetch(cache, "flights.json"))
    conversations = []
    for f in flights[:count]:
        turns = [{"role": u["speaker"].lower(), "content": u["text"]} for u in f["utterances"]]
        while turns and turns[-1]["role"] != "assistant":
            turns.pop()
        conversations.append(turns)
    yield "Taskmaster", conversations
    tools = json.loads(fetch(cache, "hermes.json"))
    yield (
        "Hermes",
        [
            [m.model_dump(mode="json") for m in parse_trace_record(r, i).messages]
            for i, r in enumerate(tools[:count])
        ],
    )
    yield (
        "calendar",
        [
            [
                {"role": "user", "content": f"Look up calendar entry {i}."},
                {
                    "role": "assistant",
                    "tool_calls": [{"id": "a", "name": "lookup", "arguments": {"id": i}}],
                },
                {"role": "tool", "tool_call_id": "a", "content": '{"available":true}'},
                {"role": "assistant", "content": "Available."},
            ]
            for i in range(count)
        ],
    )
    yield (
        "billing",
        [
            [
                {"role": "user", "content": f"Use 3 credits from account {i}."},
                {
                    "role": "assistant",
                    "tool_calls": [{"id": "a", "name": "balance", "arguments": {"id": i}}],
                },
                {"role": "tool", "tool_call_id": "a", "content": '{"balance":5}'},
                {
                    "role": "assistant",
                    "tool_calls": [{"id": "b", "name": "debit", "arguments": {"amount": 3}}],
                },
                {"role": "tool", "tool_call_id": "b", "content": '{"ok":true}'},
                {"role": "assistant", "content": "Debited."},
            ]
            for i in range(count)
        ],
    )


def exercise(root, name, conversations):
    clean = {}
    for i, turns in enumerate(conversations):
        if (
            not turns
            or turns[-1]["role"] != "assistant"
            or not turns[-1]["content"].strip()
            or turns[-1].get("tool_calls")
            or not any(m["role"] == "user" for m in turns)
        ):
            continue
        key = f"{name}-{i:04}"
        clean[key] = {"trace_id": key, "messages": turns, "latency_ms": 250}
        if name == "billing":
            clean[key]["tools"] = [
                {
                    "name": "debit",
                    "parameters": {
                        "type": "object",
                        "required": ["amount"],
                        "properties": {"amount": {"type": "integer"}},
                    },
                }
            ]
    originals = [parse_trace_record(r, i) for i, r in enumerate(clean.values())]
    original_hits = {(f.trace_id, f.rule_id) for f in scan_all_deterministic(originals)}
    records = copy.deepcopy(clean)
    expected = set()
    for i, (key, row) in enumerate(records.items()):
        if name == "SQuAD":
            row["metadata"] = {"expected_answers": [clean[key]["messages"][-1]["content"]]}
        if i % 10 == 0:
            row["messages"][-1]["content"] = " \t"
            expected.add((key, "empty_final_response"))
        elif i % 10 == 1:
            row["latency_ms"] = 90000
            expected.add((key, "latency_outlier"))
        elif i % 10 == 2 and name == "billing":
            row["messages"][3]["tool_calls"][0]["arguments"]["amount"] = 6
            expected.add((key, "arg_exceeds_prior_total"))
        elif i % 10 == 3 and name == "billing":
            row["messages"][3]["tool_calls"][0]["arguments"] = {}
            expected.add((key, "tool_args_schema_violation_debit"))
        elif i % 10 == 2 and name == "calendar":
            row["messages"][-2]["content"] = '{"error":"TimeoutError"}'
            expected.add((key, "tool_execution_error"))
        elif i % 10 == 2 and name == "SQuAD":
            # Substitute a real answer from a different question. Keep this out of the
            # structural discovery metric and measure the reference check separately.
            actual = row["messages"][-1]["content"]
            row["messages"][-1]["content"] = next(
                r["messages"][-1]["content"]
                for r in clean.values()
                if r["messages"][-1]["content"].casefold() != actual.casefold()
            )
    root.mkdir()
    path = root / "input.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in records.values()), encoding="utf-8")
    ev = AutoEval(root)
    imported = ev.import_traces(path)
    assert imported.imported_count == len(records)
    ev.discover(max_cases=len(records))
    scan = ev.store.get_latest_scan()
    hits = {(t, m.mode_id.removeprefix("mode_")) for m in scan.failure_modes for t in m.trace_ids}
    validation = ev.validate()
    baseline = ev.run()
    repaired = ev.evaluate(lambda request: clean[request["trace_id"]])
    report = baseline.compare(repaired)
    if name == "billing":
        # An omitted debit amount is a definite schema error. The *separate*
        # numeric bound is unknowable until that same record is repaired.
        omitted = {key for key, rule in expected if rule == "tool_args_schema_violation_debit"}
        unknown = {(key, "chk_arg_exceeds_prior_total") for key in omitted}
        assert {(o.trace_id, o.check_id) for o in baseline.observations if o.passed is None} == unknown
        assert {(c.trace_id, c.check_id) for c in report.changes if c.status == "inconclusive"} == unknown
        assert {c.trace_id for c in report.changes if c.status == "fixed"
                and c.check_id == "chk_tool_args_schema_violation_debit"} == omitted
        assert report.summary()["status"] == "inconclusive" and not report.unverified_checks
        assert all(o.passed is True for o in repaired.observations)
        assert report.summary()["fixed"] == len(expected)
    else:
        report.assert_no_regressions()
    remaining = {(c.trace_id, c.check_id) for c in report.changes if c.status == "still_failing"}
    assert remaining <= {(key, f"chk_{rule}") for key, rule in original_hits}, remaining
    ref_fixes = sum(c.status == "fixed" and c.check_id == "reference_match" for c in report.changes)
    if name == "SQuAD":
        expected_refs = {key for i, key in enumerate(records) if i % 10 in (0, 2)}
        assert expected_refs == {
            c.trace_id
            for c in report.changes
            if c.status == "fixed" and c.check_id == "reference_match"
        }
    # A new failure in a previously passing record must be reported even on net improvement.
    trap = next(
        o.trace_id
        for o in baseline.observations
        if o.passed and o.check_id.endswith("empty_final_response")
    )
    clean[trap]["messages"][-1]["content"] = ""
    broken = baseline.compare(ev.evaluate(lambda request: clean[request["trace_id"]]))
    assert any(c.status == "broke" and c.trace_id == trap for c in broken.changes)
    return {
        "dataset": name,
        "sampled": len(conversations),
        "eligible": len(records),
        "preexisting_signals": len(original_hits),
        "injected": len(expected),
        "found": len(hits & expected),
        "extra_signals": len(hits - original_hits - expected),
        "regression_cases": report.cases,
        "fixed_pairs": report.summary()["fixed"],
        "baseline_unknown_pairs": sum(o.passed is None for o in baseline.observations),
        "repair_comparison": report.summary()["status"],
        "source_failures_remaining": len(remaining),
        "reference_mismatches_fixed": ref_fixes,
        "substitutions_detected": sum(
            c.status == "fixed"
            and c.check_id == "reference_match"
            and int(c.trace_id[-4:]) % 10 == 2
            for c in report.changes
        ),
        "new_regression_caught": True,
        "checks": {v["check_id"]: v["status"] for v in validation},
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--count", type=int, default=100, choices=range(20, 165), metavar="20..164")
    args = parser.parse_args()
    cache = args.cache.resolve()
    cache.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as work:
        for name, conversations in datasets(cache, args.count):
            result = exercise(Path(work) / name, name, conversations)
            print(json.dumps(result), flush=True)
            assert result["found"] == result["injected"], result


if __name__ == "__main__":
    main()
