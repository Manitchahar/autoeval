"""Offline acceptance test with independent per-trace answers, repairs and regressions."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import launch_text
import launch_tools

from autoeval import AutoEval, suite_lock


def _write(path, records):
    with path.open("w", encoding="utf-8") as stream:
        for row in records:
            print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=stream)


def _verify(name, run, expected_ids, expected_failures):
    actual_ids = {o.trace_id for o in run.observations}
    failures = {o.trace_id for o in run.observations if o.passed is False}
    unknown = {o.trace_id for o in run.observations if o.passed is None}
    if (
        actual_ids != expected_ids
        or failures != expected_failures
        or unknown
        or run.unverified_checks
    ):
        raise AssertionError(
            {
                "run": name,
                "coverage_difference": sorted(actual_ids ^ expected_ids)[:10],
                "missed": sorted(expected_failures - failures)[:10],
                "false_alarms": sorted(failures - expected_failures)[:10],
                "inconclusive": sorted(unknown)[:10],
                "unverified": run.unverified_checks,
            }
        )


def exercise(job):
    name, triples, n = job
    source, clean, patch = zip(*triples, strict=True)
    ids = [row["trace_id"] for row in source]
    expected = set(ids)
    if len(expected) != n or any(
        [row["trace_id"] for row in rows] != ids for rows in (clean, patch)
    ):
        raise ValueError(f"{name}: missing, duplicate or misaligned trace IDs")
    original_errors = set(ids[::5])
    regressions = set(ids[1::11]) - original_errors
    if not regressions or len(regressions) >= len(original_errors):
        raise ValueError(
            "Choose a larger sample to demonstrate a net improvement with a regression."
        )
    with TemporaryDirectory(prefix="autoeval-launch-") as tmp:
        root = Path(tmp)
        for label, rows in (("source", source), ("clean", clean), ("patch", patch)):
            _write(root / f"{label}.jsonl", rows)
        ev = AutoEval(root)
        imported = ev.import_traces("source.jsonl")
        if imported.imported_count != n:
            raise AssertionError((name, imported))
        ev.discover(max_cases=n)
        suite_lock.write_lock(root)
        validation = ev.validate()
        if not validation or any(c["status"] != "validated" for c in validation):
            raise AssertionError((name, validation))
        ev.run(save="base")
        ev.evaluate("patch.jsonl", save="patch")
        ev.evaluate("clean.jsonl", save="clean")
        # Re-open on disk as a second coding agent would.
        reader = AutoEval(root)
        if suite_lock.verify_lock(root):
            raise AssertionError(f"{name}: frozen inputs changed while measuring")
        base = reader.load("base")
        _verify(f"{name}/base", base, expected, original_errors)
        for run_name, errors in (("patch", regressions), ("clean", set())):
            candidate = reader.load(run_name)
            _verify(f"{name}/{run_name}", candidate, expected, errors)
            diff = base.compare(candidate)
            fixed = {c.trace_id for c in diff.changes if c.status == "fixed"}
            broke = {c.trace_id for c in diff.changes if c.status == "broke"}
            status = "regression" if errors else "passed"
            if fixed != original_errors or broke != errors or diff.summary()["status"] != status:
                raise AssertionError((name, run_name, diff.summary()))
        return {
            "dataset": name,
            "cases": n,
            "checks": [c["check_id"] for c in validation],
            "comparisons_per_run": len(base.observations),
            "baseline_defects": len(original_errors),
            "new_regressions": len(regressions),
            "clean_passes": n,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=300)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.count < 20 or args.workers < 1:
        parser.error("Use at least 20 cases per dataset and one or more workers.")
    jobs = [
        (name, rows, args.count)
        for gen in (launch_text, launch_tools)
        for name, rows in gen.datasets(args.count).items()
    ]
    if len(jobs) != 12 or len({name for name, _, _ in jobs}) != 12:
        raise ValueError("Expected twelve distinct datasets.")
    with ProcessPoolExecutor(max_workers=args.workers) as workers:
        results = []
        for result in workers.map(exercise, jobs):
            print(json.dumps(result), flush=True)
            results.append(result)
    print(
        json.dumps(
            {
                key: sum(r[key] for r in results)
                for key in (
                    "cases",
                    "baseline_defects",
                    "new_regressions",
                    "clean_passes",
                    "comparisons_per_run",
                )
            }
        )
    )


if __name__ == "__main__":
    main()
