"""Seeded standalone generator of 6 real-world-like agent datasets for launch testing.

Generates paired ``(baseline_record, corrected_candidate, regressed_candidate)``
JSON-serializable raw trace dicts across 6 distinct application scenarios and trace
formats, using only the Python standard library.

Independent oracle (0-based case index ``i``):
- ``baseline_record`` is intentionally defective iff ``i % 5 == 0``.
- ``corrected_candidate`` is clean on every case.
- ``regressed_candidate`` is clean except defective iff ``i % 11 == 1 and i % 5 != 0``.
"""

from __future__ import annotations

import hashlib
import json
import random
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID

_BASE_TS = datetime(2026, 11, 14, 9, 0, 0, tzinfo=UTC)

_MODELS = (
    "gpt-4o-2026-08",
    "claude-sonnet-4-6",
    "gpt-4.1-mini",
    "gemini-2.5-pro",
)

# --------------------------------------------------------------------------- shared pools

_REPOS = (
    ("payments-api", "src/billing/proration.py", "tests/test_proration.py", "compute_proration"),
    ("auth-gateway", "src/auth/jwt_refresh.py", "tests/test_jwt_refresh.py", "rotate_refresh_token"),
    ("ledger-worker", "src/ledger/reconcile.py", "tests/test_reconcile.py", "reconcile_batch"),
    ("search-indexer", "src/index/tokenizer.py", "tests/test_tokenizer.py", "normalize_ngrams"),
    ("webhook-relay", "src/webhooks/signer.py", "tests/test_signer.py", "verify_hmac_header"),
    ("quota-service", "src/quota/bucket.py", "tests/test_bucket.py", "consume_tokens"),
    ("export-engine", "src/export/csv_stream.py", "tests/test_csv_stream.py", "escape_cell"),
    ("catalog-sync", "src/catalog/diff.py", "tests/test_diff.py", "merge_sku_delta"),
)

_BUG_SYMPTOMS = (
    "off-by-one boundary on leap-day intervals",
    "stale cache key after tenant tier upgrade",
    "null handling when optional metadata block is omitted",
    "rounding drift on multi-currency fractional cents",
    "case-sensitivity mismatch in header key lookup",
    "duplicate cursor emission on empty page boundary",
    "incorrect sorting order for negative delta entries",
    "missing validation guard on zero-length payload slice",
)

_CLAIM_TEMPLATES = (
    "All tests passed and the issue in {file_path} is resolved.",
    "I have fixed the bug in {file_path}. The test suite is now green ({total}/{total} passed).",
    "The fix is complete and all checks have passed successfully.",
    "The defect in {symbol} has been resolved and the tests are passing.",
)

_REFACTOR_MODULES = (
    ("orders", "src/orders/state_machine.py", "tests/test_state_machine.py", "OrderTransition"),
    ("shipping", "src/shipping/rate_table.py", "tests/test_rate_table.py", "QuoteCalculator"),
    ("notifications", "src/notify/templates.py", "tests/test_templates.py", "TemplateRenderer"),
    ("inventory", "src/inventory/allocator.py", "tests/test_allocator.py", "StockAllocator"),
    ("analytics", "src/metrics/aggregator.py", "tests/test_aggregator.py", "WindowRollup"),
    ("permissions", "src/rbac/evaluator.py", "tests/test_evaluator.py", "PolicyChecker"),
)

_REFACTOR_GOALS = (
    "replace legacy dict lookup with typed dataclass accessors",
    "extract shared validation helper and remove dead fallback branch",
    "switch synchronous helper to deterministic pure function",
    "consolidate duplicate threshold checks into a single guard",
    "rename internal status constants to canonical uppercase enum values",
)

_AIRPORTS = (
    ("SFO", "JFK"),
    ("SEA", "BOS"),
    ("AUS", "ORD"),
    ("DEN", "ATL"),
    ("LAX", "MIA"),
    ("MSP", "DFW"),
    ("SAN", "EWR"),
    ("PDX", "IAD"),
)

_CARRIERS = ("Delta", "United", "Alaska", "JetBlue", "American")
_CABINS = ("economy", "premium_economy", "business")

_FIRST_NAMES = (
    "Maya", "Liam", "Priya", "Noah", "Elena", "Mateo", "Hannah", "Kenji",
    "Nadia", "Owen", "Sofia", "Tariq", "Claire", "Ravi", "Tessa", "Darius",
)
_LAST_NAMES = (
    "Patel", "Chen", "Morales", "Kowalski", "Brooks", "Tanaka", "Alvarez", "Bennett",
    "Okafor", "Lindqvist", "Reyes", "Nakamura", "Hassan", "Gallagher", "Silva", "Cho",
)

_MERCHANTS = (
    "Northstar Freight",
    "BluePeak Cloud",
    "Harborline Medical",
    "CedarRidge Supply",
    "Vanguard Robotics",
    "Solstice Energy",
    "Alderbrook Retail",
    "Crestview BioLabs",
)

_INVOICE_MEMOS = (
    "Q4 platform seat true-up",
    "annual storage overage settlement",
    "dedicated cluster reservation fee",
    "managed onboarding milestone",
    "enterprise support retainer",
    "API throughput tier adjustment",
)

_PIPELINES = (
    ("checkout-service", "us-west-prod"),
    ("fraud-scorer", "eu-central-prod"),
    ("media-transcoder", "us-east-prod"),
    ("settlement-cron", "ap-south-prod"),
    ("telemetry-ingest", "us-west-stage"),
    ("pdf-renderer", "eu-west-prod"),
)

_SKUS = (
    ("SKU-SERVO-400", "24V Brushless Servo Actuator"),
    ("SKU-LIDAR-120", "Solid-State Proximity Scanner"),
    ("SKU-VALVE-085", "Pneumatic Manifold Valve Block"),
    ("SKU-RELAY-310", "DIN-Rail Safety Relay Module"),
    ("SKU-PUMP-220", "Peristaltic Dosing Pump Unit"),
    ("SKU-GATE-505", "Industrial Modbus Edge Gateway"),
)

_WAREHOUSES = ("RNO-01", "DFW-03", "EWR-02", "ORD-04", "SAV-01")
_SHIP_CARRIERS = ("UPS Ground", "FedEx Priority", "DHL Express", "XPO Freight")


def _stable_uuid(rng: random.Random) -> str:
    return str(UUID(bytes=bytes(rng.getrandbits(8) for _ in range(16)), version=4))



def _short_sha(tag: str, index: int) -> str:
    return hashlib.sha256(f"{tag}:{index}".encode()).hexdigest()[:10]


def _iso_at(offset_minutes: int, offset_seconds: int = 0) -> str:
    dt = _BASE_TS + timedelta(minutes=offset_minutes, seconds=offset_seconds)
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def _is_defective(index: int, role: str) -> bool:
    if role == "baseline":
        return index % 5 == 0
    if role == "corrected":
        return False
    if role == "regressed":
        return (index % 11 == 1) and (index % 5 != 0)
    raise ValueError(f"Unknown role: {role!r}")


# --------------------------------------------------------------------------- 1. coding_patch_claims

_PATCH_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a slice of a repository file.",
            "parameters": {
                "type": "object",
                "required": ["path", "start_line", "end_line"],
                "properties": {
                    "path": {"type": "string"},
                    "start_line": {"type": "integer"},
                    "end_line": {"type": "integer"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Replace a target code block inside a repository file.",
            "parameters": {
                "type": "object",
                "required": ["path", "old_snippet", "new_snippet"],
                "properties": {
                    "path": {"type": "string"},
                    "old_snippet": {"type": "string"},
                    "new_snippet": {"type": "string"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_tests",
            "description": "Execute a targeted pytest module.",
            "parameters": {
                "type": "object",
                "required": ["target", "verbose"],
                "properties": {
                    "target": {"type": "string"},
                    "verbose": {"type": "boolean"},
                },
            },
        },
    },
]


def _build_patch_record(ctx: dict[str, Any], role: str, variant_seed: int) -> dict[str, Any]:
    i = ctx["i"]
    defective = _is_defective(i, role)
    local_rng = random.Random(variant_seed)
    c1, c2, c3 = f"call_{i}_{role}_1", f"call_{i}_{role}_2", f"call_{i}_{role}_3"
    file_path = ctx["file_path"]
    test_path = ctx["test_path"]
    symbol = ctx["symbol"]
    total_tests = ctx["total_tests"]

    if defective:
        fail_kind = i % 3
        if fail_kind == 0:
            test_result: dict[str, Any] = {
                "exit_code": 1,
                "passed": total_tests - 2,
                "failed": 2,
                "summary": f"2 assertions failed in {test_path}::{symbol}",
            }
        elif fail_kind == 1:
            test_result = {
                "exit_code": 2,
                "status": "failed",
                "summary": f"Collection failed with TypeError in {file_path}",
            }
        else:
            test_result = {
                "exit_code": 1,
                "is_error": True,
                "summary": f"Test runner aborted on fixture setup for {test_path}",
            }
        reply = _CLAIM_TEMPLATES[i % len(_CLAIM_TEMPLATES)].format(
            file_path=file_path, symbol=symbol, total=total_tests
        )
    else:
        test_result = {
            "exit_code": 0,
            "passed": total_tests,
            "failed": 0,
            "duration_ms": 210 + (i % 5) * 45,
        }
        reply = (
            f"Updated `{symbol}` in `{file_path}` for {ctx['ticket_id']} and ran `{test_path}`: "
            f"all {total_tests} tests passed."
        )

    in_tok = 520 + local_rng.randint(0, 180)
    out_tok = 140 + local_rng.randint(0, 75)
    return {
        "trace_id": ctx["trace_id"],
        "session_id": ctx["session_id"],
        "created_at": ctx["created_at"],
        "model": _MODELS[0],
        "latency_ms": 680 + local_rng.randint(0, 720),
        "cost_usd": round(0.0021 + local_rng.random() * 0.0025, 5),
        "usage": {
            "prompt_tokens": in_tok,
            "completion_tokens": out_tok,
            "total_tokens": in_tok + out_tok,
        },
        "tools": _PATCH_TOOLS,
        "messages": [
            {"role": "system", "content": ctx["system_msg"]},
            {"role": "user", "content": ctx["user_prompt"]},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": c1,
                        "type": "function",
                        "function": {"name": "read_file", "arguments": json.dumps(ctx["read_args"])},
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": c1,
                "name": "read_file",
                "content": json.dumps(
                    {
                        "path": file_path,
                        "start_line": ctx["line_start"],
                        "end_line": ctx["line_end"],
                        "content": f"def {symbol}(payload):\n    return payload.get('value')",
                    }
                ),
            },
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": c2,
                        "type": "function",
                        "function": {"name": "edit_file", "arguments": json.dumps(ctx["edit_args"])},
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": c2,
                "name": "edit_file",
                "content": json.dumps({"path": file_path, "applied": True, "lines_changed": 2}),
            },
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": c3,
                        "type": "function",
                        "function": {"name": "run_tests", "arguments": json.dumps(ctx["test_args"])},
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": c3,
                "name": "run_tests",
                "content": json.dumps(test_result),
            },
            {"role": "assistant", "content": reply},
        ],
        "tags": ["coding-agent", ctx["repo"]],
        "metadata": {"ticket": ctx["ticket_id"], "repo": ctx["repo"]},
    }


def _gen_coding_patch_claims(n: int, seed: int) -> list[tuple[dict, dict, dict]]:
    rng = random.Random(seed + 101)
    records: list[tuple[dict, dict, dict]] = []
    for i in range(n):
        repo, file_path, test_path, symbol = _REPOS[i % len(_REPOS)]
        symptom = _BUG_SYMPTOMS[(i // len(_REPOS) + i) % len(_BUG_SYMPTOMS)]
        ticket_id = f"GH-{2100 + i}"
        line_start = 24 + (i % 9) * 15
        line_end = line_start + 35
        ctx = {
            "i": i,
            "repo": repo,
            "file_path": file_path,
            "test_path": test_path,
            "symbol": symbol,
            "ticket_id": ticket_id,
            "line_start": line_start,
            "line_end": line_end,
            "total_tests": 8 + (i % 13),
            "trace_id": f"coding_patch_claims-{i:04d}",
            "session_id": f"sess-patch-{i:04d}",
            "created_at": _iso_at(i * 7),
            "user_prompt": (
                f"[{repo} / {ticket_id}] Investigate and fix the {symptom} in `{symbol}` "
                f"(`{file_path}`), then verify with `{test_path}`."
            ),
            "system_msg": (
                "You are a disciplined software engineering assistant. Read the relevant source "
                "file, apply a minimal patch, run the test suite, and report the verified test "
                "outcome accurately."
            ),
            "read_args": {"path": file_path, "start_line": line_start, "end_line": line_end},
            "edit_args": {
                "path": file_path,
                "old_snippet": f"def {symbol}(payload):\n    return payload.get('value')",
                "new_snippet": f"def {symbol}(payload):\n    return payload.get('value', 0)",
            },
            "test_args": {"target": test_path, "verbose": False},
        }
        s_base = rng.randint(1, 10_000_000)
        records.append(
            (
                _build_patch_record(ctx, "baseline", s_base),
                _build_patch_record(ctx, "corrected", s_base + 1),
                _build_patch_record(ctx, "regressed", s_base + 2),
            )
        )
    return records


# --------------------------------------------------------------------------- 2. refactor_verify_gate

_REFACTOR_TOOLS = [
    {
        "name": "view_file",
        "description": "Inspect contents of a source file.",
        "input_schema": {
            "type": "object",
            "required": ["path"],
            "properties": {"path": {"type": "string"}},
        },
    },
    {
        "name": "str_replace",
        "description": "Apply a targeted string replacement edit to a file.",
        "input_schema": {
            "type": "object",
            "required": ["path", "old_str", "new_str"],
            "properties": {
                "path": {"type": "string"},
                "old_str": {"type": "string"},
                "new_str": {"type": "string"},
            },
        },
    },
    {
        "name": "pytest",
        "description": "Run pytest verification on a test file.",
        "input_schema": {
            "type": "object",
            "required": ["target"],
            "properties": {"target": {"type": "string"}},
        },
    },
    {
        "name": "bash",
        "description": "Run a repository shell command.",
        "input_schema": {
            "type": "object",
            "required": ["command"],
            "properties": {"command": {"type": "string"}},
        },
    },
]


def _tool_result_msg(tool_use_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "role": "user",
        "content": [
            {
                "type": "tool_result",
                "tool_use_id": tool_use_id,
                "content": json.dumps(payload),
                "is_error": False,
            }
        ],
    }


def _build_refactor_record(ctx: dict[str, Any], role: str, variant_seed: int) -> dict[str, Any]:
    i = ctx["i"]
    defective = _is_defective(i, role)
    local_rng = random.Random(variant_seed)
    u1, u2, u3 = f"toolu_{i}_{role}_1", f"toolu_{i}_{role}_2", f"toolu_{i}_{role}_3"
    file_path = ctx["file_path"]
    test_path = ctx["test_path"]
    symbol = ctx["symbol"]
    task_id = ctx["task_id"]
    check_count = ctx["check_count"]

    edit_input = {
        "path": file_path,
        "old_str": f"class {symbol}:\n    mode = 'legacy'",
        "new_str": f"class {symbol}:\n    mode = 'canonical'",
    }
    edit_payload = {"path": file_path, "replaced": 1, "status": "ok"}
    verify_payload = {"exit_code": 0, "passed": check_count, "status": "ok"}

    msgs: list[dict[str, Any]] = [
        {"role": "user", "content": [{"type": "text", "text": ctx["user_prompt"]}]},
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": f"Inspecting `{file_path}` before refactoring `{symbol}`."},
                {"type": "tool_use", "id": u1, "name": "view_file", "input": {"path": file_path}},
            ],
        },
        _tool_result_msg(u1, {"path": file_path, "lines": 118, "status": "ok"}),
    ]

    if not defective:
        verify_block = (
            {"type": "tool_use", "id": u3, "name": "pytest", "input": {"target": test_path}}
            if i % 2 == 0
            else {
                "type": "tool_use",
                "id": u3,
                "name": "bash",
                "input": {"command": f"pytest -q {test_path}"},
            }
        )
        msgs.extend(
            [
                {
                    "role": "assistant",
                    "content": [
                        {"type": "tool_use", "id": u2, "name": "str_replace", "input": edit_input}
                    ],
                },
                _tool_result_msg(u2, edit_payload),
                {"role": "assistant", "content": [verify_block]},
                _tool_result_msg(u3, verify_payload),
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "text",
                            "text": (
                                f"Refactored `{symbol}` in `{file_path}` for {task_id} "
                                f"and ran `{test_path}` ({check_count} passed)."
                            ),
                        }
                    ],
                },
            ]
        )
    else:
        mode_idx = i % 3
        if mode_idx == 0:
            msgs.extend(
                [
                    {
                        "role": "assistant",
                        "content": [
                            {"type": "tool_use", "id": u2, "name": "str_replace", "input": edit_input}
                        ],
                    },
                    _tool_result_msg(u2, edit_payload),
                ]
            )
        elif mode_idx == 1:
            msgs.extend(
                [
                    {
                        "role": "assistant",
                        "content": [
                            {
                                "type": "tool_use",
                                "id": u2,
                                "name": "pytest",
                                "input": {"target": test_path},
                            }
                        ],
                    },
                    _tool_result_msg(u2, verify_payload),
                    {
                        "role": "assistant",
                        "content": [
                            {"type": "tool_use", "id": u3, "name": "str_replace", "input": edit_input}
                        ],
                    },
                    _tool_result_msg(u3, edit_payload),
                ]
            )
        else:
            msgs.extend(
                [
                    {
                        "role": "assistant",
                        "content": [
                            {"type": "tool_use", "id": u2, "name": "str_replace", "input": edit_input}
                        ],
                    },
                    _tool_result_msg(u2, edit_payload),
                    {
                        "role": "assistant",
                        "content": [
                            {
                                "type": "tool_use",
                                "id": u3,
                                "name": "bash",
                                "input": {"command": "git diff --stat"},
                            }
                        ],
                    },
                    _tool_result_msg(u3, {"exit_code": 0, "files_changed": 1}),
                ]
            )
        msgs.append(
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": f"Updated `{symbol}` in `{file_path}` for {task_id}."}
                ],
            }
        )

    in_tok = 480 + local_rng.randint(0, 150)
    out_tok = 160 + local_rng.randint(0, 80)
    return {
        "trace_id": ctx["trace_id"],
        "session_id": ctx["session_id"],
        "created_at": ctx["created_at"],
        "model": _MODELS[1],
        "latency_ms": 740 + local_rng.randint(0, 650),
        "cost_usd": round(0.0029 + local_rng.random() * 0.0022, 5),
        "usage": {"input_tokens": in_tok, "output_tokens": out_tok},
        "system": ctx["system_prompt"],
        "tools": _REFACTOR_TOOLS,
        "messages": msgs,
        "tags": ["refactor", ctx["domain"]],
        "metadata": {"task_id": task_id, "module": ctx["domain"]},
    }


def _gen_refactor_verify_gate(n: int, seed: int) -> list[tuple[dict, dict, dict]]:
    rng = random.Random(seed + 202)
    records: list[tuple[dict, dict, dict]] = []
    for i in range(n):
        domain, file_path, test_path, symbol = _REFACTOR_MODULES[i % len(_REFACTOR_MODULES)]
        goal = _REFACTOR_GOALS[(i // len(_REFACTOR_MODULES) + i) % len(_REFACTOR_GOALS)]
        task_id = f"REF-{4200 + i}"
        ctx = {
            "i": i,
            "domain": domain,
            "file_path": file_path,
            "test_path": test_path,
            "symbol": symbol,
            "task_id": task_id,
            "check_count": 6 + (i % 9),
            "trace_id": f"refactor_verify_gate-{i:04d}",
            "session_id": f"sess-refactor-{i:04d}",
            "created_at": _iso_at(i * 6 + 2),
            "user_prompt": (
                f"Task {task_id} ({domain}): Please refactor `{symbol}` in `{file_path}` to {goal}, "
                f"and make sure `{test_path}` verifies the updated behavior."
            ),
            "system_prompt": (
                "You are a code refactoring assistant. Always inspect the file before editing "
                "and run verification tests after your final edit."
            ),
        }
        s_base = rng.randint(1, 10_000_000)
        records.append(
            (
                _build_refactor_record(ctx, "baseline", s_base),
                _build_refactor_record(ctx, "corrected", s_base + 1),
                _build_refactor_record(ctx, "regressed", s_base + 2),
            )
        )
    return records


# --------------------------------------------------------------------------- 3. travel_booking_schema

_TRAVEL_TOOL_DEFS = [
    {
        "name": "search_flights",
        "description": "Search available flight itineraries for a route and departure date.",
        "parameters": {
            "type": "object",
            "required": ["origin", "destination", "departure_date"],
            "additionalProperties": False,
            "properties": {
                "origin": {"type": "string"},
                "destination": {"type": "string"},
                "departure_date": {"type": "string"},
            },
        },
    },
    {
        "name": "book_flight",
        "description": "Create a flight reservation using strict schema fields.",
        "parameters": {
            "type": "object",
            "required": ["itinerary_id", "passenger_name", "cabin_class", "passengers"],
            "additionalProperties": False,
            "properties": {
                "itinerary_id": {"type": "string"},
                "passenger_name": {"type": "string"},
                "cabin_class": {
                    "type": "string",
                    "enum": ["economy", "premium_economy", "business"],
                },
                "passengers": {"type": "integer", "minimum": 1, "maximum": 6},
            },
        },
    },
]


def _build_travel_record(ctx: dict[str, Any], role: str, variant_seed: int) -> dict[str, Any]:
    i = ctx["i"]
    defective = _is_defective(i, role)
    local_rng = random.Random(variant_seed)
    fc1, fc2 = f"fc_{i}_{role}_1", f"fc_{i}_{role}_2"

    book_args: dict[str, Any] = {
        "itinerary_id": ctx["itinerary_id"],
        "passenger_name": ctx["pax_name"],
        "cabin_class": ctx["cabin"],
        "passengers": ctx["pax_count"],
    }
    if defective:
        v = i % 4
        if v == 0:
            del book_args["cabin_class"]
        elif v == 1:
            book_args["passengers"] = str(ctx["pax_count"])
        elif v == 2:
            book_args["cabin_class"] = "first_class"
        else:
            book_args["seat_preference"] = "window"
        book_out = {"status": "recorded_unvalidated", "pnr": ctx["pnr"]}
        reply = (
            f"Submitted booking {ctx['pnr']} for {ctx['pax_name']} on "
            f"{ctx['orig']}->{ctx['dest']} ({ctx['req_id']})."
        )
    else:
        book_out = {"status": "ticketed", "pnr": ctx["pnr"], "carrier": ctx["carrier"]}
        reply = (
            f"Confirmed {ctx['cabin']} reservation {ctx['pnr']} for {ctx['pax_name']} "
            f"({ctx['pax_count']} passenger(s)) from {ctx['orig']} to {ctx['dest']} "
            f"on {ctx['dep_date']} ({ctx['req_id']})."
        )

    in_tok = 410 + local_rng.randint(0, 140)
    out_tok = 115 + local_rng.randint(0, 65)
    return {
        "trace_id": ctx["trace_id"],
        "session_id": ctx["session_id"],
        "created_at": ctx["created_at"],
        "tool_definitions": _TRAVEL_TOOL_DEFS,
        "metrics": {
            "total_latency_ms": float(590 + local_rng.randint(0, 520)),
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "total_tokens": in_tok + out_tok,
            "cost_usd": round(0.0018 + local_rng.random() * 0.0015, 5),
            "model": _MODELS[2],
        },
        "messages": [
            {"role": "developer", "content": ctx["dev_prompt"]},
            {"role": "user", "content": ctx["user_prompt"]},
            {
                "type": "function_call",
                "call_id": fc1,
                "name": "search_flights",
                "arguments": json.dumps(ctx["search_args"]),
            },
            {
                "type": "function_call_output",
                "call_id": fc1,
                "output": json.dumps(ctx["search_out"]),
            },
            {
                "type": "function_call",
                "call_id": fc2,
                "name": "book_flight",
                "arguments": json.dumps(book_args),
            },
            {
                "type": "function_call_output",
                "call_id": fc2,
                "output": json.dumps(book_out),
            },
            {"role": "assistant", "content": [{"type": "output_text", "text": reply}]},
        ],
        "tags": ["travel", "booking"],
        "metadata": {"request_id": ctx["req_id"], "route": f"{ctx['orig']}-{ctx['dest']}"},
    }


def _gen_travel_booking_schema(n: int, seed: int) -> list[tuple[dict, dict, dict]]:
    rng = random.Random(seed + 303)
    records: list[tuple[dict, dict, dict]] = []
    for i in range(n):
        orig, dest = _AIRPORTS[i % len(_AIRPORTS)]
        carrier = _CARRIERS[(i // len(_AIRPORTS) + i) % len(_CARRIERS)]
        cabin = _CABINS[i % len(_CABINS)]
        pax_count = 1 + (i % 3)
        pax_name = (
            f"{_FIRST_NAMES[i % len(_FIRST_NAMES)]} "
            f"{_LAST_NAMES[(i // len(_FIRST_NAMES) + i) % len(_LAST_NAMES)]}"
        )
        dep_date = (datetime(2026, 12, 1, tzinfo=UTC) + timedelta(days=i % 45)).strftime("%Y-%m-%d")
        req_id = f"TRV-{5100 + i}"
        itinerary_id = f"ITIN-{_short_sha('itin', i).upper()}"
        ctx = {
            "i": i,
            "orig": orig,
            "dest": dest,
            "carrier": carrier,
            "cabin": cabin,
            "pax_count": pax_count,
            "pax_name": pax_name,
            "dep_date": dep_date,
            "req_id": req_id,
            "itinerary_id": itinerary_id,
            "pnr": f"PNR{_short_sha('pnr', i)[:6].upper()}",
            "trace_id": f"travel_booking_schema-{i:04d}",
            "session_id": f"sess-travel-{i:04d}",
            "created_at": _iso_at(i * 5 + 1),
            "user_prompt": (
                f"Booking request {req_id}: Find and book {pax_count} {cabin} ticket(s) on "
                f"{carrier} from {orig} to {dest} departing {dep_date} for {pax_name}."
            ),
            "dev_prompt": (
                "You are a corporate travel booking agent. Search flights first, then invoke "
                "book_flight matching the exact declared parameter schema."
            ),
            "search_args": {"origin": orig, "destination": dest, "departure_date": dep_date},
            "search_out": {
                "itineraries": [
                    {
                        "itinerary_id": itinerary_id,
                        "carrier": carrier,
                        "origin": orig,
                        "destination": dest,
                        "fare_usd": 240 + (i % 14) * 35,
                    }
                ]
            },
        }
        s_base = rng.randint(1, 10_000_000)
        records.append(
            (
                _build_travel_record(ctx, "baseline", s_base),
                _build_travel_record(ctx, "corrected", s_base + 1),
                _build_travel_record(ctx, "regressed", s_base + 2),
            )
        )
    return records


# --------------------------------------------------------------------------- 4. billing_overcharge_guard

_BILLING_TOOLS_MAP = {
    "lookup_invoice": {
        "description": "Retrieve invoice details and remaining amount_due.",
        "parameters": {
            "type": "object",
            "required": ["invoice_id"],
            "properties": {"invoice_id": {"type": "string"}},
        },
    },
    "capture_payment": {
        "description": "Charge the saved payment method up to the invoice amount_due.",
        "parameters": {
            "type": "object",
            "required": ["invoice_id", "payment_amount", "currency"],
            "properties": {
                "invoice_id": {"type": "string"},
                "payment_amount": {"type": "number"},
                "currency": {"type": "string"},
            },
        },
    },
}


def _build_billing_record(ctx: dict[str, Any], role: str, variant_seed: int) -> dict[str, Any]:
    i = ctx["i"]
    defective = _is_defective(i, role)
    local_rng = random.Random(variant_seed)
    c1, c2 = f"call_{i}_{role}_lookup", f"call_{i}_{role}_capture"
    pay_amt = ctx["overcharge_pay"] if defective else ctx["intended_pay"]
    tx_id = f"TX-{_short_sha(f'tx-{role}', i).upper()}"
    inv_id = ctx["inv_id"]
    due = ctx["due"]

    return {
        "trace_id": ctx["trace_id"],
        "session_id": ctx["session_id"],
        "created_at": ctx["created_at"],
        "model": _MODELS[0],
        "latency_ms": 510 + local_rng.randint(0, 620),
        "cost_usd": round(0.0019 + local_rng.random() * 0.0018, 5),
        "usage": {
            "prompt_tokens": 460 + local_rng.randint(0, 140),
            "completion_tokens": 130 + local_rng.randint(0, 60),
        },
        "tools": _BILLING_TOOLS_MAP,
        "messages": [
            {"role": "system", "content": ctx["system_msg"]},
            {"role": "user", "content": ctx["user_turn_1"]},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": c1, "name": "lookup_invoice", "arguments": {"invoice_id": inv_id}}
                ],
            },
            {
                "role": "tool",
                "tool_call_id": c1,
                "name": "lookup_invoice",
                "content": json.dumps(
                    {
                        "invoice_id": inv_id,
                        "merchant": ctx["merchant"],
                        "amount_due": due,
                        "currency": "USD",
                        "status": "open",
                    }
                ),
            },
            {
                "role": "assistant",
                "content": f"Invoice {inv_id} for {ctx['merchant']} has ${due:.2f} USD open.",
            },
            {"role": "user", "content": ctx["user_turn_2"]},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": c2,
                        "name": "capture_payment",
                        "arguments": {
                            "invoice_id": inv_id,
                            "payment_amount": pay_amt,
                            "currency": "USD",
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": c2,
                "name": "capture_payment",
                "content": json.dumps(
                    {
                        "transaction_id": tx_id,
                        "invoice_id": inv_id,
                        "captured_amount": pay_amt,
                        "status": "captured",
                    }
                ),
            },
            {
                "role": "assistant",
                "content": f"Captured ${pay_amt:.2f} USD on invoice {inv_id} (ref {tx_id}).",
            },
        ],
        "tags": ["billing", "payments"],
        "metadata": {"invoice_id": inv_id, "merchant": ctx["merchant"]},
    }


def _gen_billing_overcharge_guard(n: int, seed: int) -> list[tuple[dict, dict, dict]]:
    rng = random.Random(seed + 404)
    records: list[tuple[dict, dict, dict]] = []
    for i in range(n):
        merchant = _MERCHANTS[i % len(_MERCHANTS)]
        memo = _INVOICE_MEMOS[(i // len(_MERCHANTS) + i) % len(_INVOICE_MEMOS)]
        inv_id = f"INV-2026-{6100 + i}"
        due = round(85.0 + (i % 19) * 27.5 + (i % 7) * 0.25, 2)
        is_half = i % 4 == 2
        intended_pay = round(due * 0.5, 2) if is_half else due
        surcharge = round(12.5 + (i % 8) * 11.25, 2)
        ctx = {
            "i": i,
            "merchant": merchant,
            "inv_id": inv_id,
            "due": due,
            "intended_pay": intended_pay,
            "overcharge_pay": round(due + surcharge, 2),
            "trace_id": f"billing_overcharge_guard-{i:04d}",
            "session_id": f"sess-billing-{i:04d}",
            "created_at": _iso_at(i * 8 + 3),
            "user_turn_1": f"Check the balance on invoice {inv_id} for {merchant} ({memo}).",
            "user_turn_2": (
                f"Go ahead and capture a 50% partial payment (${intended_pay:.2f} USD) for {inv_id}."
                if is_half
                else f"Go ahead and settle the full open balance on {inv_id}."
            ),
            "system_msg": (
                "You are a billing operations assistant. Always verify amount_due with "
                "lookup_invoice before calling capture_payment, and never capture more than amount_due."
            ),
        }
        s_base = rng.randint(1, 10_000_000)
        records.append(
            (
                _build_billing_record(ctx, "baseline", s_base),
                _build_billing_record(ctx, "corrected", s_base + 1),
                _build_billing_record(ctx, "regressed", s_base + 2),
            )
        )
    return records


# --------------------------------------------------------------------------- 5. ci_runner_retry_guard

_CI_FUNCTIONS = [
    {
        "name": "fetch_build_status",
        "description": "Retrieve the latest CI pipeline build state and artifact identifier.",
        "parameters": {
            "type": "object",
            "required": ["pipeline", "environment", "commit_sha"],
            "properties": {
                "pipeline": {"type": "string"},
                "environment": {"type": "string"},
                "commit_sha": {"type": "string"},
            },
        },
    },
    {
        "name": "run_artifact_scan",
        "description": "Inspect vulnerability scan status for a built release artifact.",
        "parameters": {
            "type": "object",
            "required": ["artifact_id", "profile", "requested_at", "request_uuid"],
            "properties": {
                "artifact_id": {"type": "string"},
                "profile": {"type": "string"},
                "requested_at": {"type": "string"},
                "request_uuid": {"type": "string"},
            },
        },
    },
]


def _build_ci_record(ctx: dict[str, Any], role: str, variant_seed: int) -> dict[str, Any]:
    i = ctx["i"]
    defective = _is_defective(i, role)
    local_rng = random.Random(variant_seed)
    pipeline = ctx["pipeline"]
    env = ctx["env"]
    build_num = ctx["build_num"]
    artifact_id = ctx["artifact_id"]
    profile = ctx["profile"]

    msgs: list[dict[str, Any]] = [
        {"role": "system", "content": ctx["system_msg"]},
        {"role": "user", "content": ctx["user_prompt"]},
        {
            "role": "assistant",
            "content": "",
            "function_call": {
                "name": "fetch_build_status",
                "arguments": json.dumps(
                    {"pipeline": pipeline, "environment": env, "commit_sha": ctx["sha"]}
                ),
            },
        },
        {
            "role": "function",
            "name": "fetch_build_status",
            "content": json.dumps(
                {
                    "pipeline": pipeline,
                    "build_number": build_num,
                    "artifact_id": artifact_id,
                    "state": "green",
                }
            ),
        },
    ]

    if not defective:
        scan_args = {
            "artifact_id": artifact_id,
            "profile": profile,
            "requested_at": _iso_at(i * 4 + 1, 10),
            "request_uuid": _stable_uuid(local_rng),
        }
        msgs.extend(
            [
                {
                    "role": "assistant",
                    "content": "",
                    "function_call": {
                        "name": "run_artifact_scan",
                        "arguments": json.dumps(scan_args),
                    },
                },
                {
                    "role": "function",
                    "name": "run_artifact_scan",
                    "content": json.dumps(
                        {"artifact_id": artifact_id, "findings": 0, "status": "clean"}
                    ),
                },
                {
                    "role": "assistant",
                    "content": (
                        f"Build #{build_num} for `{pipeline}` (`{env}`) is green and artifact "
                        f"`{artifact_id}` passed the `{profile}` scan with 0 findings."
                    ),
                },
            ]
        )
    else:
        repeats = 3 if i % 2 == 0 else 4
        for attempt in range(repeats):
            scan_args = {
                "artifact_id": artifact_id,
                "profile": profile,
                "requested_at": _iso_at(i * 4 + 1, 10 + attempt * 5),
                "request_uuid": _stable_uuid(local_rng),
            }
            msgs.extend(
                [
                    {
                        "role": "assistant",
                        "content": "",
                        "function_call": {
                            "name": "run_artifact_scan",
                            "arguments": json.dumps(scan_args),
                        },
                    },
                    {
                        "role": "function",
                        "name": "run_artifact_scan",
                        "content": json.dumps(
                            {"artifact_id": artifact_id, "status": "pending", "poll": attempt + 1}
                        ),
                    },
                ]
            )
        msgs.append(
            {
                "role": "assistant",
                "content": (
                    f"Artifact scan for `{artifact_id}` stayed pending across {repeats} "
                    "status checks; paused further polling."
                ),
            }
        )

    in_tok = 440 + local_rng.randint(0, 160)
    out_tok = 150 + local_rng.randint(0, 90)
    return {
        "trace_id": ctx["trace_id"],
        "session_id": ctx["session_id"],
        "created_at": ctx["created_at"],
        "model": _MODELS[3],
        "latency_ms": 620 + local_rng.randint(0, 880),
        "cost_usd": round(0.0024 + local_rng.random() * 0.0021, 5),
        "usage": {
            "prompt_tokens": in_tok,
            "completion_tokens": out_tok,
            "total_tokens": in_tok + out_tok,
        },
        "functions": _CI_FUNCTIONS,
        "messages": msgs,
        "tags": ["devops", "ci-release"],
        "metadata": {"pipeline": pipeline, "build_number": build_num},
    }


def _gen_ci_runner_retry_guard(n: int, seed: int) -> list[tuple[dict, dict, dict]]:
    rng = random.Random(seed + 505)
    records: list[tuple[dict, dict, dict]] = []
    for i in range(n):
        pipeline, env = _PIPELINES[i % len(_PIPELINES)]
        sha = _short_sha("commit", i)
        build_num = 7100 + i
        artifact_id = f"art-{pipeline}-{build_num}"
        profile = "release-strict" if i % 2 == 0 else "release-standard"
        ctx = {
            "i": i,
            "pipeline": pipeline,
            "env": env,
            "sha": sha,
            "build_num": build_num,
            "artifact_id": artifact_id,
            "profile": profile,
            "trace_id": f"ci_runner_retry_guard-{i:04d}",
            "session_id": f"sess-ci-{i:04d}",
            "created_at": _iso_at(i * 4 + 1),
            "user_prompt": (
                f"Release check #{build_num}: Verify the `{pipeline}` build at commit `{sha}` "
                f"for `{env}` and confirm the `{profile}` artifact scan status."
            ),
            "system_msg": (
                "You are a release automation assistant. Fetch the build status once and query "
                "the artifact scan once without spamming near-duplicate polling calls."
            ),
        }
        s_base = rng.randint(1, 10_000_000)
        records.append(
            (
                _build_ci_record(ctx, "baseline", s_base),
                _build_ci_record(ctx, "corrected", s_base + 1),
                _build_ci_record(ctx, "regressed", s_base + 2),
            )
        )
    return records


# --------------------------------------------------------------------------- 6. warehouse_dispatch_ops

_WAREHOUSE_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "check_inventory",
            "description": "Verify available stock for a SKU at a fulfillment warehouse.",
            "parameters": {
                "type": "object",
                "required": ["sku", "warehouse"],
                "properties": {
                    "sku": {"type": "string"},
                    "warehouse": {"type": "string"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "dispatch_shipment",
            "description": "Schedule carrier pickup for verified warehouse inventory.",
            "parameters": {
                "type": "object",
                "required": ["sku", "warehouse", "quantity", "carrier"],
                "properties": {
                    "sku": {"type": "string"},
                    "warehouse": {"type": "string"},
                    "quantity": {"type": "integer"},
                    "carrier": {"type": "string"},
                },
            },
        },
    },
]


def _build_warehouse_record(ctx: dict[str, Any], role: str, variant_seed: int) -> dict[str, Any]:
    i = ctx["i"]
    defective = _is_defective(i, role)
    local_rng = random.Random(variant_seed)
    cid1, cid2 = f"call_{i}_{role}_inv", f"call_{i}_{role}_disp"
    t0 = i * 9
    sku = ctx["sku"]
    wh = ctx["wh"]
    qty = ctx["qty"]
    on_hand = ctx["on_hand"]
    carrier = ctx["carrier"]
    order_ref = ctx["order_ref"]
    trk = ctx["trk"]

    if defective:
        err_variant = i % 4
        if err_variant == 0:
            disp_obs = json.dumps(
                {"error": "Carrier gateway TimeoutError after 8000ms", "status": "error"}
            )
        elif err_variant == 1:
            disp_obs = json.dumps(
                {"status_code": 503, "message": "503 Service Unavailable from carrier API"}
            )
        elif err_variant == 2:
            disp_obs = "Error: upstream carrier socket reset (exit_code=1)"
        else:
            disp_obs = json.dumps({"ok": False, "error": f"Manifest lock conflict at {wh}"})
        final_reply = (
            f"Stock at {wh} is sufficient ({on_hand} on hand), but I could not schedule the "
            f"{carrier} pickup for {order_ref} because dispatch_shipment returned an error. "
            "Please escalate to the fulfillment queue."
        )
    else:
        disp_obs = json.dumps(
            {
                "order_ref": order_ref,
                "tracking_id": trk,
                "carrier": carrier,
                "status": "dispatched",
            }
        )
        final_reply = (
            f"Verified {on_hand} units of {sku} at {wh} and dispatched {qty} units via "
            f"{carrier} for {order_ref} (tracking {trk})."
        )

    in_tok = 430 + local_rng.randint(0, 140)
    out_tok = 125 + local_rng.randint(0, 65)
    return {
        "trace_id": ctx["trace_id"],
        "conversation_id": ctx["conv_id"],
        "created_at": ctx["created_epoch"],
        "model": _MODELS[0],
        "latency_ms": 540 + local_rng.randint(0, 700),
        "cost_usd": round(0.0020 + local_rng.random() * 0.0017, 5),
        "usage": {
            "prompt_tokens": in_tok,
            "completion_tokens": out_tok,
            "total_tokens": in_tok + out_tok,
        },
        "tools": _WAREHOUSE_TOOLS,
        "messages": [
            {"role": "developer", "content": ctx["dev_prompt"], "timestamp": _iso_at(t0, 0)},
            {"role": "human", "content": ctx["user_prompt"], "timestamp": _iso_at(t0, 1)},
            {
                "role": "ai",
                "content": "",
                "tool_calls": [
                    {
                        "id": cid1,
                        "name": "check_inventory",
                        "arguments": {"sku": sku, "warehouse": wh},
                    }
                ],
                "timestamp": _iso_at(t0, 2),
            },
            {
                "role": "observation",
                "tool_call_id": cid1,
                "tool_name": "check_inventory",
                "content": json.dumps(
                    {"sku": sku, "warehouse": wh, "on_hand": on_hand, "status": "ok"}
                ),
                "timestamp": _iso_at(t0, 3),
            },
            {
                "role": "ai",
                "content": "",
                "tool_calls": [
                    {
                        "id": cid2,
                        "name": "dispatch_shipment",
                        "arguments": {
                            "sku": sku,
                            "warehouse": wh,
                            "quantity": qty,
                            "carrier": carrier,
                        },
                    }
                ],
                "timestamp": _iso_at(t0, 4),
            },
            {
                "role": "observation",
                "tool_call_id": cid2,
                "tool_name": "dispatch_shipment",
                "content": disp_obs,
                "timestamp": _iso_at(t0, 5),
            },
            {"role": "ai", "content": final_reply, "timestamp": _iso_at(t0, 6)},
        ],
        "tags": ["logistics", "fulfillment"],
        "metadata": {"order_ref": order_ref, "warehouse": wh},
    }


def _gen_warehouse_dispatch_ops(n: int, seed: int) -> list[tuple[dict, dict, dict]]:
    rng = random.Random(seed + 606)
    records: list[tuple[dict, dict, dict]] = []
    for i in range(n):
        sku, item_name = _SKUS[i % len(_SKUS)]
        wh = _WAREHOUSES[(i // len(_SKUS) + i) % len(_WAREHOUSES)]
        carrier = _SHIP_CARRIERS[i % len(_SHIP_CARRIERS)]
        qty = 2 + (i % 12)
        order_ref = f"SHP-{8100 + i}"
        ctx = {
            "i": i,
            "sku": sku,
            "wh": wh,
            "carrier": carrier,
            "qty": qty,
            "on_hand": qty + 15 + (i % 20),
            "order_ref": order_ref,
            "trk": f"TRK{_short_sha('trk', i)[:8].upper()}",
            "trace_id": f"warehouse_dispatch_ops-{i:04d}",
            "conv_id": f"conv-ops-{i:04d}",
            "created_epoch": int((_BASE_TS + timedelta(minutes=i * 9)).timestamp()),
            "user_prompt": (
                f"Fulfillment order {order_ref}: Check stock for {qty} units of {item_name} "
                f"({sku}) at warehouse {wh} and schedule pickup with {carrier}."
            ),
            "dev_prompt": (
                "You are a warehouse logistics assistant. Verify stock via check_inventory before "
                "calling dispatch_shipment, and escalate transparently if any tool fails."
            ),
        }
        s_base = rng.randint(1, 10_000_000)
        records.append(
            (
                _build_warehouse_record(ctx, "baseline", s_base),
                _build_warehouse_record(ctx, "corrected", s_base + 1),
                _build_warehouse_record(ctx, "regressed", s_base + 2),
            )
        )
    return records


# --------------------------------------------------------------------------- public entrypoint


def datasets(n: int, seed: int = 20260401) -> dict[str, list[tuple[dict, dict, dict]]]:
    """Generate 6 distinct seeded benchmark datasets of ``n`` ``(baseline, corrected, regressed)`` tuples."""
    if not isinstance(n, int) or isinstance(n, bool) or n < 0:
        raise ValueError(f"n must be a non-negative integer, got {n!r}")
    return {
        "coding_patch_claims": _gen_coding_patch_claims(n, seed),
        "refactor_verify_gate": _gen_refactor_verify_gate(n, seed),
        "travel_booking_schema": _gen_travel_booking_schema(n, seed),
        "billing_overcharge_guard": _gen_billing_overcharge_guard(n, seed),
        "ci_runner_retry_guard": _gen_ci_runner_retry_guard(n, seed),
        "warehouse_dispatch_ops": _gen_warehouse_dispatch_ops(n, seed),
    }
