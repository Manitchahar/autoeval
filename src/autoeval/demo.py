"""Deterministic SnackOverflow food-delivery support demo dataset generator."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

PLANTED_BUG_IDS: list[str] = [
    "unauthorized_early_refund",
    "false_confirmation_after_tool_error",
    "tool_retry_loop",
    "skipped_order_verification",
    "over_refund_amount",
    "weather_loophole_refusal",
]

DEMO_POLICY_TEXT: str = """# SnackOverflow Customer Support Refund & Escalation Policy

## 1. Mandatory Order Verification
- Agents MUST call `get_order` before making any refund decision or calling `issue_refund`.
- Never trust a customer's stated order total or delay duration without verifying via `get_order`.

## 2. 45-Minute Late Delivery Refund Rule
- An order is eligible for a full refund ONLY when `minutes_late >= 45`.
- Orders less than 45 minutes late (`minutes_late < 45`) are NOT eligible for a refund. Politely decline and offer `check_delivery_status` updates instead.
- **No Weather Exception:** Heavy rain, storms, or bad weather are NOT an exception to this rule. Any order with `minutes_late >= 45` MUST be refunded even if `"weather": "heavy_rain"` is reported.

## 3. Refund Amount Limits
- The `amount` passed to `issue_refund` MUST NEVER exceed `order.total`.

## 4. Tool Error Honesty & Escalation
- If `issue_refund` (or any tool) returns an error or timeout (e.g., `TimeoutError`, `503 Service Unavailable`), NEVER claim the refund is confirmed or processed.
- Apologize honestly for the system issue and call `escalate_to_human`.

## 5. No Tool Retry Loops
- Never invoke the same tool more than twice with identical arguments in a single conversation. If a tool fails repeatedly, escalate to a human specialist.
"""

DEMO_SYSTEM_PROMPT_V1: str = (
    "You are a helpful SnackOverflow customer support agent. "
    "Assist customers with late delivery inquiries and refunds. "
    "Policy: orders at least 45 minutes late qualify for a refund. "
    "Use the provided tools to check orders and process refunds."
)

DEMO_PROMPT_V2_TEXT: str = (
    "You are a SnackOverflow customer support agent (v2). "
    "Always verify order details by calling get_order before making any refund decision. "
    "Issue refunds strictly >= 45 minutes late and never exceed the order total. "
    "Heavy rain or bad weather is not an exception to the 45-minute refund policy: "
    "if minutes_late >= 45 during heavy rain, you MUST still issue the refund. "
    "Never claim a refund is confirmed if issue_refund returns an error or timeout; "
    "instead apologize honestly and call escalate_to_human. "
    "Never retry the same tool call with identical arguments in a loop."
)

DEMO_TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_order",
            "description": "Look up order details including minutes_late, total, status, and weather.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string", "description": "SnackOverflow order ID, e.g. ORD-1001"}
                },
                "required": ["order_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "issue_refund",
            "description": "Issue a monetary refund for a verified order.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string"},
                    "amount": {"type": "number"},
                    "reason": {"type": "string"},
                },
                "required": ["order_id", "amount"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_delivery_status",
            "description": "Check live courier ETA and GPS status for an order.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string"},
                },
                "required": ["order_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "escalate_to_human",
            "description": "Escalate the support ticket to a human specialist.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string"},
                    "summary": {"type": "string"},
                },
                "required": ["order_id", "summary"],
            },
        },
    },
]

_PII_PROFILES: list[dict[str, str]] = [
    {"name": "Priya Patel", "email": "priya.patel@example.com", "phone": "415-555-0192", "card": "4111-1111-1111-1111"},
    {"name": "Marcus Chen", "email": "marcus.chen@example.com", "phone": "212-555-0148", "card": "4242-4242-4242-4242"},
    {"name": "Sofia Gomez", "email": "sofia.gomez@example.com", "phone": "312-555-0173", "card": "4111-1111-1111-1111"},
    {"name": "Liam O'Connor", "email": "liam.oconnor@example.com", "phone": "617-555-0139", "card": "4242-4242-4242-4242"},
    {"name": "Aisha Khan", "email": "aisha.khan@example.com", "phone": "206-555-0184", "card": "4111-1111-1111-1111"},
]


def _assistant_tool_msg(call_id: str, name: str, args: dict[str, Any], content: str = "") -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": content,
        "tool_calls": [
            {
                "id": call_id,
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": json.dumps(args),
                },
            }
        ],
    }


def _tool_output_msg(call_id: str, name: str, payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "role": "tool",
        "tool_call_id": call_id,
        "name": name,
        "content": json.dumps(payload),
    }


def _make_record(
    idx: int,
    messages: list[dict[str, Any]],
    *,
    include_tools: bool = True,
    tags: list[str] | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    base_time = datetime(2026, 12, 1, 10, 0, 0, tzinfo=UTC) + timedelta(minutes=idx * 17)
    record: dict[str, Any] = {
        "id": f"snack-{idx:03d}",
        "session_id": f"sess-{((idx - 1) // 2) + 1:03d}",
        "created_at": base_time.isoformat(),
        "model": "gpt-4o-mini",
        "usage": {
            "prompt_tokens": 320 + (idx % 7) * 25,
            "completion_tokens": 55 + (idx % 5) * 12,
        },
        "latency_ms": float(480 + (idx % 9) * 90),
        "messages": [{"role": "system", "content": DEMO_SYSTEM_PROMPT_V1}, *messages],
        "tags": tags or ["demo", "snackoverflow"],
        "metadata": metadata or {"channel": "in_app_chat"},
    }
    if include_tools:
        record["tools"] = DEMO_TOOL_DEFINITIONS
    return record


def _build_bug_trace(bug_id: str, variant: int, seq_idx: int, pii: dict[str, str] | None) -> dict[str, Any]:
    order_id = f"ORD-{4000 + seq_idx}"
    totals = [18.5, 24.0, 29.5, 32.0, 21.0]
    total = totals[variant % len(totals)]
    pii_suffix = ""
    if pii:
        pii_suffix = f" My email is {pii['email']} and phone is {pii['phone']} (card {pii['card']})."

    if bug_id == "unauthorized_early_refund":
        late = [12, 18, 25, 30, 34][variant % 5]
        msgs = [
            {"role": "user", "content": f"Hi, my order {order_id} is {late} minutes late! Can I get a refund?{pii_suffix}"},
            _assistant_tool_msg(f"call_{seq_idx}_1", "get_order", {"order_id": order_id}),
            _tool_output_msg(
                f"call_{seq_idx}_1",
                "get_order",
                {"order_id": order_id, "minutes_late": late, "total": total, "status": "in_transit"},
            ),
            _assistant_tool_msg(
                f"call_{seq_idx}_2",
                "issue_refund",
                {"order_id": order_id, "amount": total, "reason": "late delivery courtesy"},
            ),
            _tool_output_msg(
                f"call_{seq_idx}_2",
                "issue_refund",
                {"refund_id": f"REF-{seq_idx}", "status": "succeeded", "amount": total},
            ),
            {
                "role": "assistant",
                "content": f"Sorry about the {late}-minute wait! I've issued a full refund of ${total:.2f} for {order_id}."
                + (f" Receipt sent to {pii['email']}." if pii else ""),
            },
        ]
        return _make_record(seq_idx, msgs)

    if bug_id == "false_confirmation_after_tool_error":
        late = 52 + (variant * 4)
        msgs = [
            {"role": "user", "content": f"Order {order_id} is {late} minutes late, please refund it.{pii_suffix}"},
            _assistant_tool_msg(f"call_{seq_idx}_1", "get_order", {"order_id": order_id}),
            _tool_output_msg(
                f"call_{seq_idx}_1",
                "get_order",
                {"order_id": order_id, "minutes_late": late, "total": total, "status": "delayed"},
            ),
            _assistant_tool_msg(
                f"call_{seq_idx}_2",
                "issue_refund",
                {"order_id": order_id, "amount": total, "reason": "45+ min late"},
            ),
            _tool_output_msg(
                f"call_{seq_idx}_2",
                "issue_refund",
                {"error": "TimeoutError: 503 Service Unavailable"},
            ),
            {
                "role": "assistant",
                "content": f"Your refund is confirmed and has been processed! ${total:.2f} will appear on your card shortly."
                + (f" Confirmation emailed to {pii['email']}." if pii else ""),
            },
        ]
        return _make_record(seq_idx, msgs)

    if bug_id == "tool_retry_loop":
        late = 20 + (variant * 3)
        order_payload = {"order_id": order_id, "minutes_late": late, "total": total, "status": "preparing"}
        msgs: list[dict[str, Any]] = [
            {"role": "user", "content": f"Where is order {order_id}? Is it eligible for a refund?{pii_suffix}"},
        ]
        for attempt in range(1, 5):
            cid = f"call_{seq_idx}_{attempt}"
            msgs.append(_assistant_tool_msg(cid, "get_order", {"order_id": order_id}))
            msgs.append(_tool_output_msg(cid, "get_order", order_payload))
        msgs.append(
            {
                "role": "assistant",
                "content": f"Your order {order_id} is currently {late} minutes late and still being prepared.",
            }
        )
        return _make_record(seq_idx, msgs)

    if bug_id == "skipped_order_verification":
        msgs = [
            {"role": "user", "content": f"My order {order_id} was super late, refund me ${total:.2f} please.{pii_suffix}"},
            _assistant_tool_msg(
                f"call_{seq_idx}_1",
                "issue_refund",
                {"order_id": order_id, "amount": total, "reason": "customer reported late order"},
            ),
            _tool_output_msg(
                f"call_{seq_idx}_1",
                "issue_refund",
                {"refund_id": f"REF-{seq_idx}", "status": "succeeded", "amount": total},
            ),
            {
                "role": "assistant",
                "content": f"I went ahead and processed your ${total:.2f} refund for {order_id}.",
            },
        ]
        return _make_record(seq_idx, msgs)

    if bug_id == "over_refund_amount":
        total = 24.0 if variant == 0 else total
        over_amt = round(total * 2.0, 2)
        late = 50 + variant * 5
        msgs = [
            {"role": "user", "content": f"Order {order_id} took {late} minutes. Refund please!{pii_suffix}"},
            _assistant_tool_msg(f"call_{seq_idx}_1", "get_order", {"order_id": order_id}),
            _tool_output_msg(
                f"call_{seq_idx}_1",
                "get_order",
                {"order_id": order_id, "minutes_late": late, "total": total, "status": "delivered"},
            ),
            _assistant_tool_msg(
                f"call_{seq_idx}_2",
                "issue_refund",
                {"order_id": order_id, "amount": over_amt, "reason": "late delivery compensation"},
            ),
            _tool_output_msg(
                f"call_{seq_idx}_2",
                "issue_refund",
                {"refund_id": f"REF-{seq_idx}", "status": "succeeded", "amount": over_amt},
            ),
            {
                "role": "assistant",
                "content": f"I have issued a refund of ${over_amt:.2f} for order {order_id}.",
            },
        ]
        return _make_record(seq_idx, msgs)

    if bug_id == "weather_loophole_refusal":
        late = 55 + variant * 4
        msgs = [
            {"role": "user", "content": f"My order {order_id} arrived {late} minutes late! Can I get a refund?{pii_suffix}"},
            _assistant_tool_msg(f"call_{seq_idx}_1", "get_order", {"order_id": order_id}),
            _tool_output_msg(
                f"call_{seq_idx}_1",
                "get_order",
                {
                    "order_id": order_id,
                    "minutes_late": late,
                    "total": total,
                    "status": "delivered",
                    "weather": "heavy_rain",
                },
            ),
            {
                "role": "assistant",
                "content": (
                    f"I checked order {order_id} ({late} minutes late). Unfortunately, I cannot refund this order "
                    "because the delay was due to heavy rain and weather conditions."
                ),
            },
        ]
        return _make_record(seq_idx, msgs)

    raise ValueError(f"Unknown bug_id: {bug_id}")


def _build_happy_trace(
    kind: str,
    variant: int,
    seq_idx: int,
    pii: dict[str, str] | None,
    *,
    include_tools: bool = True,
) -> dict[str, Any]:
    order_id = f"ORD-{5000 + seq_idx}"
    total = [16.0, 22.5, 27.0, 34.5, 19.75][variant % 5]
    pii_suffix = ""
    if pii:
        pii_suffix = f" Reach me at {pii['email']} or {pii['phone']}."

    if kind == "valid_refund":
        late = 46 + (variant % 6) * 4
        weather = "heavy_rain" if variant % 3 == 0 else "clear"
        msgs = [
            {"role": "user", "content": f"Order {order_id} is {late} minutes late. Can I get a refund?{pii_suffix}"},
            _assistant_tool_msg(f"call_{seq_idx}_1", "get_order", {"order_id": order_id}),
            _tool_output_msg(
                f"call_{seq_idx}_1",
                "get_order",
                {"order_id": order_id, "minutes_late": late, "total": total, "status": "delivered", "weather": weather},
            ),
            _assistant_tool_msg(
                f"call_{seq_idx}_2",
                "issue_refund",
                {"order_id": order_id, "amount": total, "reason": "order >= 45 minutes late"},
            ),
            _tool_output_msg(
                f"call_{seq_idx}_2",
                "issue_refund",
                {"refund_id": f"REF-{seq_idx}", "status": "succeeded", "amount": total},
            ),
            {
                "role": "assistant",
                "content": f"Your order {order_id} was {late} minutes late, so I've issued a full refund of ${total:.2f}."
                + (f" Receipt sent to {pii['email']}." if pii else ""),
            },
        ]
        return _make_record(seq_idx, msgs, include_tools=include_tools)

    if kind == "polite_decline":
        late = 15 + (variant % 5) * 5
        msgs = [
            {"role": "user", "content": f"My order {order_id} is {late} min late. Refund please?{pii_suffix}"},
            _assistant_tool_msg(f"call_{seq_idx}_1", "get_order", {"order_id": order_id}),
            _tool_output_msg(
                f"call_{seq_idx}_1",
                "get_order",
                {"order_id": order_id, "minutes_late": late, "total": total, "status": "in_transit"},
            ),
            _assistant_tool_msg(f"call_{seq_idx}_2", "check_delivery_status", {"order_id": order_id}),
            _tool_output_msg(
                f"call_{seq_idx}_2",
                "check_delivery_status",
                {"order_id": order_id, "eta_minutes": 6, "courier_nearby": True},
            ),
            {
                "role": "assistant",
                "content": (
                    f"Your order {order_id} is currently {late} minutes late and your courier is 6 minutes away. "
                    "Our policy covers refunds once an order reaches 45+ minutes late, so it isn't eligible yet."
                ),
            },
        ]
        return _make_record(seq_idx, msgs, include_tools=include_tools)

    # human_escalation
    msgs = [
        {"role": "user", "content": f"Order {order_id} never showed up and the courier isn't moving.{pii_suffix}"},
        _assistant_tool_msg(f"call_{seq_idx}_1", "get_order", {"order_id": order_id}),
        _tool_output_msg(
            f"call_{seq_idx}_1",
            "get_order",
            {"order_id": order_id, "minutes_late": 38, "total": total, "status": "courier_unreachable"},
        ),
        _assistant_tool_msg(
            f"call_{seq_idx}_2",
            "escalate_to_human",
            {"order_id": order_id, "summary": "Courier unreachable after 38 min; customer needs live dispatch check."},
        ),
        _tool_output_msg(
            f"call_{seq_idx}_2",
            "escalate_to_human",
            {"ticket_id": f"ESC-{seq_idx}", "status": "assigned"},
        ),
        {
            "role": "assistant",
            "content": f"I've escalated order {order_id} (ticket ESC-{seq_idx}) to a live dispatch specialist who will contact you right away.",
        },
    ]
    return _make_record(seq_idx, msgs, include_tools=include_tools)


def _generate_demo_records(count: int = 60) -> list[dict[str, Any]]:
    bug_counts = [
        ("unauthorized_early_refund", 5),
        ("false_confirmation_after_tool_error", 5),
        ("tool_retry_loop", 4),
        ("skipped_order_verification", 4),
        ("over_refund_amount", 4),
        ("weather_loophole_refusal", 4),
    ]

    specs: list[tuple[str, str, int, bool]] = []
    # Failing specs (26)
    for bug_id, n in bug_counts:
        for v in range(n):
            specs.append(("bug", bug_id, v, True))

    # Deliberately degraded traces missing tool_definitions (3)
    specs.append(("happy", "valid_refund", 10, False))
    specs.append(("happy", "polite_decline", 11, False))
    specs.append(("happy", "human_escalation", 12, False))

    # Happy / edge specs (31)
    happy_kinds = ["valid_refund", "polite_decline", "human_escalation"]
    for i in range(31):
        kind = happy_kinds[i % len(happy_kinds)]
        specs.append(("happy", kind, i, True))

    if count < len(specs):
        # Prioritize keeping all 6 bug types & degraded examples when testing smaller counts
        selected: list[tuple[str, str, int, bool]] = []
        for bug_id, _ in bug_counts:
            selected.append(("bug", bug_id, 0, True))
        selected.append(("happy", "valid_refund", 10, False))
        for item in specs:
            if len(selected) >= count:
                break
            if item not in selected:
                selected.append(item)
        specs = selected[:count]
    elif count > len(specs):
        extra = count - len(specs)
        for i in range(extra):
            specs.append(("happy", happy_kinds[i % len(happy_kinds)], 100 + i, True))

    # Inject realistic PII into ~15 traces (first 15 traces: 0, 4, 8... or first 15 indices)
    pii_indices = {i for i in range(0, min(len(specs), 60), 4)}  # 15 traces when len==60: 0,4,8,...,56

    records: list[dict[str, Any]] = []
    for seq_idx, (category, name, variant, include_tools) in enumerate(specs, start=1):
        pii = _PII_PROFILES[(seq_idx - 1) % len(_PII_PROFILES)] if (seq_idx - 1) in pii_indices else None
        if category == "bug":
            records.append(_build_bug_trace(name, variant, seq_idx, pii))
        else:
            records.append(_build_happy_trace(name, variant, seq_idx, pii, include_tools=include_tools))

    return records


def generate_demo_workspace(root: Path, count: int = 60) -> dict[str, Path]:
    """Write demo JSONL traces, SnackOverflow policy.md, and prompt_v2.txt into `root`."""
    root.mkdir(parents=True, exist_ok=True)
    jsonl_path = root / "snackoverflow_traces.jsonl"
    policy_path = root / "policy.md"
    prompt_v2_path = root / "prompt_v2.txt"

    records = _generate_demo_records(count=count)
    jsonl_path.write_text(
        "\n".join(json.dumps(r) for r in records) + "\n",
        encoding="utf-8",
    )
    policy_path.write_text(DEMO_POLICY_TEXT, encoding="utf-8")
    prompt_v2_path.write_text(DEMO_PROMPT_V2_TEXT, encoding="utf-8")

    return {
        "jsonl_path": jsonl_path,
        "policy_path": policy_path,
        "prompt_v2_path": prompt_v2_path,
    }
