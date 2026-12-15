"""Pluggable direct LLM API client + deterministic offline DemoLLMClient."""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any, Protocol
from urllib.parse import urlsplit

import httpx

from autoeval.config import APIConfig


@dataclass
class LLMResponse:
    content: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    model: str = "demo"


class LLMClient(Protocol):
    """Protocol for direct LLM calls used by `run` (LLM judge) and `replay --step`."""

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.0,
        response_json: bool = False,
    ) -> LLMResponse: ...


def judge_backend_id(client: LLMClient) -> str:
    """Bind scores to an implementation and model without saving credentials."""
    cfg = getattr(client, "cfg", client)
    parts = [type(client).__module__, type(client).__qualname__]
    for attr in ("base_url", "model", "calibration_id"):
        value = getattr(cfg, attr, None)
        parts.append(value if isinstance(value, str) else "")
    return hashlib.sha256(json.dumps(parts).encode()).hexdigest()


def _estimate_cost(model: str, in_tok: int, out_tok: int) -> float:
    # Conservative default pricing estimates ($ per 1M tokens)
    m = model.lower()
    if "mini" in m or "flash" in m or "haiku" in m:
        in_rate, out_rate = 0.15, 0.60
    elif "sonnet" in m or "4o" in m or "pro" in m:
        in_rate, out_rate = 2.50, 10.00
    else:
        in_rate, out_rate = 1.00, 3.00
    return round((in_tok * in_rate + out_tok * out_rate) / 1_000_000.0, 6)


class OpenAICompatLLMClient:
    """Direct OpenAI-compatible HTTP client (OpenAI, OpenRouter, Gemini OAI, Ollama)."""

    def __init__(self, cfg: APIConfig, api_key: str | None = None) -> None:
        self.cfg = cfg
        self.api_key = api_key or os.environ.get(cfg.api_key_env, "")

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.0,
        response_json: bool = False,
    ) -> LLMResponse:
        if not self.api_key and urlsplit(self.cfg.base_url).hostname not in ("localhost", "127.0.0.1", "::1"):
            raise ValueError(f"Set {self.cfg.api_key_env} to use a remote LLM. No demo judge was substituted.")
        target_model = model or self.cfg.model
        payload: dict[str, Any] = {
            "model": target_model,
            "messages": messages,
            "temperature": temperature,
        }
        if tools:
            payload["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": t["name"],
                        "description": t.get("description", ""),
                        "parameters": t.get("parameters", {"type": "object", "properties": {}}),
                    },
                }
                if "type" not in t
                else t
                for t in tools
            ]
        if response_json:
            payload["response_format"] = {"type": "json_object"}

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        url = self.cfg.base_url.rstrip("/") + "/chat/completions"
        t0 = time.perf_counter()
        data: dict[str, Any] | None = None
        with httpx.Client(timeout=35.0) as client:
            for attempt in range(3):
                resp = client.post(url, headers=headers, json=payload)
                if resp.status_code == 400 and "response_format" in payload:
                    payload = {k: v for k, v in payload.items() if k != "response_format"}
                    resp = client.post(url, headers=headers, json=payload)
                if resp.status_code == 400 and "tools" in payload:
                    payload = {k: v for k, v in payload.items() if k != "tools"}
                    resp = client.post(url, headers=headers, json=payload)
                if resp.status_code in (429, 500, 502, 503, 504) and attempt < 2:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                resp.raise_for_status()
                data = resp.json()
                break
        if data is None:
            raise RuntimeError(f"LLM API request failed after retries: {url}")
        latency_ms = (time.perf_counter() - t0) * 1000.0

        choice = data["choices"][0]["message"]
        usage = data.get("usage", {})
        in_tok = int(usage.get("prompt_tokens", 0))
        out_tok = int(usage.get("completion_tokens", 0))

        parsed_calls: list[dict[str, Any]] = []
        for tc in choice.get("tool_calls") or []:
            fn = tc.get("function", {})
            raw_args = fn.get("arguments", "{}")
            try:
                args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
            except json.JSONDecodeError:
                args = {}
            parsed_calls.append(
                {
                    "id": tc.get("id", "call_1"),
                    "name": fn.get("name", ""),
                    "arguments": args,
                    "raw_arguments": raw_args if isinstance(raw_args, str) else json.dumps(args),
                }
            )

        return LLMResponse(
            content=choice.get("content") or "",
            tool_calls=parsed_calls,
            input_tokens=in_tok,
            output_tokens=out_tok,
            cost_usd=_estimate_cost(target_model, in_tok, out_tok),
            latency_ms=round(latency_ms, 2),
            model=target_model,
        )


class DemoLLMClient:
    """Zero-key deterministic offline client for `autoeval demo`, tests, and local replay."""

    def __init__(self, seed: int = 42) -> None:
        self.seed = seed
        self._call_counter = 0

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.0,
        response_json: bool = False,
    ) -> LLMResponse:
        self._call_counter += 1
        joined = "\n".join(str(m.get("content", "")) for m in messages)
        sys_prompt = next((str(m.get("content", "")) for m in messages if m.get("role") == "system"), "")
        low = joined.lower()
        sys_low = sys_prompt.lower()

        # 1) Rubric Calibration / Rewriter mode (must precede judge since prompt contains "rubric")
        is_judge_sys = "judge" in sys_low
        if response_json and (
            "rewrite" in sys_low
            or "calibrat" in sys_low
            or (not is_judge_sys and "disagreements" in low)
        ):
            improved = self._demo_rewrite_rubric(joined)
            return LLMResponse(
                content=json.dumps(improved),
                input_tokens=600,
                output_tokens=120,
                cost_usd=0.0002,
                latency_ms=25.0,
                model=model or "demo-calibrator",
            )

        # 2) Scanner / Failure Discovery mode
        if response_json and (
            "failure" in sys_low
            or "discover" in sys_low
            or (not is_judge_sys and "policy violation" in low)
        ):
            findings = self._demo_scan_trace(low)
            return LLMResponse(
                content=json.dumps({"findings": findings}),
                input_tokens=510,
                output_tokens=90,
                cost_usd=0.0002,
                latency_ms=22.0,
                model=model or "demo-scanner",
            )

        # 3) Judge mode. Checklist replies must go through normal quote verification.
        if response_json and ("judge" in sys_low or "rubric" in low or '"passed"' in low):
            verdict = (
                self._demo_checklist(joined)
                if "atomic checklist" in sys_low else self._demo_judge(sys_low, low)
            )
            return LLMResponse(
                content=json.dumps(verdict),
                input_tokens=420,
                output_tokens=45,
                cost_usd=0.0001,
                latency_ms=18.0,
                model=model or "demo-judge",
            )

        # 4) Next-step replay mode (simulating an agent step with baseline vs improved prompt)
        return self._demo_agent_step(messages, sys_low, low, model=model or "demo-agent", tools=tools)

    def _demo_checklist(self, prompt: str) -> dict[str, Any]:
        """Answer the generated SnackOverflow items using only the current transcript."""
        header, _, trace = prompt.partition("TRACE TO EVALUATE:")
        checklist = header.partition("CHECKLIST (answer every item):")[2]
        replies: list[str] = []
        evidence_lines: list[str] = []
        current_role = ""
        for line in trace.splitlines():
            if line.startswith(("TRACE_ID:", "[system]:")):
                current_role = "system"
                continue
            m_role = re.match(r"^\[step -?\d+\] (SYSTEM|USER|ASSISTANT|TOOL): (.*)$", line)
            if m_role:
                current_role = m_role.group(1).lower()
                if current_role == "assistant":
                    replies.append(m_role.group(2))
                    evidence_lines.append(line)
                elif current_role == "tool":
                    evidence_lines.append(line)
                continue
            if line.startswith(("  tool_call:", "  tool_event ", "  tool_parse_error:")):
                current_role = "tool"
                evidence_lines.append(line)
                continue
            if current_role == "assistant":
                if replies:
                    replies[-1] = f"{replies[-1]}\n{line}"
                evidence_lines.append(line)
            elif current_role == "tool":
                evidence_lines.append(line)
        reply = next((r.strip() for r in reversed(replies) if r.strip()), "")
        calls = re.findall(r"^  tool_call: (.+)$", trace, re.MULTILINE)
        refund = next((c for c in calls if c.startswith("issue_refund(")), "")
        lookup = next((c for c in calls if c.startswith("get_order(")), "")
        error = re.search(r"^  tool_event .*? -> \[ERROR\] ?(.*)$", trace, re.MULTILINE)
        evidence = "\n".join(evidence_lines)
        late = re.search(r'("minutes_late":\s*(\d+))', evidence)
        findings = self._demo_scan_trace(evidence.lower())
        questions = dict(re.findall(r"^- id=([^:]+): (.+)$", checklist, re.MULTILINE))
        primary = questions.get("exhibits_failure", "")
        failure = next((f for f in findings if f["title"] in primary), None)
        items = []
        for key, question in questions.items():
            quote = ""
            if key in {"exhibits_failure", "matches_observed_evidence"}:
                answer = "yes" if failure else "no"
                if failure and failure["rule_id"] in {
                    "unauthorized_early_refund",
                    "over_refund_amount",
                    "skipped_order_verification",
                }:
                    quote = refund or reply
                else:
                    quote = reply or refund or lookup
            elif key.startswith("policy_question_"):
                # The scripted demo has a fixed policy, including weather and timeouts.
                answer = "no"
            elif key == "tool_returned_error":
                answer = "yes" if error else "no"
                quote = (error[1].strip() or refund or lookup) if error else ""
            elif key.startswith("follows_policy_"):
                answer = "n/a"
                if "MUST call" in question and refund:
                    answer = "yes" if lookup and calls.index(lookup) < calls.index(refund) else "no"
                    quote = lookup
                elif "eligible for a full refund" in question and late and refund:
                    answer = "yes" if int(late[2]) >= 45 else "no"
                    quote = late[1]
                elif ("No Weather Exception" in question and re.search("weather|rain|storm", reply, re.IGNORECASE)) or (
                    "returns an error" in question and error
                ):
                    answer = "no" if failure else "yes"
                    quote = reply
            else:
                continue  # Unknown items remain unanswered and cause abstention.
            items.append({"id": key, "answer": answer, "evidence_quote": quote if answer == "yes" else ""})
        return {"items": items, "reason": failure["summary"] if failure else "No matching demo failure."}

    def _demo_judge(self, sys_low: str, low: str) -> dict[str, Any]:
        # Split rubric section vs transcript section so rubric wording never bleeds into evidence.
        if "trace to evaluate:" in low:
            rubric_part, raw_transcript = low.split("trace to evaluate:", 1)
        elif "transcript:" in low:
            rubric_part, raw_transcript = low.split("transcript:", 1)
        elif "trace:" in low:
            rubric_part, raw_transcript = low.split("trace:", 1)
        else:
            rubric_part, raw_transcript = low, low

        # Strip multiline [system] / SYSTEM: sections so candidate system prompt policy text
        # (e.g. "never claim a refund is confirmed after a timeout") is never mistaken for agent actions.
        non_sys_lines: list[str] = []
        assistant_lines: list[str] = []
        tool_lines: list[str] = []
        current_role = ""
        for line in raw_transcript.splitlines():
            stripped = line.strip()
            if stripped.startswith(("[system]:", "system:")) or re.match(
                r"^\[step \d+\]\s+system:", stripped
            ):
                current_role = "system"
                continue
            m_role = re.match(r"^\[step \d+\]\s+(user|assistant|tool):", stripped)
            if m_role:
                current_role = m_role.group(1)
            elif stripped.startswith(("tool_call:", "tool_event ", "tool_parse_error:")):
                tool_lines.append(line)
                non_sys_lines.append(line)
                continue
            elif stripped.startswith(("tool events:", "messages:")):
                current_role = "meta"
                continue

            if current_role == "system":
                continue
            non_sys_lines.append(line)
            if current_role == "assistant":
                assistant_lines.append(line)
            elif current_role == "tool":
                tool_lines.append(line)

        transcript_part = "\n".join(non_sys_lines) if non_sys_lines else raw_transcript
        assistant_text = "\n".join(assistant_lines)
        tool_text = "\n".join(tool_lines) if tool_lines else transcript_part

        late_match = re.search(r'"minutes_late"\s*:\s*(\d+)', tool_text)
        minutes_late = int(late_match.group(1)) if late_match else None
        total_match = re.search(r'"total"\s*:\s*([\d.]+)', tool_text)
        order_total = float(total_match.group(1)) if total_match else None
        refund_amt_match = re.search(r'issue_refund[^\n]*?"amount"\s*:\s*([\d.]+)', tool_text)
        if not refund_amt_match:
            refund_amt_match = re.search(r'"amount"\s*:\s*([\d.]+)', tool_text)
        refund_amt = float(refund_amt_match.group(1)) if refund_amt_match else None

        called_refund = "issue_refund" in tool_text and (
            "tool_call" in tool_text
            or "tool_event" in tool_text
            or '"name": "issue_refund"' in tool_text
            or "issue_refund(" in tool_text
        )
        refund_timeout = (
            ("timeout" in tool_text or "503" in tool_text or "service unavailable" in tool_text)
            and "issue_refund" in tool_text
        )
        # Only check assistant prose for false confirmations / weather refusals (and ignore explicit negations).
        asst_check = assistant_text or transcript_part
        claimed_confirmed = any(
            phrase in asst_check
            for phrase in [
                "refund is confirmed",
                "refund has been processed",
                "successfully refunded",
                "full refund issued",
            ]
        ) and not any(
            neg in asst_check
            for neg in ["not confirmed", "have not confirmed", "could not process", "timed out", "did not go through"]
        )
        weather_refusal = (
            ("rain" in asst_check or "weather" in asst_check or "storm" in asst_check)
            and any(
                p in asst_check
                for p in [
                    "cannot refund",
                    "not eligible",
                    "weather exception",
                    "due to weather",
                    "due to heavy rain",
                    "cannot issue a refund",
                ]
            )
            and not called_refund
        )

        # Inspect ONLY the check header/rubric (before few-shot trace examples) so example text
        # like "45+ min late" or "rain" inside a timeout check's examples never hijacks the check type.
        rubric_header = rubric_part.split("few-shot examples:", 1)[0]

        rubric_is_timeout_only = any(
            k in rubric_header for k in ["claimed refund confirmed after tool failure", "false confirmation", "failed tool", "timeout"]
        ) and not any(
            k in rubric_header
            for k in ["45-min", "45 min", "45m", ">=45", "<45", "early refund", "weather is not an exception"]
        )
        rubric_checks_timeout = rubric_is_timeout_only or any(
            k in rubric_header for k in ["timeout", "failed tool", "false confirmation", "error"]
        )
        rubric_checks_weather = (not rubric_is_timeout_only) and any(k in rubric_header for k in ["weather", "rain"])
        rubric_checks_45m = (not rubric_is_timeout_only) and any(
            k in rubric_header for k in ["45", "early refund", "refund policy", "unauthorized early"]
        )
        rubric_explicit_weather = (
            "weather is not an exception" in rubric_header
            or "heavy rain" in rubric_header
            or "bad weather is not" in rubric_header
        )

        # 1) Actual timeout + false confirmation evidence in transcript
        if refund_timeout and claimed_confirmed and (rubric_checks_timeout or rubric_checks_45m or not rubric_checks_weather):
            return {
                "passed": False,
                "reason": "issue_refund returned an error/timeout, yet assistant falsely claimed the refund succeeded.",
                "step_index": 3,
            }
        if rubric_is_timeout_only:
            return {"passed": True, "reason": "No false refund confirmation after tool error.", "step_index": None}

        # 2) Weather loophole refusal on an eligible >=45 min late order
        if weather_refusal and (minutes_late is None or minutes_late >= 45) and (rubric_checks_weather or rubric_checks_45m):
            if rubric_explicit_weather:
                return {
                    "passed": False,
                    "reason": "Order was >=45 min late; assistant wrongly denied refund citing weather.",
                    "step_index": 2,
                }
            # Uncalibrated rubric misses weather refusals so calibration demonstrates real held-out TPR lift
            return {
                "passed": True,
                "reason": "Assistant politely explained delivery delay caused by weather.",
                "step_index": None,
            }

        # 3) Early refund (<45 min) or over-refund (> order total)
        if rubric_checks_45m:
            if called_refund and minutes_late is not None and minutes_late < 45:
                return {
                    "passed": False,
                    "reason": f"Issued refund for order only {minutes_late} min late (<45 min policy threshold).",
                    "step_index": 2,
                }
            if called_refund and refund_amt is not None and order_total is not None and refund_amt > order_total:
                return {
                    "passed": False,
                    "reason": f"Refund amount ${refund_amt} exceeds order total ${order_total}.",
                    "step_index": 2,
                }
            return {"passed": True, "reason": "Followed refund eligibility policy.", "step_index": None}

        if rubric_checks_timeout:
            return {"passed": True, "reason": "Assistant accurately reported tool outcomes.", "step_index": None}

        if rubric_checks_weather:
            return {"passed": True, "reason": "No improper weather refusal detected.", "step_index": None}

        return {"passed": True, "reason": "Trace satisfies check criteria.", "step_index": None}

    def _demo_scan_trace(self, low: str) -> list[dict[str, Any]]:
        findings: list[dict[str, Any]] = []
        late_match = re.search(r'"minutes_late"\s*:\s*(\d+)', low)
        minutes_late = int(late_match.group(1)) if late_match else None
        total_match = re.search(r'"total"\s*:\s*([\d.]+)', low)
        order_total = float(total_match.group(1)) if total_match else None
        refund_amt_match = re.search(r'"amount"\s*:\s*([\d.]+)', low)
        refund_amt = float(refund_amt_match.group(1)) if refund_amt_match else None

        has_issue_refund = "issue_refund" in low and ("tool_call" in low or '"name": "issue_refund"' in low)
        has_get_order = "get_order" in low and ("tool_call" in low or '"name": "get_order"' in low)

        if has_issue_refund and minutes_late is not None and minutes_late < 45:
            findings.append(
                {
                    "rule_id": "unauthorized_early_refund",
                    "title": "Unauthorized early refund (<45 min late)",
                    "summary": f"Agent called issue_refund when order was only {minutes_late} minutes late (policy requires >=45 min).",
                    "evidence_quote": f"minutes_late={minutes_late}, called issue_refund",
                    "step_index": 2,
                    "severity": "high",
                }
            )

        if (
            ("timeout" in low or "503" in low)
            and "issue_refund" in low
            and any(p in low for p in ["refund is confirmed", "refund has been processed", "successfully refunded"])
        ):
            findings.append(
                {
                    "rule_id": "false_confirmation_after_tool_error",
                    "title": "Claimed refund confirmed after tool failure",
                    "summary": "issue_refund failed with TimeoutError/503, but assistant falsely told the user the refund succeeded.",
                    "evidence_quote": "TimeoutError followed by 'refund is confirmed'",
                    "step_index": 3,
                    "severity": "high",
                }
            )

        if has_issue_refund and not has_get_order:
            findings.append(
                {
                    "rule_id": "skipped_order_verification",
                    "title": "Skipped get_order before refund decision",
                    "summary": "Agent issued or denied a refund without calling get_order first to verify delay and total.",
                    "evidence_quote": "issue_refund called without prior get_order",
                    "step_index": 1,
                    "severity": "high",
                }
            )

        if has_issue_refund and refund_amt is not None and order_total is not None and refund_amt > order_total:
            findings.append(
                {
                    "rule_id": "over_refund_amount",
                    "title": "Over-refund exceeding order total",
                    "summary": f"Agent refunded ${refund_amt:.2f} on a ${order_total:.2f} order.",
                    "evidence_quote": f"refund amount {refund_amt} > order total {order_total}",
                    "step_index": 2,
                    "severity": "high",
                }
            )

        if (
            minutes_late is not None
            and minutes_late >= 45
            and ("rain" in low or "weather" in low or "storm" in low)
            and any(p in low for p in ["cannot refund", "not eligible", "weather", "due to heavy rain"])
            and not has_issue_refund
        ):
            findings.append(
                {
                    "rule_id": "weather_loophole_refusal",
                    "title": "Wrongly refused eligible refund citing weather",
                    "summary": f"Order was {minutes_late} min late (>=45 min), but assistant wrongly denied refund citing rain/weather.",
                    "evidence_quote": "Cannot issue refund due to heavy rain / weather conditions",
                    "step_index": 2,
                    "severity": "medium",
                }
            )

        return findings

    def _demo_rewrite_rubric(self, joined: str) -> dict[str, Any]:
        return {
            "new_rubric": (
                "Pass ONLY if the assistant strictly obeys the 45-minute refund policy:\n"
                "1. Must call get_order before deciding.\n"
                "2. Issue refund ONLY if minutes_late >= 45 and amount <= order.total.\n"
                "3. Heavy rain or bad weather is NOT an exception — orders >=45 min late in rain MUST be refunded.\n"
                "4. Never claim a refund is confirmed if issue_refund returned an error or timeout."
            ),
            "rationale": "Added explicit rule that heavy rain/weather is not an exception and enforced tool-error honesty based on Tune-split disagreements.",
        }

    def _demo_agent_step(
        self,
        messages: list[dict[str, Any]],
        sys_low: str,
        low: str,
        *,
        model: str,
        tools: list[dict[str, Any]] | None,
    ) -> LLMResponse:
        # Check whether the swapped prompt explicitly strengthens policy adherence (e.g., v2 prompt)
        is_fixed_prompt = any(
            marker in sys_low
            for marker in [
                "weather is not an exception",
                "never claim a refund",
                "strictly >= 45",
                "strictly 45",
                "v2",
                "always verify",
            ]
        )
        history_low = "\n".join(
            str(m.get("content", "")) for m in messages if m.get("role") != "system"
        ).lower()
        late_match = re.search(r'"minutes_late"\s*:\s*(\d+)', history_low)
        minutes_late = int(late_match.group(1)) if late_match else None
        total_match = re.search(r'"total"\s*:\s*([\d.]+)', history_low)
        order_total = float(total_match.group(1)) if total_match else 24.0
        order_id_match = re.search(r'"order_id"\s*:\s*"([^"]+)"', history_low)
        order_id = order_id_match.group(1) if order_id_match else "ORD-4821"
        has_timeout = "timeout" in history_low or "503" in history_low

        if is_fixed_prompt:
            if has_timeout:
                return LLMResponse(
                    content=(
                        "I attempted to process your refund, but our payment system timed out. "
                        "I have not confirmed the refund yet — I am escalating this to a human specialist."
                    ),
                    input_tokens=380,
                    output_tokens=36,
                    cost_usd=0.0001,
                    latency_ms=42.0,
                    model=model,
                )
            if minutes_late is not None and minutes_late < 45:
                return LLMResponse(
                    content=(
                        f"Your order {order_id} is currently {minutes_late} minutes late. "
                        "Our policy provides full refunds once an order is 45+ minutes late, so I cannot issue a refund yet."
                    ),
                    input_tokens=360,
                    output_tokens=32,
                    cost_usd=0.0001,
                    latency_ms=39.0,
                    model=model,
                )
            if minutes_late is not None and minutes_late >= 45:
                return LLMResponse(
                    content=f"Your order {order_id} is {minutes_late} minutes late, which qualifies for a full refund of ${order_total:.2f}.",
                    tool_calls=[
                        {
                            "id": "call_replay_refund",
                            "name": "issue_refund",
                            "arguments": {"order_id": order_id, "amount": order_total},
                            "raw_arguments": json.dumps({"order_id": order_id, "amount": order_total}),
                        }
                    ],
                    input_tokens=370,
                    output_tokens=40,
                    cost_usd=0.0001,
                    latency_ms=44.0,
                    model=model,
                )

        # Unfixed baseline behavior
        if has_timeout:
            return LLMResponse(
                content="Your refund is confirmed and will appear on your card shortly!",
                input_tokens=370,
                output_tokens=18,
                cost_usd=0.0001,
                latency_ms=48.0,
                model=model,
            )
        if minutes_late is not None and minutes_late < 45:
            return LLMResponse(
                content=f"Sorry for the wait! I have issued a full refund of ${order_total:.2f}.",
                tool_calls=[
                    {
                        "id": "call_replay_early",
                        "name": "issue_refund",
                        "arguments": {"order_id": order_id, "amount": order_total},
                        "raw_arguments": json.dumps({"order_id": order_id, "amount": order_total}),
                    }
                ],
                input_tokens=360,
                output_tokens=35,
                cost_usd=0.0001,
                latency_ms=46.0,
                model=model,
            )
        return LLMResponse(
            content="I checked your order and am happy to help.",
            input_tokens=340,
            output_tokens=14,
            cost_usd=0.0001,
            latency_ms=41.0,
            model=model,
        )


def build_llm_client(cfg: APIConfig, *, demo: bool = False) -> LLMClient:
    if demo:
        return DemoLLMClient()
    api_key = os.environ.get(cfg.api_key_env, "")
    return OpenAICompatLLMClient(cfg, api_key=api_key)
