# autoeval

**Turn your real AI agent traces into calibrated evals — without writing DeepEval boilerplate or fake staging mocks.**

`autoeval` is a local-first, open-source evaluation engine that sits directly on top of the logs you already have (**Langfuse**, **JSONL**, or OpenTelemetry-aligned traces). It scans your traces to find real bugs, writes checks for you, gives you a keyboard-first blind review UI to verify your AI judge, and lets you replay prompt or model fixes before shipping.

![autoeval Scan Report](assets/screenshots/scan_report_demo.png)

---

## What Problem Does This Solve? (Plain English)

Most teams skip AI evals for three reasons:
1. **Too much plumbing** — wiring `LLMTestCase` wrappers, maintaining brittle spreadsheets, and mocking databases just to run one test.
2. **Untrusted LLM judges** — an uncalibrated LLM judge can silently miss half your real failures and still report "92% pass rate."
3. **No safe way to test prompt fixes** — changing a prompt fixes one bug and quietly breaks three others.

`autoeval` replaces that entire mess with one local CLI workflow stored in plain SQLite + git-friendly YAML/JSON files.

---

## Try It in 30 Seconds (Zero API Keys Required)

Install `autoeval` and run the built-in 60-trace demo (a food-delivery support agent with 6 deliberately planted bugs):

```bash
git clone https://github.com/Manitchahar/autoeval.git
cd autoeval
python -m venv .venv

# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -e .

# 1. Run the full offline demo (import -> scan -> generate -> eval -> replay)
autoeval demo

# 2. Open the local Blind Calibration UI at http://127.0.0.1:7777
autoeval calibrate --demo
```

Open the generated HTML scan report (`.autoeval/reports/scan_latest.html`) in your browser to inspect every discovered failure mode, redacted trace excerpt, and one-click replay command.

---

## Quick Cheat Sheet: When to Run What

Not sure which command to run? Use this table:

| What you want to do | Command to run | When to use it |
|---|---|---|
| **See how it works first** | `autoeval demo` | First 60 seconds, no API keys needed |
| **Set up your project & LLM provider** | `autoeval init` | Once per project |
| **Pull traces from Langfuse or JSONL** | `autoeval import ...` | Whenever you have new production traces |
| **Find out how your agent is failing** | `autoeval scan` | After importing traces (or weekly to catch new bugs) |
| **Turn discovered bugs into tests** | `autoeval generate` | Right after reviewing your Scan Report |
| **Check if your AI judge is accurate** | `autoeval calibrate` | Whenever you add or edit an LLM judge check |
| **Check prod health or gate a CI build** | `autoeval run` | Nightly, on PRs, or before a release |
| **Test a new prompt or model safely** | `autoeval replay --step ...` | Before shipping any prompt or model change |
| **Let Claude Code / Codex run evals** | `autoeval mcp` | Connect as a local MCP server in your coding agent |

---

## Beginner Step-by-Step Guide

Follow these 7 steps in order the first time you set up `autoeval` on your own AI agent.

### Step 1: Initialize your workspace

```bash
autoeval init
```

- **When to run:** Once, inside your project folder.
- **What it asks:** Which LLM backend to use for scanning, judging, and replaying:
  - **Direct API** (OpenAI, OpenRouter, Gemini OpenAI-compatible endpoint, or local Ollama), or
  - **Your local coding agent** (`claude`, `codex`, `agy`, or `copilot`).
- **Tip:** Set your API key in your shell before running Step 3+:
  ```bash
  # Example (OpenAI):
  export OPENAI_API_KEY="sk-..."

  # Example (OpenRouter — works with free & paid models):
  export OPENROUTER_API_KEY="sk-or-v1-..."
  ```

---

### Step 2: Import your real traces

**Option A — From a local JSONL file** (supports OpenAI messages, OTel-style traces, and Hermes `<tool_call>` XML):
```bash
autoeval import --source jsonl --path examples/hermes_real_traces.jsonl
```

**Option B — Directly from Langfuse** (cursor-paginated, never pulls still-running sessions):
```bash
export LANGFUSE_PUBLIC_KEY="pk-lf-..."
export LANGFUSE_SECRET_KEY="sk-lf-..."
export LANGFUSE_HOST="https://cloud.langfuse.com"

autoeval import --source langfuse --last 7d --quiet-minutes 15
```

- **What happens:**
  1. Traces are normalized into a local SQLite database (`.autoeval/autoeval.db`).
  2. **Automatic PII Redaction:** emails, phone numbers, and Luhn-valid credit cards are replaced with consistent per-trace placeholders (`<EMAIL_1>`, `<PHONE_1>`, `<CARD_1>`) *before* anything ever touches an LLM.
  3. **Capability Report:** `autoeval` tells you how many traces have saved `tool_definitions` and are `replayable` vs `eval-only`.

---

### Step 3: Scan traces to discover real failure modes

```bash
autoeval scan --policy policy.md --budget 1.50
```
*(Don't have a `policy.md` yet? Just run `autoeval scan` — the policy file is optional.)*

- **What happens:**
  - **Pass 1 ($0, instant):** Runs deterministic Python detectors across **every** trace (tool timeouts/5xx errors, retry loops, empty replies, malformed tool JSON, unverified side effects).
  - **Pass 2 (budget-capped LLM):** Reads a stratified sample of redacted traces, discovers semantic/policy failures, and clusters everything into ranked **Failure Modes**.
- **Output:** Writes a self-contained static HTML workbench at `.autoeval/reports/scan_latest.html` showing:
  - Ranked failure modes with severity and share of traces (`J`/`K` to navigate).
  - Redacted trace excerpts highlighting exact errors right above bad replies.
  - Copyable per-trace replay commands (`autoeval replay --step --trace <id>`).

---

### Step 4: Generate checks & a regression dataset

```bash
autoeval generate --policy policy.md
# Or accept all discovered modes automatically:
autoeval generate --yes
```

- **When to run:** Right after you inspect the Scan Report in Step 3.
- **What happens:**
  1. Prompts you to **[A]ccept**, **[R]ename**, or **[D]rop** each discovered failure mode (plus 2–3 quick clarifying questions for LLM judges so edge cases are crystal clear).
  2. Writes **`checks.yaml`** — uses fast **$0 safe YAML code checks** (`tool_called`, `max_tool_retries`, `regex`, etc.) wherever possible, and binary Pass/Fail LLM judges only where judgment is actually needed.
  3. Writes **`regression_set.json`** — a balanced set of failing, edge-case, and passing traces pinned to their exact decision step for replay.

---

### Step 5: Calibrate your AI judge (5-minute Blind Review)

```bash
autoeval calibrate
```

Open `http://127.0.0.1:7777` in your browser.

- **Why this matters:** Never trust an LLM judge blindly. In **Blind Review**, the judge's verdict is strictly hidden so you aren't anchored by what the AI thinks.
- **How to label fast with your keyboard:**
  - `P` — **Pass · no violation**
  - `F` — **Fail · violation**
  - `S` — **Skip** (ambiguous / out of scope)
  - `T` — **Toggle tool calls** open/closed
  - `N` — **Add a 1-line note** explaining why (these notes teach the rubric optimizer!)
  - `R` — **View full rubric**
  - `Z` — **Undo** last label · `[` / `]` — step through traces

![Blind Calibration Review UI](assets/screenshots/blind_review.png)

- **Once you label ~30 traces (with at least 5 held-out fails):**
  Switch to the **Calibration & Stats** tab (press `2`):
  - Your labels in `labels.jsonl` are automatically split 50/50 into **Tune** and **Held-Out**.
  - You see your judge's real **Catch Rate (TPR)**, **Pass Accuracy (TNR)**, a 2×2 **Confusion Matrix**, and a **Rogan–Gladen bias-corrected Production Pass Rate** (with honest `Inconclusive` warnings when the 95% confidence interval is too wide).
  - Click **Calibrate (`C`)**: `autoeval` rewrites the judge rubric using *only* Tune disagreements, then proves whether it actually improved on the untouched **Held-Out** split before you save it.

![Calibration & Stats UI](assets/screenshots/calibration_stats.png)

---

### Step 6: Run evals (Prod Health + Regression Gate)

```bash
# Run both Prod sample & Regression Set:
autoeval run

# Write scores back to Langfuse (idempotent — safe to re-run):
autoeval run --write-back

# Use in CI to block bad merges:
autoeval run --fail-under 0.85
```

- **Why two numbers?** `autoeval` **never** mixes your curated Regression Set with production traffic:
  - **Prod Pass Rate:** Measured on a random production sample and bias-corrected using your judge's calibrated TPR/TNR ± 95% CI.
  - **Regression Set:** Curated bugs and edge cases that must stay fixed.

---

### Step 7: Test a prompt or model fix before shipping

**Test a single broken trace you just saw in the Scan Report:**
```bash
autoeval replay --step --trace snack-006 --prompt prompt_v2.txt
```

**Test your entire Regression Set across `k=3` trials (to catch flakiness):**
```bash
autoeval replay --step --prompt prompt_v2.txt --k 3

# Or compare a different model:
autoeval replay --step --model gpt-4o --k 3
```

- **How next-step replay works:** Instead of faking multi-turn user conversations (which drift after turn 1), `autoeval` feeds your candidate prompt/model the **exact recorded history and recorded tool outputs** right up to the decision step, runs `k` trials, and reports a clean **`Fixed / Broke / Flaky`** diff.

---

## Where Your Files Live (Git-Friendly by Design)

```text
your-project/
├── checks.yaml                  # Commit to git — your code checks & calibrated judge rubrics
├── regression_set.json          # Commit to git — balanced regression cases
├── labels.jsonl                 # Commit to git — your human blind labels (append-only)
├── evals.md                     # Commit to git — instructions for coding agents
└── .autoeval/                   # Keep local (.gitignore) — SQLite autoeval.db & HTML reports
    ├── config.yaml
    ├── autoeval.db
    └── reports/scan_latest.html
```

---

## Connect to Coding Agents (MCP Server)

Want **Claude Code**, **Codex**, or **Cursor** to run evals and test prompt fixes automatically? Start the built-in stdio MCP server:

```bash
autoeval mcp
```

Exposes 4 tools: `list_failures`, `scan_traces`, `run_evals`, and `replay_step`.

---

## Beginner FAQ & Troubleshooting

- **Why does Calibration say `Inconclusive` and `need ≥5 held-out fails`?**
  When your Held-Out split only has 1–4 real failures, the statistical 95% confidence interval spans almost 0–100%. Rather than showing a fake-precise number, `autoeval` warns you and gives you a **Label more fails →** button until you have enough failures to measure catch rate reliably.
- **Why did `autoeval replay --step` skip some traces?**
  Next-step replay needs the tool schemas (`tool_definitions`) that were active when the agent ran. Traces missing tool definitions are automatically flagged `eval-only` at import time and cleanly skipped during replay.
- **Does `autoeval` send customer emails or credit card numbers to LLMs?**
  No. All imported traces pass through local regex PII redaction (`RegexRedactor` with Luhn card checks) before scanning, judging, or calibration. You can also swap in your own redactor via the 1-method `Redactor` protocol.

---

## Development

```bash
pip install -e ".[dev]"
pytest -q
ruff check src tests
```

MIT License.
