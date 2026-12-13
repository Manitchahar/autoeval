# Trace review, calibration and replay

## Inspect an agent workflow

Follow these 7 steps in order the first time you set up `autoeval` on your own AI agent.

### Step 1: Initialize your workspace

```bash
autoeval init
```

- **When to run:** Once, inside your project folder.
- **What it asks:** Choose a discovery backend. Online judging and step replay use the configured API client.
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

**Option B — Directly from Langfuse** (cursor-paginated, uses a quiet-time filter for active traces):
```bash
export LANGFUSE_PUBLIC_KEY="pk-lf-..."
export LANGFUSE_SECRET_KEY="sk-lf-..."
# Set langfuse.host in .autoeval/config.yaml for your instance.

autoeval import --source langfuse --last 7d --quiet-minutes 15
```

- **What happens:**
  1. Traces are normalized into a local SQLite database (`.autoeval/autoeval.db`).
  2. **Automatic PII Redaction:** emails, phone numbers, and Luhn-valid credit cards are replaced with consistent per-trace placeholders (`<EMAIL_1>`, `<PHONE_1>`, `<CARD_1>`). Raw data remains in SQLite. Redaction is best effort. Inspect sensitive traces before using remote providers.
  3. **Capability Report:** `autoeval` tells you how many traces have saved `tool_definitions` and are `replayable` vs `eval-only`.

---

### Step 3: Scan traces to discover real failure modes

```bash
autoeval scan --policy policy.md --budget 1.50
```
*(Don't have a `policy.md` yet? Just run `autoeval scan` — the policy file is optional.)*

- **What happens:**
  - **Pass 1 ($0, instant):** Runs deterministic Python detectors across **every** trace (tool timeouts/5xx errors, retry loops, empty replies, malformed tool JSON, unverified side effects).
  - **Pass 2 (optional model):** Reads a stratified sample of redacted traces, discovers semantic/policy failures, and clusters everything into ranked **Failure Modes**.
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

### Step 5: Calibrate your AI judge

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

![Blind Calibration Review UI](../assets/screenshots/blind_review.png)

- **Once you label ~30 traces (with at least 5 held-out fails):**
  Switch to the **Calibration & Stats** tab (press `2`):
  - Your labels in `labels.jsonl` are split approximately 50/50 into **Tune** and **Held-Out**.
  - You see your judge's real **Catch Rate (TPR)**, **Pass Accuracy (TNR)**, a 2×2 **Confusion Matrix**, and a **Rogan–Gladen bias-corrected Production Pass Rate** (with honest `Inconclusive` warnings when the 95% confidence interval is too wide).
  - Click **Calibrate (`C`)**: `autoeval` rewrites the judge rubric using *only* Tune disagreements, then reports the change on held-out traces. Judge examples stay out of this split. Repeated comparisons can overfit it, so reserve fresh audit data.

![Calibration & Stats UI](../assets/screenshots/calibration_stats.png)

---

### Step 6: Run evals (Prod Health + Regression Gate)

```bash
# Run both Prod sample & Regression Set:
autoeval run

# Write scores back to Langfuse (idempotent — safe to re-run):
autoeval run --write-back

# Use in CI to block bad merges:
autoeval freeze  # once, after reviewing the suite
autoeval run --frozen --fail-under 0.85
```

The production estimate samples the local trace store. The regression score uses curated cases.
A trace may be in both groups. Each unique trace is judged once per run. Only a single calibrated
judge supports bias correction here. Composite pass rates use raw Wilson intervals.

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
