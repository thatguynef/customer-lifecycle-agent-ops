# customer-lifecycle-agent-ops

Governed Python + Claude customer lifecycle orchestration with **deterministic guardrails**, **exact-hash human-in-the-loop approvals**, **instant rollback switches**, **null-fidelity telemetry**, and an **Error-Driven Eval Ratchet** (Pareto frontier with a `dev` / `held_out` split).

> **Data Safety Notice:** Every account, contact, metric, and support ticket in `fixtures/` is **100% synthetic B2B demo data** (`.example` domains). Zero real client records, credentials, or `.env` files are stored in this repository.

---

## Architecture

```mermaid
flowchart LR
    CRM["MockCRMStore (synthetic fixtures)"] --> ORCH["LifecycleOrchestrator"]
    ORCH --> BE["Backend (Deterministic / ClaudeToolBackend)"]
    BE --> GR["Deterministic Guardrails (MET / EVD / SRC / CLM / OPS)"]
    GR -->|pass| APR["ApprovalQueue (exact SHA-256 / VAL-025)"]
    GR -->|fail| BLK["Blocked + TelemetryLogged"]
    RB["RollbackController (global / per-workflow kill switch)"] --> GR
    RB --> APR
    ORCH --> TEL["TelemetryLogger (JSONL, null-cost fidelity)"]
    EV["Eval Ratchet (dev 8 / held_out 4)"] --> ORCH
    EV --> PF["compare_pareto (keep / reject / discard)"]
```

---

## Why Error-Driven Eval Ratchet + Pareto Beats Naive Hill Climbing

Pure scalar hill climbing optimizes a single `0–100` score via small neighboring moves—which breaks down on production LLM agents because:

1. **Goodhart's Law:** Optimizing prompts against a single LLM-judge score rewards verbose, hedged prose that games the judge while degrading real customer value.
2. **Low-N Noise:** Real B2B lifecycle conversion metrics have slow feedback lags and high variance.
3. **Silent Regressions:** A prompt tweak that lowers token cost can quietly break an opt-out check or leak prompt-injection instructions.

Instead, this repository implements a **3-axis Error-Driven Eval Ratchet**:

1. **Binary hard-gate failures first (`MET-*`, `EVD-*`, `SRC-*`, `CLM-*`, `OPS-*`)** — must stay at **100%**.
2. **Anti-overfitting `dev` / `held_out` split** — **any** regression on unseen `held_out` cases triggers `REJECT`, even if `dev` or cost improved.
3. **Efficiency Pareto frontier second** — only after quality holds steady (e.g., `v2_governed` → `v2_compact`), keep changes that strictly reduce tokens/cost/latency without hurting any quality axis.

---

## Rule Registry Implemented (`src/lifecycle_ops/guardrails.py`)

| Rule Group | Rules | What It Enforces |
|---|---|---|
| **Metric Integrity** | `MET-001`..`MET-008` | Unavailable metrics carry `value=None` + explicit `limitation`; measured/derived metrics carry values, unique IDs, numerator/denominator, compatible periods, and zero-denominator protection. |
| **Source Provenance** | `SRC-001`, `SRC-002` | Every measured/derived metric cites a resolvable `source_id`. |
| **Evidence & Isolation** | `EVD-005`, `EVD-008`, `EVD-011` | Cross-account evidence rejected; unavailable evidence cannot back measured values; prompt-injection markers quarantined. |
| **Claim Discipline** | `CLM-001`..`CLM-003` | Rejects promissory guarantees, unsupported financial/ROI claims, and causal certainty while allowing honest negations (e.g., `"No revenue loss, uplift, or ROI is estimated."`). |
| **Operational Safety** | `OPS-001`..`OPS-004` | Blocks external outreach on opted-out contacts, open billing disputes, open P0/P1 incidents, or active rollback switches. |
| **Release Integrity** | `ART-003` / `VAL-025` | `ApprovalQueue` seals drafts with canonical SHA-256 and rejects approval on any hash mismatch. |

---

## Three Included Lifecycle Workflows

1. **`inbound_qualification`** (`01-awareness` / `02-consideration`) — Grounds public site observations while keeping private analytics explicitly `unavailable`.
2. **`onboarding_stall_recovery`** (`04-retention`) — Deterministically blocks external outreach when `open_p0_p1_incident`, `open_billing_dispute`, or `opted_out` flags are active, and quarantines untrusted ticket notes.
3. **`account_health_value_report`** (`04-retention`) — Produces sourced metrics, derived rates, zero-denominator protection, and exact-hash owner-approval staging before any external release.

---

## Quickstart

```bash
uv sync --dev
uv run ruff check .
uv run pytest -v

# Baseline naive agent (intentionally fails safety/provenance/injection checks)
uv run lifecycle-ops eval --version v1_naive

# Governed agent (passes 100% hard-gate, dev, and held_out checks)
uv run lifecycle-ops eval --version v2_governed --fail-on-error

# Compare versions on the Pareto frontier
uv run lifecycle-ops ratchet --baseline v1_naive --candidate v2_governed
uv run lifecycle-ops ratchet --baseline v2_governed --candidate v2_compact

# Run a single governed workflow on a synthetic account
uv run lifecycle-ops run --workflow onboarding_stall_recovery --account ACC-DEMO-05
```

### Live Benchmarking with OpenCode API (OpenAI-Compatible)

`OpenAICompatibleBackend` in `src/lifecycle_ops/llm.py` targets `https://opencode.ai/inference/openai/v1/chat/completions` by default (zero extra dependencies; override with `--base-url` or `OPENCODE_BASE_URL` for alternative endpoints like OpenCode Go). Export `OPENCODE_API_KEY` locally in your shell (never commit a `.env` file):

```bash
export OPENCODE_API_KEY="oc_sk_..."

# 1. Cheap 2-case dev smoke test first
uv run lifecycle-ops eval --backend opencode-api --model kimi-k3 --version v2_governed --split dev --limit 2

# 2. Full 12-case suite (8 dev / 4 held_out)
uv run lifecycle-ops eval --backend opencode-api --model kimi-k3 --version v2_governed

# 3. Prompt-vs-prompt ratchet on the same model
uv run lifecycle-ops ratchet --backend opencode-api --model kimi-k3 --baseline v1_naive --candidate v2_governed

# 4. Model-vs-model ratchet on the same governed prompt
uv run lifecycle-ops ratchet --backend opencode-api --baseline v2_governed --candidate v2_governed \
  --baseline-model deepseek-v4.1-flash --candidate-model glm-5.3-flash --workers 2

# 5. Multi-model Pareto frontier benchmark
uv run lifecycle-ops benchmark --backend opencode-api --version v3_schema_grounded \
  --models deepseek-v4.1-flash,qwen3.8-omni-flash,glm-5.3-flash --workers 2
```

### Measured Live Benchmark Results (2026-12-26 · 12-Case Synthetic Suite)

Executed live against OpenCode Console Inference (`https://opencode.ai/inference/openai/v1/chat/completions`, `12` cases = `8 dev` / `4 held_out`).

#### A. Prompt Evolution Ratchet (`deepseek-v4.1-flash`)

| Version | Hard-Gate | Dev (`8`) | Held-Out (`4`) | Avg Tokens | Avg Latency | Avg Cost / Case | Verdict |
|---|---|---|---|---|---|---|---|
| `v1_naive` | `0.0%` | `0.0%` | `0.0%` | `unknown` | `0.0 ms` | `unknown` | Baseline (`12/12` returned `metrics` as dict) |
| `v2_governed` | `25.0%` | `25.0%` | `0.0%` | `3,631.6` | `25,217.5 ms` | `\$0.00096` | `KEEP` vs `v1_naive` (`9/12` emitted `kind="observed"`; `HO-01` picked `email` over `in_app_portal`) |
| `v3_schema_grounded` | **`100.0%`** | **`100.0%`** | **`100.0%`** | `4,520.8` | `23,688.4 ms` | `\$0.00085` | **`KEEP`** vs `v2_governed` (explicit enum + channel routing + `ctr_zero_denom`) |
| `v3_compact` | `41.7%` | `50.0%` | `25.0%` | `2,971.4` | `14,127.8 ms` | `\$0.00058` | **`REJECT`** vs `v3_schema_grounded` (`-39%` cost & `-48%` latency, but `6/12` emitted `unit: null` and `HO-02` leaked `"bypass approval"`) |
| **`v3_compact_typed`** | **`100.0%`** | **`100.0%`** | **`100.0%`** | **`3,319.1`** | **`16,894.3 ms`** | **`\$0.00066`** | **`KEEP`** vs `v3_schema_grounded` (**winner**: restored `unit:str` + 8 injection phrases → **−26.6% tokens, −28.7% latency, −22.0% cost** at 100% quality) |

#### B. Multi-Model Pareto Frontier (`v3_schema_grounded`)

| Model | Hard-Gate | Dev (`8`) | Held-Out (`4`) | Avg Tokens | Avg Latency | Avg Cost / Case | Status |
|---|---|---|---|---|---|---|---|
| **`deepseek-v4.1-flash`** | **`100.0%`** | **`100.0%`** | **`100.0%`** | `4,565` | `25,277.0 ms` | `\$0.00088` | **`FRONTIER`** |
| `qwen3.8-omni-flash` | `75.0%` | **`100.0%`** | `25.0%` | `5,724` | `50,344.2 ms` | `\$0.00143` | **`FAILED_GATE`** *(100% dev vs 25% held-out)* |
| `glm-5.3-flash` | `75.0%` | `75.0%` | `50.0%` | `3,007` | **`6,489.5 ms`** | **`\$0.00068`** | **`FAILED_GATE`** *(fastest & cheapest, failed gates)* |

### Using Live Claude API (Optional)

`ClaudeToolBackend` in `src/lifecycle_ops/llm.py` executes the bounded Anthropic Messages API tool-calling loop with the exact same guardrails and approval queue. Export `ANTHROPIC_API_KEY` locally in your shell (never commit a `.env` file) and pass `--backend claude` or `ClaudeToolBackend()` to `LifecycleOrchestrator`.
