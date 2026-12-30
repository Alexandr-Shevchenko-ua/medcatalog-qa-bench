# medcatalog-qa-bench

Open-data benchmark and hybrid evaluation harness for **healthcare product catalog entity matching**, **clinical attribute conflict detection**, and **risk-weighted human-in-the-loop (HITL) routing**.

Built on **100% public-domain US FDA openFDA Device UDI records** (`CC0 1.0`, with proprietary D-U-N-S and GMDN fields explicitly stripped) and mature MIT/Apache OSS (`DuckDB`, `RapidFuzz`, `Pydantic v2`, `OpenTelemetry`, `pytest`, `ruff`).

> **Why this exists:** Throwing an LLM at every catalog row is slow and expensive; pure deterministic rules miss clinical safety conflicts (natural rubber latex vs. latex-free, reusable vs. single-use, multi-pack UoM mismatches) buried inside free-text hospital descriptions. This repo demonstrates a **two-stage hybrid architecture** with **fail-closed clinical routing**, **release-over-release evals**, **adversarial hard-negative regression tests**, and a **mutation CI gate** proving the evaluation suite catches regressions before shipping.

---

## Architecture

```mermaid
flowchart LR
    A["Incoming Hospital Row<br/>(messy description, partial flags, UoM)"] --> B["Stage 1: DuckDB SQL Blocking<br/>+ RapidFuzz Top-K Retrieval"]
    B --> C["Stage 1: Deterministic Safety Rules<br/>(structured Latex, Single-Use, Rx/OTC, UoM)"]
    C --> D{"Gray-Zone Trigger?<br/>(ambiguous match, prose risk, sibling SKU)"}
    D -- "No (41.7% of rows)<br/>$0.00 · ~7ms" --> F["Conservative Risk-Dampening<br/>& Selective Routing"]
    D -- "Yes (58.3% of rows)" --> E["Stage 2: Structured LLM Adjudicator<br/>(strict Pydantic JSON + 1 parse retry)"]
    E --> F
    F --> G1["AUTO_APPROVE<br/>(high conf, 0 conflicts)"]
    F --> G2["CONTENT_OPS_REVIEW<br/>(low conf, UoM/specialty, net-new)"]
    F --> G3["ESCALATE_CLINICAL<br/>(Latex / Single-Use / Rx-OTC conflict)"]
    F -.-> H["OpenTelemetry JSONL Spans<br/>(latency, tokens, cost, route)"]
```

### Reusable Core (`src/medcatalog_qa/core/`)
The evaluation and safety primitives are domain-agnostic and separated from the healthcare catalog adapter:
- `contracts.py` — strict Pydantic v2 (`extra="forbid"`) schemas for inputs, candidates, LLM outputs, decisions (with token usage), and metrics.
- `calibration.py` — conservative risk-dampening confidence heuristic (pre-temperature scaling, with fail-closed clinical prose/sibling-SKU cap and abstention-aware anchoring), Expected Calibration Error (`ECE`), reliability-bin diagnostics (`compute_reliability_bins`), auto-approve threshold sweeps (`sweep_auto_approve_thresholds`), Markdown calibration reporting, and asymmetric clinical risk scoring (`false_accept_clinical = 20×`, `missed_clinical_escalation = 5×`, `false_accept_ops = 5×`, `manual_review = 1×`).
- `router.py` — provider-agnostic adjudication router for standard public cloud APIs (`openai`, `anthropic`, `gemini`, `openrouter`), self-hosted OpenAI-compatible servers (`ollama`, `vllm`), and `deterministic` baseline, with env-var profile defaults (`OPENAI_MODEL`, `ANTHROPIC_MODEL`, `GEMINI_MODEL`, `*_BASE_URL`), strict JSON extraction, 1 retry on schema failure, and token/cost accounting (all cloud adapters covered by `httpx.MockTransport` tests).
- `tracing.py` — `OpenTelemetry` (`TracerProvider` + `JsonlSpanExporter`) recording `item_id`, `stage_used`, `provider`, `model_id`, `route`, `latency_ms`, `est_usd`, `parse_failed`, `input_tokens`, and `output_tokens` per item.
- `eval_runner.py` — release-over-release metrics, `failure_slices` breakdown by perturbation type, and automated CI release gate (`check_release_gate`).

---

## Benchmark Results (120 Open-Data FDA UDI Cases)

**Dataset (`data/`):**
- `data/openfda_master_catalog.jsonl`: **400** real FDA medical devices fetched from `https://api.fda.gov/device/udi.json` across 6+ specialties (Cardiovascular, Orthopedic, Anesthesiology, Radiology, General Hospital, General & Plastic Surgery).
- `data/openfda_unseen_pool.jsonl`: **46** real FDA devices excluded from the master catalog (zero brand/catalog overlap) to test **out-of-catalog abstention (`NO_MATCH`)**.
- `data/messy_holdout_v1.jsonl` (`seed=42`): **120** labeled diagnostic hospital-messiness cases (25 clean matches, 20 missing/mangled catalog & manufacturer aliases, 18 explicit structured conflicts, 24 free-text narrative clinical/UoM conflicts, 18 specialty misclassifications, and 15 real out-of-catalog devices).

### Verified Deterministic Baseline & Live Cloud API Evaluation (`reports/comparison_120.md`)

| Run | Provider / Model | Block R@5 | Match F1 | Abstain Acc | Conflict F1 | Clinical Recall | ECE ↓ | Auto-Appr | Auto-Appr Err ↓ | Risk / 1k ↓ | p50 / p95 ms | Parse Fail | USD / 1k | Gate |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `deterministic_baseline` | DuckDB + RapidFuzz + Rules | 1.000 | **0.995** | 1.000 | 0.750 | 0.467 (14/30) | 0.256 | 26.7% | **0.0%** | 1,266.7 | 6.6 / 10.4 | 0.0% | $0.000 | **PASS** |
| `hybrid_claude_haiku` | `anthropic/claude-haiku-4-5-20251001` (58.3% Stage 2) | 1.000 | 0.918 | 1.000 | **0.846** | 0.533 (16/30) | **0.144** | **32.5%** | **0.0%** | 1,141.7 | 2805 / 3714 | 0.0% | $1.947 | **BLOCKED** |
| `hybrid_gpt41_mini` | `openai/gpt-4.1-mini` (58.3% Stage 2) | 1.000 | 0.877 | 1.000 | 0.776 | **0.967** (29/30) | 0.177 | 31.7% | 18.4% | **1,100.0** | 2702 / 4577 | 0.0% | **$0.538** | **BLOCKED** |

*Key Empirical Findings & Calibration Sweeps (`reports/calibration_sweep_claude.md`, `reports/calibration_sweep_gpt41mini.md`):*
1. **Release gate caught real production regressions on both fast-tier models:** Neither fast cloud model was blindly promoted. `claude-haiku-4-5-20251001` (`$1.95/1k`) delivered the best calibration (`ECE = 0.144`), highest `Conflict F1` (`0.846`), and **`0.0%` auto-approve error across every threshold `>= 0.75`**, but over-abstained on `narrative_latex_conflict` / `narrative_single_use_conflict` (`Clinical Recall = 0.533`, blocked by `< 0.750` gate). Conversely, `gpt-4.1-mini` (`$0.54/1k`, 3.6× cheaper) jumped clinical conflict recall to **`0.967` (`29/30` vs. `14/30` baseline)**, but over-abstained on `specialty_mismatch` and showed overconfident auto-approvals (`18.4%` error at `threshold = 0.88`, blocked by `> 5%` gate).
2. **Threshold sweep impact (`medcatalog calibration-report`):** Raising `gpt-4.1-mini`'s auto-approve threshold from `0.88` to **`0.95`** drops its auto-approve error rate from **`18.4% -> 3.3%`** and cuts asymmetric `Risk/1k` from **`1,100.0 -> 825.0`** (`25.0%` auto-approve rate) without changing a single prompt token.
3. **Stage 1 routing split & adversarial hard-negative coverage:** Across the 120 holdout cases, Stage 1 resolves **50/120 (41.7%)** deterministically at `$0.000` (`p95 = 10.4 ms`) and routes **70/120 (58.3%)** to Stage 2. `messy_holdout_v1.jsonl` is preserved unchanged for release-over-release comparability, while `tests/test_adversarial_hard_negatives.py` explicitly locks down **filled-flag-vs-prose contradictions** (with negated-prose non-false-positive controls) and **same-brand sibling-SKU hard negatives** (`HS-CS-AT-02002` vs. `HS-CS-AT-02001`, `14Fr`/`16Fr`/`18Fr`).

### Projected Cloud Unit Economics (Measured Prompt Profile)
Measuring `build_adjudication_prompt` (`chars // 4`) over the exact **70 Stage-2 gray-zone prompts** (`70 / 120 = 58.33%` invocation rate; measured mean **1,579 input tokens**) with a compact **100 output tokens** assumption (~400 chars for `LLMAdjudicationOutput`), Stage 1 filtering eliminates **41.7% of LLM spend**:

| Cloud Model (Published List Rates in `router.py`) | Hybrid Cost / 1k Items (58.33% Stage 2) | All-LLM Cost / 1k Items (100%) |
| --- | ---: | ---: |
| `gemini-2.5-flash` | **$0.422** | $0.724 |
| `gpt-4.1-mini` | **$0.462** | $0.792 |
| `claude-haiku-4-5-20251001` (Bedrock / Anthropic) | **$1.213** | $2.079 |
| `gemini-2.5-pro` | **$1.735** | $2.974 |
| `gpt-4.1` | **$2.309** | $3.958 |
| `claude-sonnet-4-5` (Bedrock / Anthropic) | **$3.638** | $6.237 |

*(Formula: `(1579 * in_rate + 100 * out_rate) / 1000`, multiplied by `70/120` for hybrid. Excludes Bedrock 50% Batch Inference and Prompt Caching discounts.)*

---

## Quickstart (Zero-Key Reproducible in <30s)

```bash
# 1. Install dependencies with uv
uv sync --extra dev

# 2. Run linter and full unit + integration + adversarial test suite (32 tests, zero API keys)
uv run ruff check src tests
uv run pytest -v

# 3. Run the zero-key deterministic benchmark & CI release gate
uv run medcatalog eval --provider deterministic --label deterministic_baseline \
  --out reports/deterministic_baseline.json --gate

# 4. Generate auto-approve threshold-sweep & reliability-bin calibration report
uv run medcatalog calibration-report \
  --decisions reports/deterministic_baseline.decisions.jsonl \
  --out reports/calibration_deterministic.md

# 5. Run the mutation CI gate (verifies healthy baseline passes, then injects latex & single-use regressions and proves the gate catches both)
uv run medcatalog mutation-gate
```

### Running with Public Cloud API Profiles (Env-Configured) or Local Models
Each cloud provider reads its API key plus optional `*_MODEL` and `*_BASE_URL` environment variables (overridable via `--model` and `--base-url`):

```bash
# Anthropic (Claude — defaults: ANTHROPIC_MODEL=claude-haiku-4-5-20251001)
export ANTHROPIC_API_KEY=...
export ANTHROPIC_MODEL=claude-haiku-4-5-20251001
uv run medcatalog eval --provider anthropic --label hybrid_claude_haiku --concurrency 4 \
  --baseline reports/deterministic_baseline.json --out reports/hybrid_claude_haiku.json --gate

# OpenAI (defaults: OPENAI_MODEL=gpt-4.1-mini)
export OPENAI_API_KEY=...
export OPENAI_MODEL=gpt-4.1-mini
uv run medcatalog eval --provider openai --label hybrid_gpt41_mini --concurrency 4 \
  --baseline reports/deterministic_baseline.json --out reports/hybrid_gpt41_mini.json --gate

# Google Gemini (defaults: GEMINI_MODEL=gemini-2.5-flash)
export GEMINI_API_KEY=...
export GEMINI_MODEL=gemini-2.5-flash
uv run medcatalog eval --provider gemini --label hybrid_gemini_flash --concurrency 4 \
  --baseline reports/deterministic_baseline.json --out reports/hybrid_gemini_flash.json --gate

# Local Ollama (zero API key; defaults: OLLAMA_MODEL=llama3.1:8b)
uv run medcatalog eval --provider ollama --label local_ollama --gate

# Compare baseline against live cloud runs
uv run medcatalog compare \
  --inputs reports/deterministic_baseline.json reports/hybrid_claude_haiku.json \
  --out reports/comparison_120.md

# Re-fetch fresh CC0 openFDA UDI records & rebuild holdout
uv run medcatalog fetch
uv run medcatalog build-holdout --seed 42
```

### Engineering Deep Dive
Read **[docs/ENGINEERING_MEMO.md](docs/ENGINEERING_MEMO.md)** for a 1-page analysis of:
1. Five real failure modes caught during development and adversarial hard-negative testing (separating **data vs. prompt vs. pipeline/calibration root causes**).
2. **Snowflake Cortex vs. AWS Bedrock** architectural trade-offs for healthcare catalog pipelines (assessed from public documentation & pricing).
3. Risk-weighted routing math, v1 scope boundaries, and v2 hardening roadmap.

---

## Data Provenance & Compliance Notice
- Source: **U.S. FDA openFDA Device UDI API** (`https://api.fda.gov/device/udi.json`), licensed under **CC0 1.0 Universal (Public Domain)**.
- **Proprietary field stripping:** `labeler_duns_number` (Dun & Bradstreet) and `gmdn_terms` (GMDN Agency copyright) are explicitly excluded during ingestion (`fetch_openfda.py`) and verified absent by `tests/test_blocking_and_rules.py`.
- **Medical disclaimer:** Do not rely on openFDA data or this benchmark for clinical decision-making or patient care.
- **License:** MIT (`LICENSE`).
