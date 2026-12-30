# Engineering Memo: Hybrid Healthcare Catalog QA Under Clinical Risk

**Scope:** Open-data proof-of-architecture for messy hospital catalog matching, clinical attribute conflict detection, classification review, risk-weighted routing, adversarial hard-negative testing, and release-over-release evaluation on 400 real US FDA UDI devices + 120 diagnostic holdout/unseen cases.

---

## 1. Core Architectural Thesis

In healthcare supply chains, catalog errors are **asymmetric**: auto-approving a hidden latex or single-use contradiction risks patient safety and OR stoppage (`20×` weight), dumping a clinical conflict into routine ops review without escalation delays clinical triage (`5×` weight), while routine manual review has a bounded fixed cost (`1×`).

- **Pure deterministic rules** (`DuckDB` SQL blocking + `RapidFuzz` + structured checks) achieve **`1.000` blocking recall@5**, **`0.995` match F1**, **`1.000` abstention accuracy** on unseen devices, **`0.0%` auto-approve error rate**, and `$0.000` cost in **`6.6 ms` p50 / `10.4 ms` p95** (`reports/deterministic_baseline.json`) — catching `14/14` structured clinical conflicts and `36/60` total conflicts, while missing free-text narrative clinical and UoM contradictions (`clinical_conflict_recall = 0.467`, `conflict_f1 = 0.750`, `expected_risk_per_1k = 1,266.7`).
- **Pure LLM on every row** wastes **41.7%** of token spend (`50/120` rows) on clean exact matches and structured flag conflicts that SQL + rules already resolve deterministically.
- **Two-stage hybrid + fail-closed routing** short-circuits **41.7%** (`50/120`) of rows at Stage 1 (`$0.000`), invokes strict-Pydantic JSON LLM adjudication only on the **58.3%** (`70/120`) gray zone, and preserves Stage 1 `HIGH_CLINICAL` findings even if Stage 2 omits them (verified offline in `tests/test_pipeline_and_eval.py`). Live Cloud API lift numbers are reproduced directly via `--provider anthropic | openai | gemini` and `medcatalog compare` (see `README.md` and `reports/comparison_120.md`).

---

## 2. Five Real Failure Modes Caught & Hardened (Data vs. Prompt vs. Pipeline)

| # | Failure Mode / Boundary | Root Cause Layer | Fix & Verified Invariant |
|---|---|---|---|
| **1** | Stage 2 LLM could not cross-check free-text hospital descriptions against FDA structured clinical flags (`is_labeled_as_no_nrl`, `is_single_use`, `device_count_in_base_package`). | **Pipeline / Schema** — `BlockingCandidate` initially carried only text descriptions without master FDA clinical booleans/pack counts. | Added all 6 FDA master clinical attributes to `BlockingCandidate` + explicit prompt cross-check rules in `router.py` (covering both multi-pack prose vs. `EA` and `qty one` unpacked from multi-packs). |
| **2** | Initial deterministic Stage 1 auto-approved narrative conflict rows whenever lexical similarity `>= 0.95`, despite missing structured clinical flags alongside uninspected free text. | **Fail-Closed Routing Invariant** — Stage 1 treated high lexical score alone as sufficient for `AUTO_APPROVE`. | Added fail-closed `unstructured_clinical_risk` cap (`<= 0.78` in `calibration.py`, below `0.88` threshold). Verified deterministic `auto_approve_error_rate = 0.0%` across all 120 holdout cases (`0/32` errors). |
| **3** | Post-hoc `calibrate_confidence` initially penalized `NO_MATCH` abstentions for low `lexical_top1` and narrow candidate gaps between irrelevant candidates. | **Calibration Math** — low `top1` is evidence *for* abstention, not against it. Heuristic risk-dampening must also stay cleanly separated from fitted statistical temperature scaling. | Added `is_abstention=(matched_master_id is None)` anchoring on `1 - top1` without gap penalty (`tests/test_contracts_and_calibration.py`). |
| **4** | **Filled-flag-vs-prose contradictions:** Supplier ERP feeds often populate default flags (e.g., `stated_contains_latex=False`, `stated_single_use=True`, `stated_units_per_pack=1`) that agree with FDA master while `raw_description` states `"contains natural rubber latex sealing cuff"` or `"autoclavable reusable"`. | **Stage 1 Routing Boundary** — checking only `stated_* is None` allowed exact-catalog matches with filled default flags and contradictory prose to short-circuit at Stage 1 without LLM review. | Added `_has_prose_flag_contradiction` in `pipeline.py` as a fail-closed routing guard (never emits regex findings directly; caps Stage 1 `<= 0.78` and escalates to Stage 2 while ignoring negated phrases like `"not made with natural rubber latex"` and inherited master wording). Covered by 4 tests in `tests/test_adversarial_hard_negatives.py`. |
| **5** | **Same-brand sibling-SKU hard negatives:** A 1-digit SKU variant on a long catalog number (`HS-CS-AT-02002` vs. FDA `HS-CS-AT-02001`) or neighboring catheter size (`18Fr` vs. `14Fr`/`16Fr` master family) scores `>= 0.90–0.95` lexically despite `catalog_exact=False`. | **Entity Resolution / Clinical Ambiguity** — in medical catalogs, a 1-digit SKU substitution frequently denotes a clinically distinct gauge, length, or connector rather than a typo. | Added `_has_sibling_sku_mismatch` in `pipeline.py` to cap non-prefix SKU substitutions fail-closed (`<= 0.78`, `CONTENT_OPS_REVIEW`) in Stage 1 and force Stage 2 abstention review. Covered by 3 tests in `tests/test_adversarial_hard_negatives.py`. |

---

## 3. Known v1 Limitations & Production Hardening Roadmap (v2)

Being explicit about what `messy_holdout_v1.jsonl` (preserved unchanged at 120 cases for release comparability) does and does not yet cover:
1. **Filled-flag-vs-prose & sibling-SKU scale evaluation:** Both failure classes are now guarded in `pipeline.py` and locked down by unit/integration tests (`tests/test_adversarial_hard_negatives.py`), while `messy_holdout_v1.jsonl` remains untouched so release-over-release metrics stay directly comparable. A production v2 benchmark should add a dedicated 40–60 case live holdout slice for these two classes and measure Cloud API precision/recall under prompt iteration.
2. **Statistical calibration:** `calibrate_confidence` is currently a conservative risk-dampening heuristic (intentionally under-confident on missing-catalog matches); true temperature or isotonic scaling requires fitting on an independent validation split of Content Ops adjudications.
3. **Live Cloud API multi-model bake-off (`reports/comparison_120.md`):** Live runs on `anthropic/claude-haiku-4-5-20251001` (`$1.947/1k`, `p50=2.81s`, `ECE=0.144`, `Conflict F1=0.846`, `0.0%` auto-approve error across all thresholds `>=0.75`, but `Clin Recall=0.533` due to abstention on narrative latex/single-use) vs. `openai/gpt-4.1-mini` (`$0.538/1k`, `p50=2.70s`, **`Clin Recall=0.967` (`29/30`)**, but `18.4%` auto-approve error at `threshold=0.88` — reduced to **`3.3%`** and `Risk/1k=825.0` at `threshold=0.95` via `medcatalog calibration-report`) prove why release gating and threshold sweeps are mandatory before production promotion. Next iteration: preserve Stage-1 exact-catalog anchor in the Stage-2 prompt (to eliminate `specialty_mismatch` / narrative over-abstention) and run a strong-tier (`claude-sonnet-4-5` / `gpt-4.1`) pass.

---

## 4. Architecture Assessment: Snowflake Cortex vs. AWS Bedrock

> *Honesty disclosure:* Derived from public Snowflake & AWS documentation and published pricing — not a claim of hands-on production operation in either managed service.

| Dimension | Snowflake Cortex AI (SQL-Native) | AWS Bedrock (Claude + API/Batch) | Recommendation for Catalog QA |
|---|---|---|---|
| **Data Gravity & HIPAA BAA** | Eligible Enterprise BAA; catalog tables stay inside Snowflake RBAC perimeter with zero S3 egress. | Eligible AWS BAA + PrivateLink + KMS + IAM; requires moving gray-zone batches via S3/VPC boundary. | **Stage 1 blocking** always belongs in Snowflake SQL; evaluate whether gray-zone egress is already inside VPC. |
| **Structured Outputs & Parse Reliability** | `AI_COMPLETE` / `AI_EXTRACT` map cleanly to `VARIANT` columns, but strict JSON-schema enforcement varies by endpoint. | Native **Strict Tool Use / Structured Outputs** for Claude enforces Pydantic-equivalent JSON schemas at decoding time. | **Bedrock wins** for strict multi-field clinical contracts where malformed JSON increases ops review load. |
| **Unit Economics & Backfills** | Billed in **AI Credits** (~$2.00–$2.20/credit) **plus** warehouse compute; unblocked SQL scans can spike spend. | Direct per-token billing + **Prompt Caching** + **50% Batch Inference discount** via S3 for overnight backfills (~$0.61/1k Haiku hybrid batch). | **Bedrock wins** for multi-model routing (Haiku default + Sonnet escalation) and large backfills; **Cortex wins** when zero-egress SQL simplicity dominates small incremental volumes. |
| **Release-over-Release Evals & Tracing** | Harder to run isolated PR mutation CI gates without mocking warehouse calls. | Clean local/CI execution via provider abstraction (`router.py`) + OpenTelemetry spans (`tracing.py`). | Keep **contracts, routing, and evals provider-agnostic** so swapping Cortex ↔ Bedrock is a 1-file adapter change. |

---

## 5. Mutation Governance & Modular Extension

- **Mutation CI Gate (`medcatalog mutation-gate`):** First asserts the healthy deterministic baseline passes its own gate (`structured_clinical_recall=1.000`, `overall_clinical_recall=0.467`, `auto_approve_error_rate=0.0%`, `expected_risk_per_1k=1,266.7`), then disables `strict_latex_rule` and `strict_single_use_rule` in turn and proves `check_release_gate` rejects both (`clinical_conflict_recall 0.467 → 0.300`, `auto_approve_error_rate 0.0% → 13.5%`, `expected_risk_per_1k 1,266.7 → 2,058.3`).
- **Modular Reuse:** Because `core/{contracts,calibration,router,tracing,eval_runner}.py` has zero dependency on openFDA, the same core extends directly to other confidence-calibrated HITL routing and evaluation workloads by swapping only `adapters/`.
