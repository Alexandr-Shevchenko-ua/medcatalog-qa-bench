"""Core Pydantic v2 contracts for catalog QA, conflict detection, and calibrated routing."""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class RouteAction(StrEnum):
    AUTO_APPROVE = "auto_approve"
    CONTENT_OPS_REVIEW = "content_ops_review"
    ESCALATE_CLINICAL = "escalate_clinical"


class ConflictType(StrEnum):
    LATEX_NRL = "latex_nrl_contradiction"
    SINGLE_USE = "single_use_contradiction"
    UOM_PACKAGING = "uom_packaging_mismatch"
    RX_OTC = "rx_otc_contradiction"
    CLASSIFICATION_MISMATCH = "classification_mismatch"


class ConflictSeverity(StrEnum):
    HIGH_CLINICAL = "high_clinical"
    MEDIUM_OPS = "medium_ops"
    LOW_INFO = "low_info"


class MasterDeviceRecord(BaseModel):
    """CC0-clean FDA UDI master catalog record (D-U-N-S and GMDN strictly excluded)."""

    model_config = ConfigDict(extra="forbid")

    record_id: str = Field(..., description="openFDA public_device_record_key")
    brand_name: str = ""
    version_or_model_number: str = ""
    catalog_number: str = ""
    company_name: str = ""
    device_description: str = ""
    is_single_use: bool | None = None
    is_labeled_as_nrl: bool | None = None
    is_labeled_as_no_nrl: bool | None = None
    is_rx: bool | None = None
    is_otc: bool | None = None
    device_count_in_base_package: int | None = None
    product_code: str = ""
    product_code_name: str = ""
    device_class: str = ""
    medical_specialty: str = ""


class IncomingHospitalItem(BaseModel):
    """Messy hospital / supplier catalog row submitted to Content Ops QA."""

    model_config = ConfigDict(extra="forbid")

    item_id: str
    raw_brand_name: str = ""
    raw_catalog_number: str = ""
    raw_manufacturer: str = ""
    raw_description: str = ""
    stated_single_use: bool | None = None
    stated_contains_latex: bool | None = None
    stated_is_rx: bool | None = None
    stated_unit_of_measure: str = "EA"
    stated_units_per_pack: int | None = None
    stated_medical_specialty: str = ""


class HoldoutCase(BaseModel):
    """Labeled benchmark case with explicit perturbation provenance."""

    model_config = ConfigDict(extra="forbid")

    case_id: str
    incoming: IncomingHospitalItem
    expected_master_id: str | None = Field(
        default=None, description="None indicates an out-of-catalog / net-new device."
    )
    expected_conflicts: list[ConflictType] = Field(default_factory=list)
    expected_specialty: str = ""
    expected_route: RouteAction = RouteAction.AUTO_APPROVE
    perturbation_tags: list[str] = Field(default_factory=list)


class BlockingCandidate(BaseModel):
    """Candidate master record produced by DuckDB blocking + RapidFuzz scoring."""

    model_config = ConfigDict(extra="forbid")

    master_id: str
    brand_name: str
    catalog_number: str
    company_name: str
    medical_specialty: str
    device_description: str
    is_single_use: bool | None = None
    is_labeled_as_nrl: bool | None = None
    is_labeled_as_no_nrl: bool | None = None
    is_rx: bool | None = None
    is_otc: bool | None = None
    device_count_in_base_package: int | None = None
    lexical_score: float = Field(..., ge=0.0, le=1.0)
    catalog_exact: bool = False
    blocking_reason: str = ""


class ConflictFinding(BaseModel):
    model_config = ConfigDict(extra="forbid")

    conflict_type: ConflictType
    severity: ConflictSeverity
    evidence: str
    source: str = Field(..., description="'rule' or 'llm'")


class LLMAdjudicationOutput(BaseModel):
    """Strict structured JSON schema enforced on LLM adjudication calls."""

    model_config = ConfigDict(extra="forbid")

    matched_master_id: str | None = None
    predicted_specialty: str = ""
    conflicts: list[ConflictType] = Field(default_factory=list)
    confidence: float = Field(..., ge=0.0, le=1.0)
    rationale: str = Field(..., max_length=600)


class ProviderCallResult(BaseModel):
    """Standardized telemetry returned by any LLM or deterministic provider."""

    model_config = ConfigDict(extra="forbid")

    provider_name: str
    model_id: str
    parsed: LLMAdjudicationOutput | None = None
    raw_text: str = ""
    parse_failed: bool = False
    parse_error: str | None = None
    latency_ms: float = Field(default=0.0, ge=0.0)
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    estimated_cost_usd: float = Field(default=0.0, ge=0.0)


class QADecision(BaseModel):
    """Final end-to-end decision for one hospital item."""

    model_config = ConfigDict(extra="forbid")

    item_id: str
    matched_master_id: str | None = None
    predicted_specialty: str = ""
    conflicts: list[ConflictFinding] = Field(default_factory=list)
    raw_confidence: float = Field(..., ge=0.0, le=1.0)
    calibrated_confidence: float = Field(..., ge=0.0, le=1.0)
    route: RouteAction
    stage_used: str = Field(..., description="'stage1_deterministic' or 'stage2_llm_hybrid'")
    top_candidates_count: int = 0
    provider_name: str = "deterministic"
    model_id: str = "rules+duckdb+rapidfuzz"
    parse_failed: bool = False
    latency_ms: float = 0.0
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    estimated_cost_usd: float = 0.0
    rationale: str = ""


class CalibrationThresholds(BaseModel):
    """Risk-weighted routing thresholds (separating high-risk clinical items from routine ops)."""

    model_config = ConfigDict(extra="forbid")

    auto_approve_min_conf: float = Field(default=0.88, ge=0.0, le=1.0)
    review_min_conf: float = Field(default=0.55, ge=0.0, le=1.0)
    false_accept_clinical_cost: float = Field(default=20.0, gt=0.0)
    false_accept_ops_cost: float = Field(default=5.0, gt=0.0)
    manual_review_cost: float = Field(default=1.0, gt=0.0)


class ThresholdSweepRow(BaseModel):
    """Single operating point in an auto-approve confidence threshold sweep."""

    model_config = ConfigDict(extra="forbid")

    threshold: float = Field(..., ge=0.0, le=1.0)
    auto_approve_count: int = Field(..., ge=0)
    auto_approve_rate: float = Field(..., ge=0.0, le=1.0)
    auto_approve_precision: float | None = Field(default=None, ge=0.0, le=1.0)
    auto_approve_error_rate: float = Field(..., ge=0.0, le=1.0)
    expected_risk_per_1k: float = Field(..., ge=0.0)


class ReliabilityBin(BaseModel):
    """Summary statistics for one equally spaced confidence calibration bin."""

    model_config = ConfigDict(extra="forbid")

    bin_label: str
    lower: float = Field(..., ge=0.0, le=1.0)
    upper: float = Field(..., ge=0.0, le=1.0)
    count: int = Field(..., ge=0)
    avg_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    empirical_accuracy: float | None = Field(default=None, ge=0.0, le=1.0)
    abs_gap: float | None = Field(default=None, ge=0.0, le=1.0)


class EvalMetrics(BaseModel):
    """Release-over-release evaluation summary across matching, conflicts, calibration, and cost."""

    model_config = ConfigDict(extra="forbid")

    run_label: str
    provider_name: str
    model_id: str
    total_cases: int
    blocking_recall_at_k: float
    match_precision: float
    match_recall: float
    match_f1: float
    no_match_abstention_accuracy: float
    conflict_precision: float
    conflict_recall: float
    conflict_f1: float
    clinical_conflict_recall: float
    classification_accuracy: float
    ece: float = Field(..., description="Expected Calibration Error across 10 bins")
    auto_approve_rate: float
    auto_approve_error_rate: float
    expected_risk_per_1k: float
    llm_invocation_rate: float
    parse_failure_rate: float
    p50_latency_ms: float
    p95_latency_ms: float
    est_usd_per_1k_items: float
    failure_slices: dict[str, Any] = Field(default_factory=dict)
