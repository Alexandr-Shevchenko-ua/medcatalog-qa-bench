"""Hybrid two-stage QA pipeline: DuckDB+RapidFuzz + deterministic rules -> LLM gray zone."""

from __future__ import annotations

import re
import time
from typing import Any, Protocol

from medcatalog_qa.adapters.medcatalog.blocking import CatalogBlocker, normalize_catalog
from medcatalog_qa.adapters.medcatalog.rules import (
    detect_deterministic_conflicts,
    severity_for_conflict,
)
from medcatalog_qa.core.calibration import calibrate_confidence, decide_route
from medcatalog_qa.core.contracts import (
    BlockingCandidate,
    CalibrationThresholds,
    ConflictFinding,
    HoldoutCase,
    IncomingHospitalItem,
    MasterDeviceRecord,
    ProviderCallResult,
    QADecision,
)
from medcatalog_qa.core.tracing import record_decision_attributes

_LATEX_NEG_RE = re.compile(
    r"\b(?:latex[-\s]?free|non[-\s]?latex|"
    r"not\s+made\s+with\s+natural\s+rubber(?:\s+latex)?|"
    r"without\s+(?:natural\s+rubber\s+)?latex|no\s+natural\s+rubber)\b",
    re.IGNORECASE,
)
_LATEX_POS_RE = re.compile(
    r"\b(?:natural\s+rubber(?:\s+latex)?|caoutchouc|"
    r"contains\s+(?:natural\s+rubber\s+)?latex|"
    r"made\s+with\s+(?:natural\s+rubber\s+)?latex)\b",
    re.IGNORECASE,
)
_REUSABLE_PROSE_RE = re.compile(
    r"\b(?:reusable|autoclavable|reprocessable|multi[-\s]?(?:use|patient)|steam\s+steriliz\w*)\b",
    re.IGNORECASE,
)
_SINGLE_USE_PROSE_RE = re.compile(
    r"\b(?:single[-\s]?use|disposable|single[-\s]?patient\s+use\s+only|"
    r"do\s+not\s+(?:reuse|resterilize))\b",
    re.IGNORECASE,
)
_MULTIPACK_PROSE_RE = re.compile(
    r"\b(?:carton|box|pack|case)\s+(?:of|containing)\s+"
    r"(?:\d+|two|three|four|five|six|ten|twelve|twenty(?:[-\s]four)?|fifty|hundred)\b",
    re.IGNORECASE,
)
_SINGLE_UNIT_PROSE_RE = re.compile(
    r"\b(?:single\s+loose\s+unit|single[-\s]?piece\s+unit|"
    r"qty\s+(?:1|one)\b|one\s+piece\s+only)\b",
    re.IGNORECASE,
)


def _has_prose_flag_contradiction(
    incoming: IncomingHospitalItem,
    master: MasterDeviceRecord | None,
) -> bool:
    """Detect populated structured flags contradicted by hospital free-text prose.

    This is a fail-closed routing guard (not a regex rule engine): it never emits
    findings directly, but prevents Stage 1 from silently auto-approving rows where
    hospital prose contradicts populated supplier flags and forces Stage 2 review.
    """
    in_desc = incoming.raw_description.strip()
    if not in_desc:
        return False
    master_desc = master.device_description if master is not None else ""

    if incoming.stated_contains_latex is False:
        cleaned_in = _LATEX_NEG_RE.sub(" ", in_desc)
        cleaned_master = _LATEX_NEG_RE.sub(" ", master_desc)
        if _LATEX_POS_RE.search(cleaned_in) and not _LATEX_POS_RE.search(cleaned_master):
            return True
    elif incoming.stated_contains_latex is True:
        if _LATEX_NEG_RE.search(in_desc) and not _LATEX_NEG_RE.search(master_desc):
            return True

    if incoming.stated_single_use is True:
        if _REUSABLE_PROSE_RE.search(in_desc) and not _REUSABLE_PROSE_RE.search(master_desc):
            return True
    elif incoming.stated_single_use is False:
        if _SINGLE_USE_PROSE_RE.search(in_desc) and not _SINGLE_USE_PROSE_RE.search(master_desc):
            return True

    if incoming.stated_units_per_pack == 1:
        if _MULTIPACK_PROSE_RE.search(in_desc) and not _MULTIPACK_PROSE_RE.search(master_desc):
            return True
    elif incoming.stated_units_per_pack is not None and incoming.stated_units_per_pack > 1:
        if _SINGLE_UNIT_PROSE_RE.search(in_desc) and not _SINGLE_UNIT_PROSE_RE.search(master_desc):
            return True

    return False


def _has_sibling_sku_mismatch(
    incoming: IncomingHospitalItem,
    top1: BlockingCandidate | None,
) -> bool:
    """Detect non-prefix catalog substitutions (e.g., same-brand sibling-SKU variants)."""
    if top1 is None or top1.catalog_exact:
        return False
    in_cat = normalize_catalog(incoming.raw_catalog_number)
    if not in_cat:
        return False
    cand_variants = [
        normalize_catalog(part)
        for part in re.split(r"[;,/]+", top1.catalog_number)
        if normalize_catalog(part)
    ]
    if not cand_variants:
        return False
    return all(
        not variant.startswith(in_cat) and not in_cat.startswith(variant)
        for variant in cand_variants
    )


class AdjudicationProvider(Protocol):
    """Protocol expected from any Stage 2 LLM or mock adjudication provider."""

    def adjudicate(
        self,
        incoming: IncomingHospitalItem,
        candidates: list[BlockingCandidate],
        rule_findings: list[ConflictFinding],
        available_specialties: list[str],
    ) -> ProviderCallResult: ...


class MedCatalogQAPipeline:
    """Two-stage hybrid catalog QA pipeline with calibrated routing."""

    def __init__(
        self,
        master_records: list[MasterDeviceRecord],
        provider: AdjudicationProvider | None,
        thresholds: CalibrationThresholds | None = None,
        tracer: Any = None,
        use_llm_on_gray_zone: bool = True,
        strict_latex_rule: bool = True,
        top_k: int = 5,
        strict_single_use_rule: bool = True,
    ) -> None:
        self.master_records = master_records
        self.master_by_id: dict[str, MasterDeviceRecord] = {
            rec.record_id: rec for rec in master_records
        }
        self.available_specialties = sorted(
            {rec.medical_specialty for rec in master_records if rec.medical_specialty}
        )
        self.provider = provider
        self.thresholds = thresholds or CalibrationThresholds()
        self.tracer = tracer
        self.use_llm_on_gray_zone = use_llm_on_gray_zone
        self.strict_latex_rule = strict_latex_rule
        self.strict_single_use_rule = strict_single_use_rule
        self.top_k = top_k
        self.blocker = CatalogBlocker(master_records)

    def _should_invoke_stage2(
        self,
        incoming: IncomingHospitalItem,
        candidates: list[BlockingCandidate],
        top1_score: float,
        lexical_gap: float,
    ) -> bool:
        if not self.use_llm_on_gray_zone or self.provider is None:
            return False

        top1 = candidates[0] if candidates else None
        if top1 is None:
            return False

        ambiguous_score = 0.35 <= top1_score < 0.92
        narrow_gap = len(candidates) > 1 and lexical_gap < 0.12
        missing_catalog_exact = not top1.catalog_exact and top1_score >= 0.35
        unstructured_clinical_risk = (
            incoming.stated_contains_latex is None
            or incoming.stated_single_use is None
            or incoming.stated_units_per_pack is None
        ) and len(incoming.raw_description.strip()) >= 25
        top1_master = self.master_by_id.get(top1.master_id)
        prose_flag_contradiction = _has_prose_flag_contradiction(incoming, top1_master)
        specialty_suspect = (
            not incoming.stated_medical_specialty.strip()
            or incoming.stated_medical_specialty.strip().lower()
            != top1.medical_specialty.strip().lower()
        ) and (not top1.catalog_exact or top1_score < 0.92)

        return (
            ambiguous_score
            or narrow_gap
            or missing_catalog_exact
            or unstructured_clinical_risk
            or prose_flag_contradiction
            or specialty_suspect
        )

    def _run_item(
        self, incoming: IncomingHospitalItem
    ) -> tuple[QADecision, list[BlockingCandidate]]:
        t0 = time.perf_counter()
        candidates = self.blocker.retrieve(incoming, top_k=self.top_k)
        top1 = candidates[0] if candidates else None
        top1_score = top1.lexical_score if top1 else 0.0
        top2_score = candidates[1].lexical_score if len(candidates) > 1 else 0.0
        lexical_gap = max(0.0, top1_score - top2_score)

        if top1 is None or (not top1.catalog_exact and top1_score < 0.35):
            stage1_master_id: str | None = None
        else:
            stage1_master_id = top1.master_id

        stage1_master = (
            self.master_by_id.get(stage1_master_id) if stage1_master_id else None
        )
        rule_findings = detect_deterministic_conflicts(
            incoming,
            stage1_master,
            strict_latex_rule=self.strict_latex_rule,
            strict_single_use_rule=self.strict_single_use_rule,
        )

        if self._should_invoke_stage2(incoming, candidates, top1_score, lexical_gap):
            call_res = self.provider.adjudicate(  # type: ignore[union-attr]
                incoming,
                candidates,
                rule_findings,
                self.available_specialties,
            )
            provider_name = call_res.provider_name
            stage_used = (
                "stage1_deterministic"
                if provider_name == "deterministic"
                else "stage2_llm_hybrid"
            )
            model_id = call_res.model_id
            parse_failed = call_res.parse_failed or call_res.parsed is None
            input_tokens = call_res.input_tokens
            output_tokens = call_res.output_tokens
            estimated_cost_usd = call_res.estimated_cost_usd

            if parse_failed or call_res.parsed is None:
                matched_master_id = stage1_master_id
                final_master = stage1_master
                merged_conflicts = list(rule_findings)
                predicted_specialty = (
                    final_master.medical_specialty
                    if final_master
                    else incoming.stated_medical_specialty
                )
                raw_conf = 0.0
                rationale = call_res.parse_error or "LLM adjudication parse failure."
                active_rule_count = len(rule_findings)
            else:
                parsed = call_res.parsed
                if parsed.matched_master_id is None:
                    matched_master_id = None
                elif parsed.matched_master_id in self.master_by_id:
                    matched_master_id = parsed.matched_master_id
                else:
                    matched_master_id = None

                final_master = (
                    self.master_by_id.get(matched_master_id)
                    if matched_master_id
                    else None
                )
                active_rules = detect_deterministic_conflicts(
                    incoming,
                    final_master,
                    strict_latex_rule=self.strict_latex_rule,
                    strict_single_use_rule=self.strict_single_use_rule,
                )
                active_rule_count = len(active_rules)
                merged_conflicts = list(active_rules)
                seen_types = {f.conflict_type for f in active_rules}
                if matched_master_id is not None:
                    for conflict_type in parsed.conflicts:
                        if conflict_type not in seen_types:
                            merged_conflicts.append(
                                ConflictFinding(
                                    conflict_type=conflict_type,
                                    severity=severity_for_conflict(conflict_type),
                                    evidence=(
                                        parsed.rationale
                                        or "Identified during Stage 2 LLM adjudication."
                                    ),
                                    source="llm",
                                )
                            )
                            seen_types.add(conflict_type)

                predicted_specialty = parsed.predicted_specialty.strip() or (
                    final_master.medical_specialty
                    if final_master
                    else incoming.stated_medical_specialty
                )
                raw_conf = parsed.confidence
                rationale = parsed.rationale

            elapsed_ms = max(call_res.latency_ms, (time.perf_counter() - t0) * 1000.0)
        else:
            stage_used = "stage1_deterministic"
            matched_master_id = stage1_master_id
            final_master = stage1_master
            merged_conflicts = list(rule_findings)
            active_rule_count = len(rule_findings)
            predicted_specialty = (
                final_master.medical_specialty
                if final_master
                else incoming.stated_medical_specialty
            )
            if matched_master_id is not None:
                raw_conf = min(
                    1.0,
                    top1_score + (0.04 if (top1 is not None and top1.catalog_exact) else 0.0),
                )
                reason = top1.blocking_reason if top1 else "rules"
                rationale = (
                    f"Stage 1 deterministic resolution via {reason} "
                    f"with {len(merged_conflicts)} rule finding(s)."
                )
            else:
                raw_conf = max(0.0, min(1.0, 1.0 - top1_score))
                rationale = "Stage 1 abstention: no candidate met minimum catalog threshold."
            provider_name = "deterministic"
            model_id = "rules+duckdb+rapidfuzz"
            parse_failed = False
            input_tokens = 0
            output_tokens = 0
            estimated_cost_usd = 0.0
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

        unstructured_clinical_risk = (
            (
                (
                    incoming.stated_contains_latex is None
                    or incoming.stated_single_use is None
                    or incoming.stated_units_per_pack is None
                )
                and len(incoming.raw_description.strip()) >= 25
            )
            or _has_prose_flag_contradiction(incoming, final_master)
            or _has_sibling_sku_mismatch(incoming, top1)
        )

        calibrated_conf = calibrate_confidence(
            raw_conf,
            top1_score,
            lexical_gap,
            active_rule_count,
            parse_failed,
            stage_used,
            unstructured_clinical_risk=unstructured_clinical_risk,
            is_abstention=(matched_master_id is None),
        )
        route = decide_route(
            calibrated_conf,
            merged_conflicts,
            parse_failed,
            matched_master_id,
            self.thresholds,
        )

        decision = QADecision(
            item_id=incoming.item_id,
            matched_master_id=matched_master_id,
            predicted_specialty=predicted_specialty,
            conflicts=merged_conflicts,
            raw_confidence=round(raw_conf, 4),
            calibrated_confidence=round(calibrated_conf, 4),
            route=route,
            stage_used=stage_used,
            top_candidates_count=len(candidates),
            provider_name=provider_name,
            model_id=model_id,
            parse_failed=parse_failed,
            latency_ms=round(elapsed_ms, 2),
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            estimated_cost_usd=estimated_cost_usd,
            rationale=rationale,
        )
        return decision, candidates

    def process_item(self, incoming: IncomingHospitalItem) -> QADecision:
        """Evaluate a single hospital catalog row and return a calibrated QADecision."""
        if self.tracer is not None:
            with self.tracer.start_as_current_span("medcatalog.qa.process_item") as span:
                decision, _ = self._run_item(incoming)
                record_decision_attributes(span, decision)
                span.set_attribute("top_candidates_count", decision.top_candidates_count)
                return decision

        decision, _ = self._run_item(incoming)
        return decision

    def process_case(self, case: HoldoutCase) -> tuple[QADecision, bool]:
        """Evaluate a HoldoutCase and return ``(decision, blocking_hit)``."""
        if self.tracer is not None:
            with self.tracer.start_as_current_span("medcatalog.qa.process_case") as span:
                decision, candidates = self._run_item(case.incoming)
                blocking_hit = (
                    case.expected_master_id is not None
                    and any(c.master_id == case.expected_master_id for c in candidates)
                )
                record_decision_attributes(span, decision)
                span.set_attribute("case_id", case.case_id)
                span.set_attribute("blocking_hit", blocking_hit)
                return decision, blocking_hit

        decision, candidates = self._run_item(case.incoming)
        blocking_hit = (
            case.expected_master_id is not None
            and any(c.master_id == case.expected_master_id for c in candidates)
        )
        return decision, blocking_hit
