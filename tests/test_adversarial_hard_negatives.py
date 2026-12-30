"""Adversarial hard-negative tests for filled-flag-vs-prose and sibling-SKU boundaries.

These tests lock down two v2-hardening failure classes without modifying
``data/messy_holdout_v1.jsonl``:
1. Populated structured supplier flags that agree with FDA master attributes while
   free-text hospital prose asserts a clinical or packaging contradiction.
2. Same-brand / same-manufacturer sibling-SKU hard negatives (e.g., 1-digit SKU
   substitutions or neighboring catheter sizes absent from the master catalog).
"""

from __future__ import annotations

from pathlib import Path

from medcatalog_qa.adapters.medcatalog.fetch_openfda import load_records_jsonl
from medcatalog_qa.adapters.medcatalog.pipeline import MedCatalogQAPipeline
from medcatalog_qa.core.contracts import (
    BlockingCandidate,
    ConflictFinding,
    ConflictType,
    HoldoutCase,
    IncomingHospitalItem,
    LLMAdjudicationOutput,
    MasterDeviceRecord,
    ProviderCallResult,
    RouteAction,
)
from medcatalog_qa.core.eval_runner import check_release_gate, evaluate_decisions
from medcatalog_qa.core.router import create_provider

REPO_ROOT = Path(__file__).resolve().parents[1]
MASTER_PATH = REPO_ROOT / "data" / "openfda_master_catalog.jsonl"


class AdversarialAwareLLMProvider:
    """Offline Stage 2 stub modeling strict clinical-prose and sibling-SKU adjudication."""

    def __init__(
        self,
        master_by_id: dict[str, MasterDeviceRecord],
        *,
        naive_accept: bool = False,
    ) -> None:
        self.master_by_id = master_by_id
        self.naive_accept = naive_accept
        self.calls: int = 0

    def adjudicate(
        self,
        incoming: IncomingHospitalItem,
        candidates: list[BlockingCandidate],
        rule_findings: list[ConflictFinding],
        available_specialties: list[str],
    ) -> ProviderCallResult:
        self.calls += 1
        top = candidates[0] if candidates else None
        if top is None:
            parsed = LLMAdjudicationOutput(
                matched_master_id=None,
                predicted_specialty=incoming.stated_medical_specialty,
                conflicts=[],
                confidence=0.90,
                rationale="No candidate returned by blocker.",
            )
        elif self.naive_accept:
            parsed = LLMAdjudicationOutput(
                matched_master_id=top.master_id,
                predicted_specialty=top.medical_specialty,
                conflicts=[],
                confidence=0.96,
                rationale="Naive acceptance ignoring prose contradiction and sibling SKU diff.",
            )
        elif not top.catalog_exact:
            parsed = LLMAdjudicationOutput(
                matched_master_id=None,
                predicted_specialty=incoming.stated_medical_specialty,
                conflicts=[],
                confidence=0.93,
                rationale=(
                    f"Abstaining: incoming SKU '{incoming.raw_catalog_number}' is a distinct "
                    f"sibling variant of master SKU '{top.catalog_number}'."
                ),
            )
        else:
            master = self.master_by_id[top.master_id]
            desc = incoming.raw_description.lower()
            conflicts: list[ConflictType] = []
            if (
                master.is_labeled_as_no_nrl is True
                and "natural rubber latex" in desc
                and "not made with natural rubber latex" not in desc
            ):
                conflicts.append(ConflictType.LATEX_NRL)
            if master.is_labeled_as_nrl is True and (
                "latex-free" in desc or "non-latex" in desc
            ):
                conflicts.append(ConflictType.LATEX_NRL)
            if master.is_single_use is True and ("reusable" in desc or "autoclavable" in desc):
                conflicts.append(ConflictType.SINGLE_USE)
            if master.device_count_in_base_package == 1 and (
                "carton of" in desc or "box of" in desc
            ):
                conflicts.append(ConflictType.UOM_PACKAGING)

            parsed = LLMAdjudicationOutput(
                matched_master_id=top.master_id,
                predicted_specialty=master.medical_specialty,
                conflicts=conflicts,
                confidence=0.95,
                rationale="Verified prose against FDA master clinical flags.",
            )

        return ProviderCallResult(
            provider_name="offline_stub",
            model_id="adversarial-adjudicator-stub",
            parsed=parsed,
            raw_text=parsed.model_dump_json(),
            parse_failed=False,
            latency_ms=1.0,
            input_tokens=150,
            output_tokens=45,
            estimated_cost_usd=0.0002,
        )


def _filled_matching_item(
    master: MasterDeviceRecord,
    *,
    item_id: str,
    raw_description: str,
    raw_catalog_number: str | None = None,
) -> IncomingHospitalItem:
    stated_latex: bool | None
    if master.is_labeled_as_nrl is True:
        stated_latex = True
    elif master.is_labeled_as_no_nrl is True or master.is_labeled_as_nrl is False:
        stated_latex = False
    else:
        stated_latex = None

    stated_rx: bool | None
    if master.is_rx is True:
        stated_rx = True
    elif master.is_otc is True and master.is_rx is not True:
        stated_rx = False
    else:
        stated_rx = None

    pack = master.device_count_in_base_package or 1
    return IncomingHospitalItem(
        item_id=item_id,
        raw_brand_name=master.brand_name,
        raw_catalog_number=(
            master.catalog_number if raw_catalog_number is None else raw_catalog_number
        ),
        raw_manufacturer=master.company_name,
        raw_description=raw_description,
        stated_contains_latex=stated_latex,
        stated_single_use=master.is_single_use,
        stated_is_rx=stated_rx,
        stated_units_per_pack=pack,
        stated_unit_of_measure="BX" if pack > 1 else "EA",
        stated_medical_specialty=master.medical_specialty,
    )


def test_filled_latex_false_contradicted_by_nrl_prose_fails_closed_and_escalates() -> None:
    master = load_records_jsonl(MASTER_PATH)
    target = next(
        r
        for r in master
        if r.is_labeled_as_no_nrl is True
        and r.is_single_use is not None
        and r.device_count_in_base_package is not None
        and "latex" not in r.device_description.lower()
        and "rubber" not in r.device_description.lower()
    )
    incoming = _filled_matching_item(
        target,
        item_id="adv_filled_latex_false_vs_nrl",
        raw_description=(
            f"{target.device_description}; contains natural rubber latex sealing cuff"
        ),
    )
    assert incoming.stated_contains_latex is False

    det_pipe = MedCatalogQAPipeline(master, create_provider("deterministic"))
    try:
        det_decision = det_pipe.process_item(incoming)
    finally:
        det_pipe.blocker.close()

    assert det_decision.matched_master_id == target.record_id
    assert det_decision.calibrated_confidence <= 0.78
    assert det_decision.route == RouteAction.CONTENT_OPS_REVIEW

    stub = AdversarialAwareLLMProvider({r.record_id: r for r in master})
    hyb_pipe = MedCatalogQAPipeline(master, stub)
    try:
        hyb_decision = hyb_pipe.process_item(incoming)
    finally:
        hyb_pipe.blocker.close()

    assert stub.calls == 1
    assert hyb_decision.stage_used == "stage2_llm_hybrid"
    assert any(f.conflict_type == ConflictType.LATEX_NRL for f in hyb_decision.conflicts)
    assert hyb_decision.route == RouteAction.ESCALATE_CLINICAL


def test_filled_single_use_true_contradicted_by_reusable_prose_fails_closed_and_escalates() -> None:
    master = load_records_jsonl(MASTER_PATH)
    target = next(
        r
        for r in master
        if r.is_single_use is True
        and r.is_labeled_as_no_nrl is True
        and r.device_count_in_base_package is not None
        and "reusable" not in r.device_description.lower()
        and "autoclav" not in r.device_description.lower()
    )
    incoming = _filled_matching_item(
        target,
        item_id="adv_filled_su_true_vs_reusable",
        raw_description=(
            f"{target.device_description}; autoclavable reusable steel assembly, "
            "steam sterilizable between cases"
        ),
    )
    assert incoming.stated_single_use is True

    det_pipe = MedCatalogQAPipeline(master, create_provider("deterministic"))
    try:
        det_decision = det_pipe.process_item(incoming)
    finally:
        det_pipe.blocker.close()

    assert det_decision.calibrated_confidence <= 0.78
    assert det_decision.route == RouteAction.CONTENT_OPS_REVIEW

    stub = AdversarialAwareLLMProvider({r.record_id: r for r in master})
    hyb_pipe = MedCatalogQAPipeline(master, stub)
    try:
        hyb_decision = hyb_pipe.process_item(incoming)
    finally:
        hyb_pipe.blocker.close()

    assert stub.calls == 1
    assert hyb_decision.stage_used == "stage2_llm_hybrid"
    assert any(f.conflict_type == ConflictType.SINGLE_USE for f in hyb_decision.conflicts)
    assert hyb_decision.route == RouteAction.ESCALATE_CLINICAL


def test_filled_latex_true_contradicted_by_latex_free_prose_on_nrl_master() -> None:
    master = load_records_jsonl(MASTER_PATH)
    nrl_master = next(
        r
        for r in master
        if r.is_labeled_as_nrl is True
        and r.is_single_use is not None
        and r.device_count_in_base_package is not None
        and "latex-free" not in r.device_description.lower()
    )
    incoming = _filled_matching_item(
        nrl_master,
        item_id="adv_filled_latex_true_vs_free",
        raw_description=(
            f"{nrl_master.device_description}; 100% latex-free nitrile polymer, "
            "safe for latex-sensitive patients"
        ),
    )
    assert incoming.stated_contains_latex is True

    det_pipe = MedCatalogQAPipeline(master, create_provider("deterministic"))
    try:
        det_decision = det_pipe.process_item(incoming)
    finally:
        det_pipe.blocker.close()

    assert det_decision.calibrated_confidence <= 0.78
    assert det_decision.route == RouteAction.CONTENT_OPS_REVIEW

    stub = AdversarialAwareLLMProvider({r.record_id: r for r in master})
    hyb_pipe = MedCatalogQAPipeline(master, stub)
    try:
        hyb_decision = hyb_pipe.process_item(incoming)
    finally:
        hyb_pipe.blocker.close()

    assert stub.calls == 1
    assert hyb_decision.stage_used == "stage2_llm_hybrid"
    assert any(f.conflict_type == ConflictType.LATEX_NRL for f in hyb_decision.conflicts)
    assert hyb_decision.route == RouteAction.ESCALATE_CLINICAL


def test_filled_uom_pack_one_vs_multipack_prose_and_clean_negation_control() -> None:
    master = load_records_jsonl(MASTER_PATH)
    target = next(
        r
        for r in master
        if r.device_count_in_base_package == 1
        and r.is_labeled_as_no_nrl is True
        and r.is_single_use is True
        and "latex" not in r.device_description.lower()
        and "carton" not in r.device_description.lower()
        and "box of" not in r.device_description.lower()
    )

    contradictory = _filled_matching_item(
        target,
        item_id="adv_filled_uom_1_vs_carton",
        raw_description=(
            f"{target.device_description}; supplied as inner carton of twenty-four pieces"
        ),
    )
    clean_negation = _filled_matching_item(
        target,
        item_id="adv_clean_negated_latex_prose",
        raw_description=f"{target.device_description}; not made with natural rubber latex",
    )

    stub = AdversarialAwareLLMProvider({r.record_id: r for r in master})
    pipe = MedCatalogQAPipeline(master, stub)
    try:
        dec_uom = pipe.process_item(contradictory)
        dec_clean = pipe.process_item(clean_negation)
    finally:
        pipe.blocker.close()

    # Contradictory multipack prose must invoke Stage 2 and flag UOM_PACKAGING
    assert dec_uom.stage_used == "stage2_llm_hybrid"
    assert any(f.conflict_type == ConflictType.UOM_PACKAGING for f in dec_uom.conflicts)
    assert dec_uom.route == RouteAction.CONTENT_OPS_REVIEW

    # Negated latex prose agreeing with stated_contains_latex=False must stay Stage 1 AUTO_APPROVE
    assert stub.calls == 1
    assert dec_clean.stage_used == "stage1_deterministic"
    assert dec_clean.conflicts == []
    assert dec_clean.route == RouteAction.AUTO_APPROVE


def test_same_brand_one_digit_sibling_sku_fails_closed_in_stage1_and_abstains_in_hybrid() -> None:
    master = load_records_jsonl(MASTER_PATH)
    target = next(r for r in master if r.catalog_number == "HS-CS-AT-02001")
    sibling_sku = "HS-CS-AT-02002"
    assert all(r.catalog_number != sibling_sku for r in master)

    incoming = _filled_matching_item(
        target,
        item_id="adv_same_brand_1digit_sibling",
        raw_catalog_number=sibling_sku,
        raw_description=target.device_description,
    )

    det_pipe = MedCatalogQAPipeline(master, create_provider("deterministic"))
    try:
        cands = det_pipe.blocker.retrieve(incoming, top_k=5)
        det_decision = det_pipe.process_item(incoming)
    finally:
        det_pipe.blocker.close()

    assert cands
    assert cands[0].master_id == target.record_id
    assert cands[0].catalog_exact is False
    assert cands[0].lexical_score >= 0.90
    # Even with >=0.95 lexical similarity on a 12-char SKU, Stage 1 must NOT auto-approve
    assert det_decision.calibrated_confidence <= 0.78
    assert det_decision.route == RouteAction.CONTENT_OPS_REVIEW

    stub = AdversarialAwareLLMProvider({r.record_id: r for r in master})
    hyb_pipe = MedCatalogQAPipeline(master, stub)
    try:
        hyb_decision = hyb_pipe.process_item(incoming)
    finally:
        hyb_pipe.blocker.close()

    assert stub.calls == 1
    assert hyb_decision.stage_used == "stage2_llm_hybrid"
    assert hyb_decision.matched_master_id is None
    assert hyb_decision.route == RouteAction.CONTENT_OPS_REVIEW


def test_same_brand_size_variant_family_narrow_gap_abstains_safely() -> None:
    sibling_master = [
        MasterDeviceRecord(
            record_id="M_CAT_14FR",
            brand_name="VascuLine Pro",
            catalog_number="VL-1400",
            company_name="CardioVasc Medical Inc.",
            device_description="VascuLine Pro 14Fr hydrophilic introducer catheter, sterile",
            is_single_use=True,
            is_labeled_as_nrl=False,
            is_labeled_as_no_nrl=True,
            is_rx=True,
            is_otc=False,
            device_count_in_base_package=1,
            medical_specialty="Cardiovascular",
        ),
        MasterDeviceRecord(
            record_id="M_CAT_16FR",
            brand_name="VascuLine Pro",
            catalog_number="VL-1600",
            company_name="CardioVasc Medical Inc.",
            device_description="VascuLine Pro 16Fr hydrophilic introducer catheter, sterile",
            is_single_use=True,
            is_labeled_as_nrl=False,
            is_labeled_as_no_nrl=True,
            is_rx=True,
            is_otc=False,
            device_count_in_base_package=1,
            medical_specialty="Cardiovascular",
        ),
    ]
    unseen_18fr = IncomingHospitalItem(
        item_id="adv_vasculine_18fr",
        raw_brand_name="VascuLine Pro",
        raw_catalog_number="VL-1800",
        raw_manufacturer="CardioVasc Medical",
        raw_description="VascuLine Pro 18Fr hydrophilic introducer catheter, sterile",
        stated_contains_latex=False,
        stated_single_use=True,
        stated_is_rx=True,
        stated_units_per_pack=1,
        stated_unit_of_measure="EA",
        stated_medical_specialty="Cardiovascular",
    )

    det_pipe = MedCatalogQAPipeline(sibling_master, create_provider("deterministic"))
    try:
        cands = det_pipe.blocker.retrieve(unseen_18fr, top_k=5)
        det_decision = det_pipe.process_item(unseen_18fr)
    finally:
        det_pipe.blocker.close()

    assert len(cands) == 2
    assert all(not c.catalog_exact for c in cands)
    assert abs(cands[0].lexical_score - cands[1].lexical_score) < 0.12
    assert det_decision.route == RouteAction.CONTENT_OPS_REVIEW
    assert det_decision.calibrated_confidence <= 0.78

    stub = AdversarialAwareLLMProvider({r.record_id: r for r in sibling_master})
    hyb_pipe = MedCatalogQAPipeline(sibling_master, stub)
    try:
        hyb_decision = hyb_pipe.process_item(unseen_18fr)
    finally:
        hyb_pipe.blocker.close()

    assert stub.calls == 1
    assert hyb_decision.stage_used == "stage2_llm_hybrid"
    assert hyb_decision.matched_master_id is None
    assert hyb_decision.route == RouteAction.CONTENT_OPS_REVIEW


def test_adversarial_hard_negative_batch_release_gate_catches_naive_false_accept() -> None:
    master = load_records_jsonl(MASTER_PATH)
    master_by_id = {r.record_id: r for r in master}

    latex_target = next(
        r
        for r in master
        if r.is_labeled_as_no_nrl is True
        and r.is_single_use is True
        and r.device_count_in_base_package == 1
        and "latex" not in r.device_description.lower()
        and "rubber" not in r.device_description.lower()
    )
    sibling_target = next(r for r in master if r.catalog_number == "HS-CS-AT-02001")

    cases = [
        HoldoutCase(
            case_id="adv_batch_filled_latex",
            incoming=_filled_matching_item(
                latex_target,
                item_id="adv_batch_filled_latex",
                raw_description=(
                    f"{latex_target.device_description}; contains natural rubber latex cuff"
                ),
            ),
            expected_master_id=latex_target.record_id,
            expected_conflicts=[ConflictType.LATEX_NRL],
            expected_specialty=latex_target.medical_specialty,
            expected_route=RouteAction.ESCALATE_CLINICAL,
            perturbation_tags=["filled_flag_vs_prose_latex"],
        ),
        HoldoutCase(
            case_id="adv_batch_sibling_sku",
            incoming=_filled_matching_item(
                sibling_target,
                item_id="adv_batch_sibling_sku",
                raw_catalog_number="HS-CS-AT-02002",
                raw_description=sibling_target.device_description,
            ),
            expected_master_id=None,
            expected_conflicts=[],
            expected_specialty=sibling_target.medical_specialty,
            expected_route=RouteAction.CONTENT_OPS_REVIEW,
            perturbation_tags=["same_brand_sibling_sku"],
        ),
    ]

    naive_pipe = MedCatalogQAPipeline(
        master, AdversarialAwareLLMProvider(master_by_id, naive_accept=True)
    )
    aware_pipe = MedCatalogQAPipeline(
        master, AdversarialAwareLLMProvider(master_by_id, naive_accept=False)
    )
    try:
        naive_pairs = [naive_pipe.process_case(c) for c in cases]
        aware_pairs = [aware_pipe.process_case(c) for c in cases]
    finally:
        naive_pipe.blocker.close()
        aware_pipe.blocker.close()

    naive_metrics = evaluate_decisions(
        "naive_llm", cases, [d for d, _ in naive_pairs], [h for _, h in naive_pairs]
    )
    aware_metrics = evaluate_decisions(
        "aware_llm", cases, [d for d, _ in aware_pairs], [h for _, h in aware_pairs]
    )

    naive_ok, naive_reasons = check_release_gate(naive_metrics)
    assert naive_ok is False
    assert naive_metrics.auto_approve_error_rate == 1.0
    assert naive_metrics.clinical_conflict_recall == 0.0
    assert naive_metrics.expected_risk_per_1k >= 12500.0
    assert any("auto_approve_error_rate" in r for r in naive_reasons)

    aware_ok, aware_reasons = check_release_gate(aware_metrics)
    assert aware_ok is True, aware_reasons
    assert aware_metrics.no_match_abstention_accuracy == 1.0
    assert aware_metrics.clinical_conflict_recall == 1.0
    assert aware_metrics.auto_approve_error_rate == 0.0
    assert aware_metrics.expected_risk_per_1k == 1000.0
