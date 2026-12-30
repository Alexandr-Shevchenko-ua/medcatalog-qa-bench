"""Tests for CC0/NDA dataset cleanliness, DuckDB+RapidFuzz blocking, and conflict rules."""

from __future__ import annotations

from pathlib import Path

from medcatalog_qa.adapters.medcatalog.blocking import CatalogBlocker
from medcatalog_qa.adapters.medcatalog.fetch_openfda import load_records_jsonl
from medcatalog_qa.adapters.medcatalog.holdout_builder import load_holdout_jsonl
from medcatalog_qa.adapters.medcatalog.rules import detect_deterministic_conflicts
from medcatalog_qa.core.contracts import (
    ConflictSeverity,
    ConflictType,
    IncomingHospitalItem,
    MasterDeviceRecord,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MASTER_PATH = REPO_ROOT / "data" / "openfda_master_catalog.jsonl"
UNSEEN_PATH = REPO_ROOT / "data" / "openfda_unseen_pool.jsonl"
HOLDOUT_PATH = REPO_ROOT / "data" / "messy_holdout_v1.jsonl"


def test_real_dataset_size_and_cc0_cleanliness() -> None:
    master = load_records_jsonl(MASTER_PATH)
    unseen = load_records_jsonl(UNSEEN_PATH)
    holdout = load_holdout_jsonl(HOLDOUT_PATH)

    assert len(master) >= 350
    assert len(unseen) >= 15
    assert len(holdout) == 120

    for path in (MASTER_PATH, UNSEEN_PATH, HOLDOUT_PATH):
        raw_lower = path.read_text(encoding="utf-8").lower()
        assert "duns" not in raw_lower
        assert "gmdn" not in raw_lower


def test_blocker_exact_missing_catalog_and_unseen() -> None:
    master = load_records_jsonl(MASTER_PATH)
    holdout = load_holdout_jsonl(HOLDOUT_PATH)
    blocker = CatalogBlocker(master)

    try:
        # 1. Exact catalog match on clean holdout case
        clean_case = next(c for c in holdout if "clean_match" in c.perturbation_tags)
        clean_cands = blocker.retrieve(clean_case.incoming, top_k=5)
        assert clean_cands
        assert clean_cands[0].master_id == clean_case.expected_master_id
        assert clean_cands[0].catalog_exact is True
        assert clean_cands[0].lexical_score >= 0.90

        # 2. Missing catalog number (first messy case has empty raw_catalog_number)
        missing_cat_case = next(
            c
            for c in holdout
            if "messy_alias_missing_cat" in c.perturbation_tags
            and c.incoming.raw_catalog_number == ""
        )
        messy_cands = blocker.retrieve(missing_cat_case.incoming, top_k=5)
        assert any(c.master_id == missing_cat_case.expected_master_id for c in messy_cands)

        # 3. Unseen out-of-catalog device should not yield catalog_exact hit
        unseen_case = next(c for c in holdout if "out_of_catalog_no_match" in c.perturbation_tags)
        unseen_cands = blocker.retrieve(unseen_case.incoming, top_k=5)
        assert all(not c.catalog_exact for c in unseen_cands)
        if unseen_cands:
            assert unseen_cands[0].lexical_score < 0.70
    finally:
        blocker.close()


def _base_master() -> MasterDeviceRecord:
    return MasterDeviceRecord(
        record_id="master-001",
        brand_name="SurgiGuard",
        catalog_number="SG-100",
        company_name="MedCorp",
        device_description="Sterile surgical catheter",
        is_single_use=True,
        is_labeled_as_nrl=False,
        is_labeled_as_no_nrl=True,
        is_rx=True,
        is_otc=False,
        device_count_in_base_package=1,
        medical_specialty="Cardiovascular",
    )


def test_detect_deterministic_conflicts_all_five_types() -> None:
    master = _base_master()

    # 1. LATEX_NRL (both directions + strict_latex_rule toggle)
    latex_in = IncomingHospitalItem(
        item_id="i-latex",
        stated_contains_latex=True,
    )
    findings_latex = detect_deterministic_conflicts(latex_in, master)
    assert [f.conflict_type for f in findings_latex] == [ConflictType.LATEX_NRL]
    assert findings_latex[0].severity == ConflictSeverity.HIGH_CLINICAL
    assert detect_deterministic_conflicts(latex_in, master, strict_latex_rule=False) == []

    nrl_master = master.model_copy(
        update={"is_labeled_as_nrl": True, "is_labeled_as_no_nrl": False}
    )
    latex_false_in = IncomingHospitalItem(item_id="i-latex-2", stated_contains_latex=False)
    findings_nrl = detect_deterministic_conflicts(latex_false_in, nrl_master)
    assert [f.conflict_type for f in findings_nrl] == [ConflictType.LATEX_NRL]

    # 2. SINGLE_USE (+ strict_single_use_rule toggle)
    su_in = IncomingHospitalItem(item_id="i-su", stated_single_use=False)
    findings_su = detect_deterministic_conflicts(su_in, master)
    assert [f.conflict_type for f in findings_su] == [ConflictType.SINGLE_USE]
    assert findings_su[0].severity == ConflictSeverity.HIGH_CLINICAL
    assert detect_deterministic_conflicts(su_in, master, strict_single_use_rule=False) == []

    # 3. RX_OTC (both directions)
    rx_false_in = IncomingHospitalItem(item_id="i-rx-1", stated_is_rx=False)
    findings_rx = detect_deterministic_conflicts(rx_false_in, master)
    assert [f.conflict_type for f in findings_rx] == [ConflictType.RX_OTC]
    assert findings_rx[0].severity == ConflictSeverity.HIGH_CLINICAL

    otc_master = master.model_copy(update={"is_rx": False, "is_otc": True})
    rx_true_in = IncomingHospitalItem(item_id="i-rx-2", stated_is_rx=True)
    assert [f.conflict_type for f in detect_deterministic_conflicts(rx_true_in, otc_master)] == [
        ConflictType.RX_OTC
    ]

    # 4. UOM_PACKAGING (explicit pack count mismatch, BX vs 1, EA vs >1)
    pack_in = IncomingHospitalItem(
        item_id="i-uom-1", stated_unit_of_measure="BX", stated_units_per_pack=12
    )
    findings_uom = detect_deterministic_conflicts(pack_in, master)
    assert [f.conflict_type for f in findings_uom] == [ConflictType.UOM_PACKAGING]
    assert findings_uom[0].severity == ConflictSeverity.MEDIUM_OPS

    bx_only_in = IncomingHospitalItem(item_id="i-uom-2", stated_unit_of_measure="BX")
    assert [f.conflict_type for f in detect_deterministic_conflicts(bx_only_in, master)] == [
        ConflictType.UOM_PACKAGING
    ]

    multipack_master = master.model_copy(update={"device_count_in_base_package": 24})
    ea_in = IncomingHospitalItem(item_id="i-uom-3", stated_unit_of_measure="EA")
    assert [f.conflict_type for f in detect_deterministic_conflicts(ea_in, multipack_master)] == [
        ConflictType.UOM_PACKAGING
    ]

    # 5. CLASSIFICATION_MISMATCH
    spec_in = IncomingHospitalItem(
        item_id="i-spec", stated_medical_specialty="General Hospital"
    )
    findings_spec = detect_deterministic_conflicts(spec_in, master)
    assert [f.conflict_type for f in findings_spec] == [ConflictType.CLASSIFICATION_MISMATCH]
    assert findings_spec[0].severity == ConflictSeverity.MEDIUM_OPS

    # None master returns empty
    assert detect_deterministic_conflicts(latex_in, None) == []
