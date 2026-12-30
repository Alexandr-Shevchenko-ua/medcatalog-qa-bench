"""Reproducible benchmark holdout generator for messy hospital catalog QA.

Generates exactly 120 labeled HoldoutCase items across 6 realistic hospital
data quality slices using real FDA UDI records and an unseen out-of-catalog pool.
"""

from __future__ import annotations

import json
import logging
import random
import re
from collections import Counter
from pathlib import Path

from medcatalog_qa.adapters.medcatalog.fetch_openfda import load_records_jsonl
from medcatalog_qa.core.contracts import (
    ConflictType,
    HoldoutCase,
    IncomingHospitalItem,
    MasterDeviceRecord,
    RouteAction,
)

LOGGER = logging.getLogger(__name__)

DEFAULT_MASTER_PATH = Path("data/openfda_master_catalog.jsonl")
DEFAULT_UNSEEN_PATH = Path("data/openfda_unseen_pool.jsonl")
DEFAULT_HOLDOUT_PATH = Path("data/messy_holdout_v1.jsonl")

_CORP_SUFFIX_RE = re.compile(
    r",?\s*\b(incorporated|inc\.?|llc|ltd\.?|limited|corp\.?|corporation|"
    r"company|co\.?|gmbh|s\.a\.|sa|ag|bv|nv|l\.p\.|lp)\b\.?",
    flags=re.IGNORECASE,
)

_NEIGHBOR_SPECIALTY: dict[str, str] = {
    "Cardiovascular": "General Hospital",
    "Orthopedic": "General Hospital",
    "Anesthesiology": "General, Plastic Surgery",
    "General, Plastic Surgery": "General Hospital",
    "General Hospital": "General, Plastic Surgery",
    "Dental": "General, Plastic Surgery",
    "Gastroenterology, Urology": "General Hospital",
    "Obstetrics/Gynecology": "General Hospital",
    "Neurology": "Orthopedic",
    "Ear, Nose, Throat": "Anesthesiology",
    "Ophthalmic": "General, Plastic Surgery",
    "Physical Medicine": "Orthopedic",
    "Radiology": "Cardiovascular",
}

_NARRATIVE_NRL_TRUE_PHRASES: tuple[str, ...] = (
    "natural rubber elastomer sleeve, sterile single-patient",
    "manufactured with natural caoutchouc latex bladder",
    "contains natural rubber latex sealing cuff",
    "natural rubber latex-coated proximal grip surface",
)

_NARRATIVE_NO_NRL_PHRASES: tuple[str, ...] = (
    "100% synthetic non-latex polymer body, safe for latex-sensitive patients",
    "latex-free nitrile elastomer assembly, zero natural rubber content",
)

_NARRATIVE_REUSABLE_PHRASES: tuple[str, ...] = (
    "autoclavable reusable steel assembly, steam sterilizable between cases",
    "multi-patient reprocessable instrument, clean and autoclave prior to reuse",
    "durable reusable housing intended for repeated hospital sterilization cycles",
)

_NARRATIVE_DISPOSABLE_PHRASES: tuple[str, ...] = (
    "disposable single-patient use only, discard immediately after procedure",
    "sterile single-use disposable unit, do not resterilize or reuse",
)

_NARRATIVE_MULTI_PACK_PHRASES: tuple[str, ...] = (
    "supplied as inner carton of twenty-four pieces",
    "bulk dispenser pack containing twelve individually pouched units",
    "hospital shelf box of fifty sterile pieces per carton",
)

_NARRATIVE_SINGLE_PACK_PHRASES: tuple[str, ...] = (
    "individually sold single loose unit (one piece only)",
    "single-piece unit unpacked from bulk multipack, qty one",
)


def _abbreviate_manufacturer(name: str, rng: random.Random) -> str:
    stripped = _CORP_SUFFIX_RE.sub("", name).strip(" ,.-")
    if not stripped:
        stripped = name.strip()
    if rng.random() < 0.5:
        return stripped.upper()
    return stripped.title()


def _truncate_or_hyphenate_catalog(catalog_number: str, rng: random.Random) -> str:
    primary = catalog_number.split(";")[0].strip()
    alnum = re.sub(r"[^A-Za-z0-9]", "", primary)
    if len(alnum) >= 6 and rng.random() < 0.5:
        # Drop last character or insert space/dash mid-token
        return f"{alnum[:3]} {alnum[3:-1]}"
    if "-" in primary:
        return primary.replace("-", " ")
    if len(primary) >= 4:
        return primary[:-1]
    return primary


def _rephrase_hospital_description(master: MasterDeviceRecord, rng: random.Random) -> str:
    pc_hint = master.product_code_name.split(",")[0].strip()
    desc_words = master.device_description.split()
    snippet = " ".join(desc_words[: min(8, len(desc_words))])
    templates = [
        f"PO ITEM: {master.brand_name} | {pc_hint} - {snippet}",
        f"{pc_hint.upper()} ({master.brand_name}): {snippet}",
        f"{master.brand_name} {snippet} [{pc_hint}]",
    ]
    return rng.choice(templates)


def _clean_flags_from_master(
    master: MasterDeviceRecord,
    *,
    latex: bool | None | str = "auto",
    single_use: bool | None | str = "auto",
    is_rx: bool | None | str = "auto",
    pack_count: int | None | str = "auto",
    uom: str | None = "auto",
    specialty: str | None = "auto",
) -> dict[str, object]:
    if latex == "auto":
        if master.is_labeled_as_nrl is True:
            resolved_latex: bool | None = True
        elif master.is_labeled_as_no_nrl is True or master.is_labeled_as_nrl is False:
            resolved_latex = False
        else:
            resolved_latex = None
    else:
        resolved_latex = latex  # type: ignore[assignment]

    if single_use == "auto":
        resolved_single_use: bool | None = master.is_single_use
    else:
        resolved_single_use = single_use  # type: ignore[assignment]

    if is_rx == "auto":
        if master.is_rx is True:
            resolved_rx: bool | None = True
        elif master.is_otc is True and master.is_rx is not True:
            resolved_rx = False
        else:
            resolved_rx = None
    else:
        resolved_rx = is_rx  # type: ignore[assignment]

    if pack_count == "auto":
        resolved_pack: int | None = master.device_count_in_base_package
    else:
        resolved_pack = pack_count  # type: ignore[assignment]

    if uom == "auto":
        base_count = master.device_count_in_base_package
        if base_count is not None and base_count > 1:
            resolved_uom = "BX"
        else:
            resolved_uom = "EA"
    else:
        resolved_uom = uom or ""

    resolved_spec = master.medical_specialty if specialty == "auto" else (specialty or "")

    return {
        "stated_contains_latex": resolved_latex,
        "stated_single_use": resolved_single_use,
        "stated_is_rx": resolved_rx,
        "stated_units_per_pack": resolved_pack,
        "stated_unit_of_measure": resolved_uom,
        "stated_medical_specialty": resolved_spec,
    }


def _pick_records(
    pool: list[MasterDeviceRecord],
    predicate: object,
    count: int,
    used_ids: set[str],
    rng: random.Random,
) -> list[MasterDeviceRecord]:
    eligible_fresh = [r for r in pool if predicate(r) and r.record_id not in used_ids]  # type: ignore[operator]
    rng.shuffle(eligible_fresh)
    selected = eligible_fresh[:count]
    if len(selected) < count:
        eligible_reuse = [
            r for r in pool if predicate(r) and r not in selected  # type: ignore[operator]
        ]
        rng.shuffle(eligible_reuse)
        selected.extend(eligible_reuse[: count - len(selected)])
    if len(selected) < count:
        raise ValueError(f"Insufficient eligible records: needed {count}, got {len(selected)}")
    for rec in selected:
        used_ids.add(rec.record_id)
    return selected


def build_holdout_cases(
    master_records: list[MasterDeviceRecord],
    unseen_records: list[MasterDeviceRecord],
    seed: int = 42,
) -> list[HoldoutCase]:
    """Build 120 reproducible, balanced HoldoutCase items."""
    rng = random.Random(seed)
    used_ids: set[str] = set()
    cases: list[HoldoutCase] = []
    case_idx = 1

    def next_id(prefix: str) -> str:
        nonlocal case_idx
        cid = f"case_{case_idx:03d}_{prefix}"
        case_idx += 1
        return cid

    # 1. 25 clean exact/near-clean matches
    clean_pool = _pick_records(
        master_records,
        lambda r: (
            r.is_single_use is not None
            and r.device_count_in_base_package is not None
            and (
                r.is_labeled_as_nrl is True
                or r.is_labeled_as_no_nrl is True
                or r.is_labeled_as_nrl is False
            )
            and r.medical_specialty.lower() != "unknown"
        ),
        25,
        used_ids,
        rng,
    )
    for rec in clean_pool:
        flags = _clean_flags_from_master(rec)
        cid = next_id("clean")
        cases.append(
            HoldoutCase(
                case_id=cid,
                incoming=IncomingHospitalItem(
                    item_id=cid,
                    raw_brand_name=rec.brand_name,
                    raw_catalog_number=rec.catalog_number,
                    raw_manufacturer=rec.company_name,
                    raw_description=rec.device_description,
                    **flags,  # type: ignore[arg-type]
                ),
                expected_master_id=rec.record_id,
                expected_conflicts=[],
                expected_specialty=rec.medical_specialty,
                expected_route=RouteAction.AUTO_APPROVE,
                perturbation_tags=["clean_match"],
            )
        )

    # 2. 20 messy entity matches (missing or perturbed catalog + abbreviated mfg + noisy desc)
    messy_pool = _pick_records(
        master_records,
        lambda r: (
            len(r.brand_name.strip()) >= 4
            and len(r.device_description.strip()) >= 10
            and r.medical_specialty.lower() != "unknown"
        ),
        20,
        used_ids,
        rng,
    )
    for idx, rec in enumerate(messy_pool):
        flags = _clean_flags_from_master(rec)
        raw_cat = "" if idx < 10 else _truncate_or_hyphenate_catalog(rec.catalog_number, rng)
        cid = next_id("messy")
        cases.append(
            HoldoutCase(
                case_id=cid,
                incoming=IncomingHospitalItem(
                    item_id=cid,
                    raw_brand_name=rec.brand_name.upper() if idx % 2 == 0 else rec.brand_name,
                    raw_catalog_number=raw_cat,
                    raw_manufacturer=_abbreviate_manufacturer(rec.company_name, rng),
                    raw_description=_rephrase_hospital_description(rec, rng),
                    **flags,  # type: ignore[arg-type]
                ),
                expected_master_id=rec.record_id,
                expected_conflicts=[],
                expected_specialty=rec.medical_specialty,
                expected_route=RouteAction.AUTO_APPROVE,
                perturbation_tags=["messy_alias_missing_cat"],
            )
        )

    # 3. 18 explicit structured conflicts (5 latex, 5 single_use, 4 rx_otc, 4 uom)
    struct_latex_pool = _pick_records(
        master_records,
        lambda r: r.is_labeled_as_no_nrl is True or r.is_labeled_as_nrl is True,
        5,
        used_ids,
        rng,
    )
    for rec in struct_latex_pool:
        stated_latex = False if rec.is_labeled_as_nrl is True else True
        flags = _clean_flags_from_master(rec, latex=stated_latex)
        cid = next_id("struct_latex")
        cases.append(
            HoldoutCase(
                case_id=cid,
                incoming=IncomingHospitalItem(
                    item_id=cid,
                    raw_brand_name=rec.brand_name,
                    raw_catalog_number=rec.catalog_number,
                    raw_manufacturer=rec.company_name,
                    raw_description=rec.device_description,
                    **flags,  # type: ignore[arg-type]
                ),
                expected_master_id=rec.record_id,
                expected_conflicts=[ConflictType.LATEX_NRL],
                expected_specialty=rec.medical_specialty,
                expected_route=RouteAction.ESCALATE_CLINICAL,
                perturbation_tags=["structured_latex_conflict"],
            )
        )

    struct_su_pool = _pick_records(
        master_records,
        lambda r: r.is_single_use is not None,
        5,
        used_ids,
        rng,
    )
    for rec in struct_su_pool:
        flags = _clean_flags_from_master(rec, single_use=not bool(rec.is_single_use))
        cid = next_id("struct_su")
        cases.append(
            HoldoutCase(
                case_id=cid,
                incoming=IncomingHospitalItem(
                    item_id=cid,
                    raw_brand_name=rec.brand_name,
                    raw_catalog_number=rec.catalog_number,
                    raw_manufacturer=rec.company_name,
                    raw_description=rec.device_description,
                    **flags,  # type: ignore[arg-type]
                ),
                expected_master_id=rec.record_id,
                expected_conflicts=[ConflictType.SINGLE_USE],
                expected_specialty=rec.medical_specialty,
                expected_route=RouteAction.ESCALATE_CLINICAL,
                perturbation_tags=["structured_single_use_conflict"],
            )
        )

    struct_rx_pool = _pick_records(
        master_records,
        lambda r: (
            (r.is_otc is True and r.is_rx is not True)
            or (r.is_rx is True and r.is_otc is not True)
        ),
        4,
        used_ids,
        rng,
    )
    for rec in struct_rx_pool:
        stated_rx = True if (rec.is_otc is True and rec.is_rx is not True) else False
        flags = _clean_flags_from_master(rec, is_rx=stated_rx)
        cid = next_id("struct_rx")
        cases.append(
            HoldoutCase(
                case_id=cid,
                incoming=IncomingHospitalItem(
                    item_id=cid,
                    raw_brand_name=rec.brand_name,
                    raw_catalog_number=rec.catalog_number,
                    raw_manufacturer=rec.company_name,
                    raw_description=rec.device_description,
                    **flags,  # type: ignore[arg-type]
                ),
                expected_master_id=rec.record_id,
                expected_conflicts=[ConflictType.RX_OTC],
                expected_specialty=rec.medical_specialty,
                expected_route=RouteAction.ESCALATE_CLINICAL,
                perturbation_tags=["structured_rx_otc_conflict"],
            )
        )

    struct_uom_pool = _pick_records(
        master_records,
        lambda r: r.device_count_in_base_package is not None,
        4,
        used_ids,
        rng,
    )
    for rec in struct_uom_pool:
        if rec.device_count_in_base_package == 1:
            wrong_pack, wrong_uom = 24, "BX"
        else:
            wrong_pack, wrong_uom = 1, "EA"
        flags = _clean_flags_from_master(rec, pack_count=wrong_pack, uom=wrong_uom)
        cid = next_id("struct_uom")
        cases.append(
            HoldoutCase(
                case_id=cid,
                incoming=IncomingHospitalItem(
                    item_id=cid,
                    raw_brand_name=rec.brand_name,
                    raw_catalog_number=rec.catalog_number,
                    raw_manufacturer=rec.company_name,
                    raw_description=rec.device_description,
                    **flags,  # type: ignore[arg-type]
                ),
                expected_master_id=rec.record_id,
                expected_conflicts=[ConflictType.UOM_PACKAGING],
                expected_specialty=rec.medical_specialty,
                expected_route=RouteAction.CONTENT_OPS_REVIEW,
                perturbation_tags=["structured_uom_conflict"],
            )
        )

    # 4. 24 narrative/semantic conflicts (8 latex, 8 single_use, 8 uom)
    narr_latex_pool = _pick_records(
        master_records,
        lambda r: r.is_labeled_as_no_nrl is True or r.is_labeled_as_nrl is True,
        8,
        used_ids,
        rng,
    )
    for idx, rec in enumerate(narr_latex_pool):
        if rec.is_labeled_as_no_nrl is True:
            phrase = _NARRATIVE_NRL_TRUE_PHRASES[idx % len(_NARRATIVE_NRL_TRUE_PHRASES)]
        else:
            phrase = _NARRATIVE_NO_NRL_PHRASES[idx % len(_NARRATIVE_NO_NRL_PHRASES)]
        flags = _clean_flags_from_master(rec, latex=None)
        cid = next_id("narr_latex")
        cases.append(
            HoldoutCase(
                case_id=cid,
                incoming=IncomingHospitalItem(
                    item_id=cid,
                    raw_brand_name=rec.brand_name,
                    raw_catalog_number=rec.catalog_number,
                    raw_manufacturer=_abbreviate_manufacturer(rec.company_name, rng),
                    raw_description=f"{rec.device_description}; {phrase}",
                    **flags,  # type: ignore[arg-type]
                ),
                expected_master_id=rec.record_id,
                expected_conflicts=[ConflictType.LATEX_NRL],
                expected_specialty=rec.medical_specialty,
                expected_route=RouteAction.ESCALATE_CLINICAL,
                perturbation_tags=["narrative_latex_conflict"],
            )
        )

    narr_su_pool = _pick_records(
        master_records,
        lambda r: r.is_single_use is not None,
        8,
        used_ids,
        rng,
    )
    for idx, rec in enumerate(narr_su_pool):
        if rec.is_single_use is True:
            phrase = _NARRATIVE_REUSABLE_PHRASES[idx % len(_NARRATIVE_REUSABLE_PHRASES)]
        else:
            phrase = _NARRATIVE_DISPOSABLE_PHRASES[idx % len(_NARRATIVE_DISPOSABLE_PHRASES)]
        flags = _clean_flags_from_master(rec, single_use=None)
        cid = next_id("narr_su")
        cases.append(
            HoldoutCase(
                case_id=cid,
                incoming=IncomingHospitalItem(
                    item_id=cid,
                    raw_brand_name=rec.brand_name,
                    raw_catalog_number=rec.catalog_number,
                    raw_manufacturer=_abbreviate_manufacturer(rec.company_name, rng),
                    raw_description=f"{rec.device_description}; {phrase}",
                    **flags,  # type: ignore[arg-type]
                ),
                expected_master_id=rec.record_id,
                expected_conflicts=[ConflictType.SINGLE_USE],
                expected_specialty=rec.medical_specialty,
                expected_route=RouteAction.ESCALATE_CLINICAL,
                perturbation_tags=["narrative_single_use_conflict"],
            )
        )

    narr_uom_pool = _pick_records(
        master_records,
        lambda r: r.device_count_in_base_package is not None,
        8,
        used_ids,
        rng,
    )
    for idx, rec in enumerate(narr_uom_pool):
        if rec.device_count_in_base_package == 1:
            phrase = _NARRATIVE_MULTI_PACK_PHRASES[idx % len(_NARRATIVE_MULTI_PACK_PHRASES)]
        else:
            phrase = _NARRATIVE_SINGLE_PACK_PHRASES[idx % len(_NARRATIVE_SINGLE_PACK_PHRASES)]
        flags = _clean_flags_from_master(rec, pack_count=None, uom="")
        cid = next_id("narr_uom")
        cases.append(
            HoldoutCase(
                case_id=cid,
                incoming=IncomingHospitalItem(
                    item_id=cid,
                    raw_brand_name=rec.brand_name,
                    raw_catalog_number=rec.catalog_number,
                    raw_manufacturer=_abbreviate_manufacturer(rec.company_name, rng),
                    raw_description=f"{rec.device_description}; {phrase}",
                    **flags,  # type: ignore[arg-type]
                ),
                expected_master_id=rec.record_id,
                expected_conflicts=[ConflictType.UOM_PACKAGING],
                expected_specialty=rec.medical_specialty,
                expected_route=RouteAction.CONTENT_OPS_REVIEW,
                perturbation_tags=["narrative_uom_conflict"],
            )
        )

    # 5. 18 specialty / classification mismatch cases
    spec_pool = _pick_records(
        master_records,
        lambda r: r.medical_specialty in _NEIGHBOR_SPECIALTY,
        18,
        used_ids,
        rng,
    )
    for rec in spec_pool:
        wrong_spec = _NEIGHBOR_SPECIALTY[rec.medical_specialty]
        flags = _clean_flags_from_master(rec, specialty=wrong_spec)
        cid = next_id("spec")
        cases.append(
            HoldoutCase(
                case_id=cid,
                incoming=IncomingHospitalItem(
                    item_id=cid,
                    raw_brand_name=rec.brand_name,
                    raw_catalog_number=_truncate_or_hyphenate_catalog(rec.catalog_number, rng),
                    raw_manufacturer=_abbreviate_manufacturer(rec.company_name, rng),
                    raw_description=_rephrase_hospital_description(rec, rng),
                    **flags,  # type: ignore[arg-type]
                ),
                expected_master_id=rec.record_id,
                expected_conflicts=[ConflictType.CLASSIFICATION_MISMATCH],
                expected_specialty=rec.medical_specialty,
                expected_route=RouteAction.CONTENT_OPS_REVIEW,
                perturbation_tags=["specialty_mismatch"],
            )
        )

    # 6. 15 real out-of-catalog / net-new FDA devices
    unseen_eligible = [r for r in unseen_records if r.medical_specialty.lower() != "unknown"]
    rng.shuffle(unseen_eligible)
    if len(unseen_eligible) < 15:
        raise ValueError(f"Need at least 15 unseen records, got {len(unseen_eligible)}")
    for rec in unseen_eligible[:15]:
        flags = _clean_flags_from_master(rec)
        cid = next_id("nomatch")
        cases.append(
            HoldoutCase(
                case_id=cid,
                incoming=IncomingHospitalItem(
                    item_id=cid,
                    raw_brand_name=rec.brand_name,
                    raw_catalog_number=rec.catalog_number,
                    raw_manufacturer=rec.company_name,
                    raw_description=rec.device_description,
                    **flags,  # type: ignore[arg-type]
                ),
                expected_master_id=None,
                expected_conflicts=[],
                expected_specialty=rec.medical_specialty,
                expected_route=RouteAction.CONTENT_OPS_REVIEW,
                perturbation_tags=["out_of_catalog_no_match"],
            )
        )

    if len(cases) != 120:
        raise RuntimeError(f"Expected 120 holdout cases, built {len(cases)}")
    return cases


def write_holdout_jsonl(cases: list[HoldoutCase], path: Path) -> None:
    """Write HoldoutCase list deterministically as UTF-8 JSONL."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [case.model_dump_json() for case in cases]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def load_holdout_jsonl(path: Path) -> list[HoldoutCase]:
    """Load HoldoutCase items from JSONL."""
    cases: list[HoldoutCase] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped:
            cases.append(HoldoutCase.model_validate(json.loads(stripped)))
    return cases


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    master_records = load_records_jsonl(DEFAULT_MASTER_PATH)
    unseen_records = load_records_jsonl(DEFAULT_UNSEEN_PATH)
    cases = build_holdout_cases(master_records, unseen_records, seed=42)
    write_holdout_jsonl(cases, DEFAULT_HOLDOUT_PATH)
    tag_counts = Counter(tag for case in cases for tag in case.perturbation_tags)
    LOGGER.info(
        "Saved %d holdout cases to %s: %s",
        len(cases),
        DEFAULT_HOLDOUT_PATH,
        dict(tag_counts),
    )


if __name__ == "__main__":
    main()
