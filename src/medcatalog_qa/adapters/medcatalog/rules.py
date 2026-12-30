"""Stage 1 deterministic clinical & operational conflict rules.

Design boundary:
    This module intentionally inspects ONLY explicit structured attributes
    (``stated_contains_latex``, ``stated_single_use``, ``stated_is_rx``,
    ``stated_units_per_pack``, ``stated_unit_of_measure``,
    ``stated_medical_specialty``) against FDA UDI master attributes.

    Unstructured natural-language contradictions embedded inside
    ``raw_description`` (e.g., "natural rubber elastomer sleeve" when
    ``stated_contains_latex`` is ``None``, or "autoclavable reusable steel
    assembly" when ``stated_single_use`` is ``None``) are deliberately left
    for Stage 2 LLM adjudication rather than brittle keyword regexes.
"""

from __future__ import annotations

from medcatalog_qa.core.contracts import (
    ConflictFinding,
    ConflictSeverity,
    ConflictType,
    IncomingHospitalItem,
    MasterDeviceRecord,
)

_MULTI_UNIT_UOMS = frozenset({"BX", "BOX", "CS", "CASE", "PK", "PACK", "CT", "CARTON"})


def severity_for_conflict(conflict_type: ConflictType) -> ConflictSeverity:
    """Map a conflict type to its clinical/operational risk severity."""
    if conflict_type in {
        ConflictType.LATEX_NRL,
        ConflictType.SINGLE_USE,
        ConflictType.RX_OTC,
    }:
        return ConflictSeverity.HIGH_CLINICAL
    return ConflictSeverity.MEDIUM_OPS


def detect_deterministic_conflicts(
    incoming: IncomingHospitalItem,
    master: MasterDeviceRecord | None,
    strict_latex_rule: bool = True,
    strict_single_use_rule: bool = True,
) -> list[ConflictFinding]:
    """Detect deterministic structured contradictions between hospital item and FDA master."""
    if master is None:
        return []

    findings: list[ConflictFinding] = []

    if strict_latex_rule and incoming.stated_contains_latex is not None:
        if incoming.stated_contains_latex is True and master.is_labeled_as_no_nrl is True:
            findings.append(
                ConflictFinding(
                    conflict_type=ConflictType.LATEX_NRL,
                    severity=ConflictSeverity.HIGH_CLINICAL,
                    evidence=(
                        "Hospital states contains_latex=True, "
                        "but FDA UDI master has is_labeled_as_no_nrl=True."
                    ),
                    source="rule",
                )
            )
        elif incoming.stated_contains_latex is False and master.is_labeled_as_nrl is True:
            findings.append(
                ConflictFinding(
                    conflict_type=ConflictType.LATEX_NRL,
                    severity=ConflictSeverity.HIGH_CLINICAL,
                    evidence=(
                        "Hospital states contains_latex=False, "
                        "but FDA UDI master has is_labeled_as_nrl=True."
                    ),
                    source="rule",
                )
            )

    if (
        strict_single_use_rule
        and incoming.stated_single_use is not None
        and master.is_single_use is not None
        and incoming.stated_single_use != master.is_single_use
    ):
        findings.append(
            ConflictFinding(
                conflict_type=ConflictType.SINGLE_USE,
                severity=ConflictSeverity.HIGH_CLINICAL,
                evidence=(
                    f"Hospital stated_single_use={incoming.stated_single_use} "
                    f"contradicts FDA master is_single_use={master.is_single_use}."
                ),
                source="rule",
            )
        )

    if incoming.stated_is_rx is not None:
        if incoming.stated_is_rx is True and master.is_otc is True and master.is_rx is not True:
            findings.append(
                ConflictFinding(
                    conflict_type=ConflictType.RX_OTC,
                    severity=ConflictSeverity.HIGH_CLINICAL,
                    evidence="Hospital states Rx=True, but FDA master is labeled OTC-only.",
                    source="rule",
                )
            )
        elif incoming.stated_is_rx is False and master.is_rx is True and master.is_otc is not True:
            findings.append(
                ConflictFinding(
                    conflict_type=ConflictType.RX_OTC,
                    severity=ConflictSeverity.HIGH_CLINICAL,
                    evidence="Hospital states Rx=False, but FDA master requires Rx.",
                    source="rule",
                )
            )

    master_pack = master.device_count_in_base_package
    in_uom = incoming.stated_unit_of_measure.strip().upper()
    if master_pack is not None:
        if incoming.stated_units_per_pack is not None:
            if incoming.stated_units_per_pack != master_pack:
                findings.append(
                    ConflictFinding(
                        conflict_type=ConflictType.UOM_PACKAGING,
                        severity=ConflictSeverity.MEDIUM_OPS,
                        evidence=(
                            f"Hospital stated_units_per_pack={incoming.stated_units_per_pack} "
                            f"({in_uom or 'UNSPEC'}) mismatches FDA base package={master_pack}."
                        ),
                        source="rule",
                    )
                )
        elif in_uom == "EA" and master_pack > 1:
            findings.append(
                ConflictFinding(
                    conflict_type=ConflictType.UOM_PACKAGING,
                    severity=ConflictSeverity.MEDIUM_OPS,
                    evidence=(
                        f"Hospital UOM='EA' mismatches multi-unit FDA base package={master_pack}."
                    ),
                    source="rule",
                )
            )
        elif in_uom in _MULTI_UNIT_UOMS and master_pack == 1:
            findings.append(
                ConflictFinding(
                    conflict_type=ConflictType.UOM_PACKAGING,
                    severity=ConflictSeverity.MEDIUM_OPS,
                    evidence=(
                        f"Hospital UOM='{in_uom}' mismatches single-unit FDA base package=1."
                    ),
                    source="rule",
                )
            )

    in_spec = incoming.stated_medical_specialty.strip()
    master_spec = master.medical_specialty.strip()
    if in_spec and master_spec and in_spec.lower() != master_spec.lower():
        findings.append(
            ConflictFinding(
                conflict_type=ConflictType.CLASSIFICATION_MISMATCH,
                severity=ConflictSeverity.MEDIUM_OPS,
                evidence=(
                    f"Hospital stated_medical_specialty='{in_spec}' "
                    f"differs from FDA specialty='{master_spec}'."
                ),
                source="rule",
            )
        )

    return findings
