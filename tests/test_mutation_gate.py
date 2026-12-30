"""Tests proving the release gate catches intentional rule regressions."""

from __future__ import annotations

from pathlib import Path

from medcatalog_qa.adapters.medcatalog.fetch_openfda import load_records_jsonl
from medcatalog_qa.adapters.medcatalog.holdout_builder import load_holdout_jsonl
from medcatalog_qa.adapters.medcatalog.pipeline import MedCatalogQAPipeline
from medcatalog_qa.core.eval_runner import check_release_gate, evaluate_decisions
from medcatalog_qa.core.router import create_provider

REPO_ROOT = Path(__file__).resolve().parents[1]
MASTER_PATH = REPO_ROOT / "data" / "openfda_master_catalog.jsonl"
HOLDOUT_PATH = REPO_ROOT / "data" / "messy_holdout_v1.jsonl"


def _run_with_flags(*, strict_latex_rule: bool, strict_single_use_rule: bool):
    master = load_records_jsonl(MASTER_PATH)
    holdout = load_holdout_jsonl(HOLDOUT_PATH)
    pipeline = MedCatalogQAPipeline(
        master,
        create_provider("deterministic"),
        strict_latex_rule=strict_latex_rule,
        strict_single_use_rule=strict_single_use_rule,
    )
    try:
        pairs = [pipeline.process_case(case) for case in holdout]
    finally:
        pipeline.blocker.close()
    decisions = [d for d, _ in pairs]
    hits = [h for _, h in pairs]
    return evaluate_decisions(
        f"latex_{strict_latex_rule}_su_{strict_single_use_rule}",
        holdout,
        decisions,
        hits,
    )


def test_mutation_strict_latex_false_caught_by_release_gate() -> None:
    healthy = _run_with_flags(strict_latex_rule=True, strict_single_use_rule=True)
    mutant = _run_with_flags(strict_latex_rule=False, strict_single_use_rule=True)

    healthy_ok, _ = check_release_gate(healthy, min_clinical_recall=0.45)
    assert healthy_ok is True

    assert mutant.clinical_conflict_recall < healthy.clinical_conflict_recall
    assert mutant.expected_risk_per_1k > healthy.expected_risk_per_1k

    passed, reasons = check_release_gate(mutant, baseline=healthy, min_clinical_recall=0.45)
    assert passed is False
    assert any("clinical_conflict_recall regressed" in r for r in reasons)


def test_mutation_strict_single_use_false_caught_by_release_gate() -> None:
    healthy = _run_with_flags(strict_latex_rule=True, strict_single_use_rule=True)
    mutant = _run_with_flags(strict_latex_rule=True, strict_single_use_rule=False)

    healthy_ok, _ = check_release_gate(healthy, min_clinical_recall=0.45)
    assert healthy_ok is True

    assert mutant.clinical_conflict_recall < healthy.clinical_conflict_recall
    assert mutant.expected_risk_per_1k > healthy.expected_risk_per_1k

    passed, reasons = check_release_gate(mutant, baseline=healthy, min_clinical_recall=0.45)
    assert passed is False
    assert any("clinical_conflict_recall regressed" in r for r in reasons)
