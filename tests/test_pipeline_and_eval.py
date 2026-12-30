"""End-to-end integration tests for MedCatalogQAPipeline, LLM hybrid lift, and CLI."""

from __future__ import annotations

from pathlib import Path

from medcatalog_qa.adapters.medcatalog.fetch_openfda import load_records_jsonl
from medcatalog_qa.adapters.medcatalog.holdout_builder import load_holdout_jsonl
from medcatalog_qa.adapters.medcatalog.pipeline import MedCatalogQAPipeline
from medcatalog_qa.cli import main as cli_main
from medcatalog_qa.core.contracts import (
    BlockingCandidate,
    ConflictFinding,
    ConflictType,
    HoldoutCase,
    IncomingHospitalItem,
    LLMAdjudicationOutput,
    MasterDeviceRecord,
    ProviderCallResult,
    QADecision,
    RouteAction,
)
from medcatalog_qa.core.eval_runner import evaluate_decisions, render_comparison_markdown
from medcatalog_qa.core.router import create_provider
from medcatalog_qa.core.tracing import create_tracer, get_recorded_spans

REPO_ROOT = Path(__file__).resolve().parents[1]
MASTER_PATH = REPO_ROOT / "data" / "openfda_master_catalog.jsonl"
HOLDOUT_PATH = REPO_ROOT / "data" / "messy_holdout_v1.jsonl"


class ControlledNarrativeLLMProvider:
    """Controlled fake LLM provider for verifying Stage 2 lift and Stage 1 immutability."""

    def __init__(
        self,
        master_by_id: dict[str, MasterDeviceRecord],
        *,
        drop_all_conflicts: bool = False,
    ) -> None:
        self.master_by_id = master_by_id
        self.drop_all_conflicts = drop_all_conflicts

    def adjudicate(
        self,
        incoming: IncomingHospitalItem,
        candidates: list[BlockingCandidate],
        rule_findings: list[ConflictFinding],
        available_specialties: list[str],
    ) -> ProviderCallResult:
        top = candidates[0] if candidates else None
        if top is None or (not top.catalog_exact and top.lexical_score < 0.70):
            parsed = LLMAdjudicationOutput(
                matched_master_id=None,
                predicted_specialty=incoming.stated_medical_specialty,
                conflicts=[],
                confidence=0.80,
                rationale="No suitable master candidate.",
            )
        else:
            master = self.master_by_id[top.master_id]
            conflicts: list[ConflictType] = []
            if not self.drop_all_conflicts:
                desc_lower = incoming.raw_description.lower()
                if (
                    "natural rubber" in desc_lower or "caoutchouc" in desc_lower
                ) and master.is_labeled_as_no_nrl is True:
                    conflicts.append(ConflictType.LATEX_NRL)
                elif (
                    "non-latex" in desc_lower or "latex-free" in desc_lower
                ) and master.is_labeled_as_nrl is True:
                    conflicts.append(ConflictType.LATEX_NRL)

                if (
                    "reusable" in desc_lower
                    or "autoclavable" in desc_lower
                    or "reprocessable" in desc_lower
                    or "autoclave" in desc_lower
                ) and master.is_single_use is True:
                    conflicts.append(ConflictType.SINGLE_USE)
                elif (
                    "disposable" in desc_lower or "single-use" in desc_lower
                ) and master.is_single_use is False:
                    conflicts.append(ConflictType.SINGLE_USE)

                if (
                    any(k in desc_lower for k in ("carton of", "pack containing", "box of"))
                    and master.device_count_in_base_package == 1
                ):
                    conflicts.append(ConflictType.UOM_PACKAGING)
                elif (
                    "single loose unit" in desc_lower or "qty one" in desc_lower
                ) and (master.device_count_in_base_package or 1) > 1:
                    conflicts.append(ConflictType.UOM_PACKAGING)

            parsed = LLMAdjudicationOutput(
                matched_master_id=top.master_id,
                predicted_specialty=master.medical_specialty,
                conflicts=conflicts,
                confidence=0.95,
                rationale="Controlled narrative adjudication.",
            )

        return ProviderCallResult(
            provider_name="fake_llm",
            model_id="controlled-narrative-v1",
            parsed=parsed,
            raw_text=parsed.model_dump_json(),
            parse_failed=False,
            latency_ms=1.0,
            input_tokens=100,
            output_tokens=40,
            estimated_cost_usd=0.0001,
        )


def test_deterministic_baseline_full_holdout() -> None:
    master = load_records_jsonl(MASTER_PATH)
    holdout = load_holdout_jsonl(HOLDOUT_PATH)
    provider = create_provider("deterministic")
    pipeline = MedCatalogQAPipeline(master, provider)

    try:
        decisions = []
        blocking_hits = []
        for case in holdout:
            decision, hit = pipeline.process_case(case)
            decisions.append(decision)
            blocking_hits.append(hit)
    finally:
        pipeline.blocker.close()

    metrics = evaluate_decisions("deterministic_test", holdout, decisions, blocking_hits)

    assert metrics.total_cases == 120
    assert metrics.blocking_recall_at_k >= 0.95
    assert metrics.parse_failure_rate == 0.0
    assert metrics.failure_slices
    assert "clean_match" in metrics.failure_slices
    assert metrics.auto_approve_error_rate <= 0.05


def test_stage2_llm_lifts_conflicts_and_preserves_stage1_clinical_rules() -> None:
    master = load_records_jsonl(MASTER_PATH)
    holdout = load_holdout_jsonl(HOLDOUT_PATH)

    det_pipe = MedCatalogQAPipeline(master, create_provider("deterministic"))
    try:
        det_pairs = [det_pipe.process_case(c) for c in holdout]
    finally:
        det_pipe.blocker.close()
    det_metrics = evaluate_decisions(
        "det",
        holdout,
        [d for d, _ in det_pairs],
        [h for _, h in det_pairs],
    )

    llm_provider = ControlledNarrativeLLMProvider(
        {r.record_id: r for r in master}, drop_all_conflicts=False
    )
    llm_pipe = MedCatalogQAPipeline(master, llm_provider)
    try:
        llm_pairs = [llm_pipe.process_case(c) for c in holdout]
    finally:
        llm_pipe.blocker.close()
    llm_metrics = evaluate_decisions(
        "controlled_llm",
        holdout,
        [d for d, _ in llm_pairs],
        [h for _, h in llm_pairs],
    )

    assert llm_metrics.conflict_f1 > det_metrics.conflict_f1
    assert llm_metrics.clinical_conflict_recall > det_metrics.clinical_conflict_recall
    assert llm_metrics.clinical_conflict_recall >= 0.95

    # Stage 2 LLM returning conflicts=[] CANNOT erase Stage 1 HIGH_CLINICAL findings
    adversarial_provider = ControlledNarrativeLLMProvider(
        {r.record_id: r for r in master}, drop_all_conflicts=True
    )
    adv_pipe = MedCatalogQAPipeline(master, adversarial_provider)
    try:
        struct_latex_case = next(
            c for c in holdout if "structured_latex_conflict" in c.perturbation_tags
        )
        # Ensure Stage 2 runs by clearing catalog number or setting gray-zone condition,
        # and also verify direct call with existing catalog number
        perturbed_case = struct_latex_case.model_copy(
            update={
                "incoming": struct_latex_case.incoming.model_copy(
                    update={"stated_units_per_pack": None}
                )
            }
        )
        decision, _ = adv_pipe.process_case(perturbed_case)
        assert decision.stage_used == "stage2_llm_hybrid"
        assert any(f.conflict_type == ConflictType.LATEX_NRL for f in decision.conflicts)
        assert decision.route == RouteAction.ESCALATE_CLINICAL
    finally:
        adv_pipe.blocker.close()


def test_cli_eval_concurrency_and_compare(tmp_path: Path) -> None:
    out_a = tmp_path / "run_a.json"
    out_b = tmp_path / "run_b.json"
    traces_file = tmp_path / "traces.jsonl"
    cmp_md = tmp_path / "comparison.md"

    rc_a = cli_main(
        [
            "eval",
            "--provider",
            "deterministic",
            "--label",
            "run_a",
            "--limit",
            "12",
            "--concurrency",
            "4",
            "--traces-out",
            str(traces_file),
            "--out",
            str(out_a),
        ]
    )
    rc_b = cli_main(
        [
            "eval",
            "--provider",
            "deterministic",
            "--label",
            "run_b",
            "--limit",
            "12",
            "--no-llm-gray-zone",
            "--out",
            str(out_b),
        ]
    )
    assert rc_a == 0
    assert rc_b == 0
    assert traces_file.exists()
    assert len(traces_file.read_text(encoding="utf-8").splitlines()) == 12

    decs_a = out_a.with_suffix(".decisions.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(decs_a) == 12

    rc_cmp = cli_main(["compare", "--inputs", str(out_a), str(out_b), "--out", str(cmp_md)])
    assert rc_cmp == 0
    cmp_text = cmp_md.read_text(encoding="utf-8")
    assert "run_a" in cmp_text
    assert "run_b" in cmp_text
    assert "Failure Slices Breakdown" in cmp_text


def test_cli_eval_gate_and_mutation_gate(tmp_path: Path) -> None:
    out_json = tmp_path / "det.json"
    eval_rc = cli_main(
        [
            "eval",
            "--provider",
            "deterministic",
            "--label",
            "cli_smoke",
            "--out",
            str(out_json),
            "--gate",
        ]
    )
    assert out_json.exists()
    assert out_json.with_suffix(".decisions.jsonl").exists()
    assert eval_rc == 0

    mut_rc = cli_main(["mutation-gate"])
    assert mut_rc == 0


def test_pipeline_tracing_tokens_and_eval_runner_provider_identity() -> None:
    master = load_records_jsonl(MASTER_PATH)
    holdout = load_holdout_jsonl(HOLDOUT_PATH)
    tracer = create_tracer(service_name="test-pipeline-tokens")
    llm_provider = ControlledNarrativeLLMProvider({r.record_id: r for r in master})
    pipe = MedCatalogQAPipeline(master, llm_provider, tracer=tracer)
    try:
        stage1_case = next(c for c in holdout if "clean_match" in c.perturbation_tags)
        stage2_case = next(c for c in holdout if "narrative_latex_conflict" in c.perturbation_tags)
        d1, _ = pipe.process_case(stage1_case)
        d2, _ = pipe.process_case(stage2_case)
        d_item = pipe.process_item(stage2_case.incoming)
    finally:
        pipe.blocker.close()

    assert d1.input_tokens == 0
    assert d1.output_tokens == 0
    assert d2.input_tokens == 100
    assert d2.output_tokens == 40
    assert d_item.input_tokens == 100
    assert d_item.output_tokens == 40

    spans = get_recorded_spans(tracer)
    assert len(spans) == 3
    for sp in spans:
        attrs = sp["attributes"]
        for key in (
            "item_id",
            "stage_used",
            "provider",
            "model_id",
            "route",
            "latency_ms",
            "est_usd",
            "parse_failed",
            "input_tokens",
            "output_tokens",
            "medcatalog.input_tokens",
            "medcatalog.output_tokens",
        ):
            assert key in attrs
    assert spans[0]["attributes"]["case_id"] == stage1_case.case_id
    assert "blocking_hit" in spans[0]["attributes"]
    assert spans[1]["attributes"]["input_tokens"] == 100
    assert spans[1]["attributes"]["medcatalog.output_tokens"] == 40

    # 60% Stage 1 deterministic + 40% Stage 2 LLM -> identity must report the LLM provider
    cases_10 = [
        HoldoutCase(
            case_id=f"c_{i}",
            incoming=IncomingHospitalItem(item_id=f"c_{i}", raw_brand_name="Alpha"),
            expected_master_id="M1",
            expected_route=RouteAction.AUTO_APPROVE,
        )
        for i in range(10)
    ]
    decisions_10 = [
        QADecision(
            item_id=f"c_{i}",
            matched_master_id="M1",
            raw_confidence=0.95,
            calibrated_confidence=0.95,
            route=RouteAction.AUTO_APPROVE,
            stage_used="stage1_deterministic" if i < 6 else "stage2_llm_hybrid",
            provider_name="deterministic" if i < 6 else "openai",
            model_id="rules+duckdb+rapidfuzz" if i < 6 else "gpt-4o-mini",
        )
        for i in range(10)
    ]
    mixed_metrics = evaluate_decisions("mixed_60_40", cases_10, decisions_10, [True] * 10)
    assert mixed_metrics.provider_name == "openai"
    assert mixed_metrics.model_id == "gpt-4o-mini"

    local_metrics = mixed_metrics.model_copy(
        update={
            "provider_name": "ollama",
            "model_id": "llama3.1:8b",
            "est_usd_per_1k_items": 0.0,
        }
    )
    md = render_comparison_markdown([local_metrics])
    assert "N/A (local)" in md
    assert "$0.000" not in md
