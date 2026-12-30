"""Unit tests for Pydantic v2 contracts, calibration, routing, JSON parsing, and OTel tracing."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from medcatalog_qa.adapters.medcatalog.holdout_builder import write_holdout_jsonl
from medcatalog_qa.cli import main as cli_main
from medcatalog_qa.core.calibration import (
    calibrate_confidence,
    compute_ece,
    compute_expected_risk_per_1k,
    compute_reliability_bins,
    decide_route,
    render_calibration_report_markdown,
    sweep_auto_approve_thresholds,
)
from medcatalog_qa.core.contracts import (
    BlockingCandidate,
    CalibrationThresholds,
    ConflictFinding,
    ConflictSeverity,
    ConflictType,
    EvalMetrics,
    HoldoutCase,
    IncomingHospitalItem,
    LLMAdjudicationOutput,
    MasterDeviceRecord,
    ProviderCallResult,
    QADecision,
    ReliabilityBin,
    RouteAction,
    ThresholdSweepRow,
)
from medcatalog_qa.core.router import parse_adjudication_json
from medcatalog_qa.core.tracing import (
    create_tracer,
    get_recorded_spans,
    record_decision_attributes,
    trace_case,
)


def _sample_case(
    case_id: str = "c1",
    *,
    expected_master_id: str | None = "m1",
    expected_conflicts: list[ConflictType] | None = None,
    expected_specialty: str = "Cardiovascular",
    expected_route: RouteAction = RouteAction.AUTO_APPROVE,
) -> HoldoutCase:
    return HoldoutCase(
        case_id=case_id,
        incoming=IncomingHospitalItem(item_id=case_id, raw_brand_name="AlphaStent"),
        expected_master_id=expected_master_id,
        expected_conflicts=expected_conflicts or [],
        expected_specialty=expected_specialty,
        expected_route=expected_route,
    )


def _sample_decision(
    item_id: str = "c1",
    *,
    matched_master_id: str | None = "m1",
    conflicts: list[ConflictFinding] | None = None,
    predicted_specialty: str = "Cardiovascular",
    route: RouteAction = RouteAction.AUTO_APPROVE,
) -> QADecision:
    return QADecision(
        item_id=item_id,
        matched_master_id=matched_master_id,
        predicted_specialty=predicted_specialty,
        conflicts=conflicts or [],
        raw_confidence=0.95,
        calibrated_confidence=0.95,
        route=route,
        stage_used="stage1_deterministic",
    )


def test_contracts_forbid_extra_fields() -> None:
    with pytest.raises(ValidationError):
        MasterDeviceRecord(record_id="r1", unknown_extra="nope")  # type: ignore[call-arg]

    with pytest.raises(ValidationError):
        IncomingHospitalItem(item_id="i1", unexpected=123)  # type: ignore[call-arg]

    with pytest.raises(ValidationError):
        BlockingCandidate(
            master_id="m1",
            brand_name="B",
            catalog_number="C",
            company_name="Co",
            medical_specialty="Spec",
            device_description="Desc",
            lexical_score=0.9,
            extra_field=True,  # type: ignore[call-arg]
        )

    with pytest.raises(ValidationError):
        LLMAdjudicationOutput(
            matched_master_id="m1",
            predicted_specialty="Cardiovascular",
            conflicts=[],
            confidence=0.9,
            rationale="ok",
            bogus="bad",  # type: ignore[call-arg]
        )

    with pytest.raises(ValidationError):
        CalibrationThresholds(unknown_threshold=0.5)  # type: ignore[call-arg]

    with pytest.raises(ValidationError):
        ThresholdSweepRow(
            threshold=0.85,
            auto_approve_count=1,
            auto_approve_rate=0.5,
            auto_approve_precision=1.0,
            auto_approve_error_rate=0.0,
            expected_risk_per_1k=500.0,
            extra_metric=0.1,  # type: ignore[call-arg]
        )

    with pytest.raises(ValidationError):
        ReliabilityBin(
            bin_label="[0.80, 1.00]",
            lower=0.8,
            upper=1.0,
            count=2,
            avg_confidence=0.9,
            empirical_accuracy=1.0,
            abs_gap=0.1,
            extra_col=True,  # type: ignore[call-arg]
        )

    with pytest.raises(ValidationError):
        ProviderCallResult(
            provider_name="openai",
            model_id="gpt-4o-mini",
            extra_col=1,  # type: ignore[call-arg]
        )

    with pytest.raises(ValidationError):
        EvalMetrics(
            run_label="r",
            provider_name="p",
            model_id="m",
            total_cases=0,
            blocking_recall_at_k=0.0,
            match_precision=0.0,
            match_recall=0.0,
            match_f1=0.0,
            no_match_abstention_accuracy=1.0,
            conflict_precision=1.0,
            conflict_recall=1.0,
            conflict_f1=1.0,
            clinical_conflict_recall=1.0,
            classification_accuracy=1.0,
            ece=0.0,
            auto_approve_rate=0.0,
            auto_approve_error_rate=0.0,
            expected_risk_per_1k=0.0,
            llm_invocation_rate=0.0,
            parse_failure_rate=0.0,
            p50_latency_ms=0.0,
            p95_latency_ms=0.0,
            est_usd_per_1k_items=0.0,
            bad_field="x",  # type: ignore[call-arg]
        )


def test_calibrate_confidence_boundaries() -> None:
    # Parse failure always clamps <= 0.25
    assert calibrate_confidence(1.0, 1.0, 0.5, 0, True, "stage2_llm_hybrid") == pytest.approx(
        0.25
    )
    assert calibrate_confidence(0.4, 0.9, 0.3, 0, True, "stage2_llm_hybrid") == pytest.approx(
        0.12
    )

    # Narrow gap penalty when gap == 0.0 -> factor 0.72
    assert calibrate_confidence(1.0, 0.98, 0.0, 0, False, "stage1_deterministic") == pytest.approx(
        0.72 * (0.65 * 1.0 + 0.35 * 0.98), abs=1e-5
    )

    # Stage 1 caps at 0.84 when lexical_top1 < 0.95
    assert calibrate_confidence(0.99, 0.90, 0.3, 0, False, "stage1_deterministic") == pytest.approx(
        0.84
    )

    # Rule conflict penalty capped at 0.85 (>= 4 conflicts)
    assert calibrate_confidence(1.0, 1.0, 0.5, 10, False, "stage2_llm_hybrid") == pytest.approx(
        0.85
    )

    # Clamping out-of-range inputs
    assert calibrate_confidence(1.5, 1.2, 0.5, -2, False, "stage2_llm_hybrid") == pytest.approx(
        1.0
    )
    assert calibrate_confidence(-0.5, 0.0, 0.0, 0, False, "stage1_deterministic") == pytest.approx(
        0.0
    )

    # Abstention (NO_MATCH): low top1 supports abstention and narrow gap is not penalized
    abs_conf = calibrate_confidence(
        0.95, 0.15, 0.0, 0, False, "stage2_llm_hybrid", is_abstention=True
    )
    assert abs_conf == pytest.approx(0.95 * (0.85 + 0.15 * (1.0 - 0.15)), abs=1e-5)
    assert abs_conf > 0.90


def test_decide_route_paths() -> None:
    thresholds = CalibrationThresholds()
    clinical_finding = ConflictFinding(
        conflict_type=ConflictType.LATEX_NRL,
        severity=ConflictSeverity.HIGH_CLINICAL,
        evidence="Latex mismatch",
        source="rule",
    )
    ops_finding = ConflictFinding(
        conflict_type=ConflictType.UOM_PACKAGING,
        severity=ConflictSeverity.MEDIUM_OPS,
        evidence="Pack mismatch",
        source="rule",
    )

    # High clinical conflict always escalates regardless of high confidence
    assert decide_route(0.99, [clinical_finding], False, "m1", thresholds) == (
        RouteAction.ESCALATE_CLINICAL
    )

    # None matched_master_id goes to CONTENT_OPS_REVIEW
    assert decide_route(0.99, [], False, None, thresholds) == RouteAction.CONTENT_OPS_REVIEW

    # Parse failure goes to CONTENT_OPS_REVIEW
    assert decide_route(0.99, [], True, "m1", thresholds) == RouteAction.CONTENT_OPS_REVIEW

    # Medium ops conflict goes to CONTENT_OPS_REVIEW
    assert decide_route(0.99, [ops_finding], False, "m1", thresholds) == (
        RouteAction.CONTENT_OPS_REVIEW
    )

    # Clean high-confidence item goes to AUTO_APPROVE
    assert decide_route(0.90, [], False, "m1", thresholds) == RouteAction.AUTO_APPROVE

    # Borderline confidence goes to CONTENT_OPS_REVIEW
    assert decide_route(0.87, [], False, "m1", thresholds) == RouteAction.CONTENT_OPS_REVIEW


def test_compute_ece_calibrated_and_overconfident() -> None:
    # Perfectly calibrated: 1.0 all correct, 0.0 all wrong -> ECE = 0.0
    ece_perfect = compute_ece([1.0, 1.0, 0.0, 0.0], [True, True, False, False], n_bins=10)
    assert ece_perfect == pytest.approx(0.0)

    # Overconfident: 0.95 confidence but all wrong -> ECE ~ 0.95
    ece_over = compute_ece([0.95, 0.95, 0.95], [False, False, False], n_bins=10)
    assert ece_over == pytest.approx(0.95)

    with pytest.raises(ValueError):
        compute_ece([0.5], [True, False])


def test_compute_expected_risk_per_1k_asymmetry() -> None:
    thresholds = CalibrationThresholds(
        false_accept_clinical_cost=20.0,
        false_accept_ops_cost=5.0,
        manual_review_cost=1.0,
    )

    # Missed clinical conflict auto-approved -> 20.0 * 1000 = 20000.0
    clin_risk = compute_expected_risk_per_1k(
        [
            _sample_case(
                "c_clin",
                expected_conflicts=[ConflictType.LATEX_NRL],
                expected_route=RouteAction.ESCALATE_CLINICAL,
            )
        ],
        [_sample_decision("c_clin", route=RouteAction.AUTO_APPROVE)],
        thresholds,
    )
    assert clin_risk == pytest.approx(20000.0)

    # Missed clinical escalation placed in general Content Ops review queue -> 5.0 * 1000 = 5000.0
    missed_escalation_risk = compute_expected_risk_per_1k(
        [
            _sample_case(
                "c_clin_queue",
                expected_conflicts=[ConflictType.LATEX_NRL],
                expected_route=RouteAction.ESCALATE_CLINICAL,
            )
        ],
        [_sample_decision("c_clin_queue", route=RouteAction.CONTENT_OPS_REVIEW)],
        thresholds,
    )
    assert missed_escalation_risk == pytest.approx(5000.0)

    # Missed ops conflict auto-approved -> 5.0 * 1000 = 5000.0
    ops_risk = compute_expected_risk_per_1k(
        [
            _sample_case(
                "c_ops",
                expected_conflicts=[ConflictType.UOM_PACKAGING],
                expected_route=RouteAction.CONTENT_OPS_REVIEW,
            )
        ],
        [_sample_decision("c_ops", route=RouteAction.AUTO_APPROVE)],
        thresholds,
    )
    assert ops_risk == pytest.approx(5000.0)
    assert clin_risk > ops_risk

    # Sent to review -> 1.0 * 1000 = 1000.0
    review_risk = compute_expected_risk_per_1k(
        [_sample_case("c_rev")],
        [_sample_decision("c_rev", route=RouteAction.CONTENT_OPS_REVIEW)],
        thresholds,
    )
    assert review_risk == pytest.approx(1000.0)

    # Correct auto-approve -> 0.0
    clean_risk = compute_expected_risk_per_1k(
        [_sample_case("c_ok")],
        [_sample_decision("c_ok", route=RouteAction.AUTO_APPROVE)],
        thresholds,
    )
    assert clean_risk == pytest.approx(0.0)


def test_parse_adjudication_json_variants() -> None:
    raw = json.dumps(
        {
            "matched_master_id": "m1",
            "predicted_specialty": "Cardiovascular",
            "conflicts": ["latex_nrl_contradiction"],
            "confidence": 0.91,
            "rationale": "Exact catalog hit with latex contradiction.",
        }
    )
    parsed_raw = parse_adjudication_json(raw)
    assert parsed_raw.matched_master_id == "m1"
    assert parsed_raw.conflicts == [ConflictType.LATEX_NRL]

    fenced = f"Here is the adjudication:\n```json\n{raw}\n```\nDone."
    parsed_fenced = parse_adjudication_json(fenced)
    assert parsed_fenced.confidence == pytest.approx(0.91)

    with pytest.raises(ValueError):
        parse_adjudication_json("not valid json at all")

    with pytest.raises(ValueError):
        parse_adjudication_json('{"matched_master_id": "m1", "extra": 1}')


def test_otel_jsonl_span_exporter(tmp_path: Path) -> None:
    trace_file = tmp_path / "spans.jsonl"
    tracer = create_tracer(service_name="test-medcatalog", jsonl_path=trace_file)
    decision = _sample_decision("item_42", route=RouteAction.ESCALATE_CLINICAL).model_copy(
        update={"input_tokens": 321, "output_tokens": 45}
    )

    with trace_case(tracer, "item_42", stage_used="stage1_deterministic") as span:
        record_decision_attributes(span, decision)

    assert trace_file.exists()
    lines = [line for line in trace_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 1

    disk_span = json.loads(lines[0])
    assert disk_span["name"] == "medcatalog.qa.case"
    assert disk_span["attributes"]["item_id"] == "item_42"
    assert disk_span["attributes"]["route"] == "escalate_clinical"
    assert disk_span["attributes"]["input_tokens"] == 321
    assert disk_span["attributes"]["output_tokens"] == 45
    assert disk_span["attributes"]["medcatalog.input_tokens"] == 321
    assert disk_span["attributes"]["medcatalog.output_tokens"] == 45
    assert len(disk_span["trace_id"]) == 32
    assert len(disk_span["span_id"]) == 16

    memory_spans = get_recorded_spans(tracer)
    assert len(memory_spans) == 1
    assert memory_spans[0]["attributes"]["item_id"] == "item_42"


def test_sweep_auto_approve_thresholds_monotonicity_and_risk_drop() -> None:
    cases = [
        _sample_case("c_clean_hi"),
        _sample_case("c_clean_mid"),
        _sample_case(
            "c_clin_missed",
            expected_conflicts=[ConflictType.LATEX_NRL],
            expected_route=RouteAction.ESCALATE_CLINICAL,
        ),
        _sample_case(
            "c_ops_missed",
            expected_conflicts=[ConflictType.UOM_PACKAGING],
            expected_route=RouteAction.CONTENT_OPS_REVIEW,
        ),
    ]
    decisions = [
        _sample_decision("c_clean_hi").model_copy(update={"calibrated_confidence": 0.96}),
        _sample_decision("c_clean_mid").model_copy(update={"calibrated_confidence": 0.89}),
        # Fail-closed capped narrative conflicts at 0.78
        _sample_decision(
            "c_clin_missed", route=RouteAction.CONTENT_OPS_REVIEW
        ).model_copy(update={"calibrated_confidence": 0.78}),
        _sample_decision(
            "c_ops_missed", route=RouteAction.CONTENT_OPS_REVIEW
        ).model_copy(update={"calibrated_confidence": 0.78}),
    ]

    rows = sweep_auto_approve_thresholds(cases, decisions)
    assert [r.threshold for r in rows] == [0.75, 0.80, 0.85, 0.88, 0.90, 0.92, 0.95]

    # Auto-approve rate is monotonically non-increasing as threshold rises
    rates = [r.auto_approve_rate for r in rows]
    assert rates == sorted(rates, reverse=True)

    by_t = {r.threshold: r for r in rows}
    # At 0.75 both fail-closed 0.78 items leak into auto-approve -> 2/4 errors, high risk
    assert by_t[0.75].auto_approve_rate == pytest.approx(1.0)
    assert by_t[0.75].auto_approve_error_rate == pytest.approx(0.5)
    assert by_t[0.75].auto_approve_precision == pytest.approx(0.5)
    # Risk: (0 + 0 + 20 + 5) / 4 * 1000 = 6250.0
    assert by_t[0.75].expected_risk_per_1k == pytest.approx(6250.0)

    # Raising threshold above 0.78 eliminates auto-approve errors and sharply drops risk
    # Risk at 0.88: (0 + 0 + 5 + 1) / 4 * 1000 = 1500.0
    assert by_t[0.88].auto_approve_rate == pytest.approx(0.5)
    assert by_t[0.88].auto_approve_error_rate == pytest.approx(0.0)
    assert by_t[0.88].auto_approve_precision == pytest.approx(1.0)
    assert by_t[0.88].expected_risk_per_1k == pytest.approx(1500.0)
    assert by_t[0.88].expected_risk_per_1k < by_t[0.75].expected_risk_per_1k

    # At 0.95 only the 0.96 clean item remains auto-approved
    assert by_t[0.95].auto_approve_rate == pytest.approx(0.25)
    assert by_t[0.95].auto_approve_precision == pytest.approx(1.0)

    # Threshold above all confidences yields 0 auto-approvals and None precision
    zero_rows = sweep_auto_approve_thresholds(cases, decisions, thresholds_grid=(0.99,))
    assert zero_rows[0].auto_approve_count == 0
    assert zero_rows[0].auto_approve_rate == 0.0
    assert zero_rows[0].auto_approve_error_rate == 0.0
    assert zero_rows[0].auto_approve_precision is None

    with pytest.raises(ValueError):
        sweep_auto_approve_thresholds(cases[:1], decisions)
    with pytest.raises(ValueError):
        sweep_auto_approve_thresholds(cases, decisions, thresholds_grid=(1.2,))


def test_compute_reliability_bins_accuracy_and_ece_consistency() -> None:
    confidences = [0.25, 0.35, 0.70, 0.78, 0.90, 1.00]
    correctness = [False, True, False, False, True, True]

    bins = compute_reliability_bins(confidences, correctness, n_bins=5)
    assert len(bins) == 5
    assert [b.bin_label for b in bins] == [
        "[0.00, 0.20)",
        "[0.20, 0.40)",
        "[0.40, 0.60)",
        "[0.60, 0.80)",
        "[0.80, 1.00]",
    ]

    # Empty bins keep count=0 and None summary stats
    assert bins[0].count == 0
    assert bins[0].avg_confidence is None
    assert bins[0].empirical_accuracy is None
    assert bins[0].abs_gap is None
    assert bins[2].count == 0

    # Populated bins match exact averages and absolute gaps
    assert bins[1].count == 2
    assert bins[1].avg_confidence == pytest.approx(0.30)
    assert bins[1].empirical_accuracy == pytest.approx(0.50)
    assert bins[1].abs_gap == pytest.approx(0.20)

    assert bins[3].count == 2
    assert bins[3].avg_confidence == pytest.approx(0.74)
    assert bins[3].empirical_accuracy == pytest.approx(0.0)
    assert bins[3].abs_gap == pytest.approx(0.74)

    assert bins[4].count == 2
    assert bins[4].avg_confidence == pytest.approx(0.95)
    assert bins[4].empirical_accuracy == pytest.approx(1.0)
    assert bins[4].abs_gap == pytest.approx(0.05)

    # Weighted bin gaps must match compute_ece with identical n_bins
    weighted_ece = sum(
        (b.count / len(confidences)) * b.abs_gap
        for b in bins
        if b.count > 0 and b.abs_gap is not None
    )
    assert weighted_ece == pytest.approx(compute_ece(confidences, correctness, n_bins=5), abs=1e-5)

    # Empty inputs return empty bins; invalid args raise ValueError
    empty_bins = compute_reliability_bins([], [], n_bins=5)
    assert len(empty_bins) == 5
    assert all(b.count == 0 and b.abs_gap is None for b in empty_bins)

    with pytest.raises(ValueError):
        compute_reliability_bins([0.5], [True, False])
    with pytest.raises(ValueError):
        compute_reliability_bins([0.5], [True], n_bins=0)


def test_calibration_report_markdown_and_cli(tmp_path: Path) -> None:
    cases = [
        _sample_case("c1"),
        _sample_case("c2"),
        _sample_case(
            "c3",
            expected_conflicts=[ConflictType.SINGLE_USE],
            expected_route=RouteAction.ESCALATE_CLINICAL,
        ),
    ]
    decisions = [
        _sample_decision("c1").model_copy(update={"calibrated_confidence": 0.96}),
        _sample_decision("c2").model_copy(update={"calibrated_confidence": 0.86}),
        _sample_decision("c3", route=RouteAction.CONTENT_OPS_REVIEW).model_copy(
            update={"calibrated_confidence": 0.78}
        ),
    ]

    sweep_rows = sweep_auto_approve_thresholds(cases, decisions)
    rel_bins = compute_reliability_bins(
        [d.calibrated_confidence for d in decisions],
        [True, True, False],
        n_bins=5,
    )
    md = render_calibration_report_markdown(
        sweep_rows,
        rel_bins,
        run_label="unit_test_run",
        total_cases=3,
        ece=compute_ece([d.calibrated_confidence for d in decisions], [True, True, False]),
    )
    assert "# Calibration & Auto-Approve Threshold Report (`unit_test_run`)" in md
    assert (
        "| threshold | auto_approve_rate | auto_approve_precision "
        "| auto_approve_error_rate | expected_risk_per_1k |"
    ) in md
    assert "| bin | count | avg_confidence | empirical_accuracy | abs_gap |" in md
    assert "| [0.00, 0.20) | 0 | N/A | N/A | N/A |" in md

    holdout_file = tmp_path / "mini_holdout.jsonl"
    decisions_file = tmp_path / "mini_run.decisions.jsonl"
    out_md = tmp_path / "mini_calibration.md"
    write_holdout_jsonl(cases, holdout_file)
    decisions_file.write_text(
        "\n".join(d.model_dump_json() for d in decisions) + "\n",
        encoding="utf-8",
    )

    rc = cli_main(
        [
            "calibration-report",
            "--decisions",
            str(decisions_file),
            "--holdout",
            str(holdout_file),
            "--out",
            str(out_md),
        ]
    )
    assert rc == 0
    assert out_md.exists()
    written = out_md.read_text(encoding="utf-8")
    assert "`mini_run`" in written
    assert "| 0.85 | 66.7% | 100.0% | 0.0% |" in written
    assert "| 0.75 | 100.0% | 66.7% | 33.3% |" in written
