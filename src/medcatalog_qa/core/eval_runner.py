"""Evaluation metrics computation, release gate checks, and Markdown reporting."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence

from medcatalog_qa.core.calibration import (
    CLINICAL_CONFLICT_TYPES,
    compute_ece,
    compute_expected_risk_per_1k,
)
from medcatalog_qa.core.contracts import (
    CalibrationThresholds,
    ConflictType,
    EvalMetrics,
    HoldoutCase,
    QADecision,
    RouteAction,
)


def _safe_div(numerator: float, denominator: float, default: float = 0.0) -> float:
    return numerator / denominator if denominator > 0 else default


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo = int(rank)
    hi = min(lo + 1, len(ordered) - 1)
    frac = rank - lo
    return float(ordered[lo] + (ordered[hi] - ordered[lo]) * frac)


def _f1(precision: float, recall: float) -> float:
    if precision + recall <= 0.0:
        return 0.0
    return (2.0 * precision * recall) / (precision + recall)


def evaluate_decisions(
    run_label: str,
    cases: list[HoldoutCase],
    decisions: list[QADecision],
    blocking_hits: list[bool],
    thresholds: CalibrationThresholds | None = None,
) -> EvalMetrics:
    """Compute end-to-end matching, conflict, calibration, risk, latency, and cost metrics."""
    if not (len(cases) == len(decisions) == len(blocking_hits)):
        raise ValueError(
            "Length mismatch among cases, decisions, and blocking_hits: "
            f"{len(cases)}, {len(decisions)}, {len(blocking_hits)}"
        )

    effective_thresholds = thresholds or CalibrationThresholds()
    total = len(cases)

    if total == 0:
        return EvalMetrics(
            run_label=run_label,
            provider_name="unknown",
            model_id="unknown",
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
            failure_slices={},
        )

    non_det_decisions = [
        d
        for d in decisions
        if d.stage_used == "stage2_llm_hybrid" or d.provider_name != "deterministic"
    ]
    identity_decisions = non_det_decisions or decisions
    provider_name = Counter(d.provider_name for d in identity_decisions).most_common(1)[0][0]
    model_id = Counter(d.model_id for d in identity_decisions).most_common(1)[0][0]

    # Blocking recall@k over in-catalog cases (or all cases if none are in-catalog).
    in_catalog_indices = [i for i, c in enumerate(cases) if c.expected_master_id is not None]
    if in_catalog_indices:
        blocking_recall_at_k = sum(1 for i in in_catalog_indices if blocking_hits[i]) / len(
            in_catalog_indices
        )
    else:
        blocking_recall_at_k = sum(1 for hit in blocking_hits if hit) / total

    # Entity matching P/R/F1 and out-of-catalog abstention accuracy.
    match_tp = 0
    match_pred_pos = 0
    match_gold_pos = 0
    null_gold_count = 0
    null_correct_count = 0

    # Conflict P/R/F1 and clinical conflict recall.
    gold_conflict_pairs: set[tuple[str, ConflictType]] = set()
    pred_conflict_pairs: set[tuple[str, ConflictType]] = set()
    gold_clinical_pairs: set[tuple[str, ConflictType]] = set()
    pred_clinical_pairs: set[tuple[str, ConflictType]] = set()

    # Specialty classification, calibration correctness, and routing statistics.
    spec_total = 0
    spec_correct = 0
    correctness_flags: list[bool] = []
    auto_approve_count = 0
    auto_approve_errors = 0
    llm_invocations = 0
    parse_failures = 0

    slice_stats: dict[str, dict[str, int]] = defaultdict(
        lambda: {
            "count": 0,
            "match_correct": 0,
            "conflict_correct": 0,
            "route_correct": 0,
            "exact_correct": 0,
        }
    )

    for case, decision in zip(cases, decisions, strict=True):
        if case.expected_master_id is not None:
            match_gold_pos += 1
        else:
            null_gold_count += 1
            if decision.matched_master_id is None:
                null_correct_count += 1

        if decision.matched_master_id is not None:
            match_pred_pos += 1
            if decision.matched_master_id == case.expected_master_id:
                match_tp += 1

        case_gold_conflicts = set(case.expected_conflicts)
        case_pred_conflicts = {f.conflict_type for f in decision.conflicts}
        for ct in case_gold_conflicts:
            gold_conflict_pairs.add((case.case_id, ct))
            if ct in CLINICAL_CONFLICT_TYPES:
                gold_clinical_pairs.add((case.case_id, ct))
        for ct in case_pred_conflicts:
            pred_conflict_pairs.add((case.case_id, ct))
            if ct in CLINICAL_CONFLICT_TYPES:
                pred_clinical_pairs.add((case.case_id, ct))

        spec_ok = True
        if case.expected_specialty:
            spec_total += 1
            spec_ok = (
                decision.predicted_specialty.strip().lower()
                == case.expected_specialty.strip().lower()
            )
            if spec_ok:
                spec_correct += 1

        match_ok = decision.matched_master_id == case.expected_master_id
        conflict_ok = case_pred_conflicts == case_gold_conflicts
        route_ok = decision.route == case.expected_route
        is_correct = match_ok and conflict_ok and spec_ok
        correctness_flags.append(is_correct)

        if decision.route == RouteAction.AUTO_APPROVE:
            auto_approve_count += 1
            if not is_correct or not route_ok:
                auto_approve_errors += 1

        if decision.stage_used == "stage2_llm_hybrid":
            llm_invocations += 1
        if decision.parse_failed:
            parse_failures += 1

        tags = case.perturbation_tags or ["untagged"]
        for tag in tags:
            bucket = slice_stats[tag]
            bucket["count"] += 1
            if match_ok:
                bucket["match_correct"] += 1
            if conflict_ok:
                bucket["conflict_correct"] += 1
            if route_ok:
                bucket["route_correct"] += 1
            if is_correct and route_ok:
                bucket["exact_correct"] += 1

    match_precision = _safe_div(match_tp, match_pred_pos, default=0.0)
    match_recall = _safe_div(match_tp, match_gold_pos, default=0.0)
    match_f1 = _f1(match_precision, match_recall)
    abstention_acc = _safe_div(null_correct_count, null_gold_count, default=1.0)

    conflict_tp = len(gold_conflict_pairs & pred_conflict_pairs)
    conflict_precision = _safe_div(
        conflict_tp,
        len(pred_conflict_pairs),
        default=1.0 if not gold_conflict_pairs else 0.0,
    )
    conflict_recall = _safe_div(conflict_tp, len(gold_conflict_pairs), default=1.0)
    conflict_f1 = _f1(conflict_precision, conflict_recall)

    clinical_tp = len(gold_clinical_pairs & pred_clinical_pairs)
    clinical_conflict_recall = _safe_div(clinical_tp, len(gold_clinical_pairs), default=1.0)

    classification_accuracy = _safe_div(spec_correct, spec_total, default=1.0)
    ece = compute_ece(
        [d.calibrated_confidence for d in decisions],
        correctness_flags,
        n_bins=10,
    )
    auto_approve_rate = auto_approve_count / total
    auto_approve_error_rate = _safe_div(auto_approve_errors, auto_approve_count, default=0.0)
    expected_risk_per_1k = compute_expected_risk_per_1k(
        cases, decisions, effective_thresholds
    )

    latencies = [d.latency_ms for d in decisions]
    total_usd = sum(d.estimated_cost_usd for d in decisions)

    failure_slices = {
        tag: {
            "count": stats["count"],
            "match_accuracy": round(stats["match_correct"] / stats["count"], 4),
            "conflict_accuracy": round(stats["conflict_correct"] / stats["count"], 4),
            "route_accuracy": round(stats["route_correct"] / stats["count"], 4),
            "exact_accuracy": round(stats["exact_correct"] / stats["count"], 4),
        }
        for tag, stats in sorted(slice_stats.items())
    }

    return EvalMetrics(
        run_label=run_label,
        provider_name=provider_name,
        model_id=model_id,
        total_cases=total,
        blocking_recall_at_k=round(blocking_recall_at_k, 6),
        match_precision=round(match_precision, 6),
        match_recall=round(match_recall, 6),
        match_f1=round(match_f1, 6),
        no_match_abstention_accuracy=round(abstention_acc, 6),
        conflict_precision=round(conflict_precision, 6),
        conflict_recall=round(conflict_recall, 6),
        conflict_f1=round(conflict_f1, 6),
        clinical_conflict_recall=round(clinical_conflict_recall, 6),
        classification_accuracy=round(classification_accuracy, 6),
        ece=round(ece, 6),
        auto_approve_rate=round(auto_approve_rate, 6),
        auto_approve_error_rate=round(auto_approve_error_rate, 6),
        expected_risk_per_1k=round(expected_risk_per_1k, 6),
        llm_invocation_rate=round(llm_invocations / total, 6),
        parse_failure_rate=round(parse_failures / total, 6),
        p50_latency_ms=round(_percentile(latencies, 50.0), 4),
        p95_latency_ms=round(_percentile(latencies, 95.0), 4),
        est_usd_per_1k_items=round((total_usd / total) * 1000.0, 6),
        failure_slices=failure_slices,
    )


def check_release_gate(
    candidate: EvalMetrics,
    baseline: EvalMetrics | None = None,
    min_match_f1: float = 0.70,
    min_clinical_recall: float = 0.75,
    max_auto_approve_error: float = 0.05,
    max_parse_fail: float = 0.05,
) -> tuple[bool, list[str]]:
    """Verify release-readiness thresholds and baseline regression constraints."""
    reasons: list[str] = []

    if candidate.match_f1 < min_match_f1:
        reasons.append(
            f"match_f1 {candidate.match_f1:.3f} < min_match_f1 {min_match_f1:.3f}"
        )
    if candidate.clinical_conflict_recall < min_clinical_recall:
        reasons.append(
            f"clinical_conflict_recall {candidate.clinical_conflict_recall:.3f} "
            f"< min_clinical_recall {min_clinical_recall:.3f}"
        )
    if candidate.auto_approve_error_rate > max_auto_approve_error:
        reasons.append(
            f"auto_approve_error_rate {candidate.auto_approve_error_rate:.3f} "
            f"> max_auto_approve_error {max_auto_approve_error:.3f}"
        )
    if candidate.parse_failure_rate > max_parse_fail:
        reasons.append(
            f"parse_failure_rate {candidate.parse_failure_rate:.3f} "
            f"> max_parse_fail {max_parse_fail:.3f}"
        )

    if baseline is not None:
        if candidate.clinical_conflict_recall < baseline.clinical_conflict_recall:
            reasons.append(
                f"clinical_conflict_recall regressed vs baseline "
                f"({candidate.clinical_conflict_recall:.3f} < "
                f"{baseline.clinical_conflict_recall:.3f})"
            )
        if candidate.match_f1 < baseline.match_f1 - 0.02:
            reasons.append(
                f"match_f1 regressed vs baseline "
                f"({candidate.match_f1:.3f} < {baseline.match_f1:.3f} - 0.02)"
            )
        if candidate.expected_risk_per_1k > baseline.expected_risk_per_1k * 1.10 + 1e-6:
            reasons.append(
                f"expected_risk_per_1k regressed vs baseline "
                f"({candidate.expected_risk_per_1k:.1f} > "
                f"{baseline.expected_risk_per_1k * 1.10:.1f})"
            )

    return len(reasons) == 0, reasons


def render_comparison_markdown(metrics_list: list[EvalMetrics]) -> str:
    """Render a Markdown comparison table across evaluation runs."""
    if not metrics_list:
        return "_No evaluation runs to compare._"

    headers = [
        "Run",
        "Provider / Model",
        "Cases",
        "Block R@k",
        "Match F1",
        "Abstain Acc",
        "Conflict F1",
        "Clin Recall",
        "Class Acc",
        "ECE",
        "Auto-Appr",
        "AA Err",
        "Risk/1k",
        "p50/p95 ms",
        "USD/1k",
    ]
    rows = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for m in metrics_list:
        usd_display = (
            "N/A (local)"
            if m.provider_name in {"ollama", "vllm"} and m.est_usd_per_1k_items == 0.0
            else f"${m.est_usd_per_1k_items:.3f}"
        )
        cols = [
            m.run_label,
            f"{m.provider_name}/{m.model_id}",
            str(m.total_cases),
            f"{m.blocking_recall_at_k:.3f}",
            f"{m.match_f1:.3f}",
            f"{m.no_match_abstention_accuracy:.3f}",
            f"{m.conflict_f1:.3f}",
            f"{m.clinical_conflict_recall:.3f}",
            f"{m.classification_accuracy:.3f}",
            f"{m.ece:.3f}",
            f"{m.auto_approve_rate:.1%}",
            f"{m.auto_approve_error_rate:.1%}",
            f"{m.expected_risk_per_1k:.1f}",
            f"{m.p50_latency_ms:.1f}/{m.p95_latency_ms:.1f}",
            usd_display,
        ]
        rows.append("| " + " | ".join(cols) + " |")
    return "\n".join(rows)
