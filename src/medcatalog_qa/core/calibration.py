"""Conservative confidence calibration, risk-weighted routing, and expected risk scoring."""

from __future__ import annotations

from collections.abc import Sequence

from medcatalog_qa.core.contracts import (
    CalibrationThresholds,
    ConflictFinding,
    ConflictSeverity,
    ConflictType,
    HoldoutCase,
    QADecision,
    ReliabilityBin,
    RouteAction,
    ThresholdSweepRow,
)

CLINICAL_CONFLICT_TYPES: frozenset[ConflictType] = frozenset(
    {
        ConflictType.LATEX_NRL,
        ConflictType.SINGLE_USE,
        ConflictType.RX_OTC,
    }
)

DEFAULT_THRESHOLDS_GRID: tuple[float, ...] = (0.75, 0.80, 0.85, 0.88, 0.90, 0.92, 0.95)


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def calibrate_confidence(
    raw_conf: float,
    lexical_top1: float,
    lexical_gap: float,
    rule_conflict_count: int,
    parse_failed: bool,
    stage_used: str,
    *,
    unstructured_clinical_risk: bool = False,
    is_abstention: bool = False,
) -> float:
    """Conservative risk-dampening confidence heuristic (prior to statistical
    Platt/temperature scaling on production labels).

    Reduces confidence when:
    - JSON/schema parsing failed;
    - the score gap between top-1 and top-2 candidates is narrow (for matched items);
    - Stage 1 deterministic matching lacks an exact/near-exact lexical match without LLM review;
    - Stage 1 deterministic matching faces unverified free-text clinical prose (fail-closed);
    - deterministic rule conflicts are already present.

    When ``is_abstention=True`` (``NO_MATCH``), low ``lexical_top1`` supports abstention and
    narrow gaps between irrelevant candidates are not penalized.
    """
    raw = _clamp01(raw_conf)
    top1 = _clamp01(lexical_top1)
    gap = _clamp01(lexical_gap)
    conflicts = max(0, int(rule_conflict_count))

    if parse_failed:
        return round(min(0.25, raw * 0.30), 6)

    # Narrow gap penalty: drops sharply as top-1 vs top-2 margin approaches 0.
    # For abstentions (NO_MATCH), a narrow gap between irrelevant candidates is not penalized.
    if is_abstention or gap >= 0.12:
        gap_factor = 1.0
    else:
        gap_factor = 0.72 + 0.28 * (gap / 0.12)

    # Rule conflict penalty: mild conservative dampening per rule conflict (capped at 15%).
    conflict_factor = max(0.85, 1.0 - 0.04 * conflicts)

    if is_abstention:
        # Low top-1 lexical similarity is evidence FOR abstention (NO_MATCH).
        anchor = 0.85 + 0.15 * (1.0 - top1)
        base = raw * anchor
    elif stage_used == "stage1_deterministic":
        # Without LLM adjudication, only near-exact lexical/catalog hits with verified
        # structured clinical fields stay above auto-approve (fail-closed safety invariant).
        base = 0.65 * raw + 0.35 * top1
        if top1 < 0.95:
            base = min(base, 0.84)
        if unstructured_clinical_risk:
            base = min(base, 0.78)
    else:
        # Hybrid LLM stage: temper raw LLM confidence with lexical anchor when top1 is weak.
        lexical_anchor = 0.80 + 0.20 * top1
        base = raw * lexical_anchor

    calibrated = base * gap_factor * conflict_factor
    return round(_clamp01(calibrated), 6)


def decide_route(
    calibrated_conf: float,
    conflicts: list[ConflictFinding],
    parse_failed: bool,
    matched_master_id: str | None,
    thresholds: CalibrationThresholds,
) -> RouteAction:
    """Route an item based on clinical severity, parse status, net-new status, and thresholds."""
    if any(c.severity == ConflictSeverity.HIGH_CLINICAL for c in conflicts):
        return RouteAction.ESCALATE_CLINICAL

    # Net-new uncataloged items (matched_master_id is None) must be reviewed by Content Ops.
    if (
        parse_failed
        or matched_master_id is None
        or calibrated_conf < thresholds.review_min_conf
        or any(c.severity == ConflictSeverity.MEDIUM_OPS for c in conflicts)
    ):
        return RouteAction.CONTENT_OPS_REVIEW

    if calibrated_conf >= thresholds.auto_approve_min_conf and not conflicts:
        return RouteAction.AUTO_APPROVE

    return RouteAction.CONTENT_OPS_REVIEW


def compute_ece(
    confidences: Sequence[float],
    correctness: Sequence[bool],
    n_bins: int = 10,
) -> float:
    """Compute Expected Calibration Error (ECE) across equally spaced confidence bins."""
    if len(confidences) != len(correctness):
        raise ValueError(
            f"Length mismatch: confidences ({len(confidences)}) != correctness ({len(correctness)})"
        )
    if n_bins < 1:
        raise ValueError(f"n_bins must be >= 1, got {n_bins}")

    n = len(confidences)
    if n == 0:
        return 0.0

    bin_confs: list[list[float]] = [[] for _ in range(n_bins)]
    bin_accs: list[list[float]] = [[] for _ in range(n_bins)]

    for raw_conf, is_correct in zip(confidences, correctness, strict=True):
        conf = _clamp01(raw_conf)
        idx = min(int(conf * n_bins), n_bins - 1)
        bin_confs[idx].append(conf)
        bin_accs[idx].append(1.0 if is_correct else 0.0)

    ece = 0.0
    for confs, accs in zip(bin_confs, bin_accs, strict=True):
        if not confs:
            continue
        avg_conf = sum(confs) / len(confs)
        avg_acc = sum(accs) / len(accs)
        ece += (len(confs) / n) * abs(avg_acc - avg_conf)
    return round(ece, 6)


def compute_expected_risk_per_1k(
    cases: Sequence[HoldoutCase],
    decisions: Sequence[QADecision],
    thresholds: CalibrationThresholds,
) -> float:
    """Compute asymmetric expected operational and clinical risk per 1,000 items."""
    if len(cases) != len(decisions):
        raise ValueError(
            f"Length mismatch: cases ({len(cases)}) != decisions ({len(decisions)})"
        )
    if not cases:
        return 0.0

    total_cost = 0.0
    for case, decision in zip(cases, decisions, strict=True):
        has_expected_clinical = (
            any(ct in CLINICAL_CONFLICT_TYPES for ct in case.expected_conflicts)
            or case.expected_route == RouteAction.ESCALATE_CLINICAL
        )
        if decision.route in (RouteAction.CONTENT_OPS_REVIEW, RouteAction.ESCALATE_CLINICAL):
            if has_expected_clinical and decision.route != RouteAction.ESCALATE_CLINICAL:
                # Missed clinical escalation placed in general Content Ops queue.
                total_cost += 5.0
            else:
                total_cost += thresholds.manual_review_cost
            continue

        # RouteAction.AUTO_APPROVE path: penalize missed clinical or operational errors.
        if has_expected_clinical:
            total_cost += thresholds.false_accept_clinical_cost
            continue

        pred_conflicts = {f.conflict_type for f in decision.conflicts}
        expected_conflicts = set(case.expected_conflicts)
        specialty_mismatch = bool(
            case.expected_specialty
            and decision.predicted_specialty.strip().lower()
            != case.expected_specialty.strip().lower()
        )
        ops_error = (
            decision.matched_master_id != case.expected_master_id
            or pred_conflicts != expected_conflicts
            or specialty_mismatch
            or case.expected_route != RouteAction.AUTO_APPROVE
        )
        if ops_error:
            total_cost += thresholds.false_accept_ops_cost

    return round((total_cost / len(cases)) * 1000.0, 6)


def is_decision_correct(case: HoldoutCase, decision: QADecision) -> bool:
    """Return True iff match ID, conflict set, and expected specialty match ground truth."""
    match_ok = decision.matched_master_id == case.expected_master_id
    conflict_ok = {f.conflict_type for f in decision.conflicts} == set(case.expected_conflicts)
    spec_ok = (
        not case.expected_specialty
        or decision.predicted_specialty.strip().lower()
        == case.expected_specialty.strip().lower()
    )
    return match_ok and conflict_ok and spec_ok


def sweep_auto_approve_thresholds(
    cases: Sequence[HoldoutCase],
    decisions: Sequence[QADecision],
    thresholds_grid: Sequence[float] = DEFAULT_THRESHOLDS_GRID,
    *,
    base_thresholds: CalibrationThresholds | None = None,
) -> list[ThresholdSweepRow]:
    """Re-route decisions across candidate auto-approve confidence thresholds.

    For each ``threshold`` in ``thresholds_grid``, re-evaluates routes through
    :func:`decide_route` and computes auto-approve coverage, precision, error rate,
    and asymmetric ``expected_risk_per_1k``.
    """
    if len(cases) != len(decisions):
        raise ValueError(
            f"Length mismatch: cases ({len(cases)}) != decisions ({len(decisions)})"
        )

    effective_base = base_thresholds or CalibrationThresholds()
    total = len(cases)
    rows: list[ThresholdSweepRow] = []

    for raw_threshold in thresholds_grid:
        threshold = float(raw_threshold)
        if not (0.0 <= threshold <= 1.0):
            raise ValueError(f"threshold must be in [0.0, 1.0], got {threshold}")

        sweep_thresholds = effective_base.model_copy(
            update={
                "auto_approve_min_conf": threshold,
                "review_min_conf": min(effective_base.review_min_conf, threshold),
            }
        )

        rerouted: list[QADecision] = []
        auto_approve_count = 0
        auto_approve_errors = 0

        for case, decision in zip(cases, decisions, strict=True):
            new_route = decide_route(
                decision.calibrated_confidence,
                decision.conflicts,
                decision.parse_failed,
                decision.matched_master_id,
                sweep_thresholds,
            )
            rerouted_decision = decision.model_copy(update={"route": new_route})
            rerouted.append(rerouted_decision)

            if new_route == RouteAction.AUTO_APPROVE:
                auto_approve_count += 1
                if (
                    not is_decision_correct(case, rerouted_decision)
                    or case.expected_route != RouteAction.AUTO_APPROVE
                ):
                    auto_approve_errors += 1

        auto_approve_rate = round(auto_approve_count / total, 6) if total > 0 else 0.0
        if auto_approve_count > 0:
            auto_approve_error_rate = round(auto_approve_errors / auto_approve_count, 6)
            auto_approve_precision: float | None = round(
                (auto_approve_count - auto_approve_errors) / auto_approve_count, 6
            )
        else:
            auto_approve_error_rate = 0.0
            auto_approve_precision = None

        expected_risk_per_1k = compute_expected_risk_per_1k(cases, rerouted, sweep_thresholds)

        rows.append(
            ThresholdSweepRow(
                threshold=round(threshold, 6),
                auto_approve_count=auto_approve_count,
                auto_approve_rate=auto_approve_rate,
                auto_approve_precision=auto_approve_precision,
                auto_approve_error_rate=auto_approve_error_rate,
                expected_risk_per_1k=expected_risk_per_1k,
            )
        )

    return rows


def compute_reliability_bins(
    confidences: Sequence[float],
    correctness: Sequence[bool],
    n_bins: int = 5,
) -> list[ReliabilityBin]:
    """Compute equally spaced reliability diagram bins matching :func:`compute_ece`."""
    if len(confidences) != len(correctness):
        raise ValueError(
            f"Length mismatch: confidences ({len(confidences)}) != correctness ({len(correctness)})"
        )
    if n_bins < 1:
        raise ValueError(f"n_bins must be >= 1, got {n_bins}")

    bin_confs: list[list[float]] = [[] for _ in range(n_bins)]
    bin_accs: list[list[float]] = [[] for _ in range(n_bins)]

    for raw_conf, is_correct in zip(confidences, correctness, strict=True):
        conf = _clamp01(raw_conf)
        idx = min(int(conf * n_bins), n_bins - 1)
        bin_confs[idx].append(conf)
        bin_accs[idx].append(1.0 if is_correct else 0.0)

    bins: list[ReliabilityBin] = []
    for i, (confs, accs) in enumerate(zip(bin_confs, bin_accs, strict=True)):
        lower = i / n_bins
        upper = (i + 1) / n_bins
        closing = "]" if i == n_bins - 1 else ")"
        label = f"[{lower:.2f}, {upper:.2f}{closing}"

        if not confs:
            bins.append(
                ReliabilityBin(
                    bin_label=label,
                    lower=round(lower, 6),
                    upper=round(upper, 6),
                    count=0,
                    avg_confidence=None,
                    empirical_accuracy=None,
                    abs_gap=None,
                )
            )
            continue

        avg_conf = sum(confs) / len(confs)
        emp_acc = sum(accs) / len(accs)
        bins.append(
            ReliabilityBin(
                bin_label=label,
                lower=round(lower, 6),
                upper=round(upper, 6),
                count=len(confs),
                avg_confidence=round(avg_conf, 6),
                empirical_accuracy=round(emp_acc, 6),
                abs_gap=round(abs(emp_acc - avg_conf), 6),
            )
        )

    return bins


def render_calibration_report_markdown(
    sweep_rows: Sequence[ThresholdSweepRow],
    reliability_bins: Sequence[ReliabilityBin],
    *,
    run_label: str = "evaluation_run",
    total_cases: int | None = None,
    ece: float | None = None,
    thresholds: CalibrationThresholds | None = None,
) -> str:
    """Render a Markdown calibration report with threshold sweep and reliability tables."""
    effective_thresholds = thresholds or CalibrationThresholds()
    resolved_total = (
        total_cases if total_cases is not None else sum(b.count for b in reliability_bins)
    )
    bin_ece = (
        round(
            sum(
                (b.count / resolved_total) * b.abs_gap
                for b in reliability_bins
                if b.count > 0 and b.abs_gap is not None
            ),
            6,
        )
        if resolved_total > 0
        else 0.0
    )

    lines: list[str] = [
        f"# Calibration & Auto-Approve Threshold Report (`{run_label}`)",
        "",
        f"- **Cases evaluated:** `{resolved_total}`",
    ]
    if ece is not None:
        lines.append(
            f"- **ECE (10-bin):** `{ece:.3f}` "
            f"*({len(reliability_bins)}-bin reliability ECE: `{bin_ece:.3f}`)*"
        )
    else:
        lines.append(f"- **Reliability ECE ({len(reliability_bins)}-bin):** `{bin_ece:.3f}`")
    lines.append(
        "- **Asymmetric risk weights:** "
        f"`false_accept_clinical={effective_thresholds.false_accept_clinical_cost:.1f}`, "
        f"`false_accept_ops={effective_thresholds.false_accept_ops_cost:.1f}`, "
        "`missed_clinical_escalation=5.0`, "
        f"`manual_review={effective_thresholds.manual_review_cost:.1f}` "
        f"(default `auto_approve_min_conf={effective_thresholds.auto_approve_min_conf:.2f}`)"
    )

    lines.extend(
        [
            "",
            "## Auto-Approve Threshold Sweep",
            "",
            "| threshold | auto_approve_rate | auto_approve_precision "
            "| auto_approve_error_rate | expected_risk_per_1k |",
            "| ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in sweep_rows:
        precision_str = (
            f"{row.auto_approve_precision:.1%}"
            if row.auto_approve_precision is not None
            else "N/A"
        )
        lines.append(
            "| "
            + " | ".join(
                [
                    f"{row.threshold:.2f}",
                    f"{row.auto_approve_rate:.1%}",
                    precision_str,
                    f"{row.auto_approve_error_rate:.1%}",
                    f"{row.expected_risk_per_1k:.1f}",
                ]
            )
            + " |"
        )

    if sweep_rows:
        best_row = min(sweep_rows, key=lambda r: (r.expected_risk_per_1k, r.threshold))
        ordered_rows = sorted(sweep_rows, key=lambda r: r.threshold)
        zero_err_start: float | None = None
        for idx, row in enumerate(ordered_rows):
            if row.auto_approve_count > 0 and all(
                r.auto_approve_error_rate == 0.0 for r in ordered_rows[idx:]
            ):
                zero_err_start = row.threshold
                break
        summary_parts = [
            f"Lowest `expected_risk_per_1k` in grid: `{best_row.expected_risk_per_1k:.1f}` "
            f"at `threshold={best_row.threshold:.2f}` "
            f"(`auto_approve_rate={best_row.auto_approve_rate:.1%}`, "
            f"`auto_approve_error_rate={best_row.auto_approve_error_rate:.1%}`)."
        ]
        if zero_err_start is not None:
            summary_parts.append(
                "Zero auto-approve error (`0.0%`) holds for all "
                f"`threshold >= {zero_err_start:.2f}`."
            )
        lines.extend(["", "_" + " ".join(summary_parts) + "_"])

    lines.extend(
        [
            "",
            f"## Reliability Bins ({len(reliability_bins)} Equally Spaced Bins)",
            "",
            "| bin | count | avg_confidence | empirical_accuracy | abs_gap |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for b in reliability_bins:
        avg_conf_str = f"{b.avg_confidence:.3f}" if b.avg_confidence is not None else "N/A"
        emp_acc_str = (
            f"{b.empirical_accuracy:.3f}" if b.empirical_accuracy is not None else "N/A"
        )
        gap_str = f"{b.abs_gap:.3f}" if b.abs_gap is not None else "N/A"
        lines.append(
            "| "
            + " | ".join(
                [
                    b.bin_label,
                    str(b.count),
                    avg_conf_str,
                    emp_acc_str,
                    gap_str,
                ]
            )
            + " |"
        )

    sparse_bins = [b.bin_label for b in reliability_bins if 0 < b.count < 10]
    notes = [
        "`calibrate_confidence` is a conservative pre-scaling risk-dampening heuristic "
        "(prior to Platt/temperature or isotonic scaling on production Content Ops labels)."
    ]
    if sparse_bins:
        notes.append(
            f"Finite-sample caveat (`n={resolved_total}`): sparse bin(s) with `<10` samples "
            f"({', '.join(sparse_bins)}) have high variance."
        )
    lines.extend(["", "_" + " ".join(notes) + "_"])

    return "\n".join(lines)
