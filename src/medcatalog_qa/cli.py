"""Command-line interface for medcatalog-qa-bench."""

from __future__ import annotations

import argparse
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from medcatalog_qa.adapters.medcatalog.fetch_openfda import (
    DEFAULT_MASTER_PATH,
    DEFAULT_UNSEEN_PATH,
    fetch_openfda_catalog,
    load_records_jsonl,
    write_records_jsonl,
)
from medcatalog_qa.adapters.medcatalog.holdout_builder import (
    DEFAULT_HOLDOUT_PATH,
    build_holdout_cases,
    load_holdout_jsonl,
    write_holdout_jsonl,
)
from medcatalog_qa.adapters.medcatalog.pipeline import MedCatalogQAPipeline
from medcatalog_qa.core.calibration import (
    compute_ece,
    compute_reliability_bins,
    is_decision_correct,
    render_calibration_report_markdown,
    sweep_auto_approve_thresholds,
)
from medcatalog_qa.core.contracts import (
    CalibrationThresholds,
    EvalMetrics,
    HoldoutCase,
    MasterDeviceRecord,
    QADecision,
)
from medcatalog_qa.core.eval_runner import (
    check_release_gate,
    evaluate_decisions,
    render_comparison_markdown,
)
from medcatalog_qa.core.router import AdjudicationProvider, create_provider
from medcatalog_qa.core.tracing import create_tracer

_STRUCTURED_CLINICAL_TAGS = frozenset(
    {
        "structured_latex_conflict",
        "structured_single_use_conflict",
        "structured_rx_otc_conflict",
    }
)


def _resolve_data_path(path: Path) -> Path:
    """Resolve a data path against CWD first, falling back to repository root."""
    if path.exists():
        return path
    repo_root = Path(__file__).resolve().parents[2]
    candidate = repo_root / path
    if candidate.exists():
        return candidate
    return path


def _run_pipeline_on_cases(
    master_records: list[MasterDeviceRecord],
    cases: list[HoldoutCase],
    provider: AdjudicationProvider | None,
    *,
    concurrency: int = 1,
    tracer: object = None,
    use_llm_on_gray_zone: bool = True,
    strict_latex_rule: bool = True,
    strict_single_use_rule: bool = True,
) -> tuple[list[QADecision], list[bool]]:
    """Run MedCatalogQAPipeline over holdout cases, preserving case order."""
    if concurrency <= 1:
        pipeline = MedCatalogQAPipeline(
            master_records,
            provider,
            tracer=tracer,
            use_llm_on_gray_zone=use_llm_on_gray_zone,
            strict_latex_rule=strict_latex_rule,
            strict_single_use_rule=strict_single_use_rule,
        )
        try:
            decisions: list[QADecision] = []
            blocking_hits: list[bool] = []
            for case in cases:
                decision, hit = pipeline.process_case(case)
                decisions.append(decision)
                blocking_hits.append(hit)
            return decisions, blocking_hits
        finally:
            pipeline.blocker.close()

    thread_state = threading.local()
    pipelines_lock = threading.Lock()
    created_pipelines: list[MedCatalogQAPipeline] = []

    def _get_thread_pipeline() -> MedCatalogQAPipeline:
        pipeline = getattr(thread_state, "pipeline", None)
        if pipeline is None:
            pipeline = MedCatalogQAPipeline(
                master_records,
                provider,
                tracer=tracer,
                use_llm_on_gray_zone=use_llm_on_gray_zone,
                strict_latex_rule=strict_latex_rule,
                strict_single_use_rule=strict_single_use_rule,
            )
            thread_state.pipeline = pipeline
            with pipelines_lock:
                created_pipelines.append(pipeline)
        return pipeline

    def _process_one(case: HoldoutCase) -> tuple[QADecision, bool]:
        return _get_thread_pipeline().process_case(case)

    try:
        with ThreadPoolExecutor(max_workers=concurrency) as executor:
            results = list(executor.map(_process_one, cases))
    finally:
        for pipeline in created_pipelines:
            pipeline.blocker.close()

    decisions = [item[0] for item in results]
    blocking_hits = [item[1] for item in results]
    return decisions, blocking_hits


def _render_failure_slices_markdown(metrics_list: list[EvalMetrics]) -> str:
    """Render a Markdown breakdown table across failure_slices for one or more runs."""
    rows: list[str] = []
    for metrics in metrics_list:
        for slice_name, stats in sorted(metrics.failure_slices.items()):
            rows.append(
                "| "
                + " | ".join(
                    [
                        metrics.run_label,
                        slice_name,
                        str(stats.get("count", 0)),
                        f"{float(stats.get('match_accuracy', 0.0)):.3f}",
                        f"{float(stats.get('conflict_accuracy', 0.0)):.3f}",
                        f"{float(stats.get('route_accuracy', 0.0)):.3f}",
                        f"{float(stats.get('exact_accuracy', 0.0)):.3f}",
                    ]
                )
                + " |"
            )
    if not rows:
        return "_No failure slice data available._"

    header = (
        "| Run | Slice | Count | Match Acc | Conflict Acc | Route Acc | Exact Acc |\n"
        "| --- | --- | --- | --- | --- | --- | --- |"
    )
    return "\n".join([header, *rows])


def _cmd_fetch(args: argparse.Namespace) -> int:
    master_records, unseen_records = fetch_openfda_catalog()
    write_records_jsonl(master_records, args.master_out)
    write_records_jsonl(unseen_records, args.unseen_out)
    print(
        f"Fetched {len(master_records)} master records -> {args.master_out}; "
        f"{len(unseen_records)} unseen records -> {args.unseen_out}"
    )
    return 0


def _cmd_build_holdout(args: argparse.Namespace) -> int:
    master_records = load_records_jsonl(_resolve_data_path(args.master))
    unseen_records = load_records_jsonl(_resolve_data_path(args.unseen))
    cases = build_holdout_cases(master_records, unseen_records, seed=args.seed)
    write_holdout_jsonl(cases, args.out)
    print(f"Built {len(cases)} holdout cases (seed={args.seed}) -> {args.out}")
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    master_path = _resolve_data_path(args.master)
    holdout_path = _resolve_data_path(args.holdout)
    master_records = load_records_jsonl(master_path)
    cases = load_holdout_jsonl(holdout_path)
    if args.limit is not None:
        if args.limit < 0:
            raise ValueError(f"--limit must be non-negative, got {args.limit}")
        cases = cases[: args.limit]

    provider = create_provider(args.provider, model_id=args.model, base_url=args.base_url)
    run_label = args.label or (
        f"{args.provider}_{args.model}" if args.model else args.provider
    )
    tracer = (
        create_tracer(jsonl_path=args.traces_out) if args.traces_out is not None else None
    )

    decisions, blocking_hits = _run_pipeline_on_cases(
        master_records,
        cases,
        provider,
        concurrency=max(1, args.concurrency),
        tracer=tracer,
        use_llm_on_gray_zone=not args.no_llm_gray_zone,
    )
    metrics = evaluate_decisions(run_label, cases, decisions, blocking_hits)

    baseline_metrics: EvalMetrics | None = None
    if args.baseline is not None:
        baseline_metrics = EvalMetrics.model_validate_json(
            args.baseline.read_text(encoding="utf-8")
        )

    runs_to_render = (
        [baseline_metrics, metrics] if baseline_metrics is not None else [metrics]
    )
    print(render_comparison_markdown(runs_to_render))

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(metrics.model_dump_json(indent=2) + "\n", encoding="utf-8")
        decisions_path = args.out.with_suffix(".decisions.jsonl")
        decisions_lines = [d.model_dump_json() for d in decisions]
        decisions_path.write_text(
            "\n".join(decisions_lines) + ("\n" if decisions_lines else ""),
            encoding="utf-8",
        )

    if args.gate:
        min_clinical = 0.45 if metrics.provider_name == "deterministic" else 0.75
        passed, reasons = check_release_gate(
            metrics,
            baseline=baseline_metrics,
            min_clinical_recall=min_clinical,
        )
        if not passed:
            print("\nRelease gate FAILED:", file=sys.stderr)
            for reason in reasons:
                print(f"- {reason}", file=sys.stderr)
            return 1
        print("\nRelease gate PASSED.")

    return 0


def _load_decisions_jsonl(path: Path) -> list[QADecision]:
    """Load recorded QADecision records from a JSONL file."""
    decisions: list[QADecision] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            decisions.append(QADecision.model_validate_json(stripped))
    return decisions


def _derive_run_label(decisions_path: Path) -> str:
    name = decisions_path.name
    if name.endswith(".decisions.jsonl"):
        return name[: -len(".decisions.jsonl")]
    return decisions_path.stem


def _cmd_calibration_report(args: argparse.Namespace) -> int:
    holdout_path = _resolve_data_path(args.holdout)
    cases = load_holdout_jsonl(holdout_path)
    decisions = _load_decisions_jsonl(args.decisions)

    case_by_id: dict[str, HoldoutCase] = {}
    for case in cases:
        case_by_id[case.incoming.item_id] = case
        case_by_id.setdefault(case.case_id, case)

    aligned_cases: list[HoldoutCase] = []
    for decision in decisions:
        matched_case = case_by_id.get(decision.item_id)
        if matched_case is None:
            raise ValueError(
                f"Decision item_id {decision.item_id!r} not found in holdout {holdout_path}"
            )
        aligned_cases.append(matched_case)

    thresholds = CalibrationThresholds()
    sweep_rows = sweep_auto_approve_thresholds(
        aligned_cases,
        decisions,
        base_thresholds=thresholds,
    )
    confidences = [d.calibrated_confidence for d in decisions]
    correctness = [
        is_decision_correct(case, decision)
        for case, decision in zip(aligned_cases, decisions, strict=True)
    ]
    reliability_bins = compute_reliability_bins(confidences, correctness, n_bins=args.bins)
    ece_10 = compute_ece(confidences, correctness, n_bins=10)
    run_label = args.label or _derive_run_label(args.decisions)

    report = render_calibration_report_markdown(
        sweep_rows,
        reliability_bins,
        run_label=run_label,
        total_cases=len(aligned_cases),
        ece=ece_10,
        thresholds=thresholds,
    )
    print(report)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(report + "\n", encoding="utf-8")
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    metrics_list = [
        EvalMetrics.model_validate_json(path.read_text(encoding="utf-8"))
        for path in args.inputs
    ]
    report = "\n\n".join(
        [
            "## Evaluation Comparison",
            render_comparison_markdown(metrics_list),
            "## Failure Slices Breakdown",
            _render_failure_slices_markdown(metrics_list),
        ]
    )
    print(report)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(report + "\n", encoding="utf-8")
    return 0


def _structured_clinical_recall(
    cases: list[HoldoutCase], decisions: list[QADecision]
) -> float:
    """Compute clinical conflict recall restricted to structured clinical cases."""
    structured_cases: list[HoldoutCase] = []
    structured_decisions: list[QADecision] = []
    for case, decision in zip(cases, decisions, strict=True):
        if any(tag in _STRUCTURED_CLINICAL_TAGS for tag in case.perturbation_tags):
            structured_cases.append(case)
            structured_decisions.append(decision)
    if not structured_cases:
        return 1.0
    sub_metrics = evaluate_decisions(
        "structured_clinical_subset",
        structured_cases,
        structured_decisions,
        [True] * len(structured_cases),
    )
    return sub_metrics.clinical_conflict_recall


def _cmd_mutation_gate(args: argparse.Namespace) -> int:
    master_records = load_records_jsonl(_resolve_data_path(args.master))
    cases = load_holdout_jsonl(_resolve_data_path(args.holdout))
    provider = create_provider("deterministic")

    healthy_decisions, healthy_hits = _run_pipeline_on_cases(
        master_records,
        cases,
        provider,
        strict_latex_rule=True,
        strict_single_use_rule=True,
    )
    healthy_metrics = evaluate_decisions(
        "healthy_baseline", cases, healthy_decisions, healthy_hits
    )
    structured_recall = _structured_clinical_recall(cases, healthy_decisions)

    print(
        f"Healthy baseline: structured_clinical_recall={structured_recall:.3f}, "
        f"overall_clinical_recall={healthy_metrics.clinical_conflict_recall:.3f}, "
        f"expected_risk_per_1k={healthy_metrics.expected_risk_per_1k:.1f}"
    )
    if structured_recall < 0.90:
        print(
            f"Healthy baseline failed expected structured clinical recall: {structured_recall:.3f}",
            file=sys.stderr,
        )
        return 1

    healthy_passed, healthy_reasons = check_release_gate(
        healthy_metrics, min_clinical_recall=0.45
    )
    if not healthy_passed:
        print(
            f"Healthy baseline failed its own release gate! {'; '.join(healthy_reasons)}",
            file=sys.stderr,
        )
        return 1

    mutants = [
        ("mutant_disable_latex_rule", False, True),
        ("mutant_disable_single_use_rule", True, False),
    ]

    all_caught = True
    mutant_metrics_list: list[EvalMetrics] = [healthy_metrics]
    report_lines: list[str] = []

    for label, strict_latex, strict_su in mutants:
        m_decisions, m_hits = _run_pipeline_on_cases(
            master_records,
            cases,
            provider,
            strict_latex_rule=strict_latex,
            strict_single_use_rule=strict_su,
        )
        m_metrics = evaluate_decisions(label, cases, m_decisions, m_hits)
        mutant_metrics_list.append(m_metrics)
        passed, reasons = check_release_gate(
            m_metrics, baseline=healthy_metrics, min_clinical_recall=0.45
        )
        if passed:
            all_caught = False
            report_lines.append(f"[ESCAPED] {label}: gate unexpectedly passed!")
        else:
            report_lines.append(f"[CAUGHT] {label}: {'; '.join(reasons)}")

    print()
    print(render_comparison_markdown(mutant_metrics_list))
    print()
    for line in report_lines:
        print(line)

    if not all_caught:
        print("\nMutation gate FAILED: one or more mutants escaped.", file=sys.stderr)
        return 1

    print("\nMutation gate PASSED: all injected regressions caught.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="medcatalog",
        description="CLI for medcatalog-qa-bench dataset, evaluation, comparison, and gates.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    fetch_p = subparsers.add_parser("fetch", help="Fetch CC0-clean openFDA UDI records.")
    fetch_p.add_argument("--master-out", type=Path, default=DEFAULT_MASTER_PATH)
    fetch_p.add_argument("--unseen-out", type=Path, default=DEFAULT_UNSEEN_PATH)
    fetch_p.set_defaults(func=_cmd_fetch)

    holdout_p = subparsers.add_parser(
        "build-holdout", help="Build reproducible messy holdout dataset."
    )
    holdout_p.add_argument("--master", type=Path, default=DEFAULT_MASTER_PATH)
    holdout_p.add_argument("--unseen", type=Path, default=DEFAULT_UNSEEN_PATH)
    holdout_p.add_argument("--out", type=Path, default=DEFAULT_HOLDOUT_PATH)
    holdout_p.add_argument("--seed", type=int, default=42)
    holdout_p.set_defaults(func=_cmd_build_holdout)

    eval_p = subparsers.add_parser("eval", help="Evaluate a provider on the holdout set.")
    eval_p.add_argument(
        "--provider",
        default="deterministic",
        choices=[
            "deterministic",
            "openai",
            "openrouter",
            "ollama",
            "vllm",
            "anthropic",
            "gemini",
        ],
    )
    eval_p.add_argument("--model", default=None)
    eval_p.add_argument("--base-url", default=None)
    eval_p.add_argument("--label", default=None)
    eval_p.add_argument("--master", type=Path, default=DEFAULT_MASTER_PATH)
    eval_p.add_argument("--holdout", type=Path, default=DEFAULT_HOLDOUT_PATH)
    eval_p.add_argument("--out", type=Path, default=None)
    eval_p.add_argument("--traces-out", type=Path, default=None)
    eval_p.add_argument("--limit", type=int, default=None)
    eval_p.add_argument("--concurrency", type=int, default=1)
    eval_p.add_argument("--gate", action="store_true")
    eval_p.add_argument("--baseline", type=Path, default=None)
    eval_p.add_argument("--no-llm-gray-zone", action="store_true")
    eval_p.set_defaults(func=_cmd_eval)

    cmp_p = subparsers.add_parser(
        "compare", help="Compare multiple EvalMetrics JSON reports."
    )
    cmp_p.add_argument("--inputs", nargs="+", type=Path, required=True)
    cmp_p.add_argument("--out", type=Path, default=None)
    cmp_p.set_defaults(func=_cmd_compare)

    cal_p = subparsers.add_parser(
        "calibration-report",
        help="Generate auto-approve threshold sweep and reliability-bin Markdown report.",
    )
    cal_p.add_argument("--decisions", type=Path, required=True)
    cal_p.add_argument("--holdout", type=Path, default=DEFAULT_HOLDOUT_PATH)
    cal_p.add_argument("--out", type=Path, default=None)
    cal_p.add_argument("--bins", type=int, default=5)
    cal_p.add_argument("--label", default=None)
    cal_p.set_defaults(func=_cmd_calibration_report)

    mut_p = subparsers.add_parser(
        "mutation-gate", help="Verify release gate catches intentional rule regressions."
    )
    mut_p.add_argument("--master", type=Path, default=DEFAULT_MASTER_PATH)
    mut_p.add_argument("--holdout", type=Path, default=DEFAULT_HOLDOUT_PATH)
    mut_p.set_defaults(func=_cmd_mutation_gate)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
