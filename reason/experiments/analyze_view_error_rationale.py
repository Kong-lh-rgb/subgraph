#!/usr/bin/env python3
"""Analyze why READ-KG uses complementary evidence views.

This diagnostic script produces the two tables needed for the paper rationale:

1. Baseline failure type distribution on dev/val.
2. Per-view complementary rescue statistics.

It is offline analysis only. It does not call the reader and does not modify the
main scorer/selector pipeline.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from collections import Counter
from pathlib import Path

REASON_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REASON_DIR not in sys.path:
    sys.path.insert(0, REASON_DIR)

from apply_answer_verifier import (  # noqa: E402
    double_check_enabled,
    eval_record,
    extract_pred_values,
    likely_multi_answer,
    match_text,
    metric_summary,
    normalize_answers,
)
from multiview_aggregate import load_predictions  # noqa: E402
from multiview_learning_utils import parse_view_specs  # noqa: E402

try:
    from analyze_topk_retrieval import (  # noqa: E402
        compute_sample_metrics,
        is_nan,
        load_analysis_by_id,
        resolve_analysis_path,
        torch_load,
    )
except ModuleNotFoundError:
    from experiments.analyze_topk_retrieval import (  # noqa: E402
        compute_sample_metrics,
        is_nan,
        load_analysis_by_id,
        resolve_analysis_path,
        torch_load,
    )


ERROR_TYPES = ("multi_hop", "high_noise", "multi_answer")


def safe_divide(num: float, den: float) -> float:
    return float(num) / float(den) if den else 0.0


def finite_float(value) -> float | None:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(value):
        return None
    return value


def write_csv(path: str | Path, rows: list[dict]) -> None:
    os.makedirs(os.path.dirname(str(path)) or ".", exist_ok=True)
    fieldnames = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: str | Path, payload: dict) -> None:
    os.makedirs(os.path.dirname(str(path)) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False, sort_keys=True)
        handle.write("\n")


def load_view_records(view_specs: list[dict]) -> dict[str, dict]:
    records = {}
    for view in view_specs:
        records[view["name"]] = load_predictions(
            view["path"],
            filter_view=view.get("filter_view"),
        )
        print(f"loaded {view['name']}: {len(records[view['name']])} records")
    return records


def lookup(mapping: dict, sample_id):
    return mapping.get(sample_id) or mapping.get(str(sample_id))


def is_baseline_failure(metrics: dict, mode: str) -> bool:
    if mode == "no_hit":
        return metrics.get("hit", 0.0) <= 0.0
    if mode == "not_perfect":
        return metrics.get("f1", 0.0) < 1.0
    return metrics.get("f1", 0.0) <= 0.0


def matched_answer_indices(record: dict | None, answers: list[str], question: str) -> set[int]:
    if not record:
        return set()
    pred_values = extract_pred_values(record.get("prediction", ""))
    remaining_preds = sorted(pred_values, key=len, reverse=True)
    double_check = double_check_enabled(question)
    matched = set()
    for answer_idx, answer in enumerate(answers):
        for pred in list(remaining_preds):
            if match_text(pred, answer) or (double_check and match_text(answer, pred)):
                matched.add(answer_idx)
                remaining_preds.remove(pred)
                break
    return matched


def compute_retrieval_rows(
    primary_records: dict,
    retrieval_path: str | None,
    analysis_by_id: dict,
    args: argparse.Namespace,
) -> dict[str, dict]:
    if not retrieval_path:
        return {}
    retrieval = torch_load(retrieval_path)
    rows = {}
    items = list(primary_records.items())
    if args.limit is not None:
        items = items[: args.limit]
    for sample_id, ref_record in items:
        sample = lookup(retrieval, sample_id)
        if sample is None:
            continue
        sample_for_metrics = dict(sample)
        sample_for_metrics.setdefault("question", ref_record.get("question", ""))
        analysis = lookup(analysis_by_id, sample_id) or {}
        row, _ = compute_sample_metrics(
            sample_id=str(sample_id),
            sample=sample_for_metrics,
            analysis=analysis,
            k=args.k,
            step_threshold=args.step_match_threshold,
            max_hops=args.max_hops,
            noise_edge_threshold=args.noise_edge_threshold,
            noise_node_threshold=args.noise_node_threshold,
        )
        rows[str(sample_id)] = row
    return rows


def classify_error_types(
    ref_record: dict,
    retrieval_row: dict | None,
    analysis: dict | None,
    args: argparse.Namespace,
) -> dict[str, bool]:
    question = ref_record.get("question", "")
    answers = normalize_answers(ref_record)
    analysis = analysis or {}

    step_count = len(analysis.get("reasoning_steps", []) or [])
    shortest_hops = finite_float((retrieval_row or {}).get("shortest_topic_answer_hops"))
    multi_hop = step_count >= args.multi_hop_min_steps
    if shortest_hops is not None:
        multi_hop = multi_hop or shortest_hops >= args.multi_hop_min_hops

    offpath_edge = finite_float((retrieval_row or {}).get("offpath_edge_ratio"))
    offpath_node = finite_float((retrieval_row or {}).get("offpath_node_ratio"))
    high_noise = (retrieval_row or {}).get("main_bottleneck") == "noise_overload"
    if offpath_edge is not None:
        high_noise = high_noise or offpath_edge >= args.noise_edge_threshold
    if offpath_node is not None:
        high_noise = high_noise or offpath_node >= args.noise_node_threshold

    multi_answer = (
        len(answers) >= args.multi_answer_min_answers
        or likely_multi_answer(question)
    )
    return {
        "multi_hop": bool(multi_hop),
        "high_noise": bool(high_noise),
        "multi_answer": bool(multi_answer),
    }


def zero_metrics() -> dict:
    return {
        "hit": 0.0,
        "f1": 0.0,
        "precision": 0.0,
        "recall": 0.0,
        "no_answer": 1.0,
    }


def analyze(args: argparse.Namespace) -> tuple[list[dict], list[dict], list[dict], dict]:
    view_specs = parse_view_specs(args.view)
    view_names = [item["name"] for item in view_specs]
    if args.baseline_view not in view_names:
        raise ValueError(f"--baseline_view must be one of {view_names}, got {args.baseline_view}")

    view_records = load_view_records(view_specs)
    if args.baseline_predictions:
        baseline_records = load_predictions(
            args.baseline_predictions,
            filter_view=args.baseline_filter_view,
        )
        baseline_name = args.baseline_name or "external_baseline"
        baseline_source = args.baseline_predictions
        print(f"loaded baseline {baseline_name}: {len(baseline_records)} records")
    else:
        baseline_records = view_records[args.baseline_view]
        baseline_name = args.baseline_name or args.baseline_view
        baseline_source = f"view:{args.baseline_view}"

    primary_records = baseline_records

    analysis_path = resolve_analysis_path(args.dataset, args.split, args.analysis_path)
    analysis_by_id = load_analysis_by_id(analysis_path) if analysis_path else {}
    if analysis_path:
        print(f"Using question analysis: {analysis_path}")
    else:
        print("Question analysis not found; multi-hop will rely on retrieval path length only.")

    retrieval_rows = compute_retrieval_rows(primary_records, args.retrieval, analysis_by_id, args)
    if args.retrieval and not retrieval_rows:
        print("Warning: retrieval was provided, but no matching retrieval rows were found.")
    if not args.retrieval:
        print("Warning: --retrieval not provided; high-noise labels will be unavailable.")

    items = list(primary_records.items())
    if args.limit is not None:
        items = items[: args.limit]

    failure_count = 0
    error_counts = Counter()
    pattern_counts = Counter()
    other_failure_count = 0
    per_sample_rows = []

    view_records_for_metrics = {name: [] for name in view_names}
    view_question_has_gold = Counter()
    view_question_top1_hit = Counter()
    unique_question_has_gold = Counter()
    unique_question_top1_hit = Counter()
    lost_recall_if_drop_view_questions = Counter()
    baseline_rescue_questions = Counter()

    total_gold_answers = 0
    union_matched_gold_answers = 0
    baseline_missed_gold_answers = 0
    baseline_missed_recoverable_gold_answers = 0
    exclusive_gold_answers = Counter()
    baseline_rescue_gold_answers = Counter()
    baseline_zero_recall_rescue_any_questions = 0

    for sample_id, ref_record in items:
        sample_id_str = str(sample_id)
        question = ref_record.get("question", "")
        answers = normalize_answers(ref_record)
        total_gold_answers += len(answers)

        records_by_view = {
            name: lookup(records, sample_id)
            for name, records in view_records.items()
        }
        baseline_record = lookup(baseline_records, sample_id)
        baseline_metrics = eval_record(baseline_record) if baseline_record else zero_metrics()
        baseline_matched = matched_answer_indices(baseline_record, answers, question)
        failed = is_baseline_failure(baseline_metrics, args.failure_mode)
        retrieval_row = retrieval_rows.get(sample_id_str)
        analysis = lookup(analysis_by_id, sample_id) or {}
        error_flags = classify_error_types(ref_record, retrieval_row, analysis, args)

        if failed:
            failure_count += 1
            active_types = [name for name in ERROR_TYPES if error_flags[name]]
            for name in active_types:
                error_counts[name] += 1
            if active_types:
                pattern_counts["+".join(active_types)] += 1
            else:
                pattern_counts["other"] += 1
                other_failure_count += 1

        matched_by_view = {}
        per_view_metrics = {}
        for view_name in view_names:
            record = records_by_view[view_name]
            if record is None:
                matched_by_view[view_name] = set()
                per_view_metrics[view_name] = zero_metrics()
                continue
            matched = matched_answer_indices(record, answers, question)
            matched_by_view[view_name] = matched
            per_view_metrics[view_name] = eval_record(record)
            view_records_for_metrics[view_name].append(record)
            if matched:
                view_question_has_gold[view_name] += 1
            if per_view_metrics[view_name].get("hit", 0.0) > 0.0:
                view_question_top1_hit[view_name] += 1

        gold_answer_view_sets = []
        views_needed_for_question = set()
        for answer_idx in range(len(answers)):
            views = {
                view_name
                for view_name in view_names
                if answer_idx in matched_by_view[view_name]
            }
            gold_answer_view_sets.append(views)
            if views:
                union_matched_gold_answers += 1
            if answer_idx not in baseline_matched:
                baseline_missed_gold_answers += 1
                if views:
                    baseline_missed_recoverable_gold_answers += 1
            if len(views) == 1:
                unique_view = next(iter(views))
                exclusive_gold_answers[unique_view] += 1
                views_needed_for_question.add(unique_view)
            for view_name in views:
                if answer_idx not in baseline_matched:
                    baseline_rescue_gold_answers[view_name] += 1
        for view_name in views_needed_for_question:
            lost_recall_if_drop_view_questions[view_name] += 1

        views_with_any_gold = [
            view_name for view_name in view_names if matched_by_view[view_name]
        ]
        if len(views_with_any_gold) == 1:
            unique_question_has_gold[views_with_any_gold[0]] += 1
        views_with_top1_hit = [
            view_name
            for view_name in view_names
            if per_view_metrics[view_name].get("hit", 0.0) > 0.0
        ]
        if len(views_with_top1_hit) == 1:
            unique_question_top1_hit[views_with_top1_hit[0]] += 1
        if not baseline_matched:
            if any(
                matched_by_view[view_name]
                for view_name in view_names
            ):
                baseline_zero_recall_rescue_any_questions += 1
            for view_name in view_names:
                if matched_by_view[view_name]:
                    baseline_rescue_questions[view_name] += 1

        row = {
            "sample_id": sample_id_str,
            "question": question,
            "baseline_name": baseline_name,
            "baseline_source": baseline_source,
            "baseline_f1": baseline_metrics.get("f1", 0.0),
            "baseline_hit": baseline_metrics.get("hit", 0.0),
            "baseline_precision": baseline_metrics.get("precision", 0.0),
            "baseline_recall": baseline_metrics.get("recall", 0.0),
            "baseline_matched_gold_count": len(baseline_matched),
            "baseline_failed": int(failed),
            "multi_hop": int(error_flags["multi_hop"]),
            "high_noise": int(error_flags["high_noise"]),
            "multi_answer": int(error_flags["multi_answer"]),
            "error_pattern": "+".join([name for name in ERROR_TYPES if error_flags[name]]) or "other",
            "answer_count": len(answers),
            "union_matched_gold_answers": sum(1 for views in gold_answer_view_sets if views),
            "exclusive_gold_answer_count": sum(1 for views in gold_answer_view_sets if len(views) == 1),
            "reasoning_step_count": len((analysis or {}).get("reasoning_steps", []) or []),
        }
        if retrieval_row:
            row.update({
                "retrieval_main_bottleneck": retrieval_row.get("main_bottleneck", ""),
                "shortest_topic_answer_hops": retrieval_row.get("shortest_topic_answer_hops", ""),
                "offpath_edge_ratio": retrieval_row.get("offpath_edge_ratio", ""),
                "offpath_node_ratio": retrieval_row.get("offpath_node_ratio", ""),
                "gold_triple_recall": retrieval_row.get("gold_triple_recall", ""),
                "answer_entity_any_recall": retrieval_row.get("answer_entity_any_recall", ""),
            })
        for view_name in view_names:
            row[f"{view_name}_f1"] = per_view_metrics[view_name].get("f1", 0.0)
            row[f"{view_name}_hit"] = per_view_metrics[view_name].get("hit", 0.0)
            row[f"{view_name}_recall"] = per_view_metrics[view_name].get("recall", 0.0)
            row[f"{view_name}_matched_gold_count"] = len(matched_by_view[view_name])
        per_sample_rows.append(row)

    error_distribution_rows = []
    for error_type in ERROR_TYPES:
        count = error_counts[error_type]
        error_distribution_rows.append({
            "dataset": args.dataset,
            "split": args.split,
            "baseline_name": baseline_name,
            "baseline_source": baseline_source,
            "failure_mode": args.failure_mode,
            "failure_count": failure_count,
            "error_type": error_type,
            "count": count,
            "pct_of_failures": 100.0 * safe_divide(count, failure_count),
            "overlap_allowed": 1,
        })
    error_distribution_rows.append({
        "dataset": args.dataset,
        "split": args.split,
        "baseline_name": baseline_name,
        "baseline_source": baseline_source,
        "failure_mode": args.failure_mode,
        "failure_count": failure_count,
        "error_type": "other",
        "count": other_failure_count,
        "pct_of_failures": 100.0 * safe_divide(other_failure_count, failure_count),
        "overlap_allowed": 0,
    })

    pattern_rows = []
    for pattern, count in sorted(pattern_counts.items(), key=lambda item: (-item[1], item[0])):
        pattern_rows.append({
            "dataset": args.dataset,
            "split": args.split,
            "baseline_name": baseline_name,
            "baseline_source": baseline_source,
            "failure_mode": args.failure_mode,
            "failure_count": failure_count,
            "error_pattern": pattern,
            "count": count,
            "pct_of_failures": 100.0 * safe_divide(count, failure_count),
        })

    complementarity_rows = []
    baseline_zero_recall_questions = sum(
        1 for row in per_sample_rows if row["baseline_recall"] <= 0.0
    )
    for view_name in view_names:
        ms = metric_summary(view_records_for_metrics[view_name])
        complementarity_rows.append({
            "dataset": args.dataset,
            "split": args.split,
            "baseline_name": baseline_name,
            "baseline_source": baseline_source,
            "view": view_name,
            "question_count": len(items),
            "view_hit": 100.0 * ms.get("hit", 0.0),
            "view_f1": 100.0 * ms.get("f1", 0.0),
            "view_precision": 100.0 * ms.get("precision", 0.0),
            "view_recall": 100.0 * ms.get("recall", 0.0),
            "questions_with_any_gold": view_question_has_gold[view_name],
            "unique_any_gold_questions": unique_question_has_gold[view_name],
            "unique_any_gold_question_pct": 100.0 * safe_divide(unique_question_has_gold[view_name], len(items)),
            "unique_top1_hit_questions": unique_question_top1_hit[view_name],
            "unique_top1_hit_question_pct": 100.0 * safe_divide(unique_question_top1_hit[view_name], len(items)),
            "drop_this_view_loses_recall_questions": lost_recall_if_drop_view_questions[view_name],
            "drop_this_view_loses_recall_question_pct": 100.0 * safe_divide(
                lost_recall_if_drop_view_questions[view_name],
                len(items),
            ),
            "baseline_zero_recall_rescue_questions": baseline_rescue_questions[view_name],
            "baseline_zero_recall_rescue_question_pct": 100.0 * safe_divide(
                baseline_rescue_questions[view_name],
                baseline_zero_recall_questions,
            ),
            "total_gold_answers": total_gold_answers,
            "union_matched_gold_answers": union_matched_gold_answers,
            "exclusive_gold_answers": exclusive_gold_answers[view_name],
            "exclusive_gold_pct_of_union_matched": 100.0 * safe_divide(
                exclusive_gold_answers[view_name],
                union_matched_gold_answers,
            ),
            "baseline_missed_gold_answers": baseline_missed_gold_answers,
            "baseline_missed_recoverable_gold_answers": baseline_missed_recoverable_gold_answers,
            "baseline_missed_gold_answers_recovered": baseline_rescue_gold_answers[view_name],
            "baseline_rescue_gold_pct_of_baseline_missed": 100.0 * safe_divide(
                baseline_rescue_gold_answers[view_name],
                baseline_missed_gold_answers,
            ),
            "baseline_rescue_gold_pct_of_recoverable": 100.0 * safe_divide(
                baseline_rescue_gold_answers[view_name],
                baseline_missed_recoverable_gold_answers,
            ),
        })

    paper_summary_rows = []
    for row in error_distribution_rows:
        paper_summary_rows.append({
            "dataset": args.dataset,
            "split": args.split,
            "baseline_name": baseline_name,
            "baseline_source": baseline_source,
            "section": "baseline_failure_distribution",
            "item": row["error_type"],
            "count": row["count"],
            "denominator": row["failure_count"],
            "percent": row["pct_of_failures"],
            "note": "categories overlap" if row["overlap_allowed"] else "exclusive other bucket",
        })
    paper_summary_rows.append({
        "dataset": args.dataset,
        "split": args.split,
        "baseline_name": baseline_name,
        "baseline_source": baseline_source,
        "section": "baseline_rescue_any_view",
        "item": "any_evidence_view",
        "count": baseline_zero_recall_rescue_any_questions,
        "denominator": baseline_zero_recall_questions,
        "percent": 100.0 * safe_divide(
            baseline_zero_recall_rescue_any_questions,
            baseline_zero_recall_questions,
        ),
        "note": f"questions where {baseline_name} has zero recall but at least one evidence view matches a gold answer",
    })
    for row in complementarity_rows:
        paper_summary_rows.append({
            "dataset": args.dataset,
            "split": args.split,
            "baseline_name": baseline_name,
            "baseline_source": baseline_source,
            "section": "per_view_complementarity",
            "item": row["view"],
            "count": row["baseline_zero_recall_rescue_questions"],
            "denominator": baseline_zero_recall_questions,
            "percent": row["baseline_zero_recall_rescue_question_pct"],
            "exclusive_gold_answers": row["exclusive_gold_answers"],
            "exclusive_gold_pct_of_union_matched": row["exclusive_gold_pct_of_union_matched"],
            "drop_this_view_loses_recall_questions": row["drop_this_view_loses_recall_questions"],
            "drop_this_view_loses_recall_question_pct": row["drop_this_view_loses_recall_question_pct"],
            "baseline_missed_recoverable_gold_answers_recovered": row["baseline_missed_gold_answers_recovered"],
            "baseline_rescue_gold_pct_of_recoverable": row["baseline_rescue_gold_pct_of_recoverable"],
            "note": "leave-one-out loss proves view complementarity; baseline rescue depends on selected baseline",
        })

    summary = {
        "dataset": args.dataset,
        "split": args.split,
        "baseline_name": baseline_name,
        "baseline_source": baseline_source,
        "failure_mode": args.failure_mode,
        "sample_count": len(items),
        "failure_count": failure_count,
        "failure_rate": safe_divide(failure_count, len(items)),
        "error_counts": dict(error_counts),
        "error_patterns": dict(pattern_counts),
        "total_gold_answers": total_gold_answers,
        "union_matched_gold_answers": union_matched_gold_answers,
        "baseline_missed_gold_answers": baseline_missed_gold_answers,
        "baseline_missed_recoverable_gold_answers": baseline_missed_recoverable_gold_answers,
        "baseline_zero_recall_questions": baseline_zero_recall_questions,
        "baseline_zero_recall_rescue_any_questions": baseline_zero_recall_rescue_any_questions,
        "exclusive_gold_answers": dict(exclusive_gold_answers),
        "baseline_rescue_gold_answers": dict(baseline_rescue_gold_answers),
        "analysis_path": analysis_path,
        "retrieval_path": args.retrieval,
    }
    return error_distribution_rows, pattern_rows, complementarity_rows, {
        "summary": summary,
        "per_sample_rows": per_sample_rows,
        "paper_summary_rows": paper_summary_rows,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze baseline failures and multi-view rescue evidence."
    )
    parser.add_argument("--dataset", required=True, choices=["cwq", "webqsp"])
    parser.add_argument("--split", default="val")
    parser.add_argument("--view", action="append", required=True)
    parser.add_argument("--baseline_view", default="pathfirst")
    parser.add_argument(
        "--baseline_predictions",
        default=None,
        help="Optional external baseline predictions jsonl for failure distribution.",
    )
    parser.add_argument(
        "--baseline_filter_view",
        default=None,
        help="Optional view filter if --baseline_predictions contains multiple views.",
    )
    parser.add_argument(
        "--baseline_name",
        default=None,
        help="Label used in output tables for the baseline.",
    )
    parser.add_argument(
        "--failure_mode",
        choices=["zero_f1", "no_hit", "not_perfect"],
        default="zero_f1",
        help="Which baseline samples count as failures for the error distribution.",
    )
    parser.add_argument("--retrieval", default=None)
    parser.add_argument("--analysis_path", default=None)
    parser.add_argument("--k", type=int, default=100)
    parser.add_argument("--max_hops", type=int, default=4)
    parser.add_argument("--step_match_threshold", type=float, default=0.12)
    parser.add_argument("--noise_edge_threshold", type=float, default=0.90)
    parser.add_argument("--noise_node_threshold", type=float, default=0.85)
    parser.add_argument("--multi_hop_min_steps", type=int, default=3)
    parser.add_argument("--multi_hop_min_hops", type=int, default=3)
    parser.add_argument("--multi_answer_min_answers", type=int, default=2)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--output_prefix", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    error_rows, pattern_rows, comp_rows, extra = analyze(args)

    prefix = args.output_prefix
    error_path = f"{prefix}_error_type_distribution.csv"
    pattern_path = f"{prefix}_error_type_patterns.csv"
    comp_path = f"{prefix}_view_complementarity.csv"
    paper_path = f"{prefix}_paper_summary.csv"
    sample_path = f"{prefix}_per_sample.csv"
    summary_path = f"{prefix}_summary.json"

    write_csv(error_path, error_rows)
    write_csv(pattern_path, pattern_rows)
    write_csv(comp_path, comp_rows)
    write_csv(paper_path, extra["paper_summary_rows"])
    write_csv(sample_path, extra["per_sample_rows"])
    write_json(summary_path, extra["summary"])

    print("=== Error Type Distribution ===")
    for row in error_rows:
        print(json.dumps(row, ensure_ascii=False, sort_keys=True))
    print("\n=== View Complementarity ===")
    for row in comp_rows:
        print(json.dumps(row, ensure_ascii=False, sort_keys=True))
    print(f"\nSaved error distribution: {error_path}")
    print(f"Saved error patterns: {pattern_path}")
    print(f"Saved complementarity: {comp_path}")
    print(f"Saved paper summary: {paper_path}")
    print(f"Saved per-sample audit: {sample_path}")
    print(f"Saved summary: {summary_path}")


if __name__ == "__main__":
    main()
